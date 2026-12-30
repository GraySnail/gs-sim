#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <poll.h>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "app/ipc_protocol.hpp"
#include "engine/core/math/math_types.hpp"
#include "interfaces/network/wire_protocol.hpp"
#include "interfaces/viz/foxglove_ws_server.hpp"
#include "interfaces/viz/mcap_writer.hpp"
#include "interfaces/viz/viz_helpers.hpp"
#include "interfaces/viz/web_console_server.hpp"

namespace {

std::atomic<bool> g_shutdown_requested{false};

void HandleSignal(int) {
    g_shutdown_requested.store(true);
}

enum class PollReadState {
    kReady = 0,
    kTimeout = 1,
    kClosedOrError = 2,
};

PollReadState PollSocketReadable(int fd, int timeout_ms) {
    if (fd < 0) return PollReadState::kClosedOrError;
    struct pollfd pfd {};
    pfd.fd = fd;
    pfd.events = POLLIN;
    while (true) {
        pfd.revents = 0;
        const int prc = ::poll(&pfd, 1, timeout_ms);
        if (prc > 0) {
            if (pfd.revents & POLLIN) return PollReadState::kReady;
            if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
                return PollReadState::kClosedOrError;
            }
            return PollReadState::kReady;
        }
        if (prc == 0) return PollReadState::kTimeout;
        if (errno == EINTR) {
            if (g_shutdown_requested.load()) return PollReadState::kTimeout;
            continue;
        }
        return PollReadState::kClosedOrError;
    }
}

void PrintUsage(const char* prog) {
    std::cout
        << "Usage: " << prog
        << " (--uds <path> | --tcp <host:port> | --demo-mode) [options]\n\n"
        << "Standalone zero-ROS / zero-GPU visualization bridge for GS-Sim.\n"
        << "Streams live Foxglove WebSocket (for Lichtblick / Foxglove Studio),\n"
        << "records MCAP v1.0 files, and serves a built-in dark-mode Web Control Console.\n\n"
        << "Mode (select one):\n"
        << "  --uds <socket_path>        Connect to gs_sim_server via AF_UNIX socket\n"
        << "  --tcp <host:port>          Connect to gs_sim_server via TCP endpoint\n"
        << "  --demo-mode                Run self-contained synthetic urban scenario (no server needed)\n\n"
        << "Options:\n"
        << "  --bind <addr>              Bind address for WebSocket & HTTP console (default: 127.0.0.1)\n"
        << "  --ws-port <port>           Foxglove WebSocket port (default: 8765; 0 = ephemeral)\n"
        << "  --http-port <port>         Web Control Console HTTP port (default: 8080; 0 = ephemeral)\n"
        << "  --auth-token <token>       Require Bearer / X-GS-Sim-Token / ?token= auth on WS & Console /api/*\n"
        << "  --image-format <fmt>       Camera image format: jpeg|raw (default: jpeg)\n"
        << "  --jpeg-quality <1..100>    Baseline JPEG quality when --image-format jpeg (default: 80)\n"
        << "  --mcap-compression <alg>   MCAP v1.0 chunk compression: lz4|none (default: lz4)\n"
        << "  --mcap-dir <dir>           Restrict API MCAP recordings to this directory\n"
        << "  --mcap-out <path.mcap>     Record all visualization streams to an MCAP v1.0 file\n"
        << "  --observer-only            Attach as passive ClientRole::kObserver (never steals advancing role)\n"
        << "  --steps <N>                Number of steps to run (default: 0 = run until SIGINT)\n"
        << "  --rate-hz <Hz>             Pacing rate in Hz for interactive loop (default: 20)\n"
        << "  --config <path>            Load run.yaml on gs_sim_server before stepping (IPC mode)\n"
        << "  --no-shm                   Disable POSIX shared memory ring even over UDS\n"
        << "  --connect-timeout-ms <ms>  IPC connection timeout in ms (default: 5000)\n"
        << "  --help                     Show this help message\n";
}

struct PendingPresetOp {
    std::string preset;
    bool done = false;
    bool ok = false;
    std::string message;
};

struct BridgeControlState {
    std::mutex mu;
    std::condition_variable cv;
    bool paused = false;
    uint32_t pending_single_steps = 0;
    bool reset_requested = false;
    std::string weather_preset = "day";
    std::string allowed_mcap_dir;
    std::string mcap_compression = "lz4";
    std::shared_ptr<PendingPresetOp> pending_preset;

    std::unique_ptr<gs::viz::McapWriter> mcap;
    std::string latest_mcap_path;
    std::string last_finalized_mcap_path;
    uint32_t mcap_counter = 0;
};

bool HasNoSymlinkComponents(const std::filesystem::path& base,
                            const std::filesystem::path& rel,
                            std::string* err_out) {
    if (rel.empty()) {
        if (err_out) *err_out = "invalid mcap_path";
        return false;
    }
    std::filesystem::path cur = base;
    for (const auto& part : rel) {
        const std::string ps = part.string();
        if (ps.empty() || ps == "." || ps == "..") {
            if (err_out) *err_out = "invalid mcap_path component";
            return false;
        }
        cur /= part;
        std::error_code ec;
        const auto st = std::filesystem::symlink_status(cur, ec);
        if (ec && ec != std::errc::no_such_file_or_directory) {
            if (err_out) *err_out = "failed to inspect mcap_path component";
            return false;
        }
        if (std::filesystem::is_symlink(st)) {
            if (err_out) *err_out = "symlinks are not allowed in mcap_path";
            return false;
        }
    }
    return true;
}

std::string StripTrailingSlashes(std::string s) {
    while (s.size() > 1u && s.back() == '/') {
        s.pop_back();
    }
    return s;
}

// Defense-in-depth validation for mcap_path before opening McapWriter.
bool ValidateMcapRecordingPath(const std::string& raw_path,
                               const std::string& allowed_mcap_dir,
                               bool enforce_containment,
                               std::string* resolved_out,
                               std::string* err_out) {
    if (raw_path.empty()) {
        if (err_out) *err_out = "empty mcap_path";
        return false;
    }
    for (unsigned char c : raw_path) {
        if (c < 0x20u || c == 0x7Fu || c == '"' || c == '\'' || c == '\\') {
            if (err_out) *err_out = "invalid characters in mcap_path";
            return false;
        }
    }
    if (raw_path.find("..") != std::string::npos || raw_path == ".") {
        if (err_out) *err_out = "path traversal not allowed in mcap_path";
        return false;
    }

    const bool has_slash = (raw_path.find('/') != std::string::npos);

    if (allowed_mcap_dir.empty()) {
        if (enforce_containment && has_slash) {
            if (err_out) *err_out = "directory separators not allowed in mcap_path";
            return false;
        }
        std::error_code ec;
        const auto st = std::filesystem::symlink_status(raw_path, ec);
        if (ec && ec != std::errc::no_such_file_or_directory) {
            if (err_out) *err_out = "failed to inspect mcap_path";
            return false;
        }
        if (std::filesystem::is_symlink(st)) {
            if (err_out) *err_out = "symlinks are not allowed in mcap_path";
            return false;
        }
        if (resolved_out) *resolved_out = raw_path;
        return true;
    }

    // With allowed_mcap_dir configured, fail CLOSED on any canonicalization or containment error.
    std::error_code ec;
    const std::filesystem::path base_dir = std::filesystem::weakly_canonical(allowed_mcap_dir, ec);
    if (ec || base_dir.empty()) {
        if (err_out) *err_out = "failed to canonicalize allowed_mcap_dir";
        return false;
    }

    std::filesystem::path candidate;
    if (!has_slash) {
        candidate = base_dir / raw_path;
    } else if (raw_path.front() == '/') {
        candidate = std::filesystem::path(raw_path);
    } else {
        if (err_out) *err_out = "relative directory paths not allowed in mcap_path";
        return false;
    }

    const std::string base_str = StripTrailingSlashes(base_dir.generic_string());
    const std::string base_prefix = (base_str == "/") ? "/" : (base_str + "/");

    // Walk every component from base_dir (or allowed_mcap_dir) down candidate BEFORE
    // canonicalization so symlinks pointing either inside or outside (including dangling
    // symlinks) are rejected consistently with WebConsoleServer.
    if (!has_slash) {
        if (!HasNoSymlinkComponents(base_dir, std::filesystem::path(raw_path), err_out)) {
            return false;
        }
    } else {
        const std::filesystem::path cand_norm = candidate.lexically_normal();
        const std::string cand_str = cand_norm.generic_string();
        const std::filesystem::path allowed_norm =
            std::filesystem::path(allowed_mcap_dir).lexically_normal();
        const std::string allowed_str = StripTrailingSlashes(allowed_norm.generic_string());
        const std::string allowed_prefix = (allowed_str == "/") ? "/" : (allowed_str + "/");

        if (cand_str.size() > base_prefix.size() &&
            cand_str.compare(0, base_prefix.size(), base_prefix) == 0) {
            if (!HasNoSymlinkComponents(base_dir, cand_norm.lexically_relative(base_dir),
                                        err_out)) {
                return false;
            }
        } else if (cand_str.size() > allowed_prefix.size() &&
                   cand_str.compare(0, allowed_prefix.size(), allowed_prefix) == 0) {
            if (!HasNoSymlinkComponents(allowed_norm, cand_norm.lexically_relative(allowed_norm),
                                        err_out)) {
                return false;
            }
        }
    }

    ec.clear();
    const std::filesystem::path resolved = std::filesystem::weakly_canonical(candidate, ec);
    if (ec || resolved.empty()) {
        if (err_out) *err_out = "failed to canonicalize mcap_path";
        return false;
    }

    const std::string res_str = resolved.generic_string();
    if (res_str.size() <= base_prefix.size() ||
        res_str.compare(0, base_prefix.size(), base_prefix) != 0) {
        if (err_out) *err_out = "mcap_path is outside allowed_mcap_dir";
        return false;
    }
    if (!HasNoSymlinkComponents(base_dir, resolved.lexically_relative(base_dir), err_out)) {
        return false;
    }
    const std::string fname = resolved.filename().string();
    if (fname.empty() || fname == "." || fname == "..") {
        if (err_out) *err_out = "invalid mcap_path filename";
        return false;
    }
    if (resolved_out) *resolved_out = resolved.string();
    return true;
}

bool StartMcapRecordingLocked(BridgeControlState& st,
                              const std::string& requested_path,
                              gs::viz::WebConsoleServer& console,
                              std::string* err_out,
                              bool enforce_containment = true) {
    std::string candidate = requested_path;
    if (candidate.empty()) {
        ++st.mcap_counter;
        candidate = "gs_sim_recording_" + std::to_string(st.mcap_counter) + ".mcap";
    }

    std::string validated_path;
    if (!ValidateMcapRecordingPath(candidate, st.allowed_mcap_dir, enforce_containment,
                                   &validated_path, err_out)) {
        return false;
    }

    if (st.mcap && st.mcap->IsOpen()) {
        st.mcap->Close();
        if (!st.latest_mcap_path.empty()) {
            st.last_finalized_mcap_path = st.latest_mcap_path;
        }
    }

    gs::viz::McapWriterOptions opts{};
    opts.use_chunks = true;
    opts.compression = st.mcap_compression;

    auto writer = std::make_unique<gs::viz::McapWriter>();
    if (!writer->Open(validated_path, opts)) {
        if (err_out) *err_out = "failed to open MCAP file: " + validated_path;
        return false;
    }
    st.mcap = std::move(writer);
    st.latest_mcap_path = validated_path;
    console.SetMcapDownloadPath(validated_path);
    return true;
}

void StopMcapRecordingLocked(BridgeControlState& st, gs::viz::WebConsoleServer& console) {
    if (st.mcap && st.mcap->IsOpen()) {
        st.mcap->Close();
        if (!st.latest_mcap_path.empty()) {
            st.last_finalized_mcap_path = st.latest_mcap_path;
        }
    }
    if (!st.latest_mcap_path.empty()) {
        console.SetMcapDownloadPath(st.latest_mcap_path);
    }
}

std::string GearRequestToString(uint8_t gear) {
    switch (static_cast<gs::GearRequest>(gear)) {
        case gs::GearRequest::kPark: return "P";
        case gs::GearRequest::kReverse: return "R";
        case gs::GearRequest::kNeutral: return "N";
        case gs::GearRequest::kDrive: return "D";
        case gs::GearRequest::kNone:
        default: return "D";
    }
}

void RenderSyntheticCamera(const std::string& preset,
                           uint64_t step,
                           double steer_rad,
                           double lead_dist_m,
                           gs::viz::RawImageFrame* out) {
    constexpr uint32_t kW = 160;
    constexpr uint32_t kH = 90;
    out->frame_id = "camera_front";
    out->width = kW;
    out->height = kH;
    out->encoding = "rgb8";
    out->step = kW * 3u;
    out->data.resize(static_cast<size_t>(kW) * kH * 3u);

    // Sky & road palette tuned per weather preset
    uint8_t sky_top[3] = {55, 130, 220};
    uint8_t sky_bot[3] = {170, 210, 245};
    uint8_t road_col[3] = {58, 62, 68};
    if (preset == "wet") {
        sky_top[0] = 65; sky_top[1] = 78; sky_top[2] = 95;
        sky_bot[0] = 125; sky_bot[1] = 138; sky_bot[2] = 152;
        road_col[0] = 36; road_col[1] = 44; road_col[2] = 54;
    } else if (preset == "sunset") {
        sky_top[0] = 58; sky_top[1] = 45; sky_top[2] = 105;
        sky_bot[0] = 240; sky_bot[1] = 135; sky_bot[2] = 75;
        road_col[0] = 55; road_col[1] = 48; road_col[2] = 52;
    } else if (preset == "night") {
        sky_top[0] = 8; sky_top[1] = 12; sky_top[2] = 26;
        sky_bot[0] = 22; sky_bot[1] = 28; sky_bot[2] = 46;
        road_col[0] = 24; road_col[1] = 26; road_col[2] = 32;
    }

    const uint32_t horizon = kH / 2u;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            uint8_t r = 0, g = 0, b = 0;
            if (y < horizon) {
                const double t = static_cast<double>(y) / static_cast<double>(horizon);
                r = static_cast<uint8_t>(sky_top[0] + t * (sky_bot[0] - sky_top[0]));
                g = static_cast<uint8_t>(sky_top[1] + t * (sky_bot[1] - sky_top[1]));
                b = static_cast<uint8_t>(sky_top[2] + t * (sky_bot[2] - sky_top[2]));
            } else {
                const double v = static_cast<double>(y - horizon) / static_cast<double>(kH - horizon);
                const double center_x = static_cast<double>(kW) * 0.5 - steer_rad * 45.0 * (1.0 - v);
                const double half_road = 14.0 + v * 62.0;
                const double dx = std::abs(static_cast<double>(x) - center_x);

                if (dx < half_road) {
                    r = road_col[0];
                    g = road_col[1];
                    b = road_col[2];
                    // Wet specular sheen near road center
                    if (preset == "wet" && dx < half_road * 0.45) {
                        r = static_cast<uint8_t>(std::min(255, static_cast<int>(r) + 22));
                        g = static_cast<uint8_t>(std::min(255, static_cast<int>(g) + 26));
                        b = static_cast<uint8_t>(std::min(255, static_cast<int>(b) + 34));
                    }
                    // Dashed center lane line
                    const bool dash = ((static_cast<uint32_t>(y + step * 3u) / 8u) % 2u) == 0u;
                    if (dash && dx < 1.5 + v * 1.5) {
                        r = 235; g = 230; b = 180;
                    }
                    // Solid shoulder lines
                    if (std::abs(dx - half_road * 0.92) < 1.5) {
                        r = 220; g = 220; b = 220;
                    }
                } else {
                    // Roadside grass / sidewalk
                    r = preset == "night" ? 16u : 45u;
                    g = preset == "night" ? 24u : 82u;
                    b = preset == "night" ? 18u : 42u;
                }
            }
            const size_t idx = (static_cast<size_t>(y) * kW + x) * 3u;
            out->data[idx] = r;
            out->data[idx + 1] = g;
            out->data[idx + 2] = b;
        }
    }

    // Draw lead vehicle bounding box silhouette in perspective
    const double scale = std::max(0.25, std::min(1.4, 22.0 / std::max(8.0, lead_dist_m)));
    const int box_w = static_cast<int>(26.0 * scale);
    const int box_h = static_cast<int>(16.0 * scale);
    const int cx = static_cast<int>(kW / 2);
    const int by = static_cast<int>(horizon + 4 + 14.0 * scale);
    for (int y = std::max(0, by - box_h); y < std::min<int>(kH, by); ++y) {
        for (int x = std::max(0, cx - box_w / 2); x < std::min<int>(kW, cx + box_w / 2); ++x) {
            const size_t idx = (static_cast<size_t>(y) * kW + static_cast<size_t>(x)) * 3u;
            const bool taillight = (y > by - box_h / 2) && (y < by - box_h / 4) &&
                                   (std::abs(x - cx) > box_w / 3);
            if (taillight) {
                out->data[idx] = 245;
                out->data[idx + 1] = 35;
                out->data[idx + 2] = 35;
            } else {
                out->data[idx] = 48;
                out->data[idx + 1] = 110;
                out->data[idx + 2] = 195;
            }
        }
    }
}

void BuildDemoPointCloud(uint64_t ts_ns,
                         double lead_dx,
                         double oncoming_dx,
                         gs::viz::PointCloudFrame* cloud) {
    cloud->timestamp_ns = ts_ns;
    cloud->frame_id = "lidar_top";
    cloud->points.clear();
    cloud->points.reserve(720);

    // 16 rings across 45 azimuth bins on road + buildings + NPC returns
    constexpr int kAzBins = 45;
    constexpr int kRings = 16;
    for (int a = 0; a < kAzBins; ++a) {
        const double az = (static_cast<double>(a) / kAzBins) * 2.0 * gs::kPiD;
        const double ca = std::cos(az);
        const double sa = std::sin(az);
        for (int r = 0; r < kRings; ++r) {
            const double elev_deg = -15.0 + static_cast<double>(r) * 1.4;
            const double elev = elev_deg * gs::kPiD / 180.0;
            double dist = 42.0;
            float intensity = 0.35f;

            if (elev < -0.02) {
                // Ground plane at z = -1.85m relative to roof lidar
                dist = std::min(55.0, -1.85 / std::sin(elev));
                intensity = (std::abs(dist * sa) < 4.5) ? 0.25f : 0.45f;
            } else {
                // Urban roadside building facades at |y| = 14m
                if (std::abs(sa) > 0.12) {
                    dist = std::min(60.0, 14.0 / std::abs(sa));
                    intensity = 0.72f;
                }
            }

            // Intersect lead vehicle in front (+x)
            if (ca > 0.92 && std::abs(lead_dx * sa) < 1.1 && elev_deg > -10.0 && elev_deg < 2.0) {
                dist = std::min(dist, std::max(4.0, lead_dx - 2.2));
                intensity = 0.95f;
            }
            // Intersect oncoming SUV in adjacent lane (+y = 3.6m)
            if (oncoming_dx > 2.0 && oncoming_dx < 45.0) {
                const double dy = 3.6;
                const double target_az = std::atan2(dy, oncoming_dx);
                if (std::abs(az - target_az) < 0.08 && elev_deg > -9.0 && elev_deg < 2.5) {
                    dist = std::min(dist, std::hypot(oncoming_dx, dy) - 2.0);
                    intensity = 0.90f;
                }
            }

            gs::viz::LidarPointXYZI pt{};
            pt.x = static_cast<float>(dist * std::cos(elev) * ca);
            pt.y = static_cast<float>(dist * std::cos(elev) * sa);
            pt.z = static_cast<float>(dist * std::sin(elev));
            pt.intensity = intensity;
            cloud->points.push_back(pt);
        }
    }
}

struct VizStreamOptions {
    bool use_jpeg = true;
    int jpeg_quality = 80;
};

struct StepSensorBatch {
    std::map<std::string, gs::viz::RawImageFrame> cameras;
    std::map<std::string, gs::viz::PointCloudFrame> lidars;
    std::map<std::string, std::pair<gs::viz::SceneUpdateFrame, gs::viz::PointCloudFrame>> radars;
    std::map<std::string, gs::viz::ImuFrame> imus;
    std::map<std::string, gs::viz::LocationFixFrame> gnsses;
    bool has_gt = false;
    uint64_t gt_ts_ns = 0;
    gs::WireGroundTruthPayload gt_payload{};

    void Clear() {
        cameras.clear();
        lidars.clear();
        radars.clear();
        imus.clear();
        gnsses.clear();
        has_gt = false;
        gt_ts_ns = 0;
        gt_payload = gs::WireGroundTruthPayload{};
    }
};

struct PendingTopicPayload {
    std::string topic;
    std::string schema_name;
    const std::string* schema_json = nullptr;
    uint64_t ts_ns = 0;
    std::string json_payload;
};

uint32_t EnsureWsChannel(gs::viz::FoxgloveWsServer& ws,
                         const std::string& topic,
                         const std::string& schema_name,
                         const std::string& schema_json) {
    uint32_t cid = ws.FindChannelByTopic(topic);
    if (cid == 0u) {
        cid = ws.AddChannel(topic, "json", schema_name, schema_json, "jsonschema");
    }
    return cid;
}

uint16_t EnsureMcapChannel(gs::viz::McapWriter& mcap,
                           const std::string& topic,
                           const std::string& schema_name,
                           const std::string& schema_json) {
    uint16_t cid = mcap.FindChannelByTopic(topic);
    if (cid == 0u) {
        const uint16_t sid = mcap.EnsureSchema(schema_name, "jsonschema", schema_json);
        if (sid != 0u) {
            cid = mcap.RegisterChannel(sid, topic, "json", {{"source", "gs-sim"}});
        }
    }
    return cid;
}

void PublishBatchToViz(BridgeControlState& st,
                       gs::viz::FoxgloveWsServer& ws,
                       gs::viz::WebConsoleServer& console,
                       const gs::viz::SensorCalibrationRegistry& calib,
                       const VizStreamOptions& stream_opts,
                       uint32_t seq,
                       uint64_t ts_ns,
                       const StepSensorBatch& batch,
                       const gs::viz::SceneUpdateFrame& scene,
                       const gs::viz::FrameTransformsFrame& tf,
                       const gs::viz::TelemetryFrame& telem,
                       const gs::viz::ConsoleStatusSnapshot& status_in) {
    ws.BroadcastTime(ts_ns);

    std::vector<PendingTopicPayload> outbound;
    outbound.reserve(8u + batch.cameras.size() * 2u + batch.lidars.size() +
                     batch.radars.size() * 2u + batch.imus.size() + batch.gnsses.size() * 2u);

    auto push_msg = [&](const std::string& topic,
                        const std::string& schema_name,
                        const std::string& schema_json,
                        uint64_t msg_ts,
                        std::string payload) {
        outbound.push_back(PendingTopicPayload{
            topic, schema_name, &schema_json, msg_ts, std::move(payload)});
    };

    // Core visualization topics
    push_msg("/tf", "foxglove.FrameTransforms", gs::viz::FoxgloveFrameTransformsSchemaJson(),
             ts_ns, gs::viz::BuildFrameTransformsJson(tf).dump());
    push_msg("/scene/entities", "foxglove.SceneUpdate", gs::viz::FoxgloveSceneUpdateSchemaJson(),
             ts_ns, gs::viz::BuildSceneUpdateJson(scene).dump());
    push_msg("/gs_sim/telemetry", "gs_sim.Telemetry", gs::viz::GsSimTelemetrySchemaJson(),
             ts_ns, gs::viz::BuildTelemetryJson(telem).dump());

    // Live 3D GroundTruth Bounding Boxes (/perception/gt_objects)
    if (batch.has_gt) {
        const uint64_t gt_ts = batch.gt_ts_ns > 0 ? batch.gt_ts_ns : ts_ns;
        const auto gt_scene = gs::viz::BuildGroundTruthSceneUpdate(gt_ts, batch.gt_payload, "map");
        push_msg("/perception/gt_objects", "foxglove.SceneUpdate",
                 gs::viz::FoxgloveSceneUpdateSchemaJson(), gt_ts,
                 gs::viz::BuildSceneUpdateJson(gt_scene).dump());
    }

    // All Cameras: JPEG compressed (or BT.709-converted RawImage) + CameraCalibration
    for (const auto& kv : batch.cameras) {
        const std::string& sensor_id = kv.first;
        const auto& raw = kv.second;
        const uint64_t cam_ts = raw.timestamp_ns > 0 ? raw.timestamp_ns : ts_ns;

        if (stream_opts.use_jpeg) {
            gs::viz::CompressedImageFrame comp{};
            if (gs::viz::CompressRawImageToJpeg(raw, stream_opts.jpeg_quality, &comp)) {
                push_msg("/camera/" + sensor_id + "/image_compressed",
                         "foxglove.CompressedImage",
                         gs::viz::FoxgloveCompressedImageSchemaJson(),
                         cam_ts,
                         gs::viz::BuildCompressedImageJson(comp).dump());
            }
        } else {
            push_msg("/camera/" + sensor_id + "/image_raw",
                     "foxglove.RawImage",
                     gs::viz::FoxgloveRawImageSchemaJson(),
                     cam_ts,
                     gs::viz::BuildRawImageJson(raw).dump());
        }

        const auto cal = calib.BuildCameraCalibration(sensor_id, cam_ts, raw.width, raw.height);
        push_msg("/camera/" + sensor_id + "/camera_info",
                 "foxglove.CameraCalibration",
                 gs::viz::FoxgloveCameraCalibrationSchemaJson(),
                 cam_ts,
                 gs::viz::BuildCameraCalibrationJson(cal).dump());
    }

    // All LiDARs
    for (const auto& kv : batch.lidars) {
        const std::string& sensor_id = kv.first;
        const auto& pc = kv.second;
        const uint64_t lts = pc.timestamp_ns > 0 ? pc.timestamp_ns : ts_ns;
        push_msg("/lidar/" + sensor_id + "/points",
                 "foxglove.PointCloud",
                 gs::viz::FoxglovePointCloudSchemaJson(),
                 lts,
                 gs::viz::BuildPointCloudJson(pc).dump());
    }

    // All Radars (3D sphere/velocity-arrow SceneUpdate + PointCloud)
    for (const auto& kv : batch.radars) {
        const std::string& sensor_id = kv.first;
        const auto& rscene = kv.second.first;
        const auto& rcloud = kv.second.second;
        const uint64_t rts = rscene.timestamp_ns > 0 ? rscene.timestamp_ns : ts_ns;
        push_msg("/radar/" + sensor_id + "/detections",
                 "foxglove.SceneUpdate",
                 gs::viz::FoxgloveSceneUpdateSchemaJson(),
                 rts,
                 gs::viz::BuildSceneUpdateJson(rscene).dump());
        push_msg("/radar/" + sensor_id + "/points",
                 "foxglove.PointCloud",
                 gs::viz::FoxglovePointCloudSchemaJson(),
                 rts,
                 gs::viz::BuildPointCloudJson(rcloud).dump());
    }

    // All IMUs (6-DOF accel + gyro)
    for (const auto& kv : batch.imus) {
        const std::string& sensor_id = kv.first;
        const auto& imu = kv.second;
        const uint64_t its = imu.timestamp_ns > 0 ? imu.timestamp_ns : ts_ns;
        push_msg("/imu/" + sensor_id,
                 "gs_sim.Imu",
                 gs::viz::GsSimImuSchemaJson(),
                 its,
                 gs::viz::BuildImuJson(imu).dump());
    }

    // All GNSS (foxglove.LocationFix + velocity/fix telemetry JSON)
    for (const auto& kv : batch.gnsses) {
        const std::string& sensor_id = kv.first;
        const auto& fix = kv.second;
        const uint64_t gts = fix.timestamp_ns > 0 ? fix.timestamp_ns : ts_ns;
        push_msg("/gnss/" + sensor_id,
                 "foxglove.LocationFix",
                 gs::viz::FoxgloveLocationFixSchemaJson(),
                 gts,
                 gs::viz::BuildLocationFixJson(fix).dump());
        push_msg("/gnss/" + sensor_id + "/telemetry",
                 "gs_sim.GnssTelemetry",
                 gs::viz::GsSimGnssTelemetrySchemaJson(),
                 gts,
                 gs::viz::BuildGnssTelemetryJson(fix).dump());
    }

    // Stream live over Foxglove WebSocket (dynamic per-sensor channel advertisement)
    for (const auto& item : outbound) {
        const uint32_t ws_cid =
            EnsureWsChannel(ws, item.topic, item.schema_name, *item.schema_json);
        if (ws_cid != 0u) {
            ws.BroadcastJson(ws_cid, item.ts_ns, item.json_payload);
        }
    }

    // Record to MCAP if active
    gs::viz::ConsoleStatusSnapshot status = status_in;
    status.ws_port = ws.BoundPort();
    status.ws_clients = ws.ClientCount();
    {
        std::lock_guard<std::mutex> lk(st.mu);
        if (st.mcap && st.mcap->IsOpen()) {
            for (const auto& item : outbound) {
                const uint16_t mcap_cid =
                    EnsureMcapChannel(*st.mcap, item.topic, item.schema_name, *item.schema_json);
                if (mcap_cid != 0u) {
                    st.mcap->WriteJsonMessage(mcap_cid, seq, item.ts_ns, item.json_payload);
                }
            }
            status.recording_mcap = true;
            status.mcap_path = st.mcap->FilePath();
            status.mcap_messages = st.mcap->MessageCount();
            status.mcap_bytes = st.mcap->BytesWritten();
        } else {
            status.recording_mcap = false;
            status.mcap_path = st.latest_mcap_path;
            status.mcap_messages = st.mcap ? st.mcap->MessageCount() : 0;
            status.mcap_bytes = st.mcap ? st.mcap->BytesWritten() : 0;
        }
    }

    console.UpdateStatus(status);
}

gs::viz::VizSensorType MapIpcSensorKindToViz(gs::ipc::IpcSensorKind kind) {
    switch (kind) {
        case gs::ipc::IpcSensorKind::kCamera: return gs::viz::VizSensorType::kCamera;
        case gs::ipc::IpcSensorKind::kLidar: return gs::viz::VizSensorType::kLidar;
        case gs::ipc::IpcSensorKind::kRadar: return gs::viz::VizSensorType::kRadar;
        case gs::ipc::IpcSensorKind::kImu: return gs::viz::VizSensorType::kImu;
        case gs::ipc::IpcSensorKind::kGnss: return gs::viz::VizSensorType::kGnss;
        default: return gs::viz::VizSensorType::kUnknown;
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string uds_path;
    std::string tcp_spec;
    std::string config_path;
    std::string mcap_out_path;
    std::string bind_address = "127.0.0.1";
    std::string auth_token;
    std::string mcap_dir;
    std::string image_format = "jpeg";
    std::string mcap_compression = "lz4";
    int jpeg_quality = 80;
    bool demo_mode = false;
    bool observer_only = false;
    bool disable_shm = false;
    uint16_t ws_port = 8765;
    uint16_t http_port = 8080;
    uint64_t max_steps = 0;  // 0 = run until SIGINT
    double rate_hz = 20.0;
    int connect_timeout_ms = 5000;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto require_val = [&](const std::string& flag) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Error: missing value for " << flag << "\n";
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            PrintUsage(argv[0]);
            return 0;
        } else if (arg == "--uds") {
            const char* v = require_val(arg);
            if (!v) return 2;
            uds_path = v;
        } else if (arg == "--tcp") {
            const char* v = require_val(arg);
            if (!v) return 2;
            tcp_spec = v;
        } else if (arg == "--demo-mode") {
            demo_mode = true;
        } else if (arg == "--bind") {
            const char* v = require_val(arg);
            if (!v) return 2;
            bind_address = v;
        } else if (arg == "--auth-token") {
            const char* v = require_val(arg);
            if (!v) return 2;
            auth_token = v;
        } else if (arg == "--image-format") {
            const char* v = require_val(arg);
            if (!v) return 2;
            image_format = v;
            if (image_format != "jpeg" && image_format != "raw") {
                std::cerr << "Error: --image-format must be 'jpeg' or 'raw'\n";
                return 2;
            }
        } else if (arg == "--jpeg-quality") {
            const char* v = require_val(arg);
            if (!v) return 2;
            long q = std::strtol(v, nullptr, 10);
            if (q < 1 || q > 100) {
                std::cerr << "Error: --jpeg-quality must be in [1, 100]\n";
                return 2;
            }
            jpeg_quality = static_cast<int>(q);
        } else if (arg == "--mcap-compression") {
            const char* v = require_val(arg);
            if (!v) return 2;
            mcap_compression = v;
            if (mcap_compression != "lz4" && mcap_compression != "none") {
                std::cerr << "Error: --mcap-compression must be 'lz4' or 'none'\n";
                return 2;
            }
        } else if (arg == "--mcap-dir") {
            const char* v = require_val(arg);
            if (!v) return 2;
            mcap_dir = v;
        } else if (arg == "--observer-only") {
            observer_only = true;
        } else if (arg == "--ws-port") {
            const char* v = require_val(arg);
            if (!v) return 2;
            long p = std::strtol(v, nullptr, 10);
            if (p < 0 || p > 65535) {
                std::cerr << "Error: invalid --ws-port\n";
                return 2;
            }
            ws_port = static_cast<uint16_t>(p);
        } else if (arg == "--http-port") {
            const char* v = require_val(arg);
            if (!v) return 2;
            long p = std::strtol(v, nullptr, 10);
            if (p < 0 || p > 65535) {
                std::cerr << "Error: invalid --http-port\n";
                return 2;
            }
            http_port = static_cast<uint16_t>(p);
        } else if (arg == "--mcap-out") {
            const char* v = require_val(arg);
            if (!v) return 2;
            mcap_out_path = v;
        } else if (arg == "--steps") {
            const char* v = require_val(arg);
            if (!v) return 2;
            long n = std::strtol(v, nullptr, 10);
            if (n < 0) {
                std::cerr << "Error: --steps must be >= 0\n";
                return 2;
            }
            max_steps = static_cast<uint64_t>(n);
        } else if (arg == "--rate-hz") {
            const char* v = require_val(arg);
            if (!v) return 2;
            rate_hz = std::strtod(v, nullptr);
            if (!std::isfinite(rate_hz) || rate_hz <= 0.0) rate_hz = 20.0;
        } else if (arg == "--config") {
            const char* v = require_val(arg);
            if (!v) return 2;
            config_path = v;
        } else if (arg == "--no-shm") {
            disable_shm = true;
        } else if (arg == "--connect-timeout-ms") {
            const char* v = require_val(arg);
            if (!v) return 2;
            connect_timeout_ms = static_cast<int>(std::strtol(v, nullptr, 10));
            if (connect_timeout_ms <= 0) connect_timeout_ms = 5000;
        } else {
            std::cerr << "Error: unknown argument: " << arg << "\n";
            PrintUsage(argv[0]);
            return 2;
        }
    }

    const int mode_count =
        (!uds_path.empty() ? 1 : 0) + (!tcp_spec.empty() ? 1 : 0) + (demo_mode ? 1 : 0);
    if (mode_count != 1) {
        std::cerr << "Error: specify exactly one of --uds <path>, --tcp <host:port>, or --demo-mode\n";
        PrintUsage(argv[0]);
        return 2;
    }
    if (demo_mode && observer_only) {
        std::cerr << "Error: --observer-only is only valid in IPC mode (--uds or --tcp)\n";
        return 2;
    }

    VizStreamOptions stream_opts{};
    stream_opts.use_jpeg = (image_format == "jpeg");
    stream_opts.jpeg_quality = jpeg_quality;

    std::signal(SIGINT, HandleSignal);
    std::signal(SIGTERM, HandleSignal);

    // 1. Start Foxglove WebSocket server & Web Control Console (bound to 127.0.0.1 by default)
    gs::viz::FoxgloveWsServer ws_server("gs-sim");
    if (!auth_token.empty()) {
        ws_server.SetAuthToken(auth_token);
    }
    // Pre-register core Foxglove channels; per-sensor channels are registered dynamically
    // upon SubscribeAck / first sample so multi-camera, multi-LiDAR, radar, IMU, GNSS, and
    // 3D GT topics are advertised accurately without stale hardcoded single-sensor topics.
    EnsureWsChannel(ws_server, "/tf", "foxglove.FrameTransforms",
                    gs::viz::FoxgloveFrameTransformsSchemaJson());
    EnsureWsChannel(ws_server, "/scene/entities", "foxglove.SceneUpdate",
                    gs::viz::FoxgloveSceneUpdateSchemaJson());
    EnsureWsChannel(ws_server, "/gs_sim/telemetry", "gs_sim.Telemetry",
                    gs::viz::GsSimTelemetrySchemaJson());
    if (!ws_server.Start(ws_port, bind_address)) {
        std::cerr << "[gs_sim_viz_bridge] Failed to bind Foxglove WebSocket on "
                  << bind_address << ":" << ws_port << "\n";
        return 1;
    }

    gs::viz::WebConsoleServer web_console;
    if (!auth_token.empty()) {
        web_console.SetAuthToken(auth_token);
    }
    if (!mcap_dir.empty()) {
        web_console.SetAllowedMcapDir(mcap_dir);
    }
    if (!web_console.Start(http_port, bind_address)) {
        std::cerr << "[gs_sim_viz_bridge] Failed to bind Web Control Console on "
                  << bind_address << ":" << http_port << "\n";
        ws_server.Stop();
        return 1;
    }

    BridgeControlState ctrl;
    ctrl.allowed_mcap_dir = mcap_dir;
    ctrl.mcap_compression = (mcap_compression == "none") ? "" : mcap_compression;
    if (!mcap_out_path.empty()) {
        std::string err;
        std::lock_guard<std::mutex> lk(ctrl.mu);
        const bool enforce_dir = !ctrl.allowed_mcap_dir.empty();
        if (!StartMcapRecordingLocked(ctrl, mcap_out_path, web_console, &err, enforce_dir)) {
            std::cerr << "[gs_sim_viz_bridge] " << err << "\n";
            web_console.Stop();
            ws_server.Stop();
            return 1;
        }
    }

    // Flush active MCAP writer safely before GET /api/mcap downloads; never serve an
    // unfinalized file while actively recording.
    web_console.SetMcapDownloadPrepareCallback(
        [&](std::string* path_out, std::string* err_out) -> bool {
            std::lock_guard<std::mutex> lk(ctrl.mu);
            if (ctrl.mcap && ctrl.mcap->IsOpen()) {
                ctrl.mcap->Flush();
                if (!ctrl.last_finalized_mcap_path.empty()) {
                    if (path_out) *path_out = ctrl.last_finalized_mcap_path;
                    return true;
                }
                if (err_out) {
                    *err_out =
                        "MCAP recording is active (flushed); stop recording before downloading";
                }
                return false;
            }
            if (ctrl.latest_mcap_path.empty()) {
                if (err_out) *err_out = "no finalized MCAP recording available";
                return false;
            }
            if (path_out) *path_out = ctrl.latest_mcap_path;
            return true;
        });

    web_console.SetControlCallback([&](const gs::viz::ConsoleControlRequest& req)
                                       -> gs::viz::ConsoleControlResponse {
        if (req.action == "start_record") {
            std::lock_guard<std::mutex> lk(ctrl.mu);
            if (g_shutdown_requested.load()) {
                return {false, "bridge shutting down", {}};
            }
            std::string err;
            const std::string target = !req.mcap_path.empty() ? req.mcap_path : mcap_out_path;
            if (!StartMcapRecordingLocked(ctrl, target, web_console, &err,
                                          /*enforce_containment=*/true)) {
                return {false, err, {}};
            }
            return {true, "MCAP recording started: " + ctrl.latest_mcap_path,
                    {{"mcap_path", ctrl.latest_mcap_path}}};
        }
        if (req.action == "stop_record") {
            std::lock_guard<std::mutex> lk(ctrl.mu);
            StopMcapRecordingLocked(ctrl, web_console);
            return {true, "MCAP recording stopped", {{"mcap_path", ctrl.latest_mcap_path}}};
        }

        if (observer_only) {
            return {false,
                    "control action '" + req.action + "' disabled in --observer-only mode",
                    {}};
        }

        if (req.action == "play") {
            std::lock_guard<std::mutex> lk(ctrl.mu);
            ctrl.paused = false;
            return {true, "simulation resumed", {{"state", "Running"}}};
        } else if (req.action == "pause") {
            std::lock_guard<std::mutex> lk(ctrl.mu);
            ctrl.paused = true;
            return {true, "simulation paused", {{"state", "Paused"}}};
        } else if (req.action == "step") {
            std::lock_guard<std::mutex> lk(ctrl.mu);
            ctrl.paused = true;
            ctrl.pending_single_steps += 1;
            return {true, "single step queued", {{"pending_steps", ctrl.pending_single_steps}}};
        } else if (req.action == "reset") {
            std::lock_guard<std::mutex> lk(ctrl.mu);
            ctrl.reset_requested = true;
            return {true, "reset requested", {}};
        } else if (req.action == "set_preset") {
            if (req.preset != "day" && req.preset != "wet" && req.preset != "sunset" &&
                req.preset != "night") {
                return {false, "unsupported preset (use day/wet/sunset/night)", {}};
            }
            if (demo_mode) {
                std::lock_guard<std::mutex> lk(ctrl.mu);
                ctrl.weather_preset = req.preset;
                return {true, "weather preset set to " + req.preset,
                        {{"weather_preset", req.preset}}};
            }
            // In IPC advancing mode, forward set_preset synchronously to gs_sim_server
            // and return the server's actual verdict (never silently lie).
            auto op = std::make_shared<PendingPresetOp>();
            op->preset = req.preset;
            std::unique_lock<std::mutex> lk(ctrl.mu);
            if (g_shutdown_requested.load()) {
                return {false, "bridge shutting down", {}};
            }
            ctrl.pending_preset = op;
            ctrl.cv.wait_for(lk, std::chrono::milliseconds(3000),
                             [&]() { return op->done || g_shutdown_requested.load(); });
            if (!op->done) {
                if (ctrl.pending_preset == op) ctrl.pending_preset.reset();
                return {false,
                        g_shutdown_requested.load()
                            ? "bridge shutting down"
                            : "timed out forwarding set_preset to gs_sim_server",
                        {}};
            }
            if (!op->ok) {
                return {false, op->message.empty() ? "server rejected set_preset" : op->message,
                        {}};
            }
            return {true, "weather preset set to " + req.preset,
                    {{"weather_preset", req.preset}}};
        }
        return {false, "unknown action: " + req.action, {}};
    });

    const std::string ws_bind =
        ws_server.BoundAddress().empty() ? bind_address : ws_server.BoundAddress();
    const std::string http_bind =
        web_console.BoundAddress().empty() ? bind_address : web_console.BoundAddress();
    std::cout << "[gs_sim_viz_bridge] Foxglove WebSocket: ws://" << ws_bind << ":"
              << ws_server.BoundPort() << " (protocol: foxglove.websocket.v1)\n"
              << "[gs_sim_viz_bridge] Web Control Console: http://" << http_bind << ":"
              << web_console.BoundPort() << "/\n";
    if (!mcap_out_path.empty()) {
        std::cout << "[gs_sim_viz_bridge] Recording MCAP v1.0 to: " << mcap_out_path << "\n";
    }

    int exit_code = 0;

    if (demo_mode) {
        // ====================================================================
        // Self-Contained Demo Mode (instant Lichtblick + MCAP + Web Console)
        // ====================================================================
        std::cout << "[gs_sim_viz_bridge] Running in --demo-mode"
                  << (max_steps > 0 ? (" (" + std::to_string(max_steps) + " steps)") : " (live)")
                  << "\n";

        uint64_t step = 0;
        double ego_x = 0.0;
        double ego_y = 0.0;
        double ego_yaw = 0.0;
        double odometer = 0.0;
        std::deque<gs::viz::ScenePoint3d> trajectory;
        const double dt = 1.0 / rate_hz;
        const bool pace_realtime = (max_steps == 0);

        gs::viz::SensorCalibrationRegistry demo_calib;
        demo_calib.RegisterOrUpdate("camera_front", gs::viz::VizSensorType::kCamera, 160u, 90u,
                                    "builtin/front_pinhole", "pinhole");
        demo_calib.RegisterOrUpdate("lidar_top", gs::viz::VizSensorType::kLidar);

        while (!g_shutdown_requested.load()) {
            bool do_step = true;
            bool do_reset = false;
            bool is_paused = false;
            std::string preset;
            {
                std::lock_guard<std::mutex> lk(ctrl.mu);
                preset = ctrl.weather_preset;
                is_paused = ctrl.paused;
                if (ctrl.reset_requested) {
                    do_reset = true;
                    ctrl.reset_requested = false;
                }
                if (ctrl.paused) {
                    if (ctrl.pending_single_steps > 0) {
                        --ctrl.pending_single_steps;
                        do_step = true;
                    } else {
                        do_step = false;
                    }
                }
            }

            if (do_reset) {
                step = 0;
                ego_x = 0.0;
                ego_y = 0.0;
                ego_yaw = 0.0;
                odometer = 0.0;
                trajectory.clear();
            }

            if (!do_step) {
                auto snap = web_console.GetStatus();
                snap.state = "Paused";
                snap.weather_preset = preset;
                snap.ws_port = ws_server.BoundPort();
                snap.ws_clients = ws_server.ClientCount();
                web_console.UpdateStatus(snap);
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
                continue;
            }

            const auto t_wall_start = std::chrono::steady_clock::now();
            ++step;
            const double sim_time_s = static_cast<double>(step) * dt;
            const uint64_t ts_ns = static_cast<uint64_t>(std::llround(sim_time_s * 1e9));

            // Realistic urban cruise with gentle S-curve and periodic braking pulse
            const double speed = 13.5 + 2.5 * std::sin(sim_time_s * 0.45);
            const double steer = 0.08 * std::sin(sim_time_s * 0.6);
            const double yaw_rate = (speed / 2.85) * std::tan(steer);
            ego_yaw += yaw_rate * dt;
            const double vx = speed * std::cos(ego_yaw);
            const double vy = speed * std::sin(ego_yaw);
            ego_x += vx * dt;
            ego_y += vy * dt;
            odometer += speed * dt;

            const bool braking_phase = std::cos(sim_time_s * 0.45) < -0.5;
            const double throttle = braking_phase ? 0.0 : 0.35;
            const double brake = braking_phase ? 0.42 : 0.0;
            const bool abs_active = braking_phase && (preset == "wet");
            const double wheel_radius = 0.34;
            const double base_w = speed / wheel_radius;

            trajectory.push_back({ego_x, ego_y, 0.15});
            if (trajectory.size() > 120) trajectory.pop_front();

            // Build SceneUpdate (ego + 3 NPCs + trajectory)
            gs::viz::SceneUpdateFrame scene{};
            scene.timestamp_ns = ts_ns;
            scene.frame_id = "map";
            const gs::Quatf ego_q = gs::Quatf::FromEulerZYX(0.0f, 0.0f, static_cast<float>(ego_yaw));

            scene.boxes.push_back({"ego", "EGO", ego_x, ego_y, 0.75,
                                   ego_q.x, ego_q.y, ego_q.z, ego_q.w,
                                   4.6, 1.92, 1.48, {0.15, 0.78, 1.0, 0.92}});

            const double lead_dist = 18.0 + 4.0 * std::sin(sim_time_s * 0.3);
            scene.boxes.push_back({"npc_lead", "Lead Sedan",
                                   ego_x + lead_dist * std::cos(ego_yaw),
                                   ego_y + lead_dist * std::sin(ego_yaw), 0.75,
                                   ego_q.x, ego_q.y, ego_q.z, ego_q.w,
                                   4.5, 1.85, 1.45, {0.95, 0.52, 0.18, 0.88}});

            const double oncoming_dx = std::fmod(50.0 - sim_time_s * 18.0 + 5000.0, 80.0) - 20.0;
            const gs::Quatf opp_q =
                gs::Quatf::FromEulerZYX(0.0f, 0.0f, static_cast<float>(ego_yaw + gs::kPiD));
            scene.boxes.push_back({"npc_oncoming", "Oncoming SUV",
                                   ego_x + oncoming_dx * std::cos(ego_yaw) - 3.6 * std::sin(ego_yaw),
                                   ego_y + oncoming_dx * std::sin(ego_yaw) + 3.6 * std::cos(ego_yaw),
                                   0.9, opp_q.x, opp_q.y, opp_q.z, opp_q.w,
                                   4.9, 2.02, 1.78, {0.92, 0.25, 0.32, 0.88}});

            scene.boxes.push_back({"npc_truck", "Delivery Truck",
                                   ego_x + 12.0 * std::cos(ego_yaw) + 3.6 * std::sin(ego_yaw),
                                   ego_y + 12.0 * std::sin(ego_yaw) - 3.6 * std::cos(ego_yaw),
                                   1.35, ego_q.x, ego_q.y, ego_q.z, ego_q.w,
                                   7.2, 2.45, 2.7, {0.65, 0.72, 0.80, 0.85}});

            gs::viz::SceneTrajectory traj{};
            traj.id = "ego_trajectory";
            traj.points.assign(trajectory.begin(), trajectory.end());
            scene.trajectories.push_back(std::move(traj));

            // TF, LiDAR, Camera, Telemetry
            const auto tf = demo_calib.BuildMultiSensorTfTree(
                ts_ns, ego_x, ego_y, 0.0, ego_q.x, ego_q.y, ego_q.z, ego_q.w);

            StepSensorBatch batch{};
            gs::viz::PointCloudFrame cloud{};
            BuildDemoPointCloud(ts_ns, lead_dist, oncoming_dx, &cloud);
            batch.lidars["lidar_top"] = std::move(cloud);

            gs::viz::RawImageFrame img{};
            img.timestamp_ns = ts_ns;
            RenderSyntheticCamera(preset, step, steer, lead_dist, &img);
            batch.cameras["camera_front"] = std::move(img);

            const double phys_ms = 0.85 + 0.15 * std::sin(sim_time_s);
            const double gpu_ms = 6.2 + 0.9 * std::cos(sim_time_s * 0.7);
            const double cpu_ms = 1.4 + 0.2 * std::sin(sim_time_s * 1.3);
            const double total_ms = phys_ms + gpu_ms + cpu_ms;

            gs::viz::TelemetryFrame telem{};
            telem.timestamp_ns = ts_ns;
            telem.step_index = step;
            telem.sim_time_s = sim_time_s;
            telem.ego_x = ego_x;
            telem.ego_y = ego_y;
            telem.ego_z = 0.0;
            telem.ego_vx = vx;
            telem.ego_vy = vy;
            telem.ego_vz = 0.0;
            telem.speed_mps = speed;
            telem.yaw_rad = ego_yaw;
            telem.steering_rad = steer;
            telem.throttle = throttle;
            telem.brake = brake;
            telem.odometer_m = odometer;
            telem.gear = "D";
            telem.wheel_fl_radps = base_w * (1.0 - steer * 0.3);
            telem.wheel_fr_radps = base_w * (1.0 + steer * 0.3);
            telem.wheel_rl_radps = base_w;
            telem.wheel_rr_radps = base_w;
            telem.wheel_fl_slip = abs_active ? -0.14 : -0.02 * brake;
            telem.wheel_fr_slip = abs_active ? -0.13 : -0.02 * brake;
            telem.abs_active = abs_active;
            telem.esc_active = std::abs(steer) > 0.075 && preset == "wet";
            telem.tcs_active = false;
            telem.step_total_ms = total_ms;
            telem.physics_ms = phys_ms;
            telem.render_gpu_ms = gpu_ms;
            telem.sensor_cpu_ms = cpu_ms;
            telem.fps = rate_hz;
            telem.weather_preset = preset;

            gs::viz::ConsoleStatusSnapshot snap{};
            snap.state = is_paused ? "Paused" : "Running";
            snap.mode = "demo";
            snap.scene = "demo_urban_boulevard";
            snap.weather_preset = preset;
            snap.step_index = step;
            snap.sim_time_s = sim_time_s;
            snap.fps = rate_hz;
            snap.ego_x = ego_x;
            snap.ego_y = ego_y;
            snap.ego_z = 0.0;
            snap.ego_vx = vx;
            snap.ego_vy = vy;
            snap.ego_vz = 0.0;
            snap.speed_mps = speed;
            snap.yaw_rad = ego_yaw;
            snap.steering_rad = steer;
            snap.throttle = throttle;
            snap.brake = brake;
            snap.odometer_m = odometer;
            snap.gear = "D";
            snap.wheel_fl_radps = telem.wheel_fl_radps;
            snap.wheel_fr_radps = telem.wheel_fr_radps;
            snap.wheel_rl_radps = telem.wheel_rl_radps;
            snap.wheel_rr_radps = telem.wheel_rr_radps;
            snap.abs_active = telem.abs_active;
            snap.esc_active = telem.esc_active;
            snap.tcs_active = telem.tcs_active;
            snap.step_total_ms = total_ms;
            snap.physics_ms = phys_ms;
            snap.render_gpu_ms = gpu_ms;
            snap.sensor_cpu_ms = cpu_ms;

            PublishBatchToViz(ctrl, ws_server, web_console, demo_calib, stream_opts,
                              static_cast<uint32_t>(step), ts_ns,
                              batch, scene, tf, telem, snap);

            if (max_steps > 0 && step >= max_steps) {
                break;
            }

            if (pace_realtime) {
                const auto elapsed = std::chrono::steady_clock::now() - t_wall_start;
                const auto target = std::chrono::microseconds(
                    static_cast<int64_t>(std::llround(1e6 / rate_hz)));
                if (elapsed < target) {
                    std::this_thread::sleep_for(target - elapsed);
                }
            }
        }
        std::cout << "[gs_sim_viz_bridge] Demo completed steps=" << step
                  << " ws_msgs=" << ws_server.TotalMessagesSent() << "\n";
    } else {
        // ====================================================================
        // Cross-Process IPC Mode (connects to gs_sim_server over UDS or TCP)
        // ====================================================================
        const bool using_uds = !uds_path.empty();
        std::unique_ptr<gs::SocketWireTransport> conn;
        if (using_uds) {
            conn = gs::ipc::ConnectUdsWithRetry(uds_path, connect_timeout_ms);
        } else {
            std::string host;
            uint16_t port = 0;
            if (!gs::ipc::ParseTcpEndpoint(tcp_spec, &host, &port)) {
                std::cerr << "[gs_sim_viz_bridge] Invalid --tcp endpoint: " << tcp_spec << "\n";
                web_console.Stop();
                ws_server.Stop();
                return 2;
            }
            conn = gs::ipc::ConnectTcpWithRetry(host, port, connect_timeout_ms);
        }

        if (!conn) {
            std::cerr << "[gs_sim_viz_bridge] Failed to connect to gs_sim_server\n";
            web_console.Stop();
            ws_server.Stop();
            return 1;
        }

        uint64_t next_req_id = 1;
        const std::string client_name =
            observer_only ? "gs_sim_viz_bridge_observer" : "gs_sim_viz_bridge";

        // Handshake (passive kObserver when --observer-only; never steals kAdvancingClient)
        gs::ipc::ConnectReq creq{};
        creq.client_name = client_name;
        creq.protocol_version = gs::kWireProtocolVersion;
        creq.requested_roles =
            observer_only
                ? static_cast<uint32_t>(gs::ClientRole::kObserver)
                : (gs::ClientRole::kAdvancingClient | gs::ClientRole::kObserver);
        creq.prefer_shm = using_uds && !disable_shm;
        creq.hil_mode = false;

        gs::WireFrame resp_frame{};
        gs::ipc::ConnectAck cack{};
        if (conn->SendFrame(gs::ipc::MakeFrame(gs::WireMessageType::kConnect,
                                               gs::ipc::EncodeConnectReq(creq),
                                               next_req_id++)) != gs::SimErrorCode::kOk ||
            conn->RecvFrame(&resp_frame, 5000) != gs::SimErrorCode::kOk ||
            resp_frame.header.msg_type != gs::WireMessageType::kConnectAck ||
            !gs::ipc::DecodeConnectAck(resp_frame.payload, &cack) ||
            cack.status != gs::SimErrorCode::kOk) {
            std::cerr << "[gs_sim_viz_bridge] IPC Connect failed: " << cack.error_message << "\n";
            exit_code = 1;
        }

        gs::RunBatchId run_id = cack.run_id;
        gs::ShmRingChannel shm;
        bool shm_open = false;
        std::string active_scene = "ipc_scene";

        if (exit_code == 0 && cack.supports_shm && !cack.shm_name.empty()) {
            if (shm.Open(cack.shm_name) == gs::SimErrorCode::kOk) {
                shm_open = true;
            }
        }

        if (exit_code == 0 && !observer_only && !config_path.empty()) {
            gs::ipc::LoadConfigReq lreq{};
            lreq.config_path = config_path;
            gs::ipc::ControlOp op = gs::ipc::ControlOp::kInvalid;
            std::vector<uint8_t> body;
            gs::ipc::LifecycleResp lresp{};
            if (conn->SendFrame(gs::ipc::MakeControlFrame(
                    gs::ipc::ControlOp::kLoadConfigReq, gs::ipc::EncodeLoadConfigReq(lreq),
                    next_req_id++, run_id)) != gs::SimErrorCode::kOk ||
                conn->RecvFrame(&resp_frame, 10000) != gs::SimErrorCode::kOk ||
                !gs::ipc::ParseControlFrame(resp_frame, &op, &body) ||
                op != gs::ipc::ControlOp::kLoadConfigResp ||
                !gs::ipc::DecodeLifecycleResp(body, &lresp) ||
                lresp.status != gs::SimErrorCode::kOk) {
                std::cerr << "[gs_sim_viz_bridge] LoadConfig failed: " << lresp.error_message << "\n";
                exit_code = 1;
            } else {
                run_id = lresp.run_id;
                active_scene = lresp.scene;
            }
        }

        gs::viz::SensorCalibrationRegistry ipc_calib;
        if (!config_path.empty()) {
            ipc_calib.LoadFromConfigPath(config_path);
        }

        if (exit_code == 0) {
            // In --observer-only mode, retry briefly if the advancing client has not yet
            // loaded the scene configuration.
            const auto sub_deadline =
                std::chrono::steady_clock::now() + std::chrono::milliseconds(connect_timeout_ms);
            bool subscribed_ok = false;
            gs::ipc::SubscribeAckMsg sub_ack{};
            while (!g_shutdown_requested.load()) {
                gs::ipc::SubscribeReq sub_req{};
                sub_req.sensor_ids = {"*"};
                sub_req.hil_mode = false;
                sub_req.include_ground_truth = true;
                if (conn->SendFrame(gs::ipc::MakeFrame(gs::WireMessageType::kSubscribe,
                                                       gs::ipc::EncodeSubscribeReq(sub_req),
                                                       next_req_id++, run_id)) !=
                        gs::SimErrorCode::kOk ||
                    conn->RecvFrame(&resp_frame, 5000) != gs::SimErrorCode::kOk ||
                    resp_frame.header.msg_type != gs::WireMessageType::kSubscribeAck ||
                    !gs::ipc::DecodeSubscribeAck(resp_frame.payload, &sub_ack)) {
                    break;
                }
                if (sub_ack.status == gs::SimErrorCode::kOk) {
                    run_id = sub_ack.run_id;
                    subscribed_ok = true;
                    break;
                }
                if (!observer_only || sub_ack.status != gs::SimErrorCode::kInvalidState ||
                    std::chrono::steady_clock::now() >= sub_deadline) {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            if (!subscribed_ok) {
                std::cerr << "[gs_sim_viz_bridge] Subscribe failed: " << sub_ack.error_message << "\n";
                exit_code = 1;
            } else {
                // Dynamically discover and pre-advertise ALL subscribed sensors.
                for (const auto& stream : sub_ack.streams) {
                    const std::string sid = stream.sensor_id;
                    const auto vtype = MapIpcSensorKindToViz(stream.sensor_kind);
                    if (vtype != gs::viz::VizSensorType::kUnknown && !sid.empty()) {
                        ipc_calib.RegisterOrUpdate(sid, vtype, stream.width, stream.height);
                    }
                    if (stream.sensor_kind == gs::ipc::IpcSensorKind::kCamera && !sid.empty()) {
                        if (stream_opts.use_jpeg) {
                            EnsureWsChannel(ws_server, "/camera/" + sid + "/image_compressed",
                                            "foxglove.CompressedImage",
                                            gs::viz::FoxgloveCompressedImageSchemaJson());
                        } else {
                            EnsureWsChannel(ws_server, "/camera/" + sid + "/image_raw",
                                            "foxglove.RawImage",
                                            gs::viz::FoxgloveRawImageSchemaJson());
                        }
                        EnsureWsChannel(ws_server, "/camera/" + sid + "/camera_info",
                                        "foxglove.CameraCalibration",
                                        gs::viz::FoxgloveCameraCalibrationSchemaJson());
                    } else if (stream.sensor_kind == gs::ipc::IpcSensorKind::kLidar && !sid.empty()) {
                        EnsureWsChannel(ws_server, "/lidar/" + sid + "/points",
                                        "foxglove.PointCloud",
                                        gs::viz::FoxglovePointCloudSchemaJson());
                    } else if (stream.sensor_kind == gs::ipc::IpcSensorKind::kRadar && !sid.empty()) {
                        EnsureWsChannel(ws_server, "/radar/" + sid + "/detections",
                                        "foxglove.SceneUpdate",
                                        gs::viz::FoxgloveSceneUpdateSchemaJson());
                        EnsureWsChannel(ws_server, "/radar/" + sid + "/points",
                                        "foxglove.PointCloud",
                                        gs::viz::FoxglovePointCloudSchemaJson());
                    } else if (stream.sensor_kind == gs::ipc::IpcSensorKind::kImu && !sid.empty()) {
                        EnsureWsChannel(ws_server, "/imu/" + sid,
                                        "gs_sim.Imu",
                                        gs::viz::GsSimImuSchemaJson());
                    } else if (stream.sensor_kind == gs::ipc::IpcSensorKind::kGnss && !sid.empty()) {
                        EnsureWsChannel(ws_server, "/gnss/" + sid,
                                        "foxglove.LocationFix",
                                        gs::viz::FoxgloveLocationFixSchemaJson());
                        EnsureWsChannel(ws_server, "/gnss/" + sid + "/telemetry",
                                        "gs_sim.GnssTelemetry",
                                        gs::viz::GsSimGnssTelemetrySchemaJson());
                    } else if (stream.sensor_kind == gs::ipc::IpcSensorKind::kGroundTruth) {
                        EnsureWsChannel(ws_server, "/perception/gt_objects",
                                        "foxglove.SceneUpdate",
                                        gs::viz::FoxgloveSceneUpdateSchemaJson());
                    }
                }
            }
        }

        if (exit_code == 0 && !observer_only) {
            gs::ipc::AcquireRoleReq areq{};
            areq.requested_roles = static_cast<uint32_t>(gs::ClientRole::kAdvancingClient);
            areq.control_domain_mask = 0u;
            areq.source_name = client_name;
            gs::ipc::AcquireRoleAck aack{};
            if (conn->SendFrame(gs::ipc::MakeFrame(gs::WireMessageType::kAcquireRole,
                                                   gs::ipc::EncodeAcquireRoleReq(areq),
                                                   next_req_id++, run_id)) != gs::SimErrorCode::kOk ||
                conn->RecvFrame(&resp_frame, 5000) != gs::SimErrorCode::kOk ||
                resp_frame.header.msg_type != gs::WireMessageType::kAcquireRoleAck ||
                !gs::ipc::DecodeAcquireRoleAck(resp_frame.payload, &aack) ||
                aack.status != gs::SimErrorCode::kOk) {
                std::cerr << "[gs_sim_viz_bridge] AcquireRole failed: " << aack.error_message << "\n";
                exit_code = 1;
            }
        }

        if (exit_code == 0 && !observer_only) {
            gs::ipc::ControlOp op = gs::ipc::ControlOp::kInvalid;
            std::vector<uint8_t> body;
            gs::ipc::LifecycleResp sresp{};
            if (conn->SendFrame(gs::ipc::MakeControlFrame(
                    gs::ipc::ControlOp::kStartReq, {}, next_req_id++, run_id)) != gs::SimErrorCode::kOk ||
                conn->RecvFrame(&resp_frame, 5000) != gs::SimErrorCode::kOk ||
                !gs::ipc::ParseControlFrame(resp_frame, &op, &body) ||
                op != gs::ipc::ControlOp::kStartResp ||
                !gs::ipc::DecodeLifecycleResp(body, &sresp) ||
                sresp.status != gs::SimErrorCode::kOk) {
                std::cerr << "[gs_sim_viz_bridge] Start failed: " << sresp.error_message << "\n";
                exit_code = 1;
            }
        }

        uint64_t step = 0;
        std::deque<gs::viz::ScenePoint3d> trajectory;
        gs::viz::EgoPoseOrientationTracker ego_orientation;
        double last_sim_time_s = 0.0;
        bool step_has_imu_gyro = false;
        double step_imu_gyro_z = 0.0;
        double last_steer = 0.0;
        double last_throttle = 0.0;
        double last_brake = 0.0;
        double last_odom = 0.0;
        std::string last_gear = "D";
        double last_wheel_fl = 0.0;
        double last_wheel_fr = 0.0;
        double last_wheel_rl = 0.0;
        double last_wheel_rr = 0.0;
        double last_slip_fl = 0.0;
        double last_slip_fr = 0.0;
        double last_slip_rl = 0.0;
        double last_slip_rr = 0.0;
        bool last_abs = false;
        bool last_esc = false;
        bool last_tcs = false;

        auto ingest_sensor_sample = [&](const gs::WireFrame& frame,
                                        StepSensorBatch* batch,
                                        std::vector<gs::BufferLease>* leases_out) {
            gs::ipc::SensorSampleMsg sm{};
            if (!gs::ipc::DecodeStandardSample(frame.payload, &sm)) {
                return false;
            }
            std::vector<uint8_t> payload;
            if (sm.payload_in_shm && shm_open) {
                uint64_t popped_seq = 0;
                if (shm.Pop(&payload, &popped_seq) != gs::SimErrorCode::kOk) {
                    return false;
                }
            } else {
                payload = std::move(sm.inline_payload);
            }
            if (sm.header.lease.IsValid() && leases_out) {
                leases_out->push_back(sm.header.lease);
            }
            const uint64_t sample_ts_ns = static_cast<uint64_t>(
                std::max<int64_t>(0, sm.header.sample_time_end.ToNanosecondsFloor()));

            if (sm.sensor_kind == gs::ipc::IpcSensorKind::kCamera &&
                sm.width > 0 && sm.height > 0 && !payload.empty()) {
                const std::string sid =
                    sm.header.sensor_id.empty() ? "camera_front" : sm.header.sensor_id;
                ipc_calib.RegisterOrUpdate(sid, gs::viz::VizSensorType::kCamera,
                                           sm.width, sm.height);
                gs::viz::RawImageFrame cam{};
                cam.timestamp_ns = sample_ts_ns;
                cam.frame_id = sid;
                cam.width = sm.width;
                cam.height = sm.height;
                if (sm.pixel_format == gs::PixelFormat::kRGBA32) {
                    cam.encoding = "rgba8";
                    cam.step = sm.width * 4u;
                } else if (sm.pixel_format == gs::PixelFormat::kNV12) {
                    cam.encoding = "nv12";
                    cam.step = sm.width;
                } else if (sm.pixel_format == gs::PixelFormat::kYUV420) {
                    cam.encoding = "yuv420";
                    cam.step = sm.width;
                } else {
                    cam.encoding = "rgb8";
                    cam.step = sm.width * 3u;
                }
                cam.data = std::move(payload);
                batch->cameras[sid] = std::move(cam);
            } else if (sm.sensor_kind == gs::ipc::IpcSensorKind::kChassis) {
                gs::ipc::IpcChassisPayload ch{};
                if (gs::ipc::DecodeChassisPayload(payload, &ch)) {
                    last_odom = ch.odometer_m;
                    last_steer = ch.steering_wheel_angle_rad;
                    last_brake = ch.brake_pedal;
                    if (ch.has_extended) {
                        last_throttle = ch.throttle_pedal;
                        last_gear = GearRequestToString(ch.actual_gear);
                        last_abs = ch.abs_active;
                        last_esc = ch.esc_active;
                        last_tcs = ch.tcs_active;
                        for (const auto& wh : ch.wheels) {
                            if (wh.axle_index == 0 && wh.side == 0) {
                                last_wheel_fl = wh.omega_radps;
                                last_slip_fl = wh.slip_ratio;
                            } else if (wh.axle_index == 0 && wh.side == 1) {
                                last_wheel_fr = wh.omega_radps;
                                last_slip_fr = wh.slip_ratio;
                            } else if (wh.axle_index == 1 && wh.side == 0) {
                                last_wheel_rl = wh.omega_radps;
                                last_slip_rl = wh.slip_ratio;
                            } else if (wh.axle_index == 1 && wh.side == 1) {
                                last_wheel_rr = wh.omega_radps;
                                last_slip_rr = wh.slip_ratio;
                            }
                        }
                    }
                }
            } else if (sm.sensor_kind == gs::ipc::IpcSensorKind::kLidar) {
                gs::ipc::IpcLidarPayload lp{};
                if (gs::ipc::DecodeLidarPayload(payload, &lp) && !lp.points.empty()) {
                    const std::string sid =
                        sm.header.sensor_id.empty() ? "lidar_top" : sm.header.sensor_id;
                    ipc_calib.RegisterOrUpdate(sid, gs::viz::VizSensorType::kLidar);
                    gs::viz::PointCloudFrame pc{};
                    pc.timestamp_ns = sample_ts_ns;
                    pc.frame_id = sid;
                    pc.points.reserve(lp.points.size());
                    for (const auto& pt : lp.points) {
                        pc.points.push_back({pt.x, pt.y, pt.z, pt.intensity});
                    }
                    batch->lidars[sid] = std::move(pc);
                }
            } else if (sm.sensor_kind == gs::ipc::IpcSensorKind::kRadar) {
                gs::ipc::IpcRadarPayload rp{};
                if (gs::ipc::DecodeRadarPayload(payload, &rp)) {
                    const std::string sid =
                        sm.header.sensor_id.empty() ? "radar_front" : sm.header.sensor_id;
                    ipc_calib.RegisterOrUpdate(sid, gs::viz::VizSensorType::kRadar);
                    std::vector<gs::viz::RadarDetectionVizInput> dets;
                    dets.reserve(rp.detections.size());
                    for (const auto& d : rp.detections) {
                        dets.push_back({d.range_m, d.azimuth_rad,
                                        d.radial_velocity_mps, d.intensity_db});
                    }
                    gs::viz::SceneUpdateFrame rscene{};
                    gs::viz::PointCloudFrame rcloud{};
                    gs::viz::BuildRadarSceneAndCloud(sample_ts_ns, sid, dets, &rscene, &rcloud);
                    batch->radars[sid] = std::make_pair(std::move(rscene), std::move(rcloud));
                }
            } else if (sm.sensor_kind == gs::ipc::IpcSensorKind::kImu) {
                gs::WireImuPayload wp{};
                if (gs::DecodeWireImuPayload(payload, &wp)) {
                    const std::string sid =
                        sm.header.sensor_id.empty() ? "imu" : sm.header.sensor_id;
                    ipc_calib.RegisterOrUpdate(sid, gs::viz::VizSensorType::kImu);
                    if (wp.has_gyro) {
                        step_has_imu_gyro = true;
                        step_imu_gyro_z = wp.gyro_z;
                    }
                    batch->imus[sid] = gs::viz::BuildImuFrameFromWire(sample_ts_ns, sid, wp);
                }
            } else if (sm.sensor_kind == gs::ipc::IpcSensorKind::kGnss) {
                gs::WireGnssPayload gp{};
                if (gs::DecodeWireGnssPayload(payload, &gp)) {
                    const std::string sid =
                        sm.header.sensor_id.empty() ? "gnss" : sm.header.sensor_id;
                    ipc_calib.RegisterOrUpdate(sid, gs::viz::VizSensorType::kGnss);
                    batch->gnsses[sid] = gs::viz::BuildLocationFixFromWire(sample_ts_ns, sid, gp);
                }
            } else if (sm.sensor_kind == gs::ipc::IpcSensorKind::kGroundTruth) {
                gs::WireGroundTruthPayload gt{};
                if (gs::DecodeWireGroundTruthPayload(payload, &gt)) {
                    batch->has_gt = true;
                    batch->gt_ts_ns = sample_ts_ns;
                    batch->gt_payload = std::move(gt);
                }
            }
            return true;
        };

        auto publish_ipc_step = [&](const gs::ipc::StepRespMsg& step_resp,
                                    double measured_wall_ms,
                                    const std::string& preset,
                                    const StepSensorBatch& batch) {
            const uint64_t ts_ns = static_cast<uint64_t>(
                std::max<int64_t>(0, step_resp.t_end.ToNanosecondsFloor()));
            const double sim_time_s = step_resp.t_end.ToSecondsDouble();
            const double dt_s = std::max(0.0, sim_time_s - last_sim_time_s);
            last_sim_time_s = sim_time_s;
            const double speed = std::hypot(step_resp.ego_vx, step_resp.ego_vy);

            // Derive true Ego map -> base_link quaternion:
            // Primary: authoritative 3D quaternion from GroundTruth Ego actor box (exact even
            //          when stationary, reversing, or pitching/rolling on slopes).
            // Fallback: IMU gyro integration or velocity heading with stationary preservation
            //           and reverse-gear handling (never snapping to 0 via atan2(0,0)!).
            bool got_gt_ego_quat = false;
            if (batch.has_gt) {
                for (const auto& b : batch.gt_payload.boxes) {
                    if (b.is_ego) {
                        ego_orientation.UpdateFromQuaternion(b.rot_x, b.rot_y, b.rot_z, b.rot_w);
                        got_gt_ego_quat = true;
                        break;
                    }
                }
            }
            if (!got_gt_ego_quat) {
                const bool reversing = (last_gear == "R");
                ego_orientation.UpdateFromKinematics(step_resp.ego_vx, step_resp.ego_vy,
                                                     step_resp.ego_vz, reversing, dt_s,
                                                     step_has_imu_gyro, step_imu_gyro_z);
            }
            step_has_imu_gyro = false;
            step_imu_gyro_z = 0.0;

            const double yaw = ego_orientation.YawRad();

            trajectory.push_back({step_resp.ego_x, step_resp.ego_y, step_resp.ego_z + 0.15});
            if (trajectory.size() > 200) trajectory.pop_front();

            const auto tf = ipc_calib.BuildMultiSensorTfTree(
                ts_ns, step_resp.ego_x, step_resp.ego_y, step_resp.ego_z,
                ego_orientation.Qx(), ego_orientation.Qy(),
                ego_orientation.Qz(), ego_orientation.Qw());

            gs::viz::SceneUpdateFrame scene{};
            scene.timestamp_ns = ts_ns;
            scene.frame_id = "map";
            scene.boxes.push_back({"ego", "EGO", step_resp.ego_x, step_resp.ego_y,
                                   step_resp.ego_z + 0.75,
                                   ego_orientation.Qx(), ego_orientation.Qy(),
                                   ego_orientation.Qz(), ego_orientation.Qw(),
                                   4.6, 1.92, 1.48, {0.15, 0.78, 1.0, 0.92}});
            gs::viz::SceneTrajectory traj{};
            traj.id = "ego_trajectory";
            traj.points.assign(trajectory.begin(), trajectory.end());
            scene.trajectories.push_back(std::move(traj));

            // Use real server-reported step & stage timings (zero fabricated ratios).
            const double total_ms =
                step_resp.step_wall_ms > 0.0 ? step_resp.step_wall_ms : measured_wall_ms;

            gs::viz::TelemetryFrame telem{};
            telem.timestamp_ns = ts_ns;
            telem.step_index = step_resp.step_index;
            telem.sim_time_s = sim_time_s;
            telem.ego_x = step_resp.ego_x;
            telem.ego_y = step_resp.ego_y;
            telem.ego_z = step_resp.ego_z;
            telem.ego_vx = step_resp.ego_vx;
            telem.ego_vy = step_resp.ego_vy;
            telem.ego_vz = step_resp.ego_vz;
            telem.speed_mps = speed;
            telem.yaw_rad = yaw;
            telem.steering_rad = last_steer;
            telem.throttle = last_throttle;
            telem.brake = last_brake;
            telem.odometer_m = last_odom;
            telem.gear = last_gear;
            telem.wheel_fl_radps = last_wheel_fl;
            telem.wheel_fr_radps = last_wheel_fr;
            telem.wheel_rl_radps = last_wheel_rl;
            telem.wheel_rr_radps = last_wheel_rr;
            telem.wheel_fl_slip = last_slip_fl;
            telem.wheel_fr_slip = last_slip_fr;
            telem.wheel_rl_slip = last_slip_rl;
            telem.wheel_rr_slip = last_slip_rr;
            telem.abs_active = last_abs;
            telem.esc_active = last_esc;
            telem.tcs_active = last_tcs;
            telem.step_total_ms = total_ms;
            telem.physics_ms = step_resp.physics_ms;
            telem.render_gpu_ms = step_resp.render_gpu_ms;
            telem.sensor_cpu_ms = step_resp.sensor_cpu_ms;
            telem.fps = total_ms > 1e-3 ? (1000.0 / total_ms) : 0.0;
            telem.weather_preset = preset;

            gs::viz::ConsoleStatusSnapshot snap{};
            snap.state = observer_only ? "Observing" : "Running";
            snap.mode = observer_only ? (using_uds ? "ipc-uds-observer" : "ipc-tcp-observer")
                                      : (using_uds ? "ipc-uds" : "ipc-tcp");
            snap.scene = active_scene;
            snap.weather_preset = preset;
            snap.step_index = step_resp.step_index;
            snap.sim_time_s = sim_time_s;
            snap.fps = telem.fps;
            snap.ego_x = telem.ego_x;
            snap.ego_y = telem.ego_y;
            snap.ego_z = telem.ego_z;
            snap.ego_vx = telem.ego_vx;
            snap.ego_vy = telem.ego_vy;
            snap.ego_vz = telem.ego_vz;
            snap.speed_mps = speed;
            snap.yaw_rad = yaw;
            snap.steering_rad = last_steer;
            snap.throttle = last_throttle;
            snap.brake = last_brake;
            snap.odometer_m = last_odom;
            snap.gear = last_gear;
            snap.wheel_fl_radps = telem.wheel_fl_radps;
            snap.wheel_fr_radps = telem.wheel_fr_radps;
            snap.wheel_rl_radps = telem.wheel_rl_radps;
            snap.wheel_rr_radps = telem.wheel_rr_radps;
            snap.abs_active = telem.abs_active;
            snap.esc_active = telem.esc_active;
            snap.tcs_active = telem.tcs_active;
            snap.step_total_ms = telem.step_total_ms;
            snap.physics_ms = telem.physics_ms;
            snap.render_gpu_ms = telem.render_gpu_ms;
            snap.sensor_cpu_ms = telem.sensor_cpu_ms;

            PublishBatchToViz(ctrl, ws_server, web_console, ipc_calib, stream_opts,
                              static_cast<uint32_t>(step), ts_ns,
                              batch, scene, tf, telem, snap);
        };

        auto forward_pending_preset = [&]() {
            std::shared_ptr<PendingPresetOp> preset_op;
            {
                std::lock_guard<std::mutex> lk(ctrl.mu);
                preset_op = ctrl.pending_preset;
                ctrl.pending_preset.reset();
            }
            if (!preset_op) return;

            bool ok = false;
            std::string msg;
            gs::ipc::SetPresetReq preq{};
            preq.preset = preset_op->preset;
            gs::WireFrame pf{};
            gs::ipc::ControlOp pop = gs::ipc::ControlOp::kInvalid;
            std::vector<uint8_t> pbody;
            gs::ipc::LifecycleResp presp{};
            if (conn->SendFrame(gs::ipc::MakeControlFrame(
                    gs::ipc::ControlOp::kSetPresetReq, gs::ipc::EncodeSetPresetReq(preq),
                    next_req_id++, run_id)) == gs::SimErrorCode::kOk &&
                conn->RecvFrame(&pf, 3000) == gs::SimErrorCode::kOk &&
                gs::ipc::ParseControlFrame(pf, &pop, &pbody) &&
                pop == gs::ipc::ControlOp::kSetPresetResp &&
                gs::ipc::DecodeLifecycleResp(pbody, &presp)) {
                if (presp.status == gs::SimErrorCode::kOk) {
                    ok = true;
                    msg = "weather preset set to " + preset_op->preset;
                } else {
                    msg = presp.error_message.empty()
                              ? std::string(gs::SimErrorCodeToString(presp.status))
                              : presp.error_message;
                }
            } else {
                msg = "failed to forward set_preset to gs_sim_server";
            }

            {
                std::lock_guard<std::mutex> lk(ctrl.mu);
                if (ok) {
                    ctrl.weather_preset = preset_op->preset;
                }
                preset_op->ok = ok;
                preset_op->message = msg;
                preset_op->done = true;
            }
            ctrl.cv.notify_all();
        };

        if (observer_only) {
            std::cout << "[gs_sim_viz_bridge] Attached in --observer-only mode (ClientRole::kObserver)\n";
            StepSensorBatch batch{};
            uint32_t step_samples = 0;
            std::vector<gs::BufferLease> step_leases;
            auto t_batch_start = std::chrono::steady_clock::now();

            while (exit_code == 0 && !g_shutdown_requested.load()) {
                const PollReadState prs = PollSocketReadable(conn->Fd(), 200);
                if (prs == PollReadState::kTimeout) {
                    continue;
                }
                if (prs == PollReadState::kClosedOrError) {
                    break;
                }

                gs::WireFrame frame{};
                const gs::SimErrorCode rrc = conn->RecvFrame(&frame, 10000);
                if (rrc != gs::SimErrorCode::kOk) {
                    // Never continue after a mid-frame timeout or read error (stream desync).
                    break;
                }

                if (frame.header.msg_type == gs::WireMessageType::kSensorSample) {
                    if (step_samples == 0) {
                        t_batch_start = std::chrono::steady_clock::now();
                    }
                    if (ingest_sensor_sample(frame, &batch, &step_leases)) {
                        ++step_samples;
                    }
                } else if (frame.header.msg_type == gs::WireMessageType::kStepResponse) {
                    gs::ipc::StepRespMsg step_resp{};
                    if (!gs::ipc::DecodeStepResp(frame.payload, &step_resp)) {
                        continue;
                    }
                    run_id = step_resp.run_id;
                    ++step;

                    for (const auto& lease : step_leases) {
                        conn->SendFrame(gs::ipc::MakeFrame(gs::WireMessageType::kReleaseLease,
                                                           gs::ipc::EncodeReleaseLease(lease),
                                                           next_req_id++, run_id, step_resp.t_end));
                    }
                    step_leases.clear();

                    gs::ipc::BarrierAckMsg back{};
                    back.run_id = run_id;
                    back.request_id = frame.header.request_id;
                    back.step_index = step_resp.step_index;
                    back.achieved_level = gs::CompletionLevel::kCallbackCompleted;
                    back.status = gs::SimErrorCode::kOk;
                    back.received_samples = step_samples;
                    conn->SendFrame(gs::ipc::MakeFrame(gs::WireMessageType::kBarrierAck,
                                                       gs::ipc::EncodeBarrierAck(back),
                                                       frame.header.request_id, run_id,
                                                       step_resp.t_end));

                    const double wall_ms = std::chrono::duration<double, std::milli>(
                                               std::chrono::steady_clock::now() - t_batch_start)
                                               .count();
                    std::string preset;
                    {
                        std::lock_guard<std::mutex> lk(ctrl.mu);
                        preset = ctrl.weather_preset;
                    }
                    publish_ipc_step(step_resp, wall_ms, preset, batch);

                    batch.Clear();
                    step_samples = 0;

                    if (max_steps > 0 && step >= max_steps) {
                        break;
                    }
                }
            }
        } else {
            while (exit_code == 0 && !g_shutdown_requested.load()) {
                forward_pending_preset();

                bool do_step = true;
                bool do_reset = false;
                std::string preset;
                {
                    std::lock_guard<std::mutex> lk(ctrl.mu);
                    preset = ctrl.weather_preset;
                    if (ctrl.reset_requested) {
                        do_reset = true;
                        ctrl.reset_requested = false;
                    }
                    if (ctrl.paused) {
                        if (ctrl.pending_single_steps > 0) {
                            --ctrl.pending_single_steps;
                        } else {
                            do_step = false;
                        }
                    }
                }

                if (do_reset) {
                    gs::WireFrame rf{};
                    gs::ipc::ControlOp rop = gs::ipc::ControlOp::kInvalid;
                    std::vector<uint8_t> rbody;
                    gs::ipc::LifecycleResp rresp{};
                    if (conn->SendFrame(gs::ipc::MakeControlFrame(
                            gs::ipc::ControlOp::kResetReq, {}, next_req_id++, run_id)) !=
                            gs::SimErrorCode::kOk ||
                        conn->RecvFrame(&rf, 5000) != gs::SimErrorCode::kOk ||
                        !gs::ipc::ParseControlFrame(rf, &rop, &rbody) ||
                        rop != gs::ipc::ControlOp::kResetResp ||
                        !gs::ipc::DecodeLifecycleResp(rbody, &rresp) ||
                        rresp.status != gs::SimErrorCode::kOk) {
                        std::cerr << "[gs_sim_viz_bridge] Reset failed: "
                                  << (rresp.error_message.empty()
                                          ? std::string(gs::SimErrorCodeToString(rresp.status))
                                          : rresp.error_message)
                                  << "\n";
                    } else {
                        run_id = rresp.run_id;
                        step = 0;
                        trajectory.clear();
                        ego_orientation.Reset();
                        last_sim_time_s = 0.0;
                        if (rresp.lifecycle_state == gs::LifecycleState::kReady) {
                            conn->SendFrame(gs::ipc::MakeControlFrame(
                                gs::ipc::ControlOp::kStartReq, {}, next_req_id++, run_id));
                            conn->RecvFrame(&rf, 5000);
                        }
                    }
                }

                if (!do_step) {
                    auto snap = web_console.GetStatus();
                    snap.state = "Paused";
                    snap.weather_preset = preset;
                    snap.ws_port = ws_server.BoundPort();
                    snap.ws_clients = ws_server.ClientCount();
                    web_console.UpdateStatus(snap);
                    std::this_thread::sleep_for(std::chrono::milliseconds(25));
                    continue;
                }

                const auto t_step_start = std::chrono::steady_clock::now();
                ++step;
                const uint64_t step_req_id = next_req_id++;
                gs::ipc::StepReqMsg sreq{};
                sreq.expected_step = step;
                sreq.step_timeout_ms = 5000;
                if (conn->SendFrame(gs::ipc::MakeFrame(gs::WireMessageType::kStepRequest,
                                                       gs::ipc::EncodeStepReq(sreq),
                                                       step_req_id, run_id)) !=
                    gs::SimErrorCode::kOk) {
                    std::cerr << "[gs_sim_viz_bridge] Failed to send StepRequest\n";
                    exit_code = 1;
                    break;
                }

                bool got_step_resp = false;
                gs::ipc::StepRespMsg step_resp{};
                uint32_t step_samples = 0;
                StepSensorBatch batch{};
                std::vector<gs::BufferLease> step_leases;

                while (!got_step_resp) {
                    gs::WireFrame frame{};
                    if (conn->RecvFrame(&frame, 10000) != gs::SimErrorCode::kOk) {
                        std::cerr << "[gs_sim_viz_bridge] IPC RecvFrame error\n";
                        exit_code = 1;
                        break;
                    }
                    if (frame.header.msg_type == gs::WireMessageType::kSensorSample) {
                        if (ingest_sensor_sample(frame, &batch, &step_leases)) {
                            ++step_samples;
                        }
                    } else if (frame.header.msg_type == gs::WireMessageType::kStepResponse) {
                        gs::ipc::DecodeStepResp(frame.payload, &step_resp);
                        got_step_resp = true;
                    }
                }

                if (exit_code != 0) break;

                for (const auto& lease : step_leases) {
                    conn->SendFrame(gs::ipc::MakeFrame(gs::WireMessageType::kReleaseLease,
                                                       gs::ipc::EncodeReleaseLease(lease),
                                                       next_req_id++, run_id, step_resp.t_end));
                }

                // Send BarrierAck
                gs::ipc::BarrierAckMsg back{};
                back.run_id = run_id;
                back.request_id = step_req_id;
                back.step_index = step_resp.step_index;
                back.achieved_level = gs::CompletionLevel::kCallbackCompleted;
                back.status = gs::SimErrorCode::kOk;
                back.received_samples = step_samples;
                conn->SendFrame(gs::ipc::MakeFrame(gs::WireMessageType::kBarrierAck,
                                                   gs::ipc::EncodeBarrierAck(back),
                                                   step_req_id, run_id, step_resp.t_end));

                const double step_wall_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                              t_step_start)
                        .count();
                publish_ipc_step(step_resp, step_wall_ms, preset, batch);

                if (max_steps > 0 && step >= max_steps) {
                    break;
                }
            }
        }

        // Complete any pending set_preset waiter if exiting.
        g_shutdown_requested.store(true);
        {
            std::lock_guard<std::mutex> lk(ctrl.mu);
            if (ctrl.pending_preset) {
                ctrl.pending_preset->ok = false;
                ctrl.pending_preset->message = "IPC connection closing";
                ctrl.pending_preset->done = true;
                ctrl.pending_preset.reset();
            }
        }
        ctrl.cv.notify_all();

        if (!observer_only) {
            conn->SendFrame(gs::ipc::MakeControlFrame(
                gs::ipc::ControlOp::kStopReq, {}, next_req_id++, run_id));
            conn->RecvFrame(&resp_frame, 2000);
        }
        conn->SendFrame(gs::ipc::MakeControlFrame(
            gs::ipc::ControlOp::kDisconnectReq, {}, next_req_id++, run_id));
        conn->RecvFrame(&resp_frame, 2000);
        shm.Close();
        conn->Close();
    }

    // Signal shutdown and wake any blocked HTTP workers before stopping servers and closing MCAP.
    g_shutdown_requested.store(true);
    {
        std::lock_guard<std::mutex> lk(ctrl.mu);
        if (ctrl.pending_preset) {
            ctrl.pending_preset->ok = false;
            ctrl.pending_preset->message = "bridge shutting down";
            ctrl.pending_preset->done = true;
            ctrl.pending_preset.reset();
        }
    }
    ctrl.cv.notify_all();

    // Stop HTTP console and Foxglove WS servers BEFORE closing MCAP so no HTTP worker
    // can reopen an unfinalized writer or stall on set_preset during shutdown.
    web_console.Stop();
    ws_server.Stop();

    {
        std::lock_guard<std::mutex> lk(ctrl.mu);
        if (ctrl.mcap && ctrl.mcap->IsOpen()) {
            const uint64_t msgs = ctrl.mcap->MessageCount();
            ctrl.mcap->Close();
            std::cout << "[gs_sim_viz_bridge] Finalized MCAP: " << ctrl.latest_mcap_path
                      << " (messages=" << msgs << ")\n";
        }
    }
    return exit_code;
}
