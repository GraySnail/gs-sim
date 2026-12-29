#include "app/ipc_server.hpp"

#include <poll.h>
#include <sys/timex.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "app/ipc_protocol.hpp"
#include "engine/core/platform/linux_platform.hpp"
#include "interfaces/hil/hil_pipeline.hpp"
#include "interfaces/shared_memory/buffer_lease_pool.hpp"

namespace gs {
namespace app {

namespace {

constexpr uint32_t kMaxSafeWireBodyBytes = kWireMaxPayloadBytes - 4096u;
std::atomic<uint64_t> g_shm_server_instance_seq{0};

enum class PollReadState : uint8_t {
    kReady = 0,
    kTimeout = 1,
    kClosedOrError = 2,
};

PollReadState PollSocketReadable(int fd, int timeout_ms) {
    if (fd < 0) return PollReadState::kClosedOrError;
    while (true) {
        struct pollfd pfd {};
        pfd.fd = fd;
        pfd.events = POLLIN;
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
        if (errno == EINTR) continue;
        return PollReadState::kClosedOrError;
    }
}

uint32_t CalcStrideBytes(PixelFormat fmt, uint32_t w) {
    switch (fmt) {
        case PixelFormat::kRGB24: return w * 3u;
        case PixelFormat::kRGBA32: return w * 4u;
        case PixelFormat::kNV12:
        case PixelFormat::kYUV420: return w;
    }
    return w * 3u;
}

uint32_t CalcFrameBytes(PixelFormat fmt, uint32_t w, uint32_t h) {
    if (w == 0 || h == 0) return 0;
    switch (fmt) {
        case PixelFormat::kRGB24: return w * h * 3u;
        case PixelFormat::kRGBA32: return w * h * 4u;
        case PixelFormat::kNV12:
        case PixelFormat::kYUV420: return (w * h * 3u) / 2u;
    }
    return w * h * 3u;
}

ipc::IpcSensorKind MapSensorType(SensorType t) {
    switch (t) {
        case SensorType::kChassis: return ipc::IpcSensorKind::kChassis;
        case SensorType::kCamera: return ipc::IpcSensorKind::kCamera;
        case SensorType::kLidar: return ipc::IpcSensorKind::kLidar;
        case SensorType::kRadar: return ipc::IpcSensorKind::kRadar;
        case SensorType::kUltrasonic: return ipc::IpcSensorKind::kUltrasonic;
        case SensorType::kImu: return ipc::IpcSensorKind::kImu;
        case SensorType::kGnss: return ipc::IpcSensorKind::kGnss;
    }
    return ipc::IpcSensorKind::kUnknown;
}

ipc::IpcSensorKind MapStreamOutputKind(StreamOutputKind k) {
    switch (k) {
        case StreamOutputKind::kColor:
        case StreamOutputKind::kDepth:
        case StreamOutputKind::kSemantic:
        case StreamOutputKind::kInstance:
        case StreamOutputKind::kOpticalFlow: return ipc::IpcSensorKind::kCamera;
        case StreamOutputKind::kPointCloud: return ipc::IpcSensorKind::kLidar;
        case StreamOutputKind::kUltrasonic: return ipc::IpcSensorKind::kUltrasonic;
        case StreamOutputKind::kRadar: return ipc::IpcSensorKind::kRadar;
        case StreamOutputKind::kImu: return ipc::IpcSensorKind::kImu;
        case StreamOutputKind::kGnss: return ipc::IpcSensorKind::kGnss;
        case StreamOutputKind::kChassis: return ipc::IpcSensorKind::kChassis;
        case StreamOutputKind::kGroundTruth: return ipc::IpcSensorKind::kGroundTruth;
    }
    return ipc::IpcSensorKind::kUnknown;
}

bool ParseSteppingModeStr(const std::string& s, SteppingMode* out) {
    if (!out) return false;
    if (s == "synchronous") {
        *out = SteppingMode::kSynchronous;
        return true;
    }
    if (s == "real_time") {
        *out = SteppingMode::kRealTime;
        return true;
    }
    if (s == "fast") {
        *out = SteppingMode::kFast;
        return true;
    }
    return false;
}

bool ParseWeatherPresetStr(const std::string& s, WeatherPreset* out) {
    if (!out) return false;
    if (s == "day" || s == "clear") {
        *out = WeatherPreset::kClear;
        return true;
    }
    if (s == "wet" || s == "rain") {
        *out = WeatherPreset::kRain;
        return true;
    }
    if (s == "sunset" || s == "overcast") {
        *out = WeatherPreset::kOvercast;
        return true;
    }
    if (s == "fog") {
        *out = WeatherPreset::kFog;
        return true;
    }
    if (s == "snow") {
        *out = WeatherPreset::kSnow;
        return true;
    }
    if (s == "night") {
        *out = WeatherPreset::kNight;
        return true;
    }
    return false;
}

struct LocalPtpProbeResult {
    bool hardware_device_present = false;
    bool kernel_clock_synced = false;
    int64_t estimated_error_ns = 10000000LL;  // 10 ms fallback when unsynced
};

LocalPtpProbeResult ProbeLocalPtpClock() {
    LocalPtpProbeResult res{};
    res.hardware_device_present = (::access("/dev/ptp0", F_OK) == 0);
    struct timex tx {};
    tx.modes = 0;
    const int rc = ::adjtimex(&tx);
    if (rc >= 0 && rc != TIME_ERROR && (tx.status & STA_UNSYNC) == 0) {
        res.kernel_clock_synced = true;
        if (tx.esterror >= 0) {
            res.estimated_error_ns = static_cast<int64_t>(tx.esterror) * 1000LL;
        } else {
            res.estimated_error_ns = 0;
        }
    }
    return res;
}

// Compute required SHM slot payload size from loaded sensor configuration so full
// camera frames and LiDAR scans fit without truncation.
uint32_t ComputeRequiredShmSlotBytes(const SimEngineApp* app,
                                     bool config_loaded,
                                     uint32_t configured_bytes,
                                     uint32_t hard_cap_bytes) {
    const uint32_t safe_cap =
        std::min<uint32_t>(hard_cap_bytes > 0 ? hard_cap_bytes : ipc::kMaxSafeIpcPayloadBytes,
                           kMaxSafeWireBodyBytes);
    uint32_t required = std::max<uint32_t>(configured_bytes, 65536u);
    if (app && config_loaded) {
        for (const auto& sc : app->Config().sensors.sensors) {
            if (sc.type == SensorType::kCamera) {
                uint32_t w = sc.width > 0 ? static_cast<uint32_t>(sc.width) : 320u;
                uint32_t h = sc.height > 0 ? static_cast<uint32_t>(sc.height) : 180u;
                if ((w & 1u) != 0u) ++w;
                if ((h & 1u) != 0u) ++h;
                const uint32_t fb = CalcFrameBytes(sc.pixel_format, w, h);
                if (fb > required) required = fb;
            }
        }
    }
    return std::min<uint32_t>(required, safe_cap);
}

// Serialize full sensor payloads (untruncated camera frames, real LiDAR float[4] points,
// real Radar float[4] detections, extended Chassis wheel speeds) up to safe_max_bytes.
void BuildTransportPayload(const DeliveredSensorRecord& rec,
                           uint32_t safe_max_bytes,
                           std::vector<uint8_t>* out,
                           uint32_t* original_bytes_out) {
    out->clear();
    const uint32_t cap = std::min<uint32_t>(
        safe_max_bytes > 0 ? safe_max_bytes : ipc::kMaxSafeIpcPayloadBytes,
        kMaxSafeWireBodyBytes);

    if (rec.sensor_type == SensorType::kCamera && !rec.payload.empty()) {
        *original_bytes_out = static_cast<uint32_t>(rec.payload.size());
        const size_t n = std::min<size_t>(rec.payload.size(), cap);
        out->assign(rec.payload.begin(), rec.payload.begin() + static_cast<std::ptrdiff_t>(n));
        return;
    }

    ByteWriter w;
    w.WriteU64(rec.header.run_batch);
    w.WriteU32(rec.header.stream_id);
    w.WriteU64(rec.header.sample_id);
    w.WriteU64(rec.header.sequence);
    w.WriteRationalTime(rec.header.sample_time_end);

    if (rec.chassis.has_value()) {
        const auto& c = *rec.chassis;
        // Preserved v1 prefix fields
        w.WriteF32(c.body_motion.speed_mps.value.value_or(0.0f));
        w.WriteF64(c.body_motion.odometer_m.value.value_or(0.0));
        w.WriteF32(c.steering.steering_wheel_angle_rad.value.value_or(0.0f));
        w.WriteF32(c.braking_parking.brake_pedal.value.value_or(0.0f));
        // Backward-compatible extended telemetry (real throttle, gear, stability flags, wheel speeds)
        w.WriteF32(c.powertrain.throttle_pedal.value.value_or(0.0f));
        w.WriteU8(static_cast<uint8_t>(
            c.powertrain.actual_gear.value.value_or(GearRequest::kDrive)));
        uint8_t flags = 0u;
        if (c.braking_parking.abs_active.value.value_or(false)) flags |= 0x01u;
        if (c.braking_parking.esc_active.value.value_or(false)) flags |= 0x02u;
        if (c.braking_parking.tcs_active.value.value_or(false)) flags |= 0x04u;
        w.WriteU8(flags);
        const uint32_t wheel_count =
            c.wheels.included ? static_cast<uint32_t>(std::min<size_t>(c.wheels.wheels.size(), 16u))
                              : 0u;
        w.WriteU32(wheel_count);
        for (uint32_t i = 0; i < wheel_count; ++i) {
            const auto& wh = c.wheels.wheels[i];
            w.WriteU8(wh.axle_index);
            w.WriteU8(static_cast<uint8_t>(wh.side));
            w.WriteF32(wh.wheel_omega_radps.value.value_or(0.0f));
            w.WriteF32(wh.slip_ratio.value.value_or(0.0f));
        }
    } else if (rec.lidar.has_value()) {
        const auto& l = *rec.lidar;
        // Preserve header (point_count, accumulated_azimuth_deg, complete) + append real packed
        // float[4] (x, y, z, intensity) point coordinates.
        const uint32_t hdr_overhead = 64u;
        const uint32_t max_pts = (cap > hdr_overhead) ? ((cap - hdr_overhead) / 16u) : 0u;
        const uint32_t pt_count =
            static_cast<uint32_t>(std::min<size_t>(l.points.size(), max_pts));
        w.WriteU32(pt_count);
        w.WriteF32(l.accumulated_azimuth_deg);
        w.WriteU8(l.complete ? 1u : 0u);
        for (uint32_t i = 0; i < pt_count; ++i) {
            const auto& pt = l.points[i];
            w.WriteF32(pt.position_sensor.x);
            w.WriteF32(pt.position_sensor.y);
            w.WriteF32(pt.position_sensor.z);
            w.WriteF32(pt.intensity);
        }
    } else if (rec.imu.has_value()) {
        w.WriteF32(rec.imu->specific_force_sensor.x);
        w.WriteF32(rec.imu->specific_force_sensor.y);
        w.WriteF32(rec.imu->specific_force_sensor.z);
    } else if (rec.gnss.has_value()) {
        w.WriteF64(rec.gnss->wgs84.lat_deg);
        w.WriteF64(rec.gnss->wgs84.lon_deg);
        w.WriteF64(rec.gnss->wgs84.height_m);
    } else if (rec.radar.has_value()) {
        const auto& rad = *rec.radar;
        // Preserve detection_count header + append real packed float[4]
        // (range_m, azimuth_rad, radial_velocity_mps, intensity_db) records.
        const uint32_t hdr_overhead = 64u;
        const uint32_t max_dets = (cap > hdr_overhead) ? ((cap - hdr_overhead) / 16u) : 0u;
        const uint32_t det_count =
            static_cast<uint32_t>(std::min<size_t>(rad.detections.size(), max_dets));
        w.WriteU32(det_count);
        for (uint32_t i = 0; i < det_count; ++i) {
            const auto& d = rad.detections[i];
            w.WriteF32(d.range_m);
            w.WriteF32(d.azimuth_rad);
            w.WriteF32(d.radial_velocity_mps);
            w.WriteF32(d.intensity_db);
        }
    } else if (rec.uss.has_value()) {
        w.WriteF32(rec.uss->range_m);
    } else {
        w.WriteU32(0u);
    }

    *out = w.TakeBuffer();
    *original_bytes_out = static_cast<uint32_t>(out->size());
}

struct ObserverStepBundle {
    uint64_t request_id = 0;
    ipc::StepRespMsg step_resp{};
    AppStepSummary summary{};
};

struct ActiveLeaseRecord {
    uint64_t client_id = 0;
    RunBatchId run_batch = 0;
    uint32_t stream_id = 0;
    uint64_t sample_id = 0;
    uint64_t shm_seq = 0;
    int64_t issued_wall_ns = 0;
};

struct PendingBarrierRecord {
    uint64_t client_id = 0;
    RunBatchId run_id = 0;
    uint64_t request_id = 0;
    uint64_t step_index = 0;
    uint32_t expected_samples = 0;
    int64_t created_wall_ns = 0;
};

struct ClientSession {
    uint64_t session_id = 0;
    bool connected = false;
    std::string client_name;
    uint32_t roles_mask = 0;
    bool hil_mode = false;
    bool subscribed = false;
    bool subscribe_all = false;
    bool include_ground_truth = false;

    bool shm_active = false;
    std::string shm_name;
    ShmRingChannel shm;
    uint64_t next_shm_seq = 1;

    uint64_t next_subscription_id = 1;
    std::unordered_set<uint32_t> subscribed_stream_ids;
    std::unordered_map<uint64_t, uint32_t> sub_id_to_stream;

    // Bounded non-blocking outbound queue for concurrent kObserver sessions.
    std::mutex obs_mu;
    std::deque<std::shared_ptr<const ObserverStepBundle>> obs_queue;
    static constexpr size_t kMaxObserverQueueDepth = 16u;

    bool IsAdvancing() const { return HasRole(roles_mask, ClientRole::kAdvancingClient); }
};

struct BarrierKey {
    uint64_t client_id = 0;
    uint64_t step_index = 0;

    bool operator==(const BarrierKey& o) const {
        return client_id == o.client_id && step_index == o.step_index;
    }
};

struct BarrierKeyHash {
    size_t operator()(const BarrierKey& k) const {
        return std::hash<uint64_t>{}(k.client_id) ^ (std::hash<uint64_t>{}(k.step_index) << 1u);
    }
};

}  // namespace

struct SimIpcServer::SharedState {
    mutable std::mutex sim_mu;
    std::unique_ptr<SimEngineApp> app;
    bool config_loaded = false;
    uint64_t advancing_client_id = 0;
    uint64_t step_counter = 0;

    // HIL catalog, honest PTP probe status & deadline monitor synced with app->RunBatch()
    HilStreamCatalog hil_catalog{};
    std::unique_ptr<HilDeadlineMonitor> hil_monitor;
    bool hil_ptp_hardware_locked = false;
    bool hil_ptp_simulated_local = false;
    uint64_t next_hil_group_id = 0;

    // Active sessions & real lease / barrier tracking
    std::unordered_map<uint64_t, std::shared_ptr<ClientSession>> sessions;
    uint64_t next_lease_id = 1;
    std::unordered_map<uint64_t, ActiveLeaseRecord> active_leases;
    std::unordered_map<uint64_t, std::unordered_set<uint64_t>> active_leases_by_client;
    std::unordered_map<BarrierKey, PendingBarrierRecord, BarrierKeyHash> pending_barriers;

    void RebuildHilCatalogLocked(const IpcServerConfig& cfg) {
        hil_catalog = HilStreamCatalog{};
        hil_monitor.reset();
        hil_ptp_hardware_locked = false;
        hil_ptp_simulated_local = false;
        next_hil_group_id = 0;
        if (!app || !config_loaded) return;

        const EffectiveConfig& ecfg = app->Config();
        hil_catalog.run_batch = app->RunBatch();
        hil_catalog.sync_group_id = 1;
        hil_catalog.config_version = ecfg.config_version > 0 ? ecfg.config_version : 1u;
        hil_catalog.calibration_version = 1;
        hil_catalog.strict_mode = ecfg.run.time.strict;

        HilDeadlineBudget budget{};
        if (ecfg.engine.hil_compute_deadline_ms > 0.0) {
            budget.compute_deadline_ns =
                static_cast<int64_t>(std::llround(ecfg.engine.hil_compute_deadline_ms * 1e6));
        } else if (!hil_catalog.strict_mode) {
            // Non-strict local software-loopback HIL bench budget accommodates full
            // un-truncated 1080p multi-camera frames without spurious CI misses.
            budget.compute_deadline_ns = 500000000LL;  // 500 ms
        }
        if (ecfg.engine.hil_delivery_deadline_ms > 0.0) {
            budget.delivery_deadline_ns =
                static_cast<int64_t>(std::llround(ecfg.engine.hil_delivery_deadline_ms * 1e6));
        } else if (!hil_catalog.strict_mode) {
            budget.delivery_deadline_ns = 1000000000LL;  // 1000 ms
        }
        if (ecfg.engine.hil_ack_deadline_ms > 0.0) {
            budget.ack_deadline_ns =
                static_cast<int64_t>(std::llround(ecfg.engine.hil_ack_deadline_ms * 1e6));
        } else if (!hil_catalog.strict_mode) {
            budget.ack_deadline_ns = 1500000000LL;  // 1500 ms
        }
        if (ecfg.engine.hil_control_deadline_ms > 0.0) {
            budget.control_deadline_ns =
                static_cast<int64_t>(std::llround(ecfg.engine.hil_control_deadline_ms * 1e6));
            budget.control_applicable = true;
        } else if (!hil_catalog.strict_mode) {
            budget.control_deadline_ns = 2000000000LL;  // 2000 ms
        }
        if (budget.ack_deadline_ns < budget.delivery_deadline_ns) {
            budget.ack_deadline_ns = budget.delivery_deadline_ns + 5000000LL;
        }
        hil_catalog.budget = budget;

        const auto streams = app->Streams().ListStreams();
        std::unordered_map<std::string, uint32_t> sensor_to_stream;
        for (const auto& s : streams) {
            if (s.output_kind == StreamOutputKind::kColor) {
                sensor_to_stream[s.sensor_id] = s.stream_id;
            }
        }

        uint8_t bit_idx = 0;
        for (const auto& scfg : ecfg.sensors.sensors) {
            if (scfg.type != SensorType::kCamera) continue;
            auto sit = sensor_to_stream.find(scfg.id);
            if (sit == sensor_to_stream.end() || bit_idx >= 64) continue;

            HilStreamSpec hs{};
            hs.camera_id = scfg.id;
            hs.stream_id = sit->second;
            hs.bit_index = bit_idx++;
            if (scfg.frequency_num > 0 && scfg.frequency_den > 0) {
                hs.rate_num = scfg.frequency_num;
                hs.rate_den = scfg.frequency_den;
            } else {
                hs.rate_num =
                    static_cast<int64_t>(scfg.frequency_hz > 0.0 ? scfg.frequency_hz : 30.0);
                hs.rate_den = 1;
            }
            hs.phase = scfg.phase;
            uint32_t w = scfg.width > 0 ? static_cast<uint32_t>(scfg.width) : 320u;
            uint32_t h = scfg.height > 0 ? static_cast<uint32_t>(scfg.height) : 180u;
            if ((w & 1u) != 0u) ++w;
            if ((h & 1u) != 0u) ++h;
            hs.width = w;
            hs.height = h;
            hs.pixel_format = scfg.pixel_format;
            hs.stride_bytes = CalcStrideBytes(hs.pixel_format, hs.width);
            hs.frame_bytes = CalcFrameBytes(hs.pixel_format, hs.width, hs.height);
            hs.priority = hs.bit_index;
            hil_catalog.AddStream(hs);
        }

        const LocalPtpProbeResult ptp_probe = ProbeLocalPtpClock();
        const bool hw_ptp_ok = ptp_probe.hardware_device_present && ptp_probe.kernel_clock_synced &&
                               ptp_probe.estimated_error_ns <= hil_catalog.budget.max_ptp_error_bound_ns;
        hil_ptp_hardware_locked = hw_ptp_ok;

        if (!hil_catalog.Streams().empty() && hil_catalog.Freeze() == SimErrorCode::kOk) {
            hil_monitor = std::make_unique<HilDeadlineMonitor>(hil_catalog);
            PtpClockStatus ptp{};
            ptp.mapping_version = 1;
            ptp.offset_ns = 0;
            if (hil_catalog.strict_mode && !cfg.allow_simulated_ptp_for_local_hil) {
                // Strict HIL mode: report honest hardware PTP lock state (false when no PTP HW).
                ptp.locked = hw_ptp_ok;
                ptp.error_bound_ns =
                    hw_ptp_ok ? ptp_probe.estimated_error_ns
                              : (hil_catalog.budget.max_ptp_error_bound_ns + 1);
                hil_ptp_simulated_local = false;
            } else {
                // Non-strict / local loopback test mode: share local CLOCK_MONOTONIC domain and
                // explicitly flag simulated_local when hardware PTP is absent.
                ptp.locked = true;
                ptp.error_bound_ns = hw_ptp_ok ? ptp_probe.estimated_error_ns : 0;
                hil_ptp_simulated_local = !hw_ptp_ok;
            }
            hil_monitor->SetPtpStatus(ptp);
        }

        app->Metrics().SetGauge("ipc.hil.strict_mode", hil_catalog.strict_mode ? 1.0 : 0.0);
        app->Metrics().SetGauge("ipc.hil.ptp_hardware_locked",
                                hil_ptp_hardware_locked ? 1.0 : 0.0);
        app->Metrics().SetGauge("ipc.hil.ptp_simulated_local",
                                hil_ptp_simulated_local ? 1.0 : 0.0);
    }

    size_t ReclaimClientLeasesLocked(uint64_t client_id) {
        auto it = active_leases_by_client.find(client_id);
        if (it == active_leases_by_client.end()) return 0;
        const size_t reclaimed = it->second.size();
        for (uint64_t lid : it->second) {
            active_leases.erase(lid);
        }
        active_leases_by_client.erase(it);
        if (app) {
            app->Metrics().SetGauge("ipc.active_leases",
                                    static_cast<double>(active_leases.size()));
            if (reclaimed > 0) {
                app->Metrics().IncrementCounter("ipc.leases_reclaimed_on_disconnect", reclaimed);
            }
        }
        return reclaimed;
    }

    size_t ReclaimLeasesForOldRunLocked(RunBatchId old_run) {
        size_t reclaimed = 0;
        for (auto it = active_leases.begin(); it != active_leases.end();) {
            if (it->second.run_batch == old_run) {
                auto cit = active_leases_by_client.find(it->second.client_id);
                if (cit != active_leases_by_client.end()) {
                    cit->second.erase(it->first);
                    if (cit->second.empty()) active_leases_by_client.erase(cit);
                }
                it = active_leases.erase(it);
                ++reclaimed;
            } else {
                ++it;
            }
        }
        for (auto it = pending_barriers.begin(); it != pending_barriers.end();) {
            if (it->second.run_id == old_run) {
                it = pending_barriers.erase(it);
            } else {
                ++it;
            }
        }
        // Clear any queued observer bundles from the previous run batch (strict lock order: sim_mu -> obs_mu).
        for (auto& kv : sessions) {
            auto& obs = kv.second;
            if (!obs) continue;
            std::lock_guard<std::mutex> olk(obs->obs_mu);
            obs->obs_queue.clear();
        }
        if (app) {
            app->Metrics().SetGauge("ipc.active_leases",
                                    static_cast<double>(active_leases.size()));
            app->Metrics().SetGauge("ipc.pending_barriers",
                                    static_cast<double>(pending_barriers.size()));
        }
        return reclaimed;
    }

    void ClearClientBarriersLocked(uint64_t client_id) {
        for (auto it = pending_barriers.begin(); it != pending_barriers.end();) {
            if (it->first.client_id == client_id) {
                it = pending_barriers.erase(it);
            } else {
                ++it;
            }
        }
        if (app) {
            app->Metrics().SetGauge("ipc.pending_barriers",
                                    static_cast<double>(pending_barriers.size()));
        }
    }

    void RefreshWildcardObserverSubscriptionsLocked() {
        if (!app || !config_loaded) return;
        const auto all_streams = app->Streams().ListStreams();
        for (auto& kv : sessions) {
            auto& s = kv.second;
            if (!s || !s->subscribed || !s->subscribe_all) continue;
            s->subscribed_stream_ids.clear();
            s->sub_id_to_stream.clear();
            for (const auto& sd : all_streams) {
                if (sd.privileged_ground_truth && !s->include_ground_truth) continue;
                const uint64_t sub_id = s->next_subscription_id++;
                s->subscribed_stream_ids.insert(sd.stream_id);
                s->sub_id_to_stream[sub_id] = sd.stream_id;
            }
        }
    }

    bool HasSubscribedObserversLocked(uint64_t source_session_id) const {
        for (const auto& kv : sessions) {
            const auto& obs = kv.second;
            if (!obs || obs->session_id == source_session_id) continue;
            if (obs->connected && obs->subscribed && !obs->IsAdvancing()) {
                return true;
            }
        }
        return false;
    }

    void BroadcastStepToObserversLocked(uint64_t source_session_id,
                                        const std::shared_ptr<const ObserverStepBundle>& bundle) {
        if (!bundle) return;
        for (auto& kv : sessions) {
            auto& obs = kv.second;
            if (!obs || obs->session_id == source_session_id) continue;
            if (!obs->connected || !obs->subscribed || obs->IsAdvancing()) continue;
            std::lock_guard<std::mutex> olk(obs->obs_mu);
            if (obs->obs_queue.size() >= ClientSession::kMaxObserverQueueDepth) {
                obs->obs_queue.pop_front();
                if (app) app->Metrics().IncrementCounter("ipc.observer_dropped_steps");
            }
            obs->obs_queue.push_back(bundle);
        }
    }

    uint64_t server_instance_id = 0;
};

SimIpcServer::SimIpcServer(const IpcServerConfig& config)
    : config_(config), shared_(std::make_unique<SharedState>()) {
    shared_->server_instance_id = g_shm_server_instance_seq.fetch_add(1, std::memory_order_relaxed) + 1u;
    shared_->app = std::make_unique<SimEngineApp>(config_.app_options);
    if (!config_.initial_config_path.empty()) {
        ConfigLoadResult loaded = shared_->app->LoadConfig(config_.initial_config_path);
        if (loaded.ok) {
            shared_->config_loaded = true;
            shared_->RebuildHilCatalogLocked(config_);
        }
    }
}

SimIpcServer::~SimIpcServer() {
    Close();
}

SimErrorCode SimIpcServer::StartListening() {
    if (listening_) return SimErrorCode::kOk;
    SimErrorCode rc = SimErrorCode::kInvalidArgument;
    if (config_.transport == IpcTransportKind::kUnixDomainSocket) {
        rc = uds_server_.Listen(config_.uds_path);
    } else {
        rc = ipc::TcpListen(&tcp_server_, config_.tcp_host, config_.tcp_port);
    }
    if (rc == SimErrorCode::kOk) {
        listening_ = true;
    }
    return rc;
}

uint16_t SimIpcServer::BoundTcpPort() const {
    return tcp_server_.BoundPort();
}

const std::string& SimIpcServer::BoundTcpHost() const {
    return tcp_server_.BoundHost();
}

const std::string& SimIpcServer::BoundUdsPath() const {
    return uds_server_.Path();
}

uint64_t SimIpcServer::ActiveLeaseCount() const {
    std::lock_guard<std::mutex> lk(shared_->sim_mu);
    return static_cast<uint64_t>(shared_->active_leases.size());
}

uint64_t SimIpcServer::PendingBarrierCount() const {
    std::lock_guard<std::mutex> lk(shared_->sim_mu);
    return static_cast<uint64_t>(shared_->pending_barriers.size());
}

void SimIpcServer::RequestStop() {
    stop_requested_.store(true, std::memory_order_release);
}

void SimIpcServer::Close() {
    RequestStop();
    uds_server_.Close();
    tcp_server_.Close();
    listening_ = false;
}

SimErrorCode SimIpcServer::Run() {
    if (!listening_) {
        SimErrorCode rc = StartListening();
        if (rc != SimErrorCode::kOk) return rc;
    }

    struct WorkerSlot {
        std::thread thread;
        std::shared_ptr<std::atomic<bool>> finished;
    };

    std::vector<WorkerSlot> workers;
    auto reap_finished_workers = [&]() {
        for (auto it = workers.begin(); it != workers.end();) {
            if (it->finished->load(std::memory_order_acquire)) {
                if (it->thread.joinable()) it->thread.join();
                it = workers.erase(it);
            } else {
                ++it;
            }
        }
    };

    uint64_t next_session_id = 1;
    uint64_t accepted_sessions = 0;

    while (!stop_requested_.load(std::memory_order_acquire)) {
        reap_finished_workers();

        if (config_.max_sessions > 0 && accepted_sessions >= config_.max_sessions) {
            break;
        }

        std::unique_ptr<SocketWireTransport> client;
        if (config_.transport == IpcTransportKind::kUnixDomainSocket) {
            client = uds_server_.Accept(config_.accept_poll_ms);
        } else {
            client = tcp_server_.Accept(config_.accept_poll_ms);
        }
        if (!client) {
            continue;
        }

        const uint64_t sid = next_session_id++;
        ++accepted_sessions;
        auto done_flag = std::make_shared<std::atomic<bool>>(false);
        std::thread t([this, c = std::move(client), sid, done_flag]() mutable {
            HandleSession(std::move(c), sid);
            handled_sessions_.fetch_add(1, std::memory_order_acq_rel);
            done_flag->store(true, std::memory_order_release);
        });
        workers.push_back(WorkerSlot{std::move(t), std::move(done_flag)});
    }

    for (auto& w : workers) {
        if (w.thread.joinable()) {
            w.thread.join();
        }
    }
    workers.clear();
    return SimErrorCode::kOk;
}

void SimIpcServer::HandleSession(std::unique_ptr<SocketWireTransport> transport,
                                 uint64_t session_id) {
    auto sess = std::make_shared<ClientSession>();
    sess->session_id = session_id;
    {
        std::lock_guard<std::mutex> lk(shared_->sim_mu);
        shared_->sessions[session_id] = sess;
    }

    const uint32_t safe_wire_cap = std::min<uint32_t>(
        config_.max_inline_payload_bytes > 0 ? config_.max_inline_payload_bytes
                                             : ipc::kMaxSafeIpcPayloadBytes,
        kMaxSafeWireBodyBytes);

    auto register_tracked_lease = [&](SensorSampleHeader& hdr,
                                      RunBatchId run_batch,
                                      uint64_t shm_seq) {
        std::lock_guard<std::mutex> lk(shared_->sim_mu);
        const uint64_t lid = shared_->next_lease_id++;
        hdr.lease.run_batch = run_batch;
        hdr.lease.pool_id = static_cast<uint32_t>(session_id & 0xFFFFFFFFu);
        hdr.lease.slot_index = static_cast<uint32_t>(shm_seq & 0xFFFFFFFFu);
        hdr.lease.generation = 1u;
        hdr.lease.lease_id = lid;

        shared_->active_leases[lid] = ActiveLeaseRecord{
            session_id, run_batch, hdr.stream_id, hdr.sample_id, shm_seq, MonotonicNowNs()};
        shared_->active_leases_by_client[session_id].insert(lid);
        if (shared_->app) {
            shared_->app->Metrics().SetGauge("ipc.active_leases",
                                             static_cast<double>(shared_->active_leases.size()));
        }
    };

    auto register_pending_barrier = [&](RunBatchId run_id,
                                        uint64_t request_id,
                                        uint64_t step_index,
                                        uint32_t expected_samples) {
        std::lock_guard<std::mutex> lk(shared_->sim_mu);
        shared_->pending_barriers[BarrierKey{session_id, step_index}] = PendingBarrierRecord{
            session_id, run_id, request_id, step_index, expected_samples, MonotonicNowNs()};
        if (shared_->app) {
            shared_->app->Metrics().SetGauge(
                "ipc.pending_barriers", static_cast<double>(shared_->pending_barriers.size()));
        }
    };

    auto send_standard_sample = [&](const DeliveredSensorRecord& rec,
                                    RunBatchId run_batch,
                                    uint64_t request_id) -> SimErrorCode {
        ipc::SensorSampleMsg sm{};
        sm.header = rec.header;
        sm.sensor_kind = (rec.output_kind == StreamOutputKind::kGroundTruth)
                             ? ipc::IpcSensorKind::kGroundTruth
                             : MapSensorType(rec.sensor_type);
        sm.width = rec.width;
        sm.height = rec.height;
        sm.pixel_format = rec.pixel_format;

        std::vector<uint8_t> tx_buf;
        uint32_t orig_bytes = 0;
        const uint32_t cap = std::max<uint32_t>(
            sess->shm_active ? sess->shm.SlotPayloadBytes() : 0u, safe_wire_cap);
        BuildTransportPayload(rec, cap, &tx_buf, &orig_bytes);
        sm.payload_bytes = static_cast<uint32_t>(tx_buf.size());
        sm.original_payload_bytes = orig_bytes;
        sm.checksum = HilEdfSender::ComputeChecksum(tx_buf);

        uint64_t used_shm_seq = 0;
        if (sess->shm_active && !tx_buf.empty() &&
            tx_buf.size() <= sess->shm.SlotPayloadBytes()) {
            const uint64_t seq = sess->next_shm_seq++;
            SimErrorCode prc =
                sess->shm.Push(tx_buf.data(), static_cast<uint32_t>(tx_buf.size()), seq);
            if (prc == SimErrorCode::kOk) {
                sm.payload_in_shm = true;
                sm.shm_seq = seq;
                used_shm_seq = seq;
            } else {
                sm.payload_in_shm = false;
                sm.inline_payload = std::move(tx_buf);
            }
        } else {
            sm.payload_in_shm = false;
            sm.inline_payload = std::move(tx_buf);
        }

        register_tracked_lease(sm.header, run_batch, used_shm_seq);

        WireFrame sf = ipc::MakeFrame(WireMessageType::kSensorSample,
                                      ipc::EncodeStandardSample(sm),
                                      request_id,
                                      run_batch,
                                      rec.header.sample_time_end);
        return transport->SendFrame(sf);
    };

    auto send_step_manifest = [&](const AppStepSummary& summary,
                                  RunBatchId run_id,
                                  uint64_t request_id,
                                  const std::unordered_set<uint32_t>& sub_ids,
                                  uint32_t total_expected) -> SimErrorCode {
        ipc::StepManifestMsg man{};
        man.run_id = run_id;
        man.request_id = request_id;
        man.step_index = summary.step_index;
        man.t_start = summary.t_start;
        man.t_end = summary.t_end;
        man.status = summary.code;
        man.total_expected_samples = total_expected;

        std::map<uint32_t, ipc::StepManifestEntry> by_stream;
        for (const auto& rec : summary.samples) {
            if (!sub_ids.empty() && sub_ids.count(rec.header.stream_id) == 0) {
                continue;
            }
            auto& entry = by_stream[rec.header.stream_id];
            entry.stream_id = rec.header.stream_id;
            entry.sensor_id = rec.sensor_id;
            entry.expected_count += 1;
            entry.expected_sequences.push_back(rec.header.sequence);
        }
        for (auto& kv : by_stream) {
            man.streams.push_back(std::move(kv.second));
        }
        return transport->SendFrame(ipc::MakeFrame(WireMessageType::kStepManifest,
                                                   ipc::EncodeStepManifest(man),
                                                   request_id, run_id, summary.t_end));
    };

    auto emit_hil_groups_for_step = [&](const AppStepSummary& summary,
                                        RunBatchId run_batch,
                                        uint64_t request_id,
                                        int64_t step_start_wall_ns,
                                        int64_t step_done_wall_ns,
                                        const std::unordered_set<uint32_t>& sub_ids,
                                        uint64_t* groups_sent_out) -> SimErrorCode {
        // Build manifests & EDF tasks under sim_mu, then send frames unlocked.
        struct PreparedGroup {
            FrameGroupManifest manifest;
        };
        std::vector<PreparedGroup> prepared_groups;
        std::unordered_map<uint64_t, FrameGroupManifest> manifest_by_group;
        std::unordered_map<uint32_t, HilStreamSpec> spec_by_stream;
        std::vector<const DeliveredSensorRecord*> non_cam_records;
        HilEdfSender edf_sender(256u, 192u);
        const int64_t compute_done_ns = std::max<int64_t>(step_done_wall_ns, step_start_wall_ns + 1);

        {
            std::lock_guard<std::mutex> lk(shared_->sim_mu);
            std::map<RationalTime, std::vector<const DeliveredSensorRecord*>> cam_groups;
            for (const auto& rec : summary.samples) {
                if (!sub_ids.empty() && sub_ids.count(rec.header.stream_id) == 0) {
                    continue;
                }
                if (rec.sensor_type == SensorType::kCamera &&
                    shared_->hil_catalog.IsFrozen() &&
                    shared_->hil_catalog.FindByStreamId(rec.header.stream_id) != nullptr) {
                    cam_groups[rec.header.sample_time_end].push_back(&rec);
                } else {
                    non_cam_records.push_back(&rec);
                }
            }

            const int64_t enqueue_now = std::max<int64_t>(MonotonicNowNs(), compute_done_ns);
            for (const auto& kv : cam_groups) {
                const RationalTime& sample_time = kv.first;
                const auto& recs = kv.second;

                uint64_t due_bitmap = 0;
                for (const auto* r : recs) {
                    const HilStreamSpec* sp =
                        shared_->hil_catalog.FindByStreamId(r->header.stream_id);
                    if (sp) due_bitmap |= (1ULL << sp->bit_index);
                }
                if (due_bitmap == 0) continue;

                FrameGroupManifest manifest{};
                manifest.key.run_batch = run_batch;
                manifest.key.sync_group_id = shared_->hil_catalog.sync_group_id;
                manifest.key.frame_group_id = ++shared_->next_hil_group_id;
                manifest.key.sample_time = sample_time;
                // Record pre-step wall timestamp so compute_latency_ns measures real step+render time.
                manifest.release_wall_ns = step_start_wall_ns;
                manifest.due_stream_bitmap = due_bitmap;
                manifest.pacing_version = 1;
                manifest.config_version = shared_->hil_catalog.config_version;
                manifest.calibration_version = shared_->hil_catalog.calibration_version;

                if (shared_->hil_monitor) {
                    shared_->hil_monitor->RecordGroupScheduled(manifest);
                    shared_->hil_monitor->MarkGroupReleased(manifest.key.frame_group_id);
                    shared_->hil_monitor->RecordComputeDone(manifest.key.frame_group_id,
                                                            compute_done_ns);
                }

                prepared_groups.push_back(PreparedGroup{manifest});
                manifest_by_group[manifest.key.frame_group_id] = manifest;

                for (const auto* r : recs) {
                    const HilStreamSpec* sp =
                        shared_->hil_catalog.FindByStreamId(r->header.stream_id);
                    if (!sp) continue;
                    spec_by_stream[sp->stream_id] = *sp;

                    std::vector<uint8_t> frame_payload;
                    uint32_t orig_bytes = 0;
                    BuildTransportPayload(*r, safe_wire_cap, &frame_payload, &orig_bytes);
                    if (frame_payload.empty()) {
                        frame_payload.assign(4096u,
                                             static_cast<uint8_t>(r->header.sequence & 0xFFu));
                    }

                    HilSendTask task{};
                    task.frame_group_id = manifest.key.frame_group_id;
                    task.stream_id = sp->stream_id;
                    task.camera_id = sp->camera_id;
                    task.sample_id = r->header.sample_id;
                    task.stream_seq = r->header.sequence;
                    task.deadline_ns =
                        manifest.release_wall_ns + shared_->hil_catalog.budget.delivery_deadline_ns;
                    task.priority = sp->priority;
                    task.ready_wall_ns = compute_done_ns;
                    task.lease = r->header.lease;
                    task.payload = std::move(frame_payload);
                    edf_sender.Enqueue(std::move(task), enqueue_now);
                }
            }
        }

        // Send all FrameGroupManifest headers first so the receiver registers every group
        // before EDF-scheduled stream fragments arrive.
        for (const auto& pg : prepared_groups) {
            WireFrame mf = ipc::MakeControlFrame(ipc::ControlOp::kHilGroupManifest,
                                                 ipc::EncodeHilGroupManifest(pg.manifest),
                                                 request_id,
                                                 pg.manifest.key.run_batch,
                                                 pg.manifest.key.sample_time);
            SimErrorCode s_rc = transport->SendFrame(mf);
            if (s_rc != SimErrorCode::kOk) return s_rc;
            if (groups_sent_out) ++(*groups_sent_out);
        }

        // Dispatch camera streams via HilEdfSender (earliest-deadline + priority ordering,
        // automatically shedding expired frames whose delivery deadline has passed).
        const uint32_t mtu = std::max<uint32_t>(1024u, config_.hil_mtu_bytes);
        HilSendRecord send_rec{};
        while (edf_sender.DispatchNext(std::max<int64_t>(MonotonicNowNs(), compute_done_ns),
                                       &send_rec)) {
            auto mit = manifest_by_group.find(send_rec.task.frame_group_id);
            auto sit = spec_by_stream.find(send_rec.task.stream_id);
            if (mit == manifest_by_group.end() || sit == spec_by_stream.end()) continue;

            auto frags = HilEdfSender::FragmentPayload(
                mit->second, sit->second, send_rec.task.sample_id, send_rec.task.stream_seq,
                send_rec.task.sample_id, send_rec.task.payload, mtu);

            for (const auto& frag : frags) {
                WireFrame ff = ipc::MakeFrame(WireMessageType::kSensorSample,
                                              ipc::EncodeHilFragment(frag),
                                              request_id,
                                              mit->second.key.run_batch,
                                              mit->second.key.sample_time);
                SimErrorCode s_rc = transport->SendFrame(ff);
                if (s_rc != SimErrorCode::kOk) return s_rc;
            }
        }

        if (edf_sender.ShedExpiredCount() > 0) {
            std::lock_guard<std::mutex> lk(shared_->sim_mu);
            if (shared_->app) {
                shared_->app->Metrics().IncrementCounter("ipc.hil.edf_shed_expired",
                                                         edf_sender.ShedExpiredCount());
            }
        }

        for (const auto* r : non_cam_records) {
            SimErrorCode s_rc = send_standard_sample(*r, run_batch, request_id);
            if (s_rc != SimErrorCode::kOk) return s_rc;
        }
        return SimErrorCode::kOk;
    };

    auto execute_step_locked = [&](uint64_t req_id,
                                   ipc::StepRespMsg* sresp_out,
                                   AppStepSummary* summary_out,
                                   int64_t* step_start_ns_out,
                                   int64_t* step_done_ns_out) {
        const uint64_t gpu_frames_before =
            shared_->app->Metrics().GetCounter("gpu.frames_rendered");

        const int64_t t_start_ns = MonotonicNowNs();
        AppStepSummary summary =
            (shared_->app->Config().run.time.mode == SteppingMode::kSynchronous)
                ? shared_->app->Step()
                : shared_->app->RunAutoInterval();
        const int64_t t_done_ns = MonotonicNowNs();

        const double step_wall_ms =
            static_cast<double>(std::max<int64_t>(0, t_done_ns - t_start_ns)) / 1e6;
        const uint64_t gpu_frames_after =
            shared_->app->Metrics().GetCounter("gpu.frames_rendered");

        double render_gpu_ms = 0.0;
        if (gpu_frames_after > gpu_frames_before) {
            const auto gstats = shared_->app->Metrics().GetWindowStats("gpu.frame_group_total_ms");
            if (gstats.count > 0) render_gpu_ms = gstats.mean;
        }
        double physics_ms = 0.0;
        {
            const auto pstats = shared_->app->Metrics().GetWindowStats("physics.step_ms");
            if (pstats.count > 0) physics_ms = pstats.mean;
        }
        double sensor_cpu_ms = 0.0;
        {
            const auto sstats = shared_->app->Metrics().GetWindowStats("sensors.cpu_ms");
            if (sstats.count > 0) sensor_cpu_ms = sstats.mean;
        }

        ipc::StepRespMsg sresp{};
        sresp.run_id = shared_->app->RunBatch();
        sresp.request_id = req_id;
        sresp.step_index = summary.step_index;
        sresp.t_start = summary.t_start;
        sresp.t_end = summary.t_end;
        sresp.error = summary.code;
        sresp.error_detail = summary.error;
        sresp.ego_commits_in_step = summary.ego_commits_in_step;
        sresp.total_ego_commits = summary.total_ego_commits;
        sresp.lidar_scan_completed = summary.lidar_scan_completed;
        sresp.ego_x = summary.ego_state_at_step_end.pose.translation.x;
        sresp.ego_y = summary.ego_state_at_step_end.pose.translation.y;
        sresp.ego_z = summary.ego_state_at_step_end.pose.translation.z;
        sresp.ego_vx = summary.ego_state_at_step_end.velocity.x;
        sresp.ego_vy = summary.ego_state_at_step_end.velocity.y;
        sresp.ego_vz = summary.ego_state_at_step_end.velocity.z;
        sresp.step_wall_ms = step_wall_ms;
        sresp.physics_ms = physics_ms;
        sresp.render_gpu_ms = render_gpu_ms;
        sresp.sensor_cpu_ms = sensor_cpu_ms;

        if (summary.code == SimErrorCode::kOk) {
            ++shared_->step_counter;
        }

        *sresp_out = std::move(sresp);
        *summary_out = std::move(summary);
        *step_start_ns_out = t_start_ns;
        *step_done_ns_out = t_done_ns;
    };

    auto flush_observer_queue = [&]() -> bool {
        if (!sess->connected || sess->IsAdvancing()) return true;
        while (!stop_requested_.load(std::memory_order_acquire) && transport->IsOpen()) {
            std::shared_ptr<const ObserverStepBundle> bundle;
            {
                std::lock_guard<std::mutex> olk(sess->obs_mu);
                if (sess->obs_queue.empty()) break;
                bundle = std::move(sess->obs_queue.front());
                sess->obs_queue.pop_front();
            }
            if (!bundle) continue;

            std::unordered_set<uint32_t> sub_ids;
            RunBatchId cur_run = 0;
            {
                std::lock_guard<std::mutex> lk(shared_->sim_mu);
                sub_ids = sess->subscribed_stream_ids;
                cur_run = shared_->app ? shared_->app->RunBatch() : 0;
            }
            // Drop any stale observer bundle from a previous run batch (e.g. raced with Reset/Reload).
            if (cur_run != 0 && bundle->step_resp.run_id != cur_run) {
                continue;
            }

            uint32_t sent_count = 0;
            for (const auto& rec : bundle->summary.samples) {
                if (stop_requested_.load(std::memory_order_acquire)) {
                    return false;
                }
                if (!sub_ids.empty() && sub_ids.count(rec.header.stream_id) == 0) {
                    continue;
                }
                if (send_standard_sample(rec, bundle->step_resp.run_id, bundle->request_id) !=
                    SimErrorCode::kOk) {
                    return false;
                }
                ++sent_count;
            }
            if (send_step_manifest(bundle->summary, bundle->step_resp.run_id, bundle->request_id,
                                   sub_ids, sent_count) != SimErrorCode::kOk) {
                return false;
            }
            ipc::StepRespMsg obs_resp = bundle->step_resp;
            obs_resp.delivered_samples = sent_count;
            register_pending_barrier(obs_resp.run_id, bundle->request_id, obs_resp.step_index,
                                     sent_count);
            if (transport->SendFrame(ipc::MakeFrame(WireMessageType::kStepResponse,
                                                    ipc::EncodeStepResp(obs_resp),
                                                    bundle->request_id, obs_resp.run_id,
                                                    obs_resp.t_end)) != SimErrorCode::kOk) {
                return false;
            }
        }
        return !stop_requested_.load(std::memory_order_acquire);
    };

    const int idle_poll_ms =
        std::min<int>(50, config_.accept_poll_ms > 0 ? config_.accept_poll_ms : 50);

    bool session_done = false;
    while (!session_done && !stop_requested_.load(std::memory_order_acquire) &&
           transport->IsOpen()) {
        if (!flush_observer_queue()) {
            break;
        }

        // Poll socket readiness in short slices without reading partial wire bytes so the
        // TCP/UDS frame stream can never desynchronize and RequestStop() exits promptly.
        const int poll_ms = (sess->connected && !sess->IsAdvancing()) ? 5 : idle_poll_ms;
        const PollReadState prs = PollSocketReadable(transport->Fd(), poll_ms);
        if (prs == PollReadState::kTimeout) {
            continue;
        }
        if (prs == PollReadState::kClosedOrError) {
            break;
        }

        WireFrame req{};
        SimErrorCode rrc = transport->RecvFrame(&req, config_.client_recv_timeout_ms);
        if (rrc != SimErrorCode::kOk) {
            // Any mid-frame timeout or I/O failure leaves stream boundaries indeterminate: abort cleanly.
            break;
        }

        const uint64_t req_id = req.header.request_id;
        RunBatchId active_run = 1;
        {
            std::lock_guard<std::mutex> lk(shared_->sim_mu);
            active_run = shared_->app ? shared_->app->RunBatch() : 1;
        }

        switch (req.header.msg_type) {
            case WireMessageType::kConnect: {
                ipc::ConnectReq creq{};
                ipc::ConnectAck cack{};
                cack.protocol_version = kWireProtocolVersion;
                cack.client_id = session_id;

                if (!ipc::DecodeConnectReq(req.payload, &creq)) {
                    std::lock_guard<std::mutex> lk(shared_->sim_mu);
                    cack.run_id = shared_->app ? shared_->app->RunBatch() : 1;
                    cack.lifecycle_state =
                        shared_->app ? shared_->app->State() : LifecycleState::kCreated;
                    cack.status = SimErrorCode::kInvalidArgument;
                    cack.error_message = "Malformed Connect request";
                } else if (creq.protocol_version != kWireProtocolVersion) {
                    std::lock_guard<std::mutex> lk(shared_->sim_mu);
                    cack.run_id = shared_->app ? shared_->app->RunBatch() : 1;
                    cack.lifecycle_state =
                        shared_->app ? shared_->app->State() : LifecycleState::kCreated;
                    cack.status = SimErrorCode::kUnsupportedSchemaVersion;
                    cack.error_message = "Unsupported protocol version";
                } else {
                    uint32_t req_shm_bytes = config_.shm_slot_payload_bytes;
                    uint64_t srv_inst_id = 0;
                    bool connect_ok = true;
                    {
                        std::lock_guard<std::mutex> lk(shared_->sim_mu);
                        cack.run_id = shared_->app ? shared_->app->RunBatch() : 1;
                        cack.lifecycle_state =
                            shared_->app ? shared_->app->State() : LifecycleState::kCreated;
                        srv_inst_id = shared_->server_instance_id;

                        if (sess->connected) {
                            connect_ok = false;
                            cack.status = SimErrorCode::kInvalidState;
                            cack.error_message = "Session is already connected";
                        } else if (HasRole(creq.requested_roles, ClientRole::kAdvancingClient)) {
                            if (shared_->advancing_client_id != 0 &&
                                shared_->advancing_client_id != session_id) {
                                connect_ok = false;
                                cack.status = SimErrorCode::kRoleConflict;
                                cack.error_message =
                                    "Another kAdvancingClient session is already active";
                            } else {
                                shared_->advancing_client_id = session_id;
                            }
                        }

                        if (connect_ok) {
                            sess->connected = true;
                            sess->client_name = creq.client_name.empty()
                                                    ? ("client_" + std::to_string(session_id))
                                                    : creq.client_name;
                            sess->roles_mask = creq.requested_roles;
                            sess->hil_mode = creq.hil_mode;
                            req_shm_bytes = ComputeRequiredShmSlotBytes(
                                shared_->app.get(), shared_->config_loaded,
                                config_.shm_slot_payload_bytes, safe_wire_cap);
                        }
                    }

                    if (connect_ok) {
                        const bool is_uds =
                            (config_.transport == IpcTransportKind::kUnixDomainSocket);
                        if (creq.prefer_shm && is_uds && config_.enable_shm_for_uds) {
                            std::string shm_name = "/gs_sim_" + std::to_string(::getpid()) + "_" +
                                                   std::to_string(srv_inst_id) + "_" +
                                                   std::to_string(session_id);
                            uint32_t candidate_slots[3] = {
                                std::max<uint32_t>(4u, config_.shm_slot_count), 8u, 4u};
                            SimErrorCode shm_rc = SimErrorCode::kInvalidState;
                            uint32_t actual_slots = 0;
                            for (uint32_t sc : candidate_slots) {
                                shm_rc = sess->shm.Create(shm_name, sc, req_shm_bytes);
                                if (shm_rc == SimErrorCode::kOk) {
                                    actual_slots = sc;
                                    break;
                                }
                            }
                            if (shm_rc == SimErrorCode::kOk) {
                                sess->shm_active = true;
                                sess->shm_name = shm_name;
                                cack.supports_shm = true;
                                cack.shm_name = shm_name;
                                cack.shm_slot_count = actual_slots;
                                cack.shm_slot_payload_bytes = req_shm_bytes;
                            }
                        }
                        cack.status = SimErrorCode::kOk;
                    }
                }

                transport->SendFrame(ipc::MakeFrame(WireMessageType::kConnectAck,
                                                    ipc::EncodeConnectAck(cack),
                                                    req_id, cack.run_id));
                if (cack.status == SimErrorCode::kRoleConflict) {
                    session_done = true;
                }
                break;
            }

            case WireMessageType::kAcquireRole: {
                ipc::AcquireRoleReq areq{};
                ipc::AcquireRoleAck aack{};
                {
                    std::lock_guard<std::mutex> lk(shared_->sim_mu);
                    active_run = shared_->app ? shared_->app->RunBatch() : 1;
                    aack.run_id = active_run;
                    if (!sess->connected) {
                        aack.status = SimErrorCode::kInvalidState;
                        aack.error_message = "Must complete Connect before AcquireRole";
                    } else if (!ipc::DecodeAcquireRoleReq(req.payload, &areq)) {
                        aack.status = SimErrorCode::kInvalidArgument;
                        aack.error_message = "Malformed AcquireRole request";
                    } else if (req.header.run_id != 0 && req.header.run_id != active_run) {
                        aack.status = SimErrorCode::kInvalidState;
                        aack.error_message = "Stale run_id in AcquireRole";
                    } else if (HasRole(areq.requested_roles, ClientRole::kAdvancingClient) &&
                               shared_->advancing_client_id != 0 &&
                               shared_->advancing_client_id != session_id) {
                        aack.status = SimErrorCode::kRoleConflict;
                        aack.error_message =
                            "Another kAdvancingClient session already holds advancing role";
                    } else {
                        if (HasRole(areq.requested_roles, ClientRole::kAdvancingClient)) {
                            shared_->advancing_client_id = session_id;
                        }
                        sess->roles_mask |= areq.requested_roles;
                        aack.granted_roles = sess->roles_mask;
                        aack.status = SimErrorCode::kOk;
                        if (shared_->config_loaded && shared_->app) {
                            aack.ego_entity = shared_->app->EgoEntity();
                            if (HasRole(areq.requested_roles, ClientRole::kControlClient)) {
                                std::string src = areq.source_name.empty() ? sess->client_name
                                                                           : areq.source_name;
                                uint32_t mask = areq.control_domain_mask != 0
                                                    ? areq.control_domain_mask
                                                    : kAllControlDomainsMask;
                                aack.authority_generation =
                                    shared_->app->GrantEgoControlAuthority(src, mask);
                            }
                        }
                    }
                }
                transport->SendFrame(ipc::MakeFrame(WireMessageType::kAcquireRoleAck,
                                                    ipc::EncodeAcquireRoleAck(aack),
                                                    req_id, aack.run_id));
                break;
            }

            case WireMessageType::kSubscribe: {
                ipc::SubscribeReq sreq{};
                ipc::SubscribeAckMsg sack{};
                {
                    std::lock_guard<std::mutex> lk(shared_->sim_mu);
                    active_run = shared_->app ? shared_->app->RunBatch() : 1;
                    sack.run_id = active_run;

                    if (!sess->connected) {
                        sack.status = SimErrorCode::kInvalidState;
                        sack.error_message = "Must complete Connect before Subscribe";
                    } else if (!ipc::DecodeSubscribeReq(req.payload, &sreq)) {
                        sack.status = SimErrorCode::kInvalidArgument;
                        sack.error_message = "Malformed Subscribe request";
                    } else if (!shared_->config_loaded || !shared_->app) {
                        sack.status = SimErrorCode::kInvalidState;
                        sack.error_message = "Config/Scene must be loaded before Subscribe";
                    } else if (req.header.run_id != 0 && req.header.run_id != active_run) {
                        sack.status = SimErrorCode::kInvalidState;
                        sack.error_message = "Stale run_id in Subscribe";
                    } else {
                        if (sreq.hil_mode) {
                            sess->hil_mode = true;
                        }
                        bool want_all = false;
                        bool want_cameras = false;
                        std::unordered_set<std::string> explicit_ids;
                        for (const auto& id : sreq.sensor_ids) {
                            if (id == "*") want_all = true;
                            else if (id == "cameras") want_cameras = true;
                            else explicit_ids.insert(id);
                        }
                        if (sreq.sensor_ids.empty()) {
                            want_all = !sess->hil_mode;
                            want_cameras = sess->hil_mode;
                        }

                        std::unordered_map<std::string, const SensorConfig*> cfg_map;
                        for (const auto& sc : shared_->app->Config().sensors.sensors) {
                            cfg_map[sc.id] = &sc;
                        }

                        sess->subscribed_stream_ids.clear();
                        sess->sub_id_to_stream.clear();
                        sess->subscribe_all = want_all;
                        sess->include_ground_truth = sreq.include_ground_truth;
                        sess->subscribed = true;

                        const auto all_streams = shared_->app->Streams().ListStreams();
                        for (const auto& sd : all_streams) {
                            if (sd.privileged_ground_truth && !sreq.include_ground_truth) {
                                continue;
                            }
                            const bool is_cam = (sd.output_kind == StreamOutputKind::kColor);
                            const bool match =
                                want_all || (want_cameras && is_cam) ||
                                (explicit_ids.count(sd.sensor_id) > 0) ||
                                (explicit_ids.count(sd.stream_name) > 0);
                            if (!match) continue;

                            uint64_t sub_id = sess->next_subscription_id++;
                            sess->subscribed_stream_ids.insert(sd.stream_id);
                            sess->sub_id_to_stream[sub_id] = sd.stream_id;

                            ipc::SubscribedStreamInfo info{};
                            info.subscription_id = sub_id;
                            info.stream_id = sd.stream_id;
                            info.generation = 1;
                            info.sensor_id = sd.sensor_id;
                            info.stream_name = sd.stream_name;
                            info.sensor_kind = MapStreamOutputKind(sd.output_kind);
                            auto cit = cfg_map.find(sd.sensor_id);
                            if (cit != cfg_map.end()) {
                                const SensorConfig* sc = cit->second;
                                info.rate_num = sc->frequency_num > 0
                                                    ? sc->frequency_num
                                                    : static_cast<int64_t>(sc->frequency_hz);
                                info.rate_den = sc->frequency_den > 0 ? sc->frequency_den : 1;
                                info.width = sc->width > 0 ? static_cast<uint32_t>(sc->width) : 0u;
                                info.height =
                                    sc->height > 0 ? static_cast<uint32_t>(sc->height) : 0u;
                                info.pixel_format = sc->pixel_format;
                            }
                            sack.streams.push_back(std::move(info));
                        }

                        if (shared_->hil_catalog.IsFrozen()) {
                            sack.has_hil_catalog = true;
                            sack.hil_sync_group_id = shared_->hil_catalog.sync_group_id;
                            sack.hil_config_version = shared_->hil_catalog.config_version;
                            sack.hil_calibration_version =
                                shared_->hil_catalog.calibration_version;
                            sack.hil_strict_mode = shared_->hil_catalog.strict_mode;
                            sack.hil_ptp_hardware_locked = shared_->hil_ptp_hardware_locked;
                            sack.hil_ptp_simulated_local = shared_->hil_ptp_simulated_local;
                            sack.hil_budget = shared_->hil_catalog.budget;
                            sack.hil_streams = shared_->hil_catalog.Streams();
                        }
                        sack.status = SimErrorCode::kOk;
                    }
                }

                transport->SendFrame(ipc::MakeFrame(WireMessageType::kSubscribeAck,
                                                    ipc::EncodeSubscribeAck(sack),
                                                    req_id, sack.run_id));
                break;
            }

            case WireMessageType::kUnsubscribe: {
                ByteReader r(req.payload);
                uint64_t sub_id = 0;
                ipc::SubscribeAckMsg sack{};
                {
                    std::lock_guard<std::mutex> lk(shared_->sim_mu);
                    sack.run_id = shared_->app ? shared_->app->RunBatch() : 1;
                    if (!sess->connected) {
                        sack.status = SimErrorCode::kInvalidState;
                        sack.error_message = "Must complete Connect before Unsubscribe";
                    } else {
                        if (r.ReadU64(&sub_id)) {
                            auto it = sess->sub_id_to_stream.find(sub_id);
                            if (it != sess->sub_id_to_stream.end()) {
                                sess->subscribed_stream_ids.erase(it->second);
                                sess->sub_id_to_stream.erase(it);
                            }
                        }
                        sack.status = SimErrorCode::kOk;
                    }
                }
                transport->SendFrame(ipc::MakeFrame(WireMessageType::kSubscribeAck,
                                                    ipc::EncodeSubscribeAck(sack),
                                                    req_id, sack.run_id));
                break;
            }

            case WireMessageType::kStepRequest: {
                ipc::StepReqMsg sreq{};
                ipc::StepRespMsg sresp{};
                sresp.request_id = req_id;
                AppStepSummary summary{};
                int64_t step_start_ns = 0;
                int64_t step_done_ns = 0;
                std::unordered_set<uint32_t> sub_ids;
                bool step_executed = false;

                {
                    std::lock_guard<std::mutex> lk(shared_->sim_mu);
                    active_run = shared_->app ? shared_->app->RunBatch() : 1;
                    sresp.run_id = active_run;
                    sub_ids = sess->subscribed_stream_ids;

                    if (!sess->connected) {
                        sresp.error = SimErrorCode::kInvalidState;
                        sresp.error_detail = "Must complete Connect before StepRequest";
                    } else if (!ipc::DecodeStepReq(req.payload, &sreq)) {
                        sresp.error = SimErrorCode::kInvalidArgument;
                        sresp.error_detail = "Malformed StepRequest";
                    } else if (!sess->IsAdvancing()) {
                        sresp.error = SimErrorCode::kRoleConflict;
                        sresp.error_detail = "Observer client cannot advance simulation";
                    } else if (!shared_->config_loaded || !shared_->app) {
                        sresp.error = SimErrorCode::kInvalidState;
                        sresp.error_detail = "Config/Scene not loaded";
                    } else if (req.header.run_id != 0 && req.header.run_id != active_run) {
                        sresp.error = SimErrorCode::kInvalidState;
                        sresp.error_detail = "Stale run_id rejected on StepRequest";
                    } else {
                        if (shared_->app->State() == LifecycleState::kReady) {
                            SimErrorCode start_rc = shared_->app->Start();
                            if (start_rc != SimErrorCode::kOk) {
                                sresp.error = start_rc;
                                sresp.error_detail = shared_->app->LastError();
                            }
                        }

                        if (sresp.error == SimErrorCode::kOk) {
                            execute_step_locked(req_id, &sresp, &summary, &step_start_ns,
                                                &step_done_ns);
                            step_executed = (summary.code == SimErrorCode::kOk);
                            if (step_executed && shared_->HasSubscribedObserversLocked(session_id)) {
                                // Non-blocking broadcast to concurrent kObserver clients (only copy if present).
                                auto bundle = std::make_shared<ObserverStepBundle>();
                                bundle->request_id = req_id;
                                bundle->step_resp = sresp;
                                bundle->summary = summary;
                                shared_->BroadcastStepToObserversLocked(session_id, bundle);
                            }
                        }
                    }
                }

                if (step_executed) {
                    uint32_t sent_sample_count = 0;
                    if (sess->hil_mode) {
                        uint64_t gsent = 0;
                        SimErrorCode hrc = emit_hil_groups_for_step(
                            summary, sresp.run_id, req_id, step_start_ns, step_done_ns, sub_ids,
                            &gsent);
                        if (hrc != SimErrorCode::kOk) {
                            session_done = true;
                            break;
                        }
                        for (const auto& rec : summary.samples) {
                            if (sub_ids.empty() || sub_ids.count(rec.header.stream_id) > 0) {
                                ++sent_sample_count;
                            }
                        }
                    } else {
                        for (const auto& rec : summary.samples) {
                            if (!sub_ids.empty() && sub_ids.count(rec.header.stream_id) == 0) {
                                continue;
                            }
                            SimErrorCode src = send_standard_sample(rec, sresp.run_id, req_id);
                            if (src != SimErrorCode::kOk) {
                                session_done = true;
                                break;
                            }
                            ++sent_sample_count;
                        }
                        if (session_done) break;
                    }

                    sresp.delivered_samples = sent_sample_count;
                    if (send_step_manifest(summary, sresp.run_id, req_id, sub_ids,
                                           sent_sample_count) != SimErrorCode::kOk) {
                        session_done = true;
                        break;
                    }
                    // HIL clients confirm via DeliveryAck rather than BarrierAck; avoid leaking
                    // unbounded pending_barriers entries in HIL mode.
                    if (!sess->hil_mode) {
                        register_pending_barrier(sresp.run_id, req_id, summary.step_index,
                                                 sent_sample_count);
                    }
                }

                transport->SendFrame(ipc::MakeFrame(WireMessageType::kStepResponse,
                                                    ipc::EncodeStepResp(sresp),
                                                    req_id, sresp.run_id, sresp.t_end));
                break;
            }

            case WireMessageType::kBarrierAck: {
                ipc::BarrierAckMsg back{};
                if (sess->connected && ipc::DecodeBarrierAck(req.payload, &back)) {
                    std::lock_guard<std::mutex> lk(shared_->sim_mu);
                    const RunBatchId cur_run = shared_->app ? shared_->app->RunBatch() : 1;
                    if (back.run_id != 0 && back.run_id != cur_run) {
                        if (shared_->app) {
                            shared_->app->Metrics().IncrementCounter("ipc.barrier_acks_stale");
                        }
                    } else {
                        auto bit =
                            shared_->pending_barriers.find(BarrierKey{session_id, back.step_index});
                        if (bit != shared_->pending_barriers.end()) {
                            const bool mismatch =
                                (back.received_samples != bit->second.expected_samples) ||
                                (back.status != SimErrorCode::kOk);
                            shared_->pending_barriers.erase(bit);
                            if (mismatch && shared_->app) {
                                shared_->app->Metrics().IncrementCounter(
                                    "ipc.barrier_ack_mismatches");
                            }
                        }
                        total_barrier_acks_.fetch_add(1, std::memory_order_acq_rel);
                        if (shared_->app) {
                            shared_->app->Metrics().IncrementCounter("ipc.barrier_acks");
                            shared_->app->Metrics().SetGauge(
                                "ipc.pending_barriers",
                                static_cast<double>(shared_->pending_barriers.size()));
                        }
                    }
                }
                break;
            }

            case WireMessageType::kReleaseLease: {
                BufferLease lease{};
                if (sess->connected && ipc::DecodeReleaseLease(req.payload, &lease) &&
                    lease.lease_id != 0) {
                    std::lock_guard<std::mutex> lk(shared_->sim_mu);
                    auto lit = shared_->active_leases.find(lease.lease_id);
                    if (lit != shared_->active_leases.end() &&
                        lit->second.client_id == session_id &&
                        (lease.run_batch == 0 || lit->second.run_batch == lease.run_batch)) {
                        shared_->active_leases.erase(lit);
                        auto cit = shared_->active_leases_by_client.find(session_id);
                        if (cit != shared_->active_leases_by_client.end()) {
                            cit->second.erase(lease.lease_id);
                            if (cit->second.empty()) {
                                shared_->active_leases_by_client.erase(cit);
                            }
                        }
                        total_lease_releases_.fetch_add(1, std::memory_order_acq_rel);
                        if (shared_->app) {
                            shared_->app->Metrics().IncrementCounter("ipc.lease_releases");
                            shared_->app->Metrics().SetGauge(
                                "ipc.active_leases",
                                static_cast<double>(shared_->active_leases.size()));
                        }
                    } else if (shared_->app) {
                        shared_->app->Metrics().IncrementCounter("ipc.lease_release_rejected");
                    }
                }
                break;
            }

            case WireMessageType::kVehicleCommand: {
                VehicleCommand cmd{};
                ipc::CommandAckMsg cack{};
                RationalTime now_t(0, 1);

                {
                    std::lock_guard<std::mutex> lk(shared_->sim_mu);
                    active_run = shared_->app ? shared_->app->RunBatch() : 1;
                    now_t = shared_->app ? shared_->app->Now() : RationalTime(0, 1);
                    cack.run_id = active_run;

                    if (!sess->connected) {
                        cack.status = SimErrorCode::kInvalidState;
                        cack.command_status = CommandStatus::kRejected;
                        cack.detail = "Must complete Connect before VehicleCommand";
                    } else if (!ipc::DecodeVehicleCommand(req.payload, &cmd)) {
                        cack.status = SimErrorCode::kInvalidArgument;
                        cack.command_status = CommandStatus::kRejected;
                        cack.detail = "Malformed VehicleCommand";
                    } else if (!HasRole(sess->roles_mask, ClientRole::kControlClient) &&
                               !sess->IsAdvancing()) {
                        cack.status = SimErrorCode::kRoleConflict;
                        cack.command_status = CommandStatus::kRejected;
                        cack.detail = "Observer client cannot submit VehicleCommand";
                    } else if (!shared_->config_loaded || !shared_->app) {
                        cack.status = SimErrorCode::kInvalidState;
                        cack.command_status = CommandStatus::kRejected;
                        cack.detail = "Config/Scene not loaded";
                    } else if ((req.header.run_id != 0 && req.header.run_id != active_run) ||
                               (cmd.run_batch != 0 && cmd.run_batch != active_run)) {
                        cack.status = SimErrorCode::kInvalidState;
                        cack.command_status = CommandStatus::kRejected;
                        cack.reject_reason =
                            static_cast<uint8_t>(CommandRejectReason::kRunBatchMismatch);
                        cack.detail = "Stale run_id / run_batch rejected after Reset";
                    } else {
                        if (cmd.run_batch == 0) cmd.run_batch = active_run;
                        if (!cmd.vehicle_id.IsValid()) cmd.vehicle_id = shared_->app->EgoEntity();
                        CommandSubmitResult sr = shared_->app->SubmitEgoControl(cmd);
                        cack.command_status = sr.status;
                        cack.reject_reason = static_cast<uint8_t>(sr.reject_reason);
                        cack.audit_id = sr.audit_id;
                        cack.detail = sr.reject_detail;
                        if (sr.status == CommandStatus::kRejected) {
                            cack.status =
                                (sr.reject_reason == CommandRejectReason::kRunBatchMismatch)
                                    ? SimErrorCode::kInvalidState
                                    : SimErrorCode::kInvalidArgument;
                        } else {
                            cack.status = SimErrorCode::kOk;
                        }
                    }
                }

                transport->SendFrame(ipc::MakeFrame(WireMessageType::kCommandAck,
                                                    ipc::EncodeCommandAck(cack),
                                                    req_id, cack.run_id, now_t));
                break;
            }

            case WireMessageType::kDeliveryAck: {
                DeliveryAck dack{};
                ipc::DeliveryAckConfirmMsg conf{};

                {
                    std::lock_guard<std::mutex> lk(shared_->sim_mu);
                    active_run = shared_->app ? shared_->app->RunBatch() : 1;
                    conf.run_id = active_run;

                    if (!sess->connected) {
                        conf.status = SimErrorCode::kInvalidState;
                        conf.reason = "Must complete Connect before DeliveryAck";
                    } else if (!ipc::DecodeDeliveryAck(req.payload, &dack)) {
                        conf.status = SimErrorCode::kInvalidArgument;
                        conf.reason = "Malformed DeliveryAck";
                    } else if (dack.run_batch != active_run) {
                        conf.status = SimErrorCode::kInvalidState;
                        conf.frame_group_id = dack.key.frame_group_id;
                        conf.reason = "Stale run_batch in DeliveryAck";
                    } else {
                        conf.frame_group_id = dack.key.frame_group_id;
                        const int64_t recv_ns = MonotonicNowNs();
                        if (shared_->hil_monitor) {
                            shared_->hil_monitor->RecordDeliveryAck(dack, recv_ns);
                            auto verdict =
                                shared_->hil_monitor->GetVerdict(dack.key.frame_group_id);
                            if (verdict.has_value()) {
                                conf.status = verdict->status;
                                conf.delivery_ok = verdict->delivery_ok;
                                conf.ack_ok = verdict->ack_ok;
                                conf.delivery_latency_ns = verdict->delivery_latency_ns;
                                conf.ack_latency_ns = verdict->ack_latency_ns;
                                conf.compute_latency_ns = verdict->compute_latency_ns;
                                conf.reason = verdict->reason;
                            } else {
                                conf.status = SimErrorCode::kNotFound;
                                conf.reason = "Unknown frame_group_id";
                            }
                        } else {
                            conf.status = dack.status;
                            conf.delivery_ok = (dack.status == SimErrorCode::kOk);
                            conf.ack_ok = true;
                            conf.reason = dack.reason;
                        }
                        total_delivery_acks_.fetch_add(1, std::memory_order_acq_rel);
                        if (shared_->app) {
                            shared_->app->Metrics().IncrementCounter("ipc.hil.delivery_acks");
                        }
                    }
                }

                transport->SendFrame(ipc::MakeControlFrame(ipc::ControlOp::kDeliveryAckConfirm,
                                                           ipc::EncodeDeliveryAckConfirm(conf),
                                                           req_id, conf.run_id));
                break;
            }

            case WireMessageType::kHeartbeat: {
                RationalTime now_t(0, 1);
                {
                    std::lock_guard<std::mutex> lk(shared_->sim_mu);
                    active_run = shared_->app ? shared_->app->RunBatch() : 1;
                    now_t = shared_->app ? shared_->app->Now() : RationalTime(0, 1);
                }
                transport->SendFrame(
                    ipc::MakeFrame(WireMessageType::kHeartbeat, {}, req_id, active_run, now_t));
                break;
            }

            case WireMessageType::kEventNotice: {
                ipc::ControlOp op = ipc::ControlOp::kInvalid;
                std::vector<uint8_t> body;
                if (!ipc::ParseControlFrame(req, &op, &body)) {
                    break;
                }

                auto build_lc_resp_locked = [&](SimErrorCode code,
                                                const std::string& err_msg = "") {
                    ipc::LifecycleResp resp{};
                    resp.status = code;
                    resp.run_id = shared_->app ? shared_->app->RunBatch() : 0;
                    resp.lifecycle_state =
                        shared_->app ? shared_->app->State() : LifecycleState::kCreated;
                    if (shared_->config_loaded && shared_->app) {
                        resp.ego_entity = shared_->app->EgoEntity();
                        resp.scene = shared_->app->Config().run.scene;
                        resp.active_backend = shared_->app->ActiveBackend();
                    }
                    resp.error_message = err_msg;
                    return resp;
                };

                auto send_lc_resp = [&](ipc::ControlOp resp_op, const ipc::LifecycleResp& resp,
                                        RationalTime now_t) {
                    transport->SendFrame(ipc::MakeControlFrame(
                        resp_op, ipc::EncodeLifecycleResp(resp), req_id, resp.run_id, now_t));
                };

                switch (op) {
                    case ipc::ControlOp::kLoadConfigReq: {
                        ipc::LoadConfigReq lreq{};
                        ipc::LifecycleResp resp{};
                        RationalTime now_t(0, 1);
                        {
                            std::lock_guard<std::mutex> lk(shared_->sim_mu);
                            if (!sess->connected) {
                                resp = build_lc_resp_locked(
                                    SimErrorCode::kInvalidState,
                                    "Must complete Connect before LoadConfig");
                            } else if (!ipc::DecodeLoadConfigReq(body, &lreq)) {
                                resp = build_lc_resp_locked(SimErrorCode::kInvalidArgument,
                                                            "Malformed LoadConfig request");
                            } else if (!sess->IsAdvancing()) {
                                resp = build_lc_resp_locked(
                                    SimErrorCode::kRoleConflict,
                                    "Observer client cannot load configuration");
                            } else if (lreq.config_path.empty()) {
                                if (shared_->config_loaded) {
                                    resp = build_lc_resp_locked(SimErrorCode::kOk);
                                } else {
                                    resp = build_lc_resp_locked(
                                        SimErrorCode::kInvalidArgument,
                                        "Empty config_path and no preloaded config");
                                }
                            } else {
                                SimEngineAppOptions opts = config_.app_options;
                                if (!lreq.backend_override.empty()) {
                                    opts.backend_override = lreq.backend_override;
                                }
                                if (lreq.render_scale > 0.0f) {
                                    opts.render_scale = lreq.render_scale;
                                }
                                bool mode_ok = true;
                                if (!lreq.mode_override.empty()) {
                                    SteppingMode m{};
                                    if (!ParseSteppingModeStr(lreq.mode_override, &m)) {
                                        mode_ok = false;
                                        resp = build_lc_resp_locked(SimErrorCode::kInvalidArgument,
                                                                    "Invalid mode_override");
                                    } else {
                                        opts.mode_override = m;
                                    }
                                }
                                if (mode_ok) {
                                    if (shared_->app) {
                                        const size_t reclaimed =
                                            shared_->ReclaimLeasesForOldRunLocked(
                                                shared_->app->RunBatch());
                                        total_reclaimed_leases_.fetch_add(
                                            reclaimed, std::memory_order_acq_rel);
                                    }
                                    shared_->app = std::make_unique<SimEngineApp>(opts);
                                    ConfigLoadResult loaded =
                                        shared_->app->LoadConfig(lreq.config_path);
                                    if (!loaded.ok) {
                                        shared_->config_loaded = false;
                                        SimErrorCode err_code =
                                            loaded.diagnostics.empty()
                                                ? SimErrorCode::kInvalidArgument
                                                : loaded.diagnostics.front().code;
                                        std::string msg =
                                            loaded.diagnostics.empty()
                                                ? shared_->app->LastError()
                                                : loaded.diagnostics.front().message;
                                        resp = build_lc_resp_locked(err_code, msg);
                                    } else {
                                        shared_->config_loaded = true;
                                        sess->subscribed_stream_ids.clear();
                                        sess->sub_id_to_stream.clear();
                                        shared_->step_counter = 0;
                                        shared_->RebuildHilCatalogLocked(config_);
                                        shared_->RefreshWildcardObserverSubscriptionsLocked();
                                        resp = build_lc_resp_locked(SimErrorCode::kOk);
                                    }
                                }
                            }
                            now_t = shared_->app ? shared_->app->Now() : RationalTime(0, 1);
                        }
                        send_lc_resp(ipc::ControlOp::kLoadConfigResp, resp, now_t);
                        break;
                    }

                    case ipc::ControlOp::kStartReq: {
                        ipc::LifecycleResp resp{};
                        RationalTime now_t(0, 1);
                        {
                            std::lock_guard<std::mutex> lk(shared_->sim_mu);
                            if (!sess->connected) {
                                resp = build_lc_resp_locked(SimErrorCode::kInvalidState,
                                                            "Must complete Connect before Start");
                            } else if (!sess->IsAdvancing()) {
                                resp = build_lc_resp_locked(SimErrorCode::kRoleConflict,
                                                            "Observer client cannot start sim");
                            } else if (!shared_->config_loaded || !shared_->app) {
                                resp = build_lc_resp_locked(SimErrorCode::kInvalidState,
                                                            "Config/Scene not loaded");
                            } else {
                                SimErrorCode rc = shared_->app->Start();
                                resp = build_lc_resp_locked(
                                    rc, rc == SimErrorCode::kOk ? "" : shared_->app->LastError());
                            }
                            now_t = shared_->app ? shared_->app->Now() : RationalTime(0, 1);
                        }
                        send_lc_resp(ipc::ControlOp::kStartResp, resp, now_t);
                        break;
                    }

                    case ipc::ControlOp::kPauseReq: {
                        ipc::LifecycleResp resp{};
                        RationalTime now_t(0, 1);
                        {
                            std::lock_guard<std::mutex> lk(shared_->sim_mu);
                            if (!sess->connected) {
                                resp = build_lc_resp_locked(SimErrorCode::kInvalidState,
                                                            "Must complete Connect before Pause");
                            } else if (!sess->IsAdvancing()) {
                                resp = build_lc_resp_locked(SimErrorCode::kRoleConflict,
                                                            "Observer client cannot pause sim");
                            } else {
                                SimErrorCode rc = shared_->app ? shared_->app->Pause()
                                                               : SimErrorCode::kInvalidState;
                                resp = build_lc_resp_locked(rc);
                            }
                            now_t = shared_->app ? shared_->app->Now() : RationalTime(0, 1);
                        }
                        send_lc_resp(ipc::ControlOp::kPauseResp, resp, now_t);
                        break;
                    }

                    case ipc::ControlOp::kResumeReq: {
                        ipc::LifecycleResp resp{};
                        RationalTime now_t(0, 1);
                        {
                            std::lock_guard<std::mutex> lk(shared_->sim_mu);
                            if (!sess->connected) {
                                resp = build_lc_resp_locked(SimErrorCode::kInvalidState,
                                                            "Must complete Connect before Resume");
                            } else if (!sess->IsAdvancing()) {
                                resp = build_lc_resp_locked(SimErrorCode::kRoleConflict,
                                                            "Observer client cannot resume sim");
                            } else {
                                SimErrorCode rc = shared_->app ? shared_->app->Resume()
                                                               : SimErrorCode::kInvalidState;
                                resp = build_lc_resp_locked(rc);
                            }
                            now_t = shared_->app ? shared_->app->Now() : RationalTime(0, 1);
                        }
                        send_lc_resp(ipc::ControlOp::kResumeResp, resp, now_t);
                        break;
                    }

                    case ipc::ControlOp::kStopReq: {
                        ipc::LifecycleResp resp{};
                        RationalTime now_t(0, 1);
                        {
                            std::lock_guard<std::mutex> lk(shared_->sim_mu);
                            if (!sess->connected) {
                                resp = build_lc_resp_locked(SimErrorCode::kInvalidState,
                                                            "Must complete Connect before Stop");
                            } else if (!sess->IsAdvancing()) {
                                resp = build_lc_resp_locked(SimErrorCode::kRoleConflict,
                                                            "Observer client cannot stop sim");
                            } else {
                                SimErrorCode rc =
                                    shared_->app ? shared_->app->Stop() : SimErrorCode::kOk;
                                resp = build_lc_resp_locked(rc);
                            }
                            now_t = shared_->app ? shared_->app->Now() : RationalTime(0, 1);
                        }
                        send_lc_resp(ipc::ControlOp::kStopResp, resp, now_t);
                        break;
                    }

                    case ipc::ControlOp::kResetReq: {
                        ipc::LifecycleResp resp{};
                        RationalTime now_t(0, 1);
                        {
                            std::lock_guard<std::mutex> lk(shared_->sim_mu);
                            if (!sess->connected) {
                                resp = build_lc_resp_locked(SimErrorCode::kInvalidState,
                                                            "Must complete Connect before Reset");
                            } else if (!sess->IsAdvancing()) {
                                resp = build_lc_resp_locked(SimErrorCode::kRoleConflict,
                                                            "Observer client cannot reset sim");
                            } else if (!shared_->config_loaded || !shared_->app) {
                                resp = build_lc_resp_locked(SimErrorCode::kInvalidState,
                                                            "Config/Scene not loaded");
                            } else {
                                const RunBatchId old_run = shared_->app->RunBatch();
                                SimErrorCode rc = shared_->app->Reset();
                                if (rc == SimErrorCode::kOk) {
                                    const size_t reclaimed =
                                        shared_->ReclaimLeasesForOldRunLocked(old_run);
                                    total_reclaimed_leases_.fetch_add(reclaimed,
                                                                      std::memory_order_acq_rel);
                                    shared_->step_counter = 0;
                                    shared_->RebuildHilCatalogLocked(config_);
                                }
                                resp = build_lc_resp_locked(
                                    rc, rc == SimErrorCode::kOk ? "" : shared_->app->LastError());
                            }
                            now_t = shared_->app ? shared_->app->Now() : RationalTime(0, 1);
                        }
                        send_lc_resp(ipc::ControlOp::kResetResp, resp, now_t);
                        break;
                    }

                    case ipc::ControlOp::kSetPresetReq: {
                        ipc::SetPresetReq preq{};
                        ipc::LifecycleResp resp{};
                        RationalTime now_t(0, 1);
                        {
                            std::lock_guard<std::mutex> lk(shared_->sim_mu);
                            WeatherPreset wp = WeatherPreset::kClear;
                            if (!sess->connected) {
                                resp = build_lc_resp_locked(
                                    SimErrorCode::kInvalidState,
                                    "Must complete Connect before SetPreset");
                            } else if (!ipc::DecodeSetPresetReq(body, &preq) ||
                                       !ParseWeatherPresetStr(preq.preset, &wp)) {
                                resp = build_lc_resp_locked(
                                    SimErrorCode::kInvalidArgument,
                                    "Unsupported weather preset (use day/wet/sunset/night/fog/snow)");
                            } else if (!sess->IsAdvancing()) {
                                resp = build_lc_resp_locked(
                                    SimErrorCode::kRoleConflict,
                                    "Observer client cannot change weather preset");
                            } else if (!shared_->config_loaded || !shared_->app) {
                                resp = build_lc_resp_locked(SimErrorCode::kInvalidState,
                                                            "Config/Scene not loaded");
                            } else {
                                shared_->app->SetWeatherPreset(wp);
                                resp = build_lc_resp_locked(SimErrorCode::kOk);
                            }
                            now_t = shared_->app ? shared_->app->Now() : RationalTime(0, 1);
                        }
                        send_lc_resp(ipc::ControlOp::kSetPresetResp, resp, now_t);
                        break;
                    }

                    case ipc::ControlOp::kStreamHilReq: {
                        ipc::StreamHilReqMsg hreq{};
                        ipc::StreamHilRespMsg hresp{};
                        bool can_run = false;
                        std::unordered_set<uint32_t> sub_ids;
                        {
                            std::lock_guard<std::mutex> lk(shared_->sim_mu);
                            active_run = shared_->app ? shared_->app->RunBatch() : 1;
                            hresp.run_id = active_run;
                            sub_ids = sess->subscribed_stream_ids;
                            if (!sess->connected) {
                                hresp.status = SimErrorCode::kInvalidState;
                                hresp.error_detail = "Must complete Connect before StreamHilReq";
                            } else if (!ipc::DecodeStreamHilReq(body, &hreq)) {
                                hresp.status = SimErrorCode::kInvalidArgument;
                                hresp.error_detail = "Malformed StreamHilReq";
                            } else if (!sess->IsAdvancing()) {
                                hresp.status = SimErrorCode::kRoleConflict;
                                hresp.error_detail = "Observer client cannot drive StreamHilReq";
                            } else if (!shared_->config_loaded || !shared_->app) {
                                hresp.status = SimErrorCode::kInvalidState;
                                hresp.error_detail = "Config/Scene not loaded";
                            } else if (req.header.run_id != 0 && req.header.run_id != active_run) {
                                hresp.status = SimErrorCode::kInvalidState;
                                hresp.error_detail = "Stale run_id in StreamHilReq";
                            } else {
                                if (shared_->app->State() == LifecycleState::kReady) {
                                    shared_->app->Start();
                                }
                                sess->hil_mode = true;
                                can_run = true;
                            }
                        }

                        if (can_run) {
                            for (uint32_t i = 0; i < hreq.num_steps; ++i) {
                                if (stop_requested_.load(std::memory_order_acquire) ||
                                    !transport->IsOpen()) {
                                    session_done = true;
                                    break;
                                }

                                ipc::StepRespMsg sresp{};
                                AppStepSummary summary{};
                                int64_t step_start_ns = 0;
                                int64_t step_done_ns = 0;
                                {
                                    std::lock_guard<std::mutex> lk(shared_->sim_mu);
                                    execute_step_locked(req_id, &sresp, &summary, &step_start_ns,
                                                        &step_done_ns);
                                    if (summary.code == SimErrorCode::kOk &&
                                        shared_->HasSubscribedObserversLocked(session_id)) {
                                        auto bundle = std::make_shared<ObserverStepBundle>();
                                        bundle->request_id = req_id;
                                        bundle->step_resp = sresp;
                                        bundle->summary = summary;
                                        shared_->BroadcastStepToObserversLocked(session_id, bundle);
                                    }
                                }
                                if (summary.code != SimErrorCode::kOk) {
                                    hresp.status = summary.code;
                                    hresp.error_detail = summary.error;
                                    break;
                                }

                                uint64_t gsent = 0;
                                SimErrorCode erc = emit_hil_groups_for_step(
                                    summary, sresp.run_id, req_id, step_start_ns, step_done_ns,
                                    sub_ids, &gsent);
                                if (erc != SimErrorCode::kOk) {
                                    hresp.status = erc;
                                    session_done = true;
                                    break;
                                }

                                ipc::StepRespMsg delim = sresp;
                                delim.delivered_samples = static_cast<uint32_t>(gsent);
                                if (transport->SendFrame(ipc::MakeFrame(
                                        WireMessageType::kStepResponse,
                                        ipc::EncodeStepResp(delim),
                                        req_id, delim.run_id, summary.t_end)) !=
                                    SimErrorCode::kOk) {
                                    session_done = true;
                                    break;
                                }

                                for (uint64_t g = 0; g < gsent; ++g) {
                                    // Poll in short slices so RequestStop() aborts promptly without
                                    // stalling 5s or risking a partial-read stream desync.
                                    const int64_t ack_deadline_ns =
                                        MonotonicNowNs() + 5000LL * 1000000LL;
                                    PollReadState ack_poll = PollReadState::kTimeout;
                                    while (!stop_requested_.load(std::memory_order_acquire) &&
                                           transport->IsOpen()) {
                                        const int64_t rem_ns = ack_deadline_ns - MonotonicNowNs();
                                        if (rem_ns <= 0) {
                                            ack_poll = PollReadState::kTimeout;
                                            break;
                                        }
                                        const int slice_ms = static_cast<int>(
                                            std::min<int64_t>(50, (rem_ns + 999999LL) / 1000000LL));
                                        ack_poll = PollSocketReadable(transport->Fd(),
                                                                      std::max<int>(1, slice_ms));
                                        if (ack_poll != PollReadState::kTimeout) {
                                            break;
                                        }
                                    }
                                    if (stop_requested_.load(std::memory_order_acquire)) {
                                        session_done = true;
                                        break;
                                    }
                                    if (ack_poll != PollReadState::kReady) {
                                        hresp.status = (ack_poll == PollReadState::kTimeout)
                                                           ? SimErrorCode::kDeliveryAckTimeout
                                                           : SimErrorCode::kInvalidState;
                                        hresp.error_detail =
                                            "Missing DeliveryAck during HIL stream";
                                        session_done = true;
                                        break;
                                    }

                                    WireFrame ack_frame{};
                                    SimErrorCode arc = transport->RecvFrame(&ack_frame, 5000);
                                    if (arc != SimErrorCode::kOk ||
                                        ack_frame.header.msg_type !=
                                            WireMessageType::kDeliveryAck) {
                                        hresp.status = (arc == SimErrorCode::kOk)
                                                           ? SimErrorCode::kInvalidArgument
                                                           : arc;
                                        hresp.error_detail = "Missing DeliveryAck during HIL stream";
                                        session_done = true;
                                        break;
                                    }
                                    DeliveryAck dack{};
                                    ipc::DeliveryAckConfirmMsg conf{};
                                    {
                                        std::lock_guard<std::mutex> lk(shared_->sim_mu);
                                        const RunBatchId cur_run =
                                            shared_->app ? shared_->app->RunBatch() : 1;
                                        conf.run_id = cur_run;
                                        if (!ipc::DecodeDeliveryAck(ack_frame.payload, &dack)) {
                                            conf.status = SimErrorCode::kInvalidArgument;
                                            conf.reason = "Malformed DeliveryAck";
                                        } else if (dack.run_batch != cur_run) {
                                            conf.status = SimErrorCode::kInvalidState;
                                            conf.frame_group_id = dack.key.frame_group_id;
                                            conf.reason = "Stale run_batch in DeliveryAck";
                                        } else {
                                            conf.frame_group_id = dack.key.frame_group_id;
                                            const int64_t recv_ns = MonotonicNowNs();
                                            if (shared_->hil_monitor) {
                                                shared_->hil_monitor->RecordDeliveryAck(dack,
                                                                                        recv_ns);
                                                auto verdict = shared_->hil_monitor->GetVerdict(
                                                    dack.key.frame_group_id);
                                                if (verdict.has_value()) {
                                                    conf.status = verdict->status;
                                                    conf.delivery_ok = verdict->delivery_ok;
                                                    conf.ack_ok = verdict->ack_ok;
                                                    conf.delivery_latency_ns =
                                                        verdict->delivery_latency_ns;
                                                    conf.ack_latency_ns = verdict->ack_latency_ns;
                                                    conf.compute_latency_ns =
                                                        verdict->compute_latency_ns;
                                                    conf.reason = verdict->reason;
                                                }
                                            }
                                            total_delivery_acks_.fetch_add(
                                                1, std::memory_order_acq_rel);
                                            if (shared_->app) {
                                                shared_->app->Metrics().IncrementCounter(
                                                    "ipc.hil.delivery_acks");
                                            }
                                        }
                                    }
                                    if (transport->SendFrame(ipc::MakeControlFrame(
                                            ipc::ControlOp::kDeliveryAckConfirm,
                                            ipc::EncodeDeliveryAckConfirm(conf),
                                            ack_frame.header.request_id, conf.run_id)) !=
                                        SimErrorCode::kOk) {
                                        session_done = true;
                                        break;
                                    }
                                }
                                if (session_done) break;
                                ++hresp.steps_executed;
                                hresp.groups_sent += gsent;
                                if (hreq.realtime_pace) {
                                    int64_t dur_ns =
                                        (summary.t_end - summary.t_start).ToNanosecondsFloor();
                                    if (dur_ns > 0) {
                                        const int64_t target_ns = step_start_ns + dur_ns;
                                        while (!stop_requested_.load(std::memory_order_acquire)) {
                                            const int64_t rem_ns = target_ns - MonotonicNowNs();
                                            if (rem_ns <= 0) break;
                                            const int64_t slice_ns =
                                                std::min<int64_t>(rem_ns, 20LL * 1000000LL);
                                            SleepUntilMonotonicNs(MonotonicNowNs() + slice_ns);
                                        }
                                    }
                                }
                            }
                        }
                        if (!session_done) {
                            transport->SendFrame(ipc::MakeControlFrame(
                                ipc::ControlOp::kStreamHilResp,
                                ipc::EncodeStreamHilResp(hresp),
                                req_id, hresp.run_id));
                        }
                        break;
                    }

                    case ipc::ControlOp::kDisconnectReq: {
                        ipc::LifecycleResp resp{};
                        RationalTime now_t(0, 1);
                        {
                            std::lock_guard<std::mutex> lk(shared_->sim_mu);
                            if (sess->IsAdvancing() && shared_->app &&
                                (shared_->app->State() == LifecycleState::kRunning ||
                                 shared_->app->State() == LifecycleState::kPaused ||
                                 shared_->app->State() == LifecycleState::kReady)) {
                                shared_->app->Stop();
                            }
                            resp = build_lc_resp_locked(SimErrorCode::kOk);
                            now_t = shared_->app ? shared_->app->Now() : RationalTime(0, 1);
                        }
                        send_lc_resp(ipc::ControlOp::kDisconnectResp, resp, now_t);
                        session_done = true;
                        break;
                    }

                    default:
                        break;
                }
                break;
            }

            default:
                break;
        }
    }

    // Reclaim any remaining leases, pending barriers, and advancing role cleanly on disconnect.
    {
        std::lock_guard<std::mutex> lk(shared_->sim_mu);
        const size_t reclaimed = shared_->ReclaimClientLeasesLocked(session_id);
        if (reclaimed > 0) {
            total_reclaimed_leases_.fetch_add(reclaimed, std::memory_order_acq_rel);
        }
        shared_->ClearClientBarriersLocked(session_id);

        if (shared_->advancing_client_id == session_id) {
            shared_->advancing_client_id = 0;
            if (shared_->app && (shared_->app->State() == LifecycleState::kRunning ||
                                 shared_->app->State() == LifecycleState::kPaused)) {
                shared_->app->Stop();
            }
        }
        shared_->sessions.erase(session_id);
    }

    sess->shm.Close();
    transport->Close();
}

}  // namespace app
}  // namespace gs
