#include "app/sim_engine_app.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <utility>

#include <nlohmann/json.hpp>

namespace gs {

namespace {

namespace fs = std::filesystem;

std::string ToLowerAscii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

bool EndsWithCaseInsensitive(const std::string& s, const std::string& suffix) {
    if (s.size() < suffix.size()) return false;
    std::string tail = ToLowerAscii(s.substr(s.size() - suffix.size()));
    return tail == ToLowerAscii(suffix);
}

std::string ResolveRelativeAssetPath(const std::string& path_str, const std::string& base_file_or_dir) {
    if (path_str.empty()) return {};
    fs::path p(path_str);
    std::error_code ec;
    if (p.is_absolute() || fs::exists(p, ec)) {
        return p.string();
    }
    if (!base_file_or_dir.empty()) {
        fs::path base(base_file_or_dir);
        fs::path dir = fs::is_directory(base, ec) ? base : base.parent_path();
        fs::path candidate = dir / p;
        if (fs::exists(candidate, ec)) {
            return candidate.string();
        }
    }
#ifdef GS_SOURCE_DIR
    {
        fs::path candidate = fs::path(GS_SOURCE_DIR) / p;
        if (fs::exists(candidate, ec)) {
            return candidate.string();
        }
    }
#endif
    return path_str;
}

template <typename T>
void AppendPod(std::vector<uint8_t>& buf, const T& val) {
    static_assert(std::is_trivially_copyable<T>::value, "AppendPod requires trivially copyable type");
    const size_t offset = buf.size();
    buf.resize(offset + sizeof(T));
    std::memcpy(buf.data() + offset, &val, sizeof(T));
}

// Compact packed binary payload serializers (zero 0x5A / zero-filled dummy buffers).
std::vector<uint8_t> SerializeLidarPayload(const LidarScanOutput& scan) {
    // Packed uint32_t point_count + 16-byte point records: float x, float y, float z, float intensity.
    std::vector<uint8_t> out;
    out.reserve(sizeof(uint32_t) + scan.points.size() * sizeof(float) * 4u);
    const uint32_t count = static_cast<uint32_t>(scan.points.size());
    AppendPod(out, count);
    for (const auto& pt : scan.points) {
        const float xyzi[4] = {
            pt.position_sensor.x,
            pt.position_sensor.y,
            pt.position_sensor.z,
            pt.intensity,
        };
        const size_t off = out.size();
        out.resize(off + sizeof(xyzi));
        std::memcpy(out.data() + off, xyzi, sizeof(xyzi));
    }
    return out;
}

std::vector<uint8_t> SerializeRadarPayload(const RadarFrameOutput& rf) {
    // Packed uint32_t detection_count + 24 bytes per RadarDetection:
    // float range_m, azimuth_rad, elevation_rad, radial_velocity_mps, intensity_db; uint32_t entity_id.
    std::vector<uint8_t> out;
    out.reserve(sizeof(uint32_t) + rf.detections.size() * 24u);
    const uint32_t count = static_cast<uint32_t>(rf.detections.size());
    AppendPod(out, count);
    for (const auto& d : rf.detections) {
        AppendPod(out, d.range_m);
        AppendPod(out, d.azimuth_rad);
        AppendPod(out, d.elevation_rad);
        AppendPod(out, d.radial_velocity_mps);
        AppendPod(out, d.intensity_db);
        AppendPod(out, d.entity.id);
    }
    return out;
}

std::vector<uint8_t> SerializeChassisPayload(const ChassisSample& s) {
    std::vector<uint8_t> out;
    out.reserve(64u);
    AppendPod(out, s.body_motion.speed_mps.value.value_or(0.0f));
    const Vec3f bv = s.body_motion.body_velocity_mps.value.value_or(Vec3f{});
    AppendPod(out, bv.x);
    AppendPod(out, bv.y);
    AppendPod(out, bv.z);
    const Vec3f ba = s.body_motion.body_accel_mps2.value.value_or(Vec3f{});
    AppendPod(out, ba.x);
    AppendPod(out, ba.y);
    AppendPod(out, ba.z);
    const Vec3f av = s.body_motion.angular_velocity_radps.value.value_or(Vec3f{});
    AppendPod(out, av.x);
    AppendPod(out, av.y);
    AppendPod(out, av.z);
    AppendPod(out, s.body_motion.odometer_m.value.value_or(0.0));
    AppendPod(out, s.steering.steering_wheel_angle_rad.value.value_or(0.0f));
    AppendPod(out, s.powertrain.throttle_pedal.value.value_or(0.0f));
    AppendPod(out, s.braking_parking.brake_pedal.value.value_or(0.0f));
    AppendPod(out, s.lighting.actual_lighting_mask.value.value_or(0u));
    const uint8_t gear = static_cast<uint8_t>(
        s.powertrain.actual_gear.value.value_or(GearRequest::kPark));
    const uint8_t flags =
        (s.braking_parking.parking_brake_engaged.value.value_or(false) ? 1u : 0u) |
        (s.braking_parking.abs_active.value.value_or(false) ? 2u : 0u) |
        (s.braking_parking.esc_active.value.value_or(false) ? 4u : 0u) |
        (s.lighting.brake_light_on.value.value_or(false) ? 8u : 0u);
    AppendPod(out, gear);
    AppendPod(out, flags);
    return out;
}

std::vector<uint8_t> SerializeImuPayload(const ImuMeasurement& m) {
    std::vector<uint8_t> out;
    out.reserve(sizeof(float) * 9u);
    AppendPod(out, m.specific_force_sensor.x);
    AppendPod(out, m.specific_force_sensor.y);
    AppendPod(out, m.specific_force_sensor.z);
    AppendPod(out, m.angular_velocity_sensor.x);
    AppendPod(out, m.angular_velocity_sensor.y);
    AppendPod(out, m.angular_velocity_sensor.z);
    AppendPod(out, m.mount_accel_world.x);
    AppendPod(out, m.mount_accel_world.y);
    AppendPod(out, m.mount_accel_world.z);
    return out;
}

std::vector<uint8_t> SerializeGnssPayload(const GnssMeasurement& m) {
    std::vector<uint8_t> out;
    out.reserve(64u);
    AppendPod(out, m.wgs84.lat_deg);
    AppendPod(out, m.wgs84.lon_deg);
    AppendPod(out, m.wgs84.height_m);
    AppendPod(out, m.antenna_enu_m.x);
    AppendPod(out, m.antenna_enu_m.y);
    AppendPod(out, m.antenna_enu_m.z);
    AppendPod(out, m.antenna_velocity_enu_mps.x);
    AppendPod(out, m.antenna_velocity_enu_mps.y);
    AppendPod(out, m.antenna_velocity_enu_mps.z);
    AppendPod(out, static_cast<uint8_t>(m.fix_status));
    AppendPod(out, static_cast<uint8_t>(m.valid ? 1u : 0u));
    return out;
}

std::vector<uint8_t> SerializeUssPayload(const UssMeasurement& m) {
    std::vector<uint8_t> out;
    out.reserve(24u);
    AppendPod(out, m.range_m);
    AppendPod(out, m.tof_s);
    AppendPod(out, m.strength);
    AppendPod(out, m.speed_of_sound_mps);
    AppendPod(out, static_cast<uint8_t>(m.status));
    AppendPod(out, static_cast<uint8_t>(m.valid ? 1u : 0u));
    AppendPod(out, static_cast<uint8_t>(m.crosstalk_detected ? 1u : 0u));
    AppendPod(out, static_cast<uint8_t>(std::min<size_t>(m.candidates.size(), 255u)));
    return out;
}

std::vector<uint8_t> SerializeGroundTruthPayload(const GroundTruthFrame& gt) {
    std::vector<uint8_t> out;
    out.reserve(20u + gt.boxes.size() * 44u);
    AppendPod(out, gt.snapshot_id);
    AppendPod(out, gt.state_version);
    const uint32_t count = static_cast<uint32_t>(gt.boxes.size());
    AppendPod(out, count);
    for (const auto& b : gt.boxes) {
        AppendPod(out, b.entity.id);
        AppendPod(out, b.semantic_class_id);
        AppendPod(out, b.pose_world.translation.x);
        AppendPod(out, b.pose_world.translation.y);
        AppendPod(out, b.pose_world.translation.z);
        AppendPod(out, b.half_extents.x);
        AppendPod(out, b.half_extents.y);
        AppendPod(out, b.half_extents.z);
        AppendPod(out, b.velocity_world.x);
        AppendPod(out, b.velocity_world.y);
        AppendPod(out, b.velocity_world.z);
    }
    return out;
}

std::pair<int64_t, int64_t> ResolveRateFraction(int64_t num, int64_t den, double hz) {
    if (num > 0 && den > 0) {
        return {num, den};
    }
    if (hz <= 0.0 || !std::isfinite(hz)) {
        return {0, 1};
    }
    double rounded = std::round(hz);
    if (std::abs(hz - rounded) < 1e-6 && rounded >= 1.0) {
        return {static_cast<int64_t>(rounded), 1};
    }
    int64_t p = static_cast<int64_t>(std::llround(hz * 1000.0));
    int64_t q = 1000;
    RationalTime r(p, q);
    return {r.num, r.den};
}

uint32_t ScaleDimEven(int32_t dim, float scale) {
    double s = std::clamp(static_cast<double>(scale), 0.05, 4.0);
    int32_t v = static_cast<int32_t>(std::lround(static_cast<double>(dim) * s));
    v = std::max<int32_t>(16, v);
    if ((v & 1) != 0) {
        v += 1;
    }
    return static_cast<uint32_t>(v);
}

uint64_t PackEntityKey(EntityId id) {
    return (static_cast<uint64_t>(id.id) << 32u) | static_cast<uint64_t>(id.generation);
}

Transform3f DefaultCameraMount(const SensorConfig& scfg) {
    // Match docs/examples/sensors.yaml builtin calibration conventions.
    if (scfg.calibration.find("rear") != std::string::npos ||
        scfg.id.find("rear") != std::string::npos) {
        return MakeForwardCameraExtrinsics({-2.05f, 0.0f, 1.25f}, kPiF, -0.05f, 0.0f);
    }
    if (scfg.calibration.find("left") != std::string::npos ||
        scfg.id.find("left") != std::string::npos) {
        return MakeForwardCameraExtrinsics({0.3f, 0.95f, 1.35f}, 0.5f * kPiF, -0.08f, 0.0f);
    }
    if (scfg.calibration.find("right") != std::string::npos ||
        scfg.id.find("right") != std::string::npos) {
        return MakeForwardCameraExtrinsics({0.3f, -0.95f, 1.35f}, -0.5f * kPiF, -0.08f, 0.0f);
    }
    return MakeForwardCameraExtrinsics({1.55f, 0.0f, 1.50f}, 0.0f, -0.03f, 0.0f);
}

#ifdef GS_ENABLE_VULKAN
MeshAsset BuildTrafficGantryVariant(float arm_length_m, SignalPhase phase) {
    if (phase == SignalPhase::kGreen) {
        return MeshAssetLibrary::BuildDetailedTrafficLightGantryMesh(arm_length_m, true);
    }
    MeshAsset asset = MeshAssetLibrary::BuildDetailedTrafficLightGantryMesh(arm_length_m, false);
    if (phase == SignalPhase::kRed || asset.visual_lods.empty()) {
        return asset;
    }

    auto& geom = asset.visual_lods[0].geometry;
    const uint32_t mat_red = ToMaterialId(PhotorealMaterialSlot::kEmissiveRed);
    const uint32_t mat_yellow = ToMaterialId(PhotorealMaterialSlot::kEmissiveYellow);
    const uint32_t mat_off = ToMaterialId(PhotorealMaterialSlot::kCarGlass);
    const bool want_yellow = (phase == SignalPhase::kYellow || phase == SignalPhase::kFlashingYellow);

    // Overhead signal heads sit at z = 5.60 m (pole_h 6.20 - 0.60); lower pole head sits at z = 3.20 m.
    // Middle amber lens sits centered at head.z (+/- 0.12 m), while top red is +0.30 m and bottom green -0.30 m.
    const size_t tri_count = geom.primitive_mappings.size();
    for (size_t ti = 0; ti < tri_count; ++ti) {
        auto& pm = geom.primitive_mappings[ti];
        if (pm.material_id == mat_red) {
            pm.material_id = mat_off;
            continue;
        }
        if (want_yellow && pm.material_id == mat_off && (ti * 3u + 2u) < geom.indices.size()) {
            const uint32_t i0 = geom.indices[ti * 3u + 0u];
            const uint32_t i1 = geom.indices[ti * 3u + 1u];
            const uint32_t i2 = geom.indices[ti * 3u + 2u];
            if (i0 < geom.vertices.size() && i1 < geom.vertices.size() && i2 < geom.vertices.size()) {
                const float z_avg = (geom.vertices[i0].position.z +
                                     geom.vertices[i1].position.z +
                                     geom.vertices[i2].position.z) / 3.0f;
                const bool is_mid_lens = (std::abs(z_avg - 5.60f) < 0.15f) ||
                                         (std::abs(z_avg - 3.20f) < 0.15f);
                if (is_mid_lens) {
                    pm.material_id = mat_yellow;
                }
            }
        }
    }
    return asset;
}

std::string ResolveAssetLibraryDir(const std::string& requested) {
    if (!requested.empty()) {
        return requested;
    }
    std::vector<fs::path> candidates = {
        fs::path("asset_library"),
        fs::path("../asset_library"),
        fs::path("../../asset_library"),
    };
#ifdef GS_SOURCE_DIR
    candidates.push_back(fs::path(GS_SOURCE_DIR) / "asset_library");
#endif
    candidates.push_back(fs::path(__FILE__).parent_path().parent_path() / "asset_library");
    for (const auto& c : candidates) {
        std::error_code ec;
        if (fs::is_directory(c, ec)) {
            return c.string();
        }
    }
    return "asset_library";
}

bool ParsePhotorealEnvPreset(const std::string& name, PhotorealEnvPreset& out) {
    if (name.empty() || name == "day") {
        out = PhotorealEnvPreset::kDaySunny;
        return true;
    }
    if (name == "wet") {
        out = PhotorealEnvPreset::kPostRainWet;
        return true;
    }
    if (name == "sunset") {
        out = PhotorealEnvPreset::kSunsetGolden;
        return true;
    }
    if (name == "night") {
        out = PhotorealEnvPreset::kNightRain;
        return true;
    }
    return false;
}

uint8_t ClampByteF(float v) {
    return static_cast<uint8_t>(std::clamp(std::lround(v), 0L, 255L));
}

bool DecodePhotorealOutputToRgb24(const PhotorealRenderOutput& pout,
                                  std::vector<uint8_t>& out_rgb24) {
    const uint32_t w = pout.width;
    const uint32_t h = pout.height;
    const uint8_t* src_bytes = pout.ColorData();
    const size_t src_size = pout.ColorSize();
    if (w == 0 || h == 0 || !src_bytes) return false;

    const auto& layout = pout.color_layout;
    if (layout.format == PixelFormat::kRGB24 &&
        src_size >= static_cast<size_t>(w) * h * 3u) {
        out_rgb24.assign(src_bytes, src_bytes + static_cast<size_t>(w) * h * 3u);
        return true;
    }
    if (layout.format == PixelFormat::kRGBA32 &&
        src_size >= static_cast<size_t>(w) * h * 4u) {
        out_rgb24.resize(static_cast<size_t>(w) * h * 3u);
        const uint8_t* src_base = src_bytes + layout.plane_offsets[0];
        for (uint32_t y = 0; y < h; ++y) {
            const uint8_t* row = src_base + static_cast<size_t>(y) * layout.row_strides[0];
            uint8_t* dst = out_rgb24.data() + static_cast<size_t>(y) * w * 3u;
            for (uint32_t x = 0; x < w; ++x) {
                dst[x * 3 + 0] = row[x * 4 + 0];
                dst[x * 3 + 1] = row[x * 4 + 1];
                dst[x * 3 + 2] = row[x * 4 + 2];
            }
        }
        return true;
    }
    if ((layout.format == PixelFormat::kNV12 || layout.format == PixelFormat::kYUV420) &&
        src_size >= layout.total_bytes) {
        out_rgb24.resize(static_cast<size_t>(w) * h * 3u);
        const bool bt709 = (layout.color_matrix == ColorMatrix::kBT709);
        const float kr = bt709 ? 0.2126f : 0.2990f;
        const float kb = bt709 ? 0.0722f : 0.1140f;
        const float kg = 1.0f - kr - kb;
        const bool limited = (layout.color_range == ColorRange::kLimited);

        const uint8_t* y_plane = src_bytes + layout.plane_offsets[0];
        const uint32_t y_stride = layout.row_strides[0];
        const uint8_t* uv_plane = src_bytes + layout.plane_offsets[1];
        const uint32_t uv_stride = layout.row_strides[1];
        const uint8_t* v_plane = (layout.format == PixelFormat::kYUV420)
                                     ? (src_bytes + layout.plane_offsets[2])
                                     : nullptr;
        const uint32_t v_stride = (layout.format == PixelFormat::kYUV420) ? layout.row_strides[2] : 0;

        for (uint32_t y = 0; y < h; ++y) {
            const uint8_t* y_row = y_plane + static_cast<size_t>(y) * y_stride;
            const uint32_t cy = y / 2;
            uint8_t* dst = out_rgb24.data() + static_cast<size_t>(y) * w * 3u;
            for (uint32_t x = 0; x < w; ++x) {
                const uint32_t cx = x / 2;
                float yv = limited ? ((static_cast<float>(y_row[x]) - 16.0f) / 219.0f)
                                   : (static_cast<float>(y_row[x]) / 255.0f);
                uint8_t u8 = 128;
                uint8_t v8 = 128;
                if (layout.format == PixelFormat::kNV12) {
                    const uint8_t* uv_row = uv_plane + static_cast<size_t>(cy) * uv_stride;
                    u8 = uv_row[cx * 2 + 0];
                    v8 = uv_row[cx * 2 + 1];
                } else {
                    u8 = uv_plane[static_cast<size_t>(cy) * uv_stride + cx];
                    v8 = v_plane[static_cast<size_t>(cy) * v_stride + cx];
                }
                float cb = (static_cast<float>(u8) - 128.0f) / (limited ? 224.0f : 255.0f);
                float cr = (static_cast<float>(v8) - 128.0f) / (limited ? 224.0f : 255.0f);
                float r = yv + 2.0f * (1.0f - kr) * cr;
                float b = yv + 2.0f * (1.0f - kb) * cb;
                float g = (yv - kr * r - kb * b) / kg;
                dst[x * 3 + 0] = ClampByteF(r * 255.0f);
                dst[x * 3 + 1] = ClampByteF(g * 255.0f);
                dst[x * 3 + 2] = ClampByteF(b * 255.0f);
            }
        }
        return true;
    }
    return false;
}
#endif

}  // namespace

// ---------------------------------------------------------------------------
// JoltRaycastAdapter
// ---------------------------------------------------------------------------

RayHit JoltRaycastAdapter::TraceRay(const RayQuery& query) const {
    if (!jolt_) return RayHit{};
    if (!exclude_entity_.IsValid()) {
        return jolt_->TraceRay(query);
    }
    auto hits = jolt_->TraceRayMultiHit(query, 4u);
    for (const auto& h : hits) {
        if (!h.hit) continue;
        if (h.entity == exclude_entity_) continue;
        return h;
    }
    return RayHit{};
}

std::vector<RayHit> JoltRaycastAdapter::TraceRayMultiHit(const RayQuery& query,
                                                         uint32_t max_hits) const {
    std::vector<RayHit> out;
    if (!jolt_ || max_hits == 0u) return out;
    if (!exclude_entity_.IsValid()) {
        return jolt_->TraceRayMultiHit(query, max_hits);
    }
    auto hits = jolt_->TraceRayMultiHit(query, max_hits + 2u);
    out.reserve(std::min<size_t>(hits.size(), max_hits));
    for (auto& h : hits) {
        if (!h.hit) continue;
        if (h.entity == exclude_entity_) continue;
        out.push_back(std::move(h));
        if (out.size() >= max_hits) break;
    }
    return out;
}

// ---------------------------------------------------------------------------
// SimEngineApp Construction & Configuration
// ---------------------------------------------------------------------------

SimEngineApp::SimEngineApp(SimEngineAppOptions options)
    : options_(std::move(options)),
      lifecycle_(options_.wall_clock) {
    RuntimeHooks hooks{};
    hooks.on_load_scene = [this](const EffectiveConfig& cfg, RunBatchId batch) {
        return OnLoadScene(cfg, batch);
    };
    hooks.on_warmup = [this](const EffectiveConfig& cfg, RunBatchId batch) {
        return OnWarmup(cfg, batch);
    };
    hooks.on_reset_initial_state = [this](RunBatchId batch) {
        return OnResetInitialState(batch);
    };
    hooks.on_execute_auto_interval = [this](RunBatchId /*batch*/,
                                            std::shared_ptr<std::atomic<bool>> /*cancel*/,
                                            MasterScheduler* sched) {
        if (!sched) return SimErrorCode::kInvalidState;
        StepAdvanceResult ar = sched->RunAutoInterval(auto_interval_clamp_end_);
        return ar.code;
    };
    hooks.on_stop_batch = [this](RunBatchId batch, const std::string& reason) {
        OnStopBatch(batch, reason);
    };
    hooks.on_serialize_world_state = [this](RunBatchId batch) {
        return OnSerializeWorldState(batch);
    };
    hooks.on_deserialize_world_state = [this](RunBatchId batch, const std::string& blob) {
        return OnDeserializeWorldState(batch, blob);
    };
    hooks.on_post_restore_warmup = [this](const EffectiveConfig& cfg, RunBatchId batch) {
        return OnPostRestoreWarmup(cfg, batch);
    };
    lifecycle_.SetHooks(std::move(hooks));
}

SimEngineApp::~SimEngineApp() {
    if (collision_chunk_streamer_) {
        collision_chunk_streamer_->Shutdown();
        collision_chunk_streamer_.reset();
    }
#ifdef GS_ENABLE_VULKAN
    if (map_streaming_bridge_) {
        map_streaming_bridge_->Reset();
        map_streaming_bridge_.reset();
    }
    if (gpu_ranging_pipeline_) {
        gpu_ranging_pipeline_->Shutdown();
        gpu_ranging_pipeline_.reset();
    }
    if (photoreal_renderer_) {
        photoreal_renderer_->Shutdown();
        photoreal_renderer_.reset();
    }
    if (vulkan_renderer_) {
        vulkan_renderer_->Shutdown();
        vulkan_renderer_.reset();
    }
#endif
}

bool SimEngineApp::IsVulkanCompiled() const {
#ifdef GS_ENABLE_VULKAN
    return true;
#else
    return false;
#endif
}

SimErrorCode SimEngineApp::ApplyOptionsToConfig(EffectiveConfig& cfg,
                                                std::string* error_out) const {
    if (!options_.backend_override.empty()) {
        if (options_.backend_override != "mock" &&
            options_.backend_override != "vulkan" &&
            options_.backend_override != "cpu") {
            if (error_out) {
                *error_out = "Unknown sensor backend override: " + options_.backend_override;
            }
            return SimErrorCode::kInvalidArgument;
        }
        cfg.engine.sensor_backend = options_.backend_override;
    }

    if (!options_.quality.empty() &&
        options_.quality != "fast" &&
        options_.quality != "photoreal") {
        if (error_out) {
            *error_out = "Unknown render quality '" + options_.quality +
                         "' (expected 'fast' or 'photoreal')";
        }
        return SimErrorCode::kInvalidArgument;
    }

    if (!options_.env_preset.empty() &&
        options_.env_preset != "day" &&
        options_.env_preset != "wet" &&
        options_.env_preset != "sunset" &&
        options_.env_preset != "night") {
        if (error_out) {
            *error_out = "Unknown environment preset '" + options_.env_preset +
                         "' (expected 'day', 'wet', 'sunset', or 'night')";
        }
        return SimErrorCode::kInvalidArgument;
    }

    if (cfg.engine.sensor_backend == "vulkan" && !IsVulkanCompiled()) {
        if (error_out) {
            *error_out = "Vulkan backend requested but not compiled into this binary (GS_ENABLE_VULKAN disabled)";
        }
        return SimErrorCode::kHardwareCapabilityMissing;
    }

    if (options_.mode_override.has_value()) {
        SteppingMode m = *options_.mode_override;
        cfg.run.time.mode = m;
        if (m == SteppingMode::kSynchronous) {
            cfg.run.time.tick_period.reset();
            cfg.run.time.tick_period_auto = false;
            if (options_.step_period_override.has_value()) {
                cfg.run.time.step_period = options_.step_period_override;
            } else if (!cfg.run.time.step_period.has_value()) {
                cfg.run.time.step_period = RationalTime(1, 30);
            }
        } else {
            cfg.run.time.step_period.reset();
            if (options_.tick_period_override.has_value()) {
                cfg.run.time.tick_period = options_.tick_period_override;
                cfg.run.time.tick_period_auto = false;
            } else if (options_.tick_period_auto_override) {
                cfg.run.time.tick_period.reset();
                cfg.run.time.tick_period_auto = true;
            } else if (!cfg.run.time.tick_period.has_value() && !cfg.run.time.tick_period_auto) {
                cfg.run.time.tick_period = RationalTime(1, 30);
                cfg.run.time.tick_period_auto = false;
            }
        }
    } else {
        if (options_.step_period_override.has_value() &&
            cfg.run.time.mode == SteppingMode::kSynchronous) {
            cfg.run.time.step_period = options_.step_period_override;
        }
        if (options_.tick_period_override.has_value() &&
            cfg.run.time.mode != SteppingMode::kSynchronous) {
            cfg.run.time.tick_period = options_.tick_period_override;
            cfg.run.time.tick_period_auto = false;
        }
    }

    // Recompute deterministic config_hash after applying runtime overrides before freezing.
    RecomputeConfigHash(cfg);
    cfg.frozen = true;
    return SimErrorCode::kOk;
}

ConfigLoadResult SimEngineApp::LoadConfig(const std::string& run_yaml_path,
                                          const ConfigLoadOptions& load_opts) {
    ConfigLoadResult loaded = LoadEffectiveConfig(run_yaml_path, load_opts);
    if (!loaded.ok) {
        if (!loaded.diagnostics.empty()) {
            last_error_ = loaded.diagnostics.front().message;
        } else {
            last_error_ = "Configuration load failed";
        }
        return loaded;
    }

    std::string opt_err;
    SimErrorCode opt_rc = ApplyOptionsToConfig(loaded.config, &opt_err);
    if (opt_rc != SimErrorCode::kOk) {
        loaded.ok = false;
        loaded.diagnostics.push_back(ConfigDiagnostic{
            opt_rc, run_yaml_path, "options", options_.backend_override, {}, opt_err});
        last_error_ = opt_err;
        return loaded;
    }

    SimErrorCode init_rc = InitializeWithConfig(loaded.config);
    if (init_rc != SimErrorCode::kOk) {
        loaded.ok = false;
        loaded.diagnostics.push_back(ConfigDiagnostic{
            init_rc, run_yaml_path, "lifecycle", "", {},
            last_error_.empty() ? std::string(SimErrorCodeToString(init_rc)) : last_error_});
    }
    return loaded;
}

SimErrorCode SimEngineApp::InitializeWithConfig(const EffectiveConfig& config) {
    EffectiveConfig cfg = config;
    std::string opt_err;
    SimErrorCode opt_rc = ApplyOptionsToConfig(cfg, &opt_err);
    if (opt_rc != SimErrorCode::kOk) {
        last_error_ = opt_err;
        return opt_rc;
    }

    if (lifecycle_.State() == LifecycleState::kCreated) {
        SimErrorCode rc = lifecycle_.Initialize(cfg);
        if (rc != SimErrorCode::kOk) {
            last_error_ = lifecycle_.LastErrorMessage();
            return rc;
        }
        rc = lifecycle_.LoadScene();
        if (rc != SimErrorCode::kOk) {
            last_error_ = lifecycle_.LastErrorMessage();
            return rc;
        }
        return SimErrorCode::kOk;
    }

    SimErrorCode rc = lifecycle_.Reload(cfg);
    if (rc != SimErrorCode::kOk) {
        last_error_ = lifecycle_.LastErrorMessage();
    }
    return rc;
}

SimErrorCode SimEngineApp::Start() {
    SimErrorCode rc = lifecycle_.Start();
    if (rc != SimErrorCode::kOk) {
        last_error_ = lifecycle_.LastErrorMessage();
        return rc;
    }
    io_bridge_.FinalizeStreamsAndStart();
    return SimErrorCode::kOk;
}

SimErrorCode SimEngineApp::Pause() {
    auto res = lifecycle_.Pause();
    if (res.code == SimErrorCode::kOk) {
        io_bridge_.Pause();
    }
    return res.code;
}

SimErrorCode SimEngineApp::Resume() {
    SimErrorCode rc = lifecycle_.Resume();
    if (rc == SimErrorCode::kOk) {
        io_bridge_.Resume();
    }
    return rc;
}

SimErrorCode SimEngineApp::Stop() {
    SimErrorCode rc = lifecycle_.Stop();
    io_bridge_.Stop();
    return rc;
}

SimErrorCode SimEngineApp::Reset() {
    SimErrorCode rc = lifecycle_.Reset();
    if (rc == SimErrorCode::kOk) {
        io_bridge_.Reset(lifecycle_.RunBatch());
    }
    return rc;
}

SimErrorCode SimEngineApp::Checkpoint(CheckpointData* out) {
    SimErrorCode rc = lifecycle_.Checkpoint(out);
    if (rc != SimErrorCode::kOk) {
        last_error_ = lifecycle_.LastErrorMessage();
    }
    return rc;
}

SimErrorCode SimEngineApp::RestoreCheckpoint(const CheckpointData& cp) {
    SimErrorCode rc = lifecycle_.RestoreCheckpoint(cp);
    if (rc != SimErrorCode::kOk) {
        last_error_ = lifecycle_.LastErrorMessage();
        return rc;
    }
    io_bridge_.Reset(lifecycle_.RunBatch());
    return SimErrorCode::kOk;
}

// ---------------------------------------------------------------------------
// Physics Backend, Weather, Ego Dynamics & XOSC Helpers
// ---------------------------------------------------------------------------

SimErrorCode SimEngineApp::InitializePhysicsBackend(const EffectiveConfig& cfg) {
    std::string pb = ToLowerAscii(cfg.engine.physics_backend);
    if (pb == "physx" || pb == "physx_adapter") {
        last_error_ = "Physics backend '" + cfg.engine.physics_backend + "' is not available on this host";
        return SimErrorCode::kHardwareCapabilityMissing;
    }

    // Single-Path Discipline: Jolt Physics v5.2.0 is the sole rigid-body & BVH raycast backend.
    jolt_physics_ = std::make_unique<JoltPhysicsBackend>(SolverConfig{}, &material_db_);
    jolt_raycast_adapter_.Configure(jolt_physics_.get(), ego_entity_);
    ConfigurePhysicsLayerPolicies();
    return SimErrorCode::kOk;
}

void SimEngineApp::ConfigurePhysicsLayerPolicies() {
    if (!jolt_physics_) return;
    auto set_policy = [&](uint32_t a, uint32_t b, CollisionPolicy p) {
        jolt_physics_->SetLayerPolicy(a, b, p);
    };
    set_policy(CollisionLayer::kRoadSurface, CollisionLayer::kVehicleBody, CollisionPolicy::kIgnore);
    set_policy(CollisionLayer::kRoadSurface, CollisionLayer::kPedestrian, CollisionPolicy::kIgnore);
    set_policy(CollisionLayer::kRoadSurface, CollisionLayer::kStaticWorld, CollisionPolicy::kIgnore);
    set_policy(CollisionLayer::kTriggerZone, CollisionLayer::kVehicleBody, CollisionPolicy::kIgnore);
    set_policy(CollisionLayer::kTriggerZone, CollisionLayer::kPedestrian, CollisionPolicy::kIgnore);
    set_policy(CollisionLayer::kTriggerZone, CollisionLayer::kStaticWorld, CollisionPolicy::kIgnore);
    set_policy(CollisionLayer::kTriggerZone, CollisionLayer::kRoadSurface, CollisionPolicy::kIgnore);
    set_policy(CollisionLayer::kTriggerZone, CollisionLayer::kTriggerZone, CollisionPolicy::kIgnore);
    set_policy(CollisionLayer::kVehicleBody, CollisionLayer::kVehicleBody, CollisionPolicy::kTwoWayResponse);
    set_policy(CollisionLayer::kVehicleBody, CollisionLayer::kStaticWorld, CollisionPolicy::kOneWayResponse);
    set_policy(CollisionLayer::kVehicleBody, CollisionLayer::kPedestrian, CollisionPolicy::kTwoWayResponse);
    set_policy(CollisionLayer::kPedestrian, CollisionLayer::kStaticWorld, CollisionPolicy::kOneWayResponse);
}

void SimEngineApp::RegisterEntityPhysicsProxy(EntityId id, bool is_static, float mass_override) {
    if (!jolt_physics_) return;
    const auto* tf = ecs_world_.Transforms().Get(id);
    const auto* col = ecs_world_.Collisions().Get(id);
    const auto* mat = ecs_world_.Materials().Get(id);
    const auto* dyn = ecs_world_.Dynamics().Get(id);
    if (!tf) return;

    const MaterialHandle mat_handle =
        mat ? mat->material : MaterialHandle{BuiltinMaterialId::kConcrete, 1};
    const Vec3f half_ext = col ? col->half_extents : Vec3f{1.0f, 1.0f, 0.75f};

    if (!effective_config_.engine.collision_enabled || !col || !col->enabled) {
        RegisterRaycastOnlyProxy(id, tf->pose, half_ext, mat_handle, is_static);
        return;
    }

    CollisionProxy proxy{};
    proxy.entity = id;
    proxy.part_id = 0;
    proxy.shape_type = ShapeType::kObb;
    proxy.half_extents = col->half_extents;
    // Road surfaces extend downward from z = 0 so their top surface aligns cleanly at z = 0.0 m.
    const float z_offset = (col->collision_layer == CollisionLayer::kRoadSurface)
                               ? -col->half_extents.z
                               : col->half_extents.z;
    proxy.local_transform = Transform3f{{0.0f, 0.0f, z_offset}, Quatf::Identity()};
    proxy.collision_layer = col->collision_layer;
    proxy.collision_mask = col->collision_mask;
    proxy.material = mat_handle;
    proxy.SetStatic(is_static);
    float mass = is_static ? 0.0f : (mass_override >= 0.0f ? mass_override : (dyn ? dyn->mass_kg : 1600.0f));
    proxy.SetMass(mass);

    jolt_physics_->RegisterProxy(proxy, tf->pose);
}

void SimEngineApp::RegisterRaycastOnlyProxy(EntityId id,
                                            const Transform3f& pose,
                                            const Vec3f& half_extents,
                                            MaterialHandle material,
                                            bool is_static) {
    if (!jolt_physics_ || !id.IsValid()) return;
    CollisionProxy proxy{};
    proxy.entity = id;
    proxy.part_id = 0;
    proxy.shape_type = ShapeType::kObb;
    proxy.half_extents = {
        std::max(0.05f, half_extents.x),
        std::max(0.05f, half_extents.y),
        std::max(0.05f, half_extents.z),
    };
    proxy.local_transform = Transform3f{{0.0f, 0.0f, proxy.half_extents.z}, Quatf::Identity()};
    proxy.collision_layer = CollisionLayer::kTriggerZone;
    proxy.collision_mask = CollisionLayer::kNone;
    proxy.material = material.IsValid() ? material : MaterialHandle{BuiltinMaterialId::kConcrete, 1};
    proxy.SetStatic(is_static);
    proxy.SetMass(is_static ? 0.0f : 1500.0f);
    jolt_physics_->RegisterProxy(proxy, pose);
    jolt_physics_->SetEntityMaxPolicy(id, CollisionPolicy::kIgnore);
}

WheelGroundContact SimEngineApp::QueryGroundContactAt(const Vec3f& wheel_world_pos) const {
    WheelGroundContact contact{};
    MaterialHandle surf_mat{BuiltinMaterialId::kAsphalt, 1};
    bool hit_jolt = false;

    // 1. Primary fast path: Jolt BVH raycast against streamed static road meshes & road proxies.
    if (jolt_physics_) {
        RayQuery rq{};
        rq.origin = {wheel_world_pos.x, wheel_world_pos.y, wheel_world_pos.z + 2.0f};
        rq.direction = {0.0f, 0.0f, -1.0f};
        rq.t_min = 0.01f;
        rq.t_max = 12.0f;
        rq.layer = RayProxyLayer::kRanging;
        rq.instance_mask = CollisionLayer::kRoadSurface;
        RayHit hit = jolt_physics_->TraceRay(rq);
        if (hit.hit) {
            contact.height_m = hit.position.z;
            contact.normal_enu = hit.normal.LengthSq() > 1e-6f
                                     ? hit.normal.Normalized()
                                     : Vec3f{0.0f, 0.0f, 1.0f};
            if (contact.normal_enu.z < 0.0f) {
                contact.normal_enu = contact.normal_enu * -1.0f;
            }
            if (hit.material.IsValid()) {
                surf_mat = hit.material;
            }
            contact.hit = true;
            hit_jolt = true;
        }
    }

    // 2. Fallback to analytical RoadNetwork::QueryPosition only when no Jolt road mesh is hit.
    if (!hit_jolt) {
        RoadQueryResult rq = road_network_.QueryPosition(wheel_world_pos, std::nullopt, 25.0f, 10.0f);
        if (rq.ok && rq.Best() != nullptr) {
            const auto& best = *rq.Best();
            contact.height_m = static_cast<float>(best.road_z_m);
            contact.normal_enu =
                best.pose.pose_enu.TransformDirection({0.0f, 0.0f, 1.0f}).Normalized();
            if (best.pose.surface_material.IsValid()) {
                surf_mat = best.pose.surface_material;
            }
            contact.hit = true;
        } else {
            contact.height_m = 0.0f;
            contact.normal_enu = {0.0f, 0.0f, 1.0f};
            contact.hit = true;
        }
    }

    const DynamicSurfaceState s = weather_system_.QuerySurfaceStateAt(wheel_world_pos, Now());
    MaterialQuery mq{};
    mq.domain = MaterialDomain::kContact;
    const MaterialEvalResult eval = material_db_.Evaluate(surf_mat, s, mq);
    if (eval.valid && eval.dynamic_friction > 0.05f) {
        contact.friction_scale = std::clamp(eval.dynamic_friction, 0.15f, 1.2f);
    } else if (s.icing) {
        contact.friction_scale = 0.25f;
    } else if (s.snow_accumulation_mm > 2.0f) {
        contact.friction_scale = 0.35f;
    } else {
        float w = std::clamp(s.wetness, 0.0f, 1.0f);
        float water_pen = std::clamp(s.water_film_thickness_mm * 0.05f, 0.0f, 0.25f);
        contact.friction_scale = std::clamp(0.95f - 0.40f * w - water_pen, 0.25f, 1.0f);
    }
    return contact;
}

void SimEngineApp::InitializeCollisionStreaming(const EffectiveConfig& cfg, bool wait_initial) {
    collision_streaming_active_ = false;
    if (!cfg.engine.map_streaming_enabled || !jolt_physics_) {
        if (collision_chunk_streamer_) {
            collision_chunk_streamer_->Reset();
            ApplyStreamedColliderOps();
        }
        return;
    }

    if (!collision_chunk_streamer_) {
        collision_chunk_streamer_ = std::make_unique<CollisionChunkStreamer>();
    } else {
        collision_chunk_streamer_->Reset();
        ApplyStreamedColliderOps();
    }

    bool loaded = false;
    std::string stream_err;
    if (!cfg.map_package.chunks.empty()) {
        loaded = collision_chunk_streamer_->LoadManifest(cfg.map_package, &stream_err);
    } else if (!cfg.run.map_package.empty()) {
        std::string base_dir = !cfg.run.source_file.empty()
                                   ? fs::path(cfg.run.source_file).parent_path().string()
                                   : cfg.map_package.root_directory;
        loaded = collision_chunk_streamer_->LoadMapPackage(
            cfg.run.map_package, base_dir, cfg.run.expected_map_version, &stream_err);
    }
    if (!loaded) {
        return;
    }

    collision_streaming_active_ = true;
    const Vec3f ego_pos = ego_dynamics_ ? ego_dynamics_->State().pose_enu.translation : Vec3f{};
    const Vec3f ego_vel = ego_dynamics_ ? ego_dynamics_->State().velocity_enu : Vec3f{};
    collision_chunk_streamer_->UpdateForEgo(
        Vec3d{ego_pos.x, ego_pos.y, ego_pos.z}, ego_vel, ecs_world_.StateVersion(), 5.0f);
    if (wait_initial) {
        collision_chunk_streamer_->WaitForPendingLoads(2000);
        collision_chunk_streamer_->PollReady(ecs_world_.StateVersion());
    }
    ApplyStreamedColliderOps();
}

void SimEngineApp::UpdateCollisionStreamingForEgo() {
    if (!collision_streaming_active_ || !collision_chunk_streamer_ || !jolt_physics_) {
        return;
    }
    const Vec3f ego_pos = ego_dynamics_ ? ego_dynamics_->State().pose_enu.translation : Vec3f{};
    const Vec3f ego_vel = ego_dynamics_ ? ego_dynamics_->State().velocity_enu : Vec3f{};
    collision_chunk_streamer_->UpdateForEgo(
        Vec3d{ego_pos.x, ego_pos.y, ego_pos.z}, ego_vel, ecs_world_.StateVersion(), 5.0f);
    ApplyStreamedColliderOps();
}

size_t SimEngineApp::ApplyStreamedColliderOps() {
    if (!collision_chunk_streamer_ || !jolt_physics_) {
        return 0u;
    }
    auto ops = collision_chunk_streamer_->DrainPendingColliderOps();
    if (ops.empty()) {
        return 0u;
    }

    for (const auto& op : ops) {
        const EntityId chunk_ent{op.proxy_id, 1u};
        if (op.kind == ColliderOpKind::kRegister) {
            if (op.mesh.Empty()) continue;
            CollisionProxy proxy{};
            proxy.entity = chunk_ent;
            proxy.part_id = 0u;
            proxy.shape_type = ShapeType::kStaticMesh;
            proxy.collision_layer = CollisionLayer::kRoadSurface;
            proxy.collision_mask = CollisionLayer::kAll;
            proxy.material = MaterialHandle{BuiltinMaterialId::kAsphalt, 1};
            proxy.SetStatic(true);
            proxy.SetMass(0.0f);

            const size_t tri_count = op.mesh.TriangleCount();
            proxy.static_triangles.reserve(tri_count);
            for (size_t ti = 0; ti < tri_count; ++ti) {
                const uint32_t i0 = op.mesh.indices[ti * 3u + 0u];
                const uint32_t i1 = op.mesh.indices[ti * 3u + 1u];
                const uint32_t i2 = op.mesh.indices[ti * 3u + 2u];
                if (i0 < op.mesh.vertices.size() &&
                    i1 < op.mesh.vertices.size() &&
                    i2 < op.mesh.vertices.size()) {
                    proxy.static_triangles.push_back(
                        Triangle3f{op.mesh.vertices[i0], op.mesh.vertices[i1], op.mesh.vertices[i2]});
                }
            }
            if (!proxy.static_triangles.empty()) {
                jolt_physics_->RegisterProxy(proxy, Transform3f::Identity());
            }
        } else if (op.kind == ColliderOpKind::kUnregister) {
            jolt_physics_->UnregisterProxy(ProxyKey{chunk_ent, 0u});
        }
    }

    jolt_physics_->FlushPendingChanges();

    const CollisionStreamingStats st = collision_chunk_streamer_->Stats();
    metrics_.SetGauge("streaming.collision.manifest_chunks", static_cast<double>(st.manifest_chunks));
    metrics_.SetGauge("streaming.collision.active_colliders", static_cast<double>(st.active_colliders));
    metrics_.SetGauge("streaming.collision.total_loaded", static_cast<double>(st.total_loaded));
    metrics_.SetGauge("streaming.collision.total_evicted", static_cast<double>(st.total_evicted));
    return ops.size();
}

void SimEngineApp::EnsureDefaultTrafficSignal() {
    active_traffic_signal_id_ = "urban_gantry_main";
    if (road_network_.Signals().FindSignal(active_traffic_signal_id_) == nullptr) {
        TrafficSignalDef def{};
        def.signal_id = active_traffic_signal_id_;
        def.group_id = "urban_corridor_main";
        def.road_id = 1;
        def.s = 30.0;
        def.t = -7.6;
        def.z_offset = 5.6;
        def.orientation = "-";
        def.stop_line_s = 28.0;
        def.controlled_lanes = {-1, -2};
        def.allowed_movements = {"straight"};
        def.position_enu = {30.0f, -7.6f, 5.6f};
        def.default_cycle = {
            {SignalPhase::kGreen, 25.0},
            {SignalPhase::kYellow, 4.0},
            {SignalPhase::kRed, 25.0},
        };
        def.cycle_phase_offset_s = 0.0;
        road_network_.RegisterSignal(def);
    }
    SyncTrafficSignalPhase(RationalTime(0, 1));
}

SignalPhase SimEngineApp::SyncTrafficSignalPhase(RationalTime t) {
    TrafficSignalState st = road_network_.Signals().Evaluate(active_traffic_signal_id_, t);
    if (st.valid) {
        SignalPhase phase = st.phase;
        if (phase == SignalPhase::kFlashingYellow) {
            const int64_t half_sec = static_cast<int64_t>(std::floor(t.ToSecondsDouble() * 2.0));
            phase = ((half_sec & 1) == 0) ? SignalPhase::kYellow : SignalPhase::kOff;
        }
        active_traffic_signal_phase_ = phase;
    } else {
        active_traffic_signal_phase_ = SignalPhase::kGreen;
    }
    metrics_.SetGauge("world.traffic_signal_phase",
                      static_cast<double>(static_cast<uint8_t>(active_traffic_signal_phase_)));
    return active_traffic_signal_phase_;
}

uint32_t SimEngineApp::ActiveTrafficSignalMeshId() const {
    switch (active_traffic_signal_phase_) {
        case SignalPhase::kGreen:
            return kTrafficGantryMeshGreen;
        case SignalPhase::kRed:
            return kTrafficGantryMeshRed;
        case SignalPhase::kYellow:
        case SignalPhase::kFlashingYellow:
            return kTrafficGantryMeshYellow;
        case SignalPhase::kOff:
        default:
            return kTrafficGantryMeshOff;
    }
}

void SimEngineApp::SyncWeatherFromOptions() {
    WeatherPreset preset = WeatherPreset::kClear;
    if (options_.env_preset == "wet") {
        preset = WeatherPreset::kRain;
    } else if (options_.env_preset == "night") {
        preset = WeatherPreset::kNight;
    }
    weather_system_.ApplyPreset(preset, RationalTime(0, 1));
    if (options_.wetness_override >= 0.0f) {
        DynamicSurfaceState s = weather_system_.GlobalSurfaceState();
        s.wetness = std::clamp(options_.wetness_override, 0.0f, 1.0f);
        weather_system_.SetGlobalSurfaceState(s, RationalTime(0, 1));
    }
}

void SimEngineApp::SyncEgoDynamicsSurfaceState() {
    if (!ego_dynamics_) return;
    const DynamicSurfaceState& s = weather_system_.GlobalSurfaceState();
    if (auto* fw = dynamic_cast<CalibratedFourWheelModel*>(ego_dynamics_.get())) {
        fw->SetSurfaceState(s);
    } else if (auto* fmi = dynamic_cast<Fmi2VehicleDynamicsModel*>(ego_dynamics_.get())) {
        float mu = s.icing ? 0.25f
                           : (s.snow_accumulation_mm > 2.0f
                                  ? 0.35f
                                  : std::clamp(0.95f - 0.40f * std::clamp(s.wetness, 0.0f, 1.0f),
                                               0.25f, 1.0f));
        fmi->SetRoadFriction(mu);
    }
}

SimErrorCode SimEngineApp::InitializeEgoDynamics(const EffectiveConfig& cfg,
                                                 const Transform3f& initial_pose,
                                                 float initial_speed_mps) {
    initial_ego_pose_ = initial_pose;
    initial_ego_speed_mps_ = initial_speed_mps;

    const std::string model_lower = ToLowerAscii(cfg.rig.ego.model);
    const std::string& rig_base = cfg.rig.source_file;

    const bool want_fmi2 =
        !cfg.rig.ego.fmu_file.empty() ||
        model_lower == "fmi2" ||
        model_lower == "fmi2_co_simulation" ||
        model_lower.rfind("fmi2/", 0) == 0;

    const bool want_14dof =
        !want_fmi2 &&
        (!cfg.rig.ego.calibration_yaml.empty() ||
         !cfg.rig.ego.tir_file.empty() ||
         model_lower == "calibrated/four_wheel_14dof" ||
         model_lower == "builtin/four_wheel_14dof" ||
         model_lower == "four_wheel_14dof" ||
         model_lower == "14dof" ||
         model_lower == "four_wheel");

    if (want_fmi2) {
        Fmi2VehicleConfig fcfg{};
        fcfg.fmu_or_so_path = ResolveRelativeAssetPath(cfg.rig.ego.fmu_file, rig_base);
        auto fmi = std::make_unique<Fmi2VehicleDynamicsModel>(
            ego_entity_, fcfg, initial_pose, initial_speed_mps);
        std::string fmi_err;
        if (!fmi->Initialize(&fmi_err)) {
            last_error_ = "FMI 2.0 ego dynamics initialization failed: " + fmi_err;
            return SimErrorCode::kInvalidArgument;
        }
        fmi->SetGroundQueryCallback([this](const Vec3f& wheel_world_pos) -> WheelGroundContact {
            return QueryGroundContactAt(wheel_world_pos);
        });
        ego_dynamics_ = std::move(fmi);
    } else if (want_14dof) {
        VehicleCalibrationProfile profile = VehicleCalibrationProfile::DefaultPassengerSedan();
        PacejkaTirParams tir = PacejkaTirParams::DefaultPassengerSedan();

        if (!cfg.rig.ego.calibration_yaml.empty()) {
            std::string cal_path = ResolveRelativeAssetPath(cfg.rig.ego.calibration_yaml, rig_base);
            std::string cal_err;
            if (!VehicleCalibrationProfile::LoadFromYaml(cal_path, &profile, &cal_err)) {
                last_error_ = "Failed to load 14-DOF vehicle calibration YAML '" + cal_path +
                              "': " + cal_err;
                return SimErrorCode::kInvalidArgument;
            }
            if (!profile.resolved_tir_path.empty() && cfg.rig.ego.tir_file.empty()) {
                std::string tir_err;
                if (!TirTireParser::ParseFile(profile.resolved_tir_path, &tir, &tir_err)) {
                    last_error_ = "Failed to parse .tir file '" + profile.resolved_tir_path +
                                  "': " + tir_err;
                    return SimErrorCode::kInvalidArgument;
                }
            }
        }
        if (!cfg.rig.ego.tir_file.empty()) {
            std::string tir_path = ResolveRelativeAssetPath(cfg.rig.ego.tir_file, rig_base);
            std::string tir_err;
            if (!TirTireParser::ParseFile(tir_path, &tir, &tir_err)) {
                last_error_ = "Failed to parse ego .tir file '" + tir_path + "': " + tir_err;
                return SimErrorCode::kInvalidArgument;
            }
        }

        auto fw = std::make_unique<CalibratedFourWheelModel>(
            ego_entity_, profile, tir, initial_pose, initial_speed_mps);
        fw->SetGroundQueryCallback([this](const Vec3f& wheel_world_pos) -> WheelGroundContact {
            return QueryGroundContactAt(wheel_world_pos);
        });
        ego_dynamics_ = std::move(fw);
    } else if (model_lower == "builtin/kinematic_bicycle" || model_lower == "kinematic_bicycle") {
        ego_dynamics_ = std::make_unique<KinematicBicycleModel>(
            ego_entity_, initial_pose, initial_speed_mps, options_.bicycle_params);
    } else {
        ego_dynamics_ = std::make_unique<ConstantVelocityVehicleModel>(
            ego_entity_, initial_pose, initial_speed_mps);
    }

    SyncEgoDynamicsSurfaceState();

    // Configure ChassisSensor from the ego model's honest capability manifest (zero-spoofing),
    // preserving configured chassis measurement mode & stream_id across resets and XOSC rebinds.
    const double chassis_hz = cfg.rig.ego.dynamics_hz > 0.0 ? cfg.rig.ego.dynamics_hz : 100.0;
    const ChassisCapabilityManifest manifest = ego_dynamics_->BuildChassisCapabilities(chassis_hz);
    chassis_sensor_ = std::make_unique<ChassisSensor>(manifest);
    const SensorConfig* chassis_sc = nullptr;
    for (const auto& sc : cfg.sensors.sensors) {
        if (sc.type == SensorType::kChassis) {
            chassis_sc = &sc;
            break;
        }
    }
    if (chassis_sub_.field_group_mask == 0u) {
        chassis_sub_.field_group_mask = ChassisFieldGroup::kAll;
    }
    if (chassis_sc != nullptr) {
        chassis_sub_.mode = chassis_sc->measurement;
    }
    if (chassis_stream_id_ != 0u) {
        chassis_sub_.stream_id = chassis_stream_id_;
    } else if (chassis_sub_.stream_id == 0u) {
        chassis_sub_.stream_id = 1u;
    }

    RefreshEcsFromEgoState();
    SyncRaycastPose(ego_entity_, ego_dynamics_->State().pose_enu);
    InvalidateTickPoseCache();
    return SimErrorCode::kOk;
}

SimErrorCode SimEngineApp::LoadXoscScenarioIfConfigured(const EffectiveConfig& cfg) {
    std::string scene_path = !cfg.run.resolved_scene.empty() ? cfg.run.resolved_scene : cfg.run.scene;
    if (scene_path.empty() || !EndsWithCaseInsensitive(scene_path, ".xosc")) {
        return SimErrorCode::kOk;
    }
    scene_path = ResolveRelativeAssetPath(scene_path, cfg.run.source_file);
    std::error_code ec;
    if (!fs::is_regular_file(scene_path, ec)) {
        last_error_ = "Configured OpenSCENARIO file not found: " + scene_path;
        return SimErrorCode::kMapAssetMissing;
    }

    XoscParseResult parsed = ParseXoscFile(scene_path);
    if (!parsed.ok) {
        last_error_ = parsed.diagnostics.empty() ? ("Failed to parse XOSC: " + scene_path)
                                                 : parsed.diagnostics.front().Format();
        return SimErrorCode::kInvalidArgument;
    }

    // If XOSC specifies a logicFile .xodr and we are still on builtin road, load it.
    if (cfg.map_package.is_builtin && !parsed.scenario.road_network.logic_file.empty()) {
        std::string xodr_path =
            ResolveRelativeAssetPath(parsed.scenario.road_network.logic_file, scene_path);
        if (fs::is_regular_file(xodr_path, ec)) {
            RoadLoadResult rlr = road_network_.LoadFromOpenDriveFile(xodr_path, 1);
            if (!rlr.ok) {
                last_error_ = "Failed to load XOSC OpenDRIVE road network '" + xodr_path +
                              "': " + rlr.error;
                return rlr.error_code != SimErrorCode::kOk ? rlr.error_code
                                                           : SimErrorCode::kInvalidArgument;
            }
            EnsureDefaultTrafficSignal();
        }
    }

    XoscExecutorLoadResult loaded =
        LoadIntoScenarioExecutor(parsed.scenario, scenario_executor_, &ecs_world_, &road_network_);
    if (!loaded.ok) {
        last_error_ = loaded.diagnostics.empty() ? "Failed to bind XOSC scenario into executor"
                                                 : loaded.diagnostics.front().Format();
        return SimErrorCode::kInvalidArgument;
    }

    for (const auto& [name, binding] : loaded.bindings) {
        if (binding.is_ego) {
            // Rebind ego_entity_ directly to the XOSC-spawned ECS entity so XOSC trigger
            // conditions and Ego dynamics/sampling/physics reference the exact same EntityId.
            if (ego_entity_.IsValid() && ego_entity_ != binding.entity_id) {
                if (jolt_physics_) {
                    jolt_physics_->DestroyEntity(RunBatch(), ego_entity_, RationalTime(0, 1));
                }
                ecs_world_.QueueDestroy(ego_entity_);
                ecs_world_.CommitStructuralChanges(
                    ExecutionPhase::k08_StructuralChanges, RationalTime(0, 1));
            }
            ego_entity_ = binding.entity_id;
            jolt_raycast_adapter_.Configure(jolt_physics_.get(), ego_entity_);

            // Populate visual/semantic components expected by rendering & snapshots on the XOSC Ego.
            if (!ecs_world_.Meshes().Has(ego_entity_)) {
                ecs_world_.Meshes().Emplace(
                    ego_entity_, MeshComponent{BuiltinMeshId::kSedanVehicle, 0, true});
            }
            if (!ecs_world_.Materials().Has(ego_entity_)) {
                ecs_world_.Materials().Emplace(
                    ego_entity_, MaterialComponent{{BuiltinMaterialId::kCarPaint, 1}});
            }
            if (auto* sem = ecs_world_.Semantics().Get(ego_entity_)) {
                if (sem->semantic_class_id == 0u) sem->semantic_class_id = SemanticClassId::kVehicle;
            } else {
                ecs_world_.Semantics().Emplace(
                    ego_entity_, SemanticComponent{SemanticClassId::kVehicle, name, "ego"});
            }
            if (ego_control_) {
                ego_control_->Reset(RunBatch(), ego_entity_);
            }

            const float speed = static_cast<float>(
                binding.initial_speed_mps > 0.0 ? binding.initial_speed_mps : cfg.rig.ego.speed_mps);
            SimErrorCode ego_rc = InitializeEgoDynamics(cfg, binding.initial_pose, speed);
            if (ego_rc != SimErrorCode::kOk) {
                return ego_rc;
            }
            RegisterEntityPhysicsProxy(ego_entity_, false);
            if (jolt_physics_) {
                jolt_physics_->FlushPendingChanges();
            }
            const auto& st = ego_dynamics_->State();
            sampling_service_.SetActorRole(ego_entity_, "ego");
            sampling_service_.RecordPointState(
                ego_entity_, RationalTime(0, 1), st.pose_enu, st.velocity_enu,
                st.acceleration_enu, st.angular_velocity_radps,
                st.steering_wheel_angle_rad, st.cumulative_wheel_angle_rad,
                BuildDiscreteState(ego_entity_), BreakpointReason::kSpawn, true);
        } else {
            auto mit = loaded.owned_models.find(binding.entity_id);
            std::unique_ptr<IMotionModel> model;
            if (mit != loaded.owned_models.end() && mit->second) {
                model = std::move(mit->second);
            } else {
                model = std::make_unique<ParametricMotionModel>(
                    binding.entity_id, binding.initial_pose, binding.initial_speed_mps,
                    RationalTime::FromRateHz(40));
            }

            ActorSnapshot vis{};
            vis.entity = binding.entity_id;
            vis.name = name;
            vis.pose = binding.initial_pose;
            Vec3f fwd = binding.initial_pose.TransformDirection({1.0f, 0.0f, 0.0f}).Normalized();
            vis.velocity = fwd * static_cast<float>(binding.initial_speed_mps);
            if (const XoscEntity* xe = parsed.scenario.FindEntity(name)) {
                vis.half_extents = xe->bounding_box.HalfExtents();
            }
            if (binding.kind == XoscEntityKind::kPedestrian) {
                vis.mesh_id = BuiltinMeshId::kPedestrian;
                vis.material = {BuiltinMaterialId::kPedestrianRubber, 1};
                vis.semantic_class_id = SemanticClassId::kPedestrian;
            } else {
                vis.mesh_id = BuiltinMeshId::kSedanVehicle;
                vis.material = {BuiltinMaterialId::kCarPaint, 1};
                vis.semantic_class_id = SemanticClassId::kVehicle;
            }
            // AddNpcActor reuses the alive XOSC-spawned ECS entity directly without duplicating it.
            AddNpcActor(name, std::move(model), vis, /*enable_collision=*/true);
        }
    }

    InvalidateTickPoseCache();
    metrics_.SetGauge("scenario.xosc_loaded", 1.0);
    metrics_.SetGauge("scenario.xosc_triggers",
                      static_cast<double>(loaded.registered_trigger_names.size()));
    return SimErrorCode::kOk;
}

// ---------------------------------------------------------------------------
// Lifecycle Hooks: LoadScene -> Warmup -> ResetInitialState
// ---------------------------------------------------------------------------

SimErrorCode SimEngineApp::OnLoadScene(const EffectiveConfig& cfg, RunBatchId batch) {
    effective_config_ = cfg;
    active_backend_ = cfg.engine.sensor_backend.empty() ? "mock" : cfg.engine.sensor_backend;
    active_quality_ = options_.quality.empty() ? "fast" : options_.quality;
    vulkan_active_ = false;
    photoreal_active_ = false;
    last_error_.clear();

    if (active_backend_ == "vulkan" && !IsVulkanCompiled()) {
        last_error_ = "Vulkan backend requested in no-GPU build";
        return SimErrorCode::kHardwareCapabilityMissing;
    }

    // 1. Reset world, physics backend, weather, sampling, snapshot pool, scenario, stream registry.
    ecs_world_.Reset();
    if (collision_chunk_streamer_) {
        collision_chunk_streamer_->Reset();
    }
    collision_streaming_active_ = false;
    weather_system_.Reset();
    SyncWeatherFromOptions();
    sampling_service_.Reset(batch);
    snapshot_pool_.RetireAllForReset();
    scenario_executor_ = ScenarioExecutor{};
    npc_lod_manager_ = NpcLodManager(40.0);
    stream_registry_.ResetForRunBatch(batch);
    fault_controller_.Clear();
    metrics_.Reset();
    npcs_.clear();
    static_props_.clear();
    cameras_.clear();
    lidars_.clear();
    uss_sensors_.clear();
    radar_sensors_.clear();
    imu_sensors_.clear();
    imu_prev_state_.clear();
    gnss_sensors_.clear();
    last_gpu_radar_frames_.clear();
    pending_segments_.clear();
    active_segments_.clear();
    pending_commit_time_.reset();
    last_interval_collisions_.clear();
    dumped_frame_paths_.clear();
    ClearRetainedBuffers();
    InvalidateTickPoseCache();
#ifdef GS_ENABLE_VULKAN
    pending_photoreal_batch_time_.reset();
    pending_photoreal_camera_batch_.clear();
    photoreal_last_tlas_sync_time_.reset();
    photoreal_last_ddgi_sync_time_.reset();
    photoreal_ddgi_initialized_ = false;
    photoreal_scene_uploaded_ = false;
    photoreal_map_streaming_active_ = false;
    photoreal_gantry_instance_index_ = std::numeric_limits<size_t>::max();
    photoreal_dynamic_vehicles_.clear();
    photoreal_instance_velocities_.clear();
    photoreal_instance_angular_velocities_.clear();
    if (map_streaming_bridge_) {
        map_streaming_bridge_->Reset();
    }
#endif

    SimErrorCode phys_rc = InitializePhysicsBackend(cfg);
    if (phys_rc != SimErrorCode::kOk) {
        return phys_rc;
    }

    // 2. Load road network from OpenDRIVE (.xodr) when provided by map_package; fallback to builtin.
    bool loaded_xodr = false;
    if (!cfg.map_package.is_builtin) {
        std::string xodr_candidate;
        if (!cfg.map_package.road_source_path.empty()) {
            xodr_candidate = ResolveRelativeAssetPath(cfg.map_package.road_source_path,
                                                      cfg.map_package.root_directory);
        }
        if (xodr_candidate.empty()) {
            for (const auto& f : cfg.map_package.files) {
                if (f.role == "road" || EndsWithCaseInsensitive(f.relative_path, ".xodr")) {
                    xodr_candidate =
                        ResolveRelativeAssetPath(f.relative_path, cfg.map_package.root_directory);
                    break;
                }
            }
        }
        std::error_code ec;
        if (!xodr_candidate.empty() && fs::is_regular_file(xodr_candidate, ec)) {
            RoadLoadResult rlr = road_network_.LoadFromOpenDriveFile(xodr_candidate, 1);
            if (!rlr.ok) {
                last_error_ = "Failed to load OpenDRIVE road network '" + xodr_candidate +
                              "': " + rlr.error;
                return rlr.error_code != SimErrorCode::kOk ? rlr.error_code
                                                           : SimErrorCode::kInvalidArgument;
            }
            loaded_xodr = true;
            metrics_.SetGauge("map.xodr_loaded", 1.0);
        }
    }
    if (!loaded_xodr) {
        road_network_ = RoadNetwork::BuildBuiltinStraightRoadV1();
    }
    if (cfg.map_package.enu_origin.has_georef) {
        road_network_.SetOrigin(cfg.map_package.enu_origin);
    }
    EnsureDefaultTrafficSignal();
    traffic_manager_.SetRoadNetwork(&road_network_);
    traffic_manager_.SetSeed(cfg.run.seed);
    replay_log_.Clear();
    replay_log_.scenario_seed = cfg.run.seed;
    replay_log_.run_batch = batch;
    replay_log_.stepping_mode = cfg.run.time.mode;
    replay_log_.SetMaxFrames(options_.max_retained_trajectory_points);
    replay_log_.SetMaxRecords(options_.max_retained_trajectory_points);
    metrics_.SetGauge("map.road_count", static_cast<double>(road_network_.Geometry().Roads().size()));

    // 3. Initialize IO Bridge (SimServerIo + BufferLeasePoolManager + HilFrameGroupScheduler).
    app::IoBridgeConfig io_cfg{};
    io_cfg.stepping_mode = cfg.run.time.mode;
    io_cfg.step_period = cfg.run.time.step_period.value_or(RationalTime(1, 30));
    io_cfg.completion_level = cfg.run.time.completion;
    io_cfg.buffer_pool_slots = 64;
    io_cfg.buffer_slot_bytes = 256;
    io_cfg.retired_pool_byte_budget = 1024 * 1024;
    io_cfg.hil_strict_mode = cfg.run.time.strict;
    io_cfg.wall_clock = options_.wall_clock;
    io_bridge_.Initialize(io_cfg, cfg.run.scene.empty() ? "builtin/straight_road" : cfg.run.scene,
                          batch);

    // 4. Build initial world scene (road, roadside props, ego entity & dynamics, collision streaming).
    SimErrorCode scene_rc = BuildInitialWorldScene(cfg, batch);
    if (scene_rc != SimErrorCode::kOk) {
        return scene_rc;
    }

    // 5. Setup sensor models, LUTs, stream registry, cross-step acquisitions & IO streams.
    SetupSensorsAndStreams(cfg, batch);

    // 6. Register deterministic periodic tasks on MasterScheduler.
    RegisterSchedulerTasks(cfg);

    // 7. Parse & bind OpenSCENARIO (.xosc) if configured (after scheduler setup so NPC tasks register).
    SimErrorCode xosc_rc = LoadXoscScenarioIfConfigured(cfg);
    if (xosc_rc != SimErrorCode::kOk) {
        return xosc_rc;
    }

    metrics_.SetGauge("scene.static_props", static_cast<double>(static_props_.size()));
    metrics_.SetGauge("scene.sensors_configured", static_cast<double>(cfg.sensors.sensors.size()));
    return SimErrorCode::kOk;
}

SimErrorCode SimEngineApp::BuildInitialWorldScene(const EffectiveConfig& cfg, RunBatchId batch) {
    // Spawn static road segments covering x in [-40, 560] m and roadside props for camera/LiDAR.
    auto spawn_static = [&](const std::string& name, uint32_t mesh_id, uint32_t mat_id,
                            uint32_t sem_id, const Transform3f& pose, const Vec3f& half_ext,
                            uint32_t coll_layer) {
        EntitySpawnSpec spec{};
        spec.transform = TransformComponent{pose, {1.0f, 1.0f, 1.0f}};
        spec.mesh = MeshComponent{mesh_id, 0, true};
        spec.material = MaterialComponent{MaterialHandle{mat_id, 1}};
        spec.semantic = SemanticComponent{sem_id, name, "static"};
        spec.collision = CollisionComponent{
            half_ext, coll_layer, CollisionLayer::kAll, CollisionPolicy::kOneWayResponse, true};
        ecs_world_.QueueSpawn(spec);
    };

    for (int i = 0; i < 6; ++i) {
        float x0 = -40.0f + static_cast<float>(i) * 100.0f;
        spawn_static("road_seg_" + std::to_string(i), BuiltinMeshId::kRoadSegment,
                     BuiltinMaterialId::kAsphalt, SemanticClassId::kRoad,
                     Transform3f{{x0, 0.0f, 0.0f}, Quatf::Identity()}, {50.0f, 7.0f, 0.1f},
                     CollisionLayer::kRoadSurface);
    }

    // Roadside buildings & traffic signs (both ahead and behind ego for front & rear cameras + LiDAR).
    const std::vector<std::pair<std::string, Vec3f>> buildings = {
        {"building_fl_1", {28.0f, 15.0f, 0.0f}},
        {"building_fr_1", {34.0f, -15.0f, 0.0f}},
        {"building_fl_2", {72.0f, 16.0f, 0.0f}},
        {"building_fr_2", {78.0f, -16.0f, 0.0f}},
        {"building_rl_1", {-14.0f, 14.0f, 0.0f}},
        {"building_rr_1", {-16.0f, -14.0f, 0.0f}},
    };
    for (const auto& [bname, bpos] : buildings) {
        spawn_static(bname, BuiltinMeshId::kBuilding, BuiltinMaterialId::kConcrete,
                     SemanticClassId::kBuilding, Transform3f{bpos, Quatf::Identity()},
                     {8.0f, 6.0f, 7.5f}, CollisionLayer::kStaticWorld);
    }

    const std::vector<std::pair<std::string, Vec3f>> signs = {
        {"sign_fr_1", {18.0f, -8.5f, 0.0f}},
        {"sign_fl_1", {24.0f, 8.5f, 0.0f}},
        {"sign_rr_1", {-9.0f, -8.5f, 0.0f}},
    };
    for (const auto& [sname, spos] : signs) {
        spawn_static(sname, BuiltinMeshId::kTrafficSign, BuiltinMaterialId::kRetroreflectiveSign,
                     SemanticClassId::kTrafficSign, Transform3f{spos, Quatf::Identity()},
                     {0.4f, 0.4f, 1.5f}, CollisionLayer::kStaticWorld);
    }

    // Roadside parked reference sedan (off ego's lane at y = -5.2m) for visual & LiDAR contrast.
    spawn_static("parked_ref_sedan", BuiltinMeshId::kSedanVehicle, BuiltinMaterialId::kCarPaint,
                 SemanticClassId::kVehicle, Transform3f{{16.0f, -5.2f, 0.0f}, Quatf::Identity()},
                 {2.25f, 0.95f, 0.75f}, CollisionLayer::kStaticWorld);

    // Spawn Ego vehicle at ENU origin facing East (+X).
    EntitySpawnSpec ego_spec{};
    ego_spec.transform = TransformComponent{Transform3f::Identity(), {1.0f, 1.0f, 1.0f}};
    DynamicsComponent ego_dyn{};
    ego_dyn.velocity = {static_cast<float>(cfg.rig.ego.speed_mps), 0.0f, 0.0f};
    ego_dyn.mass_kg = 1600.0f;
    ego_dyn.is_static = false;
    ego_dyn.is_ego = true;
    ego_spec.dynamics = ego_dyn;
    ControllerComponent ego_ctrl{};
    ego_ctrl.controller_type = cfg.rig.ego.model.empty() ? "builtin/constant_velocity"
                                                         : cfg.rig.ego.model;
    ego_ctrl.gear = GearRequest::kDrive;
    ego_spec.controller = ego_ctrl;
    ego_spec.collision = CollisionComponent{
        {2.25f, 0.95f, 0.75f}, CollisionLayer::kVehicleBody, CollisionLayer::kAll,
        CollisionPolicy::kTwoWayResponse, true};
    ego_spec.mesh = MeshComponent{BuiltinMeshId::kSedanVehicle, 0, true};
    ego_spec.material = MaterialComponent{MaterialHandle{BuiltinMaterialId::kCarPaint, 1}};
    ego_spec.semantic = SemanticComponent{
        SemanticClassId::kVehicle, cfg.rig.ego.id.empty() ? "ego" : cfg.rig.ego.id, "ego"};
    uint64_t ego_req_id = ecs_world_.QueueSpawn(ego_spec);

    Stage08CommitReport rep =
        ecs_world_.CommitStructuralChanges(ExecutionPhase::k08_StructuralChanges, RationalTime(0, 1));

    for (const auto& sp : rep.spawned) {
        if (sp.request_id == ego_req_id) {
            ego_entity_ = sp.entity;
        } else {
            static_props_.push_back(sp.entity);
        }
    }

    // Register static props & ego solely in JoltPhysicsBackend (single collision & BVH raycast path).
    for (EntityId sid : static_props_) {
        RegisterEntityPhysicsProxy(sid, true);
    }
    RegisterEntityPhysicsProxy(ego_entity_, false);
    jolt_raycast_adapter_.Configure(jolt_physics_.get(), ego_entity_);
    if (jolt_physics_) {
        jolt_physics_->FlushPendingChanges();
    }

    // Create Ego Control Manager & Vehicle Dynamics Model (14-DOF / FMI2 / Bicycle / ConstVel).
    VehicleControlCapabilities vcaps{};
    ego_control_ = std::make_unique<VehicleControlManager>(batch, ego_entity_, vcaps, options_.wall_clock);

    const float init_speed = static_cast<float>(cfg.rig.ego.speed_mps);
    SimErrorCode ego_rc = InitializeEgoDynamics(cfg, Transform3f::Identity(), init_speed);
    if (ego_rc != SimErrorCode::kOk) {
        return ego_rc;
    }

    // Initialize GPU-independent async map collision streaming (active in both gs_sim_server & gs_sim_nogpu).
    InitializeCollisionStreaming(cfg, /*wait_initial=*/true);

    sampling_service_.SetActorRole(ego_entity_, "ego");
    for (EntityId sid : static_props_) {
        const auto* tf = ecs_world_.Transforms().Get(sid);
        sampling_service_.RecordPointState(
            sid, RationalTime(0, 1), tf ? tf->pose : Transform3f::Identity(),
            Vec3f{}, Vec3f{}, Vec3f{}, 0.0f, 0.0f, BuildDiscreteState(sid),
            BreakpointReason::kSpawn, true);
    }
    return SimErrorCode::kOk;
}

void SimEngineApp::SetupSensorsAndStreams(const EffectiveConfig& cfg, RunBatchId batch) {
    for (const auto& scfg : cfg.sensors.sensors) {
        auto [rate_p, rate_q] = ResolveRateFraction(scfg.frequency_num, scfg.frequency_den,
                                                    scfg.frequency_hz);
        if (rate_p <= 0) continue;

        StreamDescriptor sdesc{};
        sdesc.sensor_id = scfg.id;
        sdesc.mode = scfg.measurement;
        sdesc.calibration_version = 1;
        sdesc.schema_version = 1;

        app::IoStreamSpec io_spec{};
        io_spec.sensor_id = scfg.id;
        io_spec.rate_num = rate_p;
        io_spec.rate_den = rate_q;
        io_spec.phase = scfg.phase;

        switch (scfg.type) {
            case SensorType::kChassis: {
                sdesc.output_kind = StreamOutputKind::kChassis;
                sdesc.stream_name = scfg.id + "/chassis";
                sdesc.layout_desc = scfg.fields.empty() ? "all" : scfg.fields;
                chassis_stream_id_ = stream_registry_.RegisterStream(sdesc);
                chassis_sub_.mode = scfg.measurement;
                chassis_sub_.stream_id = chassis_stream_id_;
                io_spec.stream_id = chassis_stream_id_;
                io_spec.stream_name = sdesc.stream_name;
                io_bridge_.RegisterStream(io_spec);
                break;
            }
            case SensorType::kCamera: {
                CameraRuntime cam{};
                cam.cfg = scfg;
                cam.render_width = ScaleDimEven(scfg.width > 0 ? scfg.width : 320, options_.render_scale);
                cam.render_height = ScaleDimEven(scfg.height > 0 ? scfg.height : 180, options_.render_scale);
                cam.t_vehicle_cam = DefaultCameraMount(scfg);

                const float sx = static_cast<float>(cam.render_width) /
                                 static_cast<float>(std::max(1, scfg.width));
                const float sy = static_cast<float>(cam.render_height) /
                                 static_cast<float>(std::max(1, scfg.height));

                cam.intrinsics.width = cam.render_width;
                cam.intrinsics.height = cam.render_height;
                cam.intrinsics.cx = (static_cast<float>(cam.render_width) - 1.0f) * 0.5f;
                cam.intrinsics.cy = (static_cast<float>(cam.render_height) - 1.0f) * 0.5f;

                if (scfg.projection == CameraProjection::kFisheye ||
                    scfg.projection == CameraProjection::kKannalaBrandt) {
                    const float base_f = 325.0f;
                    cam.intrinsics.fx = base_f * sx;
                    cam.intrinsics.fy = base_f * sy;
                    cam.max_fov_rad = 190.0f * kPiF / 180.0f;
                    OpenCvFisheyeParams fp{};
                    fp.intrinsics = cam.intrinsics;
                    fp.k1 = -0.02f;
                    fp.k2 = 0.004f;
                    fp.max_fov_rad = cam.max_fov_rad;
                    auto fmodel = std::make_unique<OpenCvFisheyeCameraModel>(fp);
                    RayLutKey lkey = RayLutKey::FromOpenCvFisheye(*fmodel);
                    cam.ray_lut = ray_lut_cache_.GetOrBuild(lkey, *fmodel);
                    cam.model = std::move(fmodel);
                } else if (scfg.projection == CameraProjection::kBrownConrady) {
                    cam.intrinsics.fx = 960.0f * sx;
                    cam.intrinsics.fy = 960.0f * sy;
                    BrownConradyParams bp{};
                    bp.intrinsics = cam.intrinsics;
                    bp.k1 = -0.05f;
                    bp.k2 = 0.0f;
                    bp.p1 = 0.0f;
                    bp.p2 = 0.0f;
                    cam.brown_conrady_k = {bp.k1, bp.k2, bp.p1, bp.p2};
                    auto bmodel = std::make_unique<BrownConradyCameraModel>(bp);
                    RayLutKey lkey = RayLutKey::FromBrownConrady(*bmodel);
                    cam.ray_lut = ray_lut_cache_.GetOrBuild(lkey, *bmodel);
                    cam.model = std::move(bmodel);
                } else {
                    cam.intrinsics.fx = 960.0f * sx;
                    cam.intrinsics.fy = 960.0f * sy;
                    cam.brown_conrady_k = {0.0f, 0.0f, 0.0f, 0.0f};
                    auto pmodel = std::make_unique<PinholeCameraModel>(cam.intrinsics);
                    cam.model = std::move(pmodel);
                }

                auto layout_opt = MakePackedPixelLayout(scfg.pixel_format, cam.render_width,
                                                        cam.render_height);
                if (layout_opt.has_value()) {
                    cam.pixel_layout = *layout_opt;
                }

                sdesc.output_kind = StreamOutputKind::kColor;
                sdesc.stream_name = scfg.id + "/color";
                sdesc.layout_desc = std::string(PixelFormatToString(scfg.pixel_format)) + ":" +
                                    std::to_string(cam.render_width) + "x" +
                                    std::to_string(cam.render_height);
                cam.stream_id = stream_registry_.RegisterStream(sdesc);

                io_spec.stream_id = cam.stream_id;
                io_spec.stream_name = sdesc.stream_name;
                io_spec.is_camera = true;
                io_spec.width = cam.render_width;
                io_spec.height = cam.render_height;
                io_spec.pixel_format = scfg.pixel_format;
                io_bridge_.RegisterStream(io_spec);

                cameras_.emplace(scfg.id, std::move(cam));
                break;
            }
            case SensorType::kLidar: {
                LidarRuntime lr{};
                lr.cfg = scfg;
                LidarConfig lcfg{};
                lcfg.sensor_id = scfg.id;
                lcfg.wavelength_nm = 905.0f;
                lcfg.rotation_hz = static_cast<float>(scfg.rotation_hz > 0.0 ? scfg.rotation_hz : scfg.frequency_hz);
                lcfg.scan_period_s = lcfg.rotation_hz > 0.0f ? (1.0f / lcfg.rotation_hz) : 0.1f;
                lcfg.horizontal_fov_deg = static_cast<float>(scfg.horizontal_fov_deg);
                lcfg.mount_t_vehicle_sensor = Transform3f{{0.0f, 0.0f, 2.05f}, Quatf::Identity()};
                lcfg.firing_table = MakeUniformLidarFiringTable(
                    16, 180, -15.0f, 15.0f, lcfg.rotation_hz);
                lr.sensor = std::make_unique<LidarSensor>(lcfg);

                sdesc.output_kind = StreamOutputKind::kPointCloud;
                sdesc.stream_name = scfg.id + "/point_cloud";
                sdesc.layout_desc = scfg.output.empty() ? "full_scan" : scfg.output;
                lr.stream_id = stream_registry_.RegisterStream(sdesc);

                AcquisitionDeviceConfig acq{};
                acq.device_id = scfg.id;
                acq.kind = AcquisitionKind::kSpinningLidar;
                acq.rate_p = rate_p;
                acq.rate_q = rate_q;
                acq.phase = scfg.phase;
                acq.subsamples_per_window = 360;
                acq.span_value = scfg.horizontal_fov_deg;
                lifecycle_.Acquisitions().RegisterDevice(acq, batch, RationalTime(0, 1));

                io_spec.stream_id = lr.stream_id;
                io_spec.stream_name = sdesc.stream_name;
                io_spec.is_cross_step = true;
                io_bridge_.RegisterStream(io_spec);

                lidars_.emplace(scfg.id, std::move(lr));
                break;
            }
            case SensorType::kUltrasonic: {
                UssConfig ucfg{};
                ucfg.sensor_id = scfg.id;
                ucfg.mount_t_vehicle_sensor = Transform3f{{2.3f, 0.0f, 0.55f}, Quatf::Identity()};
                sdesc.output_kind = StreamOutputKind::kUltrasonic;
                sdesc.stream_name = scfg.id + "/uss";
                uint32_t sid = stream_registry_.RegisterStream(sdesc);
                io_spec.stream_id = sid;
                io_spec.stream_name = sdesc.stream_name;
                io_bridge_.RegisterStream(io_spec);
                uss_sensors_.emplace(scfg.id, std::make_pair(sid, std::make_unique<UssSensor>(ucfg)));
                break;
            }
            case SensorType::kRadar: {
                RadarConfig rcfg{};
                rcfg.sensor_id = scfg.id;
                rcfg.mount_t_vehicle_sensor = Transform3f{{2.3f, 0.0f, 0.6f}, Quatf::Identity()};
                sdesc.output_kind = StreamOutputKind::kRadar;
                sdesc.stream_name = scfg.id + "/radar";
                uint32_t sid = stream_registry_.RegisterStream(sdesc);
                io_spec.stream_id = sid;
                io_spec.stream_name = sdesc.stream_name;
                io_bridge_.RegisterStream(io_spec);
                radar_sensors_.emplace(scfg.id, std::make_pair(sid, std::make_unique<RadarSensor>(rcfg)));
                break;
            }
            case SensorType::kImu: {
                ImuConfig icfg{};
                icfg.sensor_id = scfg.id;
                icfg.mount_t_vehicle_sensor = Transform3f{{0.2f, 0.0f, 0.5f}, Quatf::Identity()};
                sdesc.output_kind = StreamOutputKind::kImu;
                sdesc.stream_name = scfg.id + "/imu";
                uint32_t sid = stream_registry_.RegisterStream(sdesc);
                io_spec.stream_id = sid;
                io_spec.stream_name = sdesc.stream_name;
                io_bridge_.RegisterStream(io_spec);
                imu_sensors_.emplace(scfg.id, std::make_pair(sid, std::make_unique<ImuSensor>(icfg)));
                break;
            }
            case SensorType::kGnss: {
                GnssConfig gcfg{};
                gcfg.sensor_id = scfg.id;
                sdesc.output_kind = StreamOutputKind::kGnss;
                sdesc.stream_name = scfg.id + "/gnss";
                uint32_t sid = stream_registry_.RegisterStream(sdesc);
                io_spec.stream_id = sid;
                io_spec.stream_name = sdesc.stream_name;
                io_bridge_.RegisterStream(io_spec);
                gnss_sensors_.emplace(scfg.id, std::make_pair(sid, std::make_unique<GnssSensor>(gcfg)));
                break;
            }
        }
    }

    if (options_.enable_ground_truth_stream) {
        gt_stream_id_ = GroundTruthExtractor::RegisterGroundTruthStream(
            stream_registry_, "ground_truth", StreamOutputKind::kGroundTruth, "bboxes_3d");
    }
}

void SimEngineApp::RegisterSchedulerTasks(const EffectiveConfig& cfg) {
    MasterScheduler& sched = lifecycle_.Scheduler();
    // Clear any prior periodic tasks (e.g. kept across Reset()) before re-registering cleanly.
    sched.ResetForNewBatch(RunBatch(), /*keep_periodic_tasks=*/false);

    // Ego dynamics periodic rate (e.g., 100 Hz).
    auto [ego_p, ego_q] = ResolveRateFraction(
        cfg.rig.ego.dynamics_rate_num, cfg.rig.ego.dynamics_rate_den,
        cfg.rig.ego.dynamics_hz > 0.0 ? cfg.rig.ego.dynamics_hz : 100.0);

    // Stage 01: Ego input filtering at dynamics boundaries.
    sched.RegisterPeriodic(
        ego_p, ego_q, RationalTime(0, 1), ExecutionPhase::k01_InputFiltering,
        /*stable_task_id=*/100,
        [this](const TaskContext& ctx) { ExecuteStage01InputFilter(ctx.logical_time); },
        PeriodicTaskCategory::kEgoDynamics, "ego_input_filter");

    // Stage 02: Ego motion integration at dynamics boundaries.
    sched.RegisterPeriodic(
        ego_p, ego_q, RationalTime(0, 1), ExecutionPhase::k02_MotionIntegration,
        /*stable_task_id=*/101,
        [this](const TaskContext& ctx) { ExecuteEgoStage02(ctx.logical_time); },
        PeriodicTaskCategory::kEgoDynamics, "ego_dynamics");

    // Stage 07: Ego control latching at dynamics boundaries.
    sched.RegisterPeriodic(
        ego_p, ego_q, RationalTime(0, 1), ExecutionPhase::k07_ControlLatching,
        /*stable_task_id=*/102,
        [this](const TaskContext& ctx) { ExecuteStage07ControlLatch(ctx.logical_time); },
        PeriodicTaskCategory::kEgoDynamics, "ego_control_latch");

    // Register periodic sensor tasks in deterministic order by sensor index.
    uint64_t sensor_task_id = 1000;
    for (const auto& scfg : cfg.sensors.sensors) {
        auto [rate_p, rate_q] = ResolveRateFraction(scfg.frequency_num, scfg.frequency_den,
                                                    scfg.frequency_hz);
        if (rate_p <= 0) continue;

        const std::string sid = scfg.id;
        const uint64_t tid = sensor_task_id++;

        switch (scfg.type) {
            case SensorType::kChassis: {
                const uint32_t stream_id = chassis_stream_id_;
                const SensorConfig sc_copy = scfg;
                sched.RegisterPeriodic(
                    rate_p, rate_q, scfg.phase, ExecutionPhase::k10_SensorTasks, tid,
                    [this, sc_copy, stream_id](const TaskContext& ctx) {
                        ExecuteChassisSensor(sc_copy, stream_id, ctx.logical_time, ctx.occurrence_seq);
                    },
                    PeriodicTaskCategory::kPeriodicSensor, "sensor:" + sid);
                break;
            }
            case SensorType::kCamera: {
                sched.RegisterPeriodic(
                    rate_p, rate_q, scfg.phase, ExecutionPhase::k10_SensorTasks, tid,
                    [this, sid](const TaskContext& ctx) {
                        auto it = cameras_.find(sid);
                        if (it != cameras_.end()) {
                            ExecuteCameraSensor(it->second, ctx.logical_time, ctx.occurrence_seq);
                        }
                    },
                    PeriodicTaskCategory::kPeriodicSensor, "sensor:" + sid);
                break;
            }
            case SensorType::kLidar: {
                // Register wake-up at scan completion rate so auto-tick RealTime/Fast hits exact completion.
                sched.RegisterPeriodic(
                    rate_p, rate_q, scfg.phase, ExecutionPhase::k10_SensorTasks, tid,
                    [this](const TaskContext& ctx) { AdvanceLidarAcquisitions(ctx.logical_time); },
                    PeriodicTaskCategory::kPeriodicSensor, "sensor:" + sid);
                break;
            }
            case SensorType::kUltrasonic: {
                const SensorConfig sc_copy = scfg;
                const uint32_t stream_id = uss_sensors_[sid].first;
                sched.RegisterPeriodic(
                    rate_p, rate_q, scfg.phase, ExecutionPhase::k10_SensorTasks, tid,
                    [this, sc_copy, stream_id](const TaskContext& ctx) {
                        ExecuteUssSensor(sc_copy, stream_id, ctx.logical_time, ctx.occurrence_seq);
                    },
                    PeriodicTaskCategory::kPeriodicSensor, "sensor:" + sid);
                break;
            }
            case SensorType::kRadar: {
                const SensorConfig sc_copy = scfg;
                const uint32_t stream_id = radar_sensors_[sid].first;
                sched.RegisterPeriodic(
                    rate_p, rate_q, scfg.phase, ExecutionPhase::k10_SensorTasks, tid,
                    [this, sc_copy, stream_id](const TaskContext& ctx) {
                        ExecuteRadarSensor(sc_copy, stream_id, ctx.logical_time, ctx.occurrence_seq);
                    },
                    PeriodicTaskCategory::kPeriodicSensor, "sensor:" + sid);
                break;
            }
            case SensorType::kImu: {
                const SensorConfig sc_copy = scfg;
                const uint32_t stream_id = imu_sensors_[sid].first;
                sched.RegisterPeriodic(
                    rate_p, rate_q, scfg.phase, ExecutionPhase::k10_SensorTasks, tid,
                    [this, sc_copy, stream_id](const TaskContext& ctx) {
                        ExecuteImuSensor(sc_copy, stream_id, ctx.logical_time, ctx.occurrence_seq);
                    },
                    PeriodicTaskCategory::kPeriodicSensor, "sensor:" + sid);
                break;
            }
            case SensorType::kGnss: {
                const SensorConfig sc_copy = scfg;
                const uint32_t stream_id = gnss_sensors_[sid].first;
                sched.RegisterPeriodic(
                    rate_p, rate_q, scfg.phase, ExecutionPhase::k10_SensorTasks, tid,
                    [this, sc_copy, stream_id](const TaskContext& ctx) {
                        ExecuteGnssSensor(sc_copy, stream_id, ctx.logical_time, ctx.occurrence_seq);
                    },
                    PeriodicTaskCategory::kPeriodicSensor, "sensor:" + sid);
                break;
            }
        }
    }

    if (options_.enable_ground_truth_stream && gt_stream_id_ != 0) {
        sched.RegisterPeriodic(
            30, 1, RationalTime(0, 1), ExecutionPhase::k10_SensorTasks, sensor_task_id++,
            [this](const TaskContext& ctx) { ExecuteGroundTruth(ctx.logical_time); },
            PeriodicTaskCategory::kPeriodicSensor, "sensor:ground_truth");
    }
}

SimErrorCode SimEngineApp::OnWarmup(const EffectiveConfig& cfg, RunBatchId /*batch*/) {
    if (active_backend_ != "vulkan") {
        vulkan_active_ = false;
        photoreal_active_ = false;
        return SimErrorCode::kOk;
    }

#ifdef GS_ENABLE_VULKAN
    const bool want_photoreal = (active_quality_ == "photoreal");
    if (!vulkan_renderer_) {
        vulkan_renderer_ = std::make_unique<VulkanRenderer>();
        VulkanContextConfig vk_cfg{};
        vk_cfg.app_name = "gs_sim_server";
        vk_cfg.require_hardware_rt = want_photoreal;
        vk_cfg.vram_profile = VramBudgetProfile::kRtx5070_10GB;
        vk_cfg.gpu_index = options_.gpu_index;
        vk_cfg.gpu_uuid = options_.gpu_uuid;
        VulkanInitResult init = vulkan_renderer_->Initialize(vk_cfg);
        if (!init.ok) {
            last_error_ = "Vulkan initialization failed: " + init.message;
            vulkan_renderer_.reset();
            return init.error_code != SimErrorCode::kOk ? init.error_code
                                                       : SimErrorCode::kHardwareCapabilityMissing;
        }
        WarmupManifest wm{};
        wm.warmup_perspective_pbr = true;
        wm.warmup_fisheye_compute = true;
        WarmupResult wr = vulkan_renderer_->Warmup(wm);
        if (!wr.ok) {
            last_error_ = "Vulkan warmup failed: " + wr.message;
            vulkan_renderer_->Shutdown();
            vulkan_renderer_.reset();
            return wr.error_code != SimErrorCode::kOk ? wr.error_code
                                                      : SimErrorCode::kHardwareCapabilityMissing;
        }
        metrics_.RecordSample("gpu.warmup_ms", wr.warmup_time_ms);

        // Register all builtin meshes once into GpuScene.
        for (uint32_t mid : {BuiltinMeshId::kRoadSegment, BuiltinMeshId::kSedanVehicle,
                             BuiltinMeshId::kPedestrian, BuiltinMeshId::kBuilding,
                             BuiltinMeshId::kTrafficSign, BuiltinMeshId::kCurb,
                             BuiltinMeshId::kGuardrail}) {
            if (const MeshAsset* asset = mesh_lib_.FindById(mid)) {
                vulkan_renderer_->RegisterMesh(*asset);
            }
        }
    } else {
        TemporalResetRequest treq{};
        treq.event = TemporalResetEvent::kSceneReset;
        vulkan_renderer_->TemporalHistory().HandleEvent(treq, &vulkan_renderer_->Scene().Views());
    }

    // Sync all builtin materials from MaterialDatabase.
    std::vector<MaterialHandle> all_mats = {
        {BuiltinMaterialId::kAsphalt, 1},
        {BuiltinMaterialId::kConcrete, 1},
        {BuiltinMaterialId::kCarPaint, 1},
        {BuiltinMaterialId::kAutomotiveGlass, 1},
        {BuiltinMaterialId::kRetroreflectiveSign, 1},
        {BuiltinMaterialId::kPedestrianRubber, 1},
        {BuiltinMaterialId::kVegetation, 1},
        {BuiltinMaterialId::kRoadMarkingPaint, 1},
    };
    vulkan_renderer_->SyncMaterialsFromDatabase(material_db_, all_mats,
                                                weather_system_.GlobalSurfaceState(), 1);

    // Configure crisp daylight lighting.
    SceneLightingUniforms light = vulkan_renderer_->Lighting().BaseLighting();
    light.sun_dir = Vec3f{-0.55f, -0.25f, 0.80f}.Normalized();
    light.sun_irradiance = 4.2f;
    vulkan_renderer_->Lighting().SetBaseLighting(light);

    // Populate SceneRaycastBackend with all static props + ego for LiDAR/USS/Radar.
    vulkan_renderer_->RaycastBackend().Clear();
    auto upsert_rt = [&](EntityId id) {
        const auto* tf = ecs_world_.Transforms().Get(id);
        const auto* mesh = ecs_world_.Meshes().Get(id);
        const auto* mat = ecs_world_.Materials().Get(id);
        const auto* sem = ecs_world_.Semantics().Get(id);
        if (!tf || !mesh) return;
        const MeshAsset* asset = mesh_lib_.FindById(mesh->mesh_id);
        if (!asset) return;
        uint32_t mask = (id == ego_entity_) ? 0x00000002u : 0xFFFFFFFDu;
        vulkan_renderer_->RaycastBackend().UpsertFromMeshAsset(
            id, *asset, tf->pose,
            mat ? mat->material : MaterialHandle{BuiltinMaterialId::kConcrete, 1},
            sem ? sem->semantic_class_id : 0u, false, mask);
    };
    for (EntityId sid : static_props_) {
        upsert_rt(sid);
    }
    upsert_rt(ego_entity_);

    photoreal_active_ = false;
    if (want_photoreal) {
        std::string pt_err;
        SimErrorCode pt_rc = InitializePhotorealRenderer(&pt_err);
        if (pt_rc != SimErrorCode::kOk) {
            last_error_ = pt_err.empty() ? "PhotorealVulkanRenderer initialization failed" : pt_err;
            return pt_rc;
        }
        photoreal_active_ = true;
    }

    vulkan_active_ = true;
    (void)cfg;
    return SimErrorCode::kOk;
#else
    (void)cfg;
    last_error_ = "Vulkan requested in no-GPU build";
    return SimErrorCode::kHardwareCapabilityMissing;
#endif
}

#ifdef GS_ENABLE_VULKAN
SimErrorCode SimEngineApp::InitializePhotorealRenderer(std::string* error_out) {
    if (!vulkan_renderer_) {
        if (error_out) *error_out = "VulkanRenderer must be initialized before PhotorealVulkanRenderer";
        return SimErrorCode::kInvalidState;
    }

    resolved_asset_library_dir_ = ResolveAssetLibraryDir(options_.asset_library_dir);

    auto t0 = std::chrono::steady_clock::now();
    if (!photoreal_renderer_) {
        photoreal_renderer_ = std::make_unique<PhotorealVulkanRenderer>();
        std::string init_err;
        if (!photoreal_renderer_->Initialize(&vulkan_renderer_->Context(),
                                             resolved_asset_library_dir_, "", &init_err)) {
            photoreal_renderer_.reset();
            if (error_out) {
                *error_out = "PhotorealVulkanRenderer initialization failed: " + init_err;
            }
            return SimErrorCode::kHardwareCapabilityMissing;
        }
    }

    PhotorealEnvPreset preset = PhotorealEnvPreset::kDaySunny;
    if (!ParsePhotorealEnvPreset(options_.env_preset, preset)) {
        if (error_out) *error_out = "Invalid photoreal env preset: " + options_.env_preset;
        return SimErrorCode::kInvalidArgument;
    }

    PhotorealEnvConfig env = PhotorealEnvConfig::FromPreset(preset, resolved_asset_library_dir_);
    if (options_.wetness_override >= 0.0f) {
        env.wetness = std::clamp(options_.wetness_override, 0.0f, 1.0f);
    }
    env.spp = std::clamp(options_.rt_spp, 1u, 64u);
    env.max_bounces = 3;
    env.enable_denoiser = true;
    env.enable_bloom = true;
    env.enable_ddgi = true;

    // Sync effective preset wetness back into weather_system_ so physics & ranging match camera visuals.
    {
        DynamicSurfaceState ws = weather_system_.GlobalSurfaceState();
        ws.wetness = env.wetness;
        weather_system_.SetGlobalSurfaceState(ws, Now());
        SyncEgoDynamicsSurfaceState();
    }

    std::string env_err;
    if (!photoreal_renderer_->SetEnvironment(env, &env_err)) {
        if (error_out) *error_out = "PhotorealVulkanRenderer::SetEnvironment failed: " + env_err;
        return SimErrorCode::kHardwareCapabilityMissing;
    }
    photoreal_renderer_->SetAutoGenerateVehicleLights(true);

    // Wire MapStreamingSceneBridge when an offline compiled map.json with tiles is loaded.
    photoreal_map_streaming_active_ = false;
    const bool use_map_streaming =
        effective_config_.engine.map_streaming_enabled &&
        !effective_config_.map_package.is_builtin &&
        !effective_config_.map_package.chunks.empty();

    if (use_map_streaming) {
        if (!map_streaming_bridge_) {
            map_streaming_bridge_ = std::make_unique<MapStreamingSceneBridge>(photoreal_renderer_.get());
        } else {
            map_streaming_bridge_->Reset();
            map_streaming_bridge_->AttachRenderer(photoreal_renderer_.get());
        }
        std::string base_dir = !effective_config_.run.source_file.empty()
                                   ? fs::path(effective_config_.run.source_file).parent_path().string()
                                   : effective_config_.map_package.root_directory;
        std::string stream_err;
        if (map_streaming_bridge_->LoadMapPackage(effective_config_.run.map_package,
                                                  base_dir,
                                                  effective_config_.run.expected_map_version,
                                                  &stream_err)) {
            photoreal_renderer_->SetProceduralRoadMarkings(false);
            // Pre-upload dynamic sedan BLAS so ECS NPCs can render alongside streamed map tiles.
            photoreal_npc_sedan_mesh_id_ = 1010u;
            MeshAsset sedan = MeshAssetLibrary::BuildDetailedSedanMesh(
                ToMaterialId(PhotorealMaterialSlot::kPaintRed));
            if (!sedan.visual_lods.empty()) {
                PhotorealMeshInput sm{};
                sm.mesh_id = photoreal_npc_sedan_mesh_id_;
                sm.geometry = std::move(sedan.visual_lods[0].geometry);
                photoreal_renderer_->UploadSceneMeshesAndInstances({std::move(sm)}, {});
            }
            const Vec3f ego_pos = ego_dynamics_ ? ego_dynamics_->State().pose_enu.translation : Vec3f{};
            const Vec3f ego_vel = ego_dynamics_ ? ego_dynamics_->State().velocity_enu : Vec3f{};
            auto rep = map_streaming_bridge_->UpdateForEgo(
                Vec3d{ego_pos.x, ego_pos.y, ego_pos.z}, ego_vel, ecs_world_.StateVersion(), 5.0f, {});
            if (rep.ok) {
                photoreal_map_streaming_active_ = true;
                photoreal_scene_uploaded_ = true;
                const auto& st = map_streaming_bridge_->Stats();
                metrics_.SetGauge("streaming.manifest_chunks", static_cast<double>(st.manifest_chunks));
                metrics_.SetGauge("streaming.loaded_chunks", static_cast<double>(st.loaded_chunks));
                metrics_.SetGauge("streaming.active_blas_meshes", static_cast<double>(st.active_blas_meshes));
            }
        }
    }

    if (!photoreal_scene_uploaded_) {
        photoreal_renderer_->SetProceduralRoadMarkings(true);
        if (!SetupPhotorealUrbanScene(error_out)) {
            return SimErrorCode::kHardwareCapabilityMissing;
        }
    }

    if (!gpu_ranging_pipeline_) {
        gpu_ranging_pipeline_ = std::make_unique<GpuRangingSensorPipeline>();
        std::string range_err;
        if (!gpu_ranging_pipeline_->Initialize(&vulkan_renderer_->Context(), "", &range_err)) {
            gpu_ranging_pipeline_.reset();
        }
    }
    if (gpu_ranging_pipeline_ && gpu_ranging_pipeline_->IsInitialized()) {
        gpu_ranging_pipeline_->UploadMaterialTables(
            &material_db_,
            weather_system_.GlobalSurfaceState(),
            MaterialIdNamespace::kPhotorealSlot);
    }

    photoreal_ddgi_initialized_ = false;
    photoreal_last_tlas_sync_time_.reset();
    photoreal_last_ddgi_sync_time_.reset();

    double init_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0).count();
    metrics_.RecordSample("gpu.photoreal.warmup_ms", init_ms);
    metrics_.SetGauge("gpu.photoreal.blas_builds",
                      static_cast<double>(photoreal_renderer_->BlasBuildCount()));
    metrics_.SetGauge("gpu.photoreal.tlas_builds",
                      static_cast<double>(photoreal_renderer_->TlasBuildCount()));
    return SimErrorCode::kOk;
}

bool SimEngineApp::SetupPhotorealUrbanScene(std::string* error_out) {
    if (!photoreal_renderer_ || !photoreal_renderer_->IsInitialized()) {
        if (error_out) *error_out = "PhotorealVulkanRenderer not initialized";
        return false;
    }

    std::vector<PhotorealMeshInput> meshes;
    photoreal_base_instances_.clear();
    photoreal_dynamic_vehicles_.clear();

    auto to_mesh_input = [](uint32_t mesh_id, MeshAsset asset) -> PhotorealMeshInput {
        PhotorealMeshInput in{};
        in.mesh_id = mesh_id;
        if (!asset.visual_lods.empty()) {
            in.geometry = std::move(asset.visual_lods[0].geometry);
        }
        return in;
    };

    // 1. Detailed 4-lane urban road segment (240 m long: x in [-20, +220] m, 14 m road, 4.5 m sidewalks).
    constexpr uint32_t kMeshRoad = 1001u;
    {
        MeshAsset road = MeshAssetLibrary::BuildDetailedUrbanRoadSegmentMesh(240.0f, 14.0f, 4.5f);
        if (!road.visual_lods.empty()) {
            // Keep exact kLaneMarking semantic class while letting photoreal_pt.comp's asphalt
            // shader (mat=1) render realistic weathered road markings + wet puddle reflections
            // without glowing emissive strips.
            for (auto& pm : road.visual_lods[0].geometry.primitive_mappings) {
                if (pm.semantic_class_id == SemanticClassId::kLaneMarking) {
                    pm.material_id = ToMaterialId(PhotorealMaterialSlot::kAsphalt);
                }
            }
        }
        meshes.push_back(to_mesh_input(kMeshRoad, std::move(road)));
        PhotorealInstanceInput inst{};
        inst.mesh_id = kMeshRoad;
        inst.instance_id = 100u;
        inst.transform = Transform3f{{100.0f, 0.0f, 0.0f}, Quatf::Identity()};
        inst.scale = {1.0f, 1.0f, 1.0f};
        inst.material_override = 0u;
        inst.semantic_override = 0u;
        photoreal_base_instances_.push_back(inst);
    }

    // 2. Sculpted Multi-Part Vehicles (car paint, tinted glass, interior, LED headlights/taillights,
    //    chrome rims, rubber tires — all per-triangle material/semantic IDs preserved!).
    constexpr uint32_t kMeshSedanRed = 1010u;
    constexpr uint32_t kMeshSuvBlue = 1011u;
    constexpr uint32_t kMeshSedanWhite = 1012u;
    constexpr uint32_t kMeshSedanSilver = 1013u;
    constexpr uint32_t kMeshSedanDark = 1014u;
    photoreal_npc_sedan_mesh_id_ = kMeshSedanRed;

    auto to_vehicle_mesh_input = [&](uint32_t mesh_id, MeshAsset asset) -> PhotorealMeshInput {
        if (!asset.visual_lods.empty()) {
            for (auto& pm : asset.visual_lods[0].geometry.primitive_mappings) {
                if (pm.material_id == ToMaterialId(PhotorealMaterialSlot::kSignReflective)) {
                    pm.material_id = ToMaterialId(PhotorealMaterialSlot::kChromeAlloy);
                }
            }
        }
        return to_mesh_input(mesh_id, std::move(asset));
    };

    meshes.push_back(to_vehicle_mesh_input(kMeshSedanRed, MeshAssetLibrary::BuildDetailedSedanMesh(3u)));
    meshes.push_back(to_vehicle_mesh_input(kMeshSuvBlue, MeshAssetLibrary::BuildDetailedSuvMesh(14u)));
    meshes.push_back(to_vehicle_mesh_input(kMeshSedanWhite, MeshAssetLibrary::BuildDetailedSedanMesh(15u)));
    meshes.push_back(to_vehicle_mesh_input(kMeshSedanSilver, MeshAssetLibrary::BuildDetailedSedanMesh(4u)));
    meshes.push_back(to_vehicle_mesh_input(kMeshSedanDark, MeshAssetLibrary::BuildDetailedSedanMesh(16u)));

    // Register urban vehicles into ECS + physics + raycast + GroundTruth so Camera, GPU LiDAR,
    // GPU Radar, Collision, and GroundTruth stay 100% consistent.
    const bool bind_urban_to_ecs = npcs_.empty();
    auto add_vehicle_instance = [&](const std::string& name, uint32_t mesh_id, uint32_t inst_id,
                                    const Vec3f& pos, float yaw_rad,
                                    const Vec4f& paint_tint, const Vec3f& velocity) {
        PhotorealInstanceInput inst{};
        inst.mesh_id = mesh_id;
        inst.instance_id = inst_id;
        inst.transform = Transform3f{pos, Quatf::FromEulerZYX(0.0f, 0.0f, yaw_rad)};
        inst.scale = {1.0f, 1.0f, 1.0f};
        inst.material_override = 0u;
        inst.semantic_override = 0u;
        inst.paint_tint_rgba = paint_tint;
        size_t idx = photoreal_base_instances_.size();
        photoreal_base_instances_.push_back(inst);

        if (velocity.LengthSq() > 1e-6f) {
            EntityId npc_ent{};
            if (bind_urban_to_ecs) {
                EntityId desired_id{8000u + inst_id, 1u};
                ActorSnapshot vis{};
                vis.entity = desired_id;
                vis.name = name;
                vis.mesh_id = BuiltinMeshId::kSedanVehicle;
                vis.material = {BuiltinMaterialId::kCarPaint, 1};
                vis.semantic_class_id = SemanticClassId::kVehicle;
                vis.pose = inst.transform;
                vis.velocity = velocity;
                vis.half_extents = {2.25f, 0.95f, 0.75f};
                vis.is_static = false;
                auto model = std::make_unique<ParametricMotionModel>(
                    desired_id, inst.transform, static_cast<double>(velocity.Length()),
                    RationalTime::FromRateHz(40));
                npc_ent = AddNpcActor(name, std::move(model), vis, /*enable_collision=*/true);
            }
            photoreal_dynamic_vehicles_.push_back({idx, npc_ent, name, inst.transform, velocity});
        } else if (bind_urban_to_ecs) {
            ActorSnapshot prop{};
            prop.name = name;
            prop.mesh_id = BuiltinMeshId::kSedanVehicle;
            prop.material = {BuiltinMaterialId::kCarPaint, 1};
            prop.semantic_class_id = SemanticClassId::kVehicle;
            prop.pose = inst.transform;
            prop.half_extents = {2.25f, 0.95f, 0.75f};
            prop.is_static = true;
            AddStaticProp(name, prop, /*enable_collision=*/true);
        }
    };

    // Leading NPC Red Metallic Sedan ahead in right lane (x=17.5, y=-1.75)
    add_vehicle_instance("urban_lead_sedan", kMeshSedanRed, 110u, {17.5f, -1.75f, 0.0f}, 0.0f,
                         {0.68f, 0.045f, 0.04f, 1.0f}, {9.5f, 0.0f, 0.0f});
    // Adjacent-lane Deep Blue Metallic SUV ahead-left (x=29.0, y=+1.75)
    add_vehicle_instance("urban_adj_suv", kMeshSuvBlue, 111u, {29.0f, 1.75f, 0.0f}, 0.0f,
                         {0.05f, 0.16f, 0.52f, 1.0f}, {10.5f, 0.0f, 0.0f});
    // Distant White Metallic Sedan ahead-right (x=48.0, y=-1.75)
    add_vehicle_instance("urban_distant_sedan", kMeshSedanWhite, 112u, {48.0f, -1.75f, 0.0f}, 0.0f,
                         {0.88f, 0.89f, 0.92f, 1.0f}, {10.5f, 0.0f, 0.0f});
    // Trailing Silver Metallic Sedan behind ego (x=-14.0, y=-1.75) for rear 190-deg fisheye!
    add_vehicle_instance("urban_trailing_sedan", kMeshSedanSilver, 113u, {-14.0f, -1.75f, 0.0f}, 0.0f,
                         {0.72f, 0.75f, 0.80f, 1.0f}, {10.2f, 0.0f, 0.0f});
    // Parked Dark Sedan along right curb (x=11.0, y=-5.4)
    add_vehicle_instance("urban_parked_sedan", kMeshSedanDark, 114u, {11.0f, -5.4f, 0.0f}, 0.0f,
                         {0.10f, 0.11f, 0.14f, 1.0f}, {0.0f, 0.0f, 0.0f});
    // Parked White SUV along left curb (x=37.0, y=+5.4)
    add_vehicle_instance("urban_parked_suv", kMeshSuvBlue, 115u, {37.0f, 5.4f, 0.0f}, 0.0f,
                         {0.86f, 0.88f, 0.90f, 1.0f}, {0.0f, 0.0f, 0.0f});

    // 3. 10 Varied Multi-Story Architectural Buildings flanking both sides of the street
    //    (y = +/-18..21 m, x = -12..+115 m, alternating even/odd instance_id for Bricks075A vs
    //    ph_plastered_wall, heights 13..25 m, 3..7 floors, recessed storefronts & 3D window bays).
    struct BuildingSpec {
        float x;
        float y;
        float width_x;
        float depth_y;
        float height_z;
        uint32_t floors;
        Vec4f tint;
    };
    const std::array<BuildingSpec, 10> building_specs = {{
        // Left side (+Y): instance IDs 200..204 (alternating brick & plaster)
        {-10.0f,  18.5f, 16.0f, 13.0f, 14.5f, 4u, {0.92f, 0.78f, 0.68f, 0.25f}},
        { 14.0f,  19.0f, 20.0f, 14.0f, 21.0f, 6u, {0.94f, 0.90f, 0.82f, 0.25f}},
        { 42.0f,  18.5f, 22.0f, 13.0f, 17.5f, 5u, {0.82f, 0.85f, 0.90f, 0.25f}},
        { 74.0f,  20.0f, 24.0f, 15.0f, 25.0f, 7u, {0.90f, 0.84f, 0.74f, 0.25f}},
        {108.0f,  19.5f, 22.0f, 14.0f, 16.0f, 4u, {0.80f, 0.82f, 0.86f, 0.25f}},
        // Right side (-Y): instance IDs 205..209 (alternating plaster & brick)
        {-12.0f, -18.5f, 18.0f, 13.0f, 13.0f, 3u, {0.93f, 0.88f, 0.80f, 0.25f}},
        { 16.0f, -19.0f, 20.0f, 14.0f, 18.5f, 5u, {0.90f, 0.72f, 0.62f, 0.25f}},
        { 46.0f, -19.5f, 22.0f, 14.0f, 24.0f, 7u, {0.84f, 0.87f, 0.91f, 0.25f}},
        { 78.0f, -18.5f, 22.0f, 13.0f, 15.5f, 4u, {0.94f, 0.86f, 0.72f, 0.25f}},
        {112.0f, -20.5f, 24.0f, 15.0f, 22.0f, 6u, {0.88f, 0.88f, 0.85f, 0.25f}},
    }};
    for (size_t i = 0; i < building_specs.size(); ++i) {
        const auto& b = building_specs[i];
        const uint32_t mesh_id = 1020u + static_cast<uint32_t>(i);
        meshes.push_back(to_mesh_input(
            mesh_id,
            MeshAssetLibrary::BuildDetailedBuildingMesh(
                b.width_x, b.depth_y, b.height_z,
                ToMaterialId(PhotorealMaterialSlot::kBuildingWall), b.floors)));

        PhotorealInstanceInput inst{};
        inst.mesh_id = mesh_id;
        inst.instance_id = 200u + static_cast<uint32_t>(i);
        inst.transform = Transform3f{{b.x, b.y, 0.0f}, Quatf::Identity()};
        inst.scale = {1.0f, 1.0f, 1.0f};
        inst.material_override = 0u;
        inst.semantic_override = 0u;
        inst.paint_tint_rgba = b.tint;
        photoreal_base_instances_.push_back(inst);
    }

    // 4. 10 Sculpted Multi-Lobe Street Trees along both sidewalks (y = +/-9.2 m, x = -8,12,26,44,64).
    const std::array<float, 5> tree_heights = {5.8f, 6.8f, 7.6f, 8.4f, 6.2f};
    for (uint32_t v = 0; v < 5u; ++v) {
        const uint32_t mesh_id = 1040u + v;
        meshes.push_back(to_mesh_input(
            mesh_id, MeshAssetLibrary::BuildDetailedTreeMesh(tree_heights[v], v + 1u)));
    }
    const std::array<float, 5> tree_xs = {-8.0f, 12.0f, 26.0f, 44.0f, 64.0f};
    uint32_t tree_inst_id = 300u;
    for (size_t xi = 0; xi < tree_xs.size(); ++xi) {
        for (int side = 0; side < 2; ++side) {
            const float y = (side == 0) ? -9.2f : 9.2f;
            const uint32_t variant = static_cast<uint32_t>((xi + static_cast<size_t>(side) * 2u) % 5u);
            const float yaw = static_cast<float>((xi * 73u + static_cast<size_t>(side) * 137u) % 360u) *
                              (kPiF / 180.0f);
            PhotorealInstanceInput inst{};
            inst.mesh_id = 1040u + variant;
            inst.instance_id = tree_inst_id++;
            inst.transform = Transform3f{{tree_xs[xi], y, 0.16f}, Quatf::FromEulerZYX(0.0f, 0.0f, yaw)};
            inst.scale = {1.0f, 1.0f, 1.0f};
            inst.material_override = 0u;
            inst.semantic_override = 0u;
            photoreal_base_instances_.push_back(inst);
        }
    }

    // 5. Traffic Light Gantry at x = 30.0 m, y = -7.6 m spanning over right-hand driving lanes:
    //    Pre-upload all 4 live signal-phase BLAS variants (Green / Red / Yellow / Off) and bind
    //    initial phase dynamically from RoadNetwork::Signals() (no hardcoded green_on = true!).
    meshes.push_back(to_mesh_input(
        kTrafficGantryMeshGreen, BuildTrafficGantryVariant(7.5f, SignalPhase::kGreen)));
    meshes.push_back(to_mesh_input(
        kTrafficGantryMeshRed, BuildTrafficGantryVariant(7.5f, SignalPhase::kRed)));
    meshes.push_back(to_mesh_input(
        kTrafficGantryMeshYellow, BuildTrafficGantryVariant(7.5f, SignalPhase::kYellow)));
    meshes.push_back(to_mesh_input(
        kTrafficGantryMeshOff, BuildTrafficGantryVariant(7.5f, SignalPhase::kOff)));
    {
        SyncTrafficSignalPhase(Now());
        PhotorealInstanceInput inst{};
        inst.mesh_id = ActiveTrafficSignalMeshId();
        inst.instance_id = 400u;
        inst.transform = Transform3f{{30.0f, -7.6f, 0.16f}, Quatf::Identity()};
        inst.scale = {1.0f, 1.0f, 1.0f};
        inst.material_override = 0u;
        inst.semantic_override = 0u;
        photoreal_gantry_instance_index_ = photoreal_base_instances_.size();
        photoreal_base_instances_.push_back(inst);
    }

    // 6. Real Poly Haven CC0 3D glTF Street Furniture Props (if present in asset_library).
    auto try_load_gltf = [&](uint32_t mesh_id,
                             const std::string& rel_path,
                             uint32_t mat_id,
                             uint32_t sem_id) -> bool {
        fs::path full_path = fs::path(resolved_asset_library_dir_) / rel_path;
        std::error_code ec;
        if (!fs::is_regular_file(full_path, ec)) {
            return false;
        }
        std::string load_err;
        auto opt_asset = LoadGltfOrGlbMesh(full_path.string(), AssetCategory::kGeneric, true, &load_err);
        if (!opt_asset.has_value() || opt_asset->visual_lods.empty()) {
            return false;
        }
        MeshGeometry geom = std::move(opt_asset->visual_lods[0].geometry);
        for (auto& pm : geom.primitive_mappings) {
            pm.material_id = mat_id;
            pm.semantic_class_id = sem_id;
        }
        PhotorealMeshInput mesh_in{};
        mesh_in.mesh_id = mesh_id;
        mesh_in.geometry = std::move(geom);
        mesh_in.materials = std::move(opt_asset->materials);
        meshes.push_back(std::move(mesh_in));
        return true;
    };

    constexpr uint32_t kMeshStreetLamp = 1060u;
    if (try_load_gltf(kMeshStreetLamp,
                      "models/street_furniture/street_lamp_01/r1/street_lamp_01.gltf",
                      ToMaterialId(PhotorealMaterialSlot::kMetalDark),
                      SemanticClassId::kTrafficSign)) {
        const std::array<float, 4> lamp_xs = {-4.0f, 18.0f, 40.0f, 62.0f};
        uint32_t lamp_inst = 500u;
        for (float lx : lamp_xs) {
            for (int side = 0; side < 2; ++side) {
                const float ly = (side == 0) ? -7.4f : 7.4f;
                const float yaw = (side == 0) ? 0.0f : kPiF;
                PhotorealInstanceInput inst{};
                inst.mesh_id = kMeshStreetLamp;
                inst.instance_id = lamp_inst++;
                inst.transform = Transform3f{{lx, ly, 0.16f}, Quatf::FromEulerZYX(0.0f, 0.0f, yaw)};
                inst.scale = {1.0f, 1.0f, 1.0f};
                inst.material_override = 0u;
                inst.semantic_override = 0u;
                photoreal_base_instances_.push_back(inst);
            }
        }
    }

    constexpr uint32_t kMeshBarrier = 1061u;
    if (try_load_gltf(kMeshBarrier,
                      "models/street_furniture/concrete_road_barrier_02/r1/concrete_road_barrier_02.gltf",
                      ToMaterialId(PhotorealMaterialSlot::kConcrete),
                      SemanticClassId::kGuardrail)) {
        PhotorealInstanceInput inst{};
        inst.mesh_id = kMeshBarrier;
        inst.instance_id = 520u;
        inst.transform = Transform3f{{22.0f, -7.3f, 0.16f}, Quatf::Identity()};
        inst.scale = {1.0f, 1.0f, 1.0f};
        inst.material_override = 0u;
        inst.semantic_override = 0u;
        photoreal_base_instances_.push_back(inst);
    }

    constexpr uint32_t kMeshHydrant = 1062u;
    if (try_load_gltf(kMeshHydrant,
                      "models/street_furniture/fire_hydrant/r1/fire_hydrant.gltf",
                      ToMaterialId(PhotorealMaterialSlot::kPaintSilver),
                      SemanticClassId::kTrafficSign)) {
        PhotorealInstanceInput inst{};
        inst.mesh_id = kMeshHydrant;
        inst.instance_id = 530u;
        inst.transform = Transform3f{{14.0f, -8.0f, 0.16f}, Quatf::Identity()};
        inst.scale = {1.0f, 1.0f, 1.0f};
        inst.material_override = 0u;
        inst.semantic_override = 0u;
        photoreal_base_instances_.push_back(inst);
    }

    if (!photoreal_renderer_->UploadSceneMeshesAndInstances(meshes, photoreal_base_instances_, error_out)) {
        return false;
    }
    photoreal_instance_velocities_.assign(photoreal_base_instances_.size(), Vec3f{});
    photoreal_instance_angular_velocities_.assign(photoreal_base_instances_.size(), Vec3f{});
    photoreal_scene_uploaded_ = true;
    return true;
}

void SimEngineApp::SyncPhotorealAnalyticLights(const SampledActorState& ego_snap) {
    if (!photoreal_renderer_ || !photoreal_renderer_->IsInitialized()) {
        return;
    }

    const bool is_night_or_dusk =
        (options_.env_preset == "night" || options_.env_preset == "sunset" ||
         weather_system_.CurrentPreset() == WeatherPreset::kNight);
    const uint32_t ego_lights_mask = ego_snap.discrete_state.lighting_mask;
    const bool headlights_on = is_night_or_dusk || ((ego_lights_mask & 0x03u) != 0u);
    const bool brake_lights_on = ((ego_lights_mask & 0x10u) != 0u);

    std::vector<PhotorealAnalyticLight> lights;
    if (headlights_on) {
        const Vec3f fwd = ego_snap.pose.TransformDirection({1.0f, 0.0f, 0.0f}).Normalized();
        const Vec3f beam_dir = (fwd + Vec3f{0.0f, 0.0f, -0.08f}).Normalized();
        for (float side_y : {-0.72f, 0.72f}) {
            PhotorealAnalyticLight hl{};
            hl.position = ego_snap.pose.TransformPoint({2.20f, side_y, 0.74f});
            hl.direction = beam_dir;
            hl.type = AnalyticLightType::kHeadlight;
            hl.color = {1.0f, 0.96f, 0.88f};
            hl.intensity = is_night_or_dusk ? 38.0f : 18.0f;
            hl.range_m = 75.0f;
            hl.inner_cone_rad = 0.24f;
            hl.outer_cone_rad = 0.56f;
            hl.source_radius_m = 0.14f;
            lights.push_back(hl);
        }
    }
    if (brake_lights_on) {
        const Vec3f rear = ego_snap.pose.TransformDirection({-1.0f, 0.0f, 0.0f}).Normalized();
        for (float side_y : {-0.72f, 0.72f}) {
            PhotorealAnalyticLight tl{};
            tl.position = ego_snap.pose.TransformPoint({-2.20f, side_y, 0.82f});
            tl.direction = rear;
            tl.type = AnalyticLightType::kTaillight;
            tl.color = {1.0f, 0.08f, 0.05f};
            tl.intensity = 10.0f;
            tl.range_m = 22.0f;
            tl.inner_cone_rad = 0.55f;
            tl.outer_cone_rad = 1.05f;
            tl.source_radius_m = 0.12f;
            lights.push_back(tl);
        }
    }
    if (is_night_or_dusk) {
        // Warm overhead streetlamps along the urban corridor for ReSTIR DI night lighting.
        const std::array<float, 4> lamp_xs = {-4.0f, 18.0f, 40.0f, 62.0f};
        for (float lx : lamp_xs) {
            for (float ly : {-6.2f, 6.2f}) {
                PhotorealAnalyticLight sl{};
                sl.position = {lx, ly, 6.4f};
                sl.direction = {0.0f, 0.0f, -1.0f};
                sl.type = AnalyticLightType::kStreetlight;
                sl.color = {1.0f, 0.74f, 0.38f};
                sl.intensity = 28.0f;
                sl.range_m = 28.0f;
                sl.inner_cone_rad = 0.60f;
                sl.outer_cone_rad = 1.15f;
                sl.source_radius_m = 0.22f;
                lights.push_back(sl);
            }
        }
    }

    if (!lights.empty()) {
        photoreal_renderer_->SetAnalyticLights(lights);
    } else {
        photoreal_renderer_->ClearAnalyticLights();
    }
}

bool SimEngineApp::UpdatePhotorealDynamicInstances(RationalTime t,
                                                   std::string* error_out,
                                                   bool defer_gpu_build) {
    if (!photoreal_renderer_ || !photoreal_scene_uploaded_) {
        return false;
    }

    // Share one per-tick sampled actor pose table across NpcLodManager, BuildSnapshotAt, and RT TLAS sync.
    EnsureTickPoseCache(t);
    const SampledActorState ego_snap = GetCachedActorState(ego_entity_, t);
    SyncTrafficSignalPhase(t);
    SyncPhotorealAnalyticLights(ego_snap);

    if (photoreal_map_streaming_active_ && map_streaming_bridge_) {
        std::vector<PhotorealInstanceInput> dyn_instances;
        std::vector<Vec3f> dyn_vels;
        std::vector<Vec3f> dyn_ang_vels;
        uint32_t npc_inst_id = 600u;
        for (const auto& [nid, npc] : npcs_) {
            (void)npc;
            SampledActorState ns = GetCachedActorState(nid, t);
            if (!ns.IsAvailable()) continue;
            PhotorealInstanceInput inst{};
            inst.mesh_id = photoreal_npc_sedan_mesh_id_;
            inst.instance_id = npc_inst_id++;
            inst.transform = ns.pose;
            inst.scale = {1.0f, 1.0f, 1.0f};
            inst.material_override = 0u;
            inst.semantic_override = 0u;
            inst.paint_tint_rgba = {0.76f, 0.12f, 0.08f, 1.0f};
            inst.linear_velocity_mps = ns.velocity;
            inst.angular_velocity_rps = ns.angular_velocity;
            dyn_instances.push_back(inst);
            dyn_vels.push_back(ns.velocity);
            dyn_ang_vels.push_back(ns.angular_velocity);
        }
        auto rep = map_streaming_bridge_->UpdateForEgo(
            Vec3d{ego_snap.pose.translation.x, ego_snap.pose.translation.y, ego_snap.pose.translation.z},
            ego_snap.velocity, ecs_world_.StateVersion(), 5.0f, dyn_instances);
        if (!rep.ok) {
            if (error_out) *error_out = rep.error;
            return false;
        }
        const size_t chunk_count = map_streaming_bridge_->ActiveChunkInstances().size();
        photoreal_instance_velocities_.assign(chunk_count, Vec3f{});
        photoreal_instance_angular_velocities_.assign(chunk_count, Vec3f{});
        photoreal_instance_velocities_.insert(
            photoreal_instance_velocities_.end(), dyn_vels.begin(), dyn_vels.end());
        photoreal_instance_angular_velocities_.insert(
            photoreal_instance_angular_velocities_.end(), dyn_ang_vels.begin(), dyn_ang_vels.end());

        const auto& st = map_streaming_bridge_->Stats();
        metrics_.SetGauge("streaming.loaded_chunks", static_cast<double>(st.loaded_chunks));
        metrics_.SetGauge("streaming.evicted_chunks", static_cast<double>(st.evicted_chunks));
        return true;
    }

    const float sim_s = static_cast<float>(t.ToSecondsDouble());
    std::vector<PhotorealInstanceInput> frame_instances = photoreal_base_instances_;
    photoreal_instance_velocities_.assign(frame_instances.size(), Vec3f{});
    photoreal_instance_angular_velocities_.assign(frame_instances.size(), Vec3f{});

    // Sync live dynamic traffic light gantry BLAS (Red / Yellow / Green / Off) every tick.
    if (photoreal_gantry_instance_index_ < frame_instances.size()) {
        frame_instances[photoreal_gantry_instance_index_].mesh_id = ActiveTrafficSignalMeshId();
    }

    // Advance ECS-aligned urban traffic vehicles smoothly with simulation time + dynamic velocities.
    std::set<EntityId> urban_bound_npcs;
    for (const auto& dv : photoreal_dynamic_vehicles_) {
        if (dv.instance_index >= frame_instances.size()) continue;
        if (dv.entity.IsValid()) {
            urban_bound_npcs.insert(dv.entity);
            SampledActorState ns = GetCachedActorState(dv.entity, t);
            if (ns.IsAvailable()) {
                frame_instances[dv.instance_index].transform = ns.pose;
                frame_instances[dv.instance_index].linear_velocity_mps = ns.velocity;
                frame_instances[dv.instance_index].angular_velocity_rps = ns.angular_velocity;
                photoreal_instance_velocities_[dv.instance_index] = ns.velocity;
                photoreal_instance_angular_velocities_[dv.instance_index] = ns.angular_velocity;
                continue;
            }
        }
        Transform3f pose = dv.initial_pose;
        pose.translation.x += dv.velocity.x * sim_s;
        pose.translation.y += dv.velocity.y * sim_s;
        pose.translation.z += dv.velocity.z * sim_s;
        frame_instances[dv.instance_index].transform = pose;
        frame_instances[dv.instance_index].linear_velocity_mps = dv.velocity;
        frame_instances[dv.instance_index].angular_velocity_rps = Vec3f{};
        photoreal_instance_velocities_[dv.instance_index] = dv.velocity;
        photoreal_instance_angular_velocities_[dv.instance_index] = Vec3f{};
    }

    // Also include any dynamic scenario NPCs registered via AddNpcActor() at their exact sampled pose!
    uint32_t npc_inst_id = 600u;
    for (const auto& [nid, npc] : npcs_) {
        (void)npc;
        if (urban_bound_npcs.count(nid) > 0) continue;
        SampledActorState ns = GetCachedActorState(nid, t);
        if (!ns.IsAvailable()) continue;
        PhotorealInstanceInput inst{};
        inst.mesh_id = photoreal_npc_sedan_mesh_id_;
        inst.instance_id = npc_inst_id++;
        inst.transform = ns.pose;
        inst.scale = {1.0f, 1.0f, 1.0f};
        inst.material_override = 0u;
        inst.semantic_override = 0u;
        inst.paint_tint_rgba = {0.76f, 0.12f, 0.08f, 1.0f};
        inst.linear_velocity_mps = ns.velocity;
        inst.angular_velocity_rps = ns.angular_velocity;
        frame_instances.push_back(inst);
        photoreal_instance_velocities_.push_back(ns.velocity);
        photoreal_instance_angular_velocities_.push_back(ns.angular_velocity);
    }

    return photoreal_renderer_->UpdateInstances(frame_instances, error_out, defer_gpu_build);
}

PhotorealCameraView SimEngineApp::BuildPhotorealCameraView(const CameraRuntime& cam,
                                                           const Transform3f& t_world_cam,
                                                           const SampledActorState& ego_snap,
                                                           RationalTime t) const {
    const bool is_fisheye = (cam.cfg.projection == CameraProjection::kFisheye ||
                             cam.cfg.projection == CameraProjection::kKannalaBrandt);
    PhotorealCameraView pview{};
    pview.camera_id = cam.cfg.id;
    pview.projection_kind = is_fisheye ? CameraProjectionKind::kFisheye
                                       : CameraProjectionKind::kPerspective;
    pview.width = cam.render_width;
    pview.height = cam.render_height;
    pview.intrinsics = cam.intrinsics;
    pview.brown_conrady_k = cam.brown_conrady_k;
    pview.ray_lut = cam.ray_lut;
    pview.t_world_cam = t_world_cam;
    pview.prev_t_world_cam = cam.has_prev_pose ? cam.prev_t_world_cam : t_world_cam;
    pview.has_prev_pose = cam.has_prev_pose;
    pview.enable_svgf = true;
    pview.enable_sharc = true;
    pview.output_format = cam.cfg.pixel_format;
    pview.color_matrix = ColorMatrix::kBT709;
    pview.color_range = ColorRange::kFull;
    pview.frame_index = static_cast<uint32_t>(cam.frame_seq);
    pview.readback_hdr = false;
    pview.readback_raw_hdr = false;
    pview.readback_depth = false;
    pview.readback_normals = false;
    pview.readback_ids = false;
    pview.use_pooled_color_buffer = true;
    pview.enable_external_memory_export = options_.enable_external_memory_export;
    pview.skip_host_readback = options_.skip_camera_host_readback &&
                               options_.enable_external_memory_export &&
                               options_.dump_frames_dir.empty();
    pview.sim_timestamp_ns = static_cast<uint64_t>(std::max<int64_t>(0, t.ToNanosecondsFloor()));
    pview.has_ego_pos = true;
    pview.ego_pos_world = ego_snap.pose.translation;

    // Wire ShutterConfig cleanly with consistent seconds units (no 1000x per-row vs frame mismatch).
    // Values < 5 ms in row_readout_time_s are per-row readout times (multiplied by render_height);
    // values >= 5 ms are treated as explicit total frame readout duration for backward compatibility.
    const bool rs_en = cam.cfg.enable_rolling_shutter || cam.cfg.camera.enable_rolling_shutter;
    const double raw_rs = cam.cfg.row_readout_time_s > 0.0 ? cam.cfg.row_readout_time_s
                                                           : cam.cfg.camera.row_readout_time_s;
    const bool ae_en = cam.cfg.enable_auto_exposure || cam.cfg.camera.enable_auto_exposure;
    const double ev = (cam.cfg.exposure_ev != 0.0) ? cam.cfg.exposure_ev
                                                   : cam.cfg.camera.exposure_ev;
    const double frame_dur_s =
        (cam.cfg.frequency_hz > 1e-3) ? (1.0 / cam.cfg.frequency_hz) : (1.0 / 30.0);

    double total_readout_s = 0.0;
    double per_row_readout_s = 0.0;
    if (rs_en && raw_rs > 0.0 && cam.render_height > 0u) {
        if (raw_rs >= 5e-3) {
            total_readout_s = std::clamp(raw_rs, 0.0, 1.0);
            per_row_readout_s = total_readout_s / static_cast<double>(cam.render_height);
        } else {
            per_row_readout_s = raw_rs;
            total_readout_s = std::clamp(raw_rs * static_cast<double>(cam.render_height), 0.0, 1.0);
        }
    }

    const bool mb_en = options_.enable_motion_blur || (options_.exposure_time_s > 0.0f);
    const double exposure_s = mb_en
                                  ? std::clamp(static_cast<double>(
                                                   options_.exposure_time_s > 0.0f
                                                       ? options_.exposure_time_s
                                                       : static_cast<float>(0.5 * frame_dur_s)),
                                               0.0, 1.0)
                                  : 0.0;

    pview.shutter.enable_rolling_shutter = rs_en;
    pview.shutter.row_readout_time_s = static_cast<float>(per_row_readout_s);
    pview.shutter.frame_readout_time_s = static_cast<float>(total_readout_s);
    pview.shutter.enable_motion_blur = mb_en;
    pview.shutter.exposure_time_s = static_cast<float>(exposure_s);
    pview.shutter.frame_duration_s = static_cast<float>(frame_dur_s);
    pview.shutter.enable_auto_exposure = ae_en;

    const double shutter_window_s = (rs_en ? total_readout_s : 0.0) + (mb_en ? exposure_s : 0.0);
    if (shutter_window_s > 1e-7) {
        const RationalTime t_shutter_end =
            t + RationalTime::FromNanoseconds(
                    static_cast<int64_t>(std::llround(shutter_window_s * 1e9)));
        auto ego_end = SampleActorAt(ego_entity_, t_shutter_end);
        if (ego_end.IsAvailable()) {
            pview.shutter.t_world_cam_end = ego_end.pose * cam.t_vehicle_cam;
        } else {
            // Non-analytic models return kWaitingForFutureState past last commit; extrapolate
            // linearly over the active shutter/exposure window (t_shutter_end - t).
            const float dt = static_cast<float>((t_shutter_end - t).ToSecondsDouble());
            Transform3f ego_extrap = ego_snap.pose;
            ego_extrap.translation = ego_snap.pose.translation + ego_snap.velocity * dt;
            const float omega_mag = ego_snap.angular_velocity.Length();
            if (omega_mag > 1e-6f && dt > 0.0f) {
                const Vec3f axis = ego_snap.angular_velocity / omega_mag;
                const float half_ang = 0.5f * omega_mag * dt;
                const float s = std::sin(half_ang);
                const Quatf dq{axis.x * s, axis.y * s, axis.z * s, std::cos(half_ang)};
                ego_extrap.rotation = (dq * ego_snap.pose.rotation).Normalized();
            }
            pview.shutter.t_world_cam_end = ego_extrap * cam.t_vehicle_cam;
        }
    } else {
        pview.shutter.t_world_cam_end = t_world_cam;
    }
    if (ev != 0.0) {
        pview.shutter.ae_target_luma =
            std::clamp(0.22f * std::pow(2.0f, static_cast<float>(ev)), 0.02f, 0.90f);
    }
    return pview;
}

std::optional<PhotorealCameraView> SimEngineApp::InspectPhotorealCameraView(
    const std::string& camera_id, RationalTime t) const {
    auto it = cameras_.find(camera_id);
    if (it == cameras_.end()) {
        return std::nullopt;
    }
    const SampledActorState ego_snap = SampleActorAt(ego_entity_, t);
    const Transform3f t_world_cam = ego_snap.pose * it->second.t_vehicle_cam;
    return BuildPhotorealCameraView(it->second, t_world_cam, ego_snap, t);
}

void SimEngineApp::FinalizePhotorealCameraOutput(CameraRuntime& cam,
                                                 const SensorSampleHeader& hdr,
                                                 uint64_t occ_seq,
                                                 RationalTime t,
                                                 const Transform3f& t_world_cam,
                                                 bool render_ok,
                                                 PhotorealRenderOutput& pout,
                                                 double extra_ddgi_ms) {
    DeliveredSensorRecord rec{};
    rec.header = hdr;
    rec.sensor_type = SensorType::kCamera;
    rec.output_kind = StreamOutputKind::kColor;
    rec.sensor_id = cam.cfg.id;
    rec.width = cam.render_width;
    rec.height = cam.render_height;
    rec.pixel_format = cam.cfg.pixel_format;

    if (render_ok && pout.ok) {
        cam.prev_t_world_cam = t_world_cam;
        cam.has_prev_pose = true;
        rec.width = pout.width;
        rec.height = pout.height;
        rec.rendered_by_vulkan = true;
        rec.exported_opaque_fd = pout.exported_packed_fd;
        rec.exported_size_bytes = pout.color_layout.total_bytes;
        rec.exported_stride_bytes = pout.color_layout.row_strides[0];

        const uint8_t* color_ptr = pout.ColorData();
        const size_t color_bytes = pout.ColorSize();

        // Avoid unconditional full-frame CPU pixel scans (~680M px/s @ Config C):
        // perform exact scan only when --dump-frames or enable_qa_pixel_stats is opted in;
        // otherwise compute an O(1) 64-sample sparse probe for sanity telemetry.
        const size_t total_px = static_cast<size_t>(pout.width) * pout.height;
        const bool full_qa_scan = options_.enable_qa_pixel_stats || !options_.dump_frames_dir.empty();
        uint32_t non_black = 0;
        if (total_px > 0u && color_ptr != nullptr && color_bytes > 0u) {
            if (full_qa_scan) {
                if (cam.cfg.pixel_format == PixelFormat::kRGB24 &&
                    color_bytes >= total_px * 3u) {
                    const uint8_t* p = color_ptr;
                    for (size_t i = 0; i < total_px; ++i) {
                        if (static_cast<uint32_t>(p[i * 3 + 0]) + p[i * 3 + 1] + p[i * 3 + 2] > 15u) {
                            ++non_black;
                        }
                    }
                } else if (cam.cfg.pixel_format == PixelFormat::kRGBA32 &&
                           color_bytes >= total_px * 4u) {
                    const uint8_t* p = color_ptr;
                    for (size_t i = 0; i < total_px; ++i) {
                        if (static_cast<uint32_t>(p[i * 4 + 0]) + p[i * 4 + 1] + p[i * 4 + 2] > 15u) {
                            ++non_black;
                        }
                    }
                } else if (color_bytes >= total_px) {
                    const uint8_t* y_plane = color_ptr;
                    for (size_t i = 0; i < total_px; ++i) {
                        if (y_plane[i] > 16u) {
                            ++non_black;
                        }
                    }
                }
            } else {
                constexpr size_t kSparseSamples = 64u;
                const size_t step = std::max<size_t>(1u, total_px / kSparseSamples);
                size_t sampled = 0;
                size_t hits = 0;
                if (cam.cfg.pixel_format == PixelFormat::kRGB24 &&
                    color_bytes >= total_px * 3u) {
                    const uint8_t* p = color_ptr;
                    for (size_t i = 0; i < total_px && sampled < kSparseSamples; i += step, ++sampled) {
                        if (static_cast<uint32_t>(p[i * 3 + 0]) + p[i * 3 + 1] + p[i * 3 + 2] > 15u) {
                            ++hits;
                        }
                    }
                } else if (cam.cfg.pixel_format == PixelFormat::kRGBA32 &&
                           color_bytes >= total_px * 4u) {
                    const uint8_t* p = color_ptr;
                    for (size_t i = 0; i < total_px && sampled < kSparseSamples; i += step, ++sampled) {
                        if (static_cast<uint32_t>(p[i * 4 + 0]) + p[i * 4 + 1] + p[i * 4 + 2] > 15u) {
                            ++hits;
                        }
                    }
                } else if (color_bytes >= total_px) {
                    const uint8_t* y_plane = color_ptr;
                    for (size_t i = 0; i < total_px && sampled < kSparseSamples; i += step, ++sampled) {
                        if (y_plane[i] > 16u) {
                            ++hits;
                        }
                    }
                }
                if (sampled > 0u) {
                    non_black = static_cast<uint32_t>(
                        std::min<size_t>(total_px, (hits * total_px) / sampled));
                }
            }
        }
        rec.non_black_pixels = non_black;

        RecordPhotorealMetrics(pout, extra_ddgi_ms);

        if (!options_.dump_frames_dir.empty() && color_ptr != nullptr && color_bytes > 0u) {
            std::error_code ec;
            fs::create_directories(options_.dump_frames_dir, ec);
            fs::path out_path = fs::path(options_.dump_frames_dir) /
                                (cam.cfg.id + "_seq" + std::to_string(occ_seq) + ".ppm");
            std::string ppm_err;
            bool dumped = false;
            if (cam.cfg.pixel_format == PixelFormat::kRGB24) {
                const std::vector<uint8_t>& rgb_vec =
                    pout.pooled_encoded_color ? *pout.pooled_encoded_color : pout.encoded_color;
                dumped = PhotorealVulkanRenderer::SaveRgb24AsPpm(
                    out_path.string(), pout.width, pout.height, rgb_vec, &ppm_err);
            } else {
                std::vector<uint8_t> rgb24;
                if (DecodePhotorealOutputToRgb24(pout, rgb24)) {
                    dumped = PhotorealVulkanRenderer::SaveRgb24AsPpm(
                        out_path.string(), pout.width, pout.height, rgb24, &ppm_err);
                } else if (!pout.hdr_color.empty()) {
                    auto rgb_layout = MakePackedPixelLayout(
                        PixelFormat::kRGB24, pout.width, pout.height);
                    IspParams isp{};
                    if (rgb_layout.has_value() &&
                        ConvertHdrRgbaToPixelBuffer(pout.hdr_color, pout.width, pout.height,
                                                    *rgb_layout, isp, rgb24)) {
                        dumped = PhotorealVulkanRenderer::SaveRgb24AsPpm(
                            out_path.string(), pout.width, pout.height, rgb24, &ppm_err);
                    }
                }
            }
            if (dumped) {
                rec.dumped_ppm_path = out_path.string();
                dumped_frame_paths_.push_back(out_path.string());
            }
        }
        if (pout.pooled_encoded_color) {
            rec.payload = SharedPayloadBuffer(std::move(pout.pooled_encoded_color));
        } else {
            rec.payload = std::move(pout.encoded_color);
        }
    } else {
        // NEVER emit a fake synthetic payload with header.valid = true when Vulkan is active!
        rec.header.valid = false;
        rec.rendered_by_vulkan = false;
        rec.payload.clear();
        metrics_.IncrementCounter("sensors.camera.render_failures");
        metrics_.IncrementCounter("sensors." + cam.cfg.id + ".render_failures");
        fault_controller_.RecordRealFrameDrop(cam.cfg.id, t);
    }

    const size_t lease_bytes =
        !rec.payload.empty() ? rec.payload.size() : static_cast<size_t>(rec.exported_size_bytes);
    io_bridge_.PublishSamplePayload(cam.cfg.id, lease_bytes, &rec.header.lease);
    ++cam.frame_seq;

    RecordDeliveredSample(std::move(rec));
    metrics_.IncrementCounter("sensors.camera.samples");
    metrics_.IncrementCounter("sensors." + cam.cfg.id + ".samples");
}

void SimEngineApp::FlushPhotorealCameraBatch(RationalTime t) {
    if (pending_photoreal_camera_batch_.empty()) {
        pending_photoreal_batch_time_.reset();
        return;
    }

    auto batch = std::move(pending_photoreal_camera_batch_);
    pending_photoreal_camera_batch_.clear();
    pending_photoreal_batch_time_.reset();

    auto snapshot = BuildSnapshotAt(t, /*requires_gpu_completion=*/vulkan_active_);
    struct GpuSnapGuard {
        WorldSnapshotPool& pool;
        uint64_t snap_id = 0;
        bool active = false;
        ~GpuSnapGuard() {
            if (active && snap_id != 0) pool.MarkGpuComplete(snap_id);
        }
    } snap_guard{snapshot_pool_, snapshot ? snapshot->SnapshotId() : 0u,
                 vulkan_active_ && snapshot != nullptr};

    const SampledActorState ego_snap = GetCachedActorState(ego_entity_, t);

    if (!snapshot || !photoreal_renderer_) {
        if (!snapshot) {
            metrics_.IncrementCounter("sensors.camera.snapshot_pool_exhausted", batch.size());
        }
        for (const auto& task : batch) {
            auto it = cameras_.find(task.camera_id);
            if (it == cameras_.end()) continue;
            PhotorealRenderOutput empty_out{};
            FinalizePhotorealCameraOutput(
                it->second, task.header, task.occ_seq, t,
                ego_snap.pose * it->second.t_vehicle_cam, false, empty_out, 0.0);
        }
        return;
    }

    if (!photoreal_last_tlas_sync_time_.has_value() || *photoreal_last_tlas_sync_time_ != t) {
        std::string sync_err;
        // Defer TLAS build so RenderCameraSuite/RenderCamera fuses [TLAS + DDGI + SHaRC + Cameras]
        // into ONE single VkCommandBuffer and vkQueueSubmit (eliminates 2 CPU<->GPU sync bubbles/step!).
        UpdatePhotorealDynamicInstances(t, &sync_err, /*defer_gpu_build=*/true);
        photoreal_last_tlas_sync_time_ = t;
    }

    std::vector<const PendingPhotorealCameraTask*> matched_tasks;
    std::vector<CameraRuntime*> cams;
    std::vector<Transform3f> cam_poses;
    std::vector<PhotorealCameraView> views;
    matched_tasks.reserve(batch.size());
    cams.reserve(batch.size());
    cam_poses.reserve(batch.size());
    views.reserve(batch.size());

    for (const auto& task : batch) {
        auto it = cameras_.find(task.camera_id);
        if (it == cameras_.end()) continue;
        Transform3f t_wc = ego_snap.pose * it->second.t_vehicle_cam;
        matched_tasks.push_back(&task);
        cams.push_back(&it->second);
        cam_poses.push_back(t_wc);
        views.push_back(BuildPhotorealCameraView(it->second, t_wc, ego_snap, t));
    }

    if (views.empty()) {
        photoreal_renderer_->FlushPendingTlasBuild();
        return;
    }

    std::vector<PhotorealRenderOutput> outputs(views.size());
    bool suite_ok = false;
    std::string pt_err;
    if (views.size() > 1u) {
        MultiCamOverlapStats overlap_stats{};
        suite_ok = photoreal_renderer_->RenderCameraSuite(views, outputs, &overlap_stats, &pt_err);
        if (suite_ok) {
            metrics_.IncrementCounter("gpu.photoreal.suite_batches");
            metrics_.RecordSample("gpu.photoreal.sharc_saved_ratio",
                                  overlap_stats.secondary_rays_saved_ratio);
        }
    } else {
        suite_ok = photoreal_renderer_->RenderCamera(views[0], outputs[0], &pt_err);
    }
    if (suite_ok) {
        photoreal_ddgi_initialized_ = true;
        photoreal_last_ddgi_ego_pos_ = ego_snap.pose.translation;
        photoreal_last_ddgi_sync_time_ = t;
    }

    for (size_t i = 0; i < cams.size(); ++i) {
        const bool ok_i = suite_ok && i < outputs.size() && outputs[i].ok;
        PhotorealRenderOutput dummy{};
        PhotorealRenderOutput& out_ref = (i < outputs.size()) ? outputs[i] : dummy;
        FinalizePhotorealCameraOutput(*cams[i], matched_tasks[i]->header, matched_tasks[i]->occ_seq,
                                      t, cam_poses[i], ok_i, out_ref, 0.0);
    }
}

void SimEngineApp::RecordPhotorealMetrics(const PhotorealRenderOutput& out, double extra_ddgi_ms) {
    auto stages = out.stage_gpu_ms;
    double total_ms = out.total_gpu_ms;
    if (extra_ddgi_ms > 0.0 && stages[static_cast<size_t>(GpuTimingStage::k07_DdgiIndirect)] <= 0.0) {
        stages[static_cast<size_t>(GpuTimingStage::k07_DdgiIndirect)] = extra_ddgi_ms;
        total_ms += extra_ddgi_ms;
    }

    for (size_t i = 0; i < static_cast<size_t>(GpuTimingStage::kCount); ++i) {
        std::string name = std::string("gpu.stage.") +
                           GpuTimingStageToString(static_cast<GpuTimingStage>(i)) + "_ms";
        metrics_.RecordSample(name, stages[i]);
    }
    metrics_.RecordSample("gpu.frame_group_total_ms", total_ms);
    metrics_.IncrementCounter("gpu.frames_rendered", 1);
    metrics_.IncrementCounter("gpu.photoreal.frames_rendered", 1);

    if (photoreal_renderer_) {
        metrics_.SetGauge("gpu.photoreal.ddgi_updates",
                          static_cast<double>(photoreal_renderer_->DdgiUpdateCount()));
        metrics_.SetGauge("gpu.photoreal.blas_builds",
                          static_cast<double>(photoreal_renderer_->BlasBuildCount()));
        metrics_.SetGauge("gpu.photoreal.tlas_builds",
                          static_cast<double>(photoreal_renderer_->TlasBuildCount()));
        metrics_.SetGauge("gpu.photoreal.tlas_updates",
                          static_cast<double>(photoreal_renderer_->TlasUpdateCount()));
        metrics_.SetGauge("gpu.photoreal.queue_submits",
                          static_cast<double>(photoreal_renderer_->TotalQueueSubmitCount()));
        metrics_.SetGauge("gpu.photoreal.host_pool_hits",
                          static_cast<double>(photoreal_renderer_->HostColorPoolHits()));
        metrics_.SetGauge("gpu.photoreal.host_pool_misses",
                          static_cast<double>(photoreal_renderer_->HostColorPoolMisses()));
    }
    if (vulkan_renderer_) {
        VramStats vram = vulkan_renderer_->Context().VramTracker().Snapshot();
        metrics_.SetGauge("gpu.vram.total_current_bytes",
                          static_cast<double>(vram.total_current_bytes));
        metrics_.SetGauge("gpu.vram.total_peak_bytes",
                          static_cast<double>(vram.total_peak_bytes));
        for (size_t i = 0; i < static_cast<size_t>(VramCategory::kCount); ++i) {
            std::string gname = std::string("gpu.vram.") +
                                VramCategoryToString(static_cast<VramCategory>(i)) + "_bytes";
            metrics_.SetGauge(gname, static_cast<double>(vram.categories[i].current_bytes));
        }
    }
}
#endif

SimErrorCode SimEngineApp::OnResetInitialState(RunBatchId batch) {
    ego_last_commit_time_ = RationalTime(0, 1);
    total_ego_commits_ = 0;
    current_step_ego_commits_ = 0;
    current_step_lidar_completed_ = false;
    next_step_request_id_ = 1;

    current_step_samples_.clear();
    ClearRetainedBuffers();
    replay_log_.Clear();
    replay_log_.run_batch = batch;
    traffic_manager_.ClearExternalObstacles();
    InvalidateTickPoseCache();
    pending_segments_.clear();
    active_segments_.clear();
    pending_commit_time_.reset();
    last_interval_collisions_.clear();
    imu_prev_state_.clear();
    last_gpu_radar_frames_.clear();
    snapshot_pool_.RetireAllForReset();
    sampling_service_.Reset(batch);

    // Reset sole Jolt physics backend & re-register all alive entities cleanly.
    if (jolt_physics_) {
        jolt_physics_->Reset();
    }
    ConfigurePhysicsLayerPolicies();

    // Reset ego control & ego dynamics back to clean initial t=0 state.
    if (ego_control_) {
        ego_control_->Reset(batch, ego_entity_);
    }
    if (ego_entity_.IsValid()) {
        SimErrorCode ego_rc =
            InitializeEgoDynamics(effective_config_, initial_ego_pose_, initial_ego_speed_mps_);
        if (ego_rc != SimErrorCode::kOk) {
            return ego_rc;
        }
        sampling_service_.SetActorRole(ego_entity_, "ego");
    }

    for (EntityId sid : static_props_) {
        RegisterEntityPhysicsProxy(sid, true);
        const auto* tf = ecs_world_.Transforms().Get(sid);
        sampling_service_.RecordPointState(
            sid, RationalTime(0, 1), tf ? tf->pose : Transform3f::Identity(),
            Vec3f{}, Vec3f{}, Vec3f{}, 0.0f, 0.0f, BuildDiscreteState(sid),
            BreakpointReason::kSpawn, true);
    }
    if (ego_entity_.IsValid()) {
        RegisterEntityPhysicsProxy(ego_entity_, false);
    }
    jolt_raycast_adapter_.Configure(jolt_physics_.get(), ego_entity_);

#ifdef GS_ENABLE_VULKAN
    pending_photoreal_batch_time_.reset();
    pending_photoreal_camera_batch_.clear();
    photoreal_last_tlas_sync_time_.reset();
    photoreal_last_ddgi_sync_time_.reset();
    photoreal_ddgi_initialized_ = false;
    if (photoreal_renderer_) {
        photoreal_renderer_->ResetTemporalHistory();
        photoreal_renderer_->ResetSharcCache();
    }
#endif

    for (auto& [id, lr] : lidars_) {
        lr.last_acq_time = RationalTime(0, 1);
        lr.last_gpu_scan.reset();
        if (lr.sensor) lr.sensor->ResetAccumulator();
    }
    for (auto& [id, cam] : cameras_) {
        cam.frame_seq = 0;
        cam.has_prev_pose = false;
        cam.prev_t_world_cam = Transform3f::Identity();
    }

    // Record clean t=0 initial ego state into StateSamplingService.
    if (ego_dynamics_) {
        const auto& st = ego_dynamics_->State();
        sampling_service_.RecordPointState(
            ego_entity_, RationalTime(0, 1), st.pose_enu, st.velocity_enu,
            st.acceleration_enu, st.angular_velocity_radps,
            st.steering_wheel_angle_rad, st.cumulative_wheel_angle_rad,
            BuildDiscreteState(ego_entity_), BreakpointReason::kSpawn, true);
    }

    // Reset & re-schedule all scene NPCs (e.g. XOSC / photoreal urban traffic) at t=0.
    for (auto& [nid, npc] : npcs_) {
        npc.visual.pose = npc.initial_pose;
        npc.visual.velocity = npc.initial_velocity;
        npc.visual.acceleration = Vec3f{};
        npc.visual.angular_velocity = Vec3f{};
        ReanchorNpcModelAt(npc, RationalTime(0, 1), npc.initial_pose, npc.initial_velocity, Vec3f{});
        RefreshEcsFromNpc(npc);
        SyncRaycastPose(nid, npc.initial_pose);
        if (npc.collision_enabled && effective_config_.engine.collision_enabled) {
            CollisionProxy proxy{};
            proxy.entity = nid;
            proxy.part_id = 0;
            proxy.shape_type = ShapeType::kObb;
            proxy.half_extents = npc.visual.half_extents;
            proxy.local_transform =
                Transform3f{{0.0f, 0.0f, npc.visual.half_extents.z}, Quatf::Identity()};
            proxy.collision_layer = npc.visual.semantic_class_id == SemanticClassId::kPedestrian
                                        ? CollisionLayer::kPedestrian
                                        : CollisionLayer::kVehicleBody;
            proxy.collision_mask = CollisionLayer::kAll;
            proxy.material = npc.visual.material;
            proxy.SetStatic(npc.visual.is_static);
            proxy.SetMass(npc.visual.is_static
                              ? 0.0f
                              : (npc.visual.semantic_class_id == SemanticClassId::kPedestrian
                                     ? 75.0f
                                     : 1500.0f));
            if (jolt_physics_) jolt_physics_->RegisterProxy(proxy, npc.initial_pose);
        } else {
            RegisterRaycastOnlyProxy(
                nid, npc.initial_pose, npc.visual.half_extents, npc.visual.material, npc.visual.is_static);
        }

        DiscreteActorState ds{};
        ds.alive = true;
        ds.mesh_id = npc.visual.mesh_id;
        ds.material = npc.visual.material;
        ds.semantic_class_id = npc.visual.semantic_class_id;
        ds.half_extents = npc.visual.half_extents;
        ds.name = npc.name;
        ds.is_ego = false;
        ds.is_static = npc.visual.is_static;
        sampling_service_.SetActorRole(nid, "npc");
        sampling_service_.RecordPointState(
            nid, RationalTime(0, 1), npc.initial_pose, npc.initial_velocity, Vec3f{}, Vec3f{},
            0.0f, 0.0f, ds, BreakpointReason::kSpawn, true);

        npc.scheduled_time.reset();
        ScheduleNpcNextUpdate(npc);
    }

    if (jolt_physics_) {
        jolt_physics_->FlushPendingChanges();
    }
    InitializeCollisionStreaming(effective_config_, /*wait_initial=*/true);
    SyncTrafficSignalPhase(RationalTime(0, 1));
    InvalidateTickPoseCache();

    return SimErrorCode::kOk;
}

void SimEngineApp::OnStopBatch(RunBatchId /*batch*/, const std::string& /*reason*/) {
    pending_segments_.clear();
    active_segments_.clear();
    pending_commit_time_.reset();
#ifdef GS_ENABLE_VULKAN
    pending_photoreal_batch_time_.reset();
    pending_photoreal_camera_batch_.clear();
#endif
}

std::string SimEngineApp::OnSerializeWorldState(RunBatchId batch) {
    nlohmann::json legacy;
    legacy["schema_version"] = 1;
    legacy["ego_last_commit_num"] = ego_last_commit_time_.num;
    legacy["ego_last_commit_den"] = ego_last_commit_time_.den;
    legacy["total_ego_commits"] = total_ego_commits_;
    legacy["next_step_request_id"] = next_step_request_id_;

    if (ego_dynamics_) {
        const auto& st = ego_dynamics_->State();
        legacy["ego"] = {
            {"pos", {st.pose_enu.translation.x, st.pose_enu.translation.y, st.pose_enu.translation.z}},
            {"rot", {st.pose_enu.rotation.x, st.pose_enu.rotation.y, st.pose_enu.rotation.z, st.pose_enu.rotation.w}},
            {"vel", {st.velocity_enu.x, st.velocity_enu.y, st.velocity_enu.z}},
            {"accel", {st.acceleration_enu.x, st.acceleration_enu.y, st.acceleration_enu.z}},
            {"ang_vel", {st.angular_velocity_radps.x, st.angular_velocity_radps.y, st.angular_velocity_radps.z}},
            {"speed_mps", st.speed_mps},
            {"steer_rad", st.steering_wheel_angle_rad},
            {"wheel_angle_rad", st.cumulative_wheel_angle_rad},
            {"odometer_m", st.odometer_m},
            {"gear", static_cast<uint8_t>(st.actual_gear)},
            {"parking_brake", st.parking_brake_engaged},
            {"lighting_mask", st.actual_lighting_mask},
        };
    }

    const DynamicSurfaceState& ws = weather_system_.GlobalSurfaceState();
    legacy["weather"] = {
        {"preset", static_cast<uint8_t>(weather_system_.CurrentPreset())},
        {"wetness", ws.wetness},
        {"water_film_mm", ws.water_film_thickness_mm},
        {"contaminants", ws.contaminants},
        {"snow_mm", ws.snow_accumulation_mm},
        {"temperature_c", ws.temperature_c},
        {"icing", ws.icing},
        {"fog_extinction", ws.fog_extinction_inv_m},
        {"rain_rate_mmph", ws.rain_rate_mmph},
    };

    nlohmann::json npcs_j = nlohmann::json::array();
    for (const auto& [nid, npc] : npcs_) {
        npcs_j.push_back({
            {"entity_id", nid.id},
            {"entity_gen", nid.generation},
            {"name", npc.name},
            {"pos", {npc.visual.pose.translation.x, npc.visual.pose.translation.y, npc.visual.pose.translation.z}},
            {"rot", {npc.visual.pose.rotation.x, npc.visual.pose.rotation.y, npc.visual.pose.rotation.z, npc.visual.pose.rotation.w}},
            {"vel", {npc.visual.velocity.x, npc.visual.velocity.y, npc.visual.velocity.z}},
            {"ang_vel", {npc.visual.angular_velocity.x, npc.visual.angular_velocity.y, npc.visual.angular_velocity.z}},
        });
    }
    legacy["npcs"] = std::move(npcs_j);

    nlohmann::json lidars_j = nlohmann::json::object();
    for (const auto& [sid, lr] : lidars_) {
        lidars_j[sid] = {{"last_num", lr.last_acq_time.num}, {"last_den", lr.last_acq_time.den}};
    }
    legacy["lidars"] = std::move(lidars_j);

    nlohmann::json cams_j = nlohmann::json::object();
    for (const auto& [cid, cam] : cameras_) {
        cams_j[cid] = cam.frame_seq;
    }
    legacy["cameras"] = std::move(cams_j);

    WorldCheckpoint wcp{};
    wcp.run_batch = batch;
    wcp.sim_time = Now();
    wcp.weather_surface = ws;
    wcp.legacy_fields = std::move(legacy);
    if (auto* fw = dynamic_cast<CalibratedFourWheelModel*>(ego_dynamics_.get())) {
        wcp.ego_four_wheel = fw->ExportCheckpointState();
    } else if (auto* fmu = dynamic_cast<Fmi2VehicleDynamicsModel*>(ego_dynamics_.get())) {
        wcp.ego_fmi2 = fmu->ExportCheckpointState();
    }
    if (ego_control_) {
        wcp.ego_control = ego_control_->ExportCheckpointState();
    }
    wcp.scenario_executor = scenario_executor_.ExportCheckpointState();
    wcp.npc_lod = npc_lod_manager_.ExportCheckpointState();
    if (traffic_manager_.ActorCount() > 0) {
        wcp.traffic_manager = traffic_manager_.ExportCheckpointState();
    }
    return wcp.ToJson();
}

SimErrorCode SimEngineApp::OnDeserializeWorldState(RunBatchId batch, const std::string& blob) {
    if (blob.empty()) {
        return SimErrorCode::kOk;
    }
    nlohmann::json parsed_root;
    try {
        parsed_root = nlohmann::json::parse(blob);
    } catch (...) {
        last_error_ = "Malformed world_state_blob JSON during RestoreCheckpoint";
        return SimErrorCode::kInvalidArgument;
    }

    std::optional<WorldCheckpoint> wcp;
    if (parsed_root.is_object() && parsed_root.value("schema_version", 1u) >= 2u) {
        std::string cp_err;
        wcp = WorldCheckpoint::FromJsonObject(parsed_root, &cp_err);
        if (!wcp.has_value()) {
            last_error_ = "Invalid WorldCheckpoint blob: " + cp_err;
            return SimErrorCode::kInvalidArgument;
        }
    }
    const nlohmann::json& j =
        (wcp.has_value() && wcp->legacy_fields.is_object()) ? wcp->legacy_fields : parsed_root;

    ego_last_commit_time_ = RationalTime(
        j.value("ego_last_commit_num", int64_t{0}),
        std::max<int64_t>(1, j.value("ego_last_commit_den", int64_t{1})));
    total_ego_commits_ = j.value("total_ego_commits", uint64_t{0});
    next_step_request_id_ = j.value("next_step_request_id", uint64_t{1});

    current_step_samples_.clear();
    pending_segments_.clear();
    active_segments_.clear();
    pending_commit_time_.reset();
    last_interval_collisions_.clear();
    imu_prev_state_.clear();
    last_gpu_radar_frames_.clear();
    snapshot_pool_.RetireAllForReset();
    sampling_service_.Reset(batch);
    InvalidateTickPoseCache();

    if (j.contains("weather") && j["weather"].is_object()) {
        const auto& wj = j["weather"];
        weather_system_.ApplyPreset(
            static_cast<WeatherPreset>(wj.value("preset", uint8_t{0})), Now());
        DynamicSurfaceState ws{};
        ws.wetness = wj.value("wetness", 0.0f);
        ws.water_film_thickness_mm = wj.value("water_film_mm", 0.0f);
        ws.contaminants = wj.value("contaminants", 0.0f);
        ws.snow_accumulation_mm = wj.value("snow_mm", 0.0f);
        ws.temperature_c = wj.value("temperature_c", 20.0f);
        ws.icing = wj.value("icing", false);
        ws.fog_extinction_inv_m = wj.value("fog_extinction", 0.0f);
        ws.rain_rate_mmph = wj.value("rain_rate_mmph", 0.0f);
        weather_system_.SetGlobalSurfaceState(ws, Now());
    }

    if (ego_control_) {
        if (wcp.has_value() && wcp->ego_control.has_value()) {
            ego_control_->ImportCheckpointState(*wcp->ego_control, batch);
        } else {
            ego_control_->Reset(batch, ego_entity_);
        }
    }

    if (wcp.has_value() && wcp->scenario_executor.has_value()) {
        scenario_executor_.ImportCheckpointState(*wcp->scenario_executor);
    }
    if (wcp.has_value() && wcp->npc_lod.has_value()) {
        npc_lod_manager_.ImportCheckpointState(*wcp->npc_lod);
    }
    if (wcp.has_value() && wcp->traffic_manager.has_value()) {
        traffic_manager_.ImportCheckpointState(*wcp->traffic_manager);
    }

    if (ego_dynamics_) {
        bool restored_full_dynamics = false;
        if (wcp.has_value() && wcp->ego_four_wheel.has_value()) {
            if (auto* fw = dynamic_cast<CalibratedFourWheelModel*>(ego_dynamics_.get())) {
                fw->ImportCheckpointState(*wcp->ego_four_wheel);
                restored_full_dynamics = true;
            }
        } else if (wcp.has_value() && wcp->ego_fmi2.has_value()) {
            if (auto* fmu = dynamic_cast<Fmi2VehicleDynamicsModel*>(ego_dynamics_.get())) {
                fmu->ImportCheckpointState(*wcp->ego_fmi2);
                restored_full_dynamics = true;
            }
        }
        if (!restored_full_dynamics && j.contains("ego") && j["ego"].is_object()) {
            const auto& ej = j["ego"];
            Transform3f pose = Transform3f::Identity();
            if (ej.contains("pos") && ej["pos"].size() == 3) {
                pose.translation = {ej["pos"][0].get<float>(), ej["pos"][1].get<float>(), ej["pos"][2].get<float>()};
            }
            if (ej.contains("rot") && ej["rot"].size() == 4) {
                pose.rotation = Quatf{ej["rot"][0].get<float>(), ej["rot"][1].get<float>(),
                                      ej["rot"][2].get<float>(), ej["rot"][3].get<float>()}.Normalized();
            }
            Vec3f vel{};
            if (ej.contains("vel") && ej["vel"].size() == 3) {
                vel = {ej["vel"][0].get<float>(), ej["vel"][1].get<float>(), ej["vel"][2].get<float>()};
            }
            Vec3f ang_vel{};
            if (ej.contains("ang_vel") && ej["ang_vel"].size() == 3) {
                ang_vel = {ej["ang_vel"][0].get<float>(), ej["ang_vel"][1].get<float>(), ej["ang_vel"][2].get<float>()};
            }
            ego_dynamics_->CommitSolvedState(pose, vel, ang_vel);
        }
        SyncEgoDynamicsSurfaceState();
        RefreshEcsFromEgoState();
        const auto& st = ego_dynamics_->State();
        SyncRaycastPose(ego_entity_, st.pose_enu);

        sampling_service_.SetActorRole(ego_entity_, "ego");
        sampling_service_.RecordPointState(
            ego_entity_, ego_last_commit_time_, st.pose_enu, st.velocity_enu,
            st.acceleration_enu, st.angular_velocity_radps,
            st.steering_wheel_angle_rad, st.cumulative_wheel_angle_rad,
            BuildDiscreteState(ego_entity_), BreakpointReason::kSpawn, true);
    }

    if (jolt_physics_) {
        jolt_physics_->Reset();
    }
    ConfigurePhysicsLayerPolicies();

    for (EntityId sid : static_props_) {
        RegisterEntityPhysicsProxy(sid, true);
        const auto* tf = ecs_world_.Transforms().Get(sid);
        sampling_service_.RecordPointState(
            sid, RationalTime(0, 1), tf ? tf->pose : Transform3f::Identity(),
            Vec3f{}, Vec3f{}, Vec3f{}, 0.0f, 0.0f, BuildDiscreteState(sid),
            BreakpointReason::kSpawn, true);
    }
    if (ego_entity_.IsValid()) {
        RegisterEntityPhysicsProxy(ego_entity_, false);
    }
    jolt_raycast_adapter_.Configure(jolt_physics_.get(), ego_entity_);

    if (j.contains("npcs") && j["npcs"].is_array()) {
        for (const auto& nj : j["npcs"]) {
            EntityId eid{nj.value("entity_id", uint32_t{0}), nj.value("entity_gen", uint32_t{0})};
            auto it = npcs_.find(eid);
            if (it == npcs_.end()) continue;
            NpcRuntime& npc = it->second;
            Transform3f pose = npc.visual.pose;
            if (nj.contains("pos") && nj["pos"].size() == 3) {
                pose.translation = {nj["pos"][0].get<float>(), nj["pos"][1].get<float>(), nj["pos"][2].get<float>()};
            }
            if (nj.contains("rot") && nj["rot"].size() == 4) {
                pose.rotation = Quatf{nj["rot"][0].get<float>(), nj["rot"][1].get<float>(),
                                      nj["rot"][2].get<float>(), nj["rot"][3].get<float>()}.Normalized();
            }
            Vec3f vel{};
            if (nj.contains("vel") && nj["vel"].size() == 3) {
                vel = {nj["vel"][0].get<float>(), nj["vel"][1].get<float>(), nj["vel"][2].get<float>()};
            }
            Vec3f ang_vel{};
            if (nj.contains("ang_vel") && nj["ang_vel"].size() == 3) {
                ang_vel = {nj["ang_vel"][0].get<float>(), nj["ang_vel"][1].get<float>(), nj["ang_vel"][2].get<float>()};
            }
            ReanchorNpcModelAt(npc, Now(), pose, vel, ang_vel);
            npc.visual.pose = pose;
            npc.visual.velocity = vel;
            npc.visual.angular_velocity = ang_vel;
            RefreshEcsFromNpc(npc);
            SyncRaycastPose(eid, pose);
            if (npc.collision_enabled && effective_config_.engine.collision_enabled) {
                CollisionProxy proxy{};
                proxy.entity = eid;
                proxy.part_id = 0;
                proxy.shape_type = ShapeType::kObb;
                proxy.half_extents = npc.visual.half_extents;
                proxy.local_transform =
                    Transform3f{{0.0f, 0.0f, npc.visual.half_extents.z}, Quatf::Identity()};
                proxy.collision_layer = npc.visual.semantic_class_id == SemanticClassId::kPedestrian
                                            ? CollisionLayer::kPedestrian
                                            : CollisionLayer::kVehicleBody;
                proxy.collision_mask = CollisionLayer::kAll;
                proxy.material = npc.visual.material;
                proxy.SetStatic(npc.visual.is_static);
                proxy.SetMass(npc.visual.is_static ? 0.0f : 1500.0f);
                if (jolt_physics_) jolt_physics_->RegisterProxy(proxy, pose);
            } else {
                RegisterRaycastOnlyProxy(
                    eid, pose, npc.visual.half_extents, npc.visual.material, npc.visual.is_static);
            }
            DiscreteActorState ds{};
            ds.alive = true;
            ds.mesh_id = npc.visual.mesh_id;
            ds.material = npc.visual.material;
            ds.semantic_class_id = npc.visual.semantic_class_id;
            ds.half_extents = npc.visual.half_extents;
            ds.name = npc.name;
            ds.is_ego = false;
            ds.is_static = npc.visual.is_static;
            sampling_service_.SetActorRole(eid, "npc");
            sampling_service_.RecordPointState(
                eid, Now(), pose, vel, Vec3f{}, ang_vel, 0.0f, 0.0f, ds,
                BreakpointReason::kSpawn, true);
            npc.scheduled_time.reset();
            ScheduleNpcNextUpdate(npc);
        }
    }

    if (jolt_physics_) {
        jolt_physics_->FlushPendingChanges();
    }
    InitializeCollisionStreaming(effective_config_, /*wait_initial=*/true);
    SyncTrafficSignalPhase(Now());

    if (j.contains("lidars") && j["lidars"].is_object()) {
        for (auto& [sid, lr] : lidars_) {
            if (j["lidars"].contains(sid)) {
                const auto& lj = j["lidars"][sid];
                lr.last_acq_time = RationalTime(
                    lj.value("last_num", int64_t{0}),
                    std::max<int64_t>(1, lj.value("last_den", int64_t{1})));
            } else {
                lr.last_acq_time = Now();
            }
            lr.last_gpu_scan.reset();
            if (lr.sensor) lr.sensor->ResetAccumulator();
        }
    }
    if (j.contains("cameras") && j["cameras"].is_object()) {
        for (auto& [cid, cam] : cameras_) {
            if (j["cameras"].contains(cid)) {
                cam.frame_seq = j["cameras"][cid].get<uint64_t>();
            }
            cam.has_prev_pose = false;
        }
    }
    return SimErrorCode::kOk;
}

SimErrorCode SimEngineApp::OnPostRestoreWarmup(const EffectiveConfig& /*cfg*/, RunBatchId /*batch*/) {
#ifdef GS_ENABLE_VULKAN
    if (vulkan_active_ && vulkan_renderer_) {
        TemporalResetRequest treq{};
        treq.event = TemporalResetEvent::kSceneReset;
        vulkan_renderer_->TemporalHistory().HandleEvent(treq, &vulkan_renderer_->Scene().Views());
    }
    if (photoreal_active_ && photoreal_renderer_) {
        photoreal_renderer_->ResetTemporalHistory();
        photoreal_renderer_->ResetSharcCache();
        photoreal_ddgi_initialized_ = false;
        photoreal_last_tlas_sync_time_.reset();
        photoreal_last_ddgi_sync_time_.reset();
    }
    if (gpu_ranging_pipeline_ && gpu_ranging_pipeline_->IsInitialized()) {
        gpu_ranging_pipeline_->UploadMaterialTables(
            &material_db_,
            weather_system_.GlobalSurfaceState(),
            MaterialIdNamespace::kPhotorealSlot);
    }
#endif
    return SimErrorCode::kOk;
}

// ---------------------------------------------------------------------------
// Custom Actors, Control, and Weather
// ---------------------------------------------------------------------------

EntityId SimEngineApp::AddNpcActor(const std::string& name,
                                   std::unique_ptr<IMotionModel> model,
                                   const ActorSnapshot& visual_desc,
                                   bool enable_collision) {
    if (!model) return {};

    const uint32_t mesh_id =
        visual_desc.mesh_id != 0 ? visual_desc.mesh_id : BuiltinMeshId::kSedanVehicle;
    const MaterialHandle mat_handle =
        visual_desc.material.IsValid() ? visual_desc.material
                                       : MaterialHandle{BuiltinMaterialId::kCarPaint, 1};
    const uint32_t sem_id =
        visual_desc.semantic_class_id != 0 ? visual_desc.semantic_class_id
                                           : SemanticClassId::kVehicle;

    EntityId id{};
    if (model->Entity().IsValid() && ecs_world_.IsAlive(model->Entity())) {
        // Reuse the existing ECS entity (e.g. spawned by LoadIntoScenarioExecutor) without
        // leaking a duplicate orphaned ECS entity.
        id = model->Entity();
        if (auto* tf = ecs_world_.Transforms().Get(id)) {
            tf->pose = visual_desc.pose;
        } else {
            ecs_world_.Transforms().Emplace(id, TransformComponent{visual_desc.pose, {1.0f, 1.0f, 1.0f}});
        }
        if (!ecs_world_.Meshes().Has(id)) {
            ecs_world_.Meshes().Emplace(id, MeshComponent{mesh_id, 0, true});
        }
        if (!ecs_world_.Materials().Has(id)) {
            ecs_world_.Materials().Emplace(id, MaterialComponent{mat_handle});
        }
        if (auto* sem = ecs_world_.Semantics().Get(id)) {
            if (sem->semantic_class_id == 0u) sem->semantic_class_id = sem_id;
            if (sem->name.empty()) sem->name = name;
        } else {
            ecs_world_.Semantics().Emplace(id, SemanticComponent{sem_id, name, "npc"});
        }
    } else {
        EntitySpawnSpec spec{};
        spec.transform = TransformComponent{visual_desc.pose, {1.0f, 1.0f, 1.0f}};
        DynamicsComponent dyn{};
        dyn.velocity = visual_desc.velocity;
        dyn.acceleration = visual_desc.acceleration;
        dyn.angular_velocity = visual_desc.angular_velocity;
        dyn.mass_kg = (sem_id == SemanticClassId::kPedestrian) ? 75.0f : 1500.0f;
        dyn.is_static = visual_desc.is_static;
        dyn.is_ego = false;
        spec.dynamics = dyn;
        spec.collision = CollisionComponent{
            visual_desc.half_extents,
            sem_id == SemanticClassId::kPedestrian
                ? CollisionLayer::kPedestrian
                : CollisionLayer::kVehicleBody,
            CollisionLayer::kAll,
            CollisionPolicy::kTwoWayResponse,
            enable_collision};
        spec.mesh = MeshComponent{mesh_id, 0, true};
        spec.material = MaterialComponent{mat_handle};
        spec.semantic = SemanticComponent{sem_id, name, "npc"};

        ecs_world_.QueueSpawn(spec);
        auto rep = ecs_world_.CommitStructuralChanges(
            ExecutionPhase::k08_StructuralChanges, Now());
        if (rep.spawned.empty()) return {};
        id = rep.spawned.back().entity;
    }

    // Note: if the caller created the IMotionModel with an entity ID, prefer the model's entity
    // if it's already valid, or associate this ECS entity.
    EntityId record_id = model->Entity().IsValid() ? model->Entity() : id;

    ActorSnapshot vis = visual_desc;
    vis.entity = record_id;
    vis.name = name;
    if (vis.mesh_id == 0) vis.mesh_id = BuiltinMeshId::kSedanVehicle;
    if (!vis.material.IsValid()) vis.material = {BuiltinMaterialId::kCarPaint, 1};
    if (vis.semantic_class_id == 0) vis.semantic_class_id = SemanticClassId::kVehicle;

    if (enable_collision && effective_config_.engine.collision_enabled) {
        CollisionProxy proxy{};
        proxy.entity = record_id;
        proxy.part_id = 0;
        proxy.shape_type = ShapeType::kObb;
        proxy.half_extents = vis.half_extents;
        proxy.local_transform = Transform3f{{0.0f, 0.0f, vis.half_extents.z}, Quatf::Identity()};
        proxy.collision_layer = vis.semantic_class_id == SemanticClassId::kPedestrian
                                    ? CollisionLayer::kPedestrian
                                    : CollisionLayer::kVehicleBody;
        proxy.collision_mask = CollisionLayer::kAll;
        proxy.material = vis.material;
        proxy.SetStatic(vis.is_static);
        proxy.SetMass(vis.is_static
                          ? 0.0f
                          : (vis.semantic_class_id == SemanticClassId::kPedestrian ? 75.0f : 1500.0f));
        if (jolt_physics_) {
            jolt_physics_->RegisterProxy(proxy, vis.pose);
        }
    } else {
        RegisterRaycastOnlyProxy(record_id, vis.pose, vis.half_extents, vis.material, vis.is_static);
    }
    if (jolt_physics_) {
        jolt_physics_->FlushPendingChanges();
    }

#ifdef GS_ENABLE_VULKAN
    if (vulkan_active_ && vulkan_renderer_) {
        if (const MeshAsset* asset = mesh_lib_.FindById(vis.mesh_id)) {
            vulkan_renderer_->RaycastBackend().UpsertFromMeshAsset(
                record_id, *asset, vis.pose, vis.material, vis.semantic_class_id, false, 0xFFFFFFFDu);
        }
    }
#endif

    DiscreteActorState ds{};
    ds.alive = true;
    ds.mesh_id = vis.mesh_id;
    ds.material = vis.material;
    ds.semantic_class_id = vis.semantic_class_id;
    ds.half_extents = vis.half_extents;
    ds.name = name;
    ds.is_ego = false;
    ds.is_static = vis.is_static;
    sampling_service_.SetActorRole(record_id, "npc");
    sampling_service_.RecordPointState(
        record_id, Now(), vis.pose, vis.velocity, vis.acceleration, vis.angular_velocity,
        0.0f, 0.0f, ds, BreakpointReason::kSpawn, true);

    // Register dynamic NPC with NpcLodManager for tiered risk-based update scheduling.
    {
        NpcLodProfile prof{};
        prof.actor_id = record_id;
        prof.is_static_parked = vis.is_static;
        const RationalTime period = model->UpdatePeriod();
        double base_hz = 40.0;
        if (period.num > 0 && period.den > 0) {
            base_hz = std::max(40.0, 1.0 / period.ToSecondsDouble());
        }
        prof.base_rate_hz = base_hz;
        prof.allowed_tiers_hz = {40.0, 50.0, 100.0};
        if (std::find(prof.allowed_tiers_hz.begin(), prof.allowed_tiers_hz.end(), base_hz) ==
            prof.allowed_tiers_hz.end()) {
            prof.allowed_tiers_hz.push_back(base_hz);
            std::sort(prof.allowed_tiers_hz.begin(), prof.allowed_tiers_hz.end());
        }
        npc_lod_manager_.RegisterActor(prof);
    }

    NpcRuntime runtime{};
    runtime.entity = record_id;
    runtime.ecs_entity = id;
    runtime.name = name;
    runtime.task_id = next_npc_task_id_++;
    runtime.model = std::move(model);
    runtime.visual = vis;
    runtime.initial_pose = vis.pose;
    runtime.initial_velocity = vis.velocity;
    runtime.collision_enabled = enable_collision;

    auto [it, inserted] = npcs_.emplace(record_id, std::move(runtime));
    ScheduleNpcNextUpdate(it->second);
    InvalidateTickPoseCache();
    return record_id;
}

EntityId SimEngineApp::AddStaticProp(const std::string& name,
                                     const ActorSnapshot& prop_desc,
                                     bool enable_collision) {
    EntitySpawnSpec spec{};
    spec.transform = TransformComponent{prop_desc.pose, {1.0f, 1.0f, 1.0f}};
    spec.mesh = MeshComponent{
        prop_desc.mesh_id != 0 ? prop_desc.mesh_id : BuiltinMeshId::kBuilding, 0, true};
    spec.material = MaterialComponent{
        prop_desc.material.IsValid() ? prop_desc.material
                                     : MaterialHandle{BuiltinMaterialId::kConcrete, 1}};
    spec.semantic = SemanticComponent{
        prop_desc.semantic_class_id != 0 ? prop_desc.semantic_class_id
                                         : SemanticClassId::kBuilding,
        name, "static"};
    spec.collision = CollisionComponent{
        prop_desc.half_extents, CollisionLayer::kStaticWorld, CollisionLayer::kAll,
        CollisionPolicy::kOneWayResponse, enable_collision};

    ecs_world_.QueueSpawn(spec);
    auto rep = ecs_world_.CommitStructuralChanges(ExecutionPhase::k08_StructuralChanges, Now());
    if (rep.spawned.empty()) return {};

    EntityId id = rep.spawned.back().entity;
    static_props_.push_back(id);

    RegisterEntityPhysicsProxy(id, /*is_static=*/true, 0.0f);
    if (jolt_physics_) {
        jolt_physics_->FlushPendingChanges();
    }

#ifdef GS_ENABLE_VULKAN
    if (vulkan_active_ && vulkan_renderer_) {
        if (const MeshAsset* asset = mesh_lib_.FindById(spec.mesh->mesh_id)) {
            vulkan_renderer_->RaycastBackend().UpsertFromMeshAsset(
                id, *asset, prop_desc.pose, spec.material->material,
                spec.semantic->semantic_class_id, false, 0xFFFFFFFDu);
        }
    }
#endif

    sampling_service_.RecordPointState(
        id, Now(), prop_desc.pose, Vec3f{}, Vec3f{}, Vec3f{},
        0.0f, 0.0f, BuildDiscreteState(id), BreakpointReason::kSpawn, true);
    InvalidateTickPoseCache();
    return id;
}

void SimEngineApp::ScheduleNpcNextUpdate(NpcRuntime& npc) {
    if (!npc.model) return;
    std::optional<RationalTime> next_t = npc.model->NextUpdateTime();
    if (!next_t.has_value()) return;
    if (npc.scheduled_time.has_value() && *npc.scheduled_time == *next_t) {
        return;
    }
    if (*next_t < Now()) {
        return;
    }
    npc.scheduled_time = *next_t;
    EntityId ent = npc.entity;
    uint64_t tid = npc.task_id;
    lifecycle_.Scheduler().ScheduleAt(
        *next_t, ExecutionPhase::k02_MotionIntegration, tid,
        [this, ent](const TaskContext& ctx) { ExecuteNpcStage02(ent, ctx.logical_time); },
        0, "npc:" + npc.name);
}

uint32_t SimEngineApp::GrantEgoControlAuthority(const std::string& source,
                                                uint32_t domain_mask) {
    if (!ego_control_) return 0;
    uint32_t gen = 0;
    for (uint8_t i = 0; i < 5; ++i) {
        ControlDomain d = static_cast<ControlDomain>(i);
        if ((domain_mask & ControlDomainBit(d)) != 0u) {
            gen = ego_control_->GrantAuthority(d, source, Now());
        }
    }
    return gen;
}

CommandSubmitResult SimEngineApp::SubmitEgoControl(const VehicleCommand& cmd) {
    if (!ego_control_) {
        CommandSubmitResult r{};
        r.status = CommandStatus::kRejected;
        r.reject_detail = "Ego control manager not initialized";
        return r;
    }
    VehicleCommand c = cmd;
    if (c.run_batch == 0) c.run_batch = RunBatch();
    if (!c.vehicle_id.IsValid()) c.vehicle_id = ego_entity_;
    return ego_control_->SubmitCommand(c, ego_last_commit_time_);
}

void SimEngineApp::SetWeatherPreset(WeatherPreset preset) {
    weather_system_.ApplyPreset(preset, Now());
    SyncEgoDynamicsSurfaceState();
#ifdef GS_ENABLE_VULKAN
    const DynamicSurfaceState surface = weather_system_.GlobalSurfaceState();
    if (vulkan_active_ && vulkan_renderer_) {
        TemporalResetRequest treq{};
        treq.event = TemporalResetEvent::kAbruptWeatherChange;
        vulkan_renderer_->TemporalHistory().HandleEvent(treq, &vulkan_renderer_->Scene().Views());
        std::vector<MaterialHandle> mats = {
            {BuiltinMaterialId::kAsphalt, 1},
            {BuiltinMaterialId::kConcrete, 1},
            {BuiltinMaterialId::kCarPaint, 1},
            {BuiltinMaterialId::kAutomotiveGlass, 1},
            {BuiltinMaterialId::kRetroreflectiveSign, 1},
            {BuiltinMaterialId::kPedestrianRubber, 1},
            {BuiltinMaterialId::kVegetation, 1},
            {BuiltinMaterialId::kRoadMarkingPaint, 1},
        };
        vulkan_renderer_->SyncMaterialsFromDatabase(material_db_, mats, surface);
    }
    if (photoreal_active_ && photoreal_renderer_) {
        PhotorealEnvConfig env = photoreal_renderer_->Environment();
        env.wetness = std::clamp(surface.wetness, 0.0f, 1.0f);
        photoreal_renderer_->SetEnvironment(env);
        photoreal_ddgi_initialized_ = false;
    }
    if (gpu_ranging_pipeline_ && gpu_ranging_pipeline_->IsInitialized()) {
        std::string mat_err;
        gpu_ranging_pipeline_->UploadMaterialTables(
            &material_db_, surface, MaterialIdNamespace::kPhotorealSlot, &mat_err);
    }
#endif
}

// ---------------------------------------------------------------------------
// 11-Stage Execution Handlers
// ---------------------------------------------------------------------------

void SimEngineApp::ExecuteStage01InputFilter(RationalTime t) {
    if (!ego_control_) return;
    ego_control_->Stage01_FilterCandidates(t, effective_config_.run.time.mode);
}

void SimEngineApp::ExecuteEgoStage02(RationalTime t) {
    if (!ego_dynamics_) return;
    const LatchedDomainValues& latched = ego_control_ ? ego_control_->Latched()
                                                      : LatchedDomainValues{};
    MotionSegment seg = ego_dynamics_->Step(ego_last_commit_time_, t, latched, ego_control_.get());
    pending_segments_.push_back(seg);
    ego_last_commit_time_ = t;
    ++current_step_ego_commits_;
    ++total_ego_commits_;
    metrics_.IncrementCounter("world.ego_commits");

    ScheduleCommitForTimestamp(t);
}

void SimEngineApp::ExecuteNpcStage02(EntityId entity, RationalTime t) {
    auto it = npcs_.find(entity);
    if (it == npcs_.end() || !it->second.model) return;

    NpcRuntime& npc = it->second;
    // Guard against stale scheduled triggers after a split-step shifted NextUpdateTime.
    if (npc.scheduled_time.has_value() && *npc.scheduled_time != t) {
        return;
    }
    npc.scheduled_time.reset();

    MotionSegment seg = npc.model->AdvanceTo(t);
    npc.visual.pose = seg.pose_end;
    npc.visual.velocity = seg.vel_end;
    npc.visual.acceleration = seg.accel;
    npc.visual.angular_velocity = seg.angular_vel;
    pending_segments_.push_back(seg);
    metrics_.IncrementCounter("world.npc_commits");

    ScheduleCommitForTimestamp(t);
    ScheduleNpcNextUpdate(npc);
}

void SimEngineApp::ScheduleCommitForTimestamp(RationalTime t) {
    if (pending_commit_time_.has_value() && *pending_commit_time_ == t) {
        return;
    }
    pending_commit_time_ = t;
    MasterScheduler& sched = lifecycle_.Scheduler();
    sched.ScheduleAt(
        t, ExecutionPhase::k04_AuthoritativeCommit, /*stable_task_id=*/200,
        [this](const TaskContext& ctx) { ExecuteStage03And04Commit(ctx.logical_time); },
        0, "world_commit");
    sched.ScheduleAt(
        t, ExecutionPhase::k06_ScenarioAndArbitration, /*stable_task_id=*/201,
        [this](const TaskContext& ctx) { ExecuteStage06Scenario(ctx.logical_time); },
        0, "scenario_eval");
}

void SimEngineApp::ExecuteStage03And04Commit(RationalTime t) {
    // Stage 03: Collision detection & local physics solve (non-mutating candidate output).
    // Include multi-rate companion segments for active dynamic actors not ticking at `t`
    // so cross-rate pairs (e.g. 100 Hz Ego vs 40 Hz NPC) participate together in SolveContacts.
    SolveResult solve_res{};
    std::map<EntityId, const ProposedEntityState*> proposed_by_entity;
    std::set<EntityId> pending_ids;
    for (const auto& seg : pending_segments_) {
        pending_ids.insert(seg.entity);
    }

    if (effective_config_.engine.collision_enabled && !pending_segments_.empty()) {
        RationalTime window_start = pending_segments_.front().t_start;
        for (const auto& seg : pending_segments_) {
            if (seg.t_start < window_start) {
                window_start = seg.t_start;
            }
        }
        if (window_start > t) {
            window_start = t;
        }

        std::vector<MotionSegment> solve_segments = pending_segments_;
        for (const auto& [aid, prev_seg] : active_segments_) {
            if (pending_ids.count(aid) != 0u) continue;

            // Skip static actors (already registered as static physics proxies).
            bool is_dynamic = (aid == ego_entity_);
            if (!is_dynamic) {
                auto nit = npcs_.find(aid);
                if (nit != npcs_.end() && !nit->second.visual.is_static &&
                    nit->second.collision_enabled) {
                    is_dynamic = true;
                }
            }
            if (!is_dynamic) continue;

            RationalTime c_start = prev_seg.t_end < t
                                       ? (prev_seg.t_end > window_start ? prev_seg.t_end : window_start)
                                       : t;
            MotionSegment comp{};
            comp.entity = aid;
            comp.t_start = c_start;
            comp.t_end = t;

            auto eval_actor_at = [&](RationalTime query_t, Transform3f& out_pose, Vec3f& out_vel,
                                     Vec3f& out_omega) {
                SampledActorState s = SampleActorAt(aid, query_t);
                if (s.IsAvailable()) {
                    out_pose = s.pose;
                    out_vel = s.velocity;
                    out_omega = s.angular_velocity;
                    return;
                }
                double dt = (query_t - prev_seg.t_end).ToSecondsDouble();
                out_pose = prev_seg.pose_end;
                out_pose.translation = {
                    static_cast<float>(static_cast<double>(prev_seg.pose_end.translation.x) +
                                       static_cast<double>(prev_seg.vel_end.x) * dt),
                    static_cast<float>(static_cast<double>(prev_seg.pose_end.translation.y) +
                                       static_cast<double>(prev_seg.vel_end.y) * dt),
                    static_cast<float>(static_cast<double>(prev_seg.pose_end.translation.z) +
                                       static_cast<double>(prev_seg.vel_end.z) * dt),
                };
                out_vel = prev_seg.vel_end;
                out_omega = prev_seg.angular_vel;
            };

            Vec3f omega_start{};
            Vec3f omega_end{};
            eval_actor_at(c_start, comp.pose_start, comp.vel_start, omega_start);
            eval_actor_at(t, comp.pose_end, comp.vel_end, omega_end);
            comp.angular_vel = omega_end;
            solve_segments.push_back(comp);
        }

        Vec3f query_pos = pending_segments_.front().pose_end.translation;
        DynamicSurfaceState solve_surface =
            weather_system_.QuerySurfaceState(ego_entity_, query_pos, t);

        if (jolt_physics_) {
            ReCheckSchedule recheck = jolt_physics_->QueryEarliestRecheck(solve_segments);
            metrics_.IncrementCounter("collision.recheck_queries");
            if (recheck.has_recheck) {
                metrics_.IncrementCounter("collision.recheck_hits");
            }
            solve_res = jolt_physics_->SolveContacts(
                RunBatch(), solve_segments, t, solve_surface);
        }

        if (!solve_res.events.empty()) {
            last_interval_collisions_.insert(last_interval_collisions_.end(),
                                             solve_res.events.begin(),
                                             solve_res.events.end());
            metrics_.IncrementCounter("collision.events", solve_res.events.size());
        }
        for (const auto& ps : solve_res.proposed_states) {
            proposed_by_entity[ps.entity] = &ps;
        }
    }

    // Stage 04: Authoritative commit of solved states into Ego/NPC models, ECS,
    // StateSamplingService (with BreakpointReason::kCollision on velocity discontinuity),
    // trajectories, active_segments_, and raycast backends.
    for (auto& seg : pending_segments_) {
        bool collision_response = false;
        auto pit = proposed_by_entity.find(seg.entity);
        if (pit != proposed_by_entity.end() && pit->second->has_velocity_discontinuity) {
            const ProposedEntityState& ps = *pit->second;
            collision_response = true;
            seg.pose_end = ps.pose;
            seg.vel_end = ps.velocity;
            seg.angular_vel = ps.angular_velocity;
            seg.has_velocity_discontinuity = true;

            if (seg.entity == ego_entity_ && ego_dynamics_) {
                ego_dynamics_->CommitSolvedState(ps.pose, ps.velocity, ps.angular_velocity);
            } else {
                auto nit = npcs_.find(seg.entity);
                if (nit != npcs_.end()) {
                    if (nit->second.model) {
                        nit->second.model->CommitSolvedState(
                            ps.pose, ps.velocity, ps.angular_velocity);
                    }
                    nit->second.visual.pose = ps.pose;
                    nit->second.visual.velocity = ps.velocity;
                    nit->second.visual.angular_velocity = ps.angular_velocity;
                }
            }
            metrics_.IncrementCounter("collision.responses_applied");
        }

        if (seg.entity == ego_entity_ && ego_dynamics_) {
            RefreshEcsFromEgoState();
            const auto& st = ego_dynamics_->State();
            ActorHistoryRecord rec{};
            rec.run_batch = RunBatch();
            rec.entity = ego_entity_;
            rec.segment = seg;
            rec.steering_angle_start_rad = st.steering_wheel_angle_rad;
            rec.steering_angle_end_rad = st.steering_wheel_angle_rad;
            rec.cumulative_wheel_angle_start_rad = st.cumulative_wheel_angle_rad;
            rec.cumulative_wheel_angle_end_rad = st.cumulative_wheel_angle_rad;
            rec.discrete_state = BuildDiscreteState(ego_entity_);
            rec.breakpoint_end =
                collision_response ? BreakpointReason::kCollision : BreakpointReason::kNone;
            sampling_service_.RecordSegment(rec);

            SyncRaycastPose(ego_entity_, st.pose_enu);
            ActorTrajectoryPoint pt{t, ego_entity_, st.pose_enu, st.velocity_enu, st.speed_mps};
            RecordEgoTrajectoryPoint(pt);
            RecordActorTrajectoryPoint(ego_entity_, pt);
            active_segments_[ego_entity_] = seg;
        } else {
            auto nit = npcs_.find(seg.entity);
            if (nit != npcs_.end()) {
                RefreshEcsFromNpc(nit->second);
                const auto& vis = nit->second.visual;
                DiscreteActorState ds{};
                ds.alive = true;
                ds.mesh_id = vis.mesh_id;
                ds.material = vis.material;
                ds.semantic_class_id = vis.semantic_class_id;
                ds.half_extents = vis.half_extents;
                ds.name = vis.name;
                ds.is_ego = false;
                ds.is_static = vis.is_static;

                ActorHistoryRecord rec{};
                rec.run_batch = RunBatch();
                rec.entity = seg.entity;
                rec.segment = seg;
                rec.discrete_state = ds;
                rec.breakpoint_end =
                    collision_response ? BreakpointReason::kCollision : BreakpointReason::kNone;
                sampling_service_.RecordSegment(rec);

                SyncRaycastPose(seg.entity, seg.pose_end);
                ActorTrajectoryPoint pt{
                    t, seg.entity, seg.pose_end, seg.vel_end, seg.vel_end.Length()};
                RecordActorTrajectoryPoint(seg.entity, pt);
                if (!vis.is_static) {
                    active_segments_[seg.entity] = seg;
                }
            }
        }
    }

    // Also commit collision responses for any multi-rate companion actor impacted at `t`.
    for (const auto& ps : solve_res.proposed_states) {
        if (!ps.has_velocity_discontinuity || pending_ids.count(ps.entity) != 0u) {
            continue;
        }
        metrics_.IncrementCounter("collision.responses_applied");
        MotionSegment cseg = ps.post_impact_segment;
        cseg.entity = ps.entity;
        if (cseg.t_end != t) {
            cseg.t_start = active_segments_.count(ps.entity) ? active_segments_[ps.entity].t_end : t;
            cseg.t_end = t;
            cseg.pose_start = active_segments_.count(ps.entity)
                                  ? active_segments_[ps.entity].pose_end
                                  : ps.pose;
            cseg.vel_start = active_segments_.count(ps.entity)
                                 ? active_segments_[ps.entity].vel_end
                                 : ps.velocity;
        }
        cseg.pose_end = ps.pose;
        cseg.vel_end = ps.velocity;
        cseg.angular_vel = ps.angular_velocity;
        cseg.has_velocity_discontinuity = true;

        if (ps.entity == ego_entity_ && ego_dynamics_) {
            ego_dynamics_->CommitSolvedState(ps.pose, ps.velocity, ps.angular_velocity);
            ego_last_commit_time_ = t;
            RefreshEcsFromEgoState();
            const auto& st = ego_dynamics_->State();
            ActorHistoryRecord rec{};
            rec.run_batch = RunBatch();
            rec.entity = ego_entity_;
            rec.segment = cseg;
            rec.steering_angle_start_rad = st.steering_wheel_angle_rad;
            rec.steering_angle_end_rad = st.steering_wheel_angle_rad;
            rec.cumulative_wheel_angle_start_rad = st.cumulative_wheel_angle_rad;
            rec.cumulative_wheel_angle_end_rad = st.cumulative_wheel_angle_rad;
            rec.discrete_state = BuildDiscreteState(ego_entity_);
            rec.breakpoint_end = BreakpointReason::kCollision;
            sampling_service_.RecordSegment(rec);

            SyncRaycastPose(ego_entity_, st.pose_enu);
            ActorTrajectoryPoint pt{t, ego_entity_, st.pose_enu, st.velocity_enu, st.speed_mps};
            RecordEgoTrajectoryPoint(pt);
            RecordActorTrajectoryPoint(ego_entity_, pt);
            active_segments_[ego_entity_] = cseg;
        } else {
            auto nit = npcs_.find(ps.entity);
            if (nit != npcs_.end()) {
                if (nit->second.model) {
                    nit->second.model->CommitSolvedState(ps.pose, ps.velocity, ps.angular_velocity);
                }
                nit->second.visual.pose = ps.pose;
                nit->second.visual.velocity = ps.velocity;
                nit->second.visual.angular_velocity = ps.angular_velocity;
                RefreshEcsFromNpc(nit->second);

                const auto& vis = nit->second.visual;
                DiscreteActorState ds{};
                ds.alive = true;
                ds.mesh_id = vis.mesh_id;
                ds.material = vis.material;
                ds.semantic_class_id = vis.semantic_class_id;
                ds.half_extents = vis.half_extents;
                ds.name = vis.name;
                ds.is_ego = false;
                ds.is_static = vis.is_static;

                ActorHistoryRecord rec{};
                rec.run_batch = RunBatch();
                rec.entity = ps.entity;
                rec.segment = cseg;
                rec.discrete_state = ds;
                rec.breakpoint_end = BreakpointReason::kCollision;
                sampling_service_.RecordSegment(rec);

                SyncRaycastPose(ps.entity, ps.pose);
                ActorTrajectoryPoint pt{t, ps.entity, ps.pose, ps.velocity, ps.velocity.Length()};
                RecordActorTrajectoryPoint(ps.entity, pt);
                if (!vis.is_static) {
                    active_segments_[ps.entity] = cseg;
                }
            }
        }
    }

    // Ensure Ego ECS reflects any continuous state update even if only NPCs committed.
    RefreshEcsFromEgoState();
    InvalidateTickPoseCache();

    pending_segments_.clear();
    pending_commit_time_.reset();
}

void SimEngineApp::ExecuteStage06Scenario(RationalTime t) {
    // Sync live dynamic traffic signal phase from TrafficSignalController every tick.
    SyncTrafficSignalPhase(t);

    std::map<EntityId, IMotionModel*> model_ptrs;
    for (auto& [id, npc] : npcs_) {
        if (npc.model) {
            model_ptrs[id] = npc.model.get();
        }
    }

    bool need_reschedule_check = false;
    if (!scenario_executor_.Triggers().empty()) {
        ScenarioEvalContext ctx{};
        ctx.current_time = t;
        ctx.sampling = &sampling_service_;
        ctx.sample_policy.mode = StateSamplingMode::kLatest;
        ctx.interval_collisions = last_interval_collisions_;
        ctx.road = &road_network_;

        auto rep = scenario_executor_.EvaluateStage06(ctx, model_ptrs);
        if (!rep.fired_triggers.empty()) {
            metrics_.IncrementCounter("scenario.triggers_fired", rep.fired_triggers.size());
            need_reschedule_check = true;
        }
    }

    // Evaluate tiered NPC LOD risk/rate promotions & demotions strictly in Stage 06
    // using the single-pass per-tick actor pose cache (zero temporary std::map allocations).
    if (!npcs_.empty() && ego_entity_.IsValid()) {
        EnsureTickPoseCache(t);
        npc_lod_manager_.BeginTickCache(t);

        if (tick_pose_cache_.has_ego) {
            ActorKinematicSummary ek{};
            ek.actor_id = ego_entity_;
            ek.position = tick_pose_cache_.ego.pose.translation;
            ek.velocity = tick_pose_cache_.ego.velocity;
            ek.is_static = false;
            ek.last_commit_time = ego_last_commit_time_;
            npc_lod_manager_.CacheActorState(ek);
        }
        for (const auto& [id, npc] : npcs_) {
            ActorKinematicSummary nk{};
            nk.actor_id = id;
            auto cit = tick_pose_cache_.actors.find(PackEntityKey(id));
            if (cit != tick_pose_cache_.actors.end() && cit->second.IsAvailable()) {
                nk.position = cit->second.pose.translation;
                nk.velocity = cit->second.velocity;
            } else {
                nk.position = npc.visual.pose.translation;
                nk.velocity = npc.visual.velocity;
            }
            nk.is_static = npc.visual.is_static;
            nk.last_commit_time = npc.model ? npc.model->LastCommitTime() : RationalTime(0, 1);
            npc_lod_manager_.CacheActorState(nk);
        }

        auto transitions = npc_lod_manager_.EvaluateRiskAndUpdateFromCache(
            t, ego_entity_, &model_ptrs);
        if (!transitions.empty()) {
            metrics_.IncrementCounter("npc.lod_transitions", transitions.size());
            need_reschedule_check = true;
        }
    }

    if (need_reschedule_check) {
        for (auto& [id, npc] : npcs_) {
            if (npc.model) {
                auto next_t = npc.model->NextUpdateTime();
                if (next_t.has_value() &&
                    (!npc.scheduled_time.has_value() || *next_t < *npc.scheduled_time)) {
                    npc.scheduled_time.reset();
                    ScheduleNpcNextUpdate(npc);
                }
            }
        }
    }
}

void SimEngineApp::ExecuteStage07ControlLatch(RationalTime t) {
    if (!ego_control_) return;
    auto res = ego_control_->Stage07_Latch(t);
    if (!res.latched_audit_ids.empty()) {
        metrics_.IncrementCounter("control.commands_latched", res.latched_audit_ids.size());
    }
}

// ---------------------------------------------------------------------------
// Stage 10 Sensor Execution
// ---------------------------------------------------------------------------

void SimEngineApp::ExecuteChassisSensor(const SensorConfig& scfg, uint32_t stream_id,
                                        RationalTime t, uint64_t occ_seq) {
    if (!chassis_sensor_ || !ego_dynamics_) return;

    auto acq = stream_registry_.BeginAcquisition(scfg.id, t, t);
    auto hdr_opt = stream_registry_.NextPlannedHeader(stream_id, acq);
    if (!hdr_opt.has_value()) return;

    ChassisSample sample = chassis_sensor_->Sample(
        RunBatch(), occ_seq, t, ego_dynamics_->State(), ego_control_.get(),
        chassis_sub_, effective_config_.run.seed);
    sample.header = *hdr_opt;

    std::vector<uint8_t> payload = SerializeChassisPayload(sample);
    io_bridge_.PublishSamplePayload(scfg.id, payload.size(), &sample.header.lease);

    DeliveredSensorRecord rec{};
    rec.header = sample.header;
    rec.sensor_type = SensorType::kChassis;
    rec.output_kind = StreamOutputKind::kChassis;
    rec.sensor_id = scfg.id;
    rec.payload = std::move(payload);
    rec.chassis = sample;

    RecordChassisSample(std::move(sample));
    RecordDeliveredSample(std::move(rec));
    metrics_.IncrementCounter("sensors.chassis.samples");
}

void SimEngineApp::ExecuteCameraSensor(CameraRuntime& cam, RationalTime t, uint64_t occ_seq) {
    auto acq = stream_registry_.BeginAcquisition(cam.cfg.id, t, t);
    auto hdr_opt = stream_registry_.NextPlannedHeader(cam.stream_id, acq);
    if (!hdr_opt.has_value()) return;

#ifdef GS_ENABLE_VULKAN
    // Photoreal path: batch same-timestamp cameras into RenderCameraSuite() when multiple cameras
    // exist so SHaRC ages once per timestamp and all cameras share one snapshot; single-camera
    // configs render directly using the same BuildPhotorealCameraView/FinalizePhotorealCameraOutput
    // pipeline (never emitting fake mock frames on failure).
    if (vulkan_active_ && photoreal_active_ && photoreal_renderer_) {
        if (cameras_.size() > 1u) {
            PendingPhotorealCameraTask task{};
            task.camera_id = cam.cfg.id;
            task.sample_time = t;
            task.occ_seq = occ_seq;
            task.header = *hdr_opt;
            pending_photoreal_camera_batch_.push_back(std::move(task));
            if (!pending_photoreal_batch_time_.has_value() || *pending_photoreal_batch_time_ != t) {
                pending_photoreal_batch_time_ = t;
                lifecycle_.Scheduler().ScheduleAt(
                    t, ExecutionPhase::k11_OutputAndNotification, /*stable_task_id=*/250,
                    [this](const TaskContext& ctx) { FlushPhotorealCameraBatch(ctx.logical_time); },
                    0, "photoreal_camera_suite_flush");
            }
            return;
        }

        auto snapshot = BuildSnapshotAt(t, /*requires_gpu_completion=*/true);
        struct GpuSnapGuard {
            WorldSnapshotPool& pool;
            uint64_t snap_id = 0;
            bool active = false;
            ~GpuSnapGuard() {
                if (active && snap_id != 0) pool.MarkGpuComplete(snap_id);
            }
        } snap_guard{snapshot_pool_, snapshot ? snapshot->SnapshotId() : 0u, snapshot != nullptr};

        const SampledActorState ego_snap = GetCachedActorState(ego_entity_, t);
        Transform3f t_world_cam = ego_snap.pose * cam.t_vehicle_cam;

        if (!snapshot) {
            metrics_.IncrementCounter("sensors.camera.snapshot_pool_exhausted");
            PhotorealRenderOutput empty_out{};
            FinalizePhotorealCameraOutput(
                cam, *hdr_opt, occ_seq, t, t_world_cam, false, empty_out, 0.0);
            return;
        }

        if (!photoreal_last_tlas_sync_time_.has_value() || *photoreal_last_tlas_sync_time_ != t) {
            std::string sync_err;
            UpdatePhotorealDynamicInstances(t, &sync_err, /*defer_gpu_build=*/true);
            photoreal_last_tlas_sync_time_ = t;
        }

        PhotorealCameraView pview = BuildPhotorealCameraView(cam, t_world_cam, ego_snap, t);
        PhotorealRenderOutput pout{};
        std::string pt_err;
        bool ok = photoreal_renderer_->RenderCamera(pview, pout, &pt_err) && pout.ok;
        if (ok) {
            photoreal_ddgi_initialized_ = true;
            photoreal_last_ddgi_ego_pos_ = ego_snap.pose.translation;
            photoreal_last_ddgi_sync_time_ = t;
        }
        FinalizePhotorealCameraOutput(cam, *hdr_opt, occ_seq, t, t_world_cam, ok, pout, 0.0);
        return;
    }
#endif

    DeliveredSensorRecord rec{};
    rec.header = *hdr_opt;
    rec.sensor_type = SensorType::kCamera;
    rec.output_kind = StreamOutputKind::kColor;
    rec.sensor_id = cam.cfg.id;
    rec.width = cam.render_width;
    rec.height = cam.render_height;
    rec.pixel_format = cam.cfg.pixel_format;

    const SampledActorState ego_snap = GetCachedActorState(ego_entity_, t);
    Transform3f t_world_cam = ego_snap.pose * cam.t_vehicle_cam;

#ifdef GS_ENABLE_VULKAN
    if (vulkan_active_) {
        auto snapshot = BuildSnapshotAt(t, /*requires_gpu_completion=*/true);
        struct GpuSnapGuard {
            WorldSnapshotPool& pool;
            uint64_t snap_id = 0;
            bool active = false;
            ~GpuSnapGuard() {
                if (active && snap_id != 0) pool.MarkGpuComplete(snap_id);
            }
        } snap_guard{snapshot_pool_, snapshot ? snapshot->SnapshotId() : 0u, snapshot != nullptr};

        bool rendered_vk = false;
        if (!snapshot) {
            metrics_.IncrementCounter("sensors.camera.snapshot_pool_exhausted");
        } else if (vulkan_renderer_) {
            const bool is_fisheye = (cam.cfg.projection == CameraProjection::kFisheye ||
                                     cam.cfg.projection == CameraProjection::kKannalaBrandt);
            ViewDescriptor vd{};
            vd.view_index = 0;
            vd.camera_id = cam.cfg.id;
            vd.run_batch = RunBatch();
            vd.calibration_version = 1;
            vd.projection_kind = is_fisheye ? CameraProjectionKind::kFisheye
                                            : CameraProjectionKind::kPerspective;
            vd.t_world_cam = t_world_cam;
            vd.intrinsics = cam.intrinsics;
            vd.max_fov_rad = cam.max_fov_rad;
            vd.ray_lut = cam.ray_lut;
            vd.sample_time = t;
            vd.output_format = cam.cfg.pixel_format;

            SubscribedChannels ch{};
            if (is_fisheye) {
                ch.fisheye_color = true;
                ch.fisheye_depth = true;
                ch.fisheye_instance = true;
            } else {
                ch.perspective_color = true;
                ch.perspective_depth = true;
                ch.perspective_instance = true;
                ch.perspective_normal = true;
            }

            auto render_res = vulkan_renderer_->RenderFrameGroup(*snapshot, {vd}, ch, &metrics_);
            if (render_res.ok && !render_res.views.empty()) {
                auto& rv = render_res.views[0];
                rec.width = rv.width;
                rec.height = rv.height;
                rec.rendered_by_vulkan = true;
                rendered_vk = true;

                const bool full_qa_scan =
                    options_.enable_qa_pixel_stats || !options_.dump_frames_dir.empty();
                uint32_t non_black = 0;
                const size_t total_px = rv.hdr_color.size();
                if (total_px > 0u) {
                    if (full_qa_scan) {
                        for (const auto& px : rv.hdr_color) {
                            if (px.x + px.y + px.z > 0.02f) {
                                ++non_black;
                            }
                        }
                    } else {
                        constexpr size_t kSparseSamples = 64u;
                        const size_t step = std::max<size_t>(1u, total_px / kSparseSamples);
                        size_t sampled = 0;
                        size_t hits = 0;
                        for (size_t i = 0; i < total_px && sampled < kSparseSamples;
                             i += step, ++sampled) {
                            const auto& px = rv.hdr_color[i];
                            if (px.x + px.y + px.z > 0.02f) {
                                ++hits;
                            }
                        }
                        if (sampled > 0u) {
                            non_black = static_cast<uint32_t>(
                                std::min<size_t>(total_px, (hits * total_px) / sampled));
                        }
                    }
                }
                rec.non_black_pixels = non_black;

                if (!options_.dump_frames_dir.empty()) {
                    std::error_code ec;
                    fs::create_directories(options_.dump_frames_dir, ec);
                    fs::path out_path = fs::path(options_.dump_frames_dir) /
                                        (cam.cfg.id + "_seq" + std::to_string(occ_seq) + ".ppm");
                    std::string ppm_err;
                    bool dumped = false;
                    if (cam.cfg.pixel_format == PixelFormat::kRGB24) {
                        dumped = VulkanRenderer::SaveRgb24AsPpm(
                            out_path.string(), rv.width, rv.height, rv.encoded_color, &ppm_err);
                    } else if (!rv.hdr_color.empty()) {
                        auto rgb_layout = MakePackedPixelLayout(PixelFormat::kRGB24, rv.width, rv.height);
                        std::vector<uint8_t> rgb24;
                        if (rgb_layout.has_value() &&
                            ConvertHdrRgbaToPixelBuffer(rv.hdr_color, rv.width, rv.height,
                                                        *rgb_layout, vd.isp_params, rgb24)) {
                            dumped = VulkanRenderer::SaveRgb24AsPpm(
                                out_path.string(), rv.width, rv.height, rgb24, &ppm_err);
                        }
                    }
                    if (dumped) {
                        rec.dumped_ppm_path = out_path.string();
                        dumped_frame_paths_.push_back(out_path.string());
                    }
                }
                rec.payload = std::move(rv.encoded_color);
            }
        }

        if (!rendered_vk) {
            // NEVER emit a fake synthetic payload with header.valid = true when Vulkan is active!
            rec.header.valid = false;
            rec.rendered_by_vulkan = false;
            rec.payload.clear();
            metrics_.IncrementCounter("sensors.camera.render_failures");
            metrics_.IncrementCounter("sensors." + cam.cfg.id + ".render_failures");
            fault_controller_.RecordRealFrameDrop(cam.cfg.id, t);
        }

        io_bridge_.PublishSamplePayload(cam.cfg.id, rec.payload.size(), &rec.header.lease);
        ++cam.frame_seq;

        RecordDeliveredSample(std::move(rec));
        metrics_.IncrementCounter("sensors.camera.samples");
        metrics_.IncrementCounter("sensors." + cam.cfg.id + ".samples");
        return;
    }
#endif

    // Intentional strictly no-GPU / mock CPU synthetic camera path (vulkan_active_ == false).
    auto snapshot = BuildSnapshotAt(t, /*requires_gpu_completion=*/false);
    (void)snapshot;
    (void)t_world_cam;
    if (options_.store_mock_camera_payloads && cam.pixel_layout.total_bytes > 0) {
        std::vector<uint8_t> mock_payload;
        GenerateMockCameraPayload(cam.pixel_layout, occ_seq, effective_config_.run.seed,
                                  mock_payload);
        rec.payload = std::move(mock_payload);
    }

    io_bridge_.PublishSamplePayload(cam.cfg.id, rec.payload.size(), &rec.header.lease);
    ++cam.frame_seq;

    RecordDeliveredSample(std::move(rec));
    metrics_.IncrementCounter("sensors.camera.samples");
    metrics_.IncrementCounter("sensors." + cam.cfg.id + ".samples");
}

void SimEngineApp::AdvanceLidarAcquisitions(RationalTime t_end) {
    bool gpu_lidar_available = false;
#ifdef GS_ENABLE_VULKAN
    gpu_lidar_available =
        (photoreal_active_ && photoreal_renderer_ && photoreal_renderer_->IsInitialized() &&
         gpu_ranging_pipeline_ && gpu_ranging_pipeline_->IsInitialized() &&
         photoreal_renderer_->TlasHandle() != VK_NULL_HANDLE);
#endif

    for (auto& [sid, lr] : lidars_) {
        if (t_end <= lr.last_acq_time) continue;

        auto prev_active = lifecycle_.Acquisitions().GetActiveInstance(sid);
        double prev_frac = prev_active.has_value() ? prev_active->accumulated_fraction : 0.0;

        auto completed = lifecycle_.Acquisitions().AdvanceDevice(
            sid, lr.last_acq_time, t_end, ecs_world_.StateVersion());

        const SampledActorState ego_snap = GetCachedActorState(ego_entity_, t_end);
        LidarScanOutput partial{};
        if (!gpu_lidar_available) {
            double span_s = (t_end - lr.last_acq_time).ToSecondsDouble();
            double rot_hz = lr.cfg.rotation_hz > 0.0 ? lr.cfg.rotation_hz : lr.cfg.frequency_hz;
            float az_start = static_cast<float>(prev_frac * lr.cfg.horizontal_fov_deg);
            float az_span = static_cast<float>(span_s * rot_hz * lr.cfg.horizontal_fov_deg);

            SensorSampleHeader tmp_hdr{};
            tmp_hdr.run_batch = RunBatch();
            tmp_hdr.sensor_id = sid;
            tmp_hdr.stream_id = lr.stream_id;
            tmp_hdr.sample_time_start = lr.last_acq_time;
            tmp_hdr.sample_time_end = t_end;
            tmp_hdr.mode = lr.cfg.measurement;

            partial = lr.sensor->AccumulatePartialScan(
                az_start, az_span, ego_snap.pose, weather_system_.GlobalSurfaceState(),
                ActiveRaycastBackend(), &material_db_, tmp_hdr,
                effective_config_.run.seed, &fault_controller_);
        }

        lr.last_acq_time = t_end;

        for (const auto& inst : completed) {
            auto acq = stream_registry_.BeginAcquisition(sid, inst.window_start, inst.window_end);
            auto hdr_opt = stream_registry_.NextPlannedHeader(lr.stream_id, acq);
            if (!hdr_opt.has_value()) continue;

            LidarScanOutput scan = partial;
            bool traced_on_gpu = false;
#ifdef GS_ENABLE_VULKAN
            if (gpu_lidar_available) {
                // Avoid redundant or rewinding TLAS sync if photoreal instances already match window_end.
                if (!photoreal_last_tlas_sync_time_.has_value() ||
                    *photoreal_last_tlas_sync_time_ != inst.window_end) {
                    UpdatePhotorealDynamicInstances(inst.window_end);
                    photoreal_last_tlas_sync_time_ = inst.window_end;
                } else if (photoreal_renderer_->HasPendingTlasBuild()) {
                    photoreal_renderer_->FlushPendingTlasBuild();
                }
                GpuRangingSceneBindings bindings{};
                bindings.tlas = photoreal_renderer_->TlasHandle();
                bindings.verts = photoreal_renderer_->VertexBuffer();
                bindings.indices = photoreal_renderer_->IndexBuffer();
                bindings.tris = photoreal_renderer_->TriMetaBuffer();
                bindings.insts = photoreal_renderer_->InstanceDescBuffer();
                bindings.inst_count = photoreal_renderer_->ActiveInstanceCount();

                auto ego_start = SampleActorAt(ego_entity_, inst.window_start);
                auto ego_end_s = GetCachedActorState(ego_entity_, inst.window_end);
                // When motion distortion is disabled, trace against ego_end_s.pose to match the
                // TLAS built at inst.window_end instead of rewinding 100 ms to ego_start.pose.
                const Transform3f& pose_start = lr.sensor->Config().enable_motion_distortion
                                                    ? ego_start.pose
                                                    : ego_end_s.pose;
                double lidar_gpu_ms = 0.0;
                LidarScanOutput gpu_scan;
                if (gpu_ranging_pipeline_->TraceLidarScan(
                        bindings, lr.sensor->Config(), pose_start, ego_end_s.pose,
                        photoreal_instance_velocities_, photoreal_instance_angular_velocities_,
                        weather_system_.GlobalSurfaceState(), *hdr_opt,
                        effective_config_.run.seed, gpu_scan, &lidar_gpu_ms)) {
                    // Apply injected sensor faults (kFreeze, kBeamDrop, kDrift) on GPU LiDAR output.
                    FaultSpec fspec{};
                    if (fault_controller_.HasActiveFault(
                            sid, FaultStage::kMeasurement, FaultType::kFreeze, inst.window_end,
                            &fspec)) {
                        fault_controller_.RecordInjection(
                            fspec, inst.window_end, hdr_opt->sample_id, "gpu_lidar_freeze");
                        if (lr.last_gpu_scan.has_value()) {
                            gpu_scan.points = lr.last_gpu_scan->points;
                            gpu_scan.invalid_beams = lr.last_gpu_scan->invalid_beams;
                        }
                    } else {
                        if (fault_controller_.HasActiveFault(
                                sid, FaultStage::kMeasurement, FaultType::kBeamDrop, inst.window_end,
                                &fspec)) {
                            fault_controller_.RecordInjection(
                                fspec, inst.window_end, hdr_opt->sample_id, "gpu_lidar_beam_drop");
                            const float prob = std::clamp(fspec.drop_probability, 0.0f, 1.0f);
                            DeterministicRng rng(effective_config_.run.seed,
                                                 DeterministicRng::HashString(sid + "_gpu_drop"),
                                                 RunBatch(), hdr_opt->sequence);
                            std::vector<LidarPoint> kept;
                            kept.reserve(gpu_scan.points.size());
                            for (size_t pi = 0; pi < gpu_scan.points.size(); ++pi) {
                                if (prob >= 1.0f || static_cast<float>(rng.NextUniform01()) < prob) {
                                    gpu_scan.invalid_beams.push_back(
                                        {static_cast<uint32_t>(pi), LidarInvalidReason::kFaultBeamDrop});
                                } else {
                                    kept.push_back(gpu_scan.points[pi]);
                                }
                            }
                            gpu_scan.points = std::move(kept);
                        }
                        if (fault_controller_.HasActiveFault(
                                sid, FaultStage::kMeasurement, FaultType::kDrift, inst.window_end,
                                &fspec)) {
                            fault_controller_.RecordInjection(
                                fspec, inst.window_end, hdr_opt->sample_id, "gpu_lidar_drift");
                            const float elapsed_s = static_cast<float>(
                                std::max(0.0, (inst.window_end - fspec.t_start).ToSecondsDouble()));
                            const float dr = fspec.scalar_drift * (elapsed_s > 0.0f ? elapsed_s : 1.0f);
                            const Vec3f dv = fspec.drift_rate * (elapsed_s > 0.0f ? elapsed_s : 1.0f);
                            for (auto& pt : gpu_scan.points) {
                                if (pt.range_m > 1e-4f && dr != 0.0f) {
                                    float new_r = std::max(0.0f, pt.range_m + dr);
                                    float scale = new_r / pt.range_m;
                                    pt.position_sensor = pt.position_sensor * scale;
                                    pt.range_m = new_r;
                                }
                                if (dv.LengthSq() > 0.0f) {
                                    pt.position_sensor = pt.position_sensor + dv;
                                    pt.range_m = pt.position_sensor.Length();
                                }
                            }
                        }
                        lr.last_gpu_scan = gpu_scan;
                    }

                    scan = std::move(gpu_scan);
                    traced_on_gpu = true;
                    metrics_.RecordSample("sensors.lidar.gpu_ms", lidar_gpu_ms);
                    lr.sensor->ResetAccumulator();
                }
            }
#endif
            if (!traced_on_gpu && !scan.complete) {
                // Capture remaining full scan if GPU fallback triggered or float rounding left < 0.01 deg.
                scan = lr.sensor->CaptureFullScan(
                    ego_snap.pose, weather_system_.GlobalSurfaceState(),
                    ActiveRaycastBackend(), &material_db_, *hdr_opt,
                    effective_config_.run.seed, &fault_controller_);
                lr.sensor->ResetAccumulator();
            }
            scan.header = *hdr_opt;
            scan.complete = true;
            scan.accumulated_azimuth_deg = static_cast<float>(lr.cfg.horizontal_fov_deg);

            if (!options_.dump_lidar_dir.empty()) {
                std::error_code ec;
                fs::create_directories(options_.dump_lidar_dir, ec);
                fs::path pcd_path = fs::path(options_.dump_lidar_dir) /
                                    (sid + "_seq" + std::to_string(scan.header.sequence) + ".pcd");
                LidarSensor::SaveScanAsPcd(pcd_path.string(), scan, /*binary=*/false);
            }

            const size_t scan_points = scan.points.size();
            std::vector<uint8_t> payload = SerializeLidarPayload(scan);
            io_bridge_.PublishSamplePayload(sid, payload.size(), &scan.header.lease);

            DeliveredSensorRecord rec{};
            rec.header = scan.header;
            rec.sensor_type = SensorType::kLidar;
            rec.output_kind = StreamOutputKind::kPointCloud;
            rec.sensor_id = sid;
            rec.payload = std::move(payload);
            rec.lidar = scan;

            RecordLidarScan(std::move(scan));
            RecordDeliveredSample(std::move(rec));
            current_step_lidar_completed_ = true;
            metrics_.IncrementCounter("sensors.lidar.full_scans");
            metrics_.RecordSample("sensors.lidar.point_count", static_cast<double>(scan_points));
        }
    }
}

void SimEngineApp::ExecuteUssSensor(const SensorConfig& scfg, uint32_t stream_id,
                                    RationalTime t, uint64_t /*occ_seq*/) {
    auto it = uss_sensors_.find(scfg.id);
    if (it == uss_sensors_.end() || !it->second.second) return;

    auto acq = stream_registry_.BeginAcquisition(scfg.id, t, t);
    auto hdr_opt = stream_registry_.NextPlannedHeader(stream_id, acq);
    if (!hdr_opt.has_value()) return;

    const SampledActorState ego_snap = GetCachedActorState(ego_entity_, t);

    // Populate actual adjacent USS sensor poses for realistic crosstalk modeling.
    std::vector<UssAdjacentProbe> adjacent;
    adjacent.reserve(uss_sensors_.size() > 0 ? uss_sensors_.size() - 1 : 0);
    for (const auto& [other_id, other_pair] : uss_sensors_) {
        if (other_id == scfg.id || !other_pair.second) continue;
        const Transform3f other_world =
            ego_snap.pose * other_pair.second->Config().mount_t_vehicle_sensor;
        UssAdjacentProbe probe{};
        probe.probe_id = other_id;
        probe.world_position = other_world.translation;
        probe.world_direction = other_world.TransformDirection({1.0f, 0.0f, 0.0f}).Normalized();
        probe.transmitting = true;
        probe.tx_time_offset_s = 0.0f;
        probe.tx_power = 1.0f;
        adjacent.push_back(std::move(probe));
    }

    UssMeasurement m = it->second.second->Measure(
        ego_snap.pose, weather_system_.GlobalSurfaceState(), ActiveRaycastBackend(),
        &material_db_, *hdr_opt, adjacent, effective_config_.run.seed, &fault_controller_);

    std::vector<uint8_t> payload = SerializeUssPayload(m);
    io_bridge_.PublishSamplePayload(scfg.id, payload.size(), &m.header.lease);

    DeliveredSensorRecord rec{};
    rec.header = m.header;
    rec.sensor_type = SensorType::kUltrasonic;
    rec.output_kind = StreamOutputKind::kUltrasonic;
    rec.sensor_id = scfg.id;
    rec.payload = std::move(payload);
    rec.uss = std::move(m);
    RecordDeliveredSample(std::move(rec));
    metrics_.IncrementCounter("sensors.uss.samples");
}

void SimEngineApp::ExecuteRadarSensor(const SensorConfig& scfg, uint32_t stream_id,
                                      RationalTime t, uint64_t /*occ_seq*/) {
    auto it = radar_sensors_.find(scfg.id);
    if (it == radar_sensors_.end() || !it->second.second) return;

    auto acq = stream_registry_.BeginAcquisition(scfg.id, t, t);
    auto hdr_opt = stream_registry_.NextPlannedHeader(stream_id, acq);
    if (!hdr_opt.has_value()) return;

    // Radar runs either on CPU or synchronously inside GpuRangingSensorPipeline (self-contained);
    // do NOT mark the snapshot as pending async GPU camera completion (prevents 32-slot pool leak).
    auto snapshot = BuildSnapshotAt(t, /*requires_gpu_completion=*/false);
    if (!snapshot) return;
    auto ego_opt = snapshot->FindActor(ego_entity_);
    if (!ego_opt.has_value()) return;

    RadarFrameOutput rf{};
    bool traced_on_gpu = false;
#ifdef GS_ENABLE_VULKAN
    if (photoreal_active_ && photoreal_renderer_ && photoreal_renderer_->IsInitialized() &&
        gpu_ranging_pipeline_ && gpu_ranging_pipeline_->IsInitialized() &&
        photoreal_renderer_->TlasHandle() != VK_NULL_HANDLE) {
        if (!photoreal_last_tlas_sync_time_.has_value() || *photoreal_last_tlas_sync_time_ != t) {
            UpdatePhotorealDynamicInstances(t);
            photoreal_last_tlas_sync_time_ = t;
        } else if (photoreal_renderer_->HasPendingTlasBuild()) {
            photoreal_renderer_->FlushPendingTlasBuild();
        }
        GpuRangingSceneBindings bindings{};
        bindings.tlas = photoreal_renderer_->TlasHandle();
        bindings.verts = photoreal_renderer_->VertexBuffer();
        bindings.indices = photoreal_renderer_->IndexBuffer();
        bindings.tris = photoreal_renderer_->TriMetaBuffer();
        bindings.insts = photoreal_renderer_->InstanceDescBuffer();
        bindings.inst_count = photoreal_renderer_->ActiveInstanceCount();

        double radar_gpu_ms = 0.0;
        RadarFrameOutput gpu_rf{};
        if (gpu_ranging_pipeline_->TraceRadarFrame(
                bindings, it->second.second->Config(), *ego_opt,
                photoreal_instance_velocities_, photoreal_instance_angular_velocities_,
                weather_system_.GlobalSurfaceState(), *hdr_opt,
                effective_config_.run.seed, gpu_rf, &radar_gpu_ms)) {
            FaultSpec fspec{};
            if (fault_controller_.HasActiveFault(
                    scfg.id, FaultStage::kMeasurement, FaultType::kFreeze, t, &fspec)) {
                fault_controller_.RecordInjection(
                    fspec, t, hdr_opt->sample_id, "gpu_radar_freeze");
                auto lit = last_gpu_radar_frames_.find(scfg.id);
                if (lit != last_gpu_radar_frames_.end()) {
                    gpu_rf.detections = lit->second.detections;
                }
            } else {
                if (fault_controller_.HasActiveFault(
                        scfg.id, FaultStage::kMeasurement, FaultType::kDrift, t, &fspec)) {
                    fault_controller_.RecordInjection(
                        fspec, t, hdr_opt->sample_id, "gpu_radar_drift");
                    const float elapsed_s = static_cast<float>(
                        std::max(0.0, (t - fspec.t_start).ToSecondsDouble()));
                    const float dr = fspec.scalar_drift * (elapsed_s > 0.0f ? elapsed_s : 1.0f);
                    for (auto& det : gpu_rf.detections) {
                        det.range_m = std::max(0.0f, det.range_m + dr);
                    }
                }
                last_gpu_radar_frames_[scfg.id] = gpu_rf;
            }
            rf = std::move(gpu_rf);
            rf.header = *hdr_opt;
            traced_on_gpu = true;
            metrics_.RecordSample("sensors.radar.gpu_ms", radar_gpu_ms);
        }
    }
#endif

    if (!traced_on_gpu) {
        rf = it->second.second->Detect(
            *snapshot, *ego_opt, &ActiveRaycastBackend(), &material_db_,
            *hdr_opt, effective_config_.run.seed, &fault_controller_);
    }

    std::vector<uint8_t> payload = SerializeRadarPayload(rf);
    io_bridge_.PublishSamplePayload(scfg.id, payload.size(), &rf.header.lease);

    DeliveredSensorRecord rec{};
    rec.header = rf.header;
    rec.sensor_type = SensorType::kRadar;
    rec.output_kind = StreamOutputKind::kRadar;
    rec.sensor_id = scfg.id;
    rec.payload = std::move(payload);
    rec.radar = std::move(rf);
    RecordDeliveredSample(std::move(rec));
    metrics_.IncrementCounter("sensors.radar.samples");
}

void SimEngineApp::ExecuteImuSensor(const SensorConfig& scfg, uint32_t stream_id,
                                    RationalTime t, uint64_t /*occ_seq*/) {
    auto it = imu_sensors_.find(scfg.id);
    if (it == imu_sensors_.end() || !it->second.second) return;

    auto acq = stream_registry_.BeginAcquisition(scfg.id, t, t);
    auto hdr_opt = stream_registry_.NextPlannedHeader(stream_id, acq);
    if (!hdr_opt.has_value()) return;

    const SampledActorState ego_snap = GetCachedActorState(ego_entity_, t);
    ImuKinematicsInput kin{};
    kin.vehicle_pose_world = ego_snap.pose;
    kin.vehicle_accel_world = ego_snap.acceleration;
    kin.vehicle_angular_vel_world = ego_snap.angular_velocity;

    auto& prev = imu_prev_state_[scfg.id];
    if (prev.valid && t > prev.last_time) {
        double dt = (t - prev.last_time).ToSecondsDouble();
        if (dt > 1e-6) {
            kin.vehicle_angular_accel_world =
                (ego_snap.angular_velocity - prev.last_omega_world) / static_cast<float>(dt);
        }
    }
    prev.valid = true;
    prev.last_time = t;
    prev.last_omega_world = ego_snap.angular_velocity;

    ImuMeasurement m = it->second.second->Measure(
        kin, *hdr_opt, effective_config_.run.seed, &fault_controller_);

    std::vector<uint8_t> payload = SerializeImuPayload(m);
    io_bridge_.PublishSamplePayload(scfg.id, payload.size(), &m.header.lease);

    DeliveredSensorRecord rec{};
    rec.header = m.header;
    rec.sensor_type = SensorType::kImu;
    rec.output_kind = StreamOutputKind::kImu;
    rec.sensor_id = scfg.id;
    rec.payload = std::move(payload);
    rec.imu = std::move(m);
    RecordDeliveredSample(std::move(rec));
    metrics_.IncrementCounter("sensors.imu.samples");
}

void SimEngineApp::ExecuteGnssSensor(const SensorConfig& scfg, uint32_t stream_id,
                                     RationalTime t, uint64_t /*occ_seq*/) {
    auto it = gnss_sensors_.find(scfg.id);
    if (it == gnss_sensors_.end() || !it->second.second) return;

    auto acq = stream_registry_.BeginAcquisition(scfg.id, t, t);
    auto hdr_opt = stream_registry_.NextPlannedHeader(stream_id, acq);
    if (!hdr_opt.has_value()) return;

    const SampledActorState ego_snap = GetCachedActorState(ego_entity_, t);
    GnssInputState gs_in{};
    gs_in.origin = road_network_.Origin();
    gs_in.vehicle_enu_pos_m = {
        ego_snap.pose.translation.x, ego_snap.pose.translation.y, ego_snap.pose.translation.z};
    gs_in.vehicle_orientation_world = ego_snap.pose.rotation;
    gs_in.vehicle_velocity_world = ego_snap.velocity;
    gs_in.vehicle_angular_vel_world = ego_snap.angular_velocity;

    // Query road network tunnel flag for realistic GNSS lock loss / degradation in tunnels.
    RoadQueryResult rq = road_network_.QueryPosition(ego_snap.pose.translation);
    if (const RoadQueryCandidate* best = rq.Best()) {
        gs_in.in_tunnel = best->is_tunnel;
        if (!gs_in.in_tunnel) {
            if (const RoadDefinition* rdef = road_network_.Geometry().FindRoad(best->road_id)) {
                gs_in.in_tunnel = rdef->is_tunnel || (rdef->elevation_level < 0);
            }
        }
    }

    GnssMeasurement m = it->second.second->Measure(
        gs_in, *hdr_opt, effective_config_.run.seed, &fault_controller_);

    std::vector<uint8_t> payload = SerializeGnssPayload(m);
    io_bridge_.PublishSamplePayload(scfg.id, payload.size(), &m.header.lease);

    DeliveredSensorRecord rec{};
    rec.header = m.header;
    rec.sensor_type = SensorType::kGnss;
    rec.output_kind = StreamOutputKind::kGnss;
    rec.sensor_id = scfg.id;
    rec.payload = std::move(payload);
    rec.gnss = std::move(m);
    RecordDeliveredSample(std::move(rec));
    metrics_.IncrementCounter("sensors.gnss.samples");
}

void SimEngineApp::ExecuteGroundTruth(RationalTime t) {
    if (gt_stream_id_ == 0) return;
    // GroundTruth is purely CPU read-only; NEVER mark requires_gpu_completion = true.
    auto snapshot = BuildSnapshotAt(t, /*requires_gpu_completion=*/false);
    if (!snapshot) return;

    auto acq = stream_registry_.BeginAcquisition("ground_truth", t, t);
    auto hdr_opt = stream_registry_.NextPlannedHeader(gt_stream_id_, acq);
    if (!hdr_opt.has_value()) return;

    GroundTruthFrame gt = gt_extractor_.Extract(*snapshot, *hdr_opt, true);
    std::vector<uint8_t> payload = SerializeGroundTruthPayload(gt);

    DeliveredSensorRecord rec{};
    rec.header = gt.header;
    rec.sensor_type = DeliveredSensorRecord::kGroundTruthSensorType;
    rec.output_kind = StreamOutputKind::kGroundTruth;
    rec.is_ground_truth = true;
    rec.sensor_id = "ground_truth";
    rec.payload = std::move(payload);
    rec.ground_truth = std::move(gt);
    RecordDeliveredSample(std::move(rec));
}

// ---------------------------------------------------------------------------
// Stepping & Execution Modes
// ---------------------------------------------------------------------------

AppStepSummary SimEngineApp::FinalizeStepSummary(SimErrorCode code, uint64_t step_idx,
                                                 RationalTime t_start, RationalTime t_end) {
    AppStepSummary summary{};
    summary.code = code;
    summary.error = last_error_;
    summary.step_index = step_idx;
    summary.t_start = t_start;
    summary.t_end = t_end;
    summary.delivered_samples = static_cast<uint32_t>(current_step_samples_.size());
    summary.ego_commits_in_step = current_step_ego_commits_;
    summary.total_ego_commits = total_ego_commits_;
    summary.lidar_scan_completed = current_step_lidar_completed_;
    summary.ego_state_at_step_end = GetCachedActorState(ego_entity_, t_end);
    summary.samples = std::move(current_step_samples_);

    current_step_samples_.clear();
    current_step_ego_commits_ = 0;
    current_step_lidar_completed_ = false;
    last_interval_collisions_.clear();

    metrics_.IncrementCounter("runtime.steps_executed");
    metrics_.SetGauge("runtime.sim_time_s", t_end.ToSecondsDouble());
    metrics_.SetGauge("runtime.rtf", lifecycle_.Clock().RealTimeFactor());
    return summary;
}

void SimEngineApp::RecordReplayStepFrame(uint64_t step_index, RationalTime t) {
    if (traffic_manager_.ActorCount() > 0 && ego_entity_.IsValid() && ego_dynamics_) {
        const auto& st = ego_dynamics_->State();
        TrafficObstacle obs{};
        obs.entity = ego_entity_;
        obs.pose = st.pose_enu;
        obs.velocity = st.velocity_enu;
        obs.speed_mps = static_cast<double>(st.speed_mps);
        traffic_manager_.UpsertExternalObstacle(obs);
    }
    if (!replay_recording_enabled_) {
        return;
    }
    ReplayStepFrame frame{};
    frame.step_index = step_index;
    frame.sim_time = t;
    if (ego_entity_.IsValid() && ego_dynamics_) {
        const auto& st = ego_dynamics_->State();
        ReplayActorPose ep{};
        ep.entity = ego_entity_;
        ep.name = "ego";
        ep.pose = st.pose_enu;
        ep.velocity = st.velocity_enu;
        ep.speed_mps = static_cast<double>(st.speed_mps);
        frame.actor_poses.push_back(std::move(ep));
    }
    for (const auto& [nid, npc] : npcs_) {
        ReplayActorPose np{};
        np.entity = nid;
        np.name = npc.name;
        np.pose = npc.visual.pose;
        np.velocity = npc.visual.velocity;
        np.speed_mps = static_cast<double>(npc.visual.velocity.Length());
        frame.actor_poses.push_back(std::move(np));
    }
    frame.signal_phases[active_traffic_signal_id_] =
        static_cast<uint8_t>(active_traffic_signal_phase_);
    frame.state_digest = frame.ComputeDigest();
    replay_log_.RecordStepFrame(std::move(frame));
}

AppStepSummary SimEngineApp::Step() {
    auto wall_t0 = std::chrono::steady_clock::now();

    current_step_samples_.clear();
    current_step_ego_commits_ = 0;
    current_step_lidar_completed_ = false;
    last_interval_collisions_.clear();

    // Non-blocking async collision tile streaming poll (active in both gs_sim_server & gs_sim_nogpu).
    UpdateCollisionStreamingForEgo();

    const RationalTime t_start = Now();
    const RationalTime step_period =
        effective_config_.run.time.step_period.value_or(RationalTime(1, 30));
    const RationalTime t_end_planned = t_start + step_period;

    if (ego_control_ && effective_config_.run.time.mode == SteppingMode::kSynchronous) {
        ego_control_->BeginSynchronousStep(t_start, t_end_planned);
    }

    StepResult sr = lifecycle_.Step(next_step_request_id_++);
    if (sr.code != SimErrorCode::kOk) {
        last_error_ = lifecycle_.LastErrorMessage();
        return FinalizeStepSummary(sr.code, sr.step_index, t_start, Now());
    }

    // Advance any cross-step LiDAR acquisitions across the step interval (t_start, t_end].
    AdvanceLidarAcquisitions(sr.committed_time);

    // Record bounded deterministic replay frame and keep TrafficManager Ego obstacle synced.
    RecordReplayStepFrame(sr.step_index, sr.committed_time);

    // Advance HIL frame group metadata if cameras are active.
    if (!cameras_.empty()) {
        app::IoFrameGroupInfo fg{};
        io_bridge_.NextHilFrameGroup(&fg);
    }

    auto wall_t1 = std::chrono::steady_clock::now();
    double step_ms = std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();
    metrics_.RecordSample("runtime.step_wall_ms", step_ms);

    return FinalizeStepSummary(SimErrorCode::kOk, sr.step_index, t_start, sr.committed_time);
}

AppStepSummary SimEngineApp::RunAutoInterval() {
    auto wall_t0 = std::chrono::steady_clock::now();

    current_step_samples_.clear();
    current_step_ego_commits_ = 0;
    current_step_lidar_completed_ = false;
    last_interval_collisions_.clear();

    // Non-blocking async collision tile streaming poll (active in both gs_sim_server & gs_sim_nogpu).
    UpdateCollisionStreamingForEgo();

    const RationalTime t_start = Now();
    StepAdvanceResult ar = lifecycle_.ExecuteAutoInterval();
    const uint64_t interval_idx =
        ar.step_or_interval_index != 0u ? ar.step_or_interval_index
                                        : lifecycle_.Scheduler().AutoIntervalIndex();
    if (ar.code != SimErrorCode::kOk) {
        last_error_ = lifecycle_.LastErrorMessage();
        return FinalizeStepSummary(ar.code, interval_idx, t_start, Now());
    }

    AdvanceLidarAcquisitions(ar.interval_end);
    RecordReplayStepFrame(interval_idx, ar.interval_end);

    auto wall_t1 = std::chrono::steady_clock::now();
    double step_ms = std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();
    metrics_.RecordSample("runtime.auto_interval_wall_ms", step_ms);

    return FinalizeStepSummary(SimErrorCode::kOk, interval_idx,
                               ar.interval_start, ar.interval_end);
}

std::vector<AppStepSummary> SimEngineApp::RunSteps(uint32_t num_steps) {
    std::vector<AppStepSummary> out;
    out.reserve(num_steps);
    for (uint32_t i = 0; i < num_steps; ++i) {
        AppStepSummary s = (effective_config_.run.time.mode == SteppingMode::kSynchronous)
                               ? Step()
                               : RunAutoInterval();
        bool ok = (s.code == SimErrorCode::kOk);
        out.push_back(std::move(s));
        if (!ok) break;
    }
    return out;
}

SimErrorCode SimEngineApp::RunUntil(RationalTime target_end) {
    if (effective_config_.run.time.mode == SteppingMode::kSynchronous) {
        while (Now() < target_end) {
            AppStepSummary s = Step();
            if (s.code != SimErrorCode::kOk) return s.code;
        }
        return SimErrorCode::kOk;
    }

    if (lifecycle_.State() != LifecycleState::kRunning) {
        return SimErrorCode::kInvalidState;
    }

    // Route non-synchronous auto intervals through LifecycleController::ExecuteAutoInterval()
    // (never bypassing LifecycleController directly into Scheduler::RunAutoInterval).
    struct ClampGuard {
        std::optional<RationalTime>& clamp;
        ~ClampGuard() { clamp.reset(); }
    } guard{auto_interval_clamp_end_};
    auto_interval_clamp_end_ = target_end;

    while (Now() < target_end) {
        const RationalTime t_start = Now();
        AppStepSummary s = RunAutoInterval();
        if (s.code != SimErrorCode::kOk) {
            return s.code;
        }
        if (s.t_end <= t_start) {
            break;
        }
    }
    return SimErrorCode::kOk;
}

// ---------------------------------------------------------------------------
// Single-Pass Tick Pose Cache & Bounded Retention Buffers
// ---------------------------------------------------------------------------

void SimEngineApp::EnsureTickPoseCache(RationalTime t) const {
    const uint64_t ver = ecs_world_.StateVersion();
    if (tick_pose_cache_.valid &&
        tick_pose_cache_.time == t &&
        tick_pose_cache_.state_version == ver) {
        return;
    }

    tick_pose_cache_.actors.clear();
    tick_pose_cache_.time = t;
    tick_pose_cache_.state_version = ver;
    tick_pose_cache_.has_ego = false;
    tick_pose_cache_.valid = true;

    if (ego_entity_.IsValid()) {
        tick_pose_cache_.ego = SampleActorAt(ego_entity_, t);
        tick_pose_cache_.has_ego = true;
        tick_pose_cache_.actors[PackEntityKey(ego_entity_)] = tick_pose_cache_.ego;
    }
    for (const auto& [nid, npc] : npcs_) {
        (void)npc;
        tick_pose_cache_.actors[PackEntityKey(nid)] = SampleActorAt(nid, t);
    }
}

void SimEngineApp::InvalidateTickPoseCache() {
    tick_pose_cache_.valid = false;
}

SampledActorState SimEngineApp::GetCachedActorState(EntityId id, RationalTime t) const {
    EnsureTickPoseCache(t);
    auto it = tick_pose_cache_.actors.find(PackEntityKey(id));
    if (it != tick_pose_cache_.actors.end()) {
        return it->second;
    }
    return SampleActorAt(id, t);
}

void SimEngineApp::RecordDeliveredSample(DeliveredSensorRecord&& rec) {
    ++total_delivered_samples_count_;
    // SharedPayloadBuffer copy is O(1) refcount increment (zero camera byte copy).
    current_step_samples_.push_back(rec);

    if (options_.max_retained_samples > 0u) {
        while (all_delivered_samples_ring_.size() >= options_.max_retained_samples) {
            all_delivered_samples_ring_.pop_front();
        }
    }
    all_delivered_samples_ring_.push_back(std::move(rec));
    if (!all_delivered_samples_dirty_) {
        all_delivered_samples_cache_.clear();
        all_delivered_samples_dirty_ = true;
    }
}

void SimEngineApp::RecordEgoTrajectoryPoint(const ActorTrajectoryPoint& pt) {
    if (options_.max_retained_trajectory_points > 0u) {
        while (ego_trajectory_ring_.size() >= options_.max_retained_trajectory_points) {
            ego_trajectory_ring_.pop_front();
        }
    }
    ego_trajectory_ring_.push_back(pt);
    if (!ego_trajectory_dirty_) {
        ego_trajectory_cache_.clear();
        ego_trajectory_dirty_ = true;
    }
}

void SimEngineApp::RecordActorTrajectoryPoint(EntityId id, const ActorTrajectoryPoint& pt) {
    auto& ring = actor_trajectories_ring_[id];
    if (options_.max_retained_trajectory_points > 0u) {
        while (ring.size() >= options_.max_retained_trajectory_points) {
            ring.pop_front();
        }
    }
    ring.push_back(pt);
}

void SimEngineApp::RecordChassisSample(ChassisSample&& sample) {
    if (options_.max_retained_trajectory_points > 0u) {
        while (chassis_samples_ring_.size() >= options_.max_retained_trajectory_points) {
            chassis_samples_ring_.pop_front();
        }
    }
    chassis_samples_ring_.push_back(std::move(sample));
    if (!chassis_samples_dirty_) {
        chassis_samples_cache_.clear();
        chassis_samples_dirty_ = true;
    }
}

void SimEngineApp::RecordLidarScan(LidarScanOutput&& scan) {
    if (options_.max_retained_trajectory_points > 0u) {
        while (lidar_scans_ring_.size() >= options_.max_retained_trajectory_points) {
            lidar_scans_ring_.pop_front();
        }
    }
    lidar_scans_ring_.push_back(std::move(scan));
    if (!lidar_scans_dirty_) {
        lidar_scans_cache_.clear();
        lidar_scans_dirty_ = true;
    }
}

void SimEngineApp::ClearRetainedBuffers() {
    total_delivered_samples_count_ = 0;
    all_delivered_samples_ring_.clear();
    all_delivered_samples_cache_.clear();
    all_delivered_samples_dirty_ = false;

    chassis_samples_ring_.clear();
    chassis_samples_cache_.clear();
    chassis_samples_dirty_ = false;

    lidar_scans_ring_.clear();
    lidar_scans_cache_.clear();
    lidar_scans_dirty_ = false;

    ego_trajectory_ring_.clear();
    ego_trajectory_cache_.clear();
    ego_trajectory_dirty_ = false;
    actor_trajectories_ring_.clear();
}

const std::vector<DeliveredSensorRecord>& SimEngineApp::AllDeliveredSamples() const {
    if (all_delivered_samples_dirty_) {
        all_delivered_samples_cache_.assign(
            all_delivered_samples_ring_.begin(), all_delivered_samples_ring_.end());
        all_delivered_samples_dirty_ = false;
    }
    return all_delivered_samples_cache_;
}

const std::vector<ActorTrajectoryPoint>& SimEngineApp::EgoTrajectory() const {
    if (ego_trajectory_dirty_) {
        ego_trajectory_cache_.assign(ego_trajectory_ring_.begin(), ego_trajectory_ring_.end());
        ego_trajectory_dirty_ = false;
    }
    return ego_trajectory_cache_;
}

const std::vector<ChassisSample>& SimEngineApp::ChassisSamples() const {
    if (chassis_samples_dirty_) {
        chassis_samples_cache_.assign(chassis_samples_ring_.begin(), chassis_samples_ring_.end());
        chassis_samples_dirty_ = false;
    }
    return chassis_samples_cache_;
}

const std::vector<LidarScanOutput>& SimEngineApp::LidarScans() const {
    if (lidar_scans_dirty_) {
        lidar_scans_cache_.assign(lidar_scans_ring_.begin(), lidar_scans_ring_.end());
        lidar_scans_dirty_ = false;
    }
    return lidar_scans_cache_;
}

// ---------------------------------------------------------------------------
// Read-Only State Sampling, Snapshot Building, and Helpers
// ---------------------------------------------------------------------------

SampledActorState SimEngineApp::SampleActorAt(EntityId id, RationalTime t) const {
    const auto& scfg = effective_config_.engine.state_sampling;
    StateSamplePolicy policy{};
    policy.mode = effective_config_.engine.state_sampling_mode;
    policy.on_unavailable = effective_config_.engine.on_unavailable;
    policy.position_interp = (scfg.interpolation_position == "linear")
                                 ? PositionInterpMethod::kLinear
                                 : PositionInterpMethod::kHermite;
    policy.extrapolation_model = (scfg.extrapolation_model == "constant_acceleration")
                                     ? ExtrapolationModel::kConstantAcceleration
                                     : ExtrapolationModel::kConstantVelocity;
    policy.max_horizon_ms =
        scfg.extrapolation_max_horizon_ms > 0.0 ? scfg.extrapolation_max_horizon_ms : 8.0;
    for (const auto& [gname, gcfg] : scfg.groups) {
        (void)gname;
        for (const auto& [role, h_ms] : gcfg.max_horizon_ms_by_role) {
            policy.max_horizon_ms_by_role[role] = h_ms;
        }
    }

    SampledActorState res = sampling_service_.SampleAt(id, t, policy);
    if (res.IsAvailable()) {
        return res;
    }

    // Analytic segment priority (docs/operations.md): e.g. builtin/constant_velocity evaluates
    // exact displacement at 1/30 s without waiting for the 40 ms discrete commit.
    if (id == ego_entity_ && ego_dynamics_ && ego_dynamics_->ProvidesAnalyticSegments()) {
        const auto& st = ego_dynamics_->State();
        double dt = (t - ego_last_commit_time_).ToSecondsDouble();
        SampledActorState analytic{};
        analytic.entity = ego_entity_;
        analytic.status = SampleStatus::kAvailable;
        analytic.eval_method = SampleEvalMethod::kAnalytic;
        analytic.target_time = t;
        analytic.source_time_start = ego_last_commit_time_;
        analytic.source_time_end = t;
        analytic.pose = st.pose_enu;
        analytic.pose.translation = {
            static_cast<float>(static_cast<double>(st.pose_enu.translation.x) +
                               static_cast<double>(st.velocity_enu.x) * dt),
            static_cast<float>(static_cast<double>(st.pose_enu.translation.y) +
                               static_cast<double>(st.velocity_enu.y) * dt),
            static_cast<float>(static_cast<double>(st.pose_enu.translation.z) +
                               static_cast<double>(st.velocity_enu.z) * dt),
        };
        analytic.velocity = st.velocity_enu;
        analytic.acceleration = st.acceleration_enu;
        analytic.angular_velocity = st.angular_velocity_radps;
        analytic.steering_angle_rad = st.steering_wheel_angle_rad;
        analytic.cumulative_wheel_angle_rad = st.cumulative_wheel_angle_rad;
        analytic.discrete_state = BuildDiscreteState(ego_entity_);
        return analytic;
    }

    // Analytic NPC models (Parametric / Trajectory / Static) support pure const SampleAt.
    auto nit = npcs_.find(id);
    if (nit != npcs_.end() && nit->second.model) {
        SampledActorState npc_s = nit->second.model->SampleAt(t, policy);
        if (npc_s.IsAvailable()) {
            return npc_s;
        }
    }

    // Honor configured sampling mode & on_unavailable policy honestly:
    // NEVER silently downgrade kInterpolate to hardcoded 50 ms extrapolation!
    if (res.status == SampleStatus::kWaitingForFutureState) {
        if (policy.on_unavailable == OnUnavailablePolicy::kHoldLast) {
            StateSamplePolicy latest = policy;
            latest.mode = StateSamplingMode::kLatest;
            return sampling_service_.SampleAt(id, t, latest);
        }
        // Preserve honest kWaitingForFutureState status while populating last known pose for
        // non-origin diagnostic display.
        StateSamplePolicy latest = policy;
        latest.mode = StateSamplingMode::kLatest;
        SampledActorState fallback = sampling_service_.SampleAt(id, t, latest);
        if (fallback.IsAvailable()) {
            res.pose = fallback.pose;
            res.velocity = fallback.velocity;
            res.acceleration = fallback.acceleration;
            res.angular_velocity = fallback.angular_velocity;
            res.steering_angle_rad = fallback.steering_angle_rad;
            res.cumulative_wheel_angle_rad = fallback.cumulative_wheel_angle_rad;
            res.discrete_state = fallback.discrete_state;
        }
    }

    return res;
}

std::shared_ptr<const WorldSnapshot> SimEngineApp::BuildSnapshotAt(
    RationalTime t, bool requires_gpu_completion) {
    // Reuse an existing live snapshot at the exact same (run_batch, sample_time, state_version)
    // for read-only CPU/synchronous consumers to avoid duplicate snapshot builds & pool churn.
    if (!requires_gpu_completion) {
        auto shared = snapshot_pool_.FindShared(
            RunBatch(), t, ecs_world_.StateVersion(), /*policy_version=*/1u,
            /*material_version=*/1u);
        if (shared) {
            return shared;
        }
    }

    // Share one per-timestamp sampled actor pose table across NpcLodManager, BuildSnapshotAt,
    // and UpdatePhotorealDynamicInstances.
    EnsureTickPoseCache(t);

    WorldSnapshotData data{};
    data.run_batch = RunBatch();
    data.sample_time = t;
    data.state_version = ecs_world_.StateVersion();
    data.material_version = 1;
    data.origin = road_network_.Origin();
    data.environment_state = weather_system_.GlobalSurfaceState();
    data.actors.reserve(static_props_.size() + npcs_.size() + 1u);

    // Add all static props.
    for (EntityId sid : static_props_) {
        const auto* tf = ecs_world_.Transforms().Get(sid);
        const auto* mesh = ecs_world_.Meshes().Get(sid);
        const auto* mat = ecs_world_.Materials().Get(sid);
        const auto* sem = ecs_world_.Semantics().Get(sid);
        const auto* col = ecs_world_.Collisions().Get(sid);
        if (!tf || !mesh) continue;
        ActorSnapshot a{};
        a.entity = sid;
        a.name = sem ? sem->name : "static";
        a.mesh_id = mesh->mesh_id;
        a.material = mat ? mat->material : MaterialHandle{BuiltinMaterialId::kConcrete, 1};
        a.semantic_class_id = sem ? sem->semantic_class_id : 0u;
        a.pose = tf->pose;
        a.half_extents = col ? col->half_extents : Vec3f{1.0f, 1.0f, 1.0f};
        a.is_static = true;
        a.is_ego = false;
        a.valid = true;
        data.actors.push_back(std::move(a));
    }

    // Add Ego (reused from single-pass tick pose cache at t).
    if (ego_entity_.IsValid()) {
        const SampledActorState es = GetCachedActorState(ego_entity_, t);
        ActorSnapshot a{};
        a.entity = ego_entity_;
        a.name = effective_config_.rig.ego.id.empty() ? "ego" : effective_config_.rig.ego.id;
        a.mesh_id = BuiltinMeshId::kSedanVehicle;
        a.material = {BuiltinMaterialId::kCarPaint, 1};
        a.semantic_class_id = SemanticClassId::kVehicle;
        a.pose = es.pose;
        a.velocity = es.velocity;
        a.acceleration = es.acceleration;
        a.angular_velocity = es.angular_velocity;
        a.half_extents = {2.25f, 0.95f, 0.75f};
        a.steering_angle_rad = es.steering_angle_rad;
        a.cumulative_wheel_angle_rad = es.cumulative_wheel_angle_rad;
        a.lighting_mask = es.discrete_state.lighting_mask;
        a.is_ego = true;
        a.is_static = false;
        a.valid = es.IsAvailable();
        data.actors.push_back(std::move(a));
    }

    // Add NPCs (reused from single-pass tick pose cache at t).
    for (const auto& [nid, npc] : npcs_) {
        const SampledActorState ns = GetCachedActorState(nid, t);
        ActorSnapshot a = npc.visual;
        a.entity = nid;
        a.pose = ns.pose;
        a.velocity = ns.velocity;
        a.acceleration = ns.acceleration;
        a.angular_velocity = ns.angular_velocity;
        a.valid = ns.IsAvailable();
        data.actors.push_back(std::move(a));
    }

    return snapshot_pool_.Publish(std::move(data),
                                  /*requires_gpu_completion=*/requires_gpu_completion && vulkan_active_);
}

std::vector<ActorTrajectoryPoint> SimEngineApp::ActorTrajectory(EntityId id) const {
    auto it = actor_trajectories_ring_.find(id);
    if (it == actor_trajectories_ring_.end()) {
        return {};
    }
    return std::vector<ActorTrajectoryPoint>(it->second.begin(), it->second.end());
}

const IRaycastBackend& SimEngineApp::ActiveRaycastBackend() const {
#ifdef GS_ENABLE_VULKAN
    if (vulkan_active_ && vulkan_renderer_) {
        return vulkan_renderer_->RaycastBackend();
    }
#endif
    return jolt_raycast_adapter_;
}

void SimEngineApp::SyncRaycastPose(EntityId entity, const Transform3f& pose) {
#ifdef GS_ENABLE_VULKAN
    if (vulkan_active_ && vulkan_renderer_) {
        vulkan_renderer_->RaycastBackend().SetInstancePose(entity, pose);
    }
#else
    (void)entity;
    (void)pose;
#endif
}

DiscreteActorState SimEngineApp::BuildDiscreteState(EntityId entity) const {
    DiscreteActorState ds{};
    ds.alive = ecs_world_.IsAlive(entity);
    if (const auto* mesh = ecs_world_.Meshes().Get(entity)) ds.mesh_id = mesh->mesh_id;
    if (const auto* mat = ecs_world_.Materials().Get(entity)) ds.material = mat->material;
    if (const auto* sem = ecs_world_.Semantics().Get(entity)) {
        ds.semantic_class_id = sem->semantic_class_id;
        ds.name = sem->name;
    }
    if (const auto* col = ecs_world_.Collisions().Get(entity)) ds.half_extents = col->half_extents;
    if (const auto* dyn = ecs_world_.Dynamics().Get(entity)) {
        ds.is_ego = dyn->is_ego;
        ds.is_static = dyn->is_static;
    }
    if (entity == ego_entity_ && ego_dynamics_) {
        const auto& st = ego_dynamics_->State();
        ds.lighting_mask = st.actual_lighting_mask;
        ds.gear = st.actual_gear;
        ds.parking_brake_engaged = st.parking_brake_engaged;
    }
    return ds;
}

void SimEngineApp::RefreshEcsFromEgoState() {
    if (!ego_dynamics_ || !ego_entity_.IsValid()) return;
    const auto& st = ego_dynamics_->State();
    if (auto* tf = ecs_world_.Transforms().Get(ego_entity_)) {
        tf->pose = st.pose_enu;
    }
    if (auto* dyn = ecs_world_.Dynamics().Get(ego_entity_)) {
        dyn->velocity = st.velocity_enu;
        dyn->acceleration = st.acceleration_enu;
        dyn->angular_velocity = st.angular_velocity_radps;
        dyn->steering_angle_rad = st.steering_wheel_angle_rad;
        dyn->cumulative_wheel_angle_rad = st.cumulative_wheel_angle_rad;
    }
    if (auto* ctrl = ecs_world_.Controllers().Get(ego_entity_)) {
        ctrl->lighting_mask = st.actual_lighting_mask;
        ctrl->gear = st.actual_gear;
        ctrl->parking_brake_engaged = st.parking_brake_engaged;
    }
}

void SimEngineApp::RefreshEcsFromNpc(const NpcRuntime& npc) {
    EntityId eid = npc.ecs_entity.IsValid() ? npc.ecs_entity : npc.entity;
    if (!eid.IsValid() || !ecs_world_.IsAlive(eid)) return;
    if (auto* tf = ecs_world_.Transforms().Get(eid)) {
        tf->pose = npc.visual.pose;
    }
    if (auto* dyn = ecs_world_.Dynamics().Get(eid)) {
        dyn->velocity = npc.visual.velocity;
        dyn->acceleration = npc.visual.acceleration;
        dyn->angular_velocity = npc.visual.angular_velocity;
    }
}

void SimEngineApp::ReanchorNpcModelAt(NpcRuntime& npc,
                                      RationalTime t_anchor,
                                      const Transform3f& pose,
                                      const Vec3f& vel,
                                      const Vec3f& ang_vel) {
    if (!npc.model) return;
    const MotionModelKind kind = npc.model->Kind();
    RationalTime period = npc.model->UpdatePeriod();
    if (period <= RationalTime(0, 1)) {
        period = RationalTime::FromRateHz(40);
    }
    const double speed = static_cast<double>(vel.Length());
    const double f_min_hz = npc_lod_manager_.FMinHz();

    switch (kind) {
        case MotionModelKind::kStatic: {
            npc.model = std::make_unique<StaticMotionModel>(npc.entity, pose, t_anchor);
            break;
        }
        case MotionModelKind::kParametric: {
            auto m = std::make_unique<ParametricMotionModel>(npc.entity, pose, speed, period);
            if (t_anchor > RationalTime(0, 1)) {
                m->AdvanceTo(t_anchor);
                m->SetUpdatePeriod(period, t_anchor, f_min_hz);
            }
            m->CommitSolvedState(pose, vel, ang_vel);
            npc.model = std::move(m);
            break;
        }
        case MotionModelKind::kKinematic: {
            const bool allow_split = npc.model->SupportsSplitStep();
            auto m = std::make_unique<KinematicMotionModel>(
                npc.entity, pose, speed, period, allow_split);
            if (t_anchor > RationalTime(0, 1)) {
                m->AdvanceTo(t_anchor);
                m->SetUpdatePeriod(period, t_anchor, f_min_hz);
            }
            m->CommitSolvedState(pose, vel, ang_vel);
            npc.model = std::move(m);
            break;
        }
        case MotionModelKind::kExternal: {
            auto m = std::make_unique<ExternalMotionModel>(npc.entity, pose, vel, period);
            if (t_anchor > RationalTime(0, 1)) {
                m->AdvanceTo(t_anchor);
                m->SetUpdatePeriod(period, t_anchor, f_min_hz);
            }
            m->CommitSolvedState(pose, vel, ang_vel);
            npc.model = std::move(m);
            break;
        }
        case MotionModelKind::kDynamic: {
            auto dyn_inner = std::make_unique<KinematicBicycleModel>(
                npc.entity, pose, static_cast<float>(speed), options_.bicycle_params);
            auto m = std::make_unique<DynamicMotionModel>(
                npc.entity, std::move(dyn_inner), period);
            if (t_anchor > RationalTime(0, 1)) {
                m->AdvanceTo(t_anchor);
                m->SetUpdatePeriod(period, t_anchor, f_min_hz);
            }
            m->CommitSolvedState(pose, vel, ang_vel);
            npc.model = std::move(m);
            break;
        }
        case MotionModelKind::kTrajectory: {
            npc.model->AdvanceTo(t_anchor);
            npc.model->SetUpdatePeriod(period, t_anchor, f_min_hz);
            npc.model->CommitSolvedState(pose, vel, ang_vel);
            break;
        }
    }
}

bool SimEngineApp::SaveMetricsJson(const std::string& path, std::string* error_out) const {
    fs::path p(path);
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(path);
    if (!ofs.is_open()) {
        if (error_out) *error_out = "Failed to open metrics output file: " + path;
        return false;
    }
    ofs << ExportMetricsJson() << "\n";
    return ofs.good();
}

// ---------------------------------------------------------------------------
// Built-in 1 km x 1 km Stress Scene Benchmark
// (100 dynamic vehicles + 100 parked vehicles + 50 pedestrians +
//  200 buildings + 1,000 trees + 2,000 roadside props + 11 cameras)
// ---------------------------------------------------------------------------

StressBenchmarkResult SimEngineApp::RunStressBenchmark(const StressBenchmarkConfig& cfg) {
    StressBenchmarkResult res{};
    res.dynamic_vehicles = cfg.num_dynamic_vehicles;
    res.parked_vehicles = cfg.num_parked_vehicles;
    res.pedestrians = cfg.num_pedestrians;
    res.total_actors = cfg.num_dynamic_vehicles + cfg.num_parked_vehicles + cfg.num_pedestrians;
    res.buildings = cfg.num_buildings;
    res.trees = cfg.num_trees;
    res.roadside_props = cfg.num_roadside_props;
    res.camera_count = cfg.num_cameras;

    MetricsRegistry metrics(4096);
    MeshAssetLibrary mesh_lib(true);
    MaterialDatabase mat_db(true);

    struct StressActor {
        ActorSnapshot snap{};
        std::unique_ptr<IMotionModel> model;
    };

    const size_t total_expected =
        static_cast<size_t>(res.total_actors) + cfg.num_buildings + cfg.num_trees +
        cfg.num_roadside_props + 16u;
    std::vector<StressActor> actors;
    actors.reserve(total_expected);

    uint32_t next_id = 1;

    // 1 km x 1 km static road tiles covering [-500, 500] m x [-500, 500] m.
    for (int gx = -500; gx < 500; gx += 100) {
        StressActor road{};
        road.snap.entity = {next_id++, 1};
        road.snap.name = "stress_road_" + std::to_string(gx);
        road.snap.mesh_id = BuiltinMeshId::kRoadSegment;
        road.snap.material = {BuiltinMaterialId::kAsphalt, 1};
        road.snap.semantic_class_id = SemanticClassId::kRoad;
        road.snap.pose = Transform3f{{static_cast<float>(gx), 0.0f, 0.0f}, Quatf::Identity()};
        road.snap.half_extents = {50.0f, 12.0f, 0.1f};
        road.snap.is_static = true;
        actors.push_back(std::move(road));
    }

    DeterministicRng rng(cfg.seed, DeterministicRng::HashString("stress_1km"), 1, 0);

    // 200 buildings lining the 1 km x 1 km urban grid (performance-budget.md).
    for (uint32_t i = 0; i < cfg.num_buildings; ++i) {
        EntityId eid{next_id++, 1};
        float x = (i < 40) ? (-100.0f + static_cast<float>(i / 2) * 20.0f)
                           : static_cast<float>(-480.0 + rng.NextUniform01() * 960.0);
        float y = (i < 40) ? ((i % 2 == 0) ? 24.0f : -24.0f)
                           : static_cast<float>(-480.0 + rng.NextUniform01() * 960.0);
        if (std::abs(y) < 14.0f) y = (y >= 0.0f ? 22.0f : -22.0f);

        StressActor a{};
        a.snap.entity = eid;
        a.snap.name = "bldg_" + std::to_string(i);
        a.snap.mesh_id = BuiltinMeshId::kBuilding;
        a.snap.material = {BuiltinMaterialId::kConcrete, 1};
        a.snap.semantic_class_id = SemanticClassId::kBuilding;
        a.snap.pose = Transform3f{{x, y, 0.0f}, Quatf::Identity()};
        a.snap.half_extents = {8.0f, 7.0f, 10.0f};
        a.snap.is_static = true;
        actors.push_back(std::move(a));
    }

    // 1,000 trees distributed across boulevards and blocks.
    for (uint32_t i = 0; i < cfg.num_trees; ++i) {
        EntityId eid{next_id++, 1};
        float x = (i < 80) ? (-80.0f + static_cast<float>(i / 2) * 10.0f)
                           : static_cast<float>(-490.0 + rng.NextUniform01() * 980.0);
        float y = (i < 80) ? ((i % 2 == 0) ? 13.5f : -13.5f)
                           : static_cast<float>(-490.0 + rng.NextUniform01() * 980.0);
        if (std::abs(y) < 11.0f) y = (y >= 0.0f ? 13.5f : -13.5f);

        StressActor a{};
        a.snap.entity = eid;
        a.snap.name = "tree_" + std::to_string(i);
        a.snap.mesh_id = BuiltinMeshId::kTrafficSign;  // Lightweight static foliage proxy
        a.snap.material = {BuiltinMaterialId::kVegetation, 1};
        a.snap.semantic_class_id = SemanticClassId::kVegetation;
        a.snap.pose = Transform3f{{x, y, 0.0f}, Quatf::Identity()};
        a.snap.half_extents = {1.5f, 1.5f, 4.0f};
        a.snap.is_static = true;
        actors.push_back(std::move(a));
    }

    // 2,000 roadside props (traffic signs, curbs, guardrails, street furniture).
    for (uint32_t i = 0; i < cfg.num_roadside_props; ++i) {
        EntityId eid{next_id++, 1};
        float x = (i < 120) ? (-60.0f + static_cast<float>(i / 2) * 6.0f)
                            : static_cast<float>(-495.0 + rng.NextUniform01() * 990.0);
        float y = (i < 120) ? ((i % 2 == 0) ? 10.5f : -10.5f)
                            : static_cast<float>(-495.0 + rng.NextUniform01() * 990.0);

        const uint32_t kind = i % 3u;
        StressActor a{};
        a.snap.entity = eid;
        a.snap.name = "prop_" + std::to_string(i);
        a.snap.mesh_id = (kind == 0u) ? BuiltinMeshId::kTrafficSign
                         : (kind == 1u) ? BuiltinMeshId::kCurb
                                        : BuiltinMeshId::kGuardrail;
        a.snap.material = (kind == 0u)
                              ? MaterialHandle{BuiltinMaterialId::kRetroreflectiveSign, 1}
                              : MaterialHandle{BuiltinMaterialId::kConcrete, 1};
        a.snap.semantic_class_id = (kind == 0u) ? SemanticClassId::kTrafficSign
                                   : (kind == 1u) ? SemanticClassId::kCurb
                                                  : SemanticClassId::kGuardrail;
        a.snap.pose = Transform3f{{x, y, 0.0f}, Quatf::Identity()};
        a.snap.half_extents = (kind == 0u) ? Vec3f{0.3f, 0.3f, 1.5f}
                              : (kind == 1u) ? Vec3f{2.0f, 0.25f, 0.15f}
                                             : Vec3f{2.5f, 0.2f, 0.5f};
        a.snap.is_static = true;
        actors.push_back(std::move(a));
    }

    // 100 dynamic vehicles spread across 1 km x 1 km (with dense cluster near ego for camera hits).
    for (uint32_t i = 0; i < cfg.num_dynamic_vehicles; ++i) {
        EntityId eid{next_id++, 1};
        float x = (i < 30) ? (12.0f + static_cast<float>(i) * 8.0f)
                           : static_cast<float>(-480.0 + rng.NextUniform01() * 960.0);
        float y = (i < 30) ? (static_cast<float>(static_cast<int>(i % 4) - 2) * 3.75f)
                           : static_cast<float>(-480.0 + rng.NextUniform01() * 960.0);
        float speed = static_cast<float>(8.0 + rng.NextUniform01() * 14.0);

        StressActor a{};
        a.snap.entity = eid;
        a.snap.name = "dyn_veh_" + std::to_string(i);
        a.snap.mesh_id = BuiltinMeshId::kSedanVehicle;
        a.snap.material = {BuiltinMaterialId::kCarPaint, 1};
        a.snap.semantic_class_id = SemanticClassId::kVehicle;
        a.snap.pose = Transform3f{{x, y, 0.0f}, Quatf::Identity()};
        a.snap.velocity = {speed, 0.0f, 0.0f};
        a.snap.half_extents = {2.25f, 0.95f, 0.75f};
        a.snap.is_static = false;
        a.model = std::make_unique<ParametricMotionModel>(
            eid, a.snap.pose, static_cast<double>(speed), RationalTime::FromRateHz(40));
        actors.push_back(std::move(a));
    }

    // 100 parked vehicles across 1 km x 1 km.
    for (uint32_t i = 0; i < cfg.num_parked_vehicles; ++i) {
        EntityId eid{next_id++, 1};
        float x = (i < 20) ? (-30.0f + static_cast<float>(i) * 10.0f)
                           : static_cast<float>(-480.0 + rng.NextUniform01() * 960.0);
        float y = (i < 20) ? ((i % 2 == 0) ? 9.5f : -9.5f)
                           : static_cast<float>(-480.0 + rng.NextUniform01() * 960.0);

        StressActor a{};
        a.snap.entity = eid;
        a.snap.name = "parked_veh_" + std::to_string(i);
        a.snap.mesh_id = BuiltinMeshId::kSedanVehicle;
        a.snap.material = {BuiltinMaterialId::kCarPaint, 1};
        a.snap.semantic_class_id = SemanticClassId::kVehicle;
        a.snap.pose = Transform3f{{x, y, 0.0f}, Quatf::Identity()};
        a.snap.half_extents = {2.25f, 0.95f, 0.75f};
        a.snap.is_static = true;
        a.model = std::make_unique<StaticMotionModel>(eid, a.snap.pose);
        actors.push_back(std::move(a));
    }

    // 50 pedestrians across 1 km x 1 km.
    for (uint32_t i = 0; i < cfg.num_pedestrians; ++i) {
        EntityId eid{next_id++, 1};
        float x = (i < 15) ? (10.0f + static_cast<float>(i) * 7.0f)
                           : static_cast<float>(-480.0 + rng.NextUniform01() * 960.0);
        float y = (i < 15) ? ((i % 2 == 0) ? 7.5f : -7.5f)
                           : static_cast<float>(-480.0 + rng.NextUniform01() * 960.0);
        float speed = static_cast<float>(1.1 + rng.NextUniform01() * 0.7);

        StressActor a{};
        a.snap.entity = eid;
        a.snap.name = "ped_" + std::to_string(i);
        a.snap.mesh_id = BuiltinMeshId::kPedestrian;
        a.snap.material = {BuiltinMaterialId::kPedestrianRubber, 1};
        a.snap.semantic_class_id = SemanticClassId::kPedestrian;
        a.snap.pose = Transform3f{{x, y, 0.0f}, Quatf::Identity()};
        a.snap.velocity = {speed, 0.0f, 0.0f};
        a.snap.half_extents = {0.35f, 0.35f, 0.85f};
        a.snap.is_static = false;
        a.model = std::make_unique<ParametricMotionModel>(
            eid, a.snap.pose, static_cast<double>(speed), RationalTime::FromRateHz(40));
        actors.push_back(std::move(a));
    }

    res.total_scene_instances = static_cast<uint32_t>(actors.size());

#ifdef GS_ENABLE_VULKAN
    // Use real GpuScene (MeshTable + InstanceTable + MaterialTable) + MultiViewCuller (32-bit masks).
    res.benchmark_scope = "cpu_motion_plus_gpu_scene_multiview_culling_no_pixel_shading";
    MeshTable mesh_table;
    for (uint32_t mid : {BuiltinMeshId::kRoadSegment, BuiltinMeshId::kSedanVehicle,
                         BuiltinMeshId::kPedestrian, BuiltinMeshId::kBuilding,
                         BuiltinMeshId::kTrafficSign, BuiltinMeshId::kCurb,
                         BuiltinMeshId::kGuardrail}) {
        if (const MeshAsset* ma = mesh_lib.FindById(mid)) {
            mesh_table.RegisterOrUpdateMesh(*ma);
        }
    }
    InstanceTable instance_table(/*reclaim_delay_frames=*/2);
    MultiViewCuller culler;

    // Build 11 cameras (7 perspective + 4 fisheye surround).
    std::vector<ViewDescriptor> views(cfg.num_cameras);
    for (uint32_t v = 0; v < cfg.num_cameras; ++v) {
        views[v].view_index = v;
        views[v].camera_id = "stress_cam_" + std::to_string(v);
        views[v].projection_kind = (v < 7) ? CameraProjectionKind::kPerspective
                                           : CameraProjectionKind::kFisheye;
        float yaw = (v < 7) ? (static_cast<float>(static_cast<int>(v) - 3) * 0.45f)
                            : (static_cast<float>(v - 7) * 0.5f * kPiF);
        views[v].t_world_cam = MakeForwardCameraExtrinsics({0.0f, 0.0f, 1.6f}, yaw);
        views[v].intrinsics = {640, 360, 360.0f, 360.0f, 319.5f, 179.5f, 0.0f};
        views[v].max_fov_rad = 190.0f * kPiF / 180.0f;
        views[v].z_near = 0.2f;
        views[v].z_far = 500.0f;
    }

    double total_step_ms = 0.0;
    double total_cull_ms = 0.0;
    MultiViewCullOutput last_cull{};

    for (uint32_t step = 1; step <= cfg.steps; ++step) {
        auto t0 = std::chrono::steady_clock::now();
        RationalTime sim_t(static_cast<int64_t>(step), 30);

        for (auto& a : actors) {
            if (a.model && !a.snap.is_static) {
                MotionSegment seg = a.model->AdvanceTo(sim_t);
                a.snap.pose = seg.pose_end;
                a.snap.velocity = seg.vel_end;
            }
            instance_table.UpsertInstance(a.snap, mesh_table, 1);
        }

        // Advance ego cameras at 10 m/s East.
        float ego_x = 10.0f * static_cast<float>(sim_t.ToSecondsDouble());
        for (uint32_t v = 0; v < cfg.num_cameras; ++v) {
            views[v].t_world_cam.translation.x = ego_x;
        }

        auto c0 = std::chrono::steady_clock::now();
        last_cull = culler.Cull(instance_table, mesh_table, views);
        auto c1 = std::chrono::steady_clock::now();

        double step_ms = std::chrono::duration<double, std::milli>(c1 - t0).count();
        double cull_ms = std::chrono::duration<double, std::milli>(c1 - c0).count();
        total_step_ms += step_ms;
        total_cull_ms += cull_ms;

        metrics.RecordSample("stress.step_ms", step_ms);
        metrics.RecordSample("stress.cull_ms", cull_ms);
        metrics.RecordSample("stress.visible_instances",
                             static_cast<double>(last_cull.total_visible_instances_union));
        metrics.RecordSample("stress.draw_calls", static_cast<double>(last_cull.total_draw_calls));
        metrics.RecordSample("stress.triangles", static_cast<double>(last_cull.total_triangles));
    }

    uint32_t non_zero_masks = 0;
    if (!last_cull.batches.empty()) {
        for (uint32_t mask : last_cull.batches[0].instance_camera_masks) {
            if (mask != 0u) ++non_zero_masks;
        }
    }

    res.ok = last_cull.ok;
    res.used_vulkan_culler = true;
    res.steps_executed = cfg.steps;
    res.total_visible_instances_union = last_cull.total_visible_instances_union;
    res.total_draw_calls = last_cull.total_draw_calls;
    res.total_triangles = last_cull.total_triangles;
    res.non_zero_camera_masks = non_zero_masks;
    res.avg_step_ms = cfg.steps > 0 ? total_step_ms / cfg.steps : 0.0;
    res.avg_cull_ms = cfg.steps > 0 ? total_cull_ms / cfg.steps : 0.0;
#else
    // Strictly no-GPU CPU 32-bit multi-camera visibility mask culling fallback.
    res.benchmark_scope = "cpu_motion_plus_cpu_multiview_culling_nogpu";
    std::vector<Transform3f> cam_poses(cfg.num_cameras);
    for (uint32_t v = 0; v < cfg.num_cameras; ++v) {
        float yaw = (v < 7) ? (static_cast<float>(static_cast<int>(v) - 3) * 0.45f)
                            : (static_cast<float>(v - 7) * 0.5f * kPiF);
        cam_poses[v] = MakeForwardCameraExtrinsics({0.0f, 0.0f, 1.6f}, yaw);
    }

    double total_step_ms = 0.0;
    double total_cull_ms = 0.0;
    uint64_t visible_union = 0;
    uint64_t draw_calls = 0;
    uint32_t non_zero_masks = 0;

    for (uint32_t step = 1; step <= cfg.steps; ++step) {
        auto t0 = std::chrono::steady_clock::now();
        RationalTime sim_t(static_cast<int64_t>(step), 30);

        for (auto& a : actors) {
            if (a.model && !a.snap.is_static) {
                MotionSegment seg = a.model->AdvanceTo(sim_t);
                a.snap.pose = seg.pose_end;
                a.snap.velocity = seg.vel_end;
            }
        }

        float ego_x = 10.0f * static_cast<float>(sim_t.ToSecondsDouble());
        auto c0 = std::chrono::steady_clock::now();
        visible_union = 0;
        draw_calls = 0;
        non_zero_masks = 0;

        for (const auto& a : actors) {
            uint32_t cam_mask = 0u;
            for (uint32_t v = 0; v < std::min<uint32_t>(cfg.num_cameras, 32u); ++v) {
                Transform3f cp = cam_poses[v];
                cp.translation.x = ego_x;
                Vec3f rel = a.snap.pose.translation - cp.translation;
                float dist = rel.Length();
                if (dist > 500.0f) continue;
                Vec3f cam_fwd = cp.TransformDirection({0.0f, 0.0f, 1.0f});
                float cos_ang = dist > 1e-4f ? (rel / dist).Dot(cam_fwd) : 1.0f;
                float min_cos = (v < 7) ? 0.35f : -0.15f;  // Perspective vs 190 deg fisheye
                if (cos_ang >= min_cos || dist < 15.0f) {
                    cam_mask |= (1u << v);
                    ++draw_calls;
                }
            }
            if (cam_mask != 0u) {
                ++visible_union;
                ++non_zero_masks;
            }
        }
        auto c1 = std::chrono::steady_clock::now();

        double step_ms = std::chrono::duration<double, std::milli>(c1 - t0).count();
        double cull_ms = std::chrono::duration<double, std::milli>(c1 - c0).count();
        total_step_ms += step_ms;
        total_cull_ms += cull_ms;
        metrics.RecordSample("stress.step_ms", step_ms);
        metrics.RecordSample("stress.cull_ms", cull_ms);
        metrics.RecordSample("stress.visible_instances", static_cast<double>(visible_union));
        metrics.RecordSample("stress.draw_calls", static_cast<double>(draw_calls));
    }

    res.ok = true;
    res.used_vulkan_culler = false;
    res.steps_executed = cfg.steps;
    res.total_visible_instances_union = visible_union;
    res.total_draw_calls = draw_calls;
    res.total_triangles = draw_calls * 12u;
    res.non_zero_camera_masks = non_zero_masks;
    res.avg_step_ms = cfg.steps > 0 ? total_step_ms / cfg.steps : 0.0;
    res.avg_cull_ms = cfg.steps > 0 ? total_cull_ms / cfg.steps : 0.0;
#endif

    metrics.SetGauge("stress.total_actors", static_cast<double>(res.total_actors));
    metrics.SetGauge("stress.dynamic_vehicles", static_cast<double>(res.dynamic_vehicles));
    metrics.SetGauge("stress.parked_vehicles", static_cast<double>(res.parked_vehicles));
    metrics.SetGauge("stress.pedestrians", static_cast<double>(res.pedestrians));
    metrics.SetGauge("stress.buildings", static_cast<double>(res.buildings));
    metrics.SetGauge("stress.trees", static_cast<double>(res.trees));
    metrics.SetGauge("stress.roadside_props", static_cast<double>(res.roadside_props));
    metrics.SetGauge("stress.total_scene_instances",
                     static_cast<double>(res.total_scene_instances));
    metrics.SetGauge("stress.camera_count", static_cast<double>(res.camera_count));
    res.metrics_json = metrics.ExportJsonSummary();
    return res;
}

}  // namespace gs
