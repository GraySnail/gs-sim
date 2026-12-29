#include "app/sim_engine_app.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <utility>

namespace gs {

namespace {

namespace fs = std::filesystem;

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

bool RayIntersectsLocalAabb(const Vec3f& ro, const Vec3f& rd,
                            const Aabb3f& box, float t_min, float t_max,
                            float& out_t, Vec3f& out_normal) {
    float t0 = t_min;
    float t1 = t_max;
    Vec3f hit_n{0.0f, 0.0f, 1.0f};

    const float orig[3] = {ro.x, ro.y, ro.z};
    const float dir[3] = {rd.x, rd.y, rd.z};
    const float bmin[3] = {box.min.x, box.min.y, box.min.z};
    const float bmax[3] = {box.max.x, box.max.y, box.max.z};

    for (int axis = 0; axis < 3; ++axis) {
        if (std::abs(dir[axis]) < 1e-8f) {
            if (orig[axis] < bmin[axis] || orig[axis] > bmax[axis]) {
                return false;
            }
            continue;
        }
        float inv_d = 1.0f / dir[axis];
        float ta = (bmin[axis] - orig[axis]) * inv_d;
        float tb = (bmax[axis] - orig[axis]) * inv_d;
        float n_sign = -1.0f;
        if (ta > tb) {
            std::swap(ta, tb);
            n_sign = 1.0f;
        }
        if (ta > t0) {
            t0 = ta;
            hit_n = {0.0f, 0.0f, 0.0f};
            if (axis == 0) hit_n.x = n_sign;
            else if (axis == 1) hit_n.y = n_sign;
            else hit_n.z = n_sign;
        }
        t1 = std::min(t1, tb);
        if (t0 > t1) {
            return false;
        }
    }

    if (t0 < t_min || t0 > t_max) {
        return false;
    }
    out_t = t0;
    out_normal = hit_n;
    return true;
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

bool WriteRgb24PpmFallback(const std::string& path,
                           uint32_t width,
                           uint32_t height,
                           const std::vector<uint8_t>& rgb24,
                           std::string* error_out) {
    if (rgb24.size() < static_cast<size_t>(width) * height * 3u) {
        if (error_out) *error_out = "RGB24 buffer smaller than width*height*3";
        return false;
    }
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs.is_open()) {
        if (error_out) *error_out = "Failed to open PPM output path: " + path;
        return false;
    }
    ofs << "P6\n" << width << " " << height << "\n255\n";
    ofs.write(reinterpret_cast<const char*>(rgb24.data()),
              static_cast<std::streamsize>(static_cast<size_t>(width) * height * 3u));
    return ofs.good();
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

#ifdef GS_ENABLE_VULKAN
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
    if (w == 0 || h == 0) return false;

    const auto& layout = pout.color_layout;
    if (layout.format == PixelFormat::kRGB24 &&
        pout.encoded_color.size() >= static_cast<size_t>(w) * h * 3u) {
        out_rgb24 = pout.encoded_color;
        return true;
    }
    if (layout.format == PixelFormat::kRGBA32 &&
        pout.encoded_color.size() >= static_cast<size_t>(w) * h * 4u) {
        out_rgb24.resize(static_cast<size_t>(w) * h * 3u);
        const uint8_t* src_base = pout.encoded_color.data() + layout.plane_offsets[0];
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
        pout.encoded_color.size() >= layout.total_bytes) {
        out_rgb24.resize(static_cast<size_t>(w) * h * 3u);
        const bool bt709 = (layout.color_matrix == ColorMatrix::kBT709);
        const float kr = bt709 ? 0.2126f : 0.2990f;
        const float kb = bt709 ? 0.0722f : 0.1140f;
        const float kg = 1.0f - kr - kb;
        const bool limited = (layout.color_range == ColorRange::kLimited);

        const uint8_t* y_plane = pout.encoded_color.data() + layout.plane_offsets[0];
        const uint32_t y_stride = layout.row_strides[0];
        const uint8_t* uv_plane = pout.encoded_color.data() + layout.plane_offsets[1];
        const uint32_t uv_stride = layout.row_strides[1];
        const uint8_t* v_plane = (layout.format == PixelFormat::kYUV420)
                                     ? (pout.encoded_color.data() + layout.plane_offsets[2])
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
// CpuBoxRaycastBackend
// ---------------------------------------------------------------------------

void CpuBoxRaycastBackend::UpsertBox(const BoxEntry& entry) {
    BoxEntry stored = entry;
    stored.inv_pose = stored.pose.Inverse();
    for (auto& existing : entries_) {
        if (existing.entity == stored.entity) {
            existing = stored;
            return;
        }
    }
    entries_.push_back(stored);
}

void CpuBoxRaycastBackend::SetPose(EntityId entity, const Transform3f& pose) {
    for (auto& e : entries_) {
        if (e.entity == entity) {
            e.pose = pose;
            e.inv_pose = pose.Inverse();
            return;
        }
    }
}

RayHit CpuBoxRaycastBackend::TraceRay(const RayQuery& query) const {
    RayHit best{};
    float best_t = query.t_max;
    Vec3f rd_world = query.direction.Normalized();

    for (const auto& e : entries_) {
        if ((e.instance_mask & query.instance_mask) == 0u) continue;
        Vec3f ro_local = e.inv_pose.TransformPoint(query.origin);
        Vec3f rd_local = e.inv_pose.TransformDirection(rd_world);
        float t = 0.0f;
        Vec3f n_local{};
        if (RayIntersectsLocalAabb(ro_local, rd_local, e.local_bounds,
                                   query.t_min, best_t, t, n_local)) {
            best_t = t;
            best.hit = true;
            best.entity = e.entity;
            best.material = e.material;
            best.semantic_class_id = e.semantic_class_id;
            best.distance = t;
            best.position = query.origin + rd_world * t;
            best.normal = e.pose.TransformDirection(n_local).Normalized();
            best.is_transparent = false;
        }
    }
    return best;
}

// ---------------------------------------------------------------------------
// SimEngineApp Construction & Configuration
// ---------------------------------------------------------------------------

SimEngineApp::SimEngineApp(SimEngineAppOptions options)
    : options_(std::move(options)),
      collision_system_(SolverConfig{}, &material_db_),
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
    hooks.on_stop_batch = [this](RunBatchId batch, const std::string& reason) {
        OnStopBatch(batch, reason);
    };
    lifecycle_.SetHooks(std::move(hooks));
}

SimEngineApp::~SimEngineApp() {
#ifdef GS_ENABLE_VULKAN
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

    // 1. Reset world, collision, weather, sampling, stream registry, and IO bridge.
    ecs_world_.Reset();
    collision_system_.Reset();
    collision_system_.SetMaterialDatabase(&material_db_);
    weather_system_.Reset();
    sampling_service_.Reset(batch);
    stream_registry_.ResetForRunBatch(batch);
    fault_controller_.Clear();
    metrics_.Reset();
    cpu_raycast_.Clear();
    npcs_.clear();
    static_props_.clear();
    cameras_.clear();
    lidars_.clear();
    uss_sensors_.clear();
    radar_sensors_.clear();
    imu_sensors_.clear();
    gnss_sensors_.clear();
    pending_segments_.clear();
    pending_commit_time_.reset();
    last_interval_collisions_.clear();
    dumped_frame_paths_.clear();

    // Configure collision layer policy: road surface vs vehicles = Ignore (vehicles drive on top of road).
    collision_system_.Registry().PairMatrix().SetLayerPolicy(
        CollisionLayer::kRoadSurface, CollisionLayer::kVehicleBody, CollisionPolicy::kIgnore);
    collision_system_.Registry().PairMatrix().SetLayerPolicy(
        CollisionLayer::kRoadSurface, CollisionLayer::kPedestrian, CollisionPolicy::kIgnore);
    collision_system_.Registry().PairMatrix().SetLayerPolicy(
        CollisionLayer::kRoadSurface, CollisionLayer::kStaticWorld, CollisionPolicy::kIgnore);
    collision_system_.Registry().PairMatrix().SetLayerPolicy(
        CollisionLayer::kVehicleBody, CollisionLayer::kVehicleBody, CollisionPolicy::kTwoWayResponse);
    collision_system_.Registry().PairMatrix().SetLayerPolicy(
        CollisionLayer::kVehicleBody, CollisionLayer::kStaticWorld, CollisionPolicy::kOneWayResponse);

    // 2. Load road network (builtin/straight_road_v1 or default).
    road_network_ = RoadNetwork::BuildBuiltinStraightRoadV1();
    if (cfg.map_package.enu_origin.has_georef) {
        road_network_.SetOrigin(cfg.map_package.enu_origin);
    }

    // 3. Initialize IO Bridge (SimServerIo + BufferLeasePoolManager + HilFrameGroupScheduler).
    app::IoBridgeConfig io_cfg{};
    io_cfg.stepping_mode = cfg.run.time.mode;
    io_cfg.step_period = cfg.run.time.step_period.value_or(RationalTime(1, 30));
    io_cfg.completion_level = cfg.run.time.completion;
    io_cfg.buffer_pool_slots = 64;
    io_cfg.buffer_slot_bytes = 65536;
    io_cfg.retired_pool_byte_budget = 16 * 1024 * 1024;
    io_cfg.hil_strict_mode = cfg.run.time.strict;
    io_cfg.wall_clock = options_.wall_clock;
    io_bridge_.Initialize(io_cfg, cfg.run.scene.empty() ? "builtin/straight_road" : cfg.run.scene,
                          batch);

    // 4. Build initial world scene (road, roadside props, ego entity & dynamics).
    BuildInitialWorldScene(cfg, batch);

    // 5. Setup sensor models, LUTs, stream registry, cross-step acquisitions & IO streams.
    SetupSensorsAndStreams(cfg, batch);

    // 6. Register deterministic periodic tasks on MasterScheduler.
    RegisterSchedulerTasks(cfg);

    metrics_.SetGauge("scene.static_props", static_cast<double>(static_props_.size()));
    metrics_.SetGauge("scene.sensors_configured", static_cast<double>(cfg.sensors.sensors.size()));
    return SimErrorCode::kOk;
}

void SimEngineApp::BuildInitialWorldScene(const EffectiveConfig& cfg, RunBatchId batch) {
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

    // Register static props & ego in CollisionSystem and CPU raycast backend.
    auto register_entity_proxies = [&](EntityId id, bool is_static) {
        const auto* tf = ecs_world_.Transforms().Get(id);
        const auto* col = ecs_world_.Collisions().Get(id);
        const auto* mesh = ecs_world_.Meshes().Get(id);
        const auto* mat = ecs_world_.Materials().Get(id);
        const auto* sem = ecs_world_.Semantics().Get(id);
        if (!tf) return;

        if (col && cfg.engine.collision_enabled) {
            CollisionProxy proxy{};
            proxy.entity = id;
            proxy.part_id = 0;
            proxy.shape_type = ShapeType::kObb;
            proxy.half_extents = col->half_extents;
            proxy.local_transform = Transform3f{{0.0f, 0.0f, col->half_extents.z}, Quatf::Identity()};
            proxy.collision_layer = col->collision_layer;
            proxy.collision_mask = col->collision_mask;
            proxy.material = mat ? mat->material : MaterialHandle{BuiltinMaterialId::kConcrete, 1};
            proxy.SetStatic(is_static);
            proxy.SetMass(is_static ? 0.0f : 1600.0f);
            collision_system_.RegisterProxy(proxy, tf->pose);
        }

        if (mesh) {
            const MeshAsset* asset = mesh_lib_.FindById(mesh->mesh_id);
            Aabb3f local_b = (asset && !asset->visual_lods.empty())
                                 ? asset->visual_lods[0].geometry.bounds
                                 : Aabb3f{{-1.0f, -1.0f, 0.0f}, {1.0f, 1.0f, 1.5f}};
            CpuBoxRaycastBackend::BoxEntry be{};
            be.entity = id;
            be.local_bounds = local_b;
            be.pose = tf->pose;
            be.material = mat ? mat->material : MaterialHandle{BuiltinMaterialId::kConcrete, 1};
            be.semantic_class_id = sem ? sem->semantic_class_id : 0u;
            // Mask out ego from LiDAR/USS self-hits using bit 1 vs world bit 0.
            be.instance_mask = (id == ego_entity_) ? 0x00000002u : 0xFFFFFFFDu;
            cpu_raycast_.UpsertBox(be);
        }
    };

    for (EntityId sid : static_props_) {
        register_entity_proxies(sid, true);
    }
    register_entity_proxies(ego_entity_, false);

    // Create Ego Control Manager & Vehicle Dynamics Model.
    VehicleControlCapabilities vcaps{};
    ego_control_ = std::make_unique<VehicleControlManager>(batch, ego_entity_, vcaps, options_.wall_clock);

    const std::string& model_name = cfg.rig.ego.model;
    const float init_speed = static_cast<float>(cfg.rig.ego.speed_mps);
    if (model_name == "builtin/kinematic_bicycle" || model_name == "kinematic_bicycle") {
        ego_dynamics_ = std::make_unique<KinematicBicycleModel>(
            ego_entity_, Transform3f::Identity(), init_speed, options_.bicycle_params);
    } else {
        ego_dynamics_ = std::make_unique<ConstantVelocityVehicleModel>(
            ego_entity_, Transform3f::Identity(), init_speed);
    }

    // Create ChassisSensor.
    double chassis_hz = cfg.rig.ego.dynamics_hz > 0.0 ? cfg.rig.ego.dynamics_hz : 100.0;
    auto manifest = ChassisCapabilityManifest::DefaultPassengerCar(ego_entity_, chassis_hz);
    chassis_sensor_ = std::make_unique<ChassisSensor>(manifest);
    chassis_sub_ = ChassisSubscriptionRequest{};
    chassis_sub_.field_group_mask = ChassisFieldGroup::kAll;
    chassis_sub_.mode = MeasurementMode::kIdeal;

    sampling_service_.SetActorRole(ego_entity_, "ego");
    for (EntityId sid : static_props_) {
        const auto* tf = ecs_world_.Transforms().Get(sid);
        sampling_service_.RecordPointState(
            sid, RationalTime(0, 1), tf ? tf->pose : Transform3f::Identity(),
            Vec3f{}, Vec3f{}, Vec3f{}, 0.0f, 0.0f, BuildDiscreteState(sid),
            BreakpointReason::kSpawn, true);
    }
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
                    auto bmodel = std::make_unique<BrownConradyCameraModel>(bp);
                    RayLutKey lkey = RayLutKey::FromBrownConrady(*bmodel);
                    cam.ray_lut = ray_lut_cache_.GetOrBuild(lkey, *bmodel);
                    cam.model = std::move(bmodel);
                } else {
                    cam.intrinsics.fx = 960.0f * sx;
                    cam.intrinsics.fy = 960.0f * sy;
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

    std::string env_err;
    if (!photoreal_renderer_->SetEnvironment(env, &env_err)) {
        if (error_out) *error_out = "PhotorealVulkanRenderer::SetEnvironment failed: " + env_err;
        return SimErrorCode::kHardwareCapabilityMissing;
    }

    if (!photoreal_scene_uploaded_) {
        if (!SetupPhotorealUrbanScene(error_out)) {
            return SimErrorCode::kHardwareCapabilityMissing;
        }
    }

    if (!gpu_ranging_pipeline_) {
        gpu_ranging_pipeline_ = std::make_unique<GpuRangingSensorPipeline>();
        std::string range_err;
        if (!gpu_ranging_pipeline_->Initialize(&vulkan_renderer_->Context(), "", &range_err)) {
            gpu_ranging_pipeline_.reset();
        } else {
            gpu_ranging_pipeline_->UploadMaterialTables(&material_db_,
                                                        weather_system_.GlobalSurfaceState());
        }
    }

    photoreal_ddgi_initialized_ = false;
    photoreal_last_sync_time_.reset();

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

    auto add_vehicle_instance = [&](uint32_t mesh_id, uint32_t inst_id,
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
            photoreal_dynamic_vehicles_.push_back({idx, inst.transform, velocity});
        }
    };

    // Leading NPC Red Metallic Sedan ahead in right lane (x=17.5, y=-1.75)
    add_vehicle_instance(kMeshSedanRed, 110u, {17.5f, -1.75f, 0.0f}, 0.0f,
                         {0.68f, 0.045f, 0.04f, 1.0f}, {9.5f, 0.0f, 0.0f});
    // Adjacent-lane Deep Blue Metallic SUV ahead-left (x=29.0, y=+1.75)
    add_vehicle_instance(kMeshSuvBlue, 111u, {29.0f, 1.75f, 0.0f}, 0.0f,
                         {0.05f, 0.16f, 0.52f, 1.0f}, {10.5f, 0.0f, 0.0f});
    // Distant White Metallic Sedan ahead-right (x=48.0, y=-1.75)
    add_vehicle_instance(kMeshSedanWhite, 112u, {48.0f, -1.75f, 0.0f}, 0.0f,
                         {0.88f, 0.89f, 0.92f, 1.0f}, {10.5f, 0.0f, 0.0f});
    // Trailing Silver Metallic Sedan behind ego (x=-14.0, y=-1.75) for rear 190-deg fisheye!
    add_vehicle_instance(kMeshSedanSilver, 113u, {-14.0f, -1.75f, 0.0f}, 0.0f,
                         {0.72f, 0.75f, 0.80f, 1.0f}, {10.2f, 0.0f, 0.0f});
    // Parked Dark Sedan along right curb (x=11.0, y=-5.4)
    add_vehicle_instance(kMeshSedanDark, 114u, {11.0f, -5.4f, 0.0f}, 0.0f,
                         {0.10f, 0.11f, 0.14f, 1.0f}, {0.0f, 0.0f, 0.0f});
    // Parked White SUV along left curb (x=37.0, y=+5.4)
    add_vehicle_instance(kMeshSuvBlue, 115u, {37.0f, 5.4f, 0.0f}, 0.0f,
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

    // 5. Traffic Light Gantry at x = 30.0 m, y = -7.6 m spanning over right-hand driving lanes
    //    with glowing green LED lenses.
    constexpr uint32_t kMeshGantry = 1050u;
    meshes.push_back(to_mesh_input(
        kMeshGantry, MeshAssetLibrary::BuildDetailedTrafficLightGantryMesh(7.5f, true)));
    {
        PhotorealInstanceInput inst{};
        inst.mesh_id = kMeshGantry;
        inst.instance_id = 400u;
        inst.transform = Transform3f{{30.0f, -7.6f, 0.16f}, Quatf::Identity()};
        inst.scale = {1.0f, 1.0f, 1.0f};
        inst.material_override = 0u;
        inst.semantic_override = 0u;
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
        meshes.push_back({mesh_id, std::move(geom)});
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
        inst.paint_tint_rgba = {0.72f, 0.08f, 0.06f, 1.0f};
        photoreal_base_instances_.push_back(inst);
    }

    if (!photoreal_renderer_->UploadSceneMeshesAndInstances(meshes, photoreal_base_instances_, error_out)) {
        return false;
    }
    photoreal_scene_uploaded_ = true;
    return true;
}

bool SimEngineApp::UpdatePhotorealDynamicInstances(RationalTime t, std::string* error_out) {
    if (!photoreal_renderer_ || !photoreal_scene_uploaded_) {
        return false;
    }

    const float sim_s = static_cast<float>(t.ToSecondsDouble());
    std::vector<PhotorealInstanceInput> frame_instances = photoreal_base_instances_;

    // Advance background urban traffic vehicles smoothly with simulation time.
    for (const auto& dv : photoreal_dynamic_vehicles_) {
        if (dv.instance_index < frame_instances.size()) {
            Transform3f pose = dv.initial_pose;
            pose.translation.x += dv.velocity.x * sim_s;
            pose.translation.y += dv.velocity.y * sim_s;
            pose.translation.z += dv.velocity.z * sim_s;
            frame_instances[dv.instance_index].transform = pose;
        }
    }

    // Also include any dynamic scenario NPCs registered via AddNpcActor() at their exact sampled pose!
    uint32_t npc_inst_id = 600u;
    for (const auto& [nid, npc] : npcs_) {
        SampledActorState ns = SampleActorAt(nid, t);
        if (!ns.IsAvailable()) continue;
        PhotorealInstanceInput inst{};
        inst.mesh_id = photoreal_npc_sedan_mesh_id_;
        inst.instance_id = npc_inst_id++;
        inst.transform = ns.pose;
        inst.scale = {1.0f, 1.0f, 1.0f};
        inst.material_override = 0u;
        inst.semantic_override = 0u;
        inst.paint_tint_rgba = {0.76f, 0.12f, 0.08f, 1.0f};
        frame_instances.push_back(inst);
    }

    return photoreal_renderer_->UpdateInstances(frame_instances, error_out);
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
    all_delivered_samples_.clear();
    chassis_samples_.clear();
    lidar_scans_.clear();
    ego_trajectory_.clear();
    actor_trajectories_.clear();
    pending_segments_.clear();
    pending_commit_time_.reset();

#ifdef GS_ENABLE_VULKAN
    photoreal_last_sync_time_.reset();
    photoreal_ddgi_initialized_ = false;
    if (photoreal_renderer_) {
        photoreal_renderer_->ResetTemporalHistory();
        photoreal_renderer_->ResetSharcCache();
    }
#endif

    for (auto& [id, lr] : lidars_) {
        lr.last_acq_time = RationalTime(0, 1);
        if (lr.sensor) lr.sensor->ResetAccumulator();
    }
    for (auto& [id, cam] : cameras_) {
        cam.frame_seq = 0;
        cam.has_prev_pose = false;
        cam.prev_t_world_cam = Transform3f::Identity();
    }

    // Record clean t=0 initial ego state into StateSamplingService & trajectory.
    if (ego_dynamics_) {
        const auto& st = ego_dynamics_->State();
        sampling_service_.RecordPointState(
            ego_entity_, RationalTime(0, 1), st.pose_enu, st.velocity_enu,
            st.acceleration_enu, st.angular_velocity_radps,
            st.steering_wheel_angle_rad, st.cumulative_wheel_angle_rad,
            BuildDiscreteState(ego_entity_), BreakpointReason::kSpawn, true);
    }
    (void)batch;
    return SimErrorCode::kOk;
}

void SimEngineApp::OnStopBatch(RunBatchId /*batch*/, const std::string& /*reason*/) {
    pending_segments_.clear();
    pending_commit_time_.reset();
}

// ---------------------------------------------------------------------------
// Custom Actors, Control, and Weather
// ---------------------------------------------------------------------------

EntityId SimEngineApp::AddNpcActor(const std::string& name,
                                   std::unique_ptr<IMotionModel> model,
                                   const ActorSnapshot& visual_desc,
                                   bool enable_collision) {
    if (!model) return {};

    EntitySpawnSpec spec{};
    spec.transform = TransformComponent{visual_desc.pose, {1.0f, 1.0f, 1.0f}};
    DynamicsComponent dyn{};
    dyn.velocity = visual_desc.velocity;
    dyn.acceleration = visual_desc.acceleration;
    dyn.angular_velocity = visual_desc.angular_velocity;
    dyn.is_static = visual_desc.is_static;
    dyn.is_ego = false;
    spec.dynamics = dyn;
    spec.collision = CollisionComponent{
        visual_desc.half_extents,
        visual_desc.semantic_class_id == SemanticClassId::kPedestrian
            ? CollisionLayer::kPedestrian
            : CollisionLayer::kVehicleBody,
        CollisionLayer::kAll,
        CollisionPolicy::kTwoWayResponse,
        enable_collision};
    spec.mesh = MeshComponent{
        visual_desc.mesh_id != 0 ? visual_desc.mesh_id : BuiltinMeshId::kSedanVehicle, 0, true};
    spec.material = MaterialComponent{
        visual_desc.material.IsValid() ? visual_desc.material
                                       : MaterialHandle{BuiltinMaterialId::kCarPaint, 1}};
    spec.semantic = SemanticComponent{
        visual_desc.semantic_class_id != 0 ? visual_desc.semantic_class_id
                                           : SemanticClassId::kVehicle,
        name, "npc"};

    ecs_world_.QueueSpawn(spec);
    auto rep = ecs_world_.CommitStructuralChanges(
        ExecutionPhase::k08_StructuralChanges, Now());
    if (rep.spawned.empty()) return {};

    EntityId id = rep.spawned.back().entity;

    // Note: if the caller created the IMotionModel with an entity ID, prefer the model's entity
    // if it's already valid, or associate this ECS entity. Usually callers pass the returned ID
    // or create the model with a known placeholder. To keep EcsWorld and IMotionModel aligned,
    // we record history under BOTH if needed; best pattern is to pass model->Entity() if valid.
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
        collision_system_.RegisterProxy(proxy, vis.pose);
    }

    const MeshAsset* asset = mesh_lib_.FindById(vis.mesh_id);
    Aabb3f local_b = (asset && !asset->visual_lods.empty())
                         ? asset->visual_lods[0].geometry.bounds
                         : Aabb3f{-vis.half_extents, vis.half_extents};
    CpuBoxRaycastBackend::BoxEntry be{};
    be.entity = record_id;
    be.local_bounds = local_b;
    be.pose = vis.pose;
    be.material = vis.material;
    be.semantic_class_id = vis.semantic_class_id;
    be.instance_mask = 0xFFFFFFFDu;
    cpu_raycast_.UpsertBox(be);

#ifdef GS_ENABLE_VULKAN
    if (vulkan_active_ && vulkan_renderer_ && asset) {
        vulkan_renderer_->RaycastBackend().UpsertFromMeshAsset(
            record_id, *asset, vis.pose, vis.material, vis.semantic_class_id, false, 0xFFFFFFFDu);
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

    NpcRuntime runtime{};
    runtime.entity = record_id;
    runtime.name = name;
    runtime.task_id = next_npc_task_id_++;
    runtime.model = std::move(model);
    runtime.visual = vis;
    runtime.collision_enabled = enable_collision;

    auto [it, inserted] = npcs_.emplace(record_id, std::move(runtime));
    ScheduleNpcNextUpdate(it->second);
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

    const MeshAsset* asset = mesh_lib_.FindById(spec.mesh->mesh_id);
    Aabb3f local_b = (asset && !asset->visual_lods.empty())
                         ? asset->visual_lods[0].geometry.bounds
                         : Aabb3f{-prop_desc.half_extents, prop_desc.half_extents};
    CpuBoxRaycastBackend::BoxEntry be{};
    be.entity = id;
    be.local_bounds = local_b;
    be.pose = prop_desc.pose;
    be.material = spec.material->material;
    be.semantic_class_id = spec.semantic->semantic_class_id;
    be.instance_mask = 0xFFFFFFFDu;
    cpu_raycast_.UpsertBox(be);

#ifdef GS_ENABLE_VULKAN
    if (vulkan_active_ && vulkan_renderer_ && asset) {
        vulkan_renderer_->RaycastBackend().UpsertFromMeshAsset(
            id, *asset, prop_desc.pose, spec.material->material,
            spec.semantic->semantic_class_id, false, 0xFFFFFFFDu);
    }
#endif

    sampling_service_.RecordPointState(
        id, Now(), prop_desc.pose, Vec3f{}, Vec3f{}, Vec3f{},
        0.0f, 0.0f, BuildDiscreteState(id), BreakpointReason::kSpawn, true);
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
#ifdef GS_ENABLE_VULKAN
    if (vulkan_active_ && vulkan_renderer_) {
        TemporalResetRequest treq{};
        treq.event = TemporalResetEvent::kAbruptWeatherChange;
        vulkan_renderer_->TemporalHistory().HandleEvent(treq, &vulkan_renderer_->Scene().Views());
    }
    if (photoreal_active_ && photoreal_renderer_) {
        PhotorealEnvConfig env = photoreal_renderer_->Environment();
        env.wetness = std::clamp(weather_system_.GlobalSurfaceState().wetness, 0.0f, 1.0f);
        photoreal_renderer_->SetEnvironment(env);
        photoreal_ddgi_initialized_ = false;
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
    // Stage 03: Collision detection & local solve (non-mutating candidate output).
    if (effective_config_.engine.collision_enabled && !pending_segments_.empty()) {
        auto solve_res = collision_system_.StepSolve(
            RunBatch(), pending_segments_, t, weather_system_.GlobalSurfaceState());
        if (!solve_res.events.empty()) {
            last_interval_collisions_.insert(last_interval_collisions_.end(),
                                             solve_res.events.begin(),
                                             solve_res.events.end());
            metrics_.IncrementCounter("collision.events", solve_res.events.size());
        }
    }

    // Stage 04: Authoritative commit into ECS, StateSamplingService, trajectories, and raycast.
    RefreshEcsFromEgoState();

    for (const auto& seg : pending_segments_) {
        if (seg.entity == ego_entity_ && ego_dynamics_) {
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
            sampling_service_.RecordSegment(rec);

            SyncRaycastPose(ego_entity_, st.pose_enu);
            ActorTrajectoryPoint pt{t, ego_entity_, st.pose_enu, st.velocity_enu, st.speed_mps};
            ego_trajectory_.push_back(pt);
            actor_trajectories_[ego_entity_].push_back(pt);
        } else {
            auto nit = npcs_.find(seg.entity);
            if (nit != npcs_.end()) {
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
                sampling_service_.RecordSegment(rec);

                SyncRaycastPose(seg.entity, seg.pose_end);
                ActorTrajectoryPoint pt{
                    t, seg.entity, seg.pose_end, seg.vel_end, seg.vel_end.Length()};
                actor_trajectories_[seg.entity].push_back(pt);
            }
        }
    }

    pending_segments_.clear();
    pending_commit_time_.reset();
}

void SimEngineApp::ExecuteStage06Scenario(RationalTime t) {
    if (scenario_executor_.Triggers().empty()) return;

    ScenarioEvalContext ctx{};
    ctx.current_time = t;
    ctx.sampling = &sampling_service_;
    ctx.sample_policy.mode = StateSamplingMode::kLatest;
    ctx.interval_collisions = last_interval_collisions_;

    std::map<EntityId, IMotionModel*> model_ptrs;
    for (auto& [id, npc] : npcs_) {
        if (npc.model) {
            model_ptrs[id] = npc.model.get();
        }
    }

    auto rep = scenario_executor_.EvaluateStage06(ctx, model_ptrs);
    if (!rep.fired_triggers.empty()) {
        metrics_.IncrementCounter("scenario.triggers_fired", rep.fired_triggers.size());
        // Reschedule any NPC whose NextUpdateTime changed (e.g. split-step activation).
        for (auto& [id, npc] : npcs_) {
            if (npc.model) {
                auto next_t = npc.model->NextUpdateTime();
                if (next_t.has_value() && (!npc.scheduled_time.has_value() || *next_t < *npc.scheduled_time)) {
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

    std::vector<uint8_t> compact_buf(sizeof(float) * 4, 0);
    io_bridge_.PublishSamplePayload(scfg.id, compact_buf, &sample.header.lease);

    DeliveredSensorRecord rec{};
    rec.header = sample.header;
    rec.sensor_type = SensorType::kChassis;
    rec.sensor_id = scfg.id;
    rec.chassis = sample;

    chassis_samples_.push_back(std::move(sample));
    current_step_samples_.push_back(rec);
    all_delivered_samples_.push_back(std::move(rec));
    metrics_.IncrementCounter("sensors.chassis.samples");
}

void SimEngineApp::ExecuteCameraSensor(CameraRuntime& cam, RationalTime t, uint64_t occ_seq) {
    auto acq = stream_registry_.BeginAcquisition(cam.cfg.id, t, t);
    auto hdr_opt = stream_registry_.NextPlannedHeader(cam.stream_id, acq);
    if (!hdr_opt.has_value()) return;

    DeliveredSensorRecord rec{};
    rec.header = *hdr_opt;
    rec.sensor_type = SensorType::kCamera;
    rec.sensor_id = cam.cfg.id;
    rec.width = cam.render_width;
    rec.height = cam.render_height;
    rec.pixel_format = cam.cfg.pixel_format;

    auto snapshot = BuildSnapshotAt(t);
    auto ego_snap = SampleActorAt(ego_entity_, t);
    Transform3f t_world_cam = ego_snap.pose * cam.t_vehicle_cam;

    bool rendered_vk = false;
#ifdef GS_ENABLE_VULKAN
    if (vulkan_active_ && photoreal_active_ && photoreal_renderer_ && snapshot) {
        const bool is_fisheye = (cam.cfg.projection == CameraProjection::kFisheye ||
                                 cam.cfg.projection == CameraProjection::kKannalaBrandt);

        double ddgi_gpu_ms = 0.0;
        if (!photoreal_last_sync_time_.has_value() || *photoreal_last_sync_time_ != t) {
            std::string sync_err;
            UpdatePhotorealDynamicInstances(t, &sync_err);
            std::string ddgi_err;
            if (photoreal_renderer_->UpdateDdgiProbes(
                    ego_snap.pose.translation, !photoreal_ddgi_initialized_, &ddgi_gpu_ms, &ddgi_err)) {
                photoreal_ddgi_initialized_ = true;
            }
            photoreal_last_sync_time_ = t;
        }

        PhotorealCameraView pview{};
        pview.camera_id = cam.cfg.id;
        pview.projection_kind = is_fisheye ? CameraProjectionKind::kFisheye
                                           : CameraProjectionKind::kPerspective;
        pview.width = cam.render_width;
        pview.height = cam.render_height;
        pview.intrinsics = cam.intrinsics;
        if (cam.cfg.projection == CameraProjection::kBrownConrady) {
            pview.brown_conrady_k = {-0.05f, 0.0f, 0.0f, 0.0f};
        }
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

        PhotorealRenderOutput pout{};
        std::string pt_err;
        if (photoreal_renderer_->RenderCamera(pview, pout, &pt_err) && pout.ok) {
            cam.prev_t_world_cam = t_world_cam;
            cam.has_prev_pose = true;
            rec.width = pout.width;
            rec.height = pout.height;
            rec.rendered_by_vulkan = true;
            rendered_vk = true;

            uint32_t non_black = 0;
            const size_t total_px = static_cast<size_t>(pout.width) * pout.height;
            if (cam.cfg.pixel_format == PixelFormat::kRGB24 && pout.encoded_color.size() >= total_px * 3u) {
                const uint8_t* p = pout.encoded_color.data();
                for (size_t i = 0; i < total_px; ++i) {
                    if (static_cast<uint32_t>(p[i * 3 + 0]) + p[i * 3 + 1] + p[i * 3 + 2] > 15u) {
                        ++non_black;
                    }
                }
            } else if (cam.cfg.pixel_format == PixelFormat::kRGBA32 && pout.encoded_color.size() >= total_px * 4u) {
                const uint8_t* p = pout.encoded_color.data();
                for (size_t i = 0; i < total_px; ++i) {
                    if (static_cast<uint32_t>(p[i * 4 + 0]) + p[i * 4 + 1] + p[i * 4 + 2] > 15u) {
                        ++non_black;
                    }
                }
            } else if (pout.encoded_color.size() >= total_px) {
                // NV12 / YUV420: inspect full-res Y luma plane directly.
                const uint8_t* y_plane = pout.encoded_color.data();
                for (size_t i = 0; i < total_px; ++i) {
                    if (y_plane[i] > 16u) {
                        ++non_black;
                    }
                }
            }
            rec.non_black_pixels = non_black;

            RecordPhotorealMetrics(pout, ddgi_gpu_ms);

            // Optional PPM frame dump (--dump-frames <dir>).
            if (!options_.dump_frames_dir.empty()) {
                std::error_code ec;
                fs::create_directories(options_.dump_frames_dir, ec);
                fs::path out_path = fs::path(options_.dump_frames_dir) /
                                    (cam.cfg.id + "_seq" + std::to_string(occ_seq) + ".ppm");
                std::string ppm_err;
                bool dumped = false;
                if (cam.cfg.pixel_format == PixelFormat::kRGB24) {
                    dumped = PhotorealVulkanRenderer::SaveRgb24AsPpm(
                        out_path.string(), pout.width, pout.height, pout.encoded_color, &ppm_err);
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
            rec.payload = std::move(pout.encoded_color);
        }
        snapshot_pool_.MarkGpuComplete(snapshot->SnapshotId());
    } else if (vulkan_active_ && vulkan_renderer_ && snapshot) {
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
            const auto& rv = render_res.views[0];
            rec.width = rv.width;
            rec.height = rv.height;
            rec.payload = rv.encoded_color;
            rec.rendered_by_vulkan = true;
            rendered_vk = true;

            uint32_t non_black = 0;
            for (const auto& px : rv.hdr_color) {
                if (px.x + px.y + px.z > 0.02f) {
                    ++non_black;
                }
            }
            rec.non_black_pixels = non_black;

            // Optional PPM frame dump (--dump-frames <dir>).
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
        }
        snapshot_pool_.MarkGpuComplete(snapshot->SnapshotId());
    }
#endif

    if (!rendered_vk) {
        if (options_.store_mock_camera_payloads && cam.pixel_layout.total_bytes > 0) {
            GenerateMockCameraPayload(cam.pixel_layout, occ_seq, effective_config_.run.seed,
                                      rec.payload);
        }
    }

    io_bridge_.PublishSamplePayload(cam.cfg.id, rec.payload, &rec.header.lease);
    ++cam.frame_seq;

    current_step_samples_.push_back(rec);
    all_delivered_samples_.push_back(std::move(rec));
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

        auto ego_snap = SampleActorAt(ego_entity_, t_end);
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
                UpdatePhotorealDynamicInstances(inst.window_end);
                GpuRangingSceneBindings bindings{};
                bindings.tlas = photoreal_renderer_->TlasHandle();
                bindings.verts = photoreal_renderer_->VertexBuffer();
                bindings.indices = photoreal_renderer_->IndexBuffer();
                bindings.tris = photoreal_renderer_->TriMetaBuffer();
                bindings.insts = photoreal_renderer_->InstanceDescBuffer();
                bindings.inst_count = photoreal_renderer_->ActiveInstanceCount();

                auto ego_start = SampleActorAt(ego_entity_, inst.window_start);
                auto ego_end_s = SampleActorAt(ego_entity_, inst.window_end);
                double lidar_gpu_ms = 0.0;
                LidarScanOutput gpu_scan;
                if (gpu_ranging_pipeline_->TraceLidarScan(
                        bindings, lr.sensor->Config(), ego_start.pose, ego_end_s.pose,
                        weather_system_.GlobalSurfaceState(), *hdr_opt,
                        effective_config_.run.seed, gpu_scan, &lidar_gpu_ms)) {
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

            std::vector<uint8_t> compact_buf(std::min<size_t>(scan.points.size() * 16, 4096), 0x5A);
            io_bridge_.PublishSamplePayload(sid, compact_buf, &scan.header.lease);

            DeliveredSensorRecord rec{};
            rec.header = scan.header;
            rec.sensor_type = SensorType::kLidar;
            rec.sensor_id = sid;
            rec.lidar = scan;

            lidar_scans_.push_back(std::move(scan));
            current_step_samples_.push_back(rec);
            all_delivered_samples_.push_back(std::move(rec));
            current_step_lidar_completed_ = true;
            metrics_.IncrementCounter("sensors.lidar.full_scans");
            metrics_.RecordSample("sensors.lidar.point_count",
                                  static_cast<double>(lidar_scans_.back().points.size()));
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

    auto ego_snap = SampleActorAt(ego_entity_, t);
    UssMeasurement m = it->second.second->Measure(
        ego_snap.pose, weather_system_.GlobalSurfaceState(), ActiveRaycastBackend(),
        &material_db_, *hdr_opt, {}, effective_config_.run.seed, &fault_controller_);

    std::vector<uint8_t> buf(16, 0);
    io_bridge_.PublishSamplePayload(scfg.id, buf, &m.header.lease);

    DeliveredSensorRecord rec{};
    rec.header = m.header;
    rec.sensor_type = SensorType::kUltrasonic;
    rec.sensor_id = scfg.id;
    rec.uss = std::move(m);
    current_step_samples_.push_back(rec);
    all_delivered_samples_.push_back(std::move(rec));
    metrics_.IncrementCounter("sensors.uss.samples");
}

void SimEngineApp::ExecuteRadarSensor(const SensorConfig& scfg, uint32_t stream_id,
                                      RationalTime t, uint64_t /*occ_seq*/) {
    auto it = radar_sensors_.find(scfg.id);
    if (it == radar_sensors_.end() || !it->second.second) return;

    auto acq = stream_registry_.BeginAcquisition(scfg.id, t, t);
    auto hdr_opt = stream_registry_.NextPlannedHeader(stream_id, acq);
    if (!hdr_opt.has_value()) return;

    auto snapshot = BuildSnapshotAt(t);
    if (!snapshot) return;
    auto ego_opt = snapshot->FindActor(ego_entity_);
    if (!ego_opt.has_value()) return;

    RadarFrameOutput rf = it->second.second->Detect(
        *snapshot, *ego_opt, &ActiveRaycastBackend(), &material_db_,
        *hdr_opt, effective_config_.run.seed, &fault_controller_);

    std::vector<uint8_t> buf(16, 0);
    io_bridge_.PublishSamplePayload(scfg.id, buf, &rf.header.lease);

    DeliveredSensorRecord rec{};
    rec.header = rf.header;
    rec.sensor_type = SensorType::kRadar;
    rec.sensor_id = scfg.id;
    rec.radar = std::move(rf);
    current_step_samples_.push_back(rec);
    all_delivered_samples_.push_back(std::move(rec));
    metrics_.IncrementCounter("sensors.radar.samples");
}

void SimEngineApp::ExecuteImuSensor(const SensorConfig& scfg, uint32_t stream_id,
                                    RationalTime t, uint64_t /*occ_seq*/) {
    auto it = imu_sensors_.find(scfg.id);
    if (it == imu_sensors_.end() || !it->second.second) return;

    auto acq = stream_registry_.BeginAcquisition(scfg.id, t, t);
    auto hdr_opt = stream_registry_.NextPlannedHeader(stream_id, acq);
    if (!hdr_opt.has_value()) return;

    auto ego_snap = SampleActorAt(ego_entity_, t);
    ImuKinematicsInput kin{};
    kin.vehicle_pose_world = ego_snap.pose;
    kin.vehicle_accel_world = ego_snap.acceleration;
    kin.vehicle_angular_vel_world = ego_snap.angular_velocity;
    ImuMeasurement m = it->second.second->Measure(
        kin, *hdr_opt, effective_config_.run.seed, &fault_controller_);

    std::vector<uint8_t> buf(32, 0);
    io_bridge_.PublishSamplePayload(scfg.id, buf, &m.header.lease);

    DeliveredSensorRecord rec{};
    rec.header = m.header;
    rec.sensor_type = SensorType::kImu;
    rec.sensor_id = scfg.id;
    rec.imu = std::move(m);
    current_step_samples_.push_back(rec);
    all_delivered_samples_.push_back(std::move(rec));
    metrics_.IncrementCounter("sensors.imu.samples");
}

void SimEngineApp::ExecuteGnssSensor(const SensorConfig& scfg, uint32_t stream_id,
                                     RationalTime t, uint64_t /*occ_seq*/) {
    auto it = gnss_sensors_.find(scfg.id);
    if (it == gnss_sensors_.end() || !it->second.second) return;

    auto acq = stream_registry_.BeginAcquisition(scfg.id, t, t);
    auto hdr_opt = stream_registry_.NextPlannedHeader(stream_id, acq);
    if (!hdr_opt.has_value()) return;

    auto ego_snap = SampleActorAt(ego_entity_, t);
    GnssInputState gs_in{};
    gs_in.origin = road_network_.Origin();
    gs_in.vehicle_enu_pos_m = {
        ego_snap.pose.translation.x, ego_snap.pose.translation.y, ego_snap.pose.translation.z};
    gs_in.vehicle_orientation_world = ego_snap.pose.rotation;
    gs_in.vehicle_velocity_world = ego_snap.velocity;
    gs_in.vehicle_angular_vel_world = ego_snap.angular_velocity;

    GnssMeasurement m = it->second.second->Measure(
        gs_in, *hdr_opt, effective_config_.run.seed, &fault_controller_);

    std::vector<uint8_t> buf(32, 0);
    io_bridge_.PublishSamplePayload(scfg.id, buf, &m.header.lease);

    DeliveredSensorRecord rec{};
    rec.header = m.header;
    rec.sensor_type = SensorType::kGnss;
    rec.sensor_id = scfg.id;
    rec.gnss = std::move(m);
    current_step_samples_.push_back(rec);
    all_delivered_samples_.push_back(std::move(rec));
    metrics_.IncrementCounter("sensors.gnss.samples");
}

void SimEngineApp::ExecuteGroundTruth(RationalTime t) {
    if (gt_stream_id_ == 0) return;
    auto snapshot = BuildSnapshotAt(t);
    if (!snapshot) return;

    auto acq = stream_registry_.BeginAcquisition("ground_truth", t, t);
    auto hdr_opt = stream_registry_.NextPlannedHeader(gt_stream_id_, acq);
    if (!hdr_opt.has_value()) return;

    GroundTruthFrame gt = gt_extractor_.Extract(*snapshot, *hdr_opt, true);
    DeliveredSensorRecord rec{};
    rec.header = gt.header;
    rec.sensor_type = SensorType::kChassis;
    rec.sensor_id = "ground_truth";
    rec.ground_truth = std::move(gt);
    current_step_samples_.push_back(rec);
    all_delivered_samples_.push_back(std::move(rec));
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
    summary.ego_state_at_step_end = SampleActorAt(ego_entity_, t_end);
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

AppStepSummary SimEngineApp::Step() {
    auto wall_t0 = std::chrono::steady_clock::now();

    current_step_samples_.clear();
    current_step_ego_commits_ = 0;
    current_step_lidar_completed_ = false;
    last_interval_collisions_.clear();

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

    const RationalTime t_start = Now();
    StepAdvanceResult ar = lifecycle_.ExecuteAutoInterval();
    if (ar.code != SimErrorCode::kOk) {
        last_error_ = lifecycle_.LastErrorMessage();
        return FinalizeStepSummary(ar.code, ar.step_or_interval_index, t_start, Now());
    }

    AdvanceLidarAcquisitions(ar.interval_end);

    auto wall_t1 = std::chrono::steady_clock::now();
    double step_ms = std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();
    metrics_.RecordSample("runtime.auto_interval_wall_ms", step_ms);

    return FinalizeStepSummary(SimErrorCode::kOk, ar.step_or_interval_index,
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
    while (Now() < target_end) {
        const RationalTime t_start = Now();
        auto ar = lifecycle_.Scheduler().RunAutoInterval(target_end);
        if (ar.code != SimErrorCode::kOk) {
            return ar.code;
        }
        AdvanceLidarAcquisitions(ar.interval_end);
        if (ar.interval_end <= t_start) {
            break;
        }
    }
    return SimErrorCode::kOk;
}

// ---------------------------------------------------------------------------
// Read-Only State Sampling, Snapshot Building, and Helpers
// ---------------------------------------------------------------------------

SampledActorState SimEngineApp::SampleActorAt(EntityId id, RationalTime t) const {
    StateSamplePolicy policy{};
    policy.mode = effective_config_.engine.state_sampling_mode;
    policy.on_unavailable = effective_config_.engine.on_unavailable;
    policy.max_horizon_ms = 25.0;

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

    // Fallback for non-analytic models when sampling between last commit and next tick.
    if (res.status == SampleStatus::kWaitingForFutureState) {
        StateSamplePolicy extrap = policy;
        extrap.mode = StateSamplingMode::kExtrapolate;
        extrap.max_horizon_ms = 50.0;
        SampledActorState er = sampling_service_.SampleAt(id, t, extrap);
        if (er.IsAvailable()) return er;

        StateSamplePolicy latest = policy;
        latest.mode = StateSamplingMode::kLatest;
        return sampling_service_.SampleAt(id, t, latest);
    }

    return res;
}

std::shared_ptr<const WorldSnapshot> SimEngineApp::BuildSnapshotAt(RationalTime t) {
    WorldSnapshotData data{};
    data.run_batch = RunBatch();
    data.sample_time = t;
    data.state_version = ecs_world_.StateVersion();
    data.material_version = 1;
    data.origin = road_network_.Origin();
    data.environment_state = weather_system_.GlobalSurfaceState();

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

    // Add Ego (sampled cleanly at t).
    if (ego_entity_.IsValid()) {
        auto es = SampleActorAt(ego_entity_, t);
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

    // Add NPCs (sampled cleanly at t).
    for (const auto& [nid, npc] : npcs_) {
        auto ns = SampleActorAt(nid, t);
        ActorSnapshot a = npc.visual;
        a.entity = nid;
        a.pose = ns.pose;
        a.velocity = ns.velocity;
        a.acceleration = ns.acceleration;
        a.angular_velocity = ns.angular_velocity;
        a.valid = ns.IsAvailable();
        data.actors.push_back(std::move(a));
    }

    return snapshot_pool_.Publish(std::move(data), /*requires_gpu_completion=*/vulkan_active_);
}

std::vector<ActorTrajectoryPoint> SimEngineApp::ActorTrajectory(EntityId id) const {
    auto it = actor_trajectories_.find(id);
    return it == actor_trajectories_.end() ? std::vector<ActorTrajectoryPoint>{} : it->second;
}

const IRaycastBackend& SimEngineApp::ActiveRaycastBackend() const {
#ifdef GS_ENABLE_VULKAN
    if (vulkan_active_ && vulkan_renderer_) {
        return vulkan_renderer_->RaycastBackend();
    }
#endif
    return cpu_raycast_;
}

void SimEngineApp::SyncRaycastPose(EntityId entity, const Transform3f& pose) {
    cpu_raycast_.SetPose(entity, pose);
#ifdef GS_ENABLE_VULKAN
    if (vulkan_active_ && vulkan_renderer_) {
        vulkan_renderer_->RaycastBackend().SetInstancePose(entity, pose);
    }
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
// (100 dynamic vehicles + 100 parked vehicles + 50 pedestrians + 11 cameras)
// ---------------------------------------------------------------------------

StressBenchmarkResult SimEngineApp::RunStressBenchmark(const StressBenchmarkConfig& cfg) {
    StressBenchmarkResult res{};
    res.dynamic_vehicles = cfg.num_dynamic_vehicles;
    res.parked_vehicles = cfg.num_parked_vehicles;
    res.pedestrians = cfg.num_pedestrians;
    res.total_actors = cfg.num_dynamic_vehicles + cfg.num_parked_vehicles + cfg.num_pedestrians;
    res.camera_count = cfg.num_cameras;

    MetricsRegistry metrics(4096);
    MeshAssetLibrary mesh_lib(true);
    MaterialDatabase mat_db(true);

    struct StressActor {
        ActorSnapshot snap{};
        std::unique_ptr<IMotionModel> model;
    };

    std::vector<StressActor> actors;
    actors.reserve(res.total_actors + 25);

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

#ifdef GS_ENABLE_VULKAN
    // Use real GpuScene (MeshTable + InstanceTable + MaterialTable) + MultiViewCuller (32-bit masks).
    MeshTable mesh_table;
    for (uint32_t mid : {BuiltinMeshId::kRoadSegment, BuiltinMeshId::kSedanVehicle,
                         BuiltinMeshId::kPedestrian, BuiltinMeshId::kBuilding}) {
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
    metrics.SetGauge("stress.camera_count", static_cast<double>(res.camera_count));
    res.metrics_json = metrics.ExportJsonSummary();
    return res;
}

}  // namespace gs
