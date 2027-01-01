#pragma once

#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "app/io_bridge.hpp"
#include "engine/assets/config_loader.hpp"
#include "engine/assets/mesh_asset.hpp"
#include "engine/core/diagnostics/metrics.hpp"
#include "engine/core/interfaces/sim_interfaces.hpp"
#include "engine/core/math/geo_coord.hpp"
#include "engine/core/math/math_types.hpp"
#include "engine/core/platform/linux_platform.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"
#include "engine/materials/material_database.hpp"
#include "engine/streaming/collision_chunk_streamer.hpp"
#include "sensors/camera/distortion/ray_lut.hpp"
#include "sensors/camera/isp/pixel_format.hpp"
#include "sensors/camera/models/camera_models.hpp"
#include "sensors/gnss/gnss_sensor.hpp"
#include "sensors/ground_truth.hpp"
#include "sensors/imu/imu_sensor.hpp"
#include "sensors/lidar/lidar_sensor.hpp"
#include "sensors/radar/radar_sensor.hpp"
#include "sensors/stream_registry.hpp"
#include "sensors/ultrasonic/uss_sensor.hpp"
#include "simulation/collision/collision_proxy.hpp"
#include "simulation/control/vehicle_control.hpp"
#include "simulation/physics/jolt_physics_backend.hpp"
#include "simulation/physics/physics_backend_adapter.hpp"
#include "simulation/replay/replay_checkpoint.hpp"
#include "simulation/road/road_network.hpp"
#include "simulation/runtime/lifecycle_controller.hpp"
#include "simulation/sampling/state_sampling_service.hpp"
#include "simulation/scenario/scenario_executor.hpp"
#include "simulation/scenario/traffic_manager.hpp"
#include "simulation/scenario/xosc_parser.hpp"
#include "simulation/snapshot/world_snapshot.hpp"
#include "simulation/vehicle/fmi2_vehicle_model.hpp"
#include "simulation/vehicle/four_wheel_dynamics.hpp"
#include "simulation/vehicle/tir_parser.hpp"
#include "simulation/vehicle/vehicle_dynamics.hpp"
#include "simulation/weather/weather_system.hpp"
#include "simulation/world/ecs_world.hpp"

#ifdef GS_ENABLE_VULKAN
#include "engine/renderer/raytracing/gpu_ranging_sensor.hpp"
#include "engine/renderer/raytracing/map_streaming_bridge.hpp"
#include "engine/renderer/raytracing/photoreal_vulkan_renderer.hpp"
#include "engine/renderer/vulkan_renderer.hpp"
#endif

namespace gs {

// Startup overrides and runtime options for SimEngineApp.
struct SimEngineAppOptions {
    std::string backend_override;  // "", "mock", or "vulkan"
    std::optional<SteppingMode> mode_override;
    std::optional<RationalTime> step_period_override;
    std::optional<RationalTime> tick_period_override;
    bool tick_period_auto_override = false;
    float render_scale = 1.0f;     // Camera render scale (rounded to even dims >= 16)
    std::string dump_frames_dir;   // Optional directory to dump Vulkan camera PPM frames
    std::string dump_lidar_dir;    // Optional directory to dump LiDAR point clouds as .pcd files
    std::string quality = "fast";  // "fast" (raster/compute) or "photoreal" (Vulkan RT Path Tracer)
    uint32_t rt_spp = 8;           // Path-tracing samples per pixel for quality == "photoreal"
    std::string env_preset = "day";  // "day", "wet", "sunset", "night"
    float wetness_override = -1.0f;  // >= 0.0f overrides preset wetness
    std::string asset_library_dir;   // Auto-resolves "asset_library" or GS_SOURCE_DIR "/asset_library" if empty
    int gpu_index = -1;              // Explicit Vulkan physical device index (-1 = auto score)
    std::string gpu_uuid;            // Explicit 32-hex-char Vulkan device UUID (takes precedence)
    bool store_mock_camera_payloads = true;
    bool enable_ground_truth_stream = false;
    bool enable_qa_pixel_stats = false;     // Opt-in full-frame CPU pixel scan (auto-enabled for --dump-frames)
    bool enable_motion_blur = false;        // Enable photoreal camera exposure motion blur
    float exposure_time_s = 0.0f;           // Optional explicit shutter exposure duration (s)
    bool enable_external_memory_export = false;  // Export Vulkan OPAQUE_FD for camera frames (zero-copy CUDA/IPC)
    bool skip_camera_host_readback = false;      // Skip PCIe staging copy when enable_external_memory_export is active
    size_t max_retained_samples = 512;            // Bounded retained delivered samples (0 = unbounded)
    size_t max_retained_trajectory_points = 4096; // Bounded retained trajectory/chassis/lidar points (0 = unbounded)
    IWallClock* wall_clock = nullptr;
    KinematicBicycleParams bicycle_params{};
};

// Zero-copy shared byte buffer so copying a DeliveredSensorRecord between
// current_step_samples_ and bounded history increments a refcount instead of
// deep-copying multi-megabyte camera frames.
class SharedPayloadBuffer {
public:
    using value_type = uint8_t;
    using const_iterator = const uint8_t*;
    using size_type = size_t;

    SharedPayloadBuffer() = default;
    SharedPayloadBuffer(std::vector<uint8_t>&& vec)
        : buf_(vec.empty() ? nullptr : std::make_shared<std::vector<uint8_t>>(std::move(vec))) {}
    SharedPayloadBuffer(const std::vector<uint8_t>& vec)
        : buf_(vec.empty() ? nullptr : std::make_shared<std::vector<uint8_t>>(vec)) {}
    explicit SharedPayloadBuffer(std::shared_ptr<const std::vector<uint8_t>> shared)
        : buf_(shared && !shared->empty() ? std::move(shared) : nullptr) {}

    SharedPayloadBuffer& operator=(std::vector<uint8_t>&& vec) {
        buf_ = vec.empty() ? nullptr : std::make_shared<std::vector<uint8_t>>(std::move(vec));
        return *this;
    }
    SharedPayloadBuffer& operator=(const std::vector<uint8_t>& vec) {
        buf_ = vec.empty() ? nullptr : std::make_shared<std::vector<uint8_t>>(vec);
        return *this;
    }

    bool empty() const noexcept { return !buf_ || buf_->empty(); }
    size_t size() const noexcept { return buf_ ? buf_->size() : 0u; }
    const uint8_t* data() const noexcept { return buf_ ? buf_->data() : nullptr; }
    const_iterator begin() const noexcept { return data(); }
    const_iterator end() const noexcept { return data() ? (data() + size()) : nullptr; }
    const_iterator cbegin() const noexcept { return begin(); }
    const_iterator cend() const noexcept { return end(); }
    uint8_t operator[](size_t i) const noexcept { return (*buf_)[i]; }
    void clear() noexcept { buf_.reset(); }

    const std::shared_ptr<const std::vector<uint8_t>>& Shared() const noexcept { return buf_; }

private:
    std::shared_ptr<const std::vector<uint8_t>> buf_;
};

// Unified delivered sensor sample record captured per step.
struct DeliveredSensorRecord {
    static constexpr SensorType kGroundTruthSensorType = static_cast<SensorType>(7);

    SensorSampleHeader header{};
    SensorType sensor_type = SensorType::kChassis;
    StreamOutputKind output_kind = StreamOutputKind::kChassis;
    bool is_ground_truth = false;
    std::string sensor_id;
    uint32_t width = 0;
    uint32_t height = 0;
    PixelFormat pixel_format = PixelFormat::kRGB24;
    SharedPayloadBuffer payload;
    int exported_opaque_fd = -1;       // Borrowed POSIX OPAQUE_FD (owned by renderer) when external export is active
    uint64_t exported_size_bytes = 0;  // Packed byte size of the exported GPU buffer
    uint32_t exported_stride_bytes = 0;
    bool rendered_by_vulkan = false;
    uint32_t non_black_pixels = 0;
    std::string dumped_ppm_path;

    std::optional<ChassisSample> chassis;
    std::optional<LidarScanOutput> lidar;
    std::optional<UssMeasurement> uss;
    std::optional<RadarFrameOutput> radar;
    std::optional<ImuMeasurement> imu;
    std::optional<GnssMeasurement> gnss;
    std::optional<GroundTruthFrame> ground_truth;
};

struct AppStepSummary {
    SimErrorCode code = SimErrorCode::kOk;
    std::string error;
    uint64_t step_index = 0;
    RationalTime t_start{};
    RationalTime t_end{};
    uint32_t delivered_samples = 0;
    uint32_t ego_commits_in_step = 0;
    uint64_t total_ego_commits = 0;
    bool lidar_scan_completed = false;
    SampledActorState ego_state_at_step_end{};
    std::vector<DeliveredSensorRecord> samples;
};

struct ActorTrajectoryPoint {
    RationalTime time{};
    EntityId entity{};
    Transform3f pose{};
    Vec3f velocity{};
    float speed_mps = 0.0f;
};

struct StressBenchmarkConfig {
    uint32_t num_dynamic_vehicles = 100;
    uint32_t num_parked_vehicles = 100;
    uint32_t num_pedestrians = 50;
    uint32_t num_buildings = 200;
    uint32_t num_trees = 1000;
    uint32_t num_roadside_props = 2000;
    uint32_t num_cameras = 11;  // 7 perspective + 4 fisheye
    uint32_t steps = 5;
    uint64_t seed = 42;
};

struct StressBenchmarkResult {
    bool ok = false;
    std::string error;
    uint32_t dynamic_vehicles = 0;
    uint32_t parked_vehicles = 0;
    uint32_t pedestrians = 0;
    uint32_t buildings = 0;
    uint32_t trees = 0;
    uint32_t roadside_props = 0;
    uint32_t total_actors = 0;
    uint32_t total_scene_instances = 0;
    uint32_t camera_count = 0;
    uint32_t steps_executed = 0;
    uint64_t total_visible_instances_union = 0;
    uint64_t total_draw_calls = 0;
    uint64_t total_triangles = 0;
    uint32_t non_zero_camera_masks = 0;
    bool used_vulkan_culler = false;
    std::string benchmark_scope;
    double avg_step_ms = 0.0;
    double avg_cull_ms = 0.0;
    std::string metrics_json;
};

// Jolt BVH raycast adapter used in no-GPU / mock builds so LiDAR/USS/Radar/ground queries
// execute directly against JoltPhysicsBackend's O(log N) BVH while excluding Ego self-hits.
class JoltRaycastAdapter final : public IRaycastBackend {
public:
    void Configure(const JoltPhysicsBackend* jolt, EntityId exclude_entity = {}) {
        jolt_ = jolt;
        exclude_entity_ = exclude_entity;
    }

    RayHit TraceRay(const RayQuery& query) const override;
    std::vector<RayHit> TraceRayMultiHit(const RayQuery& query,
                                         uint32_t max_hits) const override;

private:
    const JoltPhysicsBackend* jolt_ = nullptr;
    EntityId exclude_entity_{};
};

// Top-level engine application orchestrator integrating all 8 gs-sim libraries.
class SimEngineApp {
public:
    static constexpr uint32_t kTrafficGantryMeshGreen = 1050u;
    static constexpr uint32_t kTrafficGantryMeshRed = 1051u;
    static constexpr uint32_t kTrafficGantryMeshYellow = 1052u;
    static constexpr uint32_t kTrafficGantryMeshOff = 1053u;

    explicit SimEngineApp(SimEngineAppOptions options = {});
    ~SimEngineApp();

    SimEngineApp(const SimEngineApp&) = delete;
    SimEngineApp& operator=(const SimEngineApp&) = delete;

    // Load 4-file YAML hierarchy, validate cross-module constraints, initialize & load scene.
    // On any config error, returns !ok with exact diagnostics and NEVER enters Ready.
    ConfigLoadResult LoadConfig(const std::string& run_yaml_path,
                                const ConfigLoadOptions& load_opts = {});

    // Initialize and load scene from a programmatically constructed EffectiveConfig.
    SimErrorCode InitializeWithConfig(const EffectiveConfig& config);

    // Lifecycle controls.
    SimErrorCode Start();
    SimErrorCode Pause();
    SimErrorCode Resume();
    SimErrorCode Stop();
    SimErrorCode Reset();
    SimErrorCode Checkpoint(CheckpointData* out);
    SimErrorCode RestoreCheckpoint(const CheckpointData& cp);

    // Stepping API across all 3 modes (synchronous, real_time, fast).
    AppStepSummary Step();
    AppStepSummary RunAutoInterval();
    std::vector<AppStepSummary> RunSteps(uint32_t num_steps);
    SimErrorCode RunUntil(RationalTime target_end);

    // Custom scenario, actors, weather, and closed-loop ego control APIs.
    EntityId EgoEntity() const { return ego_entity_; }
    EntityId AddNpcActor(const std::string& name,
                         std::unique_ptr<IMotionModel> model,
                         const ActorSnapshot& visual_desc,
                         bool enable_collision = true);
    EntityId AddStaticProp(const std::string& name,
                           const ActorSnapshot& prop_desc,
                           bool enable_collision = true);

    uint32_t GrantEgoControlAuthority(const std::string& source,
                                      uint32_t domain_mask = kAllControlDomainsMask);
    CommandSubmitResult SubmitEgoControl(const VehicleCommand& cmd);
    void SetWeatherPreset(WeatherPreset preset);

    // Pure read-only sampling & inspection.
    SampledActorState SampleActorAt(EntityId id, RationalTime t) const;
    std::shared_ptr<const WorldSnapshot> BuildSnapshotAt(RationalTime t,
                                                         bool requires_gpu_completion = false);

    // Accessors for verification, telemetry, and subsystems.
    LifecycleState State() const { return lifecycle_.State(); }
    RunBatchId RunBatch() const { return lifecycle_.RunBatch(); }
    RationalTime Now() const { return lifecycle_.Clock().Now(); }
    const EffectiveConfig& Config() const { return effective_config_; }
    const std::string& ActiveBackend() const { return active_backend_; }
    TrafficManager& TrafficMgr() { return traffic_manager_; }
    const TrafficManager& TrafficMgr() const { return traffic_manager_; }
    ReplayLog& Replay() { return replay_log_; }
    const ReplayLog& Replay() const { return replay_log_; }
    void SetReplayRecordingEnabled(bool enabled) { replay_recording_enabled_ = enabled; }
    const std::string& ActiveQuality() const { return active_quality_; }
    bool IsVulkanCompiled() const;
    bool IsVulkanActive() const { return vulkan_active_; }
    bool IsPhotorealActive() const { return photoreal_active_; }
    const std::string& LastError() const { return last_error_; }

    uint64_t TotalEgoCommits() const { return total_ego_commits_; }
    uint64_t TotalDeliveredSamples() const { return total_delivered_samples_count_; }
    const std::vector<ActorTrajectoryPoint>& EgoTrajectory() const;
    std::vector<ActorTrajectoryPoint> ActorTrajectory(EntityId id) const;
    const std::vector<DeliveredSensorRecord>& AllDeliveredSamples() const;
    const std::vector<ChassisSample>& ChassisSamples() const;
    const std::vector<LidarScanOutput>& LidarScans() const;
    const std::vector<std::string>& DumpedFramePaths() const { return dumped_frame_paths_; }

    // Live traffic signal state synced from RoadNetwork::Signals() every tick.
    const std::string& ActiveTrafficSignalId() const { return active_traffic_signal_id_; }
    SignalPhase ActiveTrafficSignalPhase() const { return active_traffic_signal_phase_; }
    uint32_t ActiveTrafficSignalMeshId() const;

    // Active raycast backend (SceneRaycastBackend when Vulkan active; Jolt BVH in nogpu/mock).
    const IRaycastBackend& ActiveRaycastBackend() const;

#ifdef GS_ENABLE_VULKAN
    // Diagnostic helper returning the constructed PhotorealCameraView (shutter/motion-blur config).
    std::optional<PhotorealCameraView> InspectPhotorealCameraView(
        const std::string& camera_id, RationalTime t) const;
#endif

    ScenarioExecutor& Scenario() { return scenario_executor_; }
    const ScenarioExecutor& Scenario() const { return scenario_executor_; }
    NpcLodManager& NpcLod() { return npc_lod_manager_; }
    const NpcLodManager& NpcLod() const { return npc_lod_manager_; }
    WeatherSystem& Weather() { return weather_system_; }
    const WeatherSystem& Weather() const { return weather_system_; }
    RoadNetwork& Road() { return road_network_; }
    const RoadNetwork& Road() const { return road_network_; }
    EcsWorld& World() { return ecs_world_; }
    const EcsWorld& World() const { return ecs_world_; }
    MaterialDatabase& Materials() { return material_db_; }
    const MaterialDatabase& Materials() const { return material_db_; }
    IPhysicsBackend* PhysicsBackend() { return jolt_physics_.get(); }
    const IPhysicsBackend* PhysicsBackend() const { return jolt_physics_.get(); }
    JoltPhysicsBackend* JoltPhysics() { return jolt_physics_.get(); }
    const JoltPhysicsBackend* JoltPhysics() const { return jolt_physics_.get(); }
    CollisionChunkStreamer* CollisionStreamer() { return collision_chunk_streamer_.get(); }
    const CollisionChunkStreamer* CollisionStreamer() const { return collision_chunk_streamer_.get(); }
    WorldSnapshotPool& SnapshotPool() { return snapshot_pool_; }
    const WorldSnapshotPool& SnapshotPool() const { return snapshot_pool_; }
    FaultInjectionController& Faults() { return fault_controller_; }
    const FaultInjectionController& Faults() const { return fault_controller_; }
    VehicleControlManager* EgoControl() { return ego_control_.get(); }
    const VehicleControlManager* EgoControl() const { return ego_control_.get(); }
    IVehicleDynamicsModel* EgoDynamics() { return ego_dynamics_.get(); }
    const IVehicleDynamicsModel* EgoDynamics() const { return ego_dynamics_.get(); }
    ChassisSensor* Chassis() { return chassis_sensor_.get(); }
    const ChassisSensor* Chassis() const { return chassis_sensor_.get(); }
    StreamRegistry& Streams() { return stream_registry_; }
    const StreamRegistry& Streams() const { return stream_registry_; }
    LifecycleController& Lifecycle() { return lifecycle_; }
    const LifecycleController& Lifecycle() const { return lifecycle_; }
    MetricsRegistry& Metrics() { return metrics_; }
    const MetricsRegistry& Metrics() const { return metrics_; }
    app::IoBridge& Io() { return io_bridge_; }
    const app::IoBridge& Io() const { return io_bridge_; }

    std::string ExportMetricsJson() const { return metrics_.ExportJsonSummary(); }
    bool SaveMetricsJson(const std::string& path, std::string* error_out = nullptr) const;

    // Built-in 1 km x 1 km stress benchmark (100 dynamic + 100 parked + 50 pedestrians +
    // 200 buildings + 1,000 trees + 2,000 roadside props + 11 cameras).
    static StressBenchmarkResult RunStressBenchmark(const StressBenchmarkConfig& cfg = {});

private:
    struct CameraRuntime {
        SensorConfig cfg{};
        uint32_t stream_id = 0;
        uint32_t render_width = 0;
        uint32_t render_height = 0;
        Transform3f t_vehicle_cam = Transform3f::Identity();
        CameraIntrinsics intrinsics{};
        Vec4f brown_conrady_k{0.0f, 0.0f, 0.0f, 0.0f};
        float max_fov_rad = 190.0f * kPiF / 180.0f;
        std::unique_ptr<ICameraModel> model;
        std::shared_ptr<const RayDirectionLut> ray_lut;
        PixelLayoutDescriptor pixel_layout{};
        uint64_t frame_seq = 0;
        Transform3f prev_t_world_cam = Transform3f::Identity();
        bool has_prev_pose = false;
    };

    struct LidarRuntime {
        SensorConfig cfg{};
        uint32_t stream_id = 0;
        std::unique_ptr<LidarSensor> sensor;
        RationalTime last_acq_time{0, 1};
        std::optional<LidarScanOutput> last_gpu_scan;
    };

    struct ImuPrevState {
        bool valid = false;
        RationalTime last_time{0, 1};
        Vec3f last_omega_world{};
    };

    struct NpcRuntime {
        EntityId entity{};
        EntityId ecs_entity{};
        std::string name;
        uint64_t task_id = 0;
        std::unique_ptr<IMotionModel> model;
        ActorSnapshot visual{};
        Transform3f initial_pose = Transform3f::Identity();
        Vec3f initial_velocity{};
        bool collision_enabled = true;
        std::optional<RationalTime> scheduled_time;
    };

    // Single-pass per-timestamp actor pose cache shared across NpcLodManager,
    // BuildSnapshotAt, and UpdatePhotorealDynamicInstances to avoid redundant sampling.
    struct TickActorPoseCache {
        bool valid = false;
        RationalTime time{};
        uint64_t state_version = 0;
        bool has_ego = false;
        SampledActorState ego{};
        std::unordered_map<uint64_t, SampledActorState> actors;
    };

    SimErrorCode ApplyOptionsToConfig(EffectiveConfig& cfg, std::string* error_out) const;
    SimErrorCode OnLoadScene(const EffectiveConfig& cfg, RunBatchId batch);
    SimErrorCode OnWarmup(const EffectiveConfig& cfg, RunBatchId batch);
    SimErrorCode OnResetInitialState(RunBatchId batch);
    void OnStopBatch(RunBatchId batch, const std::string& reason);
    std::string OnSerializeWorldState(RunBatchId batch);
    SimErrorCode OnDeserializeWorldState(RunBatchId batch, const std::string& blob);
    SimErrorCode OnPostRestoreWarmup(const EffectiveConfig& cfg, RunBatchId batch);

    SimErrorCode InitializePhysicsBackend(const EffectiveConfig& cfg);
    void ConfigurePhysicsLayerPolicies();
    void RegisterEntityPhysicsProxy(EntityId id, bool is_static, float mass_override = -1.0f);
    void RegisterRaycastOnlyProxy(EntityId id,
                                  const Transform3f& pose,
                                  const Vec3f& half_extents,
                                  MaterialHandle material,
                                  bool is_static);
    WheelGroundContact QueryGroundContactAt(const Vec3f& wheel_world_pos) const;
    void InitializeCollisionStreaming(const EffectiveConfig& cfg, bool wait_initial);
    void UpdateCollisionStreamingForEgo();
    size_t ApplyStreamedColliderOps();
    void EnsureDefaultTrafficSignal();
    SignalPhase SyncTrafficSignalPhase(RationalTime t);

    SimErrorCode InitializeEgoDynamics(const EffectiveConfig& cfg,
                                       const Transform3f& initial_pose,
                                       float initial_speed_mps);
    void SyncWeatherFromOptions();
    void SyncEgoDynamicsSurfaceState();
    SimErrorCode LoadXoscScenarioIfConfigured(const EffectiveConfig& cfg);

    SimErrorCode BuildInitialWorldScene(const EffectiveConfig& cfg, RunBatchId batch);
    void SetupSensorsAndStreams(const EffectiveConfig& cfg, RunBatchId batch);
    void RegisterSchedulerTasks(const EffectiveConfig& cfg);
    void ScheduleNpcNextUpdate(NpcRuntime& npc);

    void ExecuteStage01InputFilter(RationalTime t);
    void ExecuteEgoStage02(RationalTime t);
    void ExecuteNpcStage02(EntityId entity, RationalTime t);
    void ScheduleCommitForTimestamp(RationalTime t);
    void ExecuteStage03And04Commit(RationalTime t);
    void ExecuteStage06Scenario(RationalTime t);
    void ExecuteStage07ControlLatch(RationalTime t);

    void ExecuteChassisSensor(const SensorConfig& scfg, uint32_t stream_id,
                              RationalTime t, uint64_t occ_seq);
    void ExecuteCameraSensor(CameraRuntime& cam, RationalTime t, uint64_t occ_seq);
    void AdvanceLidarAcquisitions(RationalTime t_end);
    void ExecuteUssSensor(const SensorConfig& scfg, uint32_t stream_id,
                          RationalTime t, uint64_t occ_seq);
    void ExecuteRadarSensor(const SensorConfig& scfg, uint32_t stream_id,
                            RationalTime t, uint64_t occ_seq);
    void ExecuteImuSensor(const SensorConfig& scfg, uint32_t stream_id,
                          RationalTime t, uint64_t occ_seq);
    void ExecuteGnssSensor(const SensorConfig& scfg, uint32_t stream_id,
                           RationalTime t, uint64_t occ_seq);
    void ExecuteGroundTruth(RationalTime t);

    void EnsureTickPoseCache(RationalTime t) const;
    void InvalidateTickPoseCache();
    SampledActorState GetCachedActorState(EntityId id, RationalTime t) const;

    void RecordDeliveredSample(DeliveredSensorRecord&& rec);
    void RecordEgoTrajectoryPoint(const ActorTrajectoryPoint& pt);
    void RecordActorTrajectoryPoint(EntityId id, const ActorTrajectoryPoint& pt);
    void RecordChassisSample(ChassisSample&& sample);
    void RecordLidarScan(LidarScanOutput&& scan);
    void ClearRetainedBuffers();

    void SyncRaycastPose(EntityId entity, const Transform3f& pose);
    DiscreteActorState BuildDiscreteState(EntityId entity) const;
    void RefreshEcsFromEgoState();
    void RefreshEcsFromNpc(const NpcRuntime& npc);
    void ReanchorNpcModelAt(NpcRuntime& npc,
                            RationalTime t_anchor,
                            const Transform3f& pose,
                            const Vec3f& vel,
                            const Vec3f& ang_vel);
    AppStepSummary FinalizeStepSummary(SimErrorCode code, uint64_t step_idx,
                                       RationalTime t_start, RationalTime t_end);

    SimEngineAppOptions options_{};
    EffectiveConfig effective_config_{};
    std::string active_backend_ = "mock";
    std::string active_quality_ = "fast";
    bool vulkan_active_ = false;
    bool photoreal_active_ = false;
    std::string last_error_;

    // Core simulation & world subsystems (sole Jolt Physics v5.2.0 backend + async collision streaming).
    MaterialDatabase material_db_{true};
    MeshAssetLibrary mesh_lib_{true};
    RoadNetwork road_network_{};
    EcsWorld ecs_world_{};
    std::unique_ptr<JoltPhysicsBackend> jolt_physics_;
    std::unique_ptr<CollisionChunkStreamer> collision_chunk_streamer_;
    bool collision_streaming_active_ = false;
    WeatherSystem weather_system_{};
    StateSamplingService sampling_service_{1, 512};
    WorldSnapshotPool snapshot_pool_{32};
    ScenarioExecutor scenario_executor_{};
    TrafficManager traffic_manager_{};
    NpcLodManager npc_lod_manager_{};
    ReplayLog replay_log_{};
    bool replay_recording_enabled_ = true;
    MetricsRegistry metrics_{4096};

    void RecordReplayStepFrame(uint64_t step_index, RationalTime t);

    // Runtime & I/O subsystems.
    LifecycleController lifecycle_;
    StreamRegistry stream_registry_{1};
    FaultInjectionController fault_controller_{};
    app::IoBridge io_bridge_{};
    RayLutCache ray_lut_cache_{};
    GroundTruthExtractor gt_extractor_{};
    JoltRaycastAdapter jolt_raycast_adapter_{};
    std::optional<RationalTime> auto_interval_clamp_end_;

    // Live traffic signal state synced from TrafficSignalController.
    std::string active_traffic_signal_id_ = "urban_gantry_main";
    SignalPhase active_traffic_signal_phase_ = SignalPhase::kGreen;

    // Reusable single-pass per-timestamp actor pose cache.
    mutable TickActorPoseCache tick_pose_cache_{};

#ifdef GS_ENABLE_VULKAN
    struct PhotorealDynamicVehicle {
        size_t instance_index = 0;
        EntityId entity{};
        std::string name;
        Transform3f initial_pose = Transform3f::Identity();
        Vec3f velocity{};
    };

    struct PendingPhotorealCameraTask {
        std::string camera_id;
        RationalTime sample_time{};
        uint64_t occ_seq = 0;
        SensorSampleHeader header{};
    };

    SimErrorCode InitializePhotorealRenderer(std::string* error_out);
    bool SetupPhotorealUrbanScene(std::string* error_out);
    bool UpdatePhotorealDynamicInstances(RationalTime t,
                                         std::string* error_out = nullptr,
                                         bool defer_gpu_build = false);
    void SyncPhotorealAnalyticLights(const SampledActorState& ego_snap);
    PhotorealCameraView BuildPhotorealCameraView(const CameraRuntime& cam,
                                                 const Transform3f& t_world_cam,
                                                 const SampledActorState& ego_snap,
                                                 RationalTime t) const;
    void FinalizePhotorealCameraOutput(CameraRuntime& cam,
                                       const SensorSampleHeader& hdr,
                                       uint64_t occ_seq,
                                       RationalTime t,
                                       const Transform3f& t_world_cam,
                                       bool render_ok,
                                       PhotorealRenderOutput& pout,
                                       double extra_ddgi_ms);
    void FlushPhotorealCameraBatch(RationalTime t);
    void RecordPhotorealMetrics(const PhotorealRenderOutput& out, double extra_ddgi_ms);

    std::unique_ptr<VulkanRenderer> vulkan_renderer_;
    std::unique_ptr<PhotorealVulkanRenderer> photoreal_renderer_;
    std::unique_ptr<GpuRangingSensorPipeline> gpu_ranging_pipeline_;
    std::unique_ptr<MapStreamingSceneBridge> map_streaming_bridge_;
    bool photoreal_map_streaming_active_ = false;
    std::string resolved_asset_library_dir_;
    std::vector<PhotorealInstanceInput> photoreal_base_instances_;
    std::vector<PhotorealDynamicVehicle> photoreal_dynamic_vehicles_;
    std::vector<Vec3f> photoreal_instance_velocities_;
    std::vector<Vec3f> photoreal_instance_angular_velocities_;
    size_t photoreal_gantry_instance_index_ = std::numeric_limits<size_t>::max();
    std::optional<RationalTime> pending_photoreal_batch_time_;
    std::vector<PendingPhotorealCameraTask> pending_photoreal_camera_batch_;
    uint32_t photoreal_npc_sedan_mesh_id_ = 0;
    bool photoreal_scene_uploaded_ = false;
    bool photoreal_ddgi_initialized_ = false;
    Vec3f photoreal_last_ddgi_ego_pos_{0.0f, 0.0f, 0.0f};
    std::optional<RationalTime> photoreal_last_tlas_sync_time_;
    std::optional<RationalTime> photoreal_last_ddgi_sync_time_;
#endif

    // Ego state & control.
    EntityId ego_entity_{};
    Transform3f initial_ego_pose_ = Transform3f::Identity();
    float initial_ego_speed_mps_ = 0.0f;
    std::unique_ptr<VehicleControlManager> ego_control_;
    std::unique_ptr<IVehicleDynamicsModel> ego_dynamics_;
    std::unique_ptr<ChassisSensor> chassis_sensor_;
    ChassisSubscriptionRequest chassis_sub_{};
    RationalTime ego_last_commit_time_{0, 1};
    uint64_t total_ego_commits_ = 0;

    // NPCs & static props.
    std::map<EntityId, NpcRuntime> npcs_;
    std::vector<EntityId> static_props_;
    uint64_t next_npc_task_id_ = 10000;

    // Configured sensor runtimes.
    uint32_t chassis_stream_id_ = 0;
    uint32_t gt_stream_id_ = 0;
    std::map<std::string, CameraRuntime> cameras_;
    std::map<std::string, LidarRuntime> lidars_;
    std::map<std::string, std::pair<uint32_t, std::unique_ptr<UssSensor>>> uss_sensors_;
    std::map<std::string, std::pair<uint32_t, std::unique_ptr<RadarSensor>>> radar_sensors_;
    std::map<std::string, std::pair<uint32_t, std::unique_ptr<ImuSensor>>> imu_sensors_;
    std::map<std::string, ImuPrevState> imu_prev_state_;
    std::map<std::string, std::pair<uint32_t, std::unique_ptr<GnssSensor>>> gnss_sensors_;
    std::map<std::string, RadarFrameOutput> last_gpu_radar_frames_;

    // Per-timestamp pending physics commits & multi-rate active segment cache.
    std::optional<RationalTime> pending_commit_time_;
    std::vector<MotionSegment> pending_segments_;
    std::map<EntityId, MotionSegment> active_segments_;
    std::vector<CollisionEvent> last_interval_collisions_;

    // Per-step accumulators & bounded sliding-window history rings.
    uint64_t next_step_request_id_ = 1;
    uint32_t current_step_ego_commits_ = 0;
    bool current_step_lidar_completed_ = false;
    uint64_t total_delivered_samples_count_ = 0;
    std::vector<DeliveredSensorRecord> current_step_samples_;
    std::deque<DeliveredSensorRecord> all_delivered_samples_ring_;
    mutable std::vector<DeliveredSensorRecord> all_delivered_samples_cache_;
    mutable bool all_delivered_samples_dirty_ = false;

    std::deque<ChassisSample> chassis_samples_ring_;
    mutable std::vector<ChassisSample> chassis_samples_cache_;
    mutable bool chassis_samples_dirty_ = false;

    std::deque<LidarScanOutput> lidar_scans_ring_;
    mutable std::vector<LidarScanOutput> lidar_scans_cache_;
    mutable bool lidar_scans_dirty_ = false;

    std::vector<std::string> dumped_frame_paths_;

    std::deque<ActorTrajectoryPoint> ego_trajectory_ring_;
    mutable std::vector<ActorTrajectoryPoint> ego_trajectory_cache_;
    mutable bool ego_trajectory_dirty_ = false;
    std::map<EntityId, std::deque<ActorTrajectoryPoint>> actor_trajectories_ring_;
};

}  // namespace gs
