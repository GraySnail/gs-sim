#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "app/sim_engine_app.hpp"

using namespace gs;
namespace fs = std::filesystem;

namespace {

class ScopedTempDir {
public:
    explicit ScopedTempDir(const std::string& tag) {
        path_ = fs::temp_directory_path() / ("gs_sim_e2e_" + tag);
        std::error_code ec;
        fs::remove_all(path_, ec);
        fs::create_directories(path_);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        fs::remove_all(path_, ec);
    }
    const fs::path& Path() const { return path_; }

private:
    fs::path path_;
};

std::string ReadTextFile(const fs::path& p) {
    std::ifstream ifs(p);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

void WriteTextFile(const fs::path& p, const std::string& content) {
    fs::create_directories(p.parent_path());
    std::ofstream ofs(p);
    ofs << content;
}

void ReplaceAll(std::string& s, const std::string& from, const std::string& to) {
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

fs::path FindExamplesDir() {
    const fs::path candidates[] = {
        fs::path("/home/antigravity/GraySnail/gs-sim/docs/examples"),
        fs::path("docs/examples"),
        fs::path("../docs/examples"),
        fs::path("../../docs/examples"),
    };
    for (const auto& c : candidates) {
        if (fs::exists(c / "run.yaml")) return c;
    }
    return fs::path("/home/antigravity/GraySnail/gs-sim/docs/examples");
}

void CopyExamplesTo(const fs::path& dst) {
    fs::path src = FindExamplesDir();
    for (const char* name : {"run.yaml", "engine.yaml", "rig.yaml", "sensors.yaml"}) {
        WriteTextFile(dst / name, ReadTextFile(src / name));
    }
}

EffectiveConfig BuildCutInConfig(SteppingMode mode, int num_cameras) {
    EffectiveConfig cfg{};
    cfg.frozen = true;
    cfg.config_version = 1;
    cfg.config_hash = "e2e_cutin_cfg";

    cfg.run.use_case = "sil";
    cfg.run.scene = "builtin/straight_road";
    cfg.run.map_package = "builtin/straight_road_v1";
    cfg.run.seed = 42;
    cfg.run.has_seed = true;
    cfg.run.time.mode = mode;
    if (mode == SteppingMode::kSynchronous) {
        cfg.run.time.step_period = RationalTime(1, 30);
        cfg.run.time.completion = CompletionLevel::kCallbackCompleted;
        cfg.run.time.step_timeout_ms = 5000;
    } else {
        cfg.run.time.tick_period = RationalTime(1, 30);
        cfg.run.time.tick_period_auto = false;
        cfg.run.time.strict = false;
    }

    cfg.engine.sensor_backend = "mock";
    cfg.engine.collision_enabled = true;
    cfg.engine.state_sampling_mode = StateSamplingMode::kInterpolate;
    cfg.engine.on_unavailable = OnUnavailablePolicy::kReportInvalid;
    cfg.engine.monitoring_enabled = true;

    cfg.rig.ego.id = "ego";
    cfg.rig.ego.model = "builtin/constant_velocity";
    cfg.rig.ego.speed_mps = 12.0;
    cfg.rig.ego.has_speed_mps = true;
    cfg.rig.ego.dynamics_hz = 100.0;
    cfg.rig.ego.dynamics_rate_num = 100;
    cfg.rig.ego.dynamics_rate_den = 1;
    cfg.rig.ego.provides_analytic_segments = true;

    // Always include 100 Hz chassis sensor.
    SensorConfig chassis{};
    chassis.id = "chassis";
    chassis.type = SensorType::kChassis;
    chassis.frequency_hz = 100.0;
    chassis.frequency_num = 100;
    chassis.frequency_den = 1;
    chassis.phase = RationalTime(0, 1);
    chassis.measurement = MeasurementMode::kIdeal;
    chassis.fields = "all";
    cfg.sensors.id_to_index[chassis.id] = cfg.sensors.sensors.size();
    cfg.sensors.sensors.push_back(chassis);

    for (int i = 0; i < num_cameras; ++i) {
        SensorConfig cam{};
        cam.id = (i == 0) ? "front" : ("cam_" + std::to_string(i));
        cam.type = SensorType::kCamera;
        cam.calibration = (i < 7) ? "builtin/front_pinhole" : "builtin/rear_fisheye";
        cam.frequency_hz = (i < 7) ? 30.0 : 20.0;
        cam.frequency_num = (i < 7) ? 30 : 20;
        cam.frequency_den = 1;
        cam.phase = RationalTime(0, 1);
        cam.measurement = MeasurementMode::kRealistic;
        cam.projection = (i < 7) ? CameraProjection::kPinhole : CameraProjection::kFisheye;
        cam.width = 160;
        cam.height = 120;
        cam.pixel_format = (i < 7) ? PixelFormat::kRGB24 : PixelFormat::kNV12;
        cfg.sensors.id_to_index[cam.id] = cfg.sensors.sensors.size();
        cfg.sensors.sensors.push_back(cam);
    }

    return cfg;
}

EntityId AttachCutInScenario(SimEngineApp& app) {
    // Spawn cut-in NPC ahead at x = 25 m, y = 3.5 m (adjacent left lane) moving East at 10 m/s.
    EntityId npc_id{9001, 1};
    ActorSnapshot vis{};
    vis.entity = npc_id;
    vis.name = "cutin_npc";
    vis.mesh_id = BuiltinMeshId::kSedanVehicle;
    vis.material = {BuiltinMaterialId::kCarPaint, 1};
    vis.semantic_class_id = SemanticClassId::kVehicle;
    vis.pose = Transform3f{{25.0f, 3.5f, 0.0f}, Quatf::Identity()};
    vis.velocity = {10.0f, 0.0f, 0.0f};
    vis.half_extents = {2.25f, 0.95f, 0.75f};

    auto model = std::make_unique<ParametricMotionModel>(
        npc_id, vis.pose, 10.0, RationalTime::FromRateHz(40));
    EntityId added = app.AddNpcActor("cutin_npc", std::move(model), vis, /*enable_collision=*/true);

    // OpenSCENARIO trigger: at t >= 120 ms, cut in laterally (-3.5 m) over 1.0 s.
    ScenarioCondition cond{};
    cond.name = "t_ge_120ms";
    cond.kind = ConditionKind::kSimulationTime;
    cond.rule = ComparisonRule::kGreaterOrEqual;
    cond.edge = ConditionEdge::kRising;
    cond.threshold = 0.12;

    ConditionGroup grp{};
    grp.name = "start_cutin";
    grp.conditions.push_back(cond);

    ScenarioAction act{};
    act.action_id = "npc_cutin_lane_change";
    act.target_entity = added;
    act.type = ScenarioActionType::kLaneChangeAction;
    act.strategy = ActionActivationStrategy::kAnalyticSegment;
    act.target_lateral_offset_m = -3.5;
    act.duration_s = 1.0;

    ScenarioTrigger trig{};
    trig.name = "trigger_cutin";
    trig.groups.push_back(grp);
    trig.single_shot = true;
    trig.actions.push_back(act);
    app.Scenario().AddTrigger(trig);

    return added;
}

void ExpectTrajectoriesBitIdentical(const std::vector<ActorTrajectoryPoint>& a,
                                    const std::vector<ActorTrajectoryPoint>& b) {
    ASSERT_EQ(a.size(), b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        EXPECT_EQ(a[i].time, b[i].time) << "mismatch at idx=" << i;
        EXPECT_FLOAT_EQ(a[i].pose.translation.x, b[i].pose.translation.x) << "idx=" << i;
        EXPECT_FLOAT_EQ(a[i].pose.translation.y, b[i].pose.translation.y) << "idx=" << i;
        EXPECT_FLOAT_EQ(a[i].pose.translation.z, b[i].pose.translation.z) << "idx=" << i;
        EXPECT_FLOAT_EQ(a[i].velocity.x, b[i].velocity.x) << "idx=" << i;
        EXPECT_FLOAT_EQ(a[i].velocity.y, b[i].velocity.y) << "idx=" << i;
        EXPECT_FLOAT_EQ(a[i].velocity.z, b[i].velocity.z) << "idx=" << i;
    }
}

}  // namespace

// ============================================================================
// 1. P1-5 Positive Example: docs/examples/run.yaml (4, 5, 7 samples; 10 ego commits)
// ============================================================================

TEST(E2EAcceptanceTest, P1_5_PositiveExampleDocsRunYaml) {
    fs::path run_yaml = FindExamplesDir() / "run.yaml";
    ASSERT_TRUE(fs::exists(run_yaml)) << "Missing " << run_yaml;

    SimEngineApp app;
    ConfigLoadResult loaded = app.LoadConfig(run_yaml.string());
    ASSERT_TRUE(loaded.ok) << (loaded.diagnostics.empty() ? "" : loaded.diagnostics[0].message);
    EXPECT_EQ(app.State(), LifecycleState::kReady);
    EXPECT_EQ(app.ActiveBackend(), "mock");

    ASSERT_EQ(app.Start(), SimErrorCode::kOk);
    EXPECT_EQ(app.State(), LifecycleState::kRunning);

    // Step 1: (0, 1/30 s] -> 3 chassis + 1 front = 4 samples; 3 ego commits; analytic x = 1/3 m.
    AppStepSummary s1 = app.Step();
    ASSERT_EQ(s1.code, SimErrorCode::kOk);
    EXPECT_EQ(s1.t_end, RationalTime(1, 30));
    EXPECT_EQ(s1.delivered_samples, 4u);
    EXPECT_EQ(s1.ego_commits_in_step, 3u);
    EXPECT_EQ(s1.total_ego_commits, 3u);
    EXPECT_FALSE(s1.lidar_scan_completed);
    EXPECT_TRUE(s1.ego_state_at_step_end.IsAvailable());
    EXPECT_EQ(s1.ego_state_at_step_end.eval_method, SampleEvalMethod::kAnalytic);
    EXPECT_NEAR(s1.ego_state_at_step_end.pose.translation.x, 1.0 / 3.0, 1e-5);
    EXPECT_NEAR(s1.ego_state_at_step_end.pose.translation.y, 0.0, 1e-6);

    // Step 2: (1/30, 2/30 s] -> 3 chassis + 1 front + 1 rear = 5 samples; 3 ego commits (total 6).
    AppStepSummary s2 = app.Step();
    ASSERT_EQ(s2.code, SimErrorCode::kOk);
    EXPECT_EQ(s2.t_end, RationalTime(2, 30));
    EXPECT_EQ(s2.delivered_samples, 5u);
    EXPECT_EQ(s2.ego_commits_in_step, 3u);
    EXPECT_EQ(s2.total_ego_commits, 6u);
    EXPECT_FALSE(s2.lidar_scan_completed);
    EXPECT_NEAR(s2.ego_state_at_step_end.pose.translation.x, 2.0 / 3.0, 1e-5);

    // Step 3: (2/30, 3/30 = 1/10 s] -> 4 chassis + 1 front + 1 rear + 1 lidar = 7 samples; 4 ego commits (total 10).
    AppStepSummary s3 = app.Step();
    ASSERT_EQ(s3.code, SimErrorCode::kOk);
    EXPECT_EQ(s3.t_end, RationalTime(1, 10));
    EXPECT_EQ(s3.delivered_samples, 7u);
    EXPECT_EQ(s3.ego_commits_in_step, 4u);
    EXPECT_EQ(s3.total_ego_commits, 10u);
    EXPECT_TRUE(s3.lidar_scan_completed);
    EXPECT_NEAR(s3.ego_state_at_step_end.pose.translation.x, 1.0, 1e-5);

    // Verify full LiDAR scan delivered on Step 3 and IO bridge accounted for all 16 samples.
    ASSERT_EQ(app.LidarScans().size(), 1u);
    EXPECT_TRUE(app.LidarScans()[0].complete);
    EXPECT_FLOAT_EQ(app.LidarScans()[0].accumulated_azimuth_deg, 360.0f);
    EXPECT_EQ(app.TotalEgoCommits(), 10u);
    EXPECT_EQ(app.AllDeliveredSamples().size(), 16u);
    EXPECT_EQ(app.Io().RegisteredStreamCount(), 4u);
    EXPECT_EQ(app.Io().PublishedSampleCount(), 16u);
    EXPECT_EQ(app.Io().BufferPoolFreeSlots(), 64u);

    ASSERT_EQ(app.Stop(), SimErrorCode::kOk);
    EXPECT_EQ(app.State(), LifecycleState::kStopped);
}

// ============================================================================
// 2. P1-5 Negative Cases: Invalid configs fail before Ready with exact error codes
// ============================================================================

TEST(E2EAcceptanceTest, P1_5_AllSixNegativeCasesFailBeforeReady) {
    // 1. TIME_MODE_CONFLICT
    {
        ScopedTempDir tmp("neg1_time");
        CopyExamplesTo(tmp.Path());
        std::string txt = ReadTextFile(tmp.Path() / "run.yaml");
        ReplaceAll(txt, "step_period: {num: 1, den: 30}",
                   "step_period: {num: 1, den: 30}\n    tick_period: auto");
        WriteTextFile(tmp.Path() / "run.yaml", txt);

        SimEngineApp app;
        auto res = app.LoadConfig((tmp.Path() / "run.yaml").string());
        EXPECT_FALSE(res.ok);
        EXPECT_TRUE(res.HasError(SimErrorCode::kTimeModeConflict));
        EXPECT_NE(app.State(), LifecycleState::kReady);
    }

    // 2. INVALID_FREQUENCY
    {
        ScopedTempDir tmp("neg2_freq");
        CopyExamplesTo(tmp.Path());
        std::string txt = ReadTextFile(tmp.Path() / "sensors.yaml");
        ReplaceAll(txt, "frequency_hz: 30", "frequency_hz: 0");
        WriteTextFile(tmp.Path() / "sensors.yaml", txt);

        SimEngineApp app;
        auto res = app.LoadConfig((tmp.Path() / "run.yaml").string());
        EXPECT_FALSE(res.ok);
        EXPECT_TRUE(res.HasError(SimErrorCode::kInvalidFrequency));
        EXPECT_NE(app.State(), LifecycleState::kReady);
    }

    // 3. INVALID_PIXEL_LAYOUT (odd width 1279 with NV12)
    {
        ScopedTempDir tmp("neg3_pixel");
        CopyExamplesTo(tmp.Path());
        std::string txt = ReadTextFile(tmp.Path() / "sensors.yaml");
        ReplaceAll(txt, "width: 1280", "width: 1279");
        WriteTextFile(tmp.Path() / "sensors.yaml", txt);

        SimEngineApp app;
        auto res = app.LoadConfig((tmp.Path() / "run.yaml").string());
        EXPECT_FALSE(res.ok);
        EXPECT_TRUE(res.HasError(SimErrorCode::kInvalidPixelLayout));
        EXPECT_NE(app.State(), LifecycleState::kReady);
    }

    // 4. CAUSAL_DEPENDENCY (discrete-only ego model with interpolate)
    {
        ScopedTempDir tmp("neg4_causal");
        CopyExamplesTo(tmp.Path());
        std::string txt = ReadTextFile(tmp.Path() / "rig.yaml");
        ReplaceAll(txt, "model: builtin/constant_velocity", "model: builtin/discrete_only_test");
        WriteTextFile(tmp.Path() / "rig.yaml", txt);

        SimEngineApp app;
        auto res = app.LoadConfig((tmp.Path() / "run.yaml").string());
        EXPECT_FALSE(res.ok);
        EXPECT_TRUE(res.HasError(SimErrorCode::kCausalDependency));
        EXPECT_NE(app.State(), LifecycleState::kReady);
    }

    // 5. CONFIG_REFERENCE_MISSING
    {
        ScopedTempDir tmp("neg5_ref");
        CopyExamplesTo(tmp.Path());
        std::string txt = ReadTextFile(tmp.Path() / "run.yaml");
        ReplaceAll(txt, "rig_config: rig.yaml", "rig_config: missing_rig.yaml");
        WriteTextFile(tmp.Path() / "run.yaml", txt);

        SimEngineApp app;
        auto res = app.LoadConfig((tmp.Path() / "run.yaml").string());
        EXPECT_FALSE(res.ok);
        EXPECT_TRUE(res.HasError(SimErrorCode::kConfigReferenceMissing));
        EXPECT_NE(app.State(), LifecycleState::kReady);
    }

    // 6. UNSUPPORTED_SCHEMA_VERSION
    {
        ScopedTempDir tmp("neg6_schema");
        CopyExamplesTo(tmp.Path());
        std::string txt = ReadTextFile(tmp.Path() / "engine.yaml");
        ReplaceAll(txt, "schema_version: 1", "schema_version: 99");
        WriteTextFile(tmp.Path() / "engine.yaml", txt);

        SimEngineApp app;
        auto res = app.LoadConfig((tmp.Path() / "run.yaml").string());
        EXPECT_FALSE(res.ok);
        EXPECT_TRUE(res.HasError(SimErrorCode::kUnsupportedSchemaVersion));
        EXPECT_NE(app.State(), LifecycleState::kReady);
    }
}

// ============================================================================
// 3. First Acceptance Path: Cross-Mode Determinism + Sensor-Count Invariance
// ============================================================================

TEST(E2EAcceptanceTest, FirstAcceptancePath_CrossModeDeterminismAndSensorInvariance) {
    const RationalTime horizon(3, 10);  // 300 ms (9 sync steps @ 30 Hz, 30 ego commits, cut-in at 120 ms)

    struct ModeRunOutput {
        std::vector<ActorTrajectoryPoint> ego_traj;
        std::vector<ActorTrajectoryPoint> npc_traj;
        std::vector<TriggerFireLogEntry> fires;
    };

    auto run_scenario = [&](SteppingMode mode, int num_cameras) -> ModeRunOutput {
        VirtualWallClock vclock(0);
        SimEngineAppOptions opts{};
        opts.wall_clock = &vclock;
        opts.store_mock_camera_payloads = false;  // Keep 11-cam invariance test fast

        SimEngineApp app(opts);
        EffectiveConfig cfg = BuildCutInConfig(mode, num_cameras);
        EXPECT_EQ(app.InitializeWithConfig(cfg), SimErrorCode::kOk);
        EntityId npc_id = AttachCutInScenario(app);
        EXPECT_EQ(app.Start(), SimErrorCode::kOk);
        EXPECT_EQ(app.RunUntil(horizon), SimErrorCode::kOk);

        ModeRunOutput out{};
        out.ego_traj = app.EgoTrajectory();
        out.npc_traj = app.ActorTrajectory(npc_id);
        out.fires = app.Scenario().FireHistory();
        return out;
    };

    // Part A: Cross-mode determinism (synchronous vs real_time vs fast) with 1 front camera.
    auto out_sync = run_scenario(SteppingMode::kSynchronous, 1);
    auto out_rt = run_scenario(SteppingMode::kRealTime, 1);
    auto out_fast = run_scenario(SteppingMode::kFast, 1);

    ASSERT_EQ(out_sync.ego_traj.size(), 30u);  // 100 Hz * 0.3 s
    ASSERT_GT(out_sync.npc_traj.size(), 10u);
    ASSERT_EQ(out_sync.fires.size(), 1u);
    EXPECT_EQ(out_sync.fires[0].trigger_name, "trigger_cutin");
    // Verify cut-in actually moved NPC laterally toward ego's lane (smoothstep y < 3.45 m from 3.5 m).
    EXPECT_LT(out_sync.npc_traj.back().pose.translation.y, 3.45f);

    ExpectTrajectoriesBitIdentical(out_sync.ego_traj, out_rt.ego_traj);
    ExpectTrajectoriesBitIdentical(out_sync.ego_traj, out_fast.ego_traj);
    ExpectTrajectoriesBitIdentical(out_sync.npc_traj, out_rt.npc_traj);
    ExpectTrajectoriesBitIdentical(out_sync.npc_traj, out_fast.npc_traj);

    ASSERT_EQ(out_rt.fires.size(), 1u);
    ASSERT_EQ(out_fast.fires.size(), 1u);
    EXPECT_EQ(out_sync.fires[0].eval_time, out_rt.fires[0].eval_time);
    EXPECT_EQ(out_sync.fires[0].eval_time, out_fast.fires[0].eval_time);

    // Part B: Sensor-count invariance (0 cameras vs 1 camera vs 11 cameras).
    auto out_0cam = run_scenario(SteppingMode::kSynchronous, 0);
    auto out_11cam = run_scenario(SteppingMode::kSynchronous, 11);

    ExpectTrajectoriesBitIdentical(out_0cam.ego_traj, out_sync.ego_traj);
    ExpectTrajectoriesBitIdentical(out_0cam.ego_traj, out_11cam.ego_traj);
    ExpectTrajectoriesBitIdentical(out_0cam.npc_traj, out_sync.npc_traj);
    ExpectTrajectoriesBitIdentical(out_0cam.npc_traj, out_11cam.npc_traj);
    ASSERT_EQ(out_0cam.fires.size(), 1u);
    ASSERT_EQ(out_11cam.fires.size(), 1u);
    EXPECT_EQ(out_0cam.fires[0].eval_time, out_11cam.fires[0].eval_time);
}

// ============================================================================
// 4. Closed-Loop Control Feedback (Stage 07 Latch -> Bicycle Decel -> Chassis Brake Light)
// ============================================================================

TEST(E2EAcceptanceTest, ClosedLoopBrakingControlAndChassisBrakeLightFeedback) {
    SimEngineAppOptions opts{};
    opts.bicycle_params.max_decel_mps2 = 8.0f;
    opts.bicycle_params.brake_light_decel_threshold_mps2 = 0.3f;
    opts.bicycle_params.longitudinal_actuator.pure_delay_s = 0.0;
    opts.bicycle_params.longitudinal_actuator.time_constant_s = 0.0;
    opts.bicycle_params.longitudinal_actuator.max_rate_per_s = 100.0f;
    opts.bicycle_params.longitudinal_actuator.min_value = -10.0f;
    opts.bicycle_params.longitudinal_actuator.max_value = 6.0f;

    EffectiveConfig cfg = BuildCutInConfig(SteppingMode::kSynchronous, 0);
    cfg.rig.ego.model = "builtin/kinematic_bicycle";
    cfg.rig.ego.speed_mps = 15.0;
    cfg.rig.ego.provides_analytic_segments = false;

    SimEngineApp app(opts);
    ASSERT_EQ(app.InitializeWithConfig(cfg), SimErrorCode::kOk);
    ASSERT_EQ(app.Start(), SimErrorCode::kOk);

    uint32_t auth_gen = app.GrantEgoControlAuthority("aeb_controller", kAllControlDomainsMask);
    ASSERT_GT(auth_gen, 0u);

    // Step 1 with zero control -> cruises at ~15 m/s with brake light OFF.
    auto s1 = app.Step();
    ASSERT_EQ(s1.code, SimErrorCode::kOk);
    ASSERT_FALSE(app.ChassisSamples().empty());
    const auto& pre_brake = app.ChassisSamples().back();
    ASSERT_TRUE(pre_brake.body_motion.speed_mps.IsAvailable());
    EXPECT_NEAR(*pre_brake.body_motion.speed_mps.value, 15.0f, 0.05f);
    ASSERT_TRUE(pre_brake.lighting.brake_light_on.IsAvailable());
    EXPECT_FALSE(*pre_brake.lighting.brake_light_on.value);

    // Submit strong braking command (-5.0 m/s^2) via SimEngineApp.
    VehicleCommand brake_cmd{};
    brake_cmd.run_batch = app.RunBatch();
    brake_cmd.vehicle_id = app.EgoEntity();
    brake_cmd.source = "aeb_controller";
    brake_cmd.authority_generation = auth_gen;
    brake_cmd.seq = 1;
    brake_cmd.requested_effective_time = app.Now();
    brake_cmd.valid_until = RationalTime(1, 1);
    brake_cmd.field_mask = ControlDomainBit(ControlDomain::kLongitudinal);
    brake_cmd.longitudinal_mode = LongitudinalMode::kTargetAccelMps2;
    brake_cmd.target_accel_mps2 = -5.0f;

    auto sub_res = app.SubmitEgoControl(brake_cmd);
    ASSERT_TRUE(sub_res.accepted_to_queue) << sub_res.reject_detail;

    // Advance 6 steps (~200 ms) so Stage 07 latches and bicycle model decelerates cleanly.
    auto steps = app.RunSteps(6);
    ASSERT_EQ(steps.size(), 6u);
    for (const auto& st : steps) {
        ASSERT_EQ(st.code, SimErrorCode::kOk);
    }

    // Verify Stage 07 latched our braking command and actuator executed it.
    const auto* audit = app.EgoControl()->FindAuditRecord(sub_res.audit_id);
    ASSERT_NE(audit, nullptr);
    EXPECT_TRUE(audit->status == CommandStatus::kLatched ||
                audit->status == CommandStatus::kExecuted);
    ASSERT_TRUE(audit->actual_latch_time.has_value());
    EXPECT_TRUE(audit->actuator_first_response_time.has_value());

    // Verify bicycle model decelerated and ChassisSensor reports reduced speed + brake light ON!
    const auto& post_brake = app.ChassisSamples().back();
    ASSERT_TRUE(post_brake.body_motion.speed_mps.IsAvailable());
    EXPECT_LT(*post_brake.body_motion.speed_mps.value, 14.2f);
    EXPECT_GT(*post_brake.body_motion.speed_mps.value, 13.0f);
    ASSERT_TRUE(post_brake.lighting.brake_light_on.IsAvailable());
    EXPECT_TRUE(*post_brake.lighting.brake_light_on.value);
}

// ============================================================================
// 5. Real Vulkan Headless Multi-Camera E2E (Perspective RGB24 + 190° Fisheye NV12 + LiDAR)
// ============================================================================

TEST(E2EAcceptanceTest, RealVulkanHeadlessMultiCameraAndLidarAndMetrics) {
#ifndef GS_ENABLE_VULKAN
    GTEST_SKIP() << "Built without GS_ENABLE_VULKAN";
#else
    ScopedTempDir dump_dir("vulkan_frames");

    SimEngineAppOptions opts{};
    opts.backend_override = "vulkan";
    opts.render_scale = 0.2f;  // 1920x1080 -> 384x216, 1280x1080 -> 256x216 (fast on llvmpipe)
    opts.dump_frames_dir = dump_dir.Path().string();

    SimEngineApp app(opts);
    ASSERT_TRUE(app.IsVulkanCompiled());

    fs::path run_yaml = FindExamplesDir() / "run.yaml";
    auto loaded = app.LoadConfig(run_yaml.string());
    ASSERT_TRUE(loaded.ok) << (loaded.diagnostics.empty() ? "" : loaded.diagnostics[0].message);
    EXPECT_TRUE(app.IsVulkanActive());
    ASSERT_EQ(app.Start(), SimErrorCode::kOk);

    auto summaries = app.RunSteps(3);
    ASSERT_EQ(summaries.size(), 3u);
    EXPECT_EQ(summaries[0].delivered_samples, 4u);
    EXPECT_EQ(summaries[1].delivered_samples, 5u);
    EXPECT_EQ(summaries[2].delivered_samples, 7u);
    EXPECT_EQ(app.TotalEgoCommits(), 10u);
    EXPECT_TRUE(summaries[2].lidar_scan_completed);

    // Inspect real Vulkan rendered front perspective (RGB24) & rear 190° fisheye (NV12) frames.
    uint32_t front_frames = 0;
    uint32_t rear_frames = 0;
    for (const auto& rec : app.AllDeliveredSamples()) {
        if (rec.sensor_type != SensorType::kCamera) continue;
        EXPECT_TRUE(rec.rendered_by_vulkan);
        EXPECT_GT(rec.non_black_pixels, 500u) << "Blank frame for " << rec.sensor_id;
        EXPECT_FALSE(rec.dumped_ppm_path.empty());
        EXPECT_TRUE(fs::exists(rec.dumped_ppm_path));
        EXPECT_GT(fs::file_size(rec.dumped_ppm_path), rec.width * rec.height * 3u);

        if (rec.sensor_id == "front") {
            ++front_frames;
            EXPECT_EQ(rec.pixel_format, PixelFormat::kRGB24);
            EXPECT_EQ(rec.payload.size(), static_cast<size_t>(rec.width) * rec.height * 3u);
        } else if (rec.sensor_id == "rear") {
            ++rear_frames;
            EXPECT_EQ(rec.pixel_format, PixelFormat::kNV12);
            EXPECT_EQ(rec.payload.size(), (static_cast<size_t>(rec.width) * rec.height * 3u) / 2u);
        }
    }
    EXPECT_EQ(front_frames, 3u);
    EXPECT_EQ(rear_frames, 2u);

    // Verify non-empty LiDAR hits via SceneRaycastBackend on Step 3.
    ASSERT_EQ(app.LidarScans().size(), 1u);
    EXPECT_TRUE(app.LidarScans()[0].complete);
    EXPECT_GT(app.LidarScans()[0].points.size(), 50u);

    // Verify valid MetricsRegistry JSON summary output.
    std::string metrics_json = app.ExportMetricsJson();
    ASSERT_FALSE(metrics_json.empty());
    nlohmann::json parsed = nlohmann::json::parse(metrics_json);
    EXPECT_TRUE(parsed.contains("counters"));
    EXPECT_TRUE(parsed.contains("gauges"));
    EXPECT_GE(app.Metrics().GetCounter("gpu.frames_rendered"), 5u);
    EXPECT_EQ(app.Metrics().GetCounter("world.ego_commits"), 10u);

    fs::path metrics_file = dump_dir.Path() / "metrics.json";
    ASSERT_TRUE(app.SaveMetricsJson(metrics_file.string()));
    EXPECT_TRUE(fs::exists(metrics_file));
#endif
}

// ============================================================================
// 6. 1 km x 1 km Stress Scene Benchmark Test (250 Actors + 11 Cameras 32-bit Culling)
// ============================================================================

TEST(E2EAcceptanceTest, StressScene1km250ActorsMultiCameraCullingAndTelemetry) {
    StressBenchmarkConfig cfg{};
    cfg.num_dynamic_vehicles = 100;
    cfg.num_parked_vehicles = 100;
    cfg.num_pedestrians = 50;
    cfg.num_cameras = 11;
    cfg.steps = 5;

    StressBenchmarkResult res = SimEngineApp::RunStressBenchmark(cfg);
    ASSERT_TRUE(res.ok) << res.error;
    EXPECT_EQ(res.dynamic_vehicles, 100u);
    EXPECT_EQ(res.parked_vehicles, 100u);
    EXPECT_EQ(res.pedestrians, 50u);
    EXPECT_EQ(res.total_actors, 250u);
    EXPECT_EQ(res.camera_count, 11u);
    EXPECT_EQ(res.steps_executed, 5u);
#ifdef GS_ENABLE_VULKAN
    EXPECT_TRUE(res.used_vulkan_culler);
#endif
    EXPECT_GT(res.non_zero_camera_masks, 0u);
    EXPECT_GT(res.total_visible_instances_union, 0u);
    EXPECT_GT(res.total_draw_calls, 0u);
    EXPECT_GT(res.total_triangles, 0u);
    EXPECT_TRUE(std::isfinite(res.avg_step_ms) && res.avg_step_ms >= 0.0);
    EXPECT_TRUE(std::isfinite(res.avg_cull_ms) && res.avg_cull_ms >= 0.0);

    nlohmann::json parsed = nlohmann::json::parse(res.metrics_json);
    EXPECT_TRUE(parsed.contains("gauges"));
    EXPECT_TRUE(parsed.contains("windows"));
    EXPECT_DOUBLE_EQ(parsed["gauges"]["stress.total_actors"].get<double>(), 250.0);
}

// ============================================================================
// 7. Photoreal Vulkan RT Path Tracer + Urban Street + Poly Haven glTF + DDGI + A-Trous
// ============================================================================

TEST(E2EAcceptanceTest, PhotorealVulkanMultiCameraUrbanSceneAndPreset) {
#ifndef GS_ENABLE_VULKAN
    GTEST_SKIP() << "Built without GS_ENABLE_VULKAN";
#else
    ScopedTempDir dump_dir("photoreal_frames");

    SimEngineAppOptions opts{};
    opts.backend_override = "vulkan";
    opts.quality = "photoreal";
    opts.rt_spp = 2;
    opts.env_preset = "wet";
    opts.render_scale = 0.15f;  // 1920x1080 -> 288x162, 1280x1080 -> 192x162 (fast in CI)
    opts.dump_frames_dir = dump_dir.Path().string();

    SimEngineApp app(opts);
    ASSERT_TRUE(app.IsVulkanCompiled());

    fs::path run_yaml = FindExamplesDir() / "run.yaml";
    auto loaded = app.LoadConfig(run_yaml.string());
    ASSERT_TRUE(loaded.ok) << (loaded.diagnostics.empty() ? "" : loaded.diagnostics[0].message);
    EXPECT_TRUE(app.IsVulkanActive());
    EXPECT_TRUE(app.IsPhotorealActive());
    EXPECT_EQ(app.ActiveQuality(), "photoreal");
    ASSERT_EQ(app.Start(), SimErrorCode::kOk);

    auto summaries = app.RunSteps(3);
    ASSERT_EQ(summaries.size(), 3u);
    // Exact P1-5 sample counts & analytic ego trajectory preserved 100%!
    EXPECT_EQ(summaries[0].delivered_samples, 4u);
    EXPECT_EQ(summaries[1].delivered_samples, 5u);
    EXPECT_EQ(summaries[2].delivered_samples, 7u);
    EXPECT_NEAR(summaries[0].ego_state_at_step_end.pose.translation.x, 1.0 / 3.0, 1e-5);
    EXPECT_NEAR(summaries[1].ego_state_at_step_end.pose.translation.x, 2.0 / 3.0, 1e-5);
    EXPECT_NEAR(summaries[2].ego_state_at_step_end.pose.translation.x, 1.0, 1e-5);
    EXPECT_EQ(app.TotalEgoCommits(), 10u);
    EXPECT_TRUE(summaries[2].lidar_scan_completed);

    // Inspect photoreal RT perspective (front RGB24) and 190-deg fisheye (rear NV12) frames.
    uint32_t front_frames = 0;
    uint32_t rear_frames = 0;
    for (const auto& rec : app.AllDeliveredSamples()) {
        if (rec.sensor_type != SensorType::kCamera) continue;
        EXPECT_TRUE(rec.rendered_by_vulkan);
        EXPECT_GT(rec.non_black_pixels, 500u) << "Blank photoreal frame for " << rec.sensor_id;
        EXPECT_FALSE(rec.dumped_ppm_path.empty());
        EXPECT_TRUE(fs::exists(rec.dumped_ppm_path));
        EXPECT_GT(fs::file_size(rec.dumped_ppm_path), rec.width * rec.height * 3u);

        if (rec.sensor_id == "front") {
            ++front_frames;
            EXPECT_EQ(rec.pixel_format, PixelFormat::kRGB24);
            EXPECT_EQ(rec.payload.size(), static_cast<size_t>(rec.width) * rec.height * 3u);
        } else if (rec.sensor_id == "rear") {
            ++rear_frames;
            EXPECT_EQ(rec.pixel_format, PixelFormat::kNV12);
            EXPECT_EQ(rec.payload.size(), (static_cast<size_t>(rec.width) * rec.height * 3u) / 2u);
        }
    }
    EXPECT_EQ(front_frames, 3u);
    EXPECT_EQ(rear_frames, 2u);

    // Verify non-zero DDGI, BLAS/TLAS, and 11-stage RT GPU metrics in MetricsRegistry.
    std::string metrics_json = app.ExportMetricsJson();
    ASSERT_FALSE(metrics_json.empty());
    nlohmann::json parsed = nlohmann::json::parse(metrics_json);
    ASSERT_TRUE(parsed.contains("gauges"));
    ASSERT_TRUE(parsed.contains("windows"));
    EXPECT_GE(app.Metrics().GetCounter("gpu.frames_rendered"), 5u);
    EXPECT_GE(app.Metrics().GetCounter("gpu.photoreal.frames_rendered"), 5u);
    EXPECT_DOUBLE_EQ(parsed["gauges"]["gpu.photoreal.ddgi_updates"].get<double>(), 1.0)
        << "DDGI must not thrash across timestamps while ego travel (1.0 m) stays below the 2.5 m scroll threshold";
    EXPECT_GE(parsed["gauges"]["gpu.photoreal.blas_builds"].get<double>(), 10.0);
    EXPECT_GE(parsed["gauges"]["gpu.photoreal.tlas_builds"].get<double>(), 1.0);
    EXPECT_GE(parsed["gauges"]["gpu.photoreal.tlas_updates"].get<double>(), 1.0);

    const auto& win = parsed["windows"];
    ASSERT_TRUE(win.contains("gpu.stage.04_perspective_geometry_ms"));
    ASSERT_TRUE(win.contains("gpu.stage.05_fisheye_primary_ray_ms"));
    ASSERT_TRUE(win.contains("gpu.stage.07_ddgi_indirect_ms"));
    ASSERT_TRUE(win.contains("gpu.stage.09_denoise_ms"));
    ASSERT_TRUE(win.contains("gpu.stage.10_distortion_and_isp_ms"));
    EXPECT_GT(win["gpu.stage.04_perspective_geometry_ms"]["max"].get<double>(), 0.0);
    EXPECT_GT(win["gpu.stage.05_fisheye_primary_ray_ms"]["max"].get<double>(), 0.0);
    EXPECT_GT(win["gpu.stage.07_ddgi_indirect_ms"]["max"].get<double>(), 0.0);
    EXPECT_GT(win["gpu.stage.09_denoise_ms"]["mean"].get<double>(), 0.0);
    EXPECT_GT(win["gpu.stage.10_distortion_and_isp_ms"]["mean"].get<double>(), 0.0);
#endif
}

// ============================================================================
// 8. Regression: WorldSnapshotPool 32-Slot Stability (>40 Frames w/ Vulkan + Radar + GT)
// ============================================================================

TEST(E2EAcceptanceTest, SnapshotPoolNoLeakWithRadarAndGroundTruthOver40Frames) {
    EffectiveConfig cfg = BuildCutInConfig(SteppingMode::kSynchronous, /*num_cameras=*/1);
    SensorConfig radar{};
    radar.id = "radar_front";
    radar.type = SensorType::kRadar;
    radar.frequency_hz = 20.0;
    radar.frequency_num = 20;
    radar.frequency_den = 1;
    radar.measurement = MeasurementMode::kIdeal;
    cfg.sensors.id_to_index[radar.id] = cfg.sensors.sensors.size();
    cfg.sensors.sensors.push_back(radar);

    SimEngineAppOptions opts{};
#ifdef GS_ENABLE_VULKAN
    opts.backend_override = "vulkan";
    opts.quality = "fast";
    opts.render_scale = 0.05f;
#else
    opts.backend_override = "mock";
#endif
    opts.enable_ground_truth_stream = true;

    SimEngineApp app(opts);
    ASSERT_EQ(app.InitializeWithConfig(cfg), SimErrorCode::kOk);
    ASSERT_EQ(app.Start(), SimErrorCode::kOk);

    // Run 45 steps (> 32-slot WorldSnapshotPool capacity) with Camera + Radar + GroundTruth.
    auto summaries = app.RunSteps(45);
    ASSERT_EQ(summaries.size(), 45u);
    for (const auto& s : summaries) {
        ASSERT_EQ(s.code, SimErrorCode::kOk);
    }

    uint32_t cam_samples = 0;
    uint32_t radar_samples = 0;
    uint32_t gt_samples = 0;
    for (const auto& rec : app.AllDeliveredSamples()) {
        if (rec.sensor_type == SensorType::kCamera) {
            ++cam_samples;
            EXPECT_TRUE(rec.header.valid);
        } else if (rec.sensor_type == SensorType::kRadar) {
            ++radar_samples;
            EXPECT_TRUE(rec.header.valid);
        } else if (rec.is_ground_truth) {
            ++gt_samples;
            EXPECT_TRUE(rec.header.valid);
        }
    }
    EXPECT_EQ(cam_samples, 45u);
    EXPECT_GE(radar_samples, 25u);
    EXPECT_EQ(gt_samples, 45u);

    const SnapshotSlotStats pool_stats = app.SnapshotPool().Stats();
    EXPECT_EQ(pool_stats.free_slots, pool_stats.capacity);
    EXPECT_EQ(pool_stats.in_use_slots, 0u);
    EXPECT_EQ(pool_stats.awaiting_gpu_slots, 0u);
    EXPECT_EQ(app.Metrics().GetCounter("sensors.camera.snapshot_pool_exhausted"), 0u);
}

// ============================================================================
// 9. Regression: Stage 03->04 Jolt Physics Solve & proposed_states Commit
// ============================================================================

TEST(E2EAcceptanceTest, Stage03To04JoltCollisionResponseAppliesProposedStates) {
    EffectiveConfig cfg = BuildCutInConfig(SteppingMode::kSynchronous, /*num_cameras=*/0);
    cfg.engine.physics_backend = "jolt";
    cfg.engine.collision_enabled = true;
    cfg.rig.ego.model = "builtin/constant_velocity";
    cfg.rig.ego.speed_mps = 10.0;
    cfg.rig.ego.has_speed_mps = true;
    cfg.rig.ego.dynamics_hz = 100.0;
    cfg.rig.ego.dynamics_rate_num = 100;
    cfg.rig.ego.dynamics_rate_den = 1;

    SimEngineAppOptions opts{};
    opts.backend_override = "mock";

    SimEngineApp app(opts);
    ASSERT_EQ(app.InitializeWithConfig(cfg), SimErrorCode::kOk);
    ASSERT_NE(app.PhysicsBackend(), nullptr);
    EXPECT_EQ(app.PhysicsBackend()->Kind(), BackendKind::kJoltAdapter);

    // Place a solid concrete static barrier directly ahead of Ego (Ego starts at x=0, half_x=2.25).
    ActorSnapshot barrier{};
    barrier.mesh_id = BuiltinMeshId::kBuilding;
    barrier.material = {BuiltinMaterialId::kConcrete, 1};
    barrier.semantic_class_id = SemanticClassId::kBuilding;
    barrier.pose = Transform3f{{4.0f, 0.0f, 0.0f}, Quatf::Identity()};
    barrier.half_extents = {1.0f, 3.0f, 1.5f};
    barrier.is_static = true;
    EntityId barrier_id = app.AddStaticProp("collision_wall", barrier, /*enable_collision=*/true);
    ASSERT_TRUE(barrier_id.IsValid());

    ASSERT_EQ(app.Start(), SimErrorCode::kOk);
    auto summaries = app.RunSteps(15);  // 0.5 s -> unblocked Ego would reach x = 5.0 m at 10 m/s
    ASSERT_EQ(summaries.size(), 15u);

    EXPECT_GT(app.Metrics().GetCounter("collision.events"), 0u);
    EXPECT_GT(app.Metrics().GetCounter("collision.responses_applied"), 0u);

    // Ego must be stopped/deflected by the barrier instead of tunneling to x = 5.0 m at 10 m/s.
    ASSERT_NE(app.EgoDynamics(), nullptr);
    const VehicleChassisState& st = app.EgoDynamics()->State();
    EXPECT_LT(st.pose_enu.translation.x, 3.5f)
        << "Ego tunneled through static barrier; proposed_states was not committed";
    EXPECT_LT(st.velocity_enu.x, 5.0f)
        << "Ego forward velocity was not reduced by collision response";
}

// ============================================================================
// 10. Regression: 14-DOF CalibratedFourWheelModel & Honest ChassisCapabilityManifest
// ============================================================================

TEST(E2EAcceptanceTest, Calibrated14DofModelSelectionAndHonestChassisCapabilities) {
    // Part A: 14-DOF model selected via config with honest capability manifest.
    EffectiveConfig cfg14 = BuildCutInConfig(SteppingMode::kSynchronous, /*num_cameras=*/0);
    cfg14.rig.ego.model = "calibrated/four_wheel_14dof";
    cfg14.rig.ego.speed_mps = 10.0;
    cfg14.rig.ego.has_speed_mps = true;
    cfg14.rig.ego.dynamics_hz = 100.0;
    cfg14.rig.ego.dynamics_rate_num = 100;
    cfg14.rig.ego.dynamics_rate_den = 1;
    cfg14.rig.ego.provides_analytic_segments = false;

    SimEngineAppOptions opts{};
    opts.backend_override = "mock";

    SimEngineApp app14(opts);
    ASSERT_EQ(app14.InitializeWithConfig(cfg14), SimErrorCode::kOk);
    ASSERT_NE(app14.EgoDynamics(), nullptr);
    EXPECT_EQ(app14.EgoDynamics()->ModelName(), "calibrated/four_wheel_14dof");
    ASSERT_NE(app14.Chassis(), nullptr);

    const ChassisCapabilityManifest& cap14 = app14.Chassis()->Manifest();
    EXPECT_TRUE(cap14.IsSupported("tire_load_n"));
    EXPECT_TRUE(cap14.IsSupported("slip_ratio"));
    EXPECT_TRUE(cap14.IsSupported("suspension_travel_m"));
    EXPECT_TRUE(cap14.IsSupported("abs_active"));
    EXPECT_TRUE(cap14.IsSupported("esc_active"));
    EXPECT_FALSE(cap14.IsSupported("rear_axle_angle_rad"));

    ASSERT_EQ(app14.Start(), SimErrorCode::kOk);
    auto steps = app14.RunSteps(3);
    ASSERT_EQ(steps.size(), 3u);
    const VehicleChassisState& st14 = app14.EgoDynamics()->State();
    EXPECT_GT(st14.pose_enu.translation.x, 0.5f);
    EXPECT_NEAR(st14.pose_enu.translation.z, 0.0f, 0.5f);

    // Part B: ConstantVelocity model honestly disables unmodeled tire/suspension/ABS signals.
    EffectiveConfig cfg_cv = BuildCutInConfig(SteppingMode::kSynchronous, /*num_cameras=*/0);
    cfg_cv.rig.ego.model = "builtin/constant_velocity";

    SimEngineApp app_cv(opts);
    ASSERT_EQ(app_cv.InitializeWithConfig(cfg_cv), SimErrorCode::kOk);
    ASSERT_NE(app_cv.Chassis(), nullptr);
    const ChassisCapabilityManifest& cap_cv = app_cv.Chassis()->Manifest();
    EXPECT_FALSE(cap_cv.IsSupported("tire_load_n"));
    EXPECT_FALSE(cap_cv.IsSupported("slip_ratio"));
    EXPECT_FALSE(cap_cv.IsSupported("suspension_travel_m"));
    EXPECT_FALSE(cap_cv.IsSupported("abs_active"));
}

// ============================================================================
// 11. Regression: Real Binary Sensor Payloads (Zero 0x5A Dummy) & GroundTruth Type
// ============================================================================

TEST(E2EAcceptanceTest, RealBinarySensorPayloadsAndGroundTruthMetadata) {
    EffectiveConfig cfg = BuildCutInConfig(SteppingMode::kSynchronous, /*num_cameras=*/0);

    auto add_sensor = [&](const std::string& id, SensorType type, double hz) {
        SensorConfig sc{};
        sc.id = id;
        sc.type = type;
        sc.frequency_hz = hz;
        sc.frequency_num = static_cast<int64_t>(hz);
        sc.frequency_den = 1;
        sc.measurement = MeasurementMode::kIdeal;
        if (type == SensorType::kLidar) {
            sc.rotation_hz = hz;
            sc.horizontal_fov_deg = 360.0;
        }
        cfg.sensors.id_to_index[id] = cfg.sensors.sensors.size();
        cfg.sensors.sensors.push_back(sc);
    };
    add_sensor("lidar_top", SensorType::kLidar, 10.0);
    add_sensor("radar_front", SensorType::kRadar, 20.0);
    add_sensor("imu_main", SensorType::kImu, 50.0);
    add_sensor("gnss_main", SensorType::kGnss, 10.0);
    add_sensor("uss_fl", SensorType::kUltrasonic, 20.0);
    add_sensor("uss_fr", SensorType::kUltrasonic, 20.0);

    SimEngineAppOptions opts{};
    opts.backend_override = "mock";
    opts.enable_ground_truth_stream = true;

    SimEngineApp app(opts);
    ASSERT_EQ(app.InitializeWithConfig(cfg), SimErrorCode::kOk);

    // Place a static target ahead of Ego so LiDAR & Radar receive real returns.
    ActorSnapshot target{};
    target.mesh_id = BuiltinMeshId::kSedanVehicle;
    target.material = {BuiltinMaterialId::kCarPaint, 1};
    target.semantic_class_id = SemanticClassId::kVehicle;
    target.pose = Transform3f{{15.0f, 0.0f, 0.0f}, Quatf::Identity()};
    target.half_extents = {2.25f, 0.95f, 0.75f};
    target.is_static = true;
    app.AddStaticProp("target_sedan", target, /*enable_collision=*/false);

    ASSERT_EQ(app.Start(), SimErrorCode::kOk);
    auto summaries = app.RunSteps(4);
    ASSERT_EQ(summaries.size(), 4u);

    bool found_lidar = false;
    bool found_gt = false;
    bool found_chassis = false;
    bool found_imu = false;
    bool found_gnss = false;
    bool found_radar = false;
    bool found_uss = false;

    for (const auto& rec : app.AllDeliveredSamples()) {
        if (rec.sensor_type == SensorType::kLidar && rec.lidar.has_value()) {
            found_lidar = true;
            EXPECT_EQ(rec.output_kind, StreamOutputKind::kPointCloud);
            ASSERT_GT(rec.lidar->points.size(), 0u);
            const size_t expected_bytes =
                sizeof(uint32_t) + rec.lidar->points.size() * 4u * sizeof(float);
            ASSERT_EQ(rec.payload.size(), expected_bytes);

            uint32_t decoded_count = 0;
            std::memcpy(&decoded_count, rec.payload.data(), sizeof(uint32_t));
            EXPECT_EQ(decoded_count, static_cast<uint32_t>(rec.lidar->points.size()));

            float pt0[4] = {};
            std::memcpy(pt0, rec.payload.data() + sizeof(uint32_t), sizeof(pt0));
            EXPECT_FLOAT_EQ(pt0[0], rec.lidar->points[0].position_sensor.x);
            EXPECT_FLOAT_EQ(pt0[1], rec.lidar->points[0].position_sensor.y);
            EXPECT_FLOAT_EQ(pt0[2], rec.lidar->points[0].position_sensor.z);
            EXPECT_FLOAT_EQ(pt0[3], rec.lidar->points[0].intensity);

            bool all_0x5a = true;
            for (uint8_t b : rec.payload) {
                if (b != 0x5Au) {
                    all_0x5a = false;
                    break;
                }
            }
            EXPECT_FALSE(all_0x5a) << "LiDAR payload must not be 0x5A dummy bytes";
        } else if (rec.is_ground_truth) {
            found_gt = true;
            EXPECT_EQ(rec.output_kind, StreamOutputKind::kGroundTruth);
            EXPECT_EQ(rec.sensor_type, DeliveredSensorRecord::kGroundTruthSensorType);
            EXPECT_NE(rec.sensor_type, SensorType::kChassis);
            EXPECT_FALSE(rec.payload.empty());
        } else if (rec.sensor_type == SensorType::kChassis) {
            found_chassis = true;
            EXPECT_EQ(rec.output_kind, StreamOutputKind::kChassis);
            EXPECT_FALSE(rec.payload.empty());
        } else if (rec.sensor_type == SensorType::kImu) {
            found_imu = true;
            EXPECT_EQ(rec.output_kind, StreamOutputKind::kImu);
            EXPECT_FALSE(rec.payload.empty());
        } else if (rec.sensor_type == SensorType::kGnss) {
            found_gnss = true;
            EXPECT_EQ(rec.output_kind, StreamOutputKind::kGnss);
            EXPECT_FALSE(rec.payload.empty());
        } else if (rec.sensor_type == SensorType::kRadar) {
            found_radar = true;
            EXPECT_EQ(rec.output_kind, StreamOutputKind::kRadar);
            EXPECT_FALSE(rec.payload.empty());
        } else if (rec.sensor_type == SensorType::kUltrasonic) {
            found_uss = true;
            EXPECT_EQ(rec.output_kind, StreamOutputKind::kUltrasonic);
            EXPECT_FALSE(rec.payload.empty());
        }
    }

    EXPECT_TRUE(found_lidar);
    EXPECT_TRUE(found_gt);
    EXPECT_TRUE(found_chassis);
    EXPECT_TRUE(found_imu);
    EXPECT_TRUE(found_gnss);
    EXPECT_TRUE(found_radar);
    EXPECT_TRUE(found_uss);
}

// ============================================================================
// 12. Regression: Checkpoint & Restore Round-Trip + Clean Reset
// ============================================================================

TEST(E2EAcceptanceTest, CheckpointRestoreRoundTripAndCleanReset) {
    EffectiveConfig cfg = BuildCutInConfig(SteppingMode::kSynchronous, /*num_cameras=*/0);
    SimEngineAppOptions opts{};
    opts.backend_override = "mock";

    SimEngineApp app(opts);
    ASSERT_EQ(app.InitializeWithConfig(cfg), SimErrorCode::kOk);

    // Add a dynamic NPC moving East at 8 m/s to verify NPC timeline restoration on RestoreCheckpoint.
    EntityId npc_id{9001, 1};
    ActorSnapshot npc_vis{};
    npc_vis.entity = npc_id;
    npc_vis.name = "ckpt_npc";
    npc_vis.mesh_id = BuiltinMeshId::kSedanVehicle;
    npc_vis.material = {BuiltinMaterialId::kCarPaint, 1};
    npc_vis.semantic_class_id = SemanticClassId::kVehicle;
    npc_vis.pose = Transform3f{{25.0f, 3.75f, 0.0f}, Quatf::Identity()};
    npc_vis.velocity = {8.0f, 0.0f, 0.0f};
    npc_vis.half_extents = {2.25f, 0.95f, 0.75f};
    auto npc_model = std::make_unique<ParametricMotionModel>(
        npc_id, npc_vis.pose, 8.0, RationalTime::FromRateHz(40));
    EntityId added_npc = app.AddNpcActor("ckpt_npc", std::move(npc_model), npc_vis, false);
    ASSERT_EQ(added_npc, npc_id);

    ASSERT_EQ(app.Start(), SimErrorCode::kOk);

    // Step 3 steps, pause, and take a checkpoint.
    auto s1 = app.RunSteps(3);
    ASSERT_EQ(s1.size(), 3u);
    ASSERT_EQ(app.Pause(), SimErrorCode::kOk);

    const RationalTime t_ckpt = app.Now();
    const float ego_x_ckpt = app.EgoDynamics()->State().pose_enu.translation.x;
    const float npc_x_ckpt = app.SampleActorAt(npc_id, t_ckpt).pose.translation.x;
    const WeatherPreset weather_ckpt = app.Weather().CurrentPreset();
    EXPECT_GT(ego_x_ckpt, 0.5f);
    EXPECT_GT(npc_x_ckpt, 25.5f);

    CheckpointData cp{};
    ASSERT_EQ(app.Checkpoint(&cp), SimErrorCode::kOk);
    EXPECT_FALSE(cp.world_state_blob.empty());

    // Resume, mutate weather & advance 5 more steps.
    ASSERT_EQ(app.Resume(), SimErrorCode::kOk);
    app.SetWeatherPreset(WeatherPreset::kRain);
    EXPECT_EQ(app.Weather().CurrentPreset(), WeatherPreset::kRain);
    auto s2 = app.RunSteps(5);
    ASSERT_EQ(s2.size(), 5u);
    EXPECT_GT(app.Now(), t_ckpt);
    EXPECT_GT(app.EgoDynamics()->State().pose_enu.translation.x, ego_x_ckpt + 1.0f);

    // Pause and restore checkpoint; verify logical time, ego pose, NPC pose, and weather are restored.
    ASSERT_EQ(app.Pause(), SimErrorCode::kOk);
    ASSERT_EQ(app.RestoreCheckpoint(cp), SimErrorCode::kOk);
    EXPECT_EQ(app.Now(), t_ckpt);
    EXPECT_NEAR(app.EgoDynamics()->State().pose_enu.translation.x, ego_x_ckpt, 1e-4f);
    EXPECT_NEAR(app.SampleActorAt(npc_id, t_ckpt).pose.translation.x, npc_x_ckpt, 0.25f);
    EXPECT_EQ(app.Weather().CurrentPreset(), weather_ckpt);

    // Resume and continue stepping 2 steps (well before old t_future): both Ego AND NPC must
    // advance immediately rather than the NPC freezing until old t_future + period.
    ASSERT_EQ(app.Resume(), SimErrorCode::kOk);
    const size_t npc_traj_before = app.ActorTrajectory(npc_id).size();
    auto s3 = app.RunSteps(2);
    ASSERT_EQ(s3.size(), 2u);
    EXPECT_GT(app.Now(), t_ckpt);
    EXPECT_GT(app.EgoDynamics()->State().pose_enu.translation.x, ego_x_ckpt);
    EXPECT_GT(app.ActorTrajectory(npc_id).size(), npc_traj_before)
        << "NPC motion model froze after RestoreCheckpoint instead of resuming at t_ckpt";
    EXPECT_GT(app.SampleActorAt(npc_id, app.Now()).pose.translation.x, npc_x_ckpt + 0.2f);

    // Clean Reset must zero time, commits, trajectories, samples, and snapshot slots.
    ASSERT_EQ(app.Pause(), SimErrorCode::kOk);
    ASSERT_EQ(app.Reset(), SimErrorCode::kOk);
    EXPECT_EQ(app.Now(), RationalTime(0, 1));
    EXPECT_EQ(app.TotalEgoCommits(), 0u);
    EXPECT_TRUE(app.EgoTrajectory().empty());
    EXPECT_TRUE(app.AllDeliveredSamples().empty());
    EXPECT_EQ(app.SnapshotPool().Stats().free_slots, app.SnapshotPool().Stats().capacity);

    // Verify simulation can Start() and Step() cleanly in the reset batch.
    ASSERT_EQ(app.Start(), SimErrorCode::kOk);
    AppStepSummary post_reset = app.Step();
    EXPECT_EQ(post_reset.code, SimErrorCode::kOk);
    EXPECT_GT(app.Now(), RationalTime(0, 1));
}

// ============================================================================
// 13. Regression: Bounded Retention Soak Prevents Unbounded RAM Leak (T1-1)
// ============================================================================

TEST(E2EAcceptanceTest, BoundedRetentionSoakPreventsUnboundedRamLeak) {
    EffectiveConfig cfg = BuildCutInConfig(SteppingMode::kSynchronous, /*num_cameras=*/2);

    SimEngineAppOptions opts{};
    opts.backend_override = "mock";
    opts.store_mock_camera_payloads = false;
    opts.max_retained_samples = 32;
    opts.max_retained_trajectory_points = 64;

    SimEngineApp app(opts);
    ASSERT_EQ(app.InitializeWithConfig(cfg), SimErrorCode::kOk);
    ASSERT_EQ(app.Start(), SimErrorCode::kOk);

    // 125 steps at 30 Hz (2 cameras @ 30 Hz + chassis @ 100 Hz) produces >650 samples.
    auto summaries = app.RunSteps(125);
    ASSERT_EQ(summaries.size(), 125u);

    EXPECT_LE(app.AllDeliveredSamples().size(), 32u)
        << "Retained delivered samples exceeded configured cap";
    EXPECT_GT(app.TotalDeliveredSamples(), 500u)
        << "Monotonic TotalDeliveredSamples counter must track full sample volume";
    EXPECT_LE(app.EgoTrajectory().size(), 64u)
        << "Retained Ego trajectory points exceeded configured cap";
    EXPECT_LE(app.ChassisSamples().size(), 64u)
        << "Retained chassis samples exceeded configured cap";

    bool saw_camera_record = false;
    for (const auto& rec : app.AllDeliveredSamples()) {
        if (rec.sensor_type == SensorType::kCamera) {
            saw_camera_record = true;
            EXPECT_TRUE(rec.payload.empty())
                << "store_mock_camera_payloads=false should avoid allocating synthetic camera byte buffers";
        }
    }
    EXPECT_TRUE(saw_camera_record);

    // Clean Reset must zero monotonic counters and clear bounded rings.
    ASSERT_EQ(app.Pause(), SimErrorCode::kOk);
    ASSERT_EQ(app.Reset(), SimErrorCode::kOk);
    EXPECT_EQ(app.TotalDeliveredSamples(), 0u);
    EXPECT_TRUE(app.AllDeliveredSamples().empty());
    EXPECT_TRUE(app.EgoTrajectory().empty());
    EXPECT_TRUE(app.ChassisSamples().empty());
}

// ============================================================================
// 14. Regression: No-GPU Jolt BVH Raycast, CollisionChunkStreamer & 14-DOF Ground
// ============================================================================

TEST(E2EAcceptanceTest, NoGpuJoltBvhRaycastAndCollisionChunkStreaming) {
    EffectiveConfig cfg = BuildCutInConfig(SteppingMode::kSynchronous, /*num_cameras=*/0);
    cfg.rig.ego.model = "builtin/four_wheel_14dof";
    cfg.engine.map_streaming_enabled = true;

    SensorConfig lidar{};
    lidar.id = "lidar_top";
    lidar.type = SensorType::kLidar;
    lidar.frequency_hz = 10.0;
    lidar.frequency_num = 10;
    lidar.frequency_den = 1;
    lidar.rotation_hz = 10.0;
    lidar.horizontal_fov_deg = 360.0;
    lidar.measurement = MeasurementMode::kIdeal;
    cfg.sensors.id_to_index[lidar.id] = cfg.sensors.sensors.size();
    cfg.sensors.sensors.push_back(lidar);

    SimEngineAppOptions opts{};
    opts.backend_override = "mock";

    SimEngineApp app(opts);
    ASSERT_EQ(app.InitializeWithConfig(cfg), SimErrorCode::kOk);

    // Single-path discipline: Jolt Physics is the sole physics & no-GPU raycast backend.
    ASSERT_NE(app.PhysicsBackend(), nullptr);
    EXPECT_EQ(app.PhysicsBackend()->Kind(), BackendKind::kJoltAdapter);
    ASSERT_NE(app.JoltPhysics(), nullptr);
    EXPECT_GT(app.JoltPhysics()->RegisteredProxyCount(), 0u);

    // Async CollisionChunkStreamer must run without Vulkan (no-GPU parity).
    ASSERT_NE(app.CollisionStreamer(), nullptr);

    // Add a target vehicle ahead of Ego and step so collision streaming + LiDAR + 14-DOF execute.
    ActorSnapshot target{};
    target.mesh_id = BuiltinMeshId::kSedanVehicle;
    target.material = {BuiltinMaterialId::kCarPaint, 1};
    target.semantic_class_id = SemanticClassId::kVehicle;
    target.pose = Transform3f{{18.0f, 0.0f, 0.0f}, Quatf::Identity()};
    target.half_extents = {2.25f, 0.95f, 0.75f};
    target.is_static = true;
    app.AddStaticProp("jolt_target_sedan", target, /*enable_collision=*/true);

    ASSERT_EQ(app.Start(), SimErrorCode::kOk);
    auto summaries = app.RunSteps(5);
    ASSERT_EQ(summaries.size(), 5u);

    // CollisionChunkStreamer should have mounted at least one streamed static-mesh collider chunk.
    const auto stream_stats = app.CollisionStreamer()->Stats();
    EXPECT_GE(stream_stats.active_colliders, 1u);

    // Verify Jolt BVH raycast hits both the road surface downward and the target sedan ahead.
    RayQuery down_ray{};
    down_ray.origin = {app.EgoDynamics()->State().pose_enu.translation.x, 0.0f, 2.0f};
    down_ray.direction = {0.0f, 0.0f, -1.0f};
    down_ray.t_min = 0.05f;
    down_ray.t_max = 10.0f;
    down_ray.layer = RayProxyLayer::kRanging;
    down_ray.instance_mask = 0xFFu;
    RayHit road_hit = app.ActiveRaycastBackend().TraceRay(down_ray);
    ASSERT_TRUE(road_hit.hit);
    EXPECT_NEAR(road_hit.position.z, 0.0f, 0.15f);

    RayQuery fwd_ray{};
    fwd_ray.origin = {10.0f, 0.0f, 0.75f};
    fwd_ray.direction = {1.0f, 0.0f, 0.0f};
    fwd_ray.t_min = 0.1f;
    fwd_ray.t_max = 50.0f;
    fwd_ray.layer = RayProxyLayer::kRanging;
    fwd_ray.instance_mask = 0xFFu;
    RayHit target_hit = app.ActiveRaycastBackend().TraceRay(fwd_ray);
    ASSERT_TRUE(target_hit.hit);
    EXPECT_GT(target_hit.distance, 4.0f);
    EXPECT_LT(target_hit.distance, 12.0f);

    // LiDAR must complete at least one scan with real hits via Jolt BVH.
    ASSERT_FALSE(app.LidarScans().empty());
    EXPECT_GT(app.LidarScans().back().points.size(), 0u);

    // 14-DOF Ego terrain query must keep vehicle grounded cleanly near z = 0.
    const float ego_z = app.EgoDynamics()->State().pose_enu.translation.z;
    EXPECT_NEAR(ego_z, 0.0f, 0.25f);
}

// ============================================================================
// 15. Regression: Dynamic Traffic Signal Phase Sync Propagates to Visual State
// ============================================================================

TEST(E2EAcceptanceTest, DynamicTrafficSignalPhaseSyncPropagatesToVisualState) {
    EffectiveConfig cfg = BuildCutInConfig(SteppingMode::kSynchronous, /*num_cameras=*/0);

    SimEngineAppOptions opts{};
    opts.backend_override = "mock";

    SimEngineApp app(opts);
    ASSERT_EQ(app.InitializeWithConfig(cfg), SimErrorCode::kOk);
    ASSERT_FALSE(app.ActiveTrafficSignalId().empty());
    ASSERT_EQ(app.Start(), SimErrorCode::kOk);

    // Initial phase from default cyclic signal at t=0 is Green.
    app.Step();
    EXPECT_EQ(app.ActiveTrafficSignalPhase(), SignalPhase::kGreen);
    const uint32_t green_mesh = app.ActiveTrafficSignalMeshId();

    // Override to Yellow effective now and verify live sync updates phase & visual gantry mesh ID.
    app.Road().MutableSignals().SetScenarioOverride(
        app.ActiveTrafficSignalId(), SignalPhase::kYellow, app.Now());
    app.Step();
    EXPECT_EQ(app.ActiveTrafficSignalPhase(), SignalPhase::kYellow);
    const uint32_t yellow_mesh = app.ActiveTrafficSignalMeshId();
    EXPECT_NE(yellow_mesh, green_mesh);

    // Override to Red effective now and verify distinct Red gantry mesh ID.
    app.Road().MutableSignals().SetScenarioOverride(
        app.ActiveTrafficSignalId(), SignalPhase::kRed, app.Now());
    app.Step();
    EXPECT_EQ(app.ActiveTrafficSignalPhase(), SignalPhase::kRed);
    const uint32_t red_mesh = app.ActiveTrafficSignalMeshId();
    EXPECT_NE(red_mesh, green_mesh);
    EXPECT_NE(red_mesh, yellow_mesh);

    // Override to Off effective now and verify distinct Off gantry mesh ID.
    app.Road().MutableSignals().SetScenarioOverride(
        app.ActiveTrafficSignalId(), SignalPhase::kOff, app.Now());
    app.Step();
    EXPECT_EQ(app.ActiveTrafficSignalPhase(), SignalPhase::kOff);
    const uint32_t off_mesh = app.ActiveTrafficSignalMeshId();
    EXPECT_NE(off_mesh, green_mesh);
    EXPECT_NE(off_mesh, red_mesh);
}

// ============================================================================
// 16. Regression: Rolling Shutter Unit Contract & Motion Blur CameraView Wiring
// ============================================================================

TEST(E2EAcceptanceTest, RollingShutterAndMotionBlurCameraViewUnitContract) {
#ifndef GS_ENABLE_VULKAN
    GTEST_SKIP() << "Built without GS_ENABLE_VULKAN; PhotorealCameraView inspection skipped.";
#else
    EffectiveConfig cfg = BuildCutInConfig(SteppingMode::kSynchronous, /*num_cameras=*/2);
    // Camera 0 ("front"): per-row readout time = 15 us (1.5e-5 s/row) -> at 180 rows => 2.7 ms frame readout.
    for (auto& sc : cfg.sensors.sensors) {
        if (sc.id == "front") {
            sc.enable_rolling_shutter = true;
            sc.row_readout_time_s = 1.5e-5;
        } else if (sc.id == "cam_1") {
            // Camera 1 ("cam_1"): legacy total frame readout = 15 ms (0.015 s) -> must NOT be multiplied by height!
            sc.enable_rolling_shutter = true;
            sc.row_readout_time_s = 0.015;
        }
    }

    SimEngineAppOptions opts{};
    opts.backend_override = "mock";
    opts.render_scale = 0.1666667f;  // 1080 * 0.1666667 = 180 px height
    opts.enable_motion_blur = true;
    opts.exposure_time_s = 0.008f;

    SimEngineApp app(opts);
    ASSERT_EQ(app.InitializeWithConfig(cfg), SimErrorCode::kOk);
    ASSERT_EQ(app.Start(), SimErrorCode::kOk);
    app.RunSteps(2);

    const RationalTime t = app.Now();

    auto front_view = app.InspectPhotorealCameraView("front", t);
    ASSERT_TRUE(front_view.has_value());
    EXPECT_TRUE(front_view->shutter.enable_rolling_shutter);
    EXPECT_TRUE(front_view->shutter.enable_motion_blur);
    EXPECT_NEAR(front_view->shutter.exposure_time_s, 0.008f, 1e-5f);
    EXPECT_NEAR(front_view->shutter.row_readout_time_s, 1.5e-5f, 1e-7f);
    const float expected_front_frame_readout =
        1.5e-5f * static_cast<float>(front_view->height);
    EXPECT_NEAR(front_view->shutter.frame_readout_time_s, expected_front_frame_readout, 1e-5f);
    // Ego travels +X at 12 m/s, so t_world_cam_end.x must advance by v * (frame_readout + exposure).
    const float front_dx =
        front_view->shutter.t_world_cam_end.translation.x - front_view->t_world_cam.translation.x;
    EXPECT_NEAR(front_dx, 12.0f * (expected_front_frame_readout + 0.008f), 0.01f);

    auto cam1_view = app.InspectPhotorealCameraView("cam_1", t);
    ASSERT_TRUE(cam1_view.has_value());
    EXPECT_TRUE(cam1_view->shutter.enable_rolling_shutter);
    // Legacy 0.015 s must be interpreted as total frame readout (~15 ms), NEVER 0.015 * height!
    EXPECT_NEAR(cam1_view->shutter.frame_readout_time_s, 0.015f, 1e-5f);
    EXPECT_LT(cam1_view->shutter.frame_readout_time_s, 0.05f);
    EXPECT_NEAR(cam1_view->shutter.row_readout_time_s,
                0.015f / static_cast<float>(cam1_view->height), 1e-6f);
#endif
}



