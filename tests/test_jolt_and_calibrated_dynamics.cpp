#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

#include "simulation/physics/jolt_physics_backend.hpp"
#include "simulation/physics/physics_backend_adapter.hpp"
#include "simulation/vehicle/fmi2_vehicle_model.hpp"
#include "simulation/vehicle/four_wheel_dynamics.hpp"
#include "simulation/vehicle/tir_parser.hpp"
#include "simulation/vehicle/vehicle_dynamics.hpp"

namespace fs = std::filesystem;

namespace {

std::string SourceDir() {
#ifdef GS_SOURCE_DIR
    return std::string(GS_SOURCE_DIR);
#else
    return ".";
#endif
}

std::string Fmi2TestLibraryPath() {
#ifdef GS_FMI2_TEST_LIB_PATH
    return std::string(GS_FMI2_TEST_LIB_PATH);
#else
    const std::vector<fs::path> candidates = {
        fs::path("./libfmi2_test_vehicle.so"),
        fs::path("./tests/libfmi2_test_vehicle.so"),
        fs::path("./build/tests/libfmi2_test_vehicle.so"),
    };
    for (const auto& c : candidates) {
        if (fs::exists(c)) return c.string();
    }
    return "libfmi2_test_vehicle.so";
#endif
}

gs::LatchedDomainValues MakePedalControl(float throttle,
                                         float brake,
                                         float steer_wheel_rad,
                                         uint64_t audit_id,
                                         gs::RationalTime latch_time) {
    gs::LatchedDomainValues lv;
    lv.has_lateral = true;
    lv.lateral_mode = gs::LateralMode::kSteeringWheelAngleRad;
    lv.lateral_value = steer_wheel_rad;
    lv.lateral_audit_id = audit_id;
    lv.lateral_latch_time = latch_time;

    lv.has_longitudinal = true;
    lv.longitudinal_mode = gs::LongitudinalMode::kThrottleBrakePedal;
    lv.throttle = throttle;
    lv.brake = brake;
    lv.longitudinal_audit_id = audit_id;
    lv.longitudinal_latch_time = latch_time;

    lv.has_gear = true;
    lv.gear = gs::GearRequest::kDrive;
    lv.gear_audit_id = 1;
    lv.gear_latch_time = gs::RationalTime(0, 1);
    return lv;
}

}  // namespace

// ===========================================================================
// 1. Jolt Physics v5.2.0 Backend: Capabilities, Thin-Wall CCD, Determinism,
//    Bidirectional Impulse Response, and NarrowPhaseQuery Raycasting
// ===========================================================================

TEST(JoltPhysicsBackendTest, CapabilitiesAndFactoryAvailableOnHost) {
    auto caps = gs::QueryPhysicsBackendCapabilities(gs::BackendKind::kJoltAdapter);
    EXPECT_EQ(caps.kind, gs::BackendKind::kJoltAdapter);
    EXPECT_EQ(caps.backend_version, "5.2.0");
    EXPECT_TRUE(caps.available_on_host);
    EXPECT_TRUE(caps.supports_ccd);
    EXPECT_TRUE(caps.supports_ccd_toi);
    EXPECT_TRUE(caps.deterministic_replay);
    EXPECT_TRUE(caps.supports_deterministic_replay);
    EXPECT_TRUE(caps.supports_bidirectional_response);
    EXPECT_TRUE(caps.enforces_single_owner_commit);
    EXPECT_TRUE(caps.supports_external_time_control);

    gs::SimErrorCode err = gs::SimErrorCode::kInvalidState;
    auto backend = gs::CreatePhysicsBackend(gs::BackendKind::kJoltAdapter, {}, nullptr, &err);
    ASSERT_NE(backend, nullptr);
    EXPECT_EQ(err, gs::SimErrorCode::kOk);
    EXPECT_EQ(backend->Kind(), gs::BackendKind::kJoltAdapter);
}

TEST(JoltPhysicsBackendTest, ThinWallCcdLinearCastNoTunnelingAndMonotonicTimeGuard) {
    gs::SimErrorCode err = gs::SimErrorCode::kOk;
    auto backend = gs::CreatePhysicsBackend(gs::BackendKind::kJoltAdapter, {}, nullptr, &err);
    ASSERT_NE(backend, nullptr);
    ASSERT_EQ(err, gs::SimErrorCode::kOk);

    // Thin static wall spanning x in [-0.05, +0.05] (10 cm thick)
    gs::CollisionProxy wall;
    wall.entity = {100, 1};
    wall.part_id = 1;
    wall.shape_type = gs::ShapeType::kObb;
    wall.half_extents = {0.05f, 5.0f, 2.5f};
    wall.collision_layer = gs::CollisionLayer::kStaticWorld;
    wall.collision_mask = gs::CollisionLayer::kAll;
    wall.SetStatic(true);

    gs::Transform3f wall_pose = gs::Transform3f::Identity();
    wall_pose.translation = {0.0f, 0.0f, 1.0f};

    // High-speed dynamic box (half_x = 0.5 m) sweeping at 25 m/s across [-1.5, +1.0] over 0.1 s
    // Expected exact TOI when front face (x + 0.5) hits wall front face (-0.05):
    //   x_hit = -0.55 m -> distance = 0.95 m -> toi_s = 0.95 / 25.0 = 0.038 s
    gs::CollisionProxy box;
    box.entity = {200, 1};
    box.part_id = 1;
    box.shape_type = gs::ShapeType::kObb;
    box.half_extents = {0.5f, 0.5f, 0.5f};
    box.collision_layer = gs::CollisionLayer::kVehicleBody;
    box.collision_mask = gs::CollisionLayer::kAll;
    box.SetStatic(false);
    box.SetMass(1000.0f);

    ASSERT_EQ(backend->RegisterProxy(wall, wall_pose), gs::SimErrorCode::kOk);
    ASSERT_EQ(backend->RegisterProxy(box), gs::SimErrorCode::kOk);

    gs::MotionSegment seg;
    seg.entity = box.entity;
    seg.t_start = gs::RationalTime(0, 1);
    seg.t_end = gs::RationalTime(1, 10);  // 0.10 s
    seg.pose_start = gs::Transform3f::Identity();
    seg.pose_start.translation = {-1.5f, 0.0f, 1.0f};
    seg.pose_end = gs::Transform3f::Identity();
    seg.pose_end.translation = {1.0f, 0.0f, 1.0f};
    seg.vel_start = {25.0f, 0.0f, 0.0f};
    seg.vel_end = {25.0f, 0.0f, 0.0f};

    gs::SolveResult res = backend->StepInterval(/*run_batch=*/1, {seg}, gs::RationalTime(1, 10));
    ASSERT_EQ(res.status, gs::SimErrorCode::kOk) << res.error;
    ASSERT_FALSE(res.events.empty()) << "Jolt LinearCast CCD must detect thin-wall impact";
    EXPECT_NEAR(res.events[0].toi_s, 0.038, 2.5e-3);
    EXPECT_TRUE(res.events[0].impulse_ns.has_value());
    EXPECT_GT(*res.events[0].impulse_ns, 1000.0f);

    ASSERT_EQ(res.proposed_states.size(), 1u);
    EXPECT_EQ(res.proposed_states[0].entity, box.entity);
    EXPECT_LT(res.proposed_states[0].pose.translation.x, 0.0f)
        << "Box must NOT tunnel through thin [-0.05, +0.05] wall";
    EXPECT_LE(res.proposed_states[0].velocity.x, 0.0f)
        << "Post-impact velocity must bounce/clamp against wall";
    EXPECT_TRUE(res.proposed_states[0].has_velocity_discontinuity);

    // Monotonic commit_time guard within same run_batch
    gs::SolveResult regressed =
        backend->StepInterval(/*run_batch=*/1, {seg}, gs::RationalTime(1, 20));
    EXPECT_EQ(regressed.status, gs::SimErrorCode::kTimeModeConflict);
}

TEST(JoltPhysicsBackendTest, DeterministicReplay4xInvarianceAcrossResetsAndOrder) {
    gs::JoltPhysicsBackend jolt;

    gs::CollisionProxy wall;
    wall.entity = {10, 1};
    wall.part_id = 1;
    wall.shape_type = gs::ShapeType::kObb;
    wall.half_extents = {0.05f, 6.0f, 2.0f};
    wall.collision_layer = gs::CollisionLayer::kStaticWorld;
    wall.collision_mask = gs::CollisionLayer::kAll;
    wall.SetStatic(true);
    gs::Transform3f wall_pose = gs::Transform3f::Identity();
    wall_pose.translation = {5.0f, 0.0f, 1.0f};

    gs::CollisionProxy car1;
    car1.entity = {20, 1};
    car1.part_id = 1;
    car1.shape_type = gs::ShapeType::kObb;
    car1.half_extents = {1.0f, 0.9f, 0.7f};
    car1.SetStatic(false);
    car1.SetMass(1600.0f);

    gs::CollisionProxy car2;
    car2.entity = {30, 1};
    car2.part_id = 1;
    car2.shape_type = gs::ShapeType::kCapsule;
    car2.radius = 0.45f;
    car2.half_height = 0.6f;
    car2.SetStatic(false);
    car2.SetMass(80.0f);

    gs::MotionSegment seg1;
    seg1.entity = car1.entity;
    seg1.t_start = gs::RationalTime(0, 1);
    seg1.t_end = gs::RationalTime(1, 4);
    seg1.pose_start.translation = {0.0f, 0.0f, 1.0f};
    seg1.pose_end.translation = {7.5f, 0.0f, 1.0f};
    seg1.vel_start = {30.0f, 0.0f, 0.0f};
    seg1.vel_end = {30.0f, 0.0f, 0.0f};

    gs::MotionSegment seg2;
    seg2.entity = car2.entity;
    seg2.t_start = gs::RationalTime(0, 1);
    seg2.t_end = gs::RationalTime(1, 4);
    seg2.pose_start.translation = {2.0f, 3.0f, 1.0f};
    seg2.pose_end.translation = {6.0f, 3.0f, 1.0f};
    seg2.vel_start = {16.0f, 0.0f, 0.0f};
    seg2.vel_end = {16.0f, 0.0f, 0.0f};

    gs::DeterminismBenchmarkConfig cfg;
    cfg.num_runs = 4;
    cfg.shuffle_proxy_insertion_order = true;
    cfg.shuffle_segment_order = true;

    auto report = jolt.VerifyDeterminism(
        /*run_batch=*/1,
        {wall, car1, car2},
        {wall_pose, gs::Transform3f::Identity(), gs::Transform3f::Identity()},
        {seg1, seg2},
        gs::RationalTime(1, 4),
        cfg);

    ASSERT_EQ(report.status, gs::SimErrorCode::kOk) << report.diagnostic;
    EXPECT_TRUE(report.deterministic) << report.diagnostic;
    EXPECT_EQ(report.runs_compared, 4u);
    EXPECT_GT(report.event_count, 0u);
    EXPECT_DOUBLE_EQ(report.max_position_diff_m, 0.0);
    EXPECT_DOUBLE_EQ(report.max_velocity_diff_mps, 0.0);
    EXPECT_DOUBLE_EQ(report.max_toi_diff_s, 0.0);
    for (uint64_t digest : report.run_digests) {
        EXPECT_EQ(digest, report.reference_digest);
    }

    // Verify Reset + reversed proxy registration reproduces the exact same digest
    jolt.Reset();
    ASSERT_EQ(jolt.RegisterProxy(car2), gs::SimErrorCode::kOk);
    ASSERT_EQ(jolt.RegisterProxy(car1), gs::SimErrorCode::kOk);
    ASSERT_EQ(jolt.RegisterProxy(wall, wall_pose), gs::SimErrorCode::kOk);
    auto replay_res = jolt.StepInterval(1, {seg2, seg1}, gs::RationalTime(1, 4));
    ASSERT_EQ(replay_res.status, gs::SimErrorCode::kOk);
    EXPECT_EQ(gs::ComputeSolveResultDigest(replay_res), report.reference_digest);
}

TEST(JoltPhysicsBackendTest, BidirectionalImpulseAndStaticMeshRaycast) {
    gs::JoltPhysicsBackend jolt;

    // 1. Bidirectional dynamic-vs-dynamic collision (equal mass 1500 kg rear-end impact)
    gs::CollisionProxy car_a;
    car_a.entity = {1, 1};
    car_a.part_id = 1;
    car_a.shape_type = gs::ShapeType::kObb;
    car_a.half_extents = {1.0f, 0.9f, 0.7f};
    car_a.SetStatic(false);
    car_a.SetMass(1500.0f);

    gs::CollisionProxy car_b;
    car_b.entity = {2, 1};
    car_b.part_id = 1;
    car_b.shape_type = gs::ShapeType::kObb;
    car_b.half_extents = {1.0f, 0.9f, 0.7f};
    car_b.SetStatic(false);
    car_b.SetMass(1500.0f);

    // 2. Static triangle mesh wall at x = 25.0 m + static OBB pillar at x = 15.0 m
    gs::CollisionProxy mesh_wall;
    mesh_wall.entity = {3, 1};
    mesh_wall.part_id = 1;
    mesh_wall.shape_type = gs::ShapeType::kStaticMesh;
    mesh_wall.collision_layer = gs::CollisionLayer::kStaticWorld;
    mesh_wall.SetStatic(true);
    mesh_wall.static_triangles = {
        {{25.0f, -5.0f, 0.0f}, {25.0f, 5.0f, 0.0f}, {25.0f, 5.0f, 5.0f}},
        {{25.0f, -5.0f, 0.0f}, {25.0f, 5.0f, 5.0f}, {25.0f, -5.0f, 5.0f}},
    };

    gs::CollisionProxy obb_pillar;
    obb_pillar.entity = {4, 1};
    obb_pillar.part_id = 2;
    obb_pillar.shape_type = gs::ShapeType::kObb;
    obb_pillar.half_extents = {0.5f, 0.5f, 2.0f};
    obb_pillar.collision_layer = gs::CollisionLayer::kStaticWorld;
    obb_pillar.SetStatic(true);
    gs::Transform3f pillar_pose = gs::Transform3f::Identity();
    pillar_pose.translation = {15.0f, 0.0f, 2.0f};

    ASSERT_EQ(jolt.RegisterProxy(car_a), gs::SimErrorCode::kOk);
    ASSERT_EQ(jolt.RegisterProxy(car_b), gs::SimErrorCode::kOk);
    ASSERT_EQ(jolt.RegisterProxy(mesh_wall), gs::SimErrorCode::kOk);
    ASSERT_EQ(jolt.RegisterProxy(obb_pillar, pillar_pose), gs::SimErrorCode::kOk);

    gs::MotionSegment seg_a;
    seg_a.entity = car_a.entity;
    seg_a.t_start = gs::RationalTime(0, 1);
    seg_a.t_end = gs::RationalTime(1, 5);  // 0.2 s
    seg_a.pose_start.translation = {0.0f, 0.0f, 1.0f};
    seg_a.pose_end.translation = {2.4f, 0.0f, 1.0f};
    seg_a.vel_start = {12.0f, 0.0f, 0.0f};
    seg_a.vel_end = {12.0f, 0.0f, 0.0f};

    gs::MotionSegment seg_b;
    seg_b.entity = car_b.entity;
    seg_b.t_start = gs::RationalTime(0, 1);
    seg_b.t_end = gs::RationalTime(1, 5);
    seg_b.pose_start.translation = {2.5f, 0.0f, 1.0f};
    seg_b.pose_end.translation = {2.5f, 0.0f, 1.0f};
    seg_b.vel_start = {0.0f, 0.0f, 0.0f};
    seg_b.vel_end = {0.0f, 0.0f, 0.0f};

    auto res = jolt.StepInterval(1, {seg_a, seg_b}, gs::RationalTime(1, 5));
    ASSERT_EQ(res.status, gs::SimErrorCode::kOk) << res.error;
    ASSERT_FALSE(res.events.empty());
    ASSERT_EQ(res.proposed_states.size(), 2u);

    // Car A slowed down, Car B accelerated forward (bidirectional momentum transfer!)
    float va_after = res.proposed_states[0].velocity.x;
    float vb_after = res.proposed_states[1].velocity.x;
    EXPECT_LT(va_after, 9.0f);
    EXPECT_GT(vb_after, 3.0f);
    EXPECT_NEAR(va_after + vb_after, 12.0f, 1.0f);  // Approximate linear momentum conservation

    // NarrowPhaseQuery Raycast across OBB pillar (x=14.5) AND static triangle mesh wall (x=25.0)
    gs::RayQuery rq;
    rq.origin = {10.0f, 0.0f, 2.0f};
    rq.direction = {1.0f, 0.0f, 0.0f};
    rq.t_min = 0.01f;
    rq.t_max = 50.0f;
    rq.instance_mask = gs::CollisionLayer::kStaticWorld;

    gs::RayHit closest = jolt.TraceRay(rq);
    ASSERT_TRUE(closest.hit);
    EXPECT_EQ(closest.entity, obb_pillar.entity);
    EXPECT_NEAR(closest.distance, 4.5f, 0.02f);
    EXPECT_NEAR(closest.normal.x, -1.0f, 0.05f);

    auto multi = jolt.TraceRayMultiHit(rq, 4);
    ASSERT_GE(multi.size(), 2u);
    EXPECT_EQ(multi[0].entity, obb_pillar.entity);
    EXPECT_EQ(multi[1].entity, mesh_wall.entity);
    EXPECT_NEAR(multi[1].distance, 15.0f, 0.05f);
}

// ===========================================================================
// 2. Pacejka .tir Parser & Calibrated 14-DOF Ego Vehicle Dynamics
// ===========================================================================

TEST(CalibratedVehicleDynamicsTest, TirParserAndPacejkaCombinedFrictionEllipse) {
    fs::path tir_path =
        fs::path(SourceDir()) / "examples" / "calibration" / "passenger_sedan_235_45R18.tir";
    ASSERT_TRUE(fs::exists(tir_path)) << "Missing .tir file: " << tir_path;

    gs::PacejkaTirParams tir;
    std::string err;
    ASSERT_TRUE(gs::TirTireParser::ParseFile(tir_path.string(), &tir, &err)) << err;
    EXPECT_NEAR(tir.unloaded_radius_m, 0.334f, 1e-4f);
    EXPECT_NEAR(tir.fnomin_n, 4500.0f, 1e-2f);
    EXPECT_NEAR(tir.pdx1, 1.12f, 1e-3f);
    EXPECT_NEAR(tir.pdy1, 1.05f, 1e-3f);

    // Pure longitudinal traction vs pure lateral cornering vs combined slip
    auto pure_long = gs::EvaluatePacejkaCombined(tir, 4500.0f, 0.12f, 0.0f, 1.0f, 15.0f);
    auto pure_lat = gs::EvaluatePacejkaCombined(tir, 4500.0f, 0.0f, -0.10f, 1.0f, 15.0f);
    auto combined = gs::EvaluatePacejkaCombined(tir, 4500.0f, -0.18f, -0.10f, 1.0f, 15.0f);

    EXPECT_GT(pure_long.fx_n, 3500.0f);
    EXPECT_NEAR(pure_long.fy_n, 0.0f, 1.0f);
    EXPECT_GT(pure_lat.fy_n, 3000.0f);  // alpha < 0 -> Fy > 0
    EXPECT_LT(combined.fx_n, -2500.0f);
    EXPECT_LT(std::abs(combined.fy_n), std::abs(pure_lat.fy_n))
        << "Combined braking must reduce available lateral tire force (friction ellipse)";
    EXPECT_LE(combined.combined_utilization, 1.001f);

    // Road friction scaling check (wet vs dry)
    auto wet_brake = gs::EvaluatePacejkaCombined(tir, 4500.0f, -0.15f, 0.0f, 0.35f, 15.0f);
    EXPECT_LT(std::abs(wet_brake.fx_n), 0.45f * std::abs(pure_long.fx_n));
}

TEST(CalibratedVehicleDynamicsTest, FourteenDofSquatDiveRollAbsEscAndChassisSensor) {
    fs::path yaml_path =
        fs::path(SourceDir()) / "examples" / "calibration" / "sedan_calibration.yaml";
    ASSERT_TRUE(fs::exists(yaml_path)) << "Missing YAML file: " << yaml_path;

    // -----------------------------------------------------------------------
    // A. Acceleration Squat & Braking Dive + Dynamic Weight Transfer
    // -----------------------------------------------------------------------
    std::string err;
    auto model = gs::CalibratedFourWheelModel::CreateFromYaml(
        gs::EntityId{1, 1}, yaml_path.string(), gs::Transform3f::Identity(), 0.0f, &err);
    ASSERT_NE(model, nullptr) << err;

    gs::RationalTime t(0, 1);
    const gs::RationalTime dt = gs::RationalTime::FromMilliseconds(20);

    float min_squat_pitch = 0.0f;
    bool observed_rear_weight_transfer = false;
    for (int step = 0; step < 120; ++step) {  // 2.4 s full throttle
        auto lv = MakePedalControl(1.0f, 0.0f, 0.0f, 10, gs::RationalTime(0, 1));
        model->Step(t, t + dt, lv);
        t = t + dt;
        min_squat_pitch = std::min(min_squat_pitch, model->BodyPitchRad());
        const auto& fz = model->WheelVerticalLoadsN();
        if ((fz[2] + fz[3]) > (fz[0] + fz[1]) + 200.0f) {
            observed_rear_weight_transfer = true;
        }
    }
    EXPECT_GT(model->State().speed_mps, 10.0f);
    EXPECT_LT(min_squat_pitch, -0.005f) << "Acceleration must pitch nose UP (squat < 0)";
    EXPECT_TRUE(observed_rear_weight_transfer)
        << "Acceleration must transfer vertical load to rear wheels";

    float max_dive_pitch = 0.0f;
    bool observed_front_weight_transfer = false;
    for (int step = 0; step < 120; ++step) {  // 2.4 s full braking
        auto lv = MakePedalControl(0.0f, 1.0f, 0.0f, 20, gs::RationalTime::FromMilliseconds(2400));
        model->Step(t, t + dt, lv);
        t = t + dt;
        max_dive_pitch = std::max(max_dive_pitch, model->BodyPitchRad());
        const auto& fz = model->WheelVerticalLoadsN();
        if ((fz[0] + fz[1]) > (fz[2] + fz[3]) + 800.0f) {
            observed_front_weight_transfer = true;
        }
        if (model->State().speed_mps < 0.2f) break;
    }
    EXPECT_GT(max_dive_pitch, 0.01f) << "Hard braking must pitch nose DOWN (dive > 0)";
    EXPECT_TRUE(observed_front_weight_transfer)
        << "Braking must transfer vertical load to front wheels";

    // -----------------------------------------------------------------------
    // B. Cornering Body Roll + ChassisSensor 7-Group Verification
    // -----------------------------------------------------------------------
    auto corner_model = gs::CalibratedFourWheelModel::CreateFromYaml(
        gs::EntityId{2, 1}, yaml_path.string(), gs::Transform3f::Identity(), 18.0f, &err);
    ASSERT_NE(corner_model, nullptr) << err;

    gs::RationalTime tc(0, 1);
    float max_roll_rad = 0.0f;
    for (int step = 0; step < 100; ++step) {  // 2.0 s steady left turn
        auto lv = MakePedalControl(0.18f, 0.0f, 1.2f, 30, gs::RationalTime(0, 1));
        corner_model->Step(tc, tc + dt, lv);
        tc = tc + dt;
        max_roll_rad = std::max(max_roll_rad, corner_model->BodyRollRad());
    }
    EXPECT_GT(corner_model->BodyYawRad(), 0.2f);
    EXPECT_GT(max_roll_rad, 0.012f) << "Left cornering must roll body outward (+roll)";
    // Outside (right) wheels must carry more vertical load than inside (left) wheels
    const auto& cfz = corner_model->WheelVerticalLoadsN();
    EXPECT_GT(cfz[1] + cfz[3], cfz[0] + cfz[2] + 400.0f);

    // Sample all 7 groups via ChassisSensor
    auto manifest = gs::ChassisCapabilityManifest::DefaultPassengerCar(gs::EntityId{2, 1}, 50.0);
    gs::ChassisSensor sensor(manifest);
    gs::ChassisSubscriptionRequest sub;
    sub.field_group_mask = gs::ChassisFieldGroup::kAll;
    sub.mode = gs::MeasurementMode::kIdeal;
    gs::ChassisSample sample =
        sensor.Sample(/*run_batch=*/1, /*seq=*/1, tc, corner_model->State(), nullptr, sub);

    ASSERT_TRUE(sample.body_motion.included);
    ASSERT_TRUE(sample.steering.included);
    ASSERT_TRUE(sample.wheels.included);
    ASSERT_EQ(sample.wheels.wheels.size(), 4u);
    for (const auto& ws : sample.wheels.wheels) {
        ASSERT_TRUE(ws.tire_load_n.IsAvailable());
        EXPECT_GT(*ws.tire_load_n.value, 1000.0f);
        ASSERT_TRUE(ws.wheel_omega_radps.IsAvailable());
        EXPECT_GT(*ws.wheel_omega_radps.value, 20.0f);
        ASSERT_TRUE(ws.suspension_travel_m.IsAvailable());
        EXPECT_GT(std::abs(*ws.suspension_travel_m.value), 1e-4f);
        ASSERT_TRUE(ws.slip_ratio.IsAvailable());
    }

    // -----------------------------------------------------------------------
    // C. Wet Low-Mu ABS Activation Preventing Wheel Lockup (ABS ON vs ABS OFF)
    // -----------------------------------------------------------------------
    gs::DynamicSurfaceState wet_surface;
    wet_surface.wetness = 1.0f;
    wet_surface.water_film_thickness_mm = 4.0f;  // maps road_mu_scale ~ 0.35

    auto abs_on = gs::CalibratedFourWheelModel::CreateFromYaml(
        gs::EntityId{3, 1}, yaml_path.string(), gs::Transform3f::Identity(), 22.0f, &err);
    auto abs_off = gs::CalibratedFourWheelModel::CreateFromYaml(
        gs::EntityId{4, 1}, yaml_path.string(), gs::Transform3f::Identity(), 22.0f, &err);
    ASSERT_NE(abs_on, nullptr);
    ASSERT_NE(abs_off, nullptr);

    abs_on->SetSurfaceState(wet_surface);
    abs_off->SetSurfaceState(wet_surface);
    abs_on->SetAbsEnabled(true);
    abs_off->SetAbsEnabled(false);

    bool abs_triggered = false;
    float min_omega_abs_on = 1e9f;
    float min_omega_abs_off = 1e9f;
    gs::RationalTime tw(0, 1);
    const gs::RationalTime dtw = gs::RationalTime::FromMilliseconds(10);

    for (int step = 0; step < 350; ++step) {
        auto lv = MakePedalControl(0.0f, 1.0f, 0.0f, 40, gs::RationalTime(0, 1));
        abs_on->Step(tw, tw + dtw, lv);
        abs_off->Step(tw, tw + dtw, lv);
        tw = tw + dtw;

        if (abs_on->State().abs_active) abs_triggered = true;
        if (abs_on->State().speed_mps > 4.0f) {
            for (const auto& w : abs_on->State().wheels) {
                min_omega_abs_on = std::min(min_omega_abs_on, w.angular_vel_radps);
            }
        }
        if (abs_off->State().speed_mps > 4.0f) {
            for (const auto& w : abs_off->State().wheels) {
                min_omega_abs_off = std::min(min_omega_abs_off, w.angular_vel_radps);
            }
        }
    }

    EXPECT_TRUE(abs_triggered) << "Wet emergency braking MUST activate ABS";
    EXPECT_GT(min_omega_abs_on, 5.0f) << "ABS ON must prevent wheel lockup while moving";
    EXPECT_LT(min_omega_abs_off, 0.5f) << "ABS OFF should experience wheel lockup on low-mu wet road";

    // -----------------------------------------------------------------------
    // D. ESC Yaw Stabilization on Low-Mu Aggressive Step-Steer
    // -----------------------------------------------------------------------
    auto esc_model = gs::CalibratedFourWheelModel::CreateFromYaml(
        gs::EntityId{5, 1}, yaml_path.string(), gs::Transform3f::Identity(), 22.0f, &err);
    ASSERT_NE(esc_model, nullptr);
    esc_model->SetRoadFrictionScale(0.35f);
    esc_model->SetEscEnabled(true);

    bool esc_triggered = false;
    gs::RationalTime te(0, 1);
    for (int step = 0; step < 150; ++step) {
        // Sudden aggressive steering reversal on wet surface to trigger yaw-rate error
        float sw = (step < 50) ? 2.8f : -2.8f;
        uint64_t aid = (step < 50) ? 50u : 51u;
        auto lv = MakePedalControl(0.25f, 0.0f, sw, aid, te);
        esc_model->Step(te, te + dtw, lv);
        te = te + dtw;
        if (esc_model->State().esc_active) {
            esc_triggered = true;
        }
    }
    EXPECT_TRUE(esc_triggered) << "Aggressive wet slalom must engage ESC differential braking";
}

// ===========================================================================
// 3. FMI 2.0 Co-Simulation (.fmu / .so) Real dlopen() End-to-End Test
// ===========================================================================

TEST(Fmi2VehicleModelTest, ParseModelDescriptionXmlAndDlopenCoSimulationStep) {
    // Verify FMI 2.0 modelDescription.xml parser
    const std::string xml = R"XML(<?xml version="1.0" encoding="UTF-8"?>
<fmiModelDescription fmiVersion="2.0" modelName="TestSedanFMU" guid="{1234-abcd}">
  <CoSimulation modelIdentifier="fmi2_test_vehicle" canHandleVariableCommunicationStepSize="true"/>
  <ModelVariables>
    <ScalarVariable name="throttle" valueReference="0" causality="input"/>
    <ScalarVariable name="brake" valueReference="1" causality="input"/>
    <ScalarVariable name="steer_rad" valueReference="2" causality="input"/>
    <ScalarVariable name="road_mu" valueReference="3" causality="input"/>
    <ScalarVariable name="x" valueReference="10" causality="output"/>
    <ScalarVariable name="y" valueReference="11" causality="output"/>
    <ScalarVariable name="yaw" valueReference="13" causality="output"/>
    <ScalarVariable name="vx" valueReference="16" causality="output"/>
  </ModelVariables>
</fmiModelDescription>)XML";

    gs::Fmi2ModelDescription desc;
    std::string xml_err;
    ASSERT_TRUE(gs::Fmi2VehicleDynamicsModel::ParseModelDescriptionXml(xml, &desc, &xml_err))
        << xml_err;
    EXPECT_EQ(desc.model_name, "TestSedanFMU");
    EXPECT_EQ(desc.model_identifier, "fmi2_test_vehicle");
    EXPECT_EQ(desc.guid, "{1234-abcd}");
    EXPECT_EQ(desc.name_to_vr["throttle"], 0u);
    EXPECT_EQ(desc.name_to_vr["vx"], 16u);

    // Real dlopen() of compiled libfmi2_test_vehicle.so and closed-loop stepping
    std::string lib_path = Fmi2TestLibraryPath();
    ASSERT_TRUE(fs::exists(lib_path)) << "Missing compiled FMU test library: " << lib_path;

    gs::Fmi2VehicleConfig fmu_cfg;
    fmu_cfg.fmu_or_so_path = lib_path;
    fmu_cfg.instance_name = "test_ego_fmu";

    gs::Fmi2VehicleDynamicsModel fmu(
        gs::EntityId{99, 1}, fmu_cfg, gs::Transform3f::Identity(), 0.0f);
    std::string init_err;
    ASSERT_TRUE(fmu.Initialize(&init_err)) << init_err;
    ASSERT_TRUE(fmu.IsInitialized());

    gs::RationalTime t(0, 1);
    const gs::RationalTime dt = gs::RationalTime::FromMilliseconds(20);

    // Phase 1: Accelerate + steer left for 2.0 s
    for (int i = 0; i < 100; ++i) {
        gs::LatchedDomainValues lv;
        lv.has_longitudinal = true;
        lv.longitudinal_mode = gs::LongitudinalMode::kThrottleBrakePedal;
        lv.throttle = 0.8f;
        lv.brake = 0.0f;
        lv.has_lateral = true;
        lv.lateral_mode = gs::LateralMode::kFrontWheelAngleRad;
        lv.lateral_value = 0.08f;
        gs::MotionSegment seg = fmu.Step(t, t + dt, lv);
        EXPECT_EQ(seg.entity, (gs::EntityId{99, 1}));
        t = t + dt;
    }

    const float v_after_accel = fmu.State().speed_mps;
    EXPECT_GT(v_after_accel, 5.0f);
    EXPECT_GT(fmu.State().pose_enu.translation.x, 4.0f);
    EXPECT_GT(fmu.State().pose_enu.translation.y, 0.3f);
    EXPECT_GT(fmu.State().angular_velocity_radps.z, 0.1f);

    // Phase 2: Brake for 1.5 s
    for (int i = 0; i < 75; ++i) {
        gs::LatchedDomainValues lv;
        lv.has_longitudinal = true;
        lv.longitudinal_mode = gs::LongitudinalMode::kThrottleBrakePedal;
        lv.throttle = 0.0f;
        lv.brake = 0.8f;
        fmu.Step(t, t + dt, lv);
        t = t + dt;
    }

    EXPECT_LT(fmu.State().speed_mps, v_after_accel * 0.25f);
}
