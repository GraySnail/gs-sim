#include <dlfcn.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <set>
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
// 3. FMI 2.0 Co-Simulation (.fmu / .so) Real dlopen() End-to-End & Security Tests
// ===========================================================================

namespace {

uint32_t ComputeZipCrc32(const std::string& data) {
    uint32_t crc = 0xFFFFFFFFu;
    for (unsigned char b : data) {
        crc ^= b;
        for (int i = 0; i < 8; ++i) {
            crc = (crc & 1u) ? ((crc >> 1) ^ 0xEDB88320u) : (crc >> 1);
        }
    }
    return ~crc;
}

void AppendLe16(std::string* out, uint16_t v) {
    out->push_back(static_cast<char>(v & 0xFFu));
    out->push_back(static_cast<char>((v >> 8) & 0xFFu));
}

void AppendLe32(std::string* out, uint32_t v) {
    out->push_back(static_cast<char>(v & 0xFFu));
    out->push_back(static_cast<char>((v >> 8) & 0xFFu));
    out->push_back(static_cast<char>((v >> 16) & 0xFFu));
    out->push_back(static_cast<char>((v >> 24) & 0xFFu));
}

struct ZipEntrySpec {
    std::string name;
    std::string data;
    uint32_t external_attr = (0100644u << 16);
};

bool WriteStoredZip(const fs::path& zip_path, const std::vector<ZipEntrySpec>& entries) {
    std::string out;
    struct CentralRec {
        uint32_t crc = 0;
        uint32_t size = 0;
        uint32_t offset = 0;
    };
    std::vector<CentralRec> recs;
    recs.reserve(entries.size());

    for (const auto& e : entries) {
        CentralRec rec;
        rec.crc = ComputeZipCrc32(e.data);
        rec.size = static_cast<uint32_t>(e.data.size());
        rec.offset = static_cast<uint32_t>(out.size());
        recs.push_back(rec);

        AppendLe32(&out, 0x04034b50u);  // Local file header signature
        AppendLe16(&out, 20u);          // Version needed
        AppendLe16(&out, 0u);           // Flags
        AppendLe16(&out, 0u);           // Compression: STORED
        AppendLe16(&out, 0u);           // Mod time
        AppendLe16(&out, 0u);           // Mod date
        AppendLe32(&out, rec.crc);
        AppendLe32(&out, rec.size);
        AppendLe32(&out, rec.size);
        AppendLe16(&out, static_cast<uint16_t>(e.name.size()));
        AppendLe16(&out, 0u);           // Extra length
        out.append(e.name);
        out.append(e.data);
    }

    const uint32_t cd_offset = static_cast<uint32_t>(out.size());
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        const auto& rec = recs[i];
        AppendLe32(&out, 0x02014b50u);              // Central directory header signature
        AppendLe16(&out, static_cast<uint16_t>((3u << 8) | 20u));  // Unix + v2.0
        AppendLe16(&out, 20u);                      // Version needed
        AppendLe16(&out, 0u);                       // Flags
        AppendLe16(&out, 0u);                       // Compression: STORED
        AppendLe16(&out, 0u);                       // Mod time
        AppendLe16(&out, 0u);                       // Mod date
        AppendLe32(&out, rec.crc);
        AppendLe32(&out, rec.size);
        AppendLe32(&out, rec.size);
        AppendLe16(&out, static_cast<uint16_t>(e.name.size()));
        AppendLe16(&out, 0u);                       // Extra len
        AppendLe16(&out, 0u);                       // Comment len
        AppendLe16(&out, 0u);                       // Disk number start
        AppendLe16(&out, 0u);                       // Internal attrs
        AppendLe32(&out, e.external_attr);          // External attrs (Unix mode in high 16 bits)
        AppendLe32(&out, rec.offset);
        out.append(e.name);
    }
    const uint32_t cd_size = static_cast<uint32_t>(out.size()) - cd_offset;

    AppendLe32(&out, 0x06054b50u);  // End of central directory signature
    AppendLe16(&out, 0u);
    AppendLe16(&out, 0u);
    AppendLe16(&out, static_cast<uint16_t>(entries.size()));
    AppendLe16(&out, static_cast<uint16_t>(entries.size()));
    AppendLe32(&out, cd_size);
    AppendLe32(&out, cd_offset);
    AppendLe16(&out, 0u);

    std::ofstream ofs(zip_path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return false;
    ofs.write(out.data(), static_cast<std::streamsize>(out.size()));
    return ofs.good();
}

std::string ReadBinaryFile(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
}

std::string MakeValidVehicleModelDescriptionXml(const std::string& model_id) {
    return std::string(R"XML(<?xml version="1.0" encoding="UTF-8"?>
<fmiModelDescription fmiVersion="2.0" modelName="TestSedanFMU" guid="{1234-abcd}">
  <CoSimulation modelIdentifier=")XML") +
           model_id +
           R"XML(" canHandleVariableCommunicationStepSize="true"/>
  <ModelVariables>
    <ScalarVariable name="throttle" valueReference="0" causality="input"><Real/></ScalarVariable>
    <ScalarVariable name="brake" valueReference="1" causality="input"><Real/></ScalarVariable>
    <ScalarVariable name="steer_rad" valueReference="2" causality="input"><Real/></ScalarVariable>
    <ScalarVariable name="road_mu" valueReference="3" causality="input"><Real/></ScalarVariable>
    <ScalarVariable name="x" valueReference="10" causality="output"><Real/></ScalarVariable>
    <ScalarVariable name="y" valueReference="11" causality="output"><Real/></ScalarVariable>
    <ScalarVariable name="z" valueReference="12" causality="output"><Real/></ScalarVariable>
    <ScalarVariable name="yaw" valueReference="13" causality="output"><Real/></ScalarVariable>
    <ScalarVariable name="pitch" valueReference="14" causality="output"><Real/></ScalarVariable>
    <ScalarVariable name="roll" valueReference="15" causality="output"><Real/></ScalarVariable>
    <ScalarVariable name="vx" valueReference="16" causality="output"><Real/></ScalarVariable>
    <ScalarVariable name="vy" valueReference="17" causality="output"><Real/></ScalarVariable>
    <ScalarVariable name="yaw_rate" valueReference="18" causality="output"><Real/></ScalarVariable>
  </ModelVariables>
</fmiModelDescription>)XML";
}

struct ScopedTempDir {
    fs::path path;
    explicit ScopedTempDir(const std::string& prefix) {
        std::string tmpl = (fs::temp_directory_path() / (prefix + "_XXXXXX")).string();
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char* dir = ::mkdtemp(buf.data());
        if (dir) {
            path = fs::path(dir);
        }
    }
    ~ScopedTempDir() {
        if (!path.empty()) {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    }
};

std::set<std::string> SnapshotGsFmuTempDirs() {
    std::set<std::string> result;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(fs::temp_directory_path(), ec)) {
        if (ec) break;
        const std::string name = entry.path().filename().string();
        if (name.rfind("gs_fmu_", 0) == 0) {
            result.insert(name);
        }
    }
    return result;
}

struct TestFmuDiagnostics {
    void* handle = nullptr;
    void (*reset_diag)() = nullptr;
    int (*get_real_after_error)() = nullptr;
    int (*reset_calls)() = nullptr;
    int (*prefixed_instantiates)() = nullptr;
    int (*terminate_after_fatal)() = nullptr;
    int (*free_after_fatal)() = nullptr;
    int (*road_mu_set_during_step)() = nullptr;
    double (*last_init_road_mu)() = nullptr;

    bool Open(const std::string& so_path) {
        handle = ::dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) return false;
        reset_diag = reinterpret_cast<void (*)()>(
            ::dlsym(handle, "gs_test_fmu_reset_diagnostics"));
        get_real_after_error = reinterpret_cast<int (*)()>(
            ::dlsym(handle, "gs_test_fmu_get_real_after_error_count"));
        reset_calls = reinterpret_cast<int (*)()>(
            ::dlsym(handle, "gs_test_fmu_reset_call_count"));
        prefixed_instantiates = reinterpret_cast<int (*)()>(
            ::dlsym(handle, "gs_test_fmu_prefixed_instantiate_count"));
        terminate_after_fatal = reinterpret_cast<int (*)()>(
            ::dlsym(handle, "gs_test_fmu_terminate_after_fatal_count"));
        free_after_fatal = reinterpret_cast<int (*)()>(
            ::dlsym(handle, "gs_test_fmu_free_after_fatal_count"));
        road_mu_set_during_step = reinterpret_cast<int (*)()>(
            ::dlsym(handle, "gs_test_fmu_road_mu_set_during_step_count"));
        last_init_road_mu = reinterpret_cast<double (*)()>(
            ::dlsym(handle, "gs_test_fmu_last_init_road_mu"));
        return reset_diag && get_real_after_error && reset_calls && prefixed_instantiates &&
               terminate_after_fatal && free_after_fatal && road_mu_set_during_step &&
               last_init_road_mu;
    }

    ~TestFmuDiagnostics() {
        if (handle) {
            ::dlclose(handle);
            handle = nullptr;
        }
    }
};

}  // namespace

TEST(Fmi2VehicleModelTest, ParseModelDescriptionXmlAndDlopenCoSimulationStep) {
    // Verify FMI 2.0 modelDescription.xml parser
    const std::string xml = R"XML(<?xml version="1.0" encoding="UTF-8"?>
<fmiModelDescription fmiVersion="2.0" modelName="TestSedanFMU" guid="{1234-abcd}">
  <!-- <ScalarVariable name="throttle" valueReference="999" causality="input"><Real/></ScalarVariable> -->
  <CoSimulation modelIdentifier="fmi2_test_vehicle" canHandleVariableCommunicationStepSize="true"/>
  <ModelVariables>
    <ScalarVariable name="throttle" valueReference="0" causality="input"><Real/></ScalarVariable>
    <ScalarVariable name="brake" valueReference="1" causality="input"><Real/></ScalarVariable>
    <ScalarVariable name="steer_rad" valueReference="2" causality="input"><Real/></ScalarVariable>
    <ScalarVariable name="road_mu" valueReference="3" causality="input"><Real/></ScalarVariable>
    <ScalarVariable name="x" valueReference="10" causality="output"><Real/></ScalarVariable>
    <ScalarVariable name="y" valueReference="11" causality="output"><Real/></ScalarVariable>
    <ScalarVariable name="yaw" valueReference="13" causality="output"><Real/></ScalarVariable>
    <ScalarVariable name="vx" valueReference="16" causality="output"><Real/></ScalarVariable>
  </ModelVariables>
</fmiModelDescription>)XML";

    gs::Fmi2ModelDescription desc;
    std::string xml_err;
    ASSERT_TRUE(gs::Fmi2VehicleDynamicsModel::ParseModelDescriptionXml(xml, &desc, &xml_err))
        << xml_err;
    EXPECT_EQ(desc.fmi_version, "2.0");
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
    EXPECT_FALSE(fmu.IsFaulted());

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
    EXPECT_FALSE(fmu.IsFaulted());
}

TEST(Fmi2VehicleModelTest, XmlParserHardeningVersionCommentsTypeAndRequiredVars) {
    // 1. Reject non-2.0 fmiVersion
    {
        const std::string xml_v1 = R"XML(
<fmiModelDescription fmiVersion="1.0" modelName="OldFmu" guid="{old}">
  <CoSimulation modelIdentifier="old_fmu"/>
</fmiModelDescription>)XML";
        gs::Fmi2ModelDescription desc;
        std::string err;
        EXPECT_FALSE(gs::Fmi2VehicleDynamicsModel::ParseModelDescriptionXml(xml_v1, &desc, &err));
        EXPECT_NE(err.find("fmiVersion"), std::string::npos);
    }

    // 2. Reject non-Real scalar variables from name_to_vr & strip comments properly
    {
        const std::string xml = R"XML(
<fmiModelDescription fmiVersion="2.0" modelName="TypedFmu" guid="{typed}">
  <!-- <CoSimulation modelIdentifier="commented_out_evil"/> -->
  <CoSimulation modelIdentifier="real_fmu"/>
  <ModelVariables>
    <ScalarVariable name="throttle" valueReference="0" causality="input"><Real/></ScalarVariable>
    <ScalarVariable name="gear_int" valueReference="1" causality="input"><Integer/></ScalarVariable>
    <ScalarVariable name="flag_bool" valueReference="2" causality="input"><Boolean/></ScalarVariable>
    <ScalarVariable name="self_closed" valueReference="3" causality="input"/>
  </ModelVariables>
</fmiModelDescription>)XML";
        gs::Fmi2ModelDescription desc;
        std::string err;
        ASSERT_TRUE(gs::Fmi2VehicleDynamicsModel::ParseModelDescriptionXml(xml, &desc, &err)) << err;
        EXPECT_EQ(desc.model_identifier, "real_fmu");
        EXPECT_EQ(desc.name_to_vr.count("throttle"), 1u);
        EXPECT_EQ(desc.name_to_vr.count("gear_int"), 0u);
        EXPECT_EQ(desc.name_to_vr.count("flag_bool"), 0u);
        EXPECT_EQ(desc.name_to_vr.count("self_closed"), 0u);
        EXPECT_FALSE(desc.variables["gear_int"].is_real);
        EXPECT_FALSE(desc.variables["self_closed"].is_real);
    }

    // 3. Explicit diagnostic error when required variables are missing or have wrong causality
    {
        std::string lib_path = Fmi2TestLibraryPath();
        ASSERT_TRUE(fs::exists(lib_path));
        ScopedTempDir tmp("gs_fmi2_xml_req");
        ASSERT_FALSE(tmp.path.empty());
        fs::create_directories(tmp.path / "binaries" / "linux64");
        fs::copy_file(lib_path, tmp.path / "binaries" / "linux64" / "fmi2_test_vehicle.so");

        const std::string bad_xml = R"XML(<?xml version="1.0" encoding="UTF-8"?>
<fmiModelDescription fmiVersion="2.0" modelName="IncompleteFmu" guid="{inc}">
  <CoSimulation modelIdentifier="fmi2_test_vehicle"/>
  <ModelVariables>
    <ScalarVariable name="throttle" valueReference="0" causality="output"><Real/></ScalarVariable>
    <ScalarVariable name="brake" valueReference="1" causality="input"><Real/></ScalarVariable>
    <ScalarVariable name="steer_rad" valueReference="2" causality="input"><Real/></ScalarVariable>
    <ScalarVariable name="x" valueReference="10" causality="output"><Real/></ScalarVariable>
    <ScalarVariable name="y" valueReference="11" causality="output"><Real/></ScalarVariable>
    <ScalarVariable name="yaw" valueReference="13" causality="output"><Real/></ScalarVariable>
  </ModelVariables>
</fmiModelDescription>)XML";
        std::ofstream(tmp.path / "modelDescription.xml") << bad_xml;

        gs::Fmi2VehicleConfig cfg;
        cfg.fmu_or_so_path = tmp.path.string();
        gs::Fmi2VehicleDynamicsModel fmu(gs::EntityId{101, 1}, cfg);
        std::string err;
        EXPECT_FALSE(fmu.Initialize(&err));
        EXPECT_NE(err.find("throttle"), std::string::npos) << err;
        EXPECT_NE(err.find("vx"), std::string::npos) << err;
    }
}

TEST(Fmi2VehicleModelTest, ZipSlipSymlinkAndTempDirCleanupOnFailedInit) {
    ScopedTempDir tmp("gs_fmi2_zipslip");
    ASSERT_FALSE(tmp.path.empty());

    // 1. Zip Slip rejection: "../evil.so" inside .fmu
    {
        const fs::path zip_slip_fmu = tmp.path / "zip_slip.fmu";
        ASSERT_TRUE(WriteStoredZip(
            zip_slip_fmu,
            {
                {"modelDescription.xml", MakeValidVehicleModelDescriptionXml("fmi2_test_vehicle")},
                {"../evil.so", "malicious_payload"},
            }));

        const auto before_dirs = SnapshotGsFmuTempDirs();
        gs::Fmi2VehicleConfig cfg;
        cfg.fmu_or_so_path = zip_slip_fmu.string();
        gs::Fmi2VehicleDynamicsModel fmu(gs::EntityId{102, 1}, cfg);
        std::string err;
        EXPECT_FALSE(fmu.Initialize(&err));
        EXPECT_FALSE(fmu.IsInitialized());
        EXPECT_NE(err.find("Zip Slip"), std::string::npos) << err;
        // Temp directory MUST be cleaned up immediately on failed Initialize(), before dtor!
        EXPECT_EQ(SnapshotGsFmuTempDirs(), before_dirs);
        EXPECT_FALSE(fs::exists(fs::temp_directory_path() / "evil.so"));
    }

    // 2. Symlink entry rejection inside .fmu
    {
        const fs::path symlink_fmu = tmp.path / "symlink_attack.fmu";
        ASSERT_TRUE(WriteStoredZip(
            symlink_fmu,
            {
                {"modelDescription.xml", MakeValidVehicleModelDescriptionXml("fmi2_test_vehicle")},
                {"binaries/linux64/fmi2_test_vehicle.so", "/etc/passwd", (0120777u << 16)},
            }));

        const auto before_dirs = SnapshotGsFmuTempDirs();
        gs::Fmi2VehicleConfig cfg;
        cfg.fmu_or_so_path = symlink_fmu.string();
        gs::Fmi2VehicleDynamicsModel fmu(gs::EntityId{103, 1}, cfg);
        std::string err;
        EXPECT_FALSE(fmu.Initialize(&err));
        EXPECT_NE(err.find("Symlink"), std::string::npos) << err;
        EXPECT_EQ(SnapshotGsFmuTempDirs(), before_dirs);
    }

    // 3. Temp dir cleanup when dlopen() fails on a corrupt .so inside a zipped .fmu
    {
        const fs::path bad_elf_fmu = tmp.path / "bad_elf.fmu";
        ASSERT_TRUE(WriteStoredZip(
            bad_elf_fmu,
            {
                {"modelDescription.xml", MakeValidVehicleModelDescriptionXml("fmi2_test_vehicle")},
                {"binaries/linux64/fmi2_test_vehicle.so", "NOT_A_VALID_ELF_SHARED_OBJECT"},
            }));

        const auto before_dirs = SnapshotGsFmuTempDirs();
        gs::Fmi2VehicleConfig cfg;
        cfg.fmu_or_so_path = bad_elf_fmu.string();
        gs::Fmi2VehicleDynamicsModel fmu(gs::EntityId{104, 1}, cfg);
        std::string err;
        EXPECT_FALSE(fmu.Initialize(&err));
        EXPECT_NE(err.find("dlopen"), std::string::npos) << err;
        // Verify /tmp/gs_fmu_* was removed while fmu is still alive!
        EXPECT_EQ(SnapshotGsFmuTempDirs(), before_dirs);
    }
}

TEST(Fmi2VehicleModelTest, ModelIdentifierPathTraversalAndSymlinkContainmentRejected) {
    ScopedTempDir tmp("gs_fmi2_traversal");
    ASSERT_FALSE(tmp.path.empty());

    // 1. Path traversal in modelIdentifier ("../../etc/passwd") in unpacked FMU
    {
        const fs::path unpacked = tmp.path / "unpacked_traversal";
        fs::create_directories(unpacked / "binaries" / "linux64");
        std::ofstream(unpacked / "modelDescription.xml")
            << MakeValidVehicleModelDescriptionXml("../../etc/passwd");

        gs::Fmi2VehicleConfig cfg;
        cfg.fmu_or_so_path = unpacked.string();
        gs::Fmi2VehicleDynamicsModel fmu(gs::EntityId{105, 1}, cfg);
        std::string err;
        EXPECT_FALSE(fmu.Initialize(&err));
        EXPECT_NE(err.find("modelIdentifier"), std::string::npos) << err;
    }

    // 2. Path traversal in modelIdentifier inside zipped FMU cleans up temp dir too
    {
        const fs::path zip_fmu = tmp.path / "traversal_model_id.fmu";
        ASSERT_TRUE(WriteStoredZip(
            zip_fmu,
            {
                {"modelDescription.xml", MakeValidVehicleModelDescriptionXml("../../etc/passwd")},
            }));

        const auto before_dirs = SnapshotGsFmuTempDirs();
        gs::Fmi2VehicleConfig cfg;
        cfg.fmu_or_so_path = zip_fmu.string();
        gs::Fmi2VehicleDynamicsModel fmu(gs::EntityId{106, 1}, cfg);
        std::string err;
        EXPECT_FALSE(fmu.Initialize(&err));
        EXPECT_NE(err.find("modelIdentifier"), std::string::npos) << err;
        EXPECT_EQ(SnapshotGsFmuTempDirs(), before_dirs);
    }

    // 3. Symlink .so inside unpacked FMU pointing outside fmu_root is rejected before dlopen()
    {
        std::string lib_path = Fmi2TestLibraryPath();
        ASSERT_TRUE(fs::exists(lib_path));
        const fs::path unpacked = tmp.path / "symlink_escape";
        fs::create_directories(unpacked / "binaries" / "linux64");
        std::ofstream(unpacked / "modelDescription.xml")
            << MakeValidVehicleModelDescriptionXml("fmi2_test_vehicle");
        fs::create_symlink(fs::canonical(lib_path),
                           unpacked / "binaries" / "linux64" / "fmi2_test_vehicle.so");

        gs::Fmi2VehicleConfig cfg;
        cfg.fmu_or_so_path = unpacked.string();
        gs::Fmi2VehicleDynamicsModel fmu(gs::EntityId{107, 1}, cfg);
        std::string err;
        EXPECT_FALSE(fmu.Initialize(&err));
        EXPECT_NE(err.find("outside FMU root"), std::string::npos) << err;
    }
}

TEST(Fmi2VehicleModelTest, ShellMetacharactersInFmuFilenameNoShellExecution) {
    std::string lib_path = Fmi2TestLibraryPath();
    ASSERT_TRUE(fs::exists(lib_path));
    const std::string so_bytes = ReadBinaryFile(lib_path);
    ASSERT_FALSE(so_bytes.empty());

    ScopedTempDir tmp("gs_fmi2_shell");
    ASSERT_FALSE(tmp.path.empty());

    const std::string pid_str = std::to_string(::getpid());
    const std::string marker1 = "gs_fmi2_cmd_inj_1_" + pid_str;
    const std::string marker2 = "gs_fmi2_cmd_inj_2_" + pid_str;
    std::error_code ec;
    fs::remove(marker1, ec);
    fs::remove(marker2, ec);

    // Filename packed with shell metacharacters ($(), backticks, semicolons, quotes, spaces)
    const fs::path tricky_fmu =
        tmp.path / ("vehicle $(touch " + marker1 + ") `touch " + marker2 + "`;'test'.fmu");
    ASSERT_TRUE(WriteStoredZip(
        tricky_fmu,
        {
            {"modelDescription.xml", MakeValidVehicleModelDescriptionXml("fmi2_test_vehicle")},
            {"binaries/linux64/fmi2_test_vehicle.so", so_bytes},
        }));

    const auto before_dirs = SnapshotGsFmuTempDirs();
    {
        gs::Fmi2VehicleConfig cfg;
        cfg.fmu_or_so_path = tricky_fmu.string();
        gs::Fmi2VehicleDynamicsModel fmu(gs::EntityId{108, 1}, cfg);
        std::string err;
        ASSERT_TRUE(fmu.Initialize(&err)) << err;
        EXPECT_TRUE(fmu.IsInitialized());

        gs::LatchedDomainValues lv;
        lv.has_longitudinal = true;
        lv.longitudinal_mode = gs::LongitudinalMode::kThrottleBrakePedal;
        lv.throttle = 0.5f;
        fmu.Step(gs::RationalTime(0, 1), gs::RationalTime::FromMilliseconds(20), lv);
        EXPECT_GT(fmu.State().speed_mps, 0.0f);
    }

    // Zero shell execution occurred AND temp dir was cleaned up on destruction
    EXPECT_FALSE(fs::exists(marker1));
    EXPECT_FALSE(fs::exists(marker2));
    EXPECT_EQ(SnapshotGsFmuTempDirs(), before_dirs);
    fs::remove(marker1, ec);
    fs::remove(marker2, ec);
}

TEST(Fmi2VehicleModelTest, PrefixedSymbolResolutionFromModelIdentifier) {
    std::string lib_path = Fmi2TestLibraryPath();
    ASSERT_TRUE(fs::exists(lib_path));

    ScopedTempDir tmp("gs_fmi2_prefixed");
    ASSERT_FALSE(tmp.path.empty());
    fs::create_directories(tmp.path / "binaries" / "linux64");
    const fs::path copied_so = tmp.path / "binaries" / "linux64" / "prefixed_test_fmu.so";
    fs::copy_file(lib_path, copied_so);
    std::ofstream(tmp.path / "modelDescription.xml")
        << MakeValidVehicleModelDescriptionXml("prefixed_test_fmu");

    TestFmuDiagnostics diag;
    ASSERT_TRUE(diag.Open(copied_so.string()));
    diag.reset_diag();

    gs::Fmi2VehicleConfig cfg;
    cfg.fmu_or_so_path = tmp.path.string();
    gs::Fmi2VehicleDynamicsModel fmu(gs::EntityId{109, 1}, cfg);
    std::string err;
    ASSERT_TRUE(fmu.Initialize(&err)) << err;
    EXPECT_GE(diag.prefixed_instantiates(), 1)
        << "Initialize() must resolve <modelIdentifier>_fmi2* symbols when exported";

    gs::LatchedDomainValues lv;
    lv.has_longitudinal = true;
    lv.longitudinal_mode = gs::LongitudinalMode::kThrottleBrakePedal;
    lv.throttle = 0.6f;
    fmu.Step(gs::RationalTime(0, 1), gs::RationalTime::FromMilliseconds(20), lv);
    EXPECT_GT(fmu.State().speed_mps, 0.0f);
}

TEST(Fmi2VehicleModelTest, Fmi2StatusHandlingDiscardErrorFatalStrictInitAndReset) {
    std::string lib_path = Fmi2TestLibraryPath();
    ASSERT_TRUE(fs::exists(lib_path));

    TestFmuDiagnostics diag;
    ASSERT_TRUE(diag.Open(lib_path));

    const gs::RationalTime dt = gs::RationalTime::FromMilliseconds(20);
    gs::LatchedDomainValues accel_lv;
    accel_lv.has_longitudinal = true;
    accel_lv.longitudinal_mode = gs::LongitudinalMode::kThrottleBrakePedal;
    accel_lv.throttle = 0.8f;

    // 1. Strict FMU rejecting output writes during init still receives road_mu separately
    {
        diag.reset_diag();
        gs::Fmi2VehicleConfig cfg;
        cfg.fmu_or_so_path = lib_path;
        cfg.instance_name = "strict_readonly_outputs";
        gs::Fmi2VehicleDynamicsModel fmu(gs::EntityId{110, 1}, cfg);
        fmu.SetRoadFriction(0.42f);
        std::string err;
        ASSERT_TRUE(fmu.Initialize(&err)) << err;
        EXPECT_NEAR(diag.last_init_road_mu(), 0.42, 1e-3);
    }

    // 2. fmi2Discard handling + Reset() via fmi2Reset recovery
    {
        diag.reset_diag();
        gs::Fmi2VehicleConfig cfg;
        cfg.fmu_or_so_path = lib_path;
        cfg.instance_name = "fault_discard_on_step2";
        gs::Fmi2VehicleDynamicsModel fmu(gs::EntityId{111, 1}, cfg);
        std::string err;
        ASSERT_TRUE(fmu.Initialize(&err)) << err;

        // Step 1 succeeds
        fmu.Step(gs::RationalTime(0, 1), dt, accel_lv);
        EXPECT_FALSE(fmu.IsFaulted());
        EXPECT_EQ(fmu.LastStatus(), fmi2OK);
        const float x_after_step1 = fmu.State().pose_enu.translation.x;

        // Step 2 returns fmi2Discard -> faulted, holds state, does not call fmi2GetReal
        gs::MotionSegment seg2 = fmu.Step(dt, dt + dt, accel_lv);
        EXPECT_TRUE(fmu.IsFaulted());
        EXPECT_EQ(fmu.LastStatus(), fmi2Discard);
        EXPECT_FALSE(fmu.LastError().empty());
        EXPECT_TRUE(seg2.is_breakpoint);
        EXPECT_FLOAT_EQ(fmu.State().pose_enu.translation.x, x_after_step1);
        EXPECT_NE(std::find(fmu.State().fault_codes.begin(),
                            fmu.State().fault_codes.end(),
                            "FMI2_DISCARD"),
                  fmu.State().fault_codes.end());

        // Reset() calls fmi2Reset and clears fault state
        ASSERT_TRUE(fmu.Reset(&err)) << err;
        EXPECT_GE(diag.reset_calls(), 1);
        EXPECT_FALSE(fmu.IsFaulted());
        EXPECT_EQ(fmu.LastStatus(), fmi2OK);
        EXPECT_TRUE(fmu.State().fault_codes.empty());
        fmu.Step(gs::RationalTime(0, 1), dt, accel_lv);
        EXPECT_FALSE(fmu.IsFaulted());
        EXPECT_GT(fmu.State().speed_mps, 0.0f);
    }

    // 3. fmi2Error handling: MUST NOT call fmi2GetReal after fmi2Error, and Reset() recovers
    {
        diag.reset_diag();
        gs::Fmi2VehicleConfig cfg;
        cfg.fmu_or_so_path = lib_path;
        cfg.instance_name = "fault_error_on_step2";
        gs::Fmi2VehicleDynamicsModel fmu(gs::EntityId{112, 1}, cfg);
        std::string err;
        ASSERT_TRUE(fmu.Initialize(&err)) << err;

        fmu.Step(gs::RationalTime(0, 1), dt, accel_lv);
        EXPECT_FALSE(fmu.IsFaulted());

        fmu.Step(dt, dt + dt, accel_lv);
        EXPECT_TRUE(fmu.IsFaulted());
        EXPECT_EQ(fmu.LastStatus(), fmi2Error);
        EXPECT_EQ(diag.get_real_after_error(), 0)
            << "fmi2GetReal must NEVER be called after fmi2DoStep returns fmi2Error";
        EXPECT_NE(std::find(fmu.State().fault_codes.begin(),
                            fmu.State().fault_codes.end(),
                            "FMI2_ERROR"),
                  fmu.State().fault_codes.end());

        // Additional steps while faulted must remain safe no-ops and never call fmi2GetReal
        fmu.Step(dt + dt, dt + dt + dt, accel_lv);
        EXPECT_EQ(diag.get_real_after_error(), 0);

        // Reset() recovers via fmi2Reset
        ASSERT_TRUE(fmu.Reset(&err)) << err;
        EXPECT_GE(diag.reset_calls(), 1);
        EXPECT_FALSE(fmu.IsFaulted());
    }

    // 4. fmi2Fatal handling: MUST NOT call fmi2GetReal, fmi2Reset, fmi2Terminate, or fmi2FreeInstance
    {
        diag.reset_diag();
        {
            gs::Fmi2VehicleConfig cfg;
            cfg.fmu_or_so_path = lib_path;
            cfg.instance_name = "fault_fatal_on_step2";
            gs::Fmi2VehicleDynamicsModel fmu(gs::EntityId{113, 1}, cfg);
            std::string err;
            ASSERT_TRUE(fmu.Initialize(&err)) << err;

            fmu.Step(gs::RationalTime(0, 1), dt, accel_lv);
            fmu.Step(dt, dt + dt, accel_lv);
            EXPECT_TRUE(fmu.IsFaulted());
            EXPECT_EQ(fmu.LastStatus(), fmi2Fatal);
            EXPECT_EQ(diag.get_real_after_error(), 0)
                << "fmi2GetReal must NEVER be called after fmi2DoStep returns fmi2Fatal";
            EXPECT_FALSE(fmu.Reset(&err));
            EXPECT_EQ(diag.reset_calls(), 0)
                << "fmi2Reset must NEVER be called on an instance after fmi2Fatal";
        }
        // After destructor (Shutdown()) runs, neither fmi2Terminate nor fmi2FreeInstance may be called
        EXPECT_EQ(diag.terminate_after_fatal(), 0)
            << "fmi2Terminate must NEVER be called after fmi2Fatal";
        EXPECT_EQ(diag.free_after_fatal(), 0)
            << "fmi2FreeInstance must NEVER be called after fmi2Fatal";
    }

    // 5. fmi2Pending handling: treated as faulted (async co-sim unsupported), no fmi2GetReal, Reset recovers
    {
        diag.reset_diag();
        gs::Fmi2VehicleConfig cfg;
        cfg.fmu_or_so_path = lib_path;
        cfg.instance_name = "fault_pending_on_step2";
        gs::Fmi2VehicleDynamicsModel fmu(gs::EntityId{114, 1}, cfg);
        std::string err;
        ASSERT_TRUE(fmu.Initialize(&err)) << err;

        fmu.Step(gs::RationalTime(0, 1), dt, accel_lv);
        EXPECT_FALSE(fmu.IsFaulted());

        gs::MotionSegment seg2 = fmu.Step(dt, dt + dt, accel_lv);
        EXPECT_TRUE(fmu.IsFaulted());
        EXPECT_EQ(fmu.LastStatus(), fmi2Pending);
        EXPECT_TRUE(seg2.is_breakpoint);
        EXPECT_EQ(diag.get_real_after_error(), 0)
            << "fmi2GetReal must NEVER be called after fmi2DoStep returns fmi2Pending";
        EXPECT_NE(std::find(fmu.State().fault_codes.begin(),
                            fmu.State().fault_codes.end(),
                            "FMI2_PENDING"),
                  fmu.State().fault_codes.end());

        ASSERT_TRUE(fmu.Reset(&err)) << err;
        EXPECT_GE(diag.reset_calls(), 1);
        EXPECT_FALSE(fmu.IsFaulted());
    }

    // 6. fmi2Terminate returning fmi2Fatal during Shutdown() must skip fmi2FreeInstance
    {
        diag.reset_diag();
        {
            gs::Fmi2VehicleConfig cfg;
            cfg.fmu_or_so_path = lib_path;
            cfg.instance_name = "fault_fatal_on_terminate";
            gs::Fmi2VehicleDynamicsModel fmu(gs::EntityId{115, 1}, cfg);
            std::string err;
            ASSERT_TRUE(fmu.Initialize(&err)) << err;
            fmu.Step(gs::RationalTime(0, 1), dt, accel_lv);
            EXPECT_FALSE(fmu.IsFaulted());
        }
        EXPECT_EQ(diag.free_after_fatal(), 0)
            << "Shutdown() must skip fmi2FreeInstance if fmi2Terminate returns fmi2Fatal";
    }
}

TEST(Fmi2VehicleModelTest, ParameterVariabilityAndOutputInitialCompliance) {
    std::string lib_path = Fmi2TestLibraryPath();
    ASSERT_TRUE(fs::exists(lib_path));

    const gs::RationalTime dt = gs::RationalTime::FromMilliseconds(20);
    gs::LatchedDomainValues accel_lv;
    accel_lv.has_longitudinal = true;
    accel_lv.longitudinal_mode = gs::LongitudinalMode::kThrottleBrakePedal;
    accel_lv.throttle = 0.7f;

    // 1. Fixed parameter road_mu (variability="fixed") set during init ONLY, never during Step()
    {
        ScopedTempDir tmp("gs_fmi2_fixed_param");
        ASSERT_FALSE(tmp.path.empty());
        fs::create_directories(tmp.path / "binaries" / "linux64");
        const fs::path copied_so = tmp.path / "binaries" / "linux64" / "fmi2_test_vehicle.so";
        fs::copy_file(lib_path, copied_so);

        const std::string fixed_xml = R"XML(<?xml version="1.0" encoding="UTF-8"?>
<fmiModelDescription fmiVersion="2.0" modelName="FixedParamFMU" guid="{fixed}">
  <CoSimulation modelIdentifier="fmi2_test_vehicle"/>
  <ModelVariables>
    <ScalarVariable name="throttle" valueReference="0" causality="input"><Real/></ScalarVariable>
    <ScalarVariable name="brake" valueReference="1" causality="input"><Real/></ScalarVariable>
    <ScalarVariable name="steer_rad" valueReference="2" causality="input"><Real/></ScalarVariable>
    <ScalarVariable name="road_mu" valueReference="3" causality="parameter" variability="fixed"><Real/></ScalarVariable>
    <ScalarVariable name="x" valueReference="10" causality="output"><Real/></ScalarVariable>
    <ScalarVariable name="y" valueReference="11" causality="output"><Real/></ScalarVariable>
    <ScalarVariable name="yaw" valueReference="13" causality="output"><Real/></ScalarVariable>
    <ScalarVariable name="vx" valueReference="16" causality="output"><Real/></ScalarVariable>
  </ModelVariables>
</fmiModelDescription>)XML";
        std::ofstream(tmp.path / "modelDescription.xml") << fixed_xml;

        TestFmuDiagnostics diag;
        ASSERT_TRUE(diag.Open(copied_so.string()));
        diag.reset_diag();

        gs::Fmi2VehicleConfig cfg;
        cfg.fmu_or_so_path = tmp.path.string();
        cfg.instance_name = "strict_readonly_outputs";
        gs::Fmi2VehicleDynamicsModel fmu(gs::EntityId{116, 1}, cfg);
        fmu.SetRoadFriction(0.55f);
        std::string err;
        ASSERT_TRUE(fmu.Initialize(&err)) << err;
        EXPECT_NEAR(diag.last_init_road_mu(), 0.55, 1e-3);

        fmu.Step(gs::RationalTime(0, 1), dt, accel_lv);
        EXPECT_FALSE(fmu.IsFaulted());
        EXPECT_EQ(diag.road_mu_set_during_step(), 0)
            << "Fixed parameter road_mu must NOT be written during Step()";
    }

    // 2. Tunable parameter road_mu (variability="tunable") IS written during Step()
    {
        ScopedTempDir tmp("gs_fmi2_tunable_param");
        ASSERT_FALSE(tmp.path.empty());
        fs::create_directories(tmp.path / "binaries" / "linux64");
        const fs::path copied_so = tmp.path / "binaries" / "linux64" / "fmi2_test_vehicle.so";
        fs::copy_file(lib_path, copied_so);

        const std::string tunable_xml = R"XML(<?xml version="1.0" encoding="UTF-8"?>
<fmiModelDescription fmiVersion="2.0" modelName="TunableParamFMU" guid="{tunable}">
  <CoSimulation modelIdentifier="fmi2_test_vehicle"/>
  <ModelVariables>
    <ScalarVariable name="throttle" valueReference="0" causality="input"><Real/></ScalarVariable>
    <ScalarVariable name="brake" valueReference="1" causality="input"><Real/></ScalarVariable>
    <ScalarVariable name="steer_rad" valueReference="2" causality="input"><Real/></ScalarVariable>
    <ScalarVariable name="road_mu" valueReference="3" causality="parameter" variability="tunable"><Real/></ScalarVariable>
    <ScalarVariable name="x" valueReference="10" causality="output" initial="exact"><Real/></ScalarVariable>
    <ScalarVariable name="y" valueReference="11" causality="output" initial="exact"><Real/></ScalarVariable>
    <ScalarVariable name="yaw" valueReference="13" causality="output" initial="exact"><Real/></ScalarVariable>
    <ScalarVariable name="vx" valueReference="16" causality="output" initial="exact"><Real/></ScalarVariable>
  </ModelVariables>
</fmiModelDescription>)XML";
        std::ofstream(tmp.path / "modelDescription.xml") << tunable_xml;

        TestFmuDiagnostics diag;
        ASSERT_TRUE(diag.Open(copied_so.string()));
        diag.reset_diag();

        gs::Fmi2VehicleConfig cfg;
        cfg.fmu_or_so_path = tmp.path.string();
        gs::Transform3f init_pose = gs::Transform3f::Identity();
        init_pose.translation = {5.0f, 2.0f, 0.0f};
        gs::Fmi2VehicleDynamicsModel fmu(gs::EntityId{117, 1}, cfg, init_pose, 4.0f);
        fmu.SetRoadFriction(0.65f);
        std::string err;
        ASSERT_TRUE(fmu.Initialize(&err)) << err;
        EXPECT_NEAR(diag.last_init_road_mu(), 0.65, 1e-3);

        fmu.Step(gs::RationalTime(0, 1), dt, accel_lv);
        EXPECT_FALSE(fmu.IsFaulted());
        EXPECT_GT(diag.road_mu_set_during_step(), 0)
            << "Tunable parameter road_mu must be written during Step()";
        // Verify initial="exact" outputs WERE seeded with initial_pose & initial_speed_mps
        EXPECT_GT(fmu.State().pose_enu.translation.x, 5.0f);
        EXPECT_GT(fmu.State().speed_mps, 4.0f);
    }
}

// ===========================================================================
// 4. Regression Tests: .tir Units/Camber, 14-DOF Low-Speed Stability, Aero,
//    Ground Callback, Strict YAML/LUT Validation & Honest Chassis Capabilities
// ===========================================================================

TEST(CalibratedVehicleDynamicsTest, TirUnitsConversionUnknownUnitRejectionCamberAndZeroSpeedFade) {
    // 1. Valid non-SI units (mm, kN, degree) must convert accurately into SI.
    const std::string non_si_tir = R"TIR(
[UNITS]
LENGTH = 'mm'
FORCE  = 'kN'
ANGLE  = 'degree'
MASS   = 'kg'
TIME   = 'second'
[DIMENSION]
UNLOADED_RADIUS = 334.0
WIDTH = 235.0
[VERTICAL]
FNOMIN = 4.5
VERTICAL_STIFFNESS = 0.225
VERTICAL_DAMPING = 0.00052
BREFF = 8.4
DREFF = 0.27
FREFF = 0.07
[LONGITUDINAL_COEFFICIENTS]
PDX1 = 1.12
PDX3 = 2.0
PVX1 = 0.05
[LATERAL_COEFFICIENTS]
PDY1 = 1.05
PDY3 = 2.5
PVY3 = 0.12
)TIR";
    gs::PacejkaTirParams tir;
    std::string err;
    ASSERT_TRUE(gs::TirTireParser::ParseString(non_si_tir, &tir, &err)) << err;
    EXPECT_NEAR(tir.unloaded_radius_m, 0.334f, 1e-4f);
    EXPECT_NEAR(tir.width_m, 0.235f, 1e-4f);
    EXPECT_NEAR(tir.fnomin_n, 4500.0f, 1.0f);
    EXPECT_NEAR(tir.vertical_stiffness_npm, 225000.0f, 50.0f);
    EXPECT_NEAR(tir.vertical_damping_nspm, 520.0f, 1.0f);

    // Per PAC2002 spec, MF coefficients (PDY3, PVY3, etc.) are dimensionless and NOT angle-scaled.
    EXPECT_NEAR(tir.pdy3, 2.5f, 1e-5f);
    EXPECT_NEAR(tir.pvy3, 0.12f, 1e-5f);

    // Effective rolling radius must deflect below unloaded radius under load.
    float re_loaded = gs::ComputeEffectiveRollingRadiusM(tir, 4500.0f);
    EXPECT_LT(re_loaded, tir.unloaded_radius_m);
    EXPECT_GT(re_loaded, 0.75f * tir.unloaded_radius_m);

    // Zero-speed fadeout: at vx = 0, SVx / SVy must fade to 0 so stationary vehicle doesn't creep.
    auto still_res = gs::EvaluatePacejkaCombined(tir, 4500.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.05f);
    EXPECT_NEAR(still_res.fx_n, 0.0f, 1e-3f);
    EXPECT_NEAR(still_res.fy_n, 0.0f, 1e-3f);

    // Camber gamma = 0.10 rad with PDY3 = 2.5 & PVY3 = 0.12 produces physically sensible cornering force.
    auto flat_lat = gs::EvaluatePacejkaCombined(tir, 4500.0f, 0.0f, -0.10f, 1.0f, 15.0f, 0.0f);
    auto cambered_lat = gs::EvaluatePacejkaCombined(tir, 4500.0f, 0.0f, -0.10f, 1.0f, 15.0f, 0.10f);
    EXPECT_GT(cambered_lat.fy_n, 2500.0f);
    EXPECT_NE(flat_lat.fy_n, cambered_lat.fy_n);

    // 2. Unknown [UNITS] must be explicitly rejected.
    const std::string bad_units_tir = R"TIR(
[UNITS]
LENGTH = 'furlongs'
FORCE  = 'newton'
)TIR";
    gs::PacejkaTirParams bad_tir;
    std::string bad_err;
    EXPECT_FALSE(gs::TirTireParser::ParseString(bad_units_tir, &bad_tir, &bad_err));
    EXPECT_FALSE(bad_err.empty());
}

TEST(CalibratedVehicleDynamicsTest, LowSpeedWheelSpinStabilityAndAeroNoDoubleCount) {
    fs::path yaml_path =
        fs::path(SourceDir()) / "examples" / "calibration" / "sedan_calibration.yaml";
    ASSERT_TRUE(fs::exists(yaml_path));

    // A. Low-speed stability (|vx| < 10 m/s at 400 Hz internal substeps): zero wheel chatter!
    std::string err;
    auto low_v = gs::CalibratedFourWheelModel::CreateFromYaml(
        gs::EntityId{201, 1}, yaml_path.string(), gs::Transform3f::Identity(), 2.0f, &err);
    ASSERT_NE(low_v, nullptr) << err;

    gs::RationalTime t(0, 1);
    const gs::RationalTime dt = gs::RationalTime::FromMilliseconds(10);
    int sign_flips = 0;
    float prev_dw = 0.0f;
    float prev_w = low_v->State().wheels[0].angular_vel_radps;
    for (int step = 0; step < 100; ++step) {  // 1.0 s coasting / gentle creep at ~2 m/s
        auto lv = MakePedalControl(0.02f, 0.0f, 0.0f, 1, gs::RationalTime(0, 1));
        low_v->Step(t, t + dt, lv);
        t = t + dt;
        float w = low_v->State().wheels[0].angular_vel_radps;
        EXPECT_TRUE(std::isfinite(w));
        EXPECT_GT(w, -1.0f);
        EXPECT_LT(w, 20.0f);
        float dw = w - prev_w;
        if (step > 5 && std::abs(dw) > 0.5f && std::abs(prev_dw) > 0.5f && (dw * prev_dw < 0.0f)) {
            ++sign_flips;
        }
        prev_dw = dw;
        prev_w = w;
    }
    EXPECT_EQ(sign_flips, 0) << "Semi-implicit wheel-spin must not exhibit low-speed bang-bang chatter";

    // B. Aero downforce must NOT be double-counted in sum(Fz):
    // Steady sum(Fz) at high speed ~ m_total * g + 0.5 * rho * A * Cl * v^2 (NOT + 2 * f_aero_down).
    auto aero_v = gs::CalibratedFourWheelModel::CreateFromYaml(
        gs::EntityId{202, 1}, yaml_path.string(), gs::Transform3f::Identity(), 30.0f, &err);
    ASSERT_NE(aero_v, nullptr) << err;
    gs::RationalTime ta(0, 1);
    for (int step = 0; step < 100; ++step) {
        auto lv = MakePedalControl(0.15f, 0.0f, 0.0f, 2, gs::RationalTime(0, 1));
        aero_v->Step(ta, ta + dt, lv);
        ta = ta + dt;
    }
    const auto& fz = aero_v->WheelVerticalLoadsN();
    const float sum_fz = fz[0] + fz[1] + fz[2] + fz[3];
    const auto& cfg = aero_v->Profile();
    const float m_total = cfg.TotalMassKg();
    const float v = aero_v->State().speed_mps;
    const float f_down = 0.5f * cfg.air_density_kgm3 * cfg.frontal_area_m2 * cfg.downforce_coeff_cl * v * v;
    const float expected_fz = m_total * 9.81f + f_down;
    EXPECT_NEAR(sum_fz, expected_fz, 120.0f)
        << "Steady sum(Fz) should match m_total*g + f_aero_down without double-counting";
}

TEST(CalibratedVehicleDynamicsTest, GroundQueryCallbackStrictYamlErrorsCommitAndCapabilities) {
    fs::path yaml_path =
        fs::path(SourceDir()) / "examples" / "calibration" / "sedan_calibration.yaml";
    ASSERT_TRUE(fs::exists(yaml_path));

    // 1. Ground contact callback shifts chassis elevation to match elevated terrain z = 5.0 m.
    std::string err;
    auto model = gs::CalibratedFourWheelModel::CreateFromYaml(
        gs::EntityId{203, 1}, yaml_path.string(),
        gs::Transform3f{{0.0f, 0.0f, 5.0f}, gs::Quatf::Identity()}, 10.0f, &err);
    ASSERT_NE(model, nullptr) << err;

    int callback_hits = 0;
    model->SetGroundQueryCallback([&](const gs::Vec3f& /*wheel_pos*/) {
        ++callback_hits;
        gs::WheelGroundContact c;
        c.hit = true;
        c.height_m = 5.0f;
        c.normal_enu = {0.0f, 0.0f, 1.0f};
        c.friction_scale = 0.85f;
        return c;
    });

    gs::RationalTime t(0, 1);
    const gs::RationalTime dt = gs::RationalTime::FromMilliseconds(20);
    auto lv = MakePedalControl(0.1f, 0.0f, 0.0f, 3, gs::RationalTime(0, 1));
    model->Step(t, t + dt, lv);
    EXPECT_GT(callback_hits, 0);
    EXPECT_NEAR(model->State().pose_enu.translation.z, 5.0f, 0.15f);

    // 2. CommitSolvedState updates authoritative pose & speed immediately.
    gs::Transform3f solved_pose;
    solved_pose.translation = {42.0f, -3.5f, 5.0f};
    solved_pose.rotation = gs::Quatf::FromEulerZYX(0.0f, 0.0f, 0.25f);
    model->CommitSolvedState(solved_pose, {8.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.1f});
    EXPECT_NEAR(model->State().pose_enu.translation.x, 42.0f, 1e-4f);
    EXPECT_NEAR(model->State().pose_enu.translation.y, -3.5f, 1e-4f);
    EXPECT_NEAR(model->BodyYawRad(), 0.25f, 1e-3f);

    // 3. Honest ChassisCapabilityManifest: 14-DOF supports slip/suspension, kinematic does NOT!
    auto cap_14dof = model->BuildChassisCapabilities(100.0);
    EXPECT_TRUE(cap_14dof.IsSupported("slip_ratio"));
    EXPECT_TRUE(cap_14dof.IsSupported("suspension_travel_m"));
    EXPECT_FALSE(cap_14dof.IsSupported("regen_torque_nm"));
    EXPECT_FALSE(cap_14dof.IsSupported("tire_pressure_pa"));

    gs::KinematicBicycleModel kin(gs::EntityId{204, 1}, gs::Transform3f::Identity(), 10.0f);
    auto cap_kin = kin.BuildChassisCapabilities(100.0);
    EXPECT_FALSE(cap_kin.IsSupported("slip_ratio"));
    EXPECT_FALSE(cap_kin.IsSupported("suspension_travel_m"));
    EXPECT_FALSE(cap_kin.IsSupported("tire_load_n"));

    gs::ChassisSensor kin_sensor(cap_kin);
    gs::ChassisSubscriptionRequest sub;
    sub.field_group_mask = gs::ChassisFieldGroup::kAll;
    auto kin_sample = kin_sensor.Sample(1, 1, t, kin.State(), nullptr, sub);
    ASSERT_EQ(kin_sample.wheels.wheels.size(), 4u);
    EXPECT_EQ(kin_sample.wheels.wheels[0].slip_ratio.availability, gs::SignalAvailability::kUnavailable);
    EXPECT_EQ(kin_sample.wheels.wheels[0].suspension_travel_m.availability,
              gs::SignalAvailability::kUnavailable);

    // 4. Strict YAML/LUT loading rejects non-monotonic LUT axes & missing .tir files.
    ScopedTempDir tmp("gs_strict_yaml_test");
    ASSERT_FALSE(tmp.path.empty());
    fs::path bad_lut_yaml = tmp.path / "bad_lut.yaml";
    std::ofstream(bad_lut_yaml) << R"YAML(
vehicle:
  name: bad_lut_car
  tir_file: nonexistent_tire.tir
luts:
  brake_pedal_to_front_torque_nm:
    x: [0.0, 0.5, 0.4, 1.0]
    y: [0.0, 1000.0, 1500.0, 3000.0]
)YAML";
    gs::VehicleCalibrationProfile bad_cfg;
    std::string lut_err;
    EXPECT_FALSE(gs::VehicleCalibrationProfile::LoadFromYaml(bad_lut_yaml.string(), &bad_cfg, &lut_err));
    EXPECT_FALSE(lut_err.empty());

    fs::path missing_tir_yaml = tmp.path / "missing_tir.yaml";
    std::ofstream(missing_tir_yaml) << R"YAML(
vehicle:
  name: missing_tir_car
  tir_file: does_not_exist_999.tir
)YAML";
    std::string tir_err;
    auto bad_model = gs::CalibratedFourWheelModel::CreateFromYaml(
        gs::EntityId{205, 1}, missing_tir_yaml.string(), gs::Transform3f::Identity(), 0.0f, &tir_err);
    EXPECT_EQ(bad_model, nullptr);
    EXPECT_FALSE(tir_err.empty());
}

