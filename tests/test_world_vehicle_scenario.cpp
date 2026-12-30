#include <gtest/gtest.h>

#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "engine/materials/material_database.hpp"
#include "simulation/control/vehicle_control.hpp"
#include "simulation/road/road_network.hpp"
#include "simulation/sampling/state_sampling_service.hpp"
#include "simulation/scenario/scenario_executor.hpp"
#include "simulation/scenario/traffic_manager.hpp"
#include "simulation/snapshot/world_snapshot.hpp"
#include "simulation/vehicle/four_wheel_dynamics.hpp"
#include "simulation/vehicle/vehicle_dynamics.hpp"
#include "simulation/weather/weather_system.hpp"
#include "simulation/world/ecs_world.hpp"

namespace gs {
namespace {

constexpr float kDegToRad = kPiF / 180.0f;

// ===========================================================================
// 1. ECS Entity & Component Store Tests
// ===========================================================================

TEST(EcsWorldTest, DeferredSlotReuseGenerationAndStage08Enforcement) {
    EcsWorld world(/*deferred_recycle_commits=*/1);

    EntitySpawnSpec spec;
    spec.transform = TransformComponent{Transform3f{{10.0f, 0.0f, 0.0f}, Quatf::Identity()}};
    spec.dynamics = DynamicsComponent{{5.0f, 0.0f, 0.0f}, {}, {}, 1500.0f, 0.0f, 0.0f, false, true};
    spec.controller = ControllerComponent{"ego_ctrl", "ecu", 1, 0, GearRequest::kDrive, false, true};
    spec.mesh = MeshComponent{2, 0, true};
    spec.collision = CollisionComponent{};
    spec.material = MaterialComponent{MaterialHandle{BuiltinMaterialId::kCarPaint, 1}};
    spec.semantic = SemanticComponent{7, "ego", "ego"};
    spec.sensor_mount = SensorMountComponent{{{"front_cam", "cam_front", Transform3f::Identity()}}};

    uint64_t req1 = world.QueueSpawn(spec);

    // Must reject commit outside Stage 08.
    auto bad_commit = world.CommitStructuralChanges(
        ExecutionPhase::k04_AuthoritativeCommit, RationalTime::FromMilliseconds(10));
    EXPECT_EQ(bad_commit.status, SimErrorCode::kInvalidState);
    EXPECT_EQ(world.AliveEntityCount(), 0u);
    EXPECT_EQ(world.PendingCommandCount(), 1u);

    // Valid Stage 08 commit.
    auto c1 = world.CommitStructuralChanges(
        ExecutionPhase::k08_StructuralChanges, RationalTime::FromMilliseconds(10));
    ASSERT_EQ(c1.status, SimErrorCode::kOk);
    ASSERT_EQ(c1.spawned.size(), 1u);
    EXPECT_EQ(c1.spawned[0].request_id, req1);
    EntityId e1 = c1.spawned[0].entity;
    EXPECT_EQ(e1.id, 1u);
    EXPECT_EQ(e1.generation, 1u);
    EXPECT_TRUE(world.IsAlive(e1));

    // Destroy and spawn in the SAME Stage 08 batch: deferred reuse must NOT reuse slot 1 immediately.
    world.QueueDestroy(e1);
    world.QueueSpawn(spec);
    auto c2 = world.CommitStructuralChanges(
        ExecutionPhase::k08_StructuralChanges, RationalTime::FromMilliseconds(20));
    ASSERT_EQ(c2.status, SimErrorCode::kOk);
    ASSERT_EQ(c2.destroyed.size(), 1u);
    EXPECT_EQ(c2.destroyed[0], e1);
    EXPECT_FALSE(world.IsAlive(e1));
    ASSERT_EQ(c2.spawned.size(), 1u);
    EntityId e2 = c2.spawned[0].entity;
    EXPECT_EQ(e2.id, 2u);
    EXPECT_EQ(e2.generation, 1u);

    // Next Stage 08 commit: slot 1 is now recycled with generation + 1 (never aliasing e1).
    world.QueueSpawn(spec);
    auto c3 = world.CommitStructuralChanges(
        ExecutionPhase::k08_StructuralChanges, RationalTime::FromMilliseconds(30));
    ASSERT_EQ(c3.spawned.size(), 1u);
    EntityId e3 = c3.spawned[0].entity;
    EXPECT_EQ(e3.id, 1u);
    EXPECT_EQ(e3.generation, 2u);
    EXPECT_NE(e3, e1);
    EXPECT_FALSE(world.IsAlive(e1));
    EXPECT_TRUE(world.IsAlive(e3));
    EXPECT_EQ(world.Transforms().Get(e1), nullptr);
    EXPECT_NE(world.Transforms().Get(e3), nullptr);
}

TEST(EcsWorldTest, QueryIntersectionsAndMeshUnloadIsolation) {
    EcsWorld world;
    EntitySpawnSpec ego_spec;
    ego_spec.transform = TransformComponent{Transform3f{{0.0f, 0.0f, 0.0f}, Quatf::Identity()}};
    ego_spec.dynamics = DynamicsComponent{{10.0f, 0.0f, 0.0f}};
    ego_spec.controller = ControllerComponent{"bicycle", "ecu", 1};
    ego_spec.mesh = MeshComponent{2, 0, true};
    ego_spec.collision = CollisionComponent{};

    world.QueueSpawn(ego_spec);
    auto rep = world.CommitStructuralChanges(
        ExecutionPhase::k08_StructuralChanges, RationalTime(0, 1));
    EntityId ego = rep.spawned[0].entity;

    EXPECT_EQ(world.QueryRenderables().size(), 1u);
    EXPECT_EQ(world.QuerySteppable().size(), 1u);
    EXPECT_EQ(world.QueryDynamicBodies().size(), 1u);
    EXPECT_EQ(world.QueryColliders().size(), 1u);

    // Unloading Mesh must remove from renderables WITHOUT affecting steppable/dynamics/physics.
    EXPECT_TRUE(world.UnloadMesh(ego));
    EXPECT_TRUE(world.QueryRenderables().empty());
    ASSERT_EQ(world.QuerySteppable().size(), 1u);
    EXPECT_EQ(world.QuerySteppable()[0], ego);
    ASSERT_EQ(world.QueryDynamicBodies().size(), 1u);
    EXPECT_FLOAT_EQ(world.Dynamics().Get(ego)->velocity.x, 10.0f);

    // Teleport via Stage 08 command buffer.
    world.QueueTeleport(ego, Transform3f{{50.0f, 3.5f, 0.0f}, Quatf::Identity()},
                        Vec3f{15.0f, 0.0f, 0.0f});
    auto tp = world.CommitStructuralChanges(
        ExecutionPhase::k08_StructuralChanges, RationalTime::FromMilliseconds(100));
    ASSERT_EQ(tp.teleported.size(), 1u);
    EXPECT_FLOAT_EQ(world.Transforms().Get(ego)->pose.translation.x, 50.0f);
    EXPECT_FLOAT_EQ(world.Dynamics().Get(ego)->velocity.x, 15.0f);
}

// ===========================================================================
// 2. Road Network & Traffic Rules (8 Modules + Builtin + OpenDRIVE .xodr)
// ===========================================================================

TEST(RoadNetworkTest, BuiltinStraightRoadAndTopology) {
    RoadNetwork net = RoadNetwork::BuildBuiltinStraightRoadV1();
    EXPECT_EQ(net.MapId(), "builtin/straight_road_v1");

    // 600 m 4-lane East-heading straight road: lane -1 center at t = -1.75 m, lane +2 at t = +5.25 m.
    RoadPose p_ref = net.Geometry().EvaluatePose(1, 100.0, 0.0);
    ASSERT_TRUE(p_ref.valid);
    EXPECT_NEAR(p_ref.position_enu.x, 100.0, 1e-6);
    EXPECT_NEAR(p_ref.position_enu.y, 0.0, 1e-6);
    EXPECT_NEAR(p_ref.yaw_rad, 0.0, 1e-6);

    RoadPose p_lane_m1 = net.Geometry().EvaluateLaneCenter(1, -1, 250.0);
    ASSERT_TRUE(p_lane_m1.valid);
    EXPECT_NEAR(p_lane_m1.position_enu.x, 250.0, 1e-6);
    EXPECT_NEAR(p_lane_m1.position_enu.y, -1.75, 1e-6);
    EXPECT_NEAR(p_lane_m1.lane_width_m, 3.5, 1e-6);

    // Geometric adjacency vs legal reachability: -1 and +1 are geometrically adjacent,
    // but have opposing travel directions -> illegal lane change!
    LaneKey lane_m1{1, 0, -1};
    LaneKey lane_m2{1, 0, -2};
    LaneKey lane_p1{1, 0, 1};
    EXPECT_TRUE(net.Topology().AreGeometricallyAdjacent(lane_m1, lane_p1));
    EXPECT_FALSE(net.Topology().CanLegallyChangeLane(lane_m1, lane_p1));
    EXPECT_TRUE(net.Topology().AreGeometricallyAdjacent(lane_m1, lane_m2));
    EXPECT_TRUE(net.Topology().CanLegallyChangeLane(lane_m1, lane_m2));
    EXPECT_TRUE(net.Topology().IsReachable(lane_m1, lane_m2));
}

TEST(RoadNetworkTest, OpenDriveParserOverpassAmbiguitySignalsAndBrokenRoute) {
    const std::string xodr = R"xml(
<?xml version="1.0" encoding="UTF-8"?>
<OpenDRIVE>
  <header revMajor="1" revMinor="6" name="test_overpass_junction"/>
  <road name="lower_eastbound" length="200.0" id="1" junction="-1" elevationLevel="0">
    <link>
      <successor elementType="junction" elementId="100"/>
    </link>
    <planView>
      <geometry s="0.0" x="0.0" y="0.0" hdg="0.0" length="200.0"><line/></geometry>
    </planView>
    <elevationProfile>
      <elevation s="0.0" a="0.0" b="0.0" c="0.0" d="0.0"/>
    </elevationProfile>
    <lanes>
      <laneSection s="0.0">
        <right>
          <lane id="-1" type="driving">
            <width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/>
            <speed max="60" unit="km/h"/>
          </lane>
        </right>
      </laneSection>
    </lanes>
    <signals>
      <signal id="sig_straight" name="group_ew" s="195.0" t="-2.0" orientation="+">
        <validity fromLane="-1" toLane="-1"/>
      </signal>
    </signals>
  </road>
  <road name="upper_overpass" length="200.0" id="2" junction="-1" elevationLevel="1">
    <planView>
      <geometry s="0.0" x="0.0" y="0.0" hdg="0.0" length="200.0"><line/></geometry>
    </planView>
    <elevationProfile>
      <elevation s="0.0" a="6.0" b="0.0" c="0.0" d="0.0"/>
    </elevationProfile>
    <lanes>
      <laneSection s="0.0">
        <right>
          <lane id="-1" type="driving">
            <width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/>
          </lane>
        </right>
      </laneSection>
    </lanes>
  </road>
  <road name="arc_connector" length="31.4159265" id="10" junction="100" elevationLevel="0">
    <link>
      <predecessor elementType="road" elementId="1" contactPoint="end"/>
      <successor elementType="road" elementId="3" contactPoint="start"/>
    </link>
    <planView>
      <geometry s="0.0" x="200.0" y="0.0" hdg="0.0" length="31.4159265">
        <arc curvature="0.05"/>
      </geometry>
    </planView>
    <lanes>
      <laneSection s="0.0">
        <right>
          <lane id="-1" type="driving">
            <link><predecessor id="-1"/><successor id="-1"/></link>
            <width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/>
          </lane>
        </right>
      </laneSection>
    </lanes>
  </road>
  <road name="outgoing_north" length="100.0" id="3" junction="-1" elevationLevel="0">
    <planView>
      <geometry s="0.0" x="220.0" y="20.0" hdg="1.5707963" length="100.0"><line/></geometry>
    </planView>
    <lanes>
      <laneSection s="0.0">
        <right>
          <lane id="-1" type="driving">
            <width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/>
          </lane>
        </right>
      </laneSection>
    </lanes>
  </road>
  <junction id="100" name="main_junction">
    <connection id="1" incomingRoad="1" connectingRoad="10">
      <laneLink from="-1" to="-1"/>
    </connection>
  </junction>
</OpenDRIVE>
)xml";

    RoadNetwork net;
    auto load_res = net.LoadFromOpenDriveXml(xodr, "overpass_test_v1", 2);
    ASSERT_TRUE(load_res.ok) << load_res.error;
    EXPECT_EQ(net.RoadVersion(), 2u);

    // Overpass multi-candidate query at same XY = (100, -1.75):
    // z = 6.0 -> clearly selects upper deck (road 2), NOT falsely flagged ambiguous!
    auto q_upper = net.QueryPosition({100.0f, -1.75f, 6.0f}, 0.0f, 15.0f, 10.0f);
    ASSERT_TRUE(q_upper.ok);
    EXPECT_FALSE(q_upper.ambiguous);
    ASSERT_GE(q_upper.candidates.size(), 2u);
    EXPECT_EQ(q_upper.Best()->road_id, 2);
    EXPECT_EQ(q_upper.Best()->elevation_level, 1);

    // z = 0.0 -> clearly selects lower deck (road 1), NOT falsely flagged ambiguous!
    auto q_lower = net.QueryPosition({100.0f, -1.75f, 0.0f}, 0.0f, 15.0f, 10.0f);
    ASSERT_TRUE(q_lower.ok);
    EXPECT_FALSE(q_lower.ambiguous);
    EXPECT_EQ(q_lower.Best()->road_id, 1);
    EXPECT_EQ(q_lower.Best()->elevation_level, 0);

    // z = 3.0 (midway between 0 m and 6 m decks) -> genuinely ambiguous overpass_multi_level!
    auto q_mid = net.QueryPosition({100.0f, -1.75f, 3.0f}, 0.0f, 15.0f, 10.0f);
    ASSERT_TRUE(q_mid.ok);
    EXPECT_TRUE(q_mid.ambiguous);
    EXPECT_EQ(q_mid.ambiguity_reason, "overpass_multi_level");

    // Version mismatch rejection.
    auto q_bad_ver = net.QueryPosition({100.0f, -1.75f, 0.0f}, 0.0f, 15.0f, 10.0f, 99);
    EXPECT_FALSE(q_bad_ver.ok);
    EXPECT_EQ(q_bad_ver.error_code, SimErrorCode::kMapVersionMismatch);

    // TrafficSignal: default cycle (Green 0..30s) vs Scenario Override at t=10s -> Red, restore at t=20s -> Green.
    auto st_default = net.Signals().Evaluate("sig_straight", RationalTime::FromSeconds(5), 2);
    EXPECT_TRUE(st_default.valid);
    EXPECT_EQ(st_default.phase, SignalPhase::kGreen);
    EXPECT_EQ(st_default.control_source, SignalControlSource::kDefaultController);

    net.MutableSignals().SetScenarioOverride("sig_straight", SignalPhase::kRed,
                                             RationalTime::FromSeconds(10), "scn_override");
    net.MutableSignals().ClearScenarioOverride("sig_straight", RationalTime::FromSeconds(20));

    auto st_ov = net.Signals().Evaluate("sig_straight", RationalTime::FromSeconds(15), 2);
    EXPECT_EQ(st_ov.phase, SignalPhase::kRed);
    EXPECT_EQ(st_ov.control_source, SignalControlSource::kScenarioOverride);

    auto st_restored = net.Signals().Evaluate("sig_straight", RationalTime::FromSeconds(22), 2);
    EXPECT_EQ(st_restored.phase, SignalPhase::kGreen);
    EXPECT_EQ(st_restored.control_source, SignalControlSource::kDefaultController);

    auto ahead = net.Signals().QueryAheadSignal(1, -1, 150.0, RationalTime::FromSeconds(15), 100.0, 2);
    ASSERT_TRUE(ahead.has_value());
    EXPECT_NEAR(ahead->distance_to_stop_line_m, 45.0, 1e-5);
    EXPECT_EQ(ahead->phase, SignalPhase::kRed);

    // TrafficRules: road 1 has 60 km/h speed limit, road 2 has unknown speed limit tag!
    auto rules_r1 = net.QueryTrafficRules({1, 0, -1}, 50.0, RationalTime::FromSeconds(5));
    EXPECT_FALSE(rules_r1.speed_limit_unknown);
    ASSERT_TRUE(rules_r1.speed_limit_mps.has_value());
    EXPECT_NEAR(*rules_r1.speed_limit_mps, 60.0 / 3.6, 1e-4);

    auto rules_r2 = net.QueryTrafficRules({2, 0, -1}, 50.0, RationalTime::FromSeconds(5));
    EXPECT_TRUE(rules_r2.speed_limit_unknown);
    EXPECT_TRUE(rules_r2.has_unknown_tags);
    EXPECT_EQ(rules_r2.speed_rule_source, "unknown");

    // RouteQuery: valid route 1 -> 10 -> 3 vs broken link 1 -> 2.
    auto route_ok = net.QueryRouteByRoads({1, 10, 3}, -1, 0.0);
    EXPECT_TRUE(route_ok.ok);
    EXPECT_FALSE(route_ok.has_broken_link);
    EXPECT_EQ(route_ok.segments.size(), 3u);

    auto route_broken = net.QueryRouteByRoads({1, 2}, -1, 0.0);
    EXPECT_FALSE(route_broken.ok);
    EXPECT_TRUE(route_broken.has_broken_link);
    ASSERT_FALSE(route_broken.broken_links.empty());
    EXPECT_EQ(route_broken.broken_links[0].expected_next_road_id, 2);

    // Arc geometry check on road 10 (curvature 0.05 => R = 20 m, length = pi*10 => 90 deg turn).
    RoadPose arc_end = net.Geometry().EvaluatePose(10, 31.4159265, 0.0);
    EXPECT_NEAR(arc_end.position_enu.x, 220.0, 1e-3);
    EXPECT_NEAR(arc_end.position_enu.y, 20.0, 1e-3);
    EXPECT_NEAR(arc_end.yaw_rad, kPiD * 0.5, 1e-3);
}

// ===========================================================================
// 3. P0-1 Ego Control Latching, Authority, Dedup, Validation & Actuators
// ===========================================================================

VehicleCommand MakeAccelCmd(RunBatchId batch, EntityId veh, const std::string& src,
                            uint32_t auth_gen, uint64_t seq, float accel,
                            RationalTime req_t, RationalTime valid_until,
                            uint64_t obs_id = 0) {
    VehicleCommand cmd;
    cmd.run_batch = batch;
    cmd.vehicle_id = veh;
    cmd.source = src;
    cmd.authority_generation = auth_gen;
    cmd.seq = seq;
    cmd.associated_observation = obs_id;
    cmd.requested_effective_time = req_t;
    cmd.valid_until = valid_until;
    cmd.field_mask = ControlDomainBit(ControlDomain::kLongitudinal);
    cmd.longitudinal_mode = LongitudinalMode::kTargetAccelMps2;
    cmd.target_accel_mps2 = accel;
    return cmd;
}

TEST(VehicleControlP01Test, CrossModeLatching47msAnd49msExpiry) {
    const RunBatchId batch = 1;
    const EntityId ego{1, 1};
    const RationalTime t_step2_start(1, 30);  // 33.333... ms
    const RationalTime t_step2_end(2, 30);    // 66.666... ms
    const RationalTime t_step3_end(3, 30);    // 100 ms
    const RationalTime t_40ms = RationalTime::FromMilliseconds(40);
    const RationalTime t_47ms = RationalTime::FromMilliseconds(47);
    const RationalTime t_49ms = RationalTime::FromMilliseconds(49);
    const RationalTime t_50ms = RationalTime::FromMilliseconds(50);
    const RationalTime t_60ms = RationalTime::FromMilliseconds(60);
    const RationalTime t_70ms = RationalTime::FromMilliseconds(70);
    const RationalTime t_200ms = RationalTime::FromMilliseconds(200);
    const int64_t t_47ms_ns = 47'000'000LL;
    const int64_t t_50ms_ns = 50'000'000LL;

    // --- Case A: Synchronous Normal Mode -> Step 2 frozen; 47 ms cmd latches at 70 ms! ---
    {
        VehicleControlManager mgr(batch, ego);
        uint32_t gen = mgr.GrantAllDomains("ecu", RationalTime(0, 1));
        mgr.BeginSynchronousStep(t_step2_start, t_step2_end);

        // Command arrives at 47 ms (after Step 2 froze!).
        auto cmd = MakeAccelCmd(batch, ego, "ecu", gen, 10, 2.5f, t_47ms, t_200ms);
        auto sub = mgr.SubmitCommand(cmd, t_40ms, t_47ms_ns);
        ASSERT_TRUE(sub.accepted_to_queue);

        // 50 ms & 60 ms boundaries inside Step 2 must NOT latch this normal command.
        mgr.Stage01_FilterCandidates(t_50ms, SteppingMode::kSynchronous);
        auto l50 = mgr.Stage07_Latch(t_50ms);
        EXPECT_TRUE(l50.latched_audit_ids.empty());
        EXPECT_FALSE(mgr.Latched().has_longitudinal);

        mgr.Stage01_FilterCandidates(t_60ms, SteppingMode::kSynchronous);
        auto l60 = mgr.Stage07_Latch(t_60ms);
        EXPECT_TRUE(l60.latched_audit_ids.empty());

        // Step 3 begins -> freezes queue including seq=10 -> latches at 70 ms!
        mgr.BeginSynchronousStep(t_step2_end, t_step3_end);
        mgr.Stage01_FilterCandidates(t_70ms, SteppingMode::kSynchronous);
        auto l70 = mgr.Stage07_Latch(t_70ms);
        ASSERT_EQ(l70.latched_audit_ids.size(), 1u);
        EXPECT_FLOAT_EQ(mgr.Latched().target_accel_mps2, 2.5f);
        const auto* rec = mgr.FindAuditRecord(sub.audit_id);
        ASSERT_NE(rec, nullptr);
        ASSERT_TRUE(rec->actual_latch_time.has_value());
        EXPECT_EQ(*rec->actual_latch_time, t_70ms);
    }

    // --- Case B: Synchronous Pre-registered Intra-Step Feedback -> latches at 50 ms! ---
    {
        VehicleControlManager mgr(batch, ego);
        uint32_t gen = mgr.GrantAllDomains("ecu", RationalTime(0, 1));
        mgr.RegisterIntraStepFeedback(IntraStepFeedbackSpec{
            "ecu", t_50ms, ControlDomainBit(ControlDomain::kLongitudinal), 777, t_50ms_ns});
        mgr.BeginSynchronousStep(t_step2_start, t_step2_end);

        auto cmd = MakeAccelCmd(batch, ego, "ecu", gen, 11, 3.0f, t_47ms, t_200ms, 777);
        auto sub = mgr.SubmitCommand(cmd, t_40ms, t_47ms_ns);
        ASSERT_TRUE(sub.accepted_to_queue);

        mgr.Stage01_FilterCandidates(t_50ms, SteppingMode::kSynchronous);
        auto l50 = mgr.Stage07_Latch(t_50ms);
        ASSERT_EQ(l50.latched_audit_ids.size(), 1u);
        EXPECT_FLOAT_EQ(mgr.Latched().target_accel_mps2, 3.0f);
        EXPECT_EQ(*mgr.FindAuditRecord(sub.audit_id)->actual_latch_time, t_50ms);
    }

    // --- Case C: Real-time Mode (47 ms <= 50 ms cutoff) -> latches at 50 ms! ---
    {
        VirtualWallClock clock(t_47ms_ns);
        VehicleControlManager mgr(batch, ego, {}, &clock);
        uint32_t gen = mgr.GrantAllDomains("ecu", RationalTime(0, 1));

        auto cmd = MakeAccelCmd(batch, ego, "ecu", gen, 12, 1.8f, t_47ms, t_200ms);
        auto sub = mgr.SubmitCommand(cmd, t_40ms);
        ASSERT_TRUE(sub.accepted_to_queue);

        clock.SetNowNs(t_50ms_ns);
        mgr.Stage01_FilterCandidates(t_50ms, SteppingMode::kRealTime, t_50ms_ns);
        auto l50 = mgr.Stage07_Latch(t_50ms);
        ASSERT_EQ(l50.latched_audit_ids.size(), 1u);
        EXPECT_FLOAT_EQ(mgr.Latched().target_accel_mps2, 1.8f);
        EXPECT_EQ(*mgr.FindAuditRecord(sub.audit_id)->actual_latch_time, t_50ms);
    }

    // --- Case D: Fast Mode (in queue before 50 ms Stage 01) -> latches at 50 ms! ---
    {
        VehicleControlManager mgr(batch, ego);
        uint32_t gen = mgr.GrantAllDomains("ecu", RationalTime(0, 1));

        auto cmd = MakeAccelCmd(batch, ego, "ecu", gen, 13, 2.2f, t_47ms, t_200ms);
        auto sub = mgr.SubmitCommand(cmd, t_40ms, t_47ms_ns);
        ASSERT_TRUE(sub.accepted_to_queue);

        mgr.Stage01_FilterCandidates(t_50ms, SteppingMode::kFast);
        auto l50 = mgr.Stage07_Latch(t_50ms);
        ASSERT_EQ(l50.latched_audit_ids.size(), 1u);
        EXPECT_FLOAT_EQ(mgr.Latched().target_accel_mps2, 2.2f);
        EXPECT_EQ(*mgr.FindAuditRecord(sub.audit_id)->actual_latch_time, t_50ms);
    }

    // --- Case E: valid_until = 49 ms -> REJECTED across ALL modes! ---
    for (int mode_idx = 0; mode_idx < 4; ++mode_idx) {
        VehicleControlManager mgr(batch, ego);
        uint32_t gen = mgr.GrantAllDomains("ecu", RationalTime(0, 1));
        if (mode_idx == 1) {
            mgr.RegisterIntraStepFeedback(IntraStepFeedbackSpec{
                "ecu", t_50ms, ControlDomainBit(ControlDomain::kLongitudinal), 888, t_50ms_ns});
        }
        if (mode_idx == 0 || mode_idx == 1) {
            mgr.BeginSynchronousStep(t_step2_start, t_step2_end);
        }

        auto cmd = MakeAccelCmd(batch, ego, "ecu", gen, 20 + mode_idx, 2.0f, t_47ms, t_49ms,
                                mode_idx == 1 ? 888 : 0);
        auto sub = mgr.SubmitCommand(cmd, t_40ms, t_47ms_ns);
        ASSERT_TRUE(sub.accepted_to_queue);

        if (mode_idx == 0) {
            mgr.BeginSynchronousStep(t_step2_end, t_step3_end);
            mgr.Stage01_FilterCandidates(t_70ms, SteppingMode::kSynchronous);
            auto l70 = mgr.Stage07_Latch(t_70ms);
            EXPECT_TRUE(l70.latched_audit_ids.empty());
            ASSERT_EQ(l70.rejected_audit_ids.size(), 1u);
        } else if (mode_idx == 1) {
            mgr.Stage01_FilterCandidates(t_50ms, SteppingMode::kSynchronous);
            auto l50 = mgr.Stage07_Latch(t_50ms);
            EXPECT_TRUE(l50.latched_audit_ids.empty());
            ASSERT_EQ(l50.rejected_audit_ids.size(), 1u);
        } else if (mode_idx == 2) {
            mgr.Stage01_FilterCandidates(t_50ms, SteppingMode::kRealTime, t_50ms_ns);
            auto l50 = mgr.Stage07_Latch(t_50ms);
            EXPECT_TRUE(l50.latched_audit_ids.empty());
            ASSERT_EQ(l50.rejected_audit_ids.size(), 1u);
        } else {
            mgr.Stage01_FilterCandidates(t_50ms, SteppingMode::kFast);
            auto l50 = mgr.Stage07_Latch(t_50ms);
            EXPECT_TRUE(l50.latched_audit_ids.empty());
            ASSERT_EQ(l50.rejected_audit_ids.size(), 1u);
        }

        const auto* rec = mgr.FindAuditRecord(sub.audit_id);
        ASSERT_NE(rec, nullptr);
        EXPECT_EQ(rec->status, CommandStatus::kRejected);
        EXPECT_EQ(rec->reject_reason, CommandRejectReason::kExpiredBeforeLatch);
        EXPECT_FALSE(rec->actual_latch_time.has_value());
    }
}

TEST(VehicleControlTest, AtomicValidationDedupHandoverOverrideAndLinkLoss) {
    const RunBatchId batch = 1;
    const EntityId ego{1, 1};
    VehicleControlCapabilities caps;
    caps.link_loss_policy = LinkLossPolicy::kFiniteHoldThenStop;
    caps.finite_hold_duration = RationalTime::FromMilliseconds(100);

    VehicleControlManager mgr(batch, ego, caps);
    uint32_t gen1 = mgr.GrantAllDomains("ecu", RationalTime(0, 1));

    // Mixed mutually exclusive longitudinal mode -> rejected atomically.
    VehicleCommand bad_mixed = MakeAccelCmd(
        batch, ego, "ecu", gen1, 1, 1.5f, RationalTime(0, 1), RationalTime::FromSeconds(1));
    bad_mixed.throttle = 0.5f;  // Illegal with kTargetAccelMps2!
    auto r_mix = mgr.SubmitCommand(bad_mixed, RationalTime(0, 1));
    EXPECT_FALSE(r_mix.accepted_to_queue);
    EXPECT_EQ(r_mix.reject_reason, CommandRejectReason::kMixedMutuallyExclusiveMode);

    // Simultaneous throttle + brake rejected by default.
    VehicleCommand bad_pedals;
    bad_pedals.run_batch = batch;
    bad_pedals.vehicle_id = ego;
    bad_pedals.source = "ecu";
    bad_pedals.authority_generation = gen1;
    bad_pedals.seq = 2;
    bad_pedals.field_mask = ControlDomainBit(ControlDomain::kLongitudinal);
    bad_pedals.longitudinal_mode = LongitudinalMode::kThrottleBrakePedal;
    bad_pedals.throttle = 0.4f;
    bad_pedals.brake = 0.4f;
    auto r_ped = mgr.SubmitCommand(bad_pedals, RationalTime(0, 1));
    EXPECT_FALSE(r_ped.accepted_to_queue);
    EXPECT_EQ(r_ped.reject_reason, CommandRejectReason::kSimultaneousPedalsRejected);

    // Valid command + duplicate (source, seq) rejected.
    auto c1 = MakeAccelCmd(batch, ego, "ecu", gen1, 10, 1.0f,
                           RationalTime::FromMilliseconds(10), RationalTime::FromMilliseconds(100));
    auto c2 = MakeAccelCmd(batch, ego, "ecu", gen1, 11, 2.0f,
                           RationalTime::FromMilliseconds(10), RationalTime::FromMilliseconds(100));
    auto s1 = mgr.SubmitCommand(c1, RationalTime(0, 1));
    ASSERT_TRUE(s1.accepted_to_queue);
    auto s_dup = mgr.SubmitCommand(c1, RationalTime(0, 1));
    EXPECT_FALSE(s_dup.accepted_to_queue);
    EXPECT_EQ(s_dup.reject_reason, CommandRejectReason::kDuplicateSeq);
    auto s2 = mgr.SubmitCommand(c2, RationalTime(0, 1));
    ASSERT_TRUE(s2.accepted_to_queue);

    // Override ordering: c2 (seq 11) overrides c1 (seq 10); c1 marked kSuperseded!
    mgr.Stage01_FilterCandidates(RationalTime::FromMilliseconds(20), SteppingMode::kFast);
    auto l20 = mgr.Stage07_Latch(RationalTime::FromMilliseconds(20));
    EXPECT_FLOAT_EQ(mgr.Latched().target_accel_mps2, 2.0f);
    EXPECT_EQ(mgr.FindAuditRecord(s1.audit_id)->status, CommandStatus::kSuperseded);
    EXPECT_EQ(mgr.FindAuditRecord(s2.audit_id)->status, CommandStatus::kLatched);

    // Authority handover in Stage 06 invalidates gen1 command already in Stage 01 candidate set!
    auto c_old = MakeAccelCmd(batch, ego, "ecu", gen1, 12, 3.5f,
                              RationalTime::FromMilliseconds(30), RationalTime::FromMilliseconds(100));
    auto s_old = mgr.SubmitCommand(c_old, RationalTime::FromMilliseconds(20));
    ASSERT_TRUE(s_old.accepted_to_queue);

    mgr.Stage01_FilterCandidates(RationalTime::FromMilliseconds(30), SteppingMode::kFast);
    uint32_t gen2 = mgr.Stage06_HandoverAuthority(
        ControlDomain::kLongitudinal, "scenario_override", RationalTime::FromMilliseconds(30));
    EXPECT_GT(gen2, gen1);
    auto l30 = mgr.Stage07_Latch(RationalTime::FromMilliseconds(30));
    EXPECT_TRUE(l30.latched_audit_ids.empty());
    EXPECT_EQ(mgr.FindAuditRecord(s_old.audit_id)->reject_reason,
              CommandRejectReason::kStaleAuthorityGeneration);

    // Link loss + mandatory re-authorization on reconnect.
    mgr.NotifyLinkDisconnected("scenario_override", RationalTime::FromMilliseconds(50));
    auto c_unauth = MakeAccelCmd(batch, ego, "scenario_override", gen2, 1, 1.0f,
                                 RationalTime::FromMilliseconds(60), RationalTime::FromMilliseconds(200));
    auto r_unauth = mgr.SubmitCommand(c_unauth, RationalTime::FromMilliseconds(55));
    EXPECT_FALSE(r_unauth.accepted_to_queue);
    EXPECT_EQ(r_unauth.reject_reason, CommandRejectReason::kLinkLossReauthRequired);

    // After finite hold expires, safe stop activates.
    mgr.EvaluateLinkLoss(RationalTime::FromMilliseconds(160));
    EXPECT_TRUE(mgr.Latched().link_loss_stop_active);

    // Explicit re-authorization bumps generation and clears link-loss lock.
    uint32_t gen3 = mgr.ReauthorizeSource(
        "ecu", ControlDomainBit(ControlDomain::kLongitudinal), RationalTime::FromMilliseconds(170));
    EXPECT_GT(gen3, gen2);
    EXPECT_FALSE(mgr.Latched().link_loss_stop_active);
}

// ===========================================================================
// 4. Actuators, Vehicle Models & Unified ChassisSensor (7 Groups, Capability)
// ===========================================================================

TEST(VehicleDynamicsAndChassisTest, ConstantVelocityExactAnalyticSegment) {
    EntityId ego{1, 1};
    ConstantVelocityVehicleModel model(ego, Transform3f::Identity(), 10.0f);
    EXPECT_TRUE(model.ProvidesAnalyticSegments());
    MotionSegment seg = model.Step(RationalTime(0, 1), RationalTime(1, 30), {});
    EXPECT_TRUE(seg.has_analytic_eval);
    EXPECT_NEAR(seg.pose_end.translation.x, 1.0f / 3.0f, 1e-6f);
    EXPECT_NEAR(seg.pose_end.translation.y, 0.0f, 1e-6f);
}

TEST(VehicleDynamicsAndChassisTest, ActuatorDelayRateLimitBypassAndBicycleInterlocks) {
    // 1. Actuator pure delay + rate limit + 1st-order response vs external bypass.
    ActuatorConfig acfg;
    acfg.pure_delay_s = 0.020;       // 20 ms pure delay
    acfg.deadband = 0.01f;
    acfg.min_value = -0.5f;
    acfg.max_value = 0.5f;
    acfg.max_rate_per_s = 2.0f;      // 0.02 rad per 10 ms step
    acfg.time_constant_s = 0.0;
    acfg.settled_tolerance = 1e-3f;

    ActuatorChannel act(acfg);
    act.SetCommand(0.2f, RationalTime::FromMilliseconds(0), 1);

    // At 10 ms (still inside 20 ms pure delay): output stays 0.
    EXPECT_FLOAT_EQ(act.Advance(RationalTime::FromMilliseconds(10), 0.01), 0.0f);
    EXPECT_FALSE(act.LastFirstResponseTime().has_value());

    // At 20 ms: delayed command matures, moves by max_rate * dt = 0.02 rad.
    float out20 = act.Advance(RationalTime::FromMilliseconds(20), 0.01);
    EXPECT_NEAR(out20, 0.02f, 1e-5f);
    ASSERT_TRUE(act.LastFirstResponseTime().has_value());
    EXPECT_EQ(*act.LastFirstResponseTime(), RationalTime::FromMilliseconds(20));

    // External bypass skips delay and lag completely.
    acfg.bypass_for_external_dynamics = true;
    ActuatorChannel bypass_act(acfg);
    bypass_act.SetCommand(0.3f, RationalTime::FromMilliseconds(0), 2);
    EXPECT_NEAR(bypass_act.Advance(RationalTime::FromMilliseconds(0), 0.0), 0.3f, 1e-5f);

    // 2. KinematicBicycleModel: parking brake independent of P gear, gear interlock, auto-derived lights.
    const RunBatchId batch = 1;
    const EntityId ego{1, 1};
    VehicleControlManager ctrl(batch, ego);
    uint32_t gen = ctrl.GrantAllDomains("ecu", RationalTime(0, 1));

    KinematicBicycleParams params;
    params.gear_interlock_speed_mps = 0.5f;
    KinematicBicycleModel bicycle(ego, Transform3f::Identity(), 5.0f, params);  // Moving 5 m/s in D!

    // Attempt to shift into Reverse while moving 5 m/s -> REJECTED by interlock!
    VehicleCommand cmd_rev;
    cmd_rev.run_batch = batch;
    cmd_rev.vehicle_id = ego;
    cmd_rev.source = "ecu";
    cmd_rev.authority_generation = gen;
    cmd_rev.seq = 1;
    cmd_rev.field_mask = ControlDomainBit(ControlDomain::kGear) |
                         ControlDomainBit(ControlDomain::kParkingBrake) |
                         ControlDomainBit(ControlDomain::kLighting);
    cmd_rev.gear = GearRequest::kReverse;
    cmd_rev.parking_brake_engage = true;  // Engage parking brake independently while still in D!
    cmd_rev.lighting_mask = LightingMask::kLowBeam | LightingMask::kLeftTurn;
    cmd_rev.requested_effective_time = RationalTime(0, 1);
    cmd_rev.valid_until = RationalTime::FromSeconds(1);

    auto sub_rev = ctrl.SubmitCommand(cmd_rev, RationalTime(0, 1));
    ASSERT_TRUE(sub_rev.accepted_to_queue);
    ctrl.Stage01_FilterCandidates(RationalTime::FromMilliseconds(10), SteppingMode::kFast);
    ctrl.Stage07_Latch(RationalTime::FromMilliseconds(10));

    bicycle.Step(RationalTime::FromMilliseconds(10), RationalTime::FromMilliseconds(20),
                 ctrl.Latched(), &ctrl);
    EXPECT_EQ(bicycle.State().actual_gear, GearRequest::kDrive);  // Interlock kept Drive!
    EXPECT_EQ(bicycle.State().shift_state, GearShiftState::kRejected);
    EXPECT_TRUE(bicycle.State().parking_brake_engaged);  // Independent of P gear!
    EXPECT_NE(bicycle.State().actual_lighting_mask & LightingMask::kBrakeLight, 0u);  // Auto-derived!
    EXPECT_EQ(bicycle.State().actual_lighting_mask & LightingMask::kReverseLight, 0u);
    EXPECT_NE(bicycle.State().actual_lighting_mask & LightingMask::kLowBeam, 0u);

    // Bring to full stop under parking brake, then shift to Reverse -> auto-derived reverse light turns ON!
    for (int i = 2; i < 120; ++i) {
        bicycle.Step(RationalTime::FromMilliseconds(i * 10),
                     RationalTime::FromMilliseconds((i + 1) * 10),
                     ctrl.Latched(), &ctrl);
    }
    EXPECT_TRUE(bicycle.State().is_stationary);

    VehicleCommand cmd_rev2 = cmd_rev;
    cmd_rev2.seq = 2;
    cmd_rev2.parking_brake_engage = false;
    cmd_rev2.valid_until = RationalTime::FromSeconds(5);
    ASSERT_TRUE(ctrl.SubmitCommand(cmd_rev2, RationalTime::FromMilliseconds(1200)).accepted_to_queue);
    ctrl.Stage01_FilterCandidates(RationalTime::FromMilliseconds(1210), SteppingMode::kFast);
    ctrl.Stage07_Latch(RationalTime::FromMilliseconds(1210));
    bicycle.Step(RationalTime::FromMilliseconds(1210), RationalTime::FromMilliseconds(1220),
                 ctrl.Latched(), &ctrl);
    EXPECT_EQ(bicycle.State().actual_gear, GearRequest::kReverse);
    EXPECT_FALSE(bicycle.State().parking_brake_engaged);
    EXPECT_NE(bicycle.State().actual_lighting_mask & LightingMask::kReverseLight, 0u);

    // 3. Unified ChassisSensor: capability negotiation, 7 groups, unavailable != 0, single-wheel fault, zero cameras!
    auto manifest = ChassisCapabilityManifest::DefaultPassengerCar(ego, 100.0);
    ChassisSensor chassis(manifest);

    // Missing mandatory signal rejects connection.
    ChassisSubscriptionRequest bad_sub;
    bad_sub.required_signals = {"speed_mps", "rear_axle_angle_rad"};  // rear_axle_angle_rad unsupported!
    auto neg_fail = chassis.NegotiateSubscription(bad_sub);
    EXPECT_FALSE(neg_fail.ok);
    EXPECT_EQ(neg_fail.error_code, SimErrorCode::kHardwareCapabilityMissing);

    // Unsupported optional signal succeeds and reports kUnavailable (NEVER 0.0!).
    ChassisSubscriptionRequest ok_sub;
    ok_sub.field_group_mask = ChassisFieldGroup::kAll;
    ok_sub.required_signals = {"speed_mps", "actual_gear", "parking_brake_engaged"};
    ok_sub.optional_signals = {"rear_axle_angle_rad"};
    ok_sub.mode = MeasurementMode::kIdeal;
    auto neg_ok = chassis.NegotiateSubscription(ok_sub);
    EXPECT_TRUE(neg_ok.ok);
    ASSERT_EQ(neg_ok.unavailable_optional.size(), 1u);
    EXPECT_EQ(neg_ok.unavailable_optional[0], "rear_axle_angle_rad");

    // Inject single wheel fault on wheel 0 (front-left).
    bicycle.SetWheelFault(0, true);
    ChassisSample sample_ideal = chassis.Sample(
        batch, 1, RationalTime::FromMilliseconds(1220), bicycle.State(), &ctrl, ok_sub, 12345);
    EXPECT_TRUE(sample_ideal.body_motion.included);
    EXPECT_TRUE(sample_ideal.steering.included);
    EXPECT_TRUE(sample_ideal.wheels.included);
    EXPECT_TRUE(sample_ideal.powertrain.included);
    EXPECT_TRUE(sample_ideal.braking_parking.included);
    EXPECT_TRUE(sample_ideal.lighting.included);
    EXPECT_TRUE(sample_ideal.control_diag.included);

    EXPECT_EQ(sample_ideal.steering.rear_axle_angle_rad.availability, SignalAvailability::kUnavailable);
    EXPECT_FALSE(sample_ideal.steering.rear_axle_angle_rad.value.has_value());
    EXPECT_EQ(sample_ideal.wheels.wheels[0].wheel_speed_mps.availability, SignalAvailability::kFaulted);
    EXPECT_FALSE(sample_ideal.wheels.wheels[0].wheel_speed_mps.value.has_value());
    EXPECT_TRUE(sample_ideal.wheels.wheels[1].wheel_speed_mps.IsAvailable());
    EXPECT_EQ(*sample_ideal.powertrain.actual_gear.value, GearRequest::kReverse);
    EXPECT_TRUE(*sample_ideal.lighting.reverse_light_on.value);

    // Realistic layer adds deterministic noise to continuous signals while keeping discrete gear exact.
    ok_sub.mode = MeasurementMode::kRealistic;
    ChassisSample r1 = chassis.Sample(
        batch, 2, RationalTime::FromMilliseconds(1220), bicycle.State(), &ctrl, ok_sub, 999);
    ChassisSample r2 = chassis.Sample(
        batch, 2, RationalTime::FromMilliseconds(1220), bicycle.State(), &ctrl, ok_sub, 999);
    EXPECT_FLOAT_EQ(*r1.body_motion.speed_mps.value, *r2.body_motion.speed_mps.value);
    EXPECT_EQ(*r1.powertrain.actual_gear.value, GearRequest::kReverse);
}

// ===========================================================================
// 5. State Sampling Service (Numerical Regressions, Wheel Unwrap, Breakpoints, Gen)
// ===========================================================================

TEST(StateSamplingServiceTest, NumericalRegressionsWheelAngleBreakpointAndGeneration) {
    StateSamplingService svc(/*run_batch=*/1, /*max_ring_capacity=*/64);
    EntityId ego{1, 1};
    DiscreteActorState disc;
    disc.name = "ego";
    disc.lighting_mask = LightingMask::kLowBeam;

    // Regression 1: t=30ms x=0.6, t=40ms x=0.8, v=20m/s -> t=1/30 s gives 2/3 m for Linear & Hermite!
    // Also test cumulative wheel angle 359 deg -> 361 deg -> midpoint at 35 ms = 360 deg (NOT 180)!
    // Also test opposite-hemisphere quaternion shortest-arc SLERP!
    Quatf q0 = Quatf::FromEulerZYX(0.0f, 0.0f, 0.0f);
    Quatf q1_pos = Quatf::FromEulerZYX(0.0f, 0.0f, 0.2f);
    Quatf q1_neg{-q1_pos.x, -q1_pos.y, -q1_pos.z, -q1_pos.w};  // Same orientation, negative hemisphere!

    svc.RecordPointState(ego, RationalTime::FromMilliseconds(30),
                         Transform3f{{0.6f, 0.0f, 0.0f}, q0}, {20.0f, 0.0f, 0.0f},
                         {0.0f, 0.0f, 0.0f}, {}, 0.0f, 359.0f * kDegToRad, disc);
    svc.RecordPointState(ego, RationalTime::FromMilliseconds(40),
                         Transform3f{{0.8f, 0.0f, 0.0f}, q1_neg}, {20.0f, 0.0f, 0.0f},
                         {0.0f, 0.0f, 0.0f}, {}, 0.0f, 361.0f * kDegToRad, disc);

    StateSamplePolicy pol_lin;
    pol_lin.mode = StateSamplingMode::kInterpolate;
    pol_lin.position_interp = PositionInterpMethod::kLinear;
    auto s_lin = svc.SampleAt(ego, RationalTime(1, 30), pol_lin);
    ASSERT_TRUE(s_lin.IsAvailable());
    EXPECT_EQ(s_lin.eval_method, SampleEvalMethod::kLinearInterp);
    EXPECT_NEAR(s_lin.pose.translation.x, 2.0f / 3.0f, 1e-6f);

    StateSamplePolicy pol_herm = pol_lin;
    pol_herm.position_interp = PositionInterpMethod::kHermite;
    auto s_herm = svc.SampleAt(ego, RationalTime(1, 30), pol_herm);
    ASSERT_TRUE(s_herm.IsAvailable());
    EXPECT_EQ(s_herm.eval_method, SampleEvalMethod::kHermiteInterp);
    EXPECT_NEAR(s_herm.pose.translation.x, 2.0f / 3.0f, 1e-6f);

    // Midpoint at 35 ms: wheel angle = 360 deg (not 180 deg) and quaternion yaw = 0.1 rad (shortest arc).
    auto s_mid = svc.SampleAt(ego, RationalTime::FromMilliseconds(35), pol_herm);
    ASSERT_TRUE(s_mid.IsAvailable());
    EXPECT_NEAR(s_mid.cumulative_wheel_angle_rad / kDegToRad, 360.0f, 1e-4f);
    Vec3f fwd_mid = s_mid.pose.TransformDirection({1.0f, 0.0f, 0.0f});
    EXPECT_NEAR(std::atan2(fwd_mid.y, fwd_mid.x), 0.1f, 1e-4f);

    // WaitingForFutureState when t > 40 ms in kInterpolate mode (never advances dynamics!).
    auto s_wait = svc.SampleAt(ego, RationalTime::FromMilliseconds(45), pol_herm);
    EXPECT_EQ(s_wait.status, SampleStatus::kWaitingForFutureState);

    // Regression 2: 10 m/s^2 accel, const-vel extrapolation over 6.667 ms (1/150 s) => ~0.222 mm error!
    EntityId accel_car{2, 1};
    svc.RecordPointState(accel_car, RationalTime::FromMilliseconds(60),
                         Transform3f{{0.0f, 0.0f, 0.0f}, Quatf::Identity()},
                         {10.0f, 0.0f, 0.0f}, {10.0f, 0.0f, 0.0f}, {}, 0.0f, 0.0f, disc);

    RationalTime t_query(2, 30);  // 66.666... ms -> dt = 6.666... ms = 1/150 s
    StateSamplePolicy pol_cv;
    pol_cv.mode = StateSamplingMode::kExtrapolate;
    pol_cv.extrapolation_model = ExtrapolationModel::kConstantVelocity;
    pol_cv.max_horizon_ms = 8.0;
    auto s_cv = svc.SampleAt(accel_car, t_query, pol_cv);
    ASSERT_TRUE(s_cv.IsAvailable());

    StateSamplePolicy pol_ca = pol_cv;
    pol_ca.extrapolation_model = ExtrapolationModel::kConstantAcceleration;
    auto s_ca = svc.SampleAt(accel_car, t_query, pol_ca);
    ASSERT_TRUE(s_ca.IsAvailable());

    double dt = 1.0 / 150.0;
    double true_x = 10.0 * dt + 0.5 * 10.0 * dt * dt;
    double cv_err_mm = std::abs(true_x - static_cast<double>(s_cv.pose.translation.x)) * 1000.0;
    EXPECT_NEAR(cv_err_mm, 0.222222, 0.005);
    EXPECT_NEAR(s_ca.pose.translation.x, static_cast<float>(true_x), 1e-6f);

    // Exceeding max_horizon_ms -> kUnavailable!
    auto s_too_far = svc.SampleAt(accel_car, RationalTime::FromMilliseconds(75), pol_cv);
    EXPECT_EQ(s_too_far.status, SampleStatus::kUnavailable);

    // Breakpoint blocks interpolation!
    EntityId bp_car{3, 1};
    svc.RecordPointState(bp_car, RationalTime::FromMilliseconds(10),
                         Transform3f{{1.0f, 0.0f, 0.0f}, Quatf::Identity()},
                         {10.0f, 0.0f, 0.0f}, {}, {}, 0.0f, 0.0f, disc);
    svc.RecordPointState(bp_car, RationalTime::FromMilliseconds(20),
                         Transform3f{{50.0f, 0.0f, 0.0f}, Quatf::Identity()},
                         {0.0f, 0.0f, 0.0f}, {}, {}, 0.0f, 0.0f, disc, BreakpointReason::kTeleport);
    auto s_bp = svc.SampleAt(bp_car, RationalTime::FromMilliseconds(15), pol_herm);
    EXPECT_EQ(s_bp.status, SampleStatus::kUnavailable);
    EXPECT_EQ(s_bp.failure_reason, "breakpoint_crossed");

    // Generation reuse isolation: {1, 2} must NEVER see {1, 1}'s history!
    EntityId ego_gen2{1, 2};
    auto s_gen_iso = svc.SampleAt(ego_gen2, RationalTime(1, 30), pol_herm);
    EXPECT_EQ(s_gen_iso.status, SampleStatus::kUnavailable);

    // Startup worst-case state age validator (30 Hz cam vs 100 Hz ego & 40 Hz NPC).
    SamplingHorizonCheckRequest chk_ego;
    chk_ego.sensor_spec = {"cam30", 30, 1, RationalTime(0, 1)};
    chk_ego.actor_spec = {"ego100", 100, 1, RationalTime(0, 1)};
    chk_ego.configured_max_horizon_ms = 8.0;
    chk_ego.calibrated_error_limit_ms = 12.0;
    auto res_ego = StateSamplingService::ValidateSamplingHorizon(chk_ego);
    EXPECT_TRUE(res_ego.ok);
    EXPECT_NEAR(res_ego.worst_state_age_ms, 20.0 / 3.0, 0.01);

    SamplingHorizonCheckRequest chk_npc_fail = chk_ego;
    chk_npc_fail.actor_spec = {"npc40", 40, 1, RationalTime(0, 1)};
    chk_npc_fail.configured_max_horizon_ms = 8.0;  // 16.667 ms > 8 ms -> rejected!
    auto res_npc_fail = StateSamplingService::ValidateSamplingHorizon(chk_npc_fail);
    EXPECT_FALSE(res_npc_fail.ok);
    EXPECT_NEAR(res_npc_fail.worst_state_age_ms, 50.0 / 3.0, 0.01);

    chk_npc_fail.configured_max_horizon_ms = 17.0;
    chk_npc_fail.calibrated_error_limit_ms = 20.0;
    EXPECT_TRUE(StateSamplingService::ValidateSamplingHorizon(chk_npc_fail).ok);
}

// ===========================================================================
// 6. Multi-Rate NPC LOD, 6 Motion Models & OpenSCENARIO Executor (120 ms Cut-in)
// ===========================================================================

TEST(ScenarioAndNpcLodTest, FMinRejectionRiskPromotionDwellDemotionAndHandoffGap) {
    NpcLodManager lod(/*f_min_hz=*/40.0);

    // Load-time rejection if any dynamic tier < f_min (40 Hz).
    NpcLodProfile bad_prof;
    bad_prof.actor_id = {10, 1};
    bad_prof.base_rate_hz = 40.0;
    bad_prof.allowed_tiers_hz = {20.0, 40.0, 100.0};  // 20 Hz < 40 Hz!
    std::string err;
    EXPECT_EQ(lod.RegisterActor(bad_prof, &err), SimErrorCode::kInvalidFrequency);

    // Register fast-approaching far NPC & nearby static parked vehicle.
    EntityId ego{1, 1};
    EntityId fast_npc{2, 1};
    EntityId parked_car{3, 1};

    NpcLodProfile fast_prof;
    fast_prof.actor_id = fast_npc;
    fast_prof.base_rate_hz = 40.0;
    fast_prof.allowed_tiers_hz = {40.0, 50.0, 100.0};
    fast_prof.ttc_promote_s = 4.0;
    fast_prof.ttc_demote_s = 6.0;
    fast_prof.distance_demote_m = 45.0;
    fast_prof.min_dwell_time = RationalTime::FromMilliseconds(500);
    ASSERT_EQ(lod.RegisterActor(fast_prof), SimErrorCode::kOk);

    NpcLodProfile parked_prof;
    parked_prof.actor_id = parked_car;
    parked_prof.is_static_parked = true;
    ASSERT_EQ(lod.RegisterActor(parked_prof), SimErrorCode::kOk);

    KinematicMotionModel npc_model(fast_npc, Transform3f{{80.0f, 0.0f, 0.0f}, Quatf::Identity()},
                                   -10.0, RationalTime::FromRateHz(40));
    std::map<EntityId, IMotionModel*> models{{fast_npc, &npc_model}};

    // At t = 100 ms: ego at x=0 v=+20, fast_npc at x=80 v=-10 => closing = 30 m/s, TTC = 2.67 s <= 4 s -> promote to 100 Hz!
    // Parked car at x=10 v=0 remains static (0 Hz).
    std::map<EntityId, ActorKinematicSummary> snap1{
        {ego, {ego, {0, 0, 0}, {20, 0, 0}, false, RationalTime::FromMilliseconds(100)}},
        {fast_npc, {fast_npc, {80, 0, 0}, {-10, 0, 0}, false, RationalTime::FromMilliseconds(100)}},
        {parked_car, {parked_car, {10, 4, 0}, {0, 0, 0}, true, RationalTime(0, 1)}},
    };
    auto tr1 = lod.EvaluateRiskAndUpdate(RationalTime::FromMilliseconds(100), ego, snap1, &models);
    ASSERT_EQ(tr1.size(), 1u);
    EXPECT_EQ(tr1[0].actor_id, fast_npc);
    EXPECT_DOUBLE_EQ(tr1[0].to_hz, 100.0);
    EXPECT_DOUBLE_EQ(lod.CurrentRateHz(parked_car), 0.0);
    // Handoff gap guaranteed <= 25 ms (1/40 s).
    EXPECT_LE((tr1[0].guaranteed_next_update - RationalTime::FromMilliseconds(100)).ToSecondsDouble(),
              0.025 + 1e-9);

    // At t = 300 ms (only 200 ms elapsed < 500 ms min dwell): even though risk is gone, MUST NOT demote yet!
    std::map<EntityId, ActorKinematicSummary> snap_safe{
        {ego, {ego, {0, 0, 0}, {10, 0, 0}, false, RationalTime::FromMilliseconds(300)}},
        {fast_npc, {fast_npc, {100, 0, 0}, {15, 0, 0}, false, RationalTime::FromMilliseconds(300)}},
    };
    auto tr2 = lod.EvaluateRiskAndUpdate(RationalTime::FromMilliseconds(300), ego, snap_safe, &models);
    EXPECT_TRUE(tr2.empty());
    EXPECT_DOUBLE_EQ(lod.CurrentRateHz(fast_npc), 100.0);

    // At t = 700 ms (600 ms >= 500 ms min dwell): now demotes cleanly back to 40 Hz!
    snap_safe[fast_npc].last_commit_time = RationalTime::FromMilliseconds(700);
    auto tr3 = lod.EvaluateRiskAndUpdate(RationalTime::FromMilliseconds(700), ego, snap_safe, &models);
    ASSERT_EQ(tr3.size(), 1u);
    EXPECT_DOUBLE_EQ(tr3[0].to_hz, 40.0);

    // Missing update gap check (> 25 ms triggers alert).
    auto alert = lod.CheckCommitGap(fast_npc, RationalTime::FromMilliseconds(700),
                                    RationalTime::FromMilliseconds(740));
    ASSERT_TRUE(alert.has_value());
    EXPECT_NEAR(alert->actual_gap_ms, 40.0, 1e-6);
}

TEST(ScenarioAndNpcLodTest, CutInThreeStrategiesAt120msAndOpenScenarioTriggers) {
    // All 3 Cut-in strategies when scenario detects trigger at 120 ms for a 40 Hz NPC (grid 100, 125 ms):
    const RationalTime t_100 = RationalTime::FromMilliseconds(100);
    const RationalTime t_120 = RationalTime::FromMilliseconds(120);
    const RationalTime t_125 = RationalTime::FromMilliseconds(125);

    ScenarioAction cut_in;
    cut_in.action_id = "npc_cut_in";
    cut_in.type = ScenarioActionType::kLaneChangeAction;
    cut_in.target_lateral_offset_m = -3.5;
    cut_in.duration_s = 1.0;
    cut_in.max_allowed_quantization_lag_ms = 3.0;  // 5 ms lag exceeds 3 ms tolerance!

    // Strategy 1: Analytic Trajectory / Parametric model -> exact activation at 120 ms (0 ms lag).
    ParametricMotionModel param_npc(EntityId{10, 1}, Transform3f{{0, 3.5f, 0}, Quatf::Identity()},
                                    15.0, RationalTime::FromRateHz(40));
    for (int i = 1; i <= 4; ++i) param_npc.AdvanceTo(RationalTime::FromMilliseconds(i * 25));
    auto res1 = param_npc.ApplyAction(cut_in, t_120);
    EXPECT_TRUE(res1.accepted);
    EXPECT_EQ(res1.strategy_used, ActionActivationStrategy::kAnalyticSegment);
    EXPECT_EQ(res1.effective_time, t_120);
    EXPECT_DOUBLE_EQ(res1.quantization_lag_ms, 0.0);

    // Strategy 2: Split-step Kinematic model -> splits ONLY target NPC to 120 ms, preserves 125 ms grid!
    KinematicMotionModel kin_npc(EntityId{11, 1}, Transform3f{{0, 3.5f, 0}, Quatf::Identity()},
                                 15.0, RationalTime::FromRateHz(40), true);
    KinematicMotionModel unrelated_npc(EntityId{12, 1}, Transform3f{{50, -3.5f, 0}, Quatf::Identity()},
                                       15.0, RationalTime::FromRateHz(40), true);
    for (int i = 1; i <= 4; ++i) {
        kin_npc.AdvanceTo(RationalTime::FromMilliseconds(i * 25));
        unrelated_npc.AdvanceTo(RationalTime::FromMilliseconds(i * 25));
    }
    EXPECT_EQ(kin_npc.LastCommitTime(), t_100);
    EXPECT_EQ(*kin_npc.NextUpdateTime(), t_125);

    auto res2 = kin_npc.ApplyAction(cut_in, t_120);
    EXPECT_TRUE(res2.accepted);
    EXPECT_EQ(res2.strategy_used, ActionActivationStrategy::kSplitStep);
    EXPECT_EQ(res2.effective_time, t_120);
    EXPECT_EQ(kin_npc.LastCommitTime(), t_120);
    EXPECT_EQ(kin_npc.SplitStepCount(), 1u);
    EXPECT_EQ(*kin_npc.NextUpdateTime(), t_125);        // Next regular grid point preserved!
    EXPECT_EQ(unrelated_npc.SplitStepCount(), 0u);      // Unrelated NPC untouched!
    EXPECT_EQ(unrelated_npc.LastCommitTime(), t_100);

    // Strategy 3: Fixed-step External model -> latches at 125 ms, logs 5 ms quantization lag & tolerance violation!
    ExternalMotionModel ext_npc(EntityId{13, 1}, Transform3f{{0, 3.5f, 0}, Quatf::Identity()},
                                {15.0f, 0.0f, 0.0f}, RationalTime::FromRateHz(40));
    for (int i = 1; i <= 4; ++i) ext_npc.AdvanceTo(RationalTime::FromMilliseconds(i * 25));
    auto res3 = ext_npc.ApplyAction(cut_in, t_120);
    EXPECT_TRUE(res3.accepted);
    EXPECT_EQ(res3.strategy_used, ActionActivationStrategy::kFixedStepQuantized);
    EXPECT_EQ(res3.requested_time, t_120);
    EXPECT_EQ(res3.effective_time, t_125);
    EXPECT_NEAR(res3.quantization_lag_ms, 5.0, 1e-6);
    EXPECT_TRUE(res3.exceeds_tolerance);

    // OpenSCENARIO Trigger test: AND within group, OR across groups, edge+delay, NO lost history on short-circuit!
    ScenarioExecutor exec;
    ScenarioTrigger trig;
    trig.name = "delayed_rising_trigger";

    ConditionGroup grp_and;
    ScenarioCondition c_time;
    c_time.name = "time_ge_100ms";
    c_time.kind = ConditionKind::kSimulationTime;
    c_time.rule = ComparisonRule::kGreaterOrEqual;
    c_time.threshold = 0.100;
    c_time.edge = ConditionEdge::kNone;

    ScenarioCondition c_sb;
    c_sb.name = "sb_rising_with_50ms_delay";
    c_sb.kind = ConditionKind::kStoryboardElementState;
    c_sb.storyboard_element_name = "act1";
    c_sb.expected_state = StoryboardElementState::kRunning;
    c_sb.edge = ConditionEdge::kRising;
    c_sb.delay = RationalTime::FromMilliseconds(50);

    grp_and.conditions = {c_time, c_sb};
    trig.groups = {grp_and};
    exec.AddTrigger(trig);

    std::map<EntityId, IMotionModel*> empty_models;
    // At t = 50 ms: c_time is FALSE, act1 is Standby -> c_sb MUST still update its history (first_eval=false, last=false)!
    exec.SetStoryboardElementState("act1", StoryboardElementState::kStandby);
    auto r_t50 = exec.EvaluateStage06({RationalTime::FromMilliseconds(50)}, empty_models);
    EXPECT_TRUE(r_t50.fired_triggers.empty());
    EXPECT_EQ(exec.Triggers()[0].groups[0].conditions[1].eval_count, 1u);

    // At t = 80 ms: c_time is STILL FALSE, act1 transitions to Running -> rising edge starts 50 ms delay (expires at 130 ms)!
    exec.SetStoryboardElementState("act1", StoryboardElementState::kRunning);
    auto r_t80 = exec.EvaluateStage06({RationalTime::FromMilliseconds(80)}, empty_models);
    EXPECT_TRUE(r_t80.fired_triggers.empty());

    // At t = 130 ms: c_time is TRUE and delay timer expires -> trigger FIRES!
    auto r_t130 = exec.EvaluateStage06({RationalTime::FromMilliseconds(130)}, empty_models);
    ASSERT_EQ(r_t130.fired_triggers.size(), 1u);
    EXPECT_EQ(r_t130.fired_triggers[0].trigger_name, "delayed_rising_trigger");

    // Zero-progress action cascade cycle detection (A -> B -> A at same timestamp).
    ScenarioExecutor cyc_exec;
    cyc_exec.SetStoryboardElementState("loop_el", StoryboardElementState::kStandby);

    ScenarioTrigger t_a;
    t_a.name = "to_running";
    t_a.single_shot = false;
    t_a.groups = {{"g", {ScenarioCondition{"c1", ConditionKind::kStoryboardElementState,
                                           ComparisonRule::kEqualTo, ConditionEdge::kNone,
                                           RationalTime(0, 1), 0.0, {}, {},
                                           RelativeDistanceType::kEuclidean, false,
                                           "loop_el", StoryboardElementState::kStandby}}}};
    ScenarioAction set_run;
    set_run.action_id = "set_run";
    set_run.type = ScenarioActionType::kSetStoryboardState;
    set_run.target_element_name = "loop_el";
    set_run.target_element_state = "running";
    t_a.actions = {set_run};

    ScenarioTrigger t_b;
    t_b.name = "to_standby";
    t_b.single_shot = false;
    t_b.groups = {{"g", {ScenarioCondition{"c2", ConditionKind::kStoryboardElementState,
                                           ComparisonRule::kEqualTo, ConditionEdge::kNone,
                                           RationalTime(0, 1), 0.0, {}, {},
                                           RelativeDistanceType::kEuclidean, false,
                                           "loop_el", StoryboardElementState::kRunning}}}};
    ScenarioAction set_sb;
    set_sb.action_id = "set_sb";
    set_sb.type = ScenarioActionType::kSetStoryboardState;
    set_sb.target_element_name = "loop_el";
    set_sb.target_element_state = "standby";
    t_b.actions = {set_sb};

    cyc_exec.AddTrigger(t_a);
    cyc_exec.AddTrigger(t_b);
    auto cyc_rep = cyc_exec.EvaluateStage06({RationalTime::FromMilliseconds(10)}, empty_models);
    EXPECT_TRUE(cyc_rep.zero_progress_cascade_detected);
    EXPECT_EQ(cyc_rep.status, SimErrorCode::kCausalDependency);
}

// ===========================================================================
// 7. Weather & Dynamic Surface State Isolation
// ===========================================================================

TEST(WeatherSystemTest, SurfaceStateOverridesAndMaterialTemplateIsolation) {
    WeatherSystem weather;
    weather.ApplyPreset(WeatherPreset::kClear, RationalTime(0, 1));

    SurfaceRegionOverride puddle;
    puddle.region_id = 1;
    puddle.name = "wet_zone";
    puddle.bounds = Aabb3f{{10.0f, -5.0f, -1.0f}, {30.0f, 5.0f, 2.0f}};
    puddle.priority = 10;
    puddle.state.wetness = 0.95f;
    puddle.state.water_film_thickness_mm = 2.0f;
    weather.SetRegionOverride(puddle);

    EntityId car_a{1, 1};
    EntityId car_b{2, 1};
    DynamicSurfaceState icy_override;
    icy_override.icing = true;
    icy_override.temperature_c = -5.0f;
    weather.SetEntitySurfaceOverride(car_a, icy_override);

    auto s_car_a = weather.QuerySurfaceState(car_a, {20.0f, 0.0f, 0.0f});
    EXPECT_TRUE(s_car_a.icing);

    auto s_car_b_in_puddle = weather.QuerySurfaceState(car_b, {20.0f, 0.0f, 0.0f});
    EXPECT_FALSE(s_car_b_in_puddle.icing);
    EXPECT_FLOAT_EQ(s_car_b_in_puddle.wetness, 0.95f);

    auto s_dry = weather.QuerySurfaceState(car_b, {100.0f, 0.0f, 0.0f});
    EXPECT_FLOAT_EQ(s_dry.wetness, 0.0f);

    // Verify MaterialDatabase shared template is NEVER mutated by evaluating with wet DynamicSurfaceState.
    MaterialDatabase mat_db(/*register_builtins=*/true);
    MaterialHandle asphalt{BuiltinMaterialId::kAsphalt, 1};
    MaterialQuery q;
    q.domain = MaterialDomain::kContact;

    auto eval_dry_before = mat_db.Evaluate(asphalt, s_dry, q);
    auto eval_wet = mat_db.Evaluate(asphalt, s_car_b_in_puddle, q);
    auto eval_dry_after = mat_db.Evaluate(asphalt, s_dry, q);
    ASSERT_TRUE(eval_dry_before.valid && eval_wet.valid && eval_dry_after.valid);
    EXPECT_LT(eval_wet.dynamic_friction, eval_dry_before.dynamic_friction);
    EXPECT_FLOAT_EQ(eval_dry_before.dynamic_friction, eval_dry_after.dynamic_friction);
}

// ===========================================================================
// 8. Immutable World Snapshot Pool (Generation Check & CPU+GPU Reclamation)
// ===========================================================================

TEST(WorldSnapshotPoolTest, ImmutabilityGenerationChecksSharingAndGpuReclamation) {
    WorldSnapshotPool pool(/*capacity=*/2);

    WorldSnapshotData d1;
    d1.run_batch = 1;
    d1.sample_time = RationalTime::FromMilliseconds(30);
    d1.state_version = 5;
    d1.policy_version = 1;
    ActorSnapshot a1;
    a1.entity = EntityId{1, 1};
    a1.name = "ego";
    a1.pose.translation = {3.0f, 0.0f, 0.0f};
    d1.actors.push_back(a1);

    // Publish with requires_gpu_completion = true.
    auto snap1 = pool.Publish(d1, /*requires_gpu_completion=*/true);
    ASSERT_NE(snap1, nullptr);
    const IWorldSnapshotView* view = snap1.get();
    EXPECT_EQ(view->RunBatch(), 1u);
    EXPECT_EQ(view->SampleTime(), RationalTime::FromMilliseconds(30));
    ASSERT_TRUE(view->FindActor(EntityId{1, 1}).has_value());
    EXPECT_FLOAT_EQ(view->FindActor(EntityId{1, 1})->pose.translation.x, 3.0f);

    uint64_t id1 = snap1->SnapshotId();
    uint32_t slot1 = snap1->SlotIndex();
    uint32_t gen1 = snap1->SlotGeneration();

    // Shared snapshot lookup hits same immutable snapshot.
    auto snap1_shared = pool.FindShared(1, RationalTime::FromMilliseconds(30), 5, 1);
    ASSERT_NE(snap1_shared, nullptr);
    EXPECT_EQ(snap1_shared->SnapshotId(), id1);

    // Generation check on Acquire: wrong generation returns nullptr.
    EXPECT_EQ(pool.Acquire(id1, gen1 + 1), nullptr);
    auto snap1_acq = pool.Acquire(id1, gen1);
    ASSERT_NE(snap1_acq, nullptr);

    // Release all CPU references: slot MUST NOT be reclaimed yet because GPU is still in flight!
    snap1.reset();
    snap1_shared.reset();
    snap1_acq.reset();
    EXPECT_FALSE(pool.IsSlotReclaimed(slot1, gen1));
    EXPECT_EQ(pool.Stats().awaiting_gpu_slots, 1u);

    // Fill slot 2, then verify 3rd publish reports pool exhaustion (never overwrites in-use slot!).
    auto snap2 = pool.Publish(d1, false);
    ASSERT_NE(snap2, nullptr);
    SimErrorCode err = SimErrorCode::kOk;
    auto snap_fail = pool.Publish(d1, false, &err);
    EXPECT_EQ(snap_fail, nullptr);
    EXPECT_EQ(err, SimErrorCode::kBufferPoolExhausted);

    // Mark GPU complete for id1 -> slot 1 is immediately reclaimed!
    EXPECT_TRUE(pool.MarkGpuComplete(id1));
    EXPECT_TRUE(pool.IsSlotReclaimed(slot1, gen1));
    EXPECT_EQ(pool.Acquire(id1, gen1), nullptr);

    // Publishing again reuses slot 1 with incremented generation!
    auto snap3 = pool.Publish(d1, false);
    ASSERT_NE(snap3, nullptr);
    EXPECT_EQ(snap3->SlotIndex(), slot1);
    EXPECT_EQ(snap3->SlotGeneration(), gen1 + 1);

    // BuildAndPublish from StateSamplingService: defers when WaitingForFutureState, succeeds after commit.
    StateSamplingService sampling(/*run_batch=*/2);
    EntityId e{1, 1};
    DiscreteActorState disc;
    disc.name = "ego";
    sampling.RecordPointState(e, RationalTime::FromMilliseconds(30),
                              Transform3f{{0.6f, 0.0f, 0.0f}, Quatf::Identity()},
                              {20.0f, 0.0f, 0.0f}, {}, {}, 0.0f, 0.0f, disc);

    StateSamplePolicy interp_pol;
    interp_pol.mode = StateSamplingMode::kInterpolate;
    WorldSnapshotPool pool2(4);
    auto deferred = pool2.BuildAndPublish(
        sampling, {e}, RationalTime(1, 30), interp_pol, EnuOrigin{}, DynamicSurfaceState{});
    EXPECT_TRUE(deferred.waiting_for_future);
    EXPECT_EQ(deferred.snapshot, nullptr);

    // Commit 40 ms endpoint -> BuildAndPublish succeeds and SampleRange covers [30ms, 40ms].
    sampling.RecordPointState(e, RationalTime::FromMilliseconds(40),
                              Transform3f{{0.8f, 0.0f, 0.0f}, Quatf::Identity()},
                              {20.0f, 0.0f, 0.0f}, {}, {}, 0.0f, 0.0f, disc);
    auto built = pool2.BuildAndPublish(
        sampling, {e}, RationalTime(1, 30), interp_pol, EnuOrigin{}, DynamicSurfaceState{});
    ASSERT_EQ(built.status, SimErrorCode::kOk);
    ASSERT_NE(built.snapshot, nullptr);
    ASSERT_TRUE(built.snapshot->FindActor(e).has_value());
    EXPECT_NEAR(built.snapshot->FindActor(e)->pose.translation.x, 2.0f / 3.0f, 1e-6f);

    auto range = sampling.SampleRange(
        {e}, RationalTime::FromMilliseconds(30), RationalTime::FromMilliseconds(40), interp_pol);
    ASSERT_EQ(range.actors.size(), 1u);
    EXPECT_EQ(range.actors[0].status, SampleStatus::kAvailable);
    EXPECT_EQ(range.actors[0].segments.size(), 2u);
}

TEST(ScenarioAndNpcLodTest, SixMotionModelsMultiRateCountsAndCollisionSpeedConditions) {
    // Verify all 6 motion model kinds + exact multi-rate counts over (0, 1 s]:
    // 100 Hz ego = 100, 40 Hz NPC = 40, 50 Hz NPC = 50, Static = 0 periodic updates.
    StaticMotionModel m_static(EntityId{1, 1}, Transform3f{{5.0f, 5.0f, 0.0f}, Quatf::Identity()});
    EXPECT_EQ(m_static.Kind(), MotionModelKind::kStatic);
    EXPECT_FALSE(m_static.NextUpdateTime().has_value());

    TrajectoryMotionModel m_traj(
        EntityId{2, 1},
        {{RationalTime(0, 1), Transform3f::Identity(), {10.0f, 0.0f, 0.0f}},
         {RationalTime(1, 1), Transform3f{{10.0f, 0.0f, 0.0f}, Quatf::Identity()}, {10.0f, 0.0f, 0.0f}}},
        RationalTime::FromRateHz(40));
    ParametricMotionModel m_param(
        EntityId{3, 1}, Transform3f{{0.0f, 3.5f, 0.0f}, Quatf::Identity()}, 12.0,
        RationalTime::FromRateHz(50));
    KinematicMotionModel m_kin(
        EntityId{4, 1}, Transform3f{{0.0f, -3.5f, 0.0f}, Quatf::Identity()}, 15.0,
        RationalTime::FromRateHz(40));
    DynamicMotionModel m_dyn(
        EntityId{5, 1},
        std::make_unique<ConstantVelocityVehicleModel>(EntityId{5, 1}, Transform3f::Identity(), 20.0f),
        RationalTime::FromRateHz(100));
    ExternalMotionModel m_ext(
        EntityId{6, 1}, Transform3f{{100.0f, 0.0f, 0.0f}, Quatf::Identity()}, {10.0f, 0.0f, 0.0f},
        RationalTime::FromRateHz(40));

    std::vector<IMotionModel*> all_models{&m_static, &m_traj, &m_param, &m_kin, &m_dyn, &m_ext};
    const RationalTime t_end(1, 1);

    // Advance each dynamic model cleanly across (0, 1 s].
    for (IMotionModel* m : all_models) {
        while (auto nt = m->NextUpdateTime()) {
            if (*nt > t_end) break;
            m->AdvanceTo(*nt);
        }
    }

    EXPECT_EQ(m_static.PeriodicUpdateCount(), 0u);
    EXPECT_EQ(m_dyn.PeriodicUpdateCount(), 100u);   // 100 Hz ego
    EXPECT_EQ(m_kin.PeriodicUpdateCount(), 40u);    // 40 Hz NPC
    EXPECT_EQ(m_param.PeriodicUpdateCount(), 50u);  // 50 Hz NPC
    EXPECT_EQ(m_traj.PeriodicUpdateCount(), 40u);   // 40 Hz trajectory
    EXPECT_EQ(m_ext.PeriodicUpdateCount(), 40u);    // 40 Hz external

    // Const SampleAt never mutates update counts.
    StateSamplePolicy pol;
    const IMotionModel& const_dyn = m_dyn;
    auto s_dyn = const_dyn.SampleAt(t_end, pol);
    ASSERT_TRUE(s_dyn.IsAvailable());
    EXPECT_NEAR(s_dyn.pose.translation.x, 20.0f, 1e-4f);
    EXPECT_EQ(m_dyn.PeriodicUpdateCount(), 100u);

    // OpenSCENARIO OR across ConditionGroups + Collision / Speed / TTC / RelativeDistance conditions.
    StateSamplingService sampling(1);
    EntityId e_ego{5, 1};
    EntityId e_npc{6, 1};
    DiscreteActorState d;
    sampling.RecordPointState(e_ego, RationalTime::FromMilliseconds(100),
                              Transform3f{{0.0f, 0.0f, 0.0f}, Quatf::Identity()},
                              {20.0f, 0.0f, 0.0f}, {}, {}, 0.0f, 0.0f, d);
    sampling.RecordPointState(e_npc, RationalTime::FromMilliseconds(100),
                              Transform3f{{20.0f, 0.0f, 0.0f}, Quatf::Identity()},
                              {10.0f, 0.0f, 0.0f}, {}, {}, 0.0f, 0.0f, d);

    ScenarioExecutor exec;
    ScenarioTrigger or_trig;
    or_trig.name = "or_group_ttc_or_collision";

    // Group 1 (FALSE): speed > 30 m/s AND distance < 5 m
    ConditionGroup g1{"g_false"};
    ScenarioCondition c_spd;
    c_spd.name = "speed_gt_30";
    c_spd.kind = ConditionKind::kSpeed;
    c_spd.entity = e_ego;
    c_spd.rule = ComparisonRule::kGreaterThan;
    c_spd.threshold = 30.0;
    c_spd.edge = ConditionEdge::kNone;

    ScenarioCondition c_dist;
    c_dist.name = "dist_lt_5";
    c_dist.kind = ConditionKind::kRelativeDistance;
    c_dist.entity = e_ego;
    c_dist.target_entity = e_npc;
    c_dist.rule = ComparisonRule::kLessThan;
    c_dist.threshold = 5.0;
    c_dist.edge = ConditionEdge::kNone;
    g1.conditions = {c_spd, c_dist};

    // Group 2 (TRUE): TTC <= 2.5 s (actual TTC = 20 / 10 = 2.0 s) AND Collision occurred
    ConditionGroup g2{"g_true"};
    ScenarioCondition c_ttc;
    c_ttc.name = "ttc_le_2p5";
    c_ttc.kind = ConditionKind::kTimeToCollision;
    c_ttc.entity = e_ego;
    c_ttc.target_entity = e_npc;
    c_ttc.rule = ComparisonRule::kLessOrEqual;
    c_ttc.threshold = 2.5;
    c_ttc.edge = ConditionEdge::kNone;

    ScenarioCondition c_col;
    c_col.name = "collision_hit";
    c_col.kind = ConditionKind::kCollision;
    c_col.entity = e_ego;
    c_col.target_entity = e_npc;
    c_col.collision_check_interval = true;
    c_col.edge = ConditionEdge::kNone;
    g2.conditions = {c_ttc, c_col};

    or_trig.groups = {g1, g2};
    exec.AddTrigger(or_trig);

    ScenarioEvalContext ctx;
    ctx.current_time = RationalTime::FromMilliseconds(100);
    ctx.sampling = &sampling;
    CollisionEvent cev;
    cev.entity_a = e_ego;
    cev.entity_b = e_npc;
    cev.phase = CollisionPhase::kBegin;
    ctx.interval_collisions.push_back(cev);

    std::map<EntityId, IMotionModel*> empty_m;
    auto rep = exec.EvaluateStage06(ctx, empty_m);
    ASSERT_EQ(rep.fired_triggers.size(), 1u);
    EXPECT_EQ(rep.fired_triggers[0].trigger_name, "or_group_ttc_or_collision");
    // Both Group 1's second condition AND Group 2's conditions must have been evaluated (no short-circuit loss!).
    EXPECT_EQ(exec.Triggers()[0].groups[0].conditions[1].eval_count, 1u);
    EXPECT_EQ(exec.Triggers()[0].groups[1].conditions[1].eval_count, 1u);
}

TEST(VehicleControlManagerTest, PerDomainAuthorityGenerationsLightingLinkLossAndNonBurnedSeq) {
    VehicleControlCapabilities caps;
    caps.link_loss_policy = LinkLossPolicy::kFiniteHoldThenStop;
    caps.link_loss_timeout = RationalTime::FromMilliseconds(40);
    caps.finite_hold_duration = RationalTime::FromMilliseconds(30);

    VehicleControlManager mgr(/*run_batch=*/1, EntityId{10, 1}, caps);
    // Grant different generations to kLateral, kLongitudinal, and kLighting.
    uint32_t gen_lat = mgr.GrantAuthority(ControlDomain::kLateral, "ad_lat",
                                          RationalTime::FromMilliseconds(0));
    (void)mgr.GrantAuthority(ControlDomain::kLongitudinal, "ad_lon",
                             RationalTime::FromMilliseconds(0));
    uint32_t gen_light = mgr.GrantAuthority(ControlDomain::kLighting, "ad_light",
                                            RationalTime::FromMilliseconds(0));

    // Hand over kLongitudinal to ad_lat so ad_lat owns kLateral & kLongitudinal at DISTINCT generations!
    uint32_t gen_lon = mgr.GrantAuthority(ControlDomain::kLongitudinal, "ad_lat",
                                          RationalTime::FromMilliseconds(10));
    ASSERT_NE(gen_lat, gen_lon);

    // 1. Multi-domain command using per-domain authority_generations succeeds!
    VehicleCommand cmd;
    cmd.run_batch = 1;
    cmd.vehicle_id = EntityId{10, 1};
    cmd.source = "ad_lat";
    cmd.seq = 1;
    cmd.authority_generation = 0;  // Per-domain array overrides scalar generation
    cmd.domain_authority_generations[static_cast<size_t>(ControlDomain::kLateral)] = gen_lat;
    cmd.domain_authority_generations[static_cast<size_t>(ControlDomain::kLongitudinal)] = gen_lon;
    cmd.field_mask = ControlDomainBit(ControlDomain::kLateral) |
                     ControlDomainBit(ControlDomain::kLongitudinal);
    cmd.requested_effective_time = RationalTime::FromMilliseconds(10);
    cmd.valid_until = RationalTime::FromMilliseconds(200);
    cmd.lateral_mode = LateralMode::kSteeringWheelAngleRad;
    cmd.lateral_value = 0.25f;
    cmd.longitudinal_mode = LongitudinalMode::kThrottleBrakePedal;
    cmd.throttle = 0.4f;
    auto rec = mgr.SubmitCommand(cmd, RationalTime::FromMilliseconds(10));
    EXPECT_TRUE(rec.accepted_to_queue);

    // 2. Rejected unauthorized command MUST NOT burn (source, seq)!
    VehicleCommand unauth_cmd;
    unauth_cmd.run_batch = 1;
    unauth_cmd.vehicle_id = EntityId{10, 1};
    unauth_cmd.source = "new_owner";
    unauth_cmd.seq = 77;
    unauth_cmd.authority_generation = gen_lat;
    unauth_cmd.field_mask = ControlDomainBit(ControlDomain::kLateral);
    unauth_cmd.requested_effective_time = RationalTime::FromMilliseconds(15);
    unauth_cmd.valid_until = RationalTime::FromMilliseconds(200);
    unauth_cmd.lateral_mode = LateralMode::kSteeringWheelAngleRad;
    unauth_cmd.lateral_value = 0.1f;
    auto rej = mgr.SubmitCommand(unauth_cmd, RationalTime::FromMilliseconds(15));
    EXPECT_FALSE(rej.accepted_to_queue);
    EXPECT_EQ(rej.reject_reason, CommandRejectReason::kUnauthorizedSource);

    uint32_t gen_new = mgr.GrantAuthority(ControlDomain::kLateral, "new_owner",
                                          RationalTime::FromMilliseconds(20));
    unauth_cmd.authority_generation = gen_new;
    unauth_cmd.requested_effective_time = RationalTime::FromMilliseconds(20);
    auto acc_after = mgr.SubmitCommand(unauth_cmd, RationalTime::FromMilliseconds(20));
    EXPECT_TRUE(acc_after.accepted_to_queue)
        << "Rejected command must not burn (source, seq)";

    // 3. Losing link on kLighting MUST NOT trigger emergency braking!
    // Disconnect ad_light at 25 ms -> finite_hold_duration (30 ms) expires at 55 ms.
    mgr.NotifyLinkDisconnected("ad_light", RationalTime::FromMilliseconds(25));
    // Refresh motion domains so they do not time out at 60 ms.
    cmd.seq = 2;
    cmd.field_mask = ControlDomainBit(ControlDomain::kLongitudinal);
    cmd.requested_effective_time = RationalTime::FromMilliseconds(50);
    cmd.valid_until = RationalTime::FromMilliseconds(250);
    EXPECT_TRUE(mgr.SubmitCommand(cmd, RationalTime::FromMilliseconds(50)).accepted_to_queue);
    unauth_cmd.seq = 78;
    unauth_cmd.requested_effective_time = RationalTime::FromMilliseconds(50);
    unauth_cmd.valid_until = RationalTime::FromMilliseconds(250);
    EXPECT_TRUE(mgr.SubmitCommand(unauth_cmd, RationalTime::FromMilliseconds(50)).accepted_to_queue);
    mgr.Stage01_FilterCandidates(RationalTime::FromMilliseconds(50), SteppingMode::kSynchronous);
    mgr.Stage07_Latch(RationalTime::FromMilliseconds(50));

    mgr.EvaluateLinkLoss(RationalTime::FromMilliseconds(60));
    EXPECT_FALSE(mgr.Latched().link_loss_stop_active)
        << "kLighting link-loss must not trigger motion safe-stop";
    uint32_t gen_light_after_loss = mgr.GetAuthority(ControlDomain::kLighting).authority_generation;
    EXPECT_EQ(gen_light_after_loss, gen_light + 1u);

    // Next tick at 70 ms: generation MUST NOT increment again!
    mgr.EvaluateLinkLoss(RationalTime::FromMilliseconds(70));
    EXPECT_EQ(mgr.GetAuthority(ControlDomain::kLighting).authority_generation, gen_light_after_loss)
        << "kFiniteHoldThenStop must increment authority_generation only ONCE on transition";

    // 4. Losing link on kLongitudinal DOES trigger safe-stop, and granting kLighting MUST NOT clear it!
    mgr.EvaluateLinkLoss(RationalTime::FromMilliseconds(200));
    EXPECT_TRUE(mgr.Latched().link_loss_stop_active);
    mgr.GrantAuthority(ControlDomain::kLighting, "ad_light2",
                       RationalTime::FromMilliseconds(210));
    EXPECT_TRUE(mgr.Latched().link_loss_stop_active)
        << "Granting kLighting must not cancel a kLongitudinal link-loss safe-stop";
}

TEST(VehicleDynamicsTest, ActuatorBypassBeforeDeadbandAndMidStepDelayFraction) {
    // 1. bypass_for_external_dynamics must bypass deadband & min/max clamping.
    ActuatorConfig bypass_cfg;
    bypass_cfg.deadband = 0.2f;
    bypass_cfg.min_value = -1.0f;
    bypass_cfg.max_value = 1.0f;
    bypass_cfg.bypass_for_external_dynamics = true;
    ActuatorChannel bypass_ch(bypass_cfg);
    bypass_ch.SetCommand(0.05f, RationalTime(0, 1), 1);  // Below deadband!
    EXPECT_NEAR(bypass_ch.Advance(RationalTime::FromMilliseconds(10), 0.01), 0.05f, 1e-6f);
    bypass_ch.SetCommand(2.5f, RationalTime::FromMilliseconds(10), 2);  // Above max_value!
    EXPECT_NEAR(bypass_ch.Advance(RationalTime::FromMilliseconds(20), 0.01), 2.5f, 1e-6f);

    // 2. Mid-step pure delay maturation (ready_time = 15 ms inside [10 ms, 20 ms]) integrates ONLY 5 ms!
    ActuatorConfig delay_cfg;
    delay_cfg.pure_delay_s = 0.015;
    delay_cfg.time_constant_s = 0.0001;
    delay_cfg.max_rate_per_s = 2.0f;  // 0.01 over 5 ms, vs 0.02 over full 10 ms
    delay_cfg.min_value = -10.0f;
    delay_cfg.max_value = 10.0f;
    ActuatorChannel delay_ch(delay_cfg);
    delay_ch.SetCommand(1.0f, RationalTime(0, 1), 10);
    EXPECT_NEAR(delay_ch.Advance(RationalTime::FromMilliseconds(10), 0.01), 0.0f, 1e-6f);
    float val_20 = delay_ch.Advance(RationalTime::FromMilliseconds(20), 0.01);
    EXPECT_NEAR(val_20, 0.01f, 1e-3f)
        << "Command maturing at 15 ms inside [10 ms, 20 ms] must integrate for 5 ms fraction";
}

TEST(RoadNetworkTest, ParamPoly3UnknownGeometryLeftLaneMinusSRoutingAndOutwardSolidMark) {
    // 1. Unknown <geometry> child must be explicitly rejected (no silent line fallback).
    const std::string bad_geom_xodr = R"xml(
<?xml version="1.0" encoding="UTF-8"?>
<OpenDRIVE>
  <road name="bad" length="50.0" id="1" junction="-1">
    <planView>
      <geometry s="0.0" x="0.0" y="0.0" hdg="0.0" length="50.0"><mysteryCurve/></geometry>
    </planView>
  </road>
</OpenDRIVE>)xml";
    RoadNetwork bad_net;
    auto bad_res = bad_net.LoadFromOpenDriveXml(bad_geom_xodr);
    EXPECT_FALSE(bad_res.ok);

    // 2. Valid paramPoly3 + left lanes (+1, +2 traveling -s) + outward solid mark + -s signal + contactPoint="end".
    const std::string xodr = R"xml(
<?xml version="1.0" encoding="UTF-8"?>
<OpenDRIVE>
  <road name="r1_parampoly" length="100.0" id="1" junction="-1">
    <link><predecessor elementType="road" elementId="2" contactPoint="end"/></link>
    <planView>
      <geometry s="0.0" x="0.0" y="0.0" hdg="0.0" length="100.0">
        <paramPoly3 aU="0.0" bU="100.0" cU="0.0" dU="0.0" aV="0.0" bV="0.0" cV="6.0" dV="-4.0" pRange="normalized"/>
      </geometry>
    </planView>
    <lanes>
      <laneSection s="0.0">
        <center><lane id="0" type="none"><roadMark type="solid"/></lane></center>
        <left>
          <lane id="1" type="driving">
            <link><predecessor id="1"/></link>
            <width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/>
            <roadMark type="broken"/>
          </lane>
          <lane id="2" type="driving">
            <link><predecessor id="2"/></link>
            <width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/>
            <roadMark type="solid"/>
          </lane>
        </left>
        <right>
          <lane id="-1" type="driving">
            <width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/>
            <roadMark type="broken"/>
          </lane>
        </right>
      </laneSection>
    </lanes>
    <signals>
      <signal id="sig_west" name="g_w" s="20.0" t="2.0" orientation="-">
        <validity fromLane="1" toLane="2"/>
      </signal>
      <signal id="sig_east" name="g_e" s="80.0" t="-2.0" orientation="+">
        <validity fromLane="-1" toLane="-1"/>
      </signal>
    </signals>
  </road>
  <road name="r2_west_cont" length="100.0" id="2" junction="-1">
    <link><successor elementType="road" elementId="1" contactPoint="start"/></link>
    <planView>
      <geometry s="0.0" x="-100.0" y="0.0" hdg="0.0" length="100.0"><line/></geometry>
    </planView>
    <lanes>
      <laneSection s="0.0">
        <left>
          <lane id="1" type="driving">
            <link><successor id="1"/></link>
            <width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/>
          </lane>
          <lane id="2" type="driving">
            <link><successor id="2"/></link>
            <width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/>
          </lane>
        </left>
      </laneSection>
    </lanes>
  </road>
</OpenDRIVE>)xml";

    RoadNetwork net;
    auto lr = net.LoadFromOpenDriveXml(xodr);
    ASSERT_TRUE(lr.ok) << lr.error;

    // ParamPoly3 end point at p=1: u=100, v=6-4=2 -> non-zero lateral deflection!
    RoadPose p_end = net.Geometry().EvaluatePose(1, 100.0, 0.0);
    EXPECT_TRUE(p_end.valid);
    EXPECT_NEAR(p_end.position_enu.y, 2.0, 0.15);

    // Outward solid roadMark on lane +2 must still allow inward lane change (+2 -> +1)!
    EXPECT_TRUE(net.Topology().CanLegallyChangeLane({1, 0, 2}, {1, 0, 1}));
    EXPECT_TRUE(net.Topology().CanLegallyChangeLane({1, 0, 1}, {1, 0, 2}));

    // Left lane (+1, traveling -s) on road 1 has travel successor on road 2!
    auto route_west = net.QueryRouteByRoads({1, 2}, 1, 80.0);
    ASSERT_TRUE(route_west.ok);
    ASSERT_EQ(route_west.segments.size(), 2u);
    EXPECT_NEAR(route_west.total_length_m, 180.0, 1e-3);

    // Ahead signal for lane +1 at s=70 (traveling -s toward s=20) finds sig_west at dist=50 m, NOT sig_east!
    auto ahead_w = net.Signals().QueryAheadSignal(1, 1, 70.0, RationalTime(0, 1), 100.0, 1);
    ASSERT_TRUE(ahead_w.has_value());
    EXPECT_EQ(ahead_w->signal_id, "sig_west");
    EXPECT_NEAR(ahead_w->distance_to_stop_line_m, 50.0, 1e-4);
}

TEST(ScenarioAndNpcLodTest, MidIntervalLodPromotionNoPastTimeCrossTrafficParametricAxesAndWeatherTime) {
    // 1. DynamicMotionModel mid-interval LOD promotion MUST clamp next_update_time >= current_time!
    EntityId ego{1, 1};
    EntityId npc_dyn{2, 1};
    EntityId npc_cross{3, 1};
    DynamicMotionModel dyn_mod(
        npc_dyn,
        std::make_unique<ConstantVelocityVehicleModel>(npc_dyn, Transform3f::Identity(), 10.0f),
        RationalTime::FromRateHz(40));  // last_commit = 0 ms, next = 25 ms

    NpcLodManager lod(40.0);
    NpcLodProfile p_dyn;
    p_dyn.actor_id = npc_dyn;
    p_dyn.base_rate_hz = 40.0;
    p_dyn.allowed_tiers_hz = {40.0, 50.0, 100.0};
    ASSERT_EQ(lod.RegisterActor(p_dyn), SimErrorCode::kOk);

    NpcLodProfile p_cross = p_dyn;
    p_cross.actor_id = npc_cross;
    ASSERT_EQ(lod.RegisterActor(p_cross), SimErrorCode::kOk);

    // Cross-traffic CPA conflict at mid-interval t = 15 ms (after last_commit=0, before 25 ms):
    // npc_dyn at (200, 0) moving +X at 10 m/s, npc_cross at (215, -15) moving +Y at 10 m/s -> CPA in 1.5 s!
    std::map<EntityId, ActorKinematicSummary> actors;
    actors[ego] = {ego, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, false, RationalTime::FromMilliseconds(15)};
    actors[npc_dyn] = {npc_dyn, {200.0f, 0.0f, 0.0f}, {10.0f, 0.0f, 0.0f}, false, RationalTime(0, 1)};
    actors[npc_cross] = {npc_cross, {215.0f, -15.0f, 0.0f}, {0.0f, 10.0f, 0.0f}, false, RationalTime(0, 1)};

    std::map<EntityId, IMotionModel*> mods{{npc_dyn, &dyn_mod}};
    RationalTime t_mid = RationalTime::FromMilliseconds(15);
    auto trans = lod.EvaluateRiskAndUpdate(t_mid, ego, actors, &mods);
    EXPECT_GE(trans.size(), 1u) << "NPC-NPC cross-traffic CPA must trigger LOD promotion";
    ASSERT_TRUE(dyn_mod.NextUpdateTime().has_value());
    EXPECT_GE(*dyn_mod.NextUpdateTime(), t_mid)
        << "Mid-interval promotion must NEVER schedule next_update_time < current_time";

    // 2. ParametricMotionModel: simultaneous SpeedAction + LaneChangeAction stay independent!
    ParametricMotionModel pmod(EntityId{4, 1}, Transform3f::Identity(), 20.0);
    ScenarioAction spd_act;
    spd_act.type = ScenarioActionType::kSpeedAction;
    spd_act.target_speed_mps = 10.0;
    spd_act.duration_s = 2.0;
    ScenarioAction lc_act;
    lc_act.type = ScenarioActionType::kLaneChangeAction;
    lc_act.target_lateral_offset_m = 3.5;
    lc_act.duration_s = 2.0;
    ASSERT_TRUE(pmod.ApplyAction(spd_act, RationalTime(0, 1)).accepted);
    ASSERT_TRUE(pmod.ApplyAction(lc_act, RationalTime(0, 1)).accepted);
    auto ps = pmod.SampleAt(RationalTime::FromSeconds(2), StateSamplePolicy{});
    EXPECT_NEAR(ps.pose.translation.y, 3.5f, 1e-2f);
    EXPECT_NEAR(ps.velocity.x, 10.0f, 1e-2f);

    // 3. KinematicMotionModel respects allow_split_step == false (quantizes mid-step action).
    KinematicMotionModel kmod(EntityId{5, 1}, Transform3f::Identity(), 10.0,
                              RationalTime::FromMilliseconds(25), /*allow_split_step=*/false);
    auto kres = kmod.ApplyAction(spd_act, RationalTime::FromMilliseconds(10));
    EXPECT_TRUE(kres.accepted);
    EXPECT_EQ(kres.strategy_used, ActionActivationStrategy::kFixedStepQuantized);
    EXPECT_EQ(kres.effective_time, RationalTime::FromMilliseconds(25));
    EXPECT_NEAR(kres.quantization_lag_ms, 15.0, 1e-3);

    // 4. WeatherSystem query_time-aware global schedule & time-windowed region override.
    WeatherSystem weather;
    DynamicSurfaceState dry{};
    dry.wetness = 0.0f;
    DynamicSurfaceState wet{};
    wet.wetness = 1.0f;
    weather.ScheduleGlobalSurfaceState(RationalTime::FromSeconds(0), dry);
    weather.ScheduleGlobalSurfaceState(RationalTime::FromSeconds(10), wet);
    EXPECT_NEAR(weather.QuerySurfaceStateAt({0.0f, 0.0f, 0.0f}, RationalTime::FromSeconds(5)).wetness,
                0.5f, 1e-3f);
    SurfaceRegionOverride reg;
    reg.region_id = 1;
    reg.bounds = Aabb3f{{-5.0f, -5.0f, -5.0f}, {5.0f, 5.0f, 5.0f}};
    reg.state.wetness = 0.9f;
    reg.start_time = RationalTime::FromSeconds(2);
    reg.end_time = RationalTime::FromSeconds(4);
    weather.SetRegionOverride(reg);
    EXPECT_NEAR(weather.QuerySurfaceStateAt({0.0f, 0.0f, 0.0f}, RationalTime::FromSeconds(3)).wetness,
                0.9f, 1e-3f);
    EXPECT_NEAR(weather.QuerySurfaceStateAt({0.0f, 0.0f, 0.0f}, RationalTime::FromSeconds(5)).wetness,
                0.5f, 1e-3f);
}

// ===========================================================================
// 11. Autonomous OpenDRIVE Traffic Flow AI (Curved Frenet, IDM, MOBIL, Signals)
// ===========================================================================

namespace {

RoadNetwork BuildCurvedTwoRoadNetwork() {
    RoadNetwork net;

    // Road 1: 120 m circular left arc (curvature = +0.012 rad/m -> ~82.5 deg turn) with 2 right lanes.
    RoadDefinition r1;
    r1.road_id = 1;
    r1.name = "curved_arc_1";
    r1.length = 120.0;
    r1.default_speed_limit_mps = 16.0;
    r1.successor = RoadLinkRef{"road", 2, "start"};

    PlanGeometrySegment seg1;
    seg1.kind = PlanGeometryKind::kArc;
    seg1.s = 0.0;
    seg1.x = 0.0;
    seg1.y = 0.0;
    seg1.hdg = 0.0;
    seg1.length = 120.0;
    seg1.curvature = 0.012;
    r1.plan_view.push_back(seg1);

    LaneSectionDef sec1;
    sec1.s_start = 0.0;
    sec1.s_end = 120.0;
    sec1.center_mark = RoadMarkType::kSolid;

    LaneDefinition r1_l1;
    r1_l1.lane_id = -1;
    r1_l1.type = LaneType::kDriving;
    r1_l1.widths.push_back(CubicPoly{0.0, 3.5, 0.0, 0.0, 0.0});
    r1_l1.outer_mark = RoadMarkType::kBroken;
    r1_l1.successor_lane_id = -1;

    LaneDefinition r1_l2;
    r1_l2.lane_id = -2;
    r1_l2.type = LaneType::kDriving;
    r1_l2.widths.push_back(CubicPoly{0.0, 3.5, 0.0, 0.0, 0.0});
    r1_l2.outer_mark = RoadMarkType::kSolid;
    r1_l2.successor_lane_id = -2;

    sec1.right_lanes.push_back(r1_l1);
    sec1.right_lanes.push_back(r1_l2);
    r1.lane_sections.push_back(sec1);
    net.AddRoad(r1);

    // Evaluate exact endpoint of Road 1 reference line so Road 2 connects C1-continuously!
    RoadPose r1_end = net.Geometry().EvaluatePose(1, 120.0, 0.0);

    // Road 2: 100 m counter-curving right arc (curvature = -0.010 rad/m -> S-curve).
    RoadDefinition r2;
    r2.road_id = 2;
    r2.name = "curved_arc_2";
    r2.length = 100.0;
    r2.default_speed_limit_mps = 16.0;
    r2.predecessor = RoadLinkRef{"road", 1, "end"};

    PlanGeometrySegment seg2;
    seg2.kind = PlanGeometryKind::kArc;
    seg2.s = 0.0;
    seg2.x = r1_end.position_enu.x;
    seg2.y = r1_end.position_enu.y;
    seg2.hdg = r1_end.yaw_rad;
    seg2.length = 100.0;
    seg2.curvature = -0.010;
    r2.plan_view.push_back(seg2);

    LaneSectionDef sec2;
    sec2.s_start = 0.0;
    sec2.s_end = 100.0;
    sec2.center_mark = RoadMarkType::kSolid;

    LaneDefinition r2_l1;
    r2_l1.lane_id = -1;
    r2_l1.type = LaneType::kDriving;
    r2_l1.widths.push_back(CubicPoly{0.0, 3.5, 0.0, 0.0, 0.0});
    r2_l1.outer_mark = RoadMarkType::kBroken;
    r2_l1.predecessor_lane_id = -1;

    LaneDefinition r2_l2;
    r2_l2.lane_id = -2;
    r2_l2.type = LaneType::kDriving;
    r2_l2.widths.push_back(CubicPoly{0.0, 3.5, 0.0, 0.0, 0.0});
    r2_l2.outer_mark = RoadMarkType::kSolid;
    r2_l2.predecessor_lane_id = -2;

    sec2.right_lanes.push_back(r2_l1);
    sec2.right_lanes.push_back(r2_l2);
    r2.lane_sections.push_back(sec2);
    net.AddRoad(r2);

    net.RebuildIndices();
    return net;
}

}  // namespace

TEST(TrafficAiTest, CurvedOpenDriveArcLaneFollowingAndRoadTransition) {
    RoadNetwork road = BuildCurvedTwoRoadNetwork();
    TrafficManager tm(&road, /*seed=*/12345);

    const EntityId npc{101, 1};
    TrafficActorConfig cfg;
    cfg.entity = npc;
    cfg.road_id = 1;
    cfg.lane_id = -1;
    cfg.s_m = 5.0;
    cfg.initial_speed_mps = 12.0;
    cfg.idm.desired_speed_mps = 12.0;
    cfg.mobil.enabled = false;
    ASSERT_TRUE(tm.RegisterActor(cfg, RationalTime(0, 1)));

    auto model = tm.CreateMotionModel(npc, RationalTime::FromRateHz(40));
    ASSERT_NE(model, nullptr);

    double max_centerline_err_m = 0.0;
    double total_dist_m = 0.0;
    bool entered_road_2 = false;
    double initial_yaw = 0.0;
    double max_yaw_delta = 0.0;

    Vec3f prev_pos = tm.FindActorState(npc)->pose.translation;
    {
        Vec3f fwd = tm.FindActorState(npc)->pose.TransformDirection({1.0f, 0.0f, 0.0f});
        initial_yaw = std::atan2(static_cast<double>(fwd.y), static_cast<double>(fwd.x));
    }

    // Advance 14 seconds at 40 Hz (~168 m along curved Road 1 -> Road 2).
    for (int step = 1; step <= 560; ++step) {
        RationalTime t(step, 40);
        MotionSegment seg = model->AdvanceTo(t);
        const auto* st = tm.FindActorState(npc);
        ASSERT_NE(st, nullptr);

        if (st->road_id == 2) {
            entered_road_2 = true;
        }

        RoadPose exact_center = road.Geometry().EvaluateLaneCenter(st->road_id, st->lane_id, st->s_m);
        ASSERT_TRUE(exact_center.valid);

        const double dx = static_cast<double>(st->pose.translation.x) - exact_center.position_enu.x;
        const double dy = static_cast<double>(st->pose.translation.y) - exact_center.position_enu.y;
        const double err_m = std::hypot(dx, dy);
        max_centerline_err_m = std::max(max_centerline_err_m, err_m);

        total_dist_m += static_cast<double>((seg.pose_end.translation - prev_pos).Length());
        prev_pos = seg.pose_end.translation;

        Vec3f fwd = st->pose.TransformDirection({1.0f, 0.0f, 0.0f});
        double yaw = std::atan2(static_cast<double>(fwd.y), static_cast<double>(fwd.x));
        max_yaw_delta = std::max(max_yaw_delta, std::abs(yaw - initial_yaw));
    }

    EXPECT_GT(total_dist_m, 120.0) << "NPC must traverse >120 m along the curved S-arc";
    EXPECT_TRUE(entered_road_2) << "NPC must transition seamlessly from Road 1 to successor Road 2";
    EXPECT_GT(max_yaw_delta, 1.0) << "NPC heading must genuinely track the curved arc geometry";
    EXPECT_LT(max_centerline_err_m, 0.15)
        << "Curved OpenDRIVE lane following must stay within < 0.15 m of centerline";
}

TEST(TrafficAiTest, IdmCarFollowingDeceleratesSafelyWithoutCollision) {
    RoadNetwork road = RoadNetwork::BuildBuiltinStraightRoadV1();
    TrafficManager tm(&road, /*seed=*/7);

    const EntityId lead_npc{201, 1};
    const EntityId trail_npc{202, 1};

    TrafficActorConfig lead_cfg;
    lead_cfg.entity = lead_npc;
    lead_cfg.road_id = 1;
    lead_cfg.lane_id = -1;
    lead_cfg.s_m = 90.0;
    lead_cfg.initial_speed_mps = 0.0;
    lead_cfg.idm.desired_speed_mps = 0.5;
    lead_cfg.mobil.enabled = false;
    // Register lead as a stopped external Ego/blocker obstacle at s = 90 m.
    TrafficObstacle stopped_ego;
    stopped_ego.entity = lead_npc;
    stopped_ego.road_id = 1;
    stopped_ego.lane_id = -1;
    stopped_ego.s_m = 90.0;
    stopped_ego.length_m = 4.6;
    stopped_ego.speed_mps = 0.0;
    stopped_ego.pose = road.Geometry().EvaluateLaneCenter(1, -1, 90.0).pose_enu;
    tm.UpsertExternalObstacle(stopped_ego);

    TrafficActorConfig trail_cfg;
    trail_cfg.entity = trail_npc;
    trail_cfg.road_id = 1;
    trail_cfg.lane_id = -1;
    trail_cfg.s_m = 20.0;
    trail_cfg.initial_speed_mps = 16.0;
    trail_cfg.idm.desired_speed_mps = 16.0;
    trail_cfg.idm.min_gap_m = 2.5;
    trail_cfg.mobil.enabled = false;
    ASSERT_TRUE(tm.RegisterActor(trail_cfg, RationalTime(0, 1)));

    double min_bumper_gap_m = 1e9;
    for (int step = 1; step <= 600; ++step) {
        tm.StepAll(RationalTime(step, 40));  // 15 seconds at 40 Hz
        const auto* st = tm.FindActorState(trail_npc);
        ASSERT_NE(st, nullptr);
        const double net_gap = (stopped_ego.s_m - st->s_m) - 4.6;
        min_bumper_gap_m = std::min(min_bumper_gap_m, net_gap);
    }

    const auto* final_st = tm.FindActorState(trail_npc);
    ASSERT_NE(final_st, nullptr);
    EXPECT_GE(min_bumper_gap_m, 1.5)
        << "IDM trailing NPC must maintain safe bumper-to-bumper clearance without collision";
    EXPECT_LT(final_st->speed_mps, 0.1)
        << "IDM trailing NPC must decelerate to a full stop behind the stationary leader";
    EXPECT_GT(final_st->s_m, 75.0)
        << "IDM trailing NPC should approach reasonably close to the stopped leader before halting";
}

TEST(TrafficAiTest, MobilTacticalLaneChangeSafePassAndUnsafeCutoffRefusal) {
    // Subcase A: Safe pass on a 2-lane straight road (lane -1 blocked -> changes into open lane -2).
    {
        RoadNetwork road = RoadNetwork::BuildBuiltinStraightRoadV1();
        TrafficManager tm(&road, /*seed=*/11);

        const EntityId blocker{301, 1};
        const EntityId passer{302, 1};

        TrafficActorConfig block_cfg;
        block_cfg.entity = blocker;
        block_cfg.road_id = 1;
        block_cfg.lane_id = -1;
        block_cfg.s_m = 62.0;
        block_cfg.initial_speed_mps = 4.0;
        block_cfg.idm.desired_speed_mps = 4.0;
        block_cfg.mobil.enabled = false;
        ASSERT_TRUE(tm.RegisterActor(block_cfg, RationalTime(0, 1)));

        TrafficActorConfig pass_cfg;
        pass_cfg.entity = passer;
        pass_cfg.road_id = 1;
        pass_cfg.lane_id = -1;
        pass_cfg.s_m = 30.0;
        pass_cfg.initial_speed_mps = 14.0;
        pass_cfg.idm.desired_speed_mps = 15.0;
        pass_cfg.mobil.enabled = true;
        pass_cfg.mobil.lane_change_duration_s = 2.0;
        pass_cfg.mobil.cooldown_s = 4.0;
        ASSERT_TRUE(tm.RegisterActor(pass_cfg, RationalTime(0, 1)));

        bool saw_mid_lane_change = false;
        int lane_switches = 0;
        int32_t prev_lane = -1;

        for (int step = 1; step <= 400; ++step) {
            tm.StepAll(RationalTime(step, 40));  // 10 s
            const auto* st = tm.FindActorState(passer);
            ASSERT_NE(st, nullptr);
            if (st->lane_changing && st->lane_change_progress > 0.1 && st->lane_change_progress < 0.9) {
                saw_mid_lane_change = true;
            }
            if (st->lane_id != prev_lane) {
                ++lane_switches;
                prev_lane = st->lane_id;
            }
        }

        const auto* st_passer = tm.FindActorState(passer);
        const auto* st_blocker = tm.FindActorState(blocker);
        ASSERT_NE(st_passer, nullptr);
        ASSERT_NE(st_blocker, nullptr);
        EXPECT_TRUE(saw_mid_lane_change) << "MOBIL lane change must smoothly interpolate laterally";
        EXPECT_EQ(st_passer->lane_id, -2) << "Blocked NPC must move into open adjacent lane -2";
        EXPECT_EQ(lane_switches, 1) << "Cooldown hysteresis must prevent lane-change oscillation";
        EXPECT_GT(st_passer->s_m, st_blocker->s_m + 5.0) << "Passer must overtake the slow blocker";
    }

    // Subcase B: Unsafe cutoff refusal when a fast rear vehicle approaches in the target lane.
    {
        RoadNetwork road = RoadNetwork::BuildBuiltinStraightRoadV1();
        TrafficManager tm(&road, /*seed=*/12);

        const EntityId blocker{311, 1};
        const EntityId trailing{312, 1};
        const EntityId fast_rear{313, 1};

        TrafficActorConfig block_cfg;
        block_cfg.entity = blocker;
        block_cfg.road_id = 1;
        block_cfg.lane_id = -1;
        block_cfg.s_m = 58.0;
        block_cfg.initial_speed_mps = 4.0;
        block_cfg.idm.desired_speed_mps = 4.0;
        block_cfg.mobil.enabled = false;
        ASSERT_TRUE(tm.RegisterActor(block_cfg, RationalTime(0, 1)));

        TrafficActorConfig trail_cfg;
        trail_cfg.entity = trailing;
        trail_cfg.road_id = 1;
        trail_cfg.lane_id = -1;
        trail_cfg.s_m = 35.0;
        trail_cfg.initial_speed_mps = 12.0;
        trail_cfg.idm.desired_speed_mps = 15.0;
        trail_cfg.mobil.enabled = true;
        trail_cfg.mobil.safe_decel_mps2 = 4.0;
        ASSERT_TRUE(tm.RegisterActor(trail_cfg, RationalTime(0, 1)));

        // Fast rear vehicle in lane -2 only 12 m behind at 24 m/s -> cutting in is unsafe!
        TrafficActorConfig rear_cfg;
        rear_cfg.entity = fast_rear;
        rear_cfg.road_id = 1;
        rear_cfg.lane_id = -2;
        rear_cfg.s_m = 23.0;
        rear_cfg.initial_speed_mps = 24.0;
        rear_cfg.idm.desired_speed_mps = 24.0;
        rear_cfg.use_road_speed_limit = false;
        rear_cfg.mobil.enabled = false;
        ASSERT_TRUE(tm.RegisterActor(rear_cfg, RationalTime(0, 1)));

        // Over the critical 1.0 s window while fast_rear closes in from behind, trailing MUST NOT cut in.
        for (int step = 1; step <= 40; ++step) {
            tm.StepAll(RationalTime(step, 40));
            const auto* st_t = tm.FindActorState(trailing);
            const auto* st_r = tm.FindActorState(fast_rear);
            ASSERT_NE(st_t, nullptr);
            ASSERT_NE(st_r, nullptr);
            if (st_r->s_m < st_t->s_m + 3.0) {
                EXPECT_EQ(st_t->lane_id, -1)
                    << "MOBIL must refuse to cut off a fast-approaching rear vehicle";
                EXPECT_FALSE(st_t->lane_changing)
                    << "MOBIL must not initiate a lane change into an unsafe rear gap";
            }
        }
    }
}

TEST(TrafficAiTest, TrafficSignalStopLineComplianceAndGreenRelease) {
    RoadNetwork road = RoadNetwork::BuildBuiltinStraightRoadV1();

    TrafficSignalDef sig;
    sig.signal_id = "sig_main_stop";
    sig.group_id = "grp_1";
    sig.road_id = 1;
    sig.s = 70.0;
    sig.stop_line_s = 70.0;
    sig.orientation = "+";
    sig.controlled_lanes = {-1, -2};
    road.RegisterSignal(sig);

    // Override RED from t = 0 s, then GREEN at t = 9.0 s.
    road.MutableSignals().SetScenarioOverride("sig_main_stop", SignalPhase::kRed, RationalTime(0, 1));
    road.MutableSignals().SetScenarioOverride("sig_main_stop", SignalPhase::kGreen, RationalTime(9, 1));

    TrafficManager tm(&road, /*seed=*/99);
    const EntityId npc{401, 1};
    TrafficActorConfig cfg;
    cfg.entity = npc;
    cfg.road_id = 1;
    cfg.lane_id = -1;
    cfg.s_m = 15.0;
    cfg.initial_speed_mps = 12.0;
    cfg.idm.desired_speed_mps = 13.0;
    cfg.mobil.enabled = false;
    cfg.respect_signals = true;
    ASSERT_TRUE(tm.RegisterActor(cfg, RationalTime(0, 1)));

    // Run through RED phase (0..8.5 s).
    for (int step = 1; step <= 340; ++step) {
        tm.StepAll(RationalTime(step, 40));
        const auto* st = tm.FindActorState(npc);
        ASSERT_NE(st, nullptr);
        EXPECT_LE(st->s_m + 0.5 * cfg.vehicle_length_m, 70.05)
            << "NPC front bumper must never cross a RED stop line";
    }

    const auto* st_red = tm.FindActorState(npc);
    ASSERT_NE(st_red, nullptr);
    EXPECT_LT(st_red->speed_mps, 0.05) << "NPC must wait stationary during RED phase";
    EXPECT_TRUE(st_red->waiting_at_signal);
    EXPECT_GT(st_red->s_m, 58.0) << "NPC must pull up near the stop line before halting";

    // Advance past GREEN transition (8.5 s -> 16.0 s).
    for (int step = 341; step <= 640; ++step) {
        tm.StepAll(RationalTime(step, 40));
    }

    const auto* st_green = tm.FindActorState(npc);
    ASSERT_NE(st_green, nullptr);
    EXPECT_FALSE(st_green->waiting_at_signal);
    EXPECT_GT(st_green->s_m, 95.0) << "NPC must cross the stop line cleanly after GREEN";
    EXPECT_GT(st_green->speed_mps, 8.0) << "NPC must accelerate back to cruising speed on GREEN";
}

// ===========================================================================
// 12. Complete Bit-Exact WorldCheckpoint (14-DOF + Control + Scenario + LOD + Traffic)
// ===========================================================================

TEST(WorldCheckpointTest, BitExactFullWorldCheckpointRestoreAndAdvance) {
    RoadNetwork road = BuildCurvedTwoRoadNetwork();

    auto make_ground_cb = []() -> GroundContactQueryFn {
        return [](const Vec3f& wheel_pos) {
            WheelGroundContact gc;
            gc.hit = true;
            // Gentle 3% grade ramp with cross-slope to exercise z_m_, base_z_m_, unsprung Z, pitch/roll!
            gc.height_m = 0.03f * wheel_pos.x + 0.01f * wheel_pos.y;
            gc.normal_enu = Vec3f{-0.03f, -0.01f, 1.0f}.Normalized();
            gc.friction_scale = 0.88f;
            return gc;
        };
    };

    const EntityId ego_id{1, 1};
    const EntityId npc_a{10, 1};
    const EntityId npc_b{11, 1};

    auto make_scenario = [&]() {
        ScenarioExecutor exec;
        ScenarioTrigger trig;
        trig.name = "delayed_speed_event";
        trig.single_shot = true;
        trig.completion_element_name = "evt_slowdown";

        ConditionGroup g;
        ScenarioCondition cond;
        cond.name = "after_0_8s";
        cond.kind = ConditionKind::kSimulationTime;
        cond.rule = ComparisonRule::kGreaterOrEqual;
        cond.edge = ConditionEdge::kRising;
        cond.threshold = 0.8;
        cond.delay = RationalTime::FromMilliseconds(400);  // Fires at t = 1.2 s (AFTER checkpoint at 1.0 s!)
        g.conditions.push_back(cond);
        trig.groups.push_back(g);

        ScenarioAction act;
        act.action_id = "act_slow_npc_a";
        act.target_entity = npc_a;
        act.type = ScenarioActionType::kSpeedAction;
        act.target_speed_mps = 7.5;
        act.duration_s = 1.5;
        trig.actions.push_back(act);

        exec.AddTrigger(trig);
        return exec;
    };

    struct SimBundle {
        std::unique_ptr<CalibratedFourWheelModel> ego_dyn;
        std::unique_ptr<VehicleControlManager> ego_ctrl;
        ScenarioExecutor scenario;
        NpcLodManager lod;
        TrafficManager traffic;
        std::unique_ptr<OpenDriveTrafficMotionModel> npc_a_model;
        std::unique_ptr<OpenDriveTrafficMotionModel> npc_b_model;
        StateSamplingService sampling;
    };

    auto build_bundle = [&](const RoadNetwork& rn) -> std::unique_ptr<SimBundle> {
        auto bp = std::make_unique<SimBundle>();
        auto& b = *bp;
        b.traffic.SetRoadNetwork(&rn);
        b.traffic.SetSeed(2026);
        b.sampling.Reset(1);

        VehicleCalibrationProfile prof = VehicleCalibrationProfile::DefaultPassengerSedan();
        PacejkaTirParams tir = PacejkaTirParams::DefaultPassengerSedan();
        b.ego_dyn = std::make_unique<CalibratedFourWheelModel>(
            ego_id, prof, tir, Transform3f{{5.0f, 0.0f, 0.15f}, Quatf::Identity()}, 12.0f);
        b.ego_dyn->SetGroundQueryCallback(make_ground_cb());

        b.ego_ctrl = std::make_unique<VehicleControlManager>(1, ego_id);
        b.ego_ctrl->GrantAllDomains("planner_ecu", RationalTime(0, 1));

        b.scenario = make_scenario();

        TrafficActorConfig ca;
        ca.entity = npc_a;
        ca.road_id = 1;
        ca.lane_id = -1;
        ca.s_m = 45.0;
        ca.initial_speed_mps = 9.0;
        ca.idm.desired_speed_mps = 11.0;
        ca.mobil.enabled = false;
        EXPECT_TRUE(b.traffic.RegisterActor(ca, RationalTime(0, 1)));

        TrafficActorConfig cb;
        cb.entity = npc_b;
        cb.road_id = 1;
        cb.lane_id = -1;
        cb.s_m = 18.0;
        cb.initial_speed_mps = 14.0;
        cb.idm.desired_speed_mps = 15.0;
        cb.mobil.enabled = true;
        cb.mobil.lane_change_duration_s = 2.0;
        EXPECT_TRUE(b.traffic.RegisterActor(cb, RationalTime(0, 1)));

        b.npc_a_model = b.traffic.CreateMotionModel(npc_a, RationalTime::FromRateHz(40));
        b.npc_b_model = b.traffic.CreateMotionModel(npc_b, RationalTime::FromRateHz(40));

        NpcLodProfile pa;
        pa.actor_id = npc_a;
        pa.base_rate_hz = 40.0;
        pa.allowed_tiers_hz = {10.0, 20.0, 40.0, 50.0, 100.0};
        EXPECT_EQ(b.lod.RegisterActor(pa), SimErrorCode::kOk);

        NpcLodProfile pb = pa;
        pb.actor_id = npc_b;
        EXPECT_EQ(b.lod.RegisterActor(pb), SimErrorCode::kOk);

        return bp;
    };

    auto step_bundle = [&](SimBundle& b, int step_idx) {
        const RationalTime t_prev(step_idx - 1, 40);
        const RationalTime t_now(step_idx, 40);

        // Inject control commands at specific steps (including step 39 right before checkpoint at step 40
        // so actuator pure delay line has an in-flight delayed command crossing the checkpoint boundary!).
        if (step_idx == 10 || step_idx == 39 || step_idx == 55) {
            VehicleCommand cmd;
            cmd.run_batch = 1;
            cmd.vehicle_id = ego_id;
            cmd.source = "planner_ecu";
            cmd.authority_generation = 1;
            cmd.seq = static_cast<uint64_t>(step_idx);
            cmd.requested_effective_time = t_now;
            cmd.valid_until = t_now + RationalTime(1, 1);
            cmd.field_mask = ControlDomainBit(ControlDomain::kLateral) |
                             ControlDomainBit(ControlDomain::kLongitudinal);
            cmd.lateral_mode = LateralMode::kSteeringWheelAngleRad;
            cmd.lateral_value = (step_idx == 39) ? 1.15f : ((step_idx == 55) ? -0.6f : 0.45f);
            cmd.longitudinal_mode = LongitudinalMode::kThrottleBrakePedal;
            cmd.throttle = (step_idx == 55) ? 0.0f : 0.45f;
            cmd.brake = (step_idx == 55) ? 0.55f : 0.0f;
            auto sr = b.ego_ctrl->SubmitCommand(cmd, t_prev);
            EXPECT_TRUE(sr.accepted_to_queue);
        }

        b.ego_ctrl->Stage01_FilterCandidates(t_now, SteppingMode::kSynchronous);
        b.ego_ctrl->Stage07_Latch(t_now);

        MotionSegment ego_seg = b.ego_dyn->Step(t_prev, t_now, b.ego_ctrl->Latched(), b.ego_ctrl.get());
        b.sampling.RecordPointState(
            ego_id, t_now, ego_seg.pose_end, ego_seg.vel_end, ego_seg.accel,
            ego_seg.angular_vel, 0.0f, 0.0f, DiscreteActorState{});

        std::map<EntityId, IMotionModel*> models{
            {npc_a, b.npc_a_model.get()},
            {npc_b, b.npc_b_model.get()},
        };
        auto segs = b.traffic.StepAll(t_now);
        for (const auto& s : segs) {
            b.sampling.RecordPointState(
                s.entity, t_now, s.pose_end, s.vel_end, s.accel,
                s.angular_vel, 0.0f, 0.0f, DiscreteActorState{});
        }

        ScenarioEvalContext sctx;
        sctx.current_time = t_now;
        sctx.sampling = &b.sampling;
        sctx.road = &road;
        b.scenario.EvaluateStage06(sctx, models);

        std::vector<ActorKinematicSummary> summaries;
        summaries.push_back({ego_id, b.ego_dyn->State().pose_enu.translation,
                             b.ego_dyn->State().velocity_enu, false, t_now});
        for (EntityId nid : {npc_a, npc_b}) {
            const auto* nst = b.traffic.FindActorState(nid);
            summaries.push_back({nid, nst->pose.translation, nst->velocity, false, t_now});
        }
        b.lod.EvaluateRiskAndUpdate(t_now, ego_id, summaries, &models);
    };

    // 1. Run baseline continuously from step 1..80 (0.0 s -> 2.0 s), capturing WorldCheckpoint at step 40 (1.0 s).
    auto baseline_ptr = build_bundle(road);
    SimBundle& baseline = *baseline_ptr;
    WorldCheckpoint captured_cp;
    for (int step = 1; step <= 80; ++step) {
        step_bundle(baseline, step);
        if (step == 40) {
            captured_cp.schema_version = 2;
            captured_cp.run_batch = 1;
            captured_cp.sim_time = RationalTime(40, 40);
            captured_cp.map_id = "curved_s_arc";
            captured_cp.ego_four_wheel = baseline.ego_dyn->ExportCheckpointState();
            captured_cp.ego_control = baseline.ego_ctrl->ExportCheckpointState();
            captured_cp.scenario_executor = baseline.scenario.ExportCheckpointState();
            captured_cp.npc_lod = baseline.lod.ExportCheckpointState();
            std::map<EntityId, const OpenDriveTrafficMotionModel*> tmods{
                {npc_a, baseline.npc_a_model.get()},
                {npc_b, baseline.npc_b_model.get()},
            };
            captured_cp.traffic_manager = baseline.traffic.ExportCheckpointState(&tmods);
            captured_cp.state_digest = captured_cp.ComputeDigest();
        }
    }

    // Verify JSON & Binary round-trip + tamper detection on WorldCheckpoint.
    std::string json_err;
    auto cp_json_rt = WorldCheckpoint::FromJson(captured_cp.ToJson(), &json_err);
    ASSERT_TRUE(cp_json_rt.has_value()) << json_err;
    EXPECT_EQ(cp_json_rt->ComputeDigest(), captured_cp.state_digest);

    auto bin_bytes = captured_cp.ToBinary();
    std::string bin_err;
    auto cp_bin_rt = WorldCheckpoint::FromBinary(bin_bytes, &bin_err);
    ASSERT_TRUE(cp_bin_rt.has_value()) << bin_err;
    EXPECT_EQ(cp_bin_rt->ComputeDigest(), captured_cp.state_digest);

    auto tampered = bin_bytes;
    tampered[20] ^= 0x5Au;
    EXPECT_FALSE(WorldCheckpoint::FromBinary(tampered, &bin_err).has_value());

    // 2. Restore into a completely fresh SimBundle from the binary round-tripped WorldCheckpoint
    //    and advance steps 41..80 (1.0 s -> 2.0 s).
    auto restored_ptr = build_bundle(road);
    SimBundle& restored = *restored_ptr;
    ASSERT_TRUE(restored.ego_dyn->ImportCheckpointState(*cp_bin_rt->ego_four_wheel));
    ASSERT_TRUE(restored.ego_ctrl->ImportCheckpointState(*cp_bin_rt->ego_control));
    ASSERT_TRUE(restored.scenario.ImportCheckpointState(*cp_bin_rt->scenario_executor));
    ASSERT_TRUE(restored.lod.ImportCheckpointState(*cp_bin_rt->npc_lod));
    {
        std::map<EntityId, OpenDriveTrafficMotionModel*> tmods{
            {npc_a, restored.npc_a_model.get()},
            {npc_b, restored.npc_b_model.get()},
        };
        ASSERT_TRUE(restored.traffic.ImportCheckpointState(*cp_bin_rt->traffic_manager, &tmods));
    }

    for (int step = 41; step <= 80; ++step) {
        step_bundle(restored, step);
    }

    // 3. Assert BIT-EXACT equivalence across ALL subsystems at t = 2.0 s!
    const auto base_fw = baseline.ego_dyn->ExportCheckpointState();
    const auto rest_fw = restored.ego_dyn->ExportCheckpointState();
    EXPECT_DOUBLE_EQ(base_fw.x_m, rest_fw.x_m);
    EXPECT_DOUBLE_EQ(base_fw.y_m, rest_fw.y_m);
    EXPECT_DOUBLE_EQ(base_fw.z_m, rest_fw.z_m);
    EXPECT_DOUBLE_EQ(base_fw.base_z_m, rest_fw.base_z_m);
    EXPECT_DOUBLE_EQ(base_fw.roll_rad, rest_fw.roll_rad);
    EXPECT_DOUBLE_EQ(base_fw.pitch_rad, rest_fw.pitch_rad);
    EXPECT_DOUBLE_EQ(base_fw.yaw_rad, rest_fw.yaw_rad);
    EXPECT_DOUBLE_EQ(base_fw.vx_mps, rest_fw.vx_mps);
    EXPECT_DOUBLE_EQ(base_fw.vy_mps, rest_fw.vy_mps);
    EXPECT_DOUBLE_EQ(base_fw.vz_mps, rest_fw.vz_mps);
    for (int i = 0; i < 4; ++i) {
        EXPECT_DOUBLE_EQ(base_fw.omega_radps[i], rest_fw.omega_radps[i]);
        EXPECT_DOUBLE_EQ(base_fw.z_unsprung_m[i], rest_fw.z_unsprung_m[i]);
        EXPECT_DOUBLE_EQ(base_fw.vz_unsprung_mps[i], rest_fw.vz_unsprung_mps[i]);
        EXPECT_FLOAT_EQ(base_fw.abs_pressure_scale[i], rest_fw.abs_pressure_scale[i]);
    }
    EXPECT_FLOAT_EQ(base_fw.steer_actuator.output, rest_fw.steer_actuator.output);
    EXPECT_FLOAT_EQ(base_fw.throttle_actuator.output, rest_fw.throttle_actuator.output);
    EXPECT_FLOAT_EQ(base_fw.brake_actuator.output, rest_fw.brake_actuator.output);

    // Control authority & latched state equivalence.
    EXPECT_EQ(baseline.ego_ctrl->GetAuthority(ControlDomain::kLateral).owner_source,
              restored.ego_ctrl->GetAuthority(ControlDomain::kLateral).owner_source);
    EXPECT_EQ(baseline.ego_ctrl->GetAuthority(ControlDomain::kLateral).authority_generation,
              restored.ego_ctrl->GetAuthority(ControlDomain::kLateral).authority_generation);
    EXPECT_FLOAT_EQ(baseline.ego_ctrl->Latched().lateral_value,
                    restored.ego_ctrl->Latched().lateral_value);
    EXPECT_FLOAT_EQ(baseline.ego_ctrl->Latched().brake,
                    restored.ego_ctrl->Latched().brake);

    // Scenario trigger (whose 400 ms delay spanned the checkpoint!) fired identically in both!
    EXPECT_EQ(baseline.scenario.GetStoryboardElementState("evt_slowdown"),
              StoryboardElementState::kRunning);
    EXPECT_EQ(restored.scenario.GetStoryboardElementState("evt_slowdown"),
              StoryboardElementState::kRunning);
    EXPECT_EQ(baseline.scenario.Triggers()[0].fired_once, true);
    EXPECT_EQ(restored.scenario.Triggers()[0].fired_once, true);

    // NPC LOD rates & transition counters match.
    EXPECT_DOUBLE_EQ(baseline.lod.CurrentRateHz(npc_a), restored.lod.CurrentRateHz(npc_a));
    EXPECT_DOUBLE_EQ(baseline.lod.CurrentRateHz(npc_b), restored.lod.CurrentRateHz(npc_b));
    EXPECT_EQ(baseline.lod.TotalTransitionCount(), restored.lod.TotalTransitionCount());

    // TrafficManager NPC Frenet states, poses, and RNG state are bit-exact identical!
    for (EntityId nid : {npc_a, npc_b}) {
        const auto* bs = baseline.traffic.FindActorState(nid);
        const auto* rs = restored.traffic.FindActorState(nid);
        ASSERT_NE(bs, nullptr);
        ASSERT_NE(rs, nullptr);
        EXPECT_EQ(bs->road_id, rs->road_id);
        EXPECT_EQ(bs->lane_id, rs->lane_id);
        EXPECT_DOUBLE_EQ(bs->s_m, rs->s_m);
        EXPECT_DOUBLE_EQ(bs->lateral_offset_m, rs->lateral_offset_m);
        EXPECT_DOUBLE_EQ(bs->speed_mps, rs->speed_mps);
        EXPECT_EQ(bs->lane_changing, rs->lane_changing);
        EXPECT_DOUBLE_EQ(bs->lane_change_progress, rs->lane_change_progress);
        EXPECT_FLOAT_EQ(bs->pose.translation.x, rs->pose.translation.x);
        EXPECT_FLOAT_EQ(bs->pose.translation.y, rs->pose.translation.y);
        EXPECT_FLOAT_EQ(bs->pose.translation.z, rs->pose.translation.z);
    }
    EXPECT_EQ(baseline.traffic.RngState(), restored.traffic.RngState());
    EXPECT_EQ(baseline.traffic.RngCallCount(), restored.traffic.RngCallCount());
}

}  // namespace
}  // namespace gs
