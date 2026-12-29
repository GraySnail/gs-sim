#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "engine/assets/config_loader.hpp"
#include "simulation/road/road_network.hpp"
#include "simulation/sampling/state_sampling_service.hpp"
#include "simulation/scenario/esmini_adapter.hpp"
#include "simulation/scenario/scenario_executor.hpp"
#include "simulation/scenario/xosc_parser.hpp"
#include "simulation/world/ecs_world.hpp"

using namespace gs;
namespace fs = std::filesystem;

namespace {

fs::path SourceRoot() {
#ifdef GS_SOURCE_DIR
    return fs::path(GS_SOURCE_DIR);
#else
    return fs::current_path();
#endif
}

std::string CutInXoscPath() {
    return (SourceRoot() / "examples" / "cut_in_scenario.xosc").string();
}

std::string Map01RunYamlPath() {
    return (SourceRoot() / "examples" / "map01_cut_in" / "run.yaml").string();
}

}  // namespace

// ===========================================================================
// 1. Parse examples/cut_in_scenario.xosc & verify parameters, entities, triggers
// ===========================================================================

TEST(XoscParserTest, ParsesCutInScenarioAndSubstitutesParameters) {
    auto parsed = ParseXoscFile(CutInXoscPath());
    ASSERT_TRUE(parsed.ok) << (parsed.diagnostics.empty() ? "unknown error"
                                                          : parsed.diagnostics.front().Format());
    EXPECT_TRUE(parsed.diagnostics.empty());

    const auto& sc = parsed.scenario;
    EXPECT_EQ(sc.header.rev_major, 1u);
    EXPECT_EQ(sc.header.rev_minor, 2u);
    EXPECT_EQ(sc.header.author, "gs-sim");
    EXPECT_EQ(sc.road_network.logic_file, "builtin/straight_road_v1");

    // ParameterDeclarations
    ASSERT_TRUE(sc.FindParameterValue("EgoSpeed").has_value());
    EXPECT_EQ(*sc.FindParameterValue("EgoSpeed"), "10.0");
    ASSERT_TRUE(sc.FindParameterValue("CutInTriggerTime").has_value());
    EXPECT_EQ(*sc.FindParameterValue("CutInTriggerTime"), "0.12");

    // Entities & BoundingBoxes
    ASSERT_EQ(sc.entities.size(), 2u);
    const XoscEntity* ego = sc.FindEntity("Ego");
    const XoscEntity* npc = sc.FindEntity("NPC_CutIn");
    ASSERT_NE(ego, nullptr);
    ASSERT_NE(npc, nullptr);

    EXPECT_TRUE(ego->is_ego);
    EXPECT_FALSE(npc->is_ego);
    EXPECT_EQ(ego->kind, XoscEntityKind::kVehicle);
    EXPECT_DOUBLE_EQ(ego->bounding_box.length_m, 4.5);
    EXPECT_DOUBLE_EQ(ego->bounding_box.width_m, 1.9);
    EXPECT_DOUBLE_EQ(ego->bounding_box.height_m, 1.5);
    EXPECT_FLOAT_EQ(ego->bounding_box.HalfExtents().x, 2.25f);
    EXPECT_FLOAT_EQ(ego->bounding_box.HalfExtents().y, 0.95f);
    EXPECT_FLOAT_EQ(ego->bounding_box.HalfExtents().z, 0.75f);
    EXPECT_DOUBLE_EQ(ego->performance.max_speed_mps, 50.0);
    EXPECT_DOUBLE_EQ(npc->bounding_box.length_m, 4.4);
    EXPECT_DOUBLE_EQ(npc->performance.max_deceleration_mps2, 9.0);

    // Init positions and substituted $EgoSpeed / $NpcSpeed
    ASSERT_EQ(sc.storyboard.init_actions.size(), 4u);
    bool found_ego_tp = false, found_ego_spd = false, found_npc_tp = false, found_npc_spd = false;
    for (const auto& act : sc.storyboard.init_actions) {
        if (act.entity_ref == "Ego" && act.kind == XoscActionKind::kTeleport) {
            found_ego_tp = true;
            EXPECT_EQ(act.teleport_position.kind, XoscPositionKind::kLane);
            EXPECT_EQ(act.teleport_position.road_id, 1);
            EXPECT_EQ(act.teleport_position.lane_id, -1);
            EXPECT_DOUBLE_EQ(act.teleport_position.s, 10.0);
        } else if (act.entity_ref == "Ego" && act.kind == XoscActionKind::kSpeed) {
            found_ego_spd = true;
            EXPECT_DOUBLE_EQ(act.target_speed_mps, 10.0);
        } else if (act.entity_ref == "NPC_CutIn" && act.kind == XoscActionKind::kTeleport) {
            found_npc_tp = true;
            EXPECT_EQ(act.teleport_position.kind, XoscPositionKind::kLane);
            EXPECT_EQ(act.teleport_position.road_id, 1);
            EXPECT_EQ(act.teleport_position.lane_id, -2);
            EXPECT_DOUBLE_EQ(act.teleport_position.s, 25.0);
        } else if (act.entity_ref == "NPC_CutIn" && act.kind == XoscActionKind::kSpeed) {
            found_npc_spd = true;
            EXPECT_DOUBLE_EQ(act.target_speed_mps, 12.0);
        }
    }
    EXPECT_TRUE(found_ego_tp);
    EXPECT_TRUE(found_ego_spd);
    EXPECT_TRUE(found_npc_tp);
    EXPECT_TRUE(found_npc_spd);

    // Story -> Act -> ManeuverGroup -> Maneuver -> Event -> LaneChangeAction + StartTrigger
    ASSERT_EQ(sc.storyboard.stories.size(), 1u);
    ASSERT_EQ(sc.storyboard.stories[0].acts.size(), 1u);
    const auto& act = sc.storyboard.stories[0].acts[0];
    ASSERT_EQ(act.maneuver_groups.size(), 1u);
    ASSERT_EQ(act.maneuver_groups[0].actors.size(), 1u);
    EXPECT_EQ(act.maneuver_groups[0].actors[0], "NPC_CutIn");
    ASSERT_EQ(act.maneuver_groups[0].maneuvers.size(), 1u);
    ASSERT_EQ(act.maneuver_groups[0].maneuvers[0].events.size(), 1u);

    const auto& ev = act.maneuver_groups[0].maneuvers[0].events[0];
    EXPECT_EQ(ev.name, "CutInEvent");
    ASSERT_EQ(ev.actions.size(), 1u);
    EXPECT_EQ(ev.actions[0].kind, XoscActionKind::kLaneChange);
    EXPECT_EQ(ev.actions[0].target_lane_id, -1);
    EXPECT_DOUBLE_EQ(ev.actions[0].dynamics.value, 1.0);

    ASSERT_EQ(ev.start_trigger.condition_groups.size(), 1u);
    ASSERT_EQ(ev.start_trigger.condition_groups[0].conditions.size(), 2u);
    EXPECT_EQ(ev.start_trigger.condition_groups[0].conditions[0].kind,
              ConditionKind::kSimulationTime);
    EXPECT_DOUBLE_EQ(ev.start_trigger.condition_groups[0].conditions[0].threshold, 0.12);
    EXPECT_EQ(ev.start_trigger.condition_groups[0].conditions[1].kind,
              ConditionKind::kRelativeDistance);
    EXPECT_EQ(ev.start_trigger.condition_groups[0].conditions[1].distance_type,
              RelativeDistanceType::kLongitudinal);
    EXPECT_DOUBLE_EQ(ev.start_trigger.condition_groups[0].conditions[1].threshold, 25.0);

    // Storyboard StopTrigger (2 OR groups: SimulationTime and Collision)
    ASSERT_EQ(sc.storyboard.stop_trigger.condition_groups.size(), 2u);
    EXPECT_EQ(sc.storyboard.stop_trigger.condition_groups[0].conditions[0].kind,
              ConditionKind::kSimulationTime);
    EXPECT_DOUBLE_EQ(sc.storyboard.stop_trigger.condition_groups[0].conditions[0].threshold, 2.0);
    EXPECT_EQ(sc.storyboard.stop_trigger.condition_groups[1].conditions[0].kind,
              ConditionKind::kCollision);

    // Verify parameter override substitution
    auto overridden = ParseXoscFile(CutInXoscPath(), {{"EgoSpeed", "15.5"}});
    ASSERT_TRUE(overridden.ok);
    bool checked_override = false;
    for (const auto& ia : overridden.scenario.storyboard.init_actions) {
        if (ia.entity_ref == "Ego" && ia.kind == XoscActionKind::kSpeed) {
            EXPECT_DOUBLE_EQ(ia.target_speed_mps, 15.5);
            checked_override = true;
        }
    }
    EXPECT_TRUE(checked_override);
}

// ===========================================================================
// 2. Execute cut_in_scenario.xosc inside ScenarioExecutor (0.0 -> 2.0 s)
// ===========================================================================

TEST(XoscParserTest, ExecutesCutInScenarioAt120msWithLaneChangeAndStopTrigger) {
    auto parsed = ParseXoscFile(CutInXoscPath());
    ASSERT_TRUE(parsed.ok);

    RoadNetwork road = RoadNetwork::BuildBuiltinStraightRoadV1();
    EcsWorld world;
    ScenarioExecutor exec;

    auto loaded = LoadIntoScenarioExecutor(parsed.scenario, exec, &world, &road);
    ASSERT_TRUE(loaded.ok) << (loaded.diagnostics.empty() ? "load failed"
                                                          : loaded.diagnostics.front().Format());
    EXPECT_EQ(world.AliveEntityCount(), 2u);

    EntityId ego_id = loaded.FindEntityId("Ego");
    EntityId npc_id = loaded.FindEntityId("NPC_CutIn");
    ASSERT_TRUE(ego_id.IsValid());
    ASSERT_TRUE(npc_id.IsValid());

    // Verify initial spawned transforms on builtin/straight_road_v1:
    // lane -1 center y = -1.75 m, lane -2 center y = -5.25 m.
    ASSERT_NE(world.Transforms().Get(ego_id), nullptr);
    ASSERT_NE(world.Transforms().Get(npc_id), nullptr);
    EXPECT_NEAR(world.Transforms().Get(ego_id)->pose.translation.x, 10.0f, 1e-4f);
    EXPECT_NEAR(world.Transforms().Get(ego_id)->pose.translation.y, -1.75f, 1e-4f);
    EXPECT_NEAR(world.Transforms().Get(npc_id)->pose.translation.x, 25.0f, 1e-4f);
    EXPECT_NEAR(world.Transforms().Get(npc_id)->pose.translation.y, -5.25f, 1e-4f);

    auto models = loaded.MotionModelMap();
    ASSERT_EQ(models.size(), 2u);

    StateSamplingService sampling(/*run_batch=*/1, /*max_ring_capacity=*/512);
    StateSamplePolicy eval_policy;
    eval_policy.mode = StateSamplingMode::kInterpolate;

    // Seed t = 0 state into StateSamplingService.
    for (const auto& kv : models) {
        auto s0 = kv.second->SampleAt(RationalTime(0, 1), eval_policy);
        sampling.RecordPointState(kv.first, RationalTime(0, 1), s0.pose, s0.velocity,
                                  s0.acceleration, Vec3f{}, 0.0f, 0.0f, DiscreteActorState{});
    }

    bool cut_in_fired = false;
    RationalTime cut_in_fire_time{};
    double cut_in_lag_ms = -1.0;
    bool stop_fired = false;
    RationalTime stop_fire_time{};

    // Step 0.01 s .. 2.00 s at 100 Hz (10 ms grid, hitting 120 ms and 2000 ms exactly).
    for (int step = 1; step <= 200; ++step) {
        RationalTime t = RationalTime::FromMilliseconds(step * 10);

        // Advance motion models and record authoritative history segments before Stage 06.
        for (const auto& kv : models) {
            MotionSegment seg = kv.second->AdvanceTo(t);
            ActorHistoryRecord rec;
            rec.run_batch = 1;
            rec.entity = kv.first;
            rec.segment = seg;
            sampling.RecordSegment(rec);
        }

        ScenarioEvalContext ctx;
        ctx.current_time = t;
        ctx.sampling = &sampling;
        ctx.sample_policy = eval_policy;

        ScenarioStepReport rep = exec.EvaluateStage06(ctx, models);
        ASSERT_EQ(rep.status, SimErrorCode::kOk) << rep.error;

        for (const auto& trig : rep.fired_triggers) {
            if (trig.trigger_name == "CutInEvent") {
                EXPECT_FALSE(cut_in_fired) << "CutInEvent should fire only once";
                cut_in_fired = true;
                cut_in_fire_time = trig.eval_time;
                ASSERT_FALSE(trig.action_results.empty());
                EXPECT_TRUE(trig.action_results[0].accepted);
                cut_in_lag_ms = trig.action_results[0].quantization_lag_ms;
            } else if (trig.trigger_name == "Storyboard::StopTrigger") {
                EXPECT_FALSE(stop_fired) << "StopTrigger should fire only once";
                stop_fired = true;
                stop_fire_time = trig.eval_time;
            }
        }

        // Before 120 ms, NPC stays strictly in lane -2 (y = -5.25 m).
        if (step < 12) {
            auto npc_st = models[npc_id]->SampleAt(t, eval_policy);
            EXPECT_NEAR(npc_st.pose.translation.y, -5.25f, 1e-4f);
        }
    }

    // Verify exact 120 ms cut-in trigger firing with 0 ms analytic quantization lag.
    ASSERT_TRUE(cut_in_fired);
    EXPECT_EQ(cut_in_fire_time, RationalTime::FromMilliseconds(120));
    EXPECT_DOUBLE_EQ(cut_in_lag_ms, 0.0);

    // Verify NPC lateral displacement (+3.5 m) into Ego's lane -1 (y = -1.75 m).
    auto npc_mid = models[npc_id]->SampleAt(RationalTime::FromMilliseconds(620), eval_policy);
    EXPECT_NEAR(npc_mid.pose.translation.y, -3.50f, 0.05f);  // Halfway at t = 0.12 + 0.50 s

    auto npc_end = models[npc_id]->SampleAt(RationalTime::FromMilliseconds(2000), eval_policy);
    EXPECT_NEAR(npc_end.pose.translation.y, -1.75f, 1e-3f);  // Centered in lane -1!
    EXPECT_NEAR(npc_end.pose.translation.x, 25.0f + 12.0f * 2.0f, 1e-2f);

    // Verify Ego continued at 10 m/s in lane -1.
    auto ego_end = models[ego_id]->SampleAt(RationalTime::FromMilliseconds(2000), eval_policy);
    EXPECT_NEAR(ego_end.pose.translation.x, 30.0f, 1e-2f);
    EXPECT_NEAR(ego_end.pose.translation.y, -1.75f, 1e-3f);

    // Verify StopTrigger activated at t = 2.0 s and marked Storyboard complete.
    ASSERT_TRUE(stop_fired);
    EXPECT_EQ(stop_fire_time, RationalTime::FromMilliseconds(2000));
    EXPECT_EQ(exec.GetStoryboardElementState("Storyboard"), StoryboardElementState::kComplete);
    EXPECT_EQ(exec.GetStoryboardElementState("CutInEvent"), StoryboardElementState::kComplete);
}

// ===========================================================================
// 3. Collision branch of StopTrigger fires immediately on Ego-NPC contact
// ===========================================================================

TEST(XoscParserTest, StopTriggerActivatesOnCollisionCondition) {
    auto parsed = ParseXoscFile(CutInXoscPath());
    ASSERT_TRUE(parsed.ok);

    ScenarioExecutor exec;
    auto loaded = LoadIntoScenarioExecutor(parsed.scenario, exec);
    ASSERT_TRUE(loaded.ok);
    auto models = loaded.MotionModelMap();

    ScenarioEvalContext ctx;
    ctx.current_time = RationalTime::FromMilliseconds(500);
    CollisionEvent contact;
    contact.entity_a = loaded.FindEntityId("Ego");
    contact.entity_b = loaded.FindEntityId("NPC_CutIn");
    contact.phase = CollisionPhase::kBegin;
    ctx.active_collisions.push_back(contact);

    auto rep = exec.EvaluateStage06(ctx, models);
    ASSERT_EQ(rep.status, SimErrorCode::kOk);

    bool stop_fired = false;
    for (const auto& t : rep.fired_triggers) {
        if (t.trigger_name == "Storyboard::StopTrigger") stop_fired = true;
    }
    EXPECT_TRUE(stop_fired);
    EXPECT_EQ(exec.GetStoryboardElementState("Storyboard"), StoryboardElementState::kComplete);
}

// ===========================================================================
// 4. All 6 Condition Kinds, All 4 Action Types, Pedestrian & WorldPosition
// ===========================================================================

TEST(XoscParserTest, ParsesAndExecutesAllSupportedConditionsAndActions) {
    const std::string xml = R"(<?xml version="1.0" encoding="UTF-8"?>
<OpenSCENARIO>
  <FileHeader revMajor="1" revMinor="2" date="2026-12-28T00:00:00" description="All features" author="test"/>
  <ParameterDeclarations>
    <ParameterDeclaration name="BaseSpeed" parameterType="double" value="8.0"/>
    <ParameterDeclaration name="BoostDelta" parameterType="double" value="4.0"/>
  </ParameterDeclarations>
  <RoadNetwork>
    <LogicFile filepath="builtin/straight_road_v1"/>
  </RoadNetwork>
  <Entities>
    <ScenarioObject name="Ego">
      <Vehicle name="ego" vehicleCategory="car">
        <BoundingBox>
          <Center x="0" y="0" z="0.75"/>
          <Dimensions width="1.9" length="4.5" height="1.5"/>
        </BoundingBox>
        <Performance maxSpeed="50" maxAcceleration="5" maxDeceleration="10"/>
      </Vehicle>
    </ScenarioObject>
    <ScenarioObject name="Pedestrian1">
      <Pedestrian name="walker" pedestrianCategory="pedestrian" mass="70.0">
        <BoundingBox>
          <Center x="0" y="0" z="0.9"/>
          <Dimensions width="0.5" length="0.5" height="1.8"/>
        </BoundingBox>
      </Pedestrian>
    </ScenarioObject>
    <ScenarioObject name="LeadCar">
      <Vehicle name="lead" vehicleCategory="car">
        <BoundingBox>
          <Center x="0" y="0" z="0.75"/>
          <Dimensions width="1.8" length="4.2" height="1.4"/>
        </BoundingBox>
      </Vehicle>
    </ScenarioObject>
  </Entities>
  <Storyboard>
    <Init>
      <Actions>
        <Private entityRef="Ego">
          <PrivateAction>
            <TeleportAction>
              <Position>
                <WorldPosition x="0.0" y="0.0" z="0.0" h="0.0" p="0.0" r="0.0"/>
              </Position>
            </TeleportAction>
          </PrivateAction>
          <PrivateAction>
            <LongitudinalAction>
              <SpeedAction>
                <SpeedActionDynamics dynamicsShape="step" value="0.0" dynamicsDimension="time"/>
                <SpeedActionTarget>
                  <AbsoluteTargetSpeed value="${$BaseSpeed + $BoostDelta}"/>
                </SpeedActionTarget>
              </SpeedAction>
            </LongitudinalAction>
          </PrivateAction>
        </Private>
        <Private entityRef="Pedestrian1">
          <PrivateAction>
            <TeleportAction>
              <Position>
                <WorldPosition x="30.0" y="-4.0" z="0.0" h="1.5707963"/>
              </Position>
            </TeleportAction>
          </PrivateAction>
          <PrivateAction>
            <LongitudinalAction>
              <SpeedAction>
                <SpeedActionDynamics dynamicsShape="step" value="0.0" dynamicsDimension="time"/>
                <SpeedActionTarget>
                  <AbsoluteTargetSpeed value="1.5"/>
                </SpeedActionTarget>
              </SpeedAction>
            </LongitudinalAction>
          </PrivateAction>
        </Private>
        <Private entityRef="LeadCar">
          <PrivateAction>
            <TeleportAction>
              <Position>
                <WorldPosition x="15.0" y="0.0" z="0.0" h="0.0"/>
              </Position>
            </TeleportAction>
          </PrivateAction>
          <PrivateAction>
            <LongitudinalAction>
              <SpeedAction>
                <SpeedActionDynamics dynamicsShape="step" value="0.0" dynamicsDimension="time"/>
                <SpeedActionTarget>
                  <AbsoluteTargetSpeed value="4.0"/>
                </SpeedActionTarget>
              </SpeedAction>
            </LongitudinalAction>
          </PrivateAction>
        </Private>
      </Actions>
    </Init>
    <Story name="MainStory">
      <Act name="MainAct">
        <ManeuverGroup name="EgoGroup" maximumExecutionCount="1">
          <Actors selectTriggeringEntities="false">
            <EntityRef entityRef="Ego"/>
          </Actors>
          <Maneuver name="EgoBrake">
            <Event name="TtcBrakeEvent" priority="overwrite">
              <Action name="BrakeAction">
                <PrivateAction>
                  <LongitudinalAction>
                    <SpeedAction>
                      <SpeedActionDynamics dynamicsShape="linear" value="0.5" dynamicsDimension="time"/>
                      <SpeedActionTarget>
                        <AbsoluteTargetSpeed value="2.0"/>
                      </SpeedActionTarget>
                    </SpeedAction>
                  </LongitudinalAction>
                </PrivateAction>
              </Action>
              <StartTrigger>
                <ConditionGroup>
                  <Condition name="SpeedAbove10" delay="0.0" conditionEdge="none">
                    <ByEntityCondition>
                      <TriggeringEntities triggeringEntitiesRule="any">
                        <EntityRef entityRef="Ego"/>
                      </TriggeringEntities>
                      <EntityCondition>
                        <SpeedCondition value="10.0" rule="greaterThan"/>
                      </EntityCondition>
                    </ByEntityCondition>
                  </Condition>
                  <Condition name="TtcUnder2s" delay="0.0" conditionEdge="rising">
                    <ByEntityCondition>
                      <TriggeringEntities triggeringEntitiesRule="any">
                        <EntityRef entityRef="Ego"/>
                      </TriggeringEntities>
                      <EntityCondition>
                        <TimeToCollisionCondition value="2.0" freespace="false" rule="lessThan">
                          <TimeToCollisionConditionTarget>
                            <EntityRef entityRef="LeadCar"/>
                          </TimeToCollisionConditionTarget>
                        </TimeToCollisionCondition>
                      </EntityCondition>
                    </ByEntityCondition>
                  </Condition>
                </ConditionGroup>
              </StartTrigger>
            </Event>
          </Maneuver>
        </ManeuverGroup>
        <ManeuverGroup name="PedGroup" maximumExecutionCount="1">
          <Actors selectTriggeringEntities="false">
            <EntityRef entityRef="Pedestrian1"/>
          </Actors>
          <Maneuver name="PedCross">
            <Event name="PedTrajEvent" priority="overwrite">
              <Action name="FollowCrosswalk">
                <PrivateAction>
                  <RoutingAction>
                    <FollowTrajectoryAction>
                      <Trajectory name="CrosswalkTraj" closed="false">
                        <Shape>
                          <Polyline>
                            <Vertex time="0.2">
                              <Position><WorldPosition x="30.0" y="-4.0" z="0.0" h="1.5707963"/></Position>
                            </Vertex>
                            <Vertex time="1.2">
                              <Position><WorldPosition x="30.0" y="2.0" z="0.0" h="1.5707963"/></Position>
                            </Vertex>
                          </Polyline>
                        </Shape>
                      </Trajectory>
                      <TimeReference>
                        <Timing domainAbsoluteRelative="absolute" scale="1.0" offset="0.0"/>
                      </TimeReference>
                      <TrajectoryFollowingMode followingMode="position"/>
                    </FollowTrajectoryAction>
                  </RoutingAction>
                </PrivateAction>
              </Action>
              <StartTrigger>
                <ConditionGroup>
                  <Condition name="AfterBrakeComplete" delay="0.05" conditionEdge="rising">
                    <ByValueCondition>
                      <StoryboardElementStateCondition storyboardElementType="event"
                                                       storyboardElementRef="TtcBrakeEvent"
                                                       state="completeState"/>
                    </ByValueCondition>
                  </Condition>
                </ConditionGroup>
              </StartTrigger>
            </Event>
          </Maneuver>
        </ManeuverGroup>
        <ManeuverGroup name="LeadGroup" maximumExecutionCount="1">
          <Actors selectTriggeringEntities="false">
            <EntityRef entityRef="LeadCar"/>
          </Actors>
          <Maneuver name="LeadTeleport">
            <Event name="TeleportLeadEvent" priority="overwrite">
              <Action name="TeleportAhead">
                <PrivateAction>
                  <TeleportAction>
                    <Position><WorldPosition x="80.0" y="0.0" z="0.0" h="0.0"/></Position>
                  </TeleportAction>
                </PrivateAction>
              </Action>
              <StartTrigger>
                <ConditionGroup>
                  <Condition name="At1s" delay="0.0" conditionEdge="rising">
                    <ByValueCondition>
                      <SimulationTimeCondition value="1.0" rule="greaterOrEqual"/>
                    </ByValueCondition>
                  </Condition>
                </ConditionGroup>
              </StartTrigger>
            </Event>
          </Maneuver>
        </ManeuverGroup>
        <StartTrigger/>
      </Act>
    </Story>
    <StopTrigger/>
  </Storyboard>
</OpenSCENARIO>
)";

    auto parsed = ParseXoscString(xml);
    ASSERT_TRUE(parsed.ok) << (parsed.diagnostics.empty() ? "" : parsed.diagnostics[0].Format());
    ASSERT_EQ(parsed.scenario.entities.size(), 3u);
    EXPECT_EQ(parsed.scenario.FindEntity("Pedestrian1")->kind, XoscEntityKind::kPedestrian);

    ScenarioExecutor exec;
    auto loaded = LoadIntoScenarioExecutor(parsed.scenario, exec);
    ASSERT_TRUE(loaded.ok);
    EXPECT_DOUBLE_EQ(loaded.bindings["Ego"].initial_speed_mps, 12.0);  // ${8.0 + 4.0}
    EXPECT_EQ(loaded.bindings["Pedestrian1"].recommended_model, MotionModelKind::kTrajectory);
    EXPECT_EQ(loaded.bindings["LeadCar"].recommended_model, MotionModelKind::kKinematic);

    auto models = loaded.MotionModelMap();
    StateSamplingService sampling(1, 256);
    StateSamplePolicy policy;
    policy.mode = StateSamplingMode::kInterpolate;

    // Seed t = 0: Ego at x=0 (12 m/s), LeadCar at x=15 (4 m/s) -> closing=8 m/s, TTC=15/8=1.875 s < 2.0 s!
    for (const auto& kv : models) {
        auto s0 = kv.second->SampleAt(RationalTime(0, 1), policy);
        sampling.RecordPointState(kv.first, RationalTime(0, 1), s0.pose, s0.velocity,
                                  s0.acceleration, Vec3f{}, 0.0f, 0.0f, DiscreteActorState{});
    }

    bool brake_fired = false;
    bool ped_traj_fired = false;
    RationalTime ped_fire_time{};
    bool lead_teleported = false;

    for (int step = 1; step <= 120; ++step) {
        RationalTime t = RationalTime::FromMilliseconds(step * 10);
        for (const auto& kv : models) {
            MotionSegment seg = kv.second->AdvanceTo(t);
            ActorHistoryRecord rec;
            rec.run_batch = 1;
            rec.entity = kv.first;
            rec.segment = seg;
            sampling.RecordSegment(rec);
        }
        ScenarioEvalContext ctx;
        ctx.current_time = t;
        ctx.sampling = &sampling;
        ctx.sample_policy = policy;
        auto rep = exec.EvaluateStage06(ctx, models);
        ASSERT_EQ(rep.status, SimErrorCode::kOk);
        for (const auto& tr : rep.fired_triggers) {
            if (tr.trigger_name == "TtcBrakeEvent") brake_fired = true;
            if (tr.trigger_name == "PedTrajEvent") {
                ped_traj_fired = true;
                ped_fire_time = tr.eval_time;
            }
            if (tr.trigger_name == "TeleportLeadEvent") lead_teleported = true;
        }
    }

    EXPECT_TRUE(brake_fired);
    EXPECT_TRUE(ped_traj_fired);
    // TtcBrakeEvent fires at 10 ms with 500 ms duration -> completes at 510 ms + 50 ms delay = 560 ms!
    EXPECT_EQ(ped_fire_time, RationalTime::FromMilliseconds(560));
    EXPECT_TRUE(lead_teleported);

    // Ego slowed down to ~2 m/s
    auto ego_end = models[loaded.FindEntityId("Ego")]->SampleAt(
        RationalTime::FromMilliseconds(1200), policy);
    EXPECT_NEAR(ego_end.velocity.Length(), 2.0f, 0.1f);

    // Pedestrian followed trajectory to y = +2.0 m at t = 1.2 s
    auto ped_end = models[loaded.FindEntityId("Pedestrian1")]->SampleAt(
        RationalTime::FromMilliseconds(1200), policy);
    EXPECT_NEAR(ped_end.pose.translation.y, 2.0f, 0.05f);

    // LeadCar teleported to x = 80.0 m at t = 1.0 s and moved +0.2s * 4 m/s = 80.8 m
    auto lead_end = models[loaded.FindEntityId("LeadCar")]->SampleAt(
        RationalTime::FromMilliseconds(1200), policy);
    EXPECT_GE(lead_end.pose.translation.x, 80.0f);
}

// ===========================================================================
// 5. Negative Tests: Strict Unsupported Action & Condition Diagnostics
// ===========================================================================

TEST(XoscParserTest, RejectsUnsupportedActionWithExplicitEntityActionReasonDiagnostic) {
    const std::string bad_action_xml = R"(<?xml version="1.0" encoding="UTF-8"?>
<OpenSCENARIO>
  <FileHeader revMajor="1" revMinor="2" date="2026-12-28T00:00:00" description="Bad action" author="test"/>
  <Entities>
    <ScenarioObject name="NPC_CutIn">
      <Vehicle name="npc" vehicleCategory="car"/>
    </ScenarioObject>
  </Entities>
  <Storyboard>
    <Init><Actions/></Init>
    <Story name="S">
      <Act name="A">
        <ManeuverGroup name="MG" maximumExecutionCount="1">
          <Actors selectTriggeringEntities="false">
            <EntityRef entityRef="NPC_CutIn"/>
          </Actors>
          <Maneuver name="M">
            <Event name="BadEvent" priority="overwrite">
              <Action name="UnsupportedAct">
                <PrivateAction>
                  <CustomUnsupportedAction foo="bar"/>
                </PrivateAction>
              </Action>
              <StartTrigger/>
            </Event>
          </Maneuver>
        </ManeuverGroup>
        <StartTrigger/>
      </Act>
    </Story>
    <StopTrigger/>
  </Storyboard>
</OpenSCENARIO>
)";

    auto res = ParseXoscString(bad_action_xml);
    EXPECT_FALSE(res.ok);
    ASSERT_FALSE(res.diagnostics.empty());

    const auto& d = res.diagnostics.front();
    EXPECT_EQ(d.entity, "NPC_CutIn");
    EXPECT_EQ(d.action_or_condition, "CustomUnsupportedAction");
    EXPECT_NE(d.reason.find("Unsupported"), std::string::npos);
    EXPECT_NE(d.Format().find("NPC_CutIn"), std::string::npos);
    EXPECT_NE(d.Format().find("CustomUnsupportedAction"), std::string::npos);
}

TEST(XoscParserTest, RejectsUnsupportedConditionAndUntimedTrajectory) {
    const std::string bad_cond_xml = R"(<?xml version="1.0" encoding="UTF-8"?>
<OpenSCENARIO>
  <FileHeader revMajor="1" revMinor="2" date="2026-12-28T00:00:00" description="Bad cond" author="test"/>
  <Entities>
    <ScenarioObject name="Ego">
      <Vehicle name="ego" vehicleCategory="car"/>
    </ScenarioObject>
  </Entities>
  <Storyboard>
    <Init><Actions/></Init>
    <Story name="S">
      <Act name="A">
        <ManeuverGroup name="MG" maximumExecutionCount="1">
          <Actors selectTriggeringEntities="false">
            <EntityRef entityRef="Ego"/>
          </Actors>
          <Maneuver name="M">
            <Event name="Ev1" priority="overwrite">
              <Action name="Act1">
                <PrivateAction>
                  <RoutingAction>
                    <FollowTrajectoryAction>
                      <Trajectory name="UntimedTraj" closed="false">
                        <Shape>
                          <Polyline>
                            <Vertex time="1.0">
                              <Position><WorldPosition x="10" y="0" z="0"/></Position>
                            </Vertex>
                          </Polyline>
                        </Shape>
                      </Trajectory>
                      <TimeReference><None/></TimeReference>
                      <TrajectoryFollowingMode followingMode="position"/>
                    </FollowTrajectoryAction>
                  </RoutingAction>
                </PrivateAction>
              </Action>
              <StartTrigger>
                <ConditionGroup>
                  <Condition name="ReachPos" delay="0" conditionEdge="rising">
                    <ByEntityCondition>
                      <TriggeringEntities triggeringEntitiesRule="any">
                        <EntityRef entityRef="Ego"/>
                      </TriggeringEntities>
                      <EntityCondition>
                        <ReachPositionCondition tolerance="1.0">
                          <Position><WorldPosition x="50" y="0" z="0"/></Position>
                        </ReachPositionCondition>
                      </EntityCondition>
                    </ByEntityCondition>
                  </Condition>
                </ConditionGroup>
              </StartTrigger>
            </Event>
          </Maneuver>
        </ManeuverGroup>
        <StartTrigger/>
      </Act>
    </Story>
    <StopTrigger/>
  </Storyboard>
</OpenSCENARIO>
)";

    auto res = ParseXoscString(bad_cond_xml);
    EXPECT_FALSE(res.ok);
    ASSERT_GE(res.diagnostics.size(), 2u);

    bool saw_traj_diag = false;
    bool saw_cond_diag = false;
    for (const auto& d : res.diagnostics) {
        if (d.entity == "Ego" && d.action_or_condition == "FollowTrajectoryAction") {
            saw_traj_diag = true;
            EXPECT_FALSE(d.reason.empty());
        }
        if (d.entity == "Ego" && d.action_or_condition == "ReachPositionCondition") {
            saw_cond_diag = true;
            EXPECT_NE(d.reason.find("Unsupported"), std::string::npos);
        }
    }
    EXPECT_TRUE(saw_traj_diag);
    EXPECT_TRUE(saw_cond_diag);
}

// ===========================================================================
// 6. Validate examples/map01_cut_in/run.yaml 4-file YAML bundle via ConfigLoader
// ===========================================================================

TEST(XoscParserTest, LoadsMap01CutInYamlBundleCleanlyViaConfigLoader) {
    auto res = LoadEffectiveConfig(Map01RunYamlPath());
    ASSERT_TRUE(res.ok) << (res.diagnostics.empty() ? "config load failed"
                                                    : res.diagnostics.front().message);
    EXPECT_TRUE(res.diagnostics.empty());
    EXPECT_TRUE(res.config.IsFrozen());

    EXPECT_EQ(res.config.run.map_package, "builtin/straight_road_v1");
    EXPECT_EQ(res.config.run.scene, "examples/cut_in_scenario.xosc");
    EXPECT_EQ(res.config.rig.ego.speed_mps, 10.0);
    EXPECT_EQ(res.config.rig.ego.dynamics_hz, 100.0);

    // 3 cameras (front perspective + left/right fisheye) + chassis + LiDAR = 5 sensors.
    ASSERT_EQ(res.config.sensors.sensors.size(), 5u);

    const SensorConfig* chassis = res.config.FindSensor("chassis");
    const SensorConfig* front = res.config.FindSensor("front_cam");
    const SensorConfig* left = res.config.FindSensor("left_fisheye");
    const SensorConfig* right = res.config.FindSensor("right_fisheye");
    const SensorConfig* lidar = res.config.FindSensor("roof_lidar");
    ASSERT_NE(chassis, nullptr);
    ASSERT_NE(front, nullptr);
    ASSERT_NE(left, nullptr);
    ASSERT_NE(right, nullptr);
    ASSERT_NE(lidar, nullptr);

    EXPECT_EQ(chassis->type, SensorType::kChassis);
    EXPECT_EQ(front->type, SensorType::kCamera);
    EXPECT_EQ(front->projection, CameraProjection::kPinhole);
    EXPECT_EQ(left->type, SensorType::kCamera);
    EXPECT_EQ(left->projection, CameraProjection::kFisheye);
    EXPECT_EQ(right->type, SensorType::kCamera);
    EXPECT_EQ(right->projection, CameraProjection::kFisheye);
    EXPECT_EQ(lidar->type, SensorType::kLidar);

    // Confirm the referenced .xosc file in run.yaml parses cleanly!
    auto scene_path = (SourceRoot() / res.config.run.scene).string();
    auto xosc_res = ParseXoscFile(scene_path);
    EXPECT_TRUE(xosc_res.ok);
}

// ===========================================================================
// 7. Regression Tests: Trigger-Time Relative Targets, Relative Trajectory at t>0,
//    Act+Event Cascade Rising Edge, and Esmini Missing LogicFile / Collisions
// ===========================================================================

TEST(XoscParserTest, EvaluatesRelativeSpeedAtTriggerTimeRelativeTrajectoryAndActEventCascade) {
    const std::string xml = R"(<?xml version="1.0" encoding="UTF-8"?>
<OpenSCENARIO>
  <FileHeader revMajor="1" revMinor="2" date="2026-12-29T00:00:00" description="Runtime semantics" author="test"/>
  <Entities>
    <ScenarioObject name="Ego">
      <Vehicle name="ego" vehicleCategory="car"/>
    </ScenarioObject>
    <ScenarioObject name="Follower">
      <Vehicle name="follower" vehicleCategory="car"/>
    </ScenarioObject>
    <ScenarioObject name="Mover">
      <Pedestrian name="mover" pedestrianCategory="pedestrian" mass="75"/>
    </ScenarioObject>
  </Entities>
  <Storyboard>
    <Init>
      <Actions>
        <Private entityRef="Ego">
          <PrivateAction>
            <TeleportAction><Position><WorldPosition x="0.0" y="0.0" z="0.0" h="0.0"/></Position></TeleportAction>
          </PrivateAction>
          <PrivateAction>
            <LongitudinalAction>
              <SpeedAction>
                <SpeedActionDynamics dynamicsShape="step" value="0.0" dynamicsDimension="time"/>
                <SpeedActionTarget><AbsoluteTargetSpeed value="10.0"/></SpeedActionTarget>
              </SpeedAction>
            </LongitudinalAction>
          </PrivateAction>
        </Private>
        <Private entityRef="Follower">
          <PrivateAction>
            <TeleportAction><Position><WorldPosition x="-15.0" y="0.0" z="0.0" h="0.0"/></Position></TeleportAction>
          </PrivateAction>
          <PrivateAction>
            <LongitudinalAction>
              <SpeedAction>
                <SpeedActionDynamics dynamicsShape="step" value="0.0" dynamicsDimension="time"/>
                <SpeedActionTarget><AbsoluteTargetSpeed value="10.0"/></SpeedActionTarget>
              </SpeedAction>
            </LongitudinalAction>
          </PrivateAction>
        </Private>
        <Private entityRef="Mover">
          <PrivateAction>
            <TeleportAction><Position><WorldPosition x="20.0" y="0.0" z="0.0" h="0.0"/></Position></TeleportAction>
          </PrivateAction>
          <PrivateAction>
            <LongitudinalAction>
              <SpeedAction>
                <SpeedActionDynamics dynamicsShape="step" value="0.0" dynamicsDimension="time"/>
                <SpeedActionTarget><AbsoluteTargetSpeed value="0.0"/></SpeedActionTarget>
              </SpeedAction>
            </LongitudinalAction>
          </PrivateAction>
        </Private>
      </Actions>
    </Init>
    <Story name="RuntimeStory">
      <Act name="EgoAccelAct">
        <ManeuverGroup name="EgoMG" maximumExecutionCount="1">
          <Actors selectTriggeringEntities="false"><EntityRef entityRef="Ego"/></Actors>
          <Maneuver name="EgoM">
            <Event name="EgoAccelerates" priority="overwrite">
              <Action name="AccelTo20">
                <PrivateAction>
                  <LongitudinalAction>
                    <SpeedAction>
                      <SpeedActionDynamics dynamicsShape="linear" value="0.5" dynamicsDimension="time"/>
                      <SpeedActionTarget><AbsoluteTargetSpeed value="20.0"/></SpeedActionTarget>
                    </SpeedAction>
                  </LongitudinalAction>
                </PrivateAction>
              </Action>
              <StartTrigger>
                <ConditionGroup>
                  <Condition name="At0p1" delay="0.0" conditionEdge="rising">
                    <ByValueCondition><SimulationTimeCondition value="0.1" rule="greaterOrEqual"/></ByValueCondition>
                  </Condition>
                </ConditionGroup>
              </StartTrigger>
            </Event>
          </Maneuver>
        </ManeuverGroup>
        <StartTrigger/>
      </Act>
      <Act name="DelayedCascadeAct">
        <ManeuverGroup name="FollowerMG" maximumExecutionCount="1">
          <Actors selectTriggeringEntities="false"><EntityRef entityRef="Follower"/></Actors>
          <Maneuver name="FollowerM">
            <Event name="MatchEgoSpeedPlus2" priority="overwrite">
              <Action name="RelSpeed">
                <PrivateAction>
                  <LongitudinalAction>
                    <SpeedAction>
                      <SpeedActionDynamics dynamicsShape="linear" value="12.0" dynamicsDimension="rate"/>
                      <SpeedActionTarget>
                        <RelativeTargetSpeed entityRef="Ego" value="2.0" speedTargetValueType="delta"/>
                      </SpeedActionTarget>
                    </SpeedAction>
                  </LongitudinalAction>
                </PrivateAction>
              </Action>
              <StartTrigger>
                <ConditionGroup>
                  <Condition name="At1p0Rising" delay="0.0" conditionEdge="rising">
                    <ByValueCondition><SimulationTimeCondition value="1.0" rule="greaterOrEqual"/></ByValueCondition>
                  </Condition>
                </ConditionGroup>
              </StartTrigger>
            </Event>
          </Maneuver>
        </ManeuverGroup>
        <ManeuverGroup name="MoverMG" maximumExecutionCount="1">
          <Actors selectTriggeringEntities="false"><EntityRef entityRef="Mover"/></Actors>
          <Maneuver name="MoverM">
            <Event name="RelativeTrajAt1s" priority="overwrite">
              <Action name="RelTraj">
                <PrivateAction>
                  <RoutingAction>
                    <FollowTrajectoryAction>
                      <Trajectory name="RelCross" closed="false">
                        <Shape>
                          <Polyline>
                            <Vertex time="0.0"><Position><WorldPosition x="20.0" y="0.0" z="0.0" h="1.5707963"/></Position></Vertex>
                            <Vertex time="0.5"><Position><WorldPosition x="20.0" y="5.0" z="0.0" h="1.5707963"/></Position></Vertex>
                          </Polyline>
                        </Shape>
                      </Trajectory>
                      <TimeReference>
                        <Timing domainAbsoluteRelative="relative" scale="1.0" offset="0.0"/>
                      </TimeReference>
                      <TrajectoryFollowingMode followingMode="position"/>
                    </FollowTrajectoryAction>
                  </RoutingAction>
                </PrivateAction>
              </Action>
              <StartTrigger>
                <ConditionGroup>
                  <Condition name="MoverAt1p0Rising" delay="0.0" conditionEdge="rising">
                    <ByValueCondition><SimulationTimeCondition value="1.0" rule="greaterOrEqual"/></ByValueCondition>
                  </Condition>
                </ConditionGroup>
              </StartTrigger>
            </Event>
          </Maneuver>
        </ManeuverGroup>
        <StartTrigger>
          <ConditionGroup>
            <Condition name="ActStartsAt1p0" delay="0.0" conditionEdge="rising">
              <ByValueCondition><SimulationTimeCondition value="1.0" rule="greaterOrEqual"/></ByValueCondition>
            </Condition>
          </ConditionGroup>
        </StartTrigger>
      </Act>
    </Story>
    <StopTrigger/>
  </Storyboard>
</OpenSCENARIO>)";

    EsminiCompatibleAdapter adapter;
    ASSERT_EQ(adapter.InitFromString(xml), SimErrorCode::kOk);

    // Step to t = 2.5 s in 20 ms steps.
    for (int i = 0; i < 125; ++i) {
        ASSERT_EQ(adapter.Step(0.02), SimErrorCode::kOk);
    }

    // 1. Act+Event simultaneous cascade at t=1.0s preserved rising edge AND evaluated
    //    RelativeTargetSpeed against Ego's LIVE speed (20 m/s, NOT initial 10 m/s) -> 22 m/s!
    auto follower = adapter.GetObjectStateByName("Follower");
    ASSERT_TRUE(follower.has_value());
    EXPECT_NEAR(follower->speed, 22.0, 0.25)
        << "RelativeTargetSpeed must evaluate live Ego speed (20 + 2 = 22 m/s) at t=1.0s";

    // 2. Relative FollowTrajectoryAction triggered at t=1.0s shifted waypoints to [1.0s, 1.5s],
    //    so Mover moved from y=0 to y>=5.0 (NOT dropped!).
    auto mover = adapter.GetObjectStateByName("Mover");
    ASSERT_TRUE(mover.has_value());
    EXPECT_GE(mover->y, 4.9)
        << "Relative trajectory triggered at t=1.0s must shift waypoint times by +1.0s";
}

TEST(XoscParserTest, EsminiAdapterRejectsMissingLogicFileAndEvaluatesInjectedCollisions) {
    // 1. Missing explicit LogicFile .xodr MUST return kMapAssetMissing (no silent fallback!).
    const std::string missing_map_xml = R"(<?xml version="1.0" encoding="UTF-8"?>
<OpenSCENARIO>
  <FileHeader revMajor="1" revMinor="2" date="2026-12-29T00:00:00" description="Missing map" author="test"/>
  <RoadNetwork>
    <LogicFile filepath="definitely_missing_road_999.xodr"/>
  </RoadNetwork>
  <Entities>
    <ScenarioObject name="Ego"><Vehicle name="ego" vehicleCategory="car"/></ScenarioObject>
  </Entities>
  <Storyboard>
    <Init><Actions/></Init>
    <StopTrigger/>
  </Storyboard>
</OpenSCENARIO>)";
    EsminiCompatibleAdapter bad_adapter;
    EXPECT_EQ(bad_adapter.InitFromString(missing_map_xml), SimErrorCode::kMapAssetMissing);
    EXPECT_FALSE(bad_adapter.GetDiagnostics().empty());

    // 2. Collision injection into EsminiCompatibleAdapter triggers CollisionCondition StopTrigger.
    const std::string col_xml = R"(<?xml version="1.0" encoding="UTF-8"?>
<OpenSCENARIO>
  <FileHeader revMajor="1" revMinor="2" date="2026-12-29T00:00:00" description="Collision stop" author="test"/>
  <Entities>
    <ScenarioObject name="Ego"><Vehicle name="ego" vehicleCategory="car"/></ScenarioObject>
    <ScenarioObject name="Target"><Vehicle name="tgt" vehicleCategory="car"/></ScenarioObject>
  </Entities>
  <Storyboard>
    <Init><Actions/></Init>
    <StopTrigger>
      <ConditionGroup>
        <Condition name="StopOnHit" delay="0.0" conditionEdge="rising">
          <ByEntityCondition>
            <TriggeringEntities triggeringEntitiesRule="any"><EntityRef entityRef="Ego"/></TriggeringEntities>
            <EntityCondition>
              <CollisionCondition><EntityRef entityRef="Target"/></CollisionCondition>
            </EntityCondition>
          </ByEntityCondition>
        </Condition>
      </ConditionGroup>
    </StopTrigger>
  </Storyboard>
</OpenSCENARIO>)";
    EsminiCompatibleAdapter col_adapter;
    ASSERT_EQ(col_adapter.InitFromString(col_xml), SimErrorCode::kOk);
    ASSERT_EQ(col_adapter.Step(0.05), SimErrorCode::kOk);
    EXPECT_FALSE(col_adapter.IsQuitRequested());

    auto ego_st = col_adapter.GetObjectStateByName("Ego");
    auto tgt_st = col_adapter.GetObjectStateByName("Target");
    ASSERT_TRUE(ego_st.has_value() && tgt_st.has_value());
    CollisionEvent ev;
    ev.entity_a = ego_st->entity_id;
    ev.entity_b = tgt_st->entity_id;
    ev.phase = CollisionPhase::kBegin;
    col_adapter.SetActiveCollisions({ev});
    ASSERT_EQ(col_adapter.Step(0.05), SimErrorCode::kOk);
    EXPECT_TRUE(col_adapter.IsQuitRequested());
}

