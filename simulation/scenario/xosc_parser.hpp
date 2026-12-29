#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "engine/core/math/math_types.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"
#include "simulation/road/road_network.hpp"
#include "simulation/scenario/scenario_executor.hpp"
#include "simulation/world/ecs_world.hpp"

namespace gs {

// ---------------------------------------------------------------------------
// OpenSCENARIO 1.x Diagnostics (Strict Unsupported-Feature Validation)
// ---------------------------------------------------------------------------

struct XoscDiagnostic {
    SimErrorCode code = SimErrorCode::kInvalidArgument;
    std::string entity;               // Entity name or owning scope (e.g. "NPC_CutIn", "Storyboard")
    std::string action_or_condition;  // Action/Condition/Element tag or identifier
    std::string reason;               // Explicit explanation of why it failed / is unsupported
    std::string xml_path;             // Optional hierarchical XML path

    std::string Format() const;
};

// ---------------------------------------------------------------------------
// OpenSCENARIO 1.x Parsed Representation
// ---------------------------------------------------------------------------

struct XoscFileHeader {
    uint32_t rev_major = 1;
    uint32_t rev_minor = 2;
    std::string date;
    std::string description;
    std::string author;
};

struct XoscParameter {
    std::string name;
    std::string parameter_type = "string";
    std::string value;
};

struct XoscRoadNetwork {
    std::string logic_file;
    std::string scene_graph_file;
};

enum class XoscEntityKind : uint8_t {
    kVehicle = 0,
    kPedestrian = 1,
    kMiscObject = 2,
};

struct XoscBoundingBox {
    Vec3f center{0.0f, 0.0f, 0.75f};
    double length_m = 4.5;
    double width_m = 1.9;
    double height_m = 1.5;

    Vec3f HalfExtents() const {
        return {
            static_cast<float>(length_m * 0.5),
            static_cast<float>(width_m * 0.5),
            static_cast<float>(height_m * 0.5),
        };
    }
};

struct XoscPerformance {
    double max_speed_mps = 50.0;
    double max_acceleration_mps2 = 5.0;
    double max_deceleration_mps2 = 10.0;
};

struct XoscEntity {
    std::string name;
    XoscEntityKind kind = XoscEntityKind::kVehicle;
    std::string object_name;
    std::string category;
    double mass_kg = 1500.0;
    XoscBoundingBox bounding_box{};
    XoscPerformance performance{};
    bool is_ego = false;
    std::map<std::string, std::string> properties;
};

enum class XoscPositionKind : uint8_t {
    kWorld = 0,
    kLane = 1,
    kRoad = 2,
};

struct XoscOrientation {
    bool specified = false;
    bool is_relative = true;  // true = "relative", false = "absolute"
    double h = 0.0;           // heading (yaw), rad
    double p = 0.0;           // pitch, rad
    double r = 0.0;           // roll, rad
};

struct XoscPosition {
    XoscPositionKind kind = XoscPositionKind::kWorld;

    // WorldPosition
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double h = 0.0;
    double p = 0.0;
    double r = 0.0;

    // LanePosition / RoadPosition
    int64_t road_id = 1;
    int32_t lane_id = -1;
    double s = 0.0;
    double offset = 0.0;  // LanePosition/@offset or RoadPosition/@t
    XoscOrientation orientation{};
};

struct XoscTransitionDynamics {
    std::string dynamics_shape = "linear";     // step, linear, cubic, sinusoidal
    std::string dynamics_dimension = "time";   // time, distance, rate
    double value = 0.0;
};

struct XoscTrajectoryVertex {
    double time_s = 0.0;
    XoscPosition position{};
};

enum class XoscActionKind : uint8_t {
    kTeleport = 0,
    kSpeed = 1,
    kLaneChange = 2,
    kLaneOffset = 3,
    kFollowTrajectory = 4,
};

struct XoscAction {
    std::string name;
    std::string entity_ref;  // Target entity (populated for Init/Private or ManeuverGroup actors)
    XoscActionKind kind = XoscActionKind::kSpeed;

    // TeleportAction
    XoscPosition teleport_position{};

    // SpeedAction
    XoscTransitionDynamics dynamics{};
    bool is_relative_speed = false;
    std::string speed_ref_entity;
    std::string relative_speed_type = "delta";  // "delta" or "factor"
    double target_speed_mps = 0.0;

    // LaneChangeAction
    bool is_relative_lane = false;
    std::string lane_ref_entity;
    int32_t target_lane_id = -1;       // Absolute target lane ID
    int32_t relative_lane_delta = 0;   // Relative lane delta
    double target_lane_offset_m = 0.0;

    // LaneOffsetAction
    bool is_relative_lane_offset = false;
    std::string lane_offset_ref_entity;
    double lane_offset_m = 0.0;
    double max_lateral_acc = 2.0;

    // FollowTrajectoryAction
    std::string trajectory_name;
    bool trajectory_closed = false;
    bool timing_relative = true;
    double timing_scale = 1.0;
    double timing_offset_s = 0.0;
    std::string following_mode = "position";
    std::vector<XoscTrajectoryVertex> trajectory_vertices;
};

struct XoscCondition {
    std::string name;
    ConditionKind kind = ConditionKind::kSimulationTime;
    ComparisonRule rule = ComparisonRule::kGreaterOrEqual;
    ConditionEdge edge = ConditionEdge::kRising;
    double delay_s = 0.0;

    // Triggering entity (for ByEntityCondition) and target entity
    std::vector<std::string> triggering_entities;
    std::string triggering_entities_rule = "any";  // "any" or "all"
    std::string target_entity_ref;

    // Parameters
    double threshold = 0.0;
    RelativeDistanceType distance_type = RelativeDistanceType::kEuclidean;
    bool freespace = false;
    bool collision_check_interval = false;
    std::string collision_by_type;
    std::string storyboard_element_type;
    std::string storyboard_element_ref;
    StoryboardElementState expected_state = StoryboardElementState::kComplete;
};

struct XoscConditionGroup {
    std::vector<XoscCondition> conditions;  // Logical AND
};

struct XoscTrigger {
    std::vector<XoscConditionGroup> condition_groups;  // Logical OR
    bool Empty() const { return condition_groups.empty(); }
};

struct XoscEvent {
    std::string name;
    std::string priority = "overwrite";
    uint32_t maximum_execution_count = 1;
    std::vector<XoscAction> actions;
    XoscTrigger start_trigger;
};

struct XoscManeuver {
    std::string name;
    std::vector<XoscEvent> events;
};

struct XoscManeuverGroup {
    std::string name;
    uint32_t maximum_execution_count = 1;
    bool select_triggering_entities = false;
    std::vector<std::string> actors;
    std::vector<XoscManeuver> maneuvers;
};

struct XoscAct {
    std::string name;
    std::vector<XoscManeuverGroup> maneuver_groups;
    XoscTrigger start_trigger;
    XoscTrigger stop_trigger;
};

struct XoscStory {
    std::string name;
    std::vector<XoscAct> acts;
};

struct XoscStoryboard {
    std::vector<XoscAction> init_actions;
    std::vector<XoscStory> stories;
    XoscTrigger stop_trigger;
};

struct XoscScenario {
    XoscFileHeader header{};
    std::map<std::string, XoscParameter> parameters;
    XoscRoadNetwork road_network{};
    std::vector<XoscEntity> entities;
    XoscStoryboard storyboard{};

    const XoscEntity* FindEntity(const std::string& name) const;
    std::optional<std::string> FindParameterValue(const std::string& name) const;
};

struct XoscParseResult {
    bool ok = false;
    XoscScenario scenario{};
    std::vector<XoscDiagnostic> diagnostics;
};

// ---------------------------------------------------------------------------
// Parsing API (Pure C++17, zero external XML dependencies)
// ---------------------------------------------------------------------------

XoscParseResult ParseXoscString(
    const std::string& xml_content,
    const std::map<std::string, std::string>& parameter_overrides = {});

XoscParseResult ParseXoscFile(
    const std::string& file_path,
    const std::map<std::string, std::string>& parameter_overrides = {});

// ---------------------------------------------------------------------------
// ScenarioExecutor / EcsWorld / RoadNetwork Bridge
// ---------------------------------------------------------------------------

struct XoscEntityRuntimeBinding {
    std::string name;
    EntityId entity_id{};
    XoscEntityKind kind = XoscEntityKind::kVehicle;
    bool is_ego = false;
    Transform3f initial_pose = Transform3f::Identity();
    double initial_speed_mps = 0.0;
    bool has_lane_position = false;
    int64_t initial_road_id = 1;
    int32_t initial_lane_id = -1;
    double initial_s = 0.0;
    double initial_lane_offset = 0.0;
    MotionModelKind recommended_model = MotionModelKind::kParametric;
};

struct XoscExecutorLoadResult {
    bool ok = false;
    std::vector<XoscDiagnostic> diagnostics;
    std::map<std::string, EntityId> entity_ids;
    std::map<std::string, XoscEntityRuntimeBinding> bindings;
    std::map<EntityId, std::unique_ptr<IMotionModel>> owned_models;
    std::vector<std::string> registered_trigger_names;
    std::string stop_trigger_name;

    std::map<EntityId, IMotionModel*> MotionModelMap() const {
        std::map<EntityId, IMotionModel*> out;
        for (const auto& kv : owned_models) {
            out[kv.first] = kv.second.get();
        }
        return out;
    }

    EntityId FindEntityId(const std::string& name) const {
        auto it = entity_ids.find(name);
        return it == entity_ids.end() ? EntityId{} : it->second;
    }
};

// Resolve an OpenSCENARIO position (WorldPosition / LanePosition / RoadPosition) to ENU Transform3f.
Transform3f ResolveXoscPosition(const XoscPosition& pos, const RoadNetwork* road = nullptr);

// Load a parsed XoscScenario directly into ScenarioExecutor (and optionally spawn entities in
// EcsWorld and resolve lane geometry via RoadNetwork). Returns ready-to-step motion models and
// entity bindings so the scenario immediately executes inside ScenarioExecutor.
XoscExecutorLoadResult LoadIntoScenarioExecutor(const XoscScenario& xosc,
                                                ScenarioExecutor& exec,
                                                EcsWorld* world = nullptr,
                                                RoadNetwork* road = nullptr);

}  // namespace gs
