#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "engine/core/math/geo_coord.hpp"
#include "engine/core/math/math_types.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"
#include "engine/materials/material_database.hpp"

namespace gs {

// ---------------------------------------------------------------------------
// Core Identifiers & Polynomial Helpers
// ---------------------------------------------------------------------------

struct LaneKey {
    int64_t road_id = 0;
    int32_t lane_section_index = 0;
    int32_t lane_id = 0;  // >0 left (+t), 0 center, <0 right (-t)

    bool IsValid() const { return road_id != 0 && lane_id != 0; }
    bool operator==(const LaneKey& o) const {
        return road_id == o.road_id && lane_section_index == o.lane_section_index &&
               lane_id == o.lane_id;
    }
    bool operator!=(const LaneKey& o) const { return !(*this == o); }
    bool operator<(const LaneKey& o) const {
        if (road_id != o.road_id) return road_id < o.road_id;
        if (lane_section_index != o.lane_section_index) {
            return lane_section_index < o.lane_section_index;
        }
        return lane_id < o.lane_id;
    }
};

struct CubicPoly {
    double s_offset = 0.0;
    double a = 0.0;
    double b = 0.0;
    double c = 0.0;
    double d = 0.0;

    double Eval(double s_local) const {
        double ds = s_local - s_offset;
        return a + ds * (b + ds * (c + ds * d));
    }

    double EvalDeriv(double s_local) const {
        double ds = s_local - s_offset;
        return b + ds * (2.0 * c + ds * 3.0 * d);
    }
};

// ---------------------------------------------------------------------------
// Module 1: RoadGeometry
// ---------------------------------------------------------------------------

enum class PlanGeometryKind : uint8_t {
    kLine = 0,
    kArc = 1,
    kSpiral = 2,
    kPoly3 = 3,
    kParamPoly3 = 4,
};

struct PlanGeometrySegment {
    PlanGeometryKind kind = PlanGeometryKind::kLine;
    double s = 0.0;
    double x = 0.0;
    double y = 0.0;
    double hdg = 0.0;       // rad, 0 = +X (East), +pi/2 = +Y (North)
    double length = 0.0;
    double curvature = 0.0;       // For kArc (and start curvature for kSpiral)
    double curvature_end = 0.0;   // For kSpiral

    // For kPoly3: v(u) = a_v + b_v*u + c_v*u^2 + d_v*u^3
    // For kParamPoly3: u(p) = a_u + b_u*p + c_u*p^2 + d_u*p^3, v(p) = a_v + b_v*p + c_v*p^2 + d_v*p^3
    double a_u = 0.0;
    double b_u = 0.0;
    double c_u = 0.0;
    double d_u = 0.0;
    double a_v = 0.0;
    double b_v = 0.0;
    double c_v = 0.0;
    double d_v = 0.0;
    bool p_range_arc_length = false;  // false = "normalized" [0,1], true = "arcLength" [0,length]
};

enum class LaneType : uint8_t {
    kNone = 0,
    kDriving = 1,
    kShoulder = 2,
    kSidewalk = 3,
    kBorder = 4,
    kParking = 5,
    kBiking = 6,
    kRestricted = 7,
};

enum class RoadMarkType : uint8_t {
    kNone = 0,
    kBroken = 1,
    kSolid = 2,
    kSolidSolid = 3,
    kBrokenSolid = 4,
    kSolidBroken = 5,
};

struct LaneDefinition {
    int32_t lane_id = 0;
    LaneType type = LaneType::kDriving;
    std::vector<CubicPoly> widths;
    std::optional<double> speed_limit_mps;
    std::string speed_rule_source;
    RoadMarkType outer_mark = RoadMarkType::kBroken;
    bool allow_lane_change_left = true;
    bool allow_lane_change_right = true;
    std::optional<int32_t> predecessor_lane_id;
    std::optional<int32_t> successor_lane_id;
    MaterialHandle surface_material{BuiltinMaterialId::kAsphalt, 1};
};

struct LaneSectionDef {
    double s_start = 0.0;
    double s_end = 0.0;
    RoadMarkType center_mark = RoadMarkType::kNone;  // Center lane id=0 roadMark
    std::vector<LaneDefinition> left_lanes;    // lane_id > 0, sorted ascending (1, 2, ...)
    std::vector<LaneDefinition> right_lanes;   // lane_id < 0, sorted descending (-1, -2, ...)
};

struct RoadLinkRef {
    std::string element_type;  // "road" or "junction"
    int64_t element_id = 0;
    std::string contact_point = "start";  // "start" or "end"
};

struct RoadStopLine {
    double s = 0.0;
    std::string orientation = "none";  // "+", "-", or "none" (both)
};

struct RoadDefinition {
    int64_t road_id = 0;
    std::string name;
    double length = 0.0;
    int64_t junction_id = -1;  // -1 if not a connecting road
    int32_t elevation_level = 0;  // 0 = ground, >0 = overpass upper deck, <0 = underpass/tunnel
    bool is_tunnel = false;
    std::optional<double> default_speed_limit_mps;
    std::string speed_rule_source;
    std::optional<RoadLinkRef> predecessor;
    std::optional<RoadLinkRef> successor;
    std::vector<PlanGeometrySegment> plan_view;
    std::vector<CubicPoly> elevations;
    std::vector<CubicPoly> crossfalls;       // Superelevation (global road banking)
    std::vector<CubicPoly> crossfall_left;   // OpenDRIVE <crossfall side="left"|"both">
    std::vector<CubicPoly> crossfall_right;  // OpenDRIVE <crossfall side="right"|"both">
    std::vector<CubicPoly> lane_offsets;
    std::vector<LaneSectionDef> lane_sections;
    std::vector<double> stop_lines_s;
    std::vector<RoadStopLine> directional_stop_lines;
};

struct RoadPose {
    bool valid = false;
    int64_t road_id = 0;
    int32_t lane_id = 0;
    double s = 0.0;
    double t = 0.0;
    Vec3d position_enu{};
    Transform3f pose_enu = Transform3f::Identity();
    double yaw_rad = 0.0;
    double pitch_rad = 0.0;
    double roll_rad = 0.0;
    double curvature = 0.0;
    double elevation_m = 0.0;
    double crossfall_rad = 0.0;
    double lane_width_m = 0.0;
    MaterialHandle surface_material{BuiltinMaterialId::kAsphalt, 1};
};

class RoadGeometry {
public:
    void Clear() { roads_.clear(); }
    void AddRoad(RoadDefinition road);
    const RoadDefinition* FindRoad(int64_t road_id) const;
    const std::map<int64_t, RoadDefinition>& Roads() const { return roads_; }
    std::map<int64_t, RoadDefinition>& MutableRoads() { return roads_; }

    // Evaluate (road_id, s, t) -> ENU pose + elevation/crossfall/width/curvature.
    RoadPose EvaluatePose(int64_t road_id, double s, double t = 0.0) const;
    // Evaluate exact lane center pose at (road_id, lane_id, s).
    RoadPose EvaluateLaneCenter(int64_t road_id, int32_t lane_id, double s) const;

    // Helper queries on a road.
    int32_t FindLaneSectionIndex(const RoadDefinition& road, double s) const;
    double EvaluateLaneOffset(const RoadDefinition& road, double s) const;
    double EvaluateLaneWidth(const LaneDefinition& lane, double ds_in_section) const;
    // Returns (t_inner, t_outer) lateral bounds in road frame for a lane at s.
    std::optional<std::pair<double, double>> LaneLateralBounds(
        const RoadDefinition& road, int32_t lane_section_idx, int32_t lane_id, double s) const;
    int32_t FindLaneAtLateralOffset(const RoadDefinition& road, double s, double t,
                                    double* dist_left_boundary = nullptr,
                                    double* dist_right_boundary = nullptr) const;

private:
    std::map<int64_t, RoadDefinition> roads_;
};

// ---------------------------------------------------------------------------
// Module 2: LaneTopology
// ---------------------------------------------------------------------------

enum class TravelDirection : uint8_t {
    kForwardS = 0,
    kBackwardS = 1,
    kBidirectional = 2,
    kNonDriving = 3,
};

struct LaneTopologyNode {
    LaneKey key{};
    LaneType type = LaneType::kDriving;
    TravelDirection direction = TravelDirection::kForwardS;
    std::vector<LaneKey> predecessors;
    std::vector<LaneKey> successors;
    std::optional<LaneKey> left_neighbor;   // Geometric adjacency
    std::optional<LaneKey> right_neighbor;  // Geometric adjacency
    bool legal_change_left = false;         // Legal reachability
    bool legal_change_right = false;        // Legal reachability
};

class LaneTopology {
public:
    void Clear() { nodes_.clear(); }
    void Rebuild(const RoadGeometry& geometry,
                 const std::vector<struct JunctionDef>& junctions);

    const LaneTopologyNode* FindNode(const LaneKey& key) const;
    std::vector<LaneKey> Predecessors(const LaneKey& key) const;
    std::vector<LaneKey> Successors(const LaneKey& key) const;
    std::optional<LaneKey> LeftNeighbor(const LaneKey& key) const;
    std::optional<LaneKey> RightNeighbor(const LaneKey& key) const;

    // Distinguishes geometric adjacency vs legal reachability.
    bool AreGeometricallyAdjacent(const LaneKey& a, const LaneKey& b) const;
    bool CanLegallyChangeLane(const LaneKey& from, const LaneKey& to) const;
    bool IsReachable(const LaneKey& from, const LaneKey& to, uint32_t max_hops = 32) const;

    const std::map<LaneKey, LaneTopologyNode>& Nodes() const { return nodes_; }

private:
    std::map<LaneKey, LaneTopologyNode> nodes_;
};

// ---------------------------------------------------------------------------
// Module 4: Junction
// ---------------------------------------------------------------------------

struct JunctionLaneLink {
    LaneKey incoming{};
    LaneKey connecting{};
    LaneKey outgoing{};
    std::string movement = "straight";  // "straight", "left", "right", "uturn"
};

struct ConflictZone {
    uint32_t conflict_id = 0;
    LaneKey lane_a{};
    LaneKey lane_b{};
    Vec3f center_enu{};
    float radius_m = 3.0f;
    LaneKey priority_lane{};  // Lane with right of way
};

struct CrosswalkDef {
    uint32_t crosswalk_id = 0;
    int64_t road_id = 0;
    double s_center = 0.0;
    double width_m = 3.5;
    std::vector<int32_t> affected_lanes;
};

struct JunctionDef {
    int64_t junction_id = 0;
    std::string name;
    std::vector<LaneKey> incoming_lanes;
    std::vector<LaneKey> connecting_lanes;
    std::vector<LaneKey> outgoing_lanes;
    std::vector<JunctionLaneLink> links;
    std::vector<ConflictZone> conflict_zones;
    std::vector<CrosswalkDef> crosswalks;
};

class JunctionRegistry {
public:
    void Clear() { junctions_.clear(); }
    void AddJunction(JunctionDef junction);
    const JunctionDef* FindJunction(int64_t junction_id) const;
    std::vector<JunctionLaneLink> ConnectionsFromIncoming(const LaneKey& incoming) const;
    std::vector<ConflictZone> ConflictZonesForLane(const LaneKey& lane) const;
    std::vector<CrosswalkDef> CrosswalksOnRoad(int64_t road_id) const;
    std::vector<JunctionDef> AllJunctions() const;

private:
    std::map<int64_t, JunctionDef> junctions_;
};

// ---------------------------------------------------------------------------
// Module 5: TrafficSignal
// ---------------------------------------------------------------------------

enum class SignalPhase : uint8_t {
    kOff = 0,
    kRed = 1,
    kYellow = 2,
    kGreen = 3,
    kFlashingYellow = 4,
};

enum class SignalControlSource : uint8_t {
    kDefaultController = 0,
    kScenarioOverride = 1,
};

struct SignalPhaseTiming {
    SignalPhase phase = SignalPhase::kRed;
    double duration_s = 10.0;
};

struct TrafficSignalDef {
    std::string signal_id;
    std::string group_id;
    int64_t road_id = 0;
    double s = 0.0;
    double t = 0.0;
    double z_offset = 4.5;
    std::string orientation = "+";  // "+" or "-"
    double stop_line_s = 0.0;
    std::vector<int32_t> controlled_lanes;
    std::vector<std::string> allowed_movements;  // e.g., {"straight"}, {"left"}
    Vec3f position_enu{};
    std::vector<SignalPhaseTiming> default_cycle;
    double cycle_phase_offset_s = 0.0;
};

struct TrafficSignalState {
    bool valid = false;
    std::string signal_id;
    std::string group_id;
    SignalPhase phase = SignalPhase::kOff;
    SignalControlSource control_source = SignalControlSource::kDefaultController;
    std::string override_source_id;
    double remaining_phase_time_s = 0.0;
    double stop_line_s = 0.0;
    double distance_to_stop_line_m = 0.0;
    RationalTime evaluated_time{};
    uint32_t road_version = 1;
};

class TrafficSignalController {
public:
    void Clear();
    void RegisterSignal(const TrafficSignalDef& def);
    const TrafficSignalDef* FindSignal(const std::string& signal_id) const;
    std::vector<const TrafficSignalDef*> SignalsInGroup(const std::string& group_id) const;
    std::vector<const TrafficSignalDef*> SignalsControllingLane(int64_t road_id, int32_t lane_id) const;

    // Scenario override handover vs default cyclic controller at explicit timestamps.
    void SetScenarioOverride(const std::string& signal_id,
                             SignalPhase phase,
                             RationalTime effective_time,
                             const std::string& source_id = "scenario");
    void ClearScenarioOverride(const std::string& signal_id,
                               RationalTime restore_time);

    TrafficSignalState Evaluate(const std::string& signal_id,
                                RationalTime t,
                                uint32_t road_version = 1) const;

    // Query nearest upcoming signal controlling (road_id, lane_id) ahead of current_s.
    std::optional<TrafficSignalState> QueryAheadSignal(int64_t road_id,
                                                       int32_t lane_id,
                                                       double current_s,
                                                       RationalTime t,
                                                       double lookahead_m = 150.0,
                                                       uint32_t road_version = 1) const;

private:
    struct OverrideEvent {
        RationalTime effective_time{};
        bool active = false;  // false = restore default controller
        SignalPhase phase = SignalPhase::kOff;
        std::string source_id;
    };

    SignalPhase EvaluateDefaultCycle(const TrafficSignalDef& def,
                                     double t_s,
                                     double* remaining_s) const;

    std::map<std::string, TrafficSignalDef> signals_;
    std::map<std::string, std::vector<OverrideEvent>> overrides_;
};

// ---------------------------------------------------------------------------
// Module 6: TrafficRules
// ---------------------------------------------------------------------------

struct TrafficRuleOverride {
    LaneKey lane{};
    double s_start = 0.0;
    double s_end = 0.0;
    std::optional<double> speed_limit_mps;
    std::vector<std::string> allowed_turns;
    std::vector<LaneKey> yield_to_lanes;
    std::string rule_source = "scenario_override";
};

struct TrafficRulesQueryResult {
    bool valid = false;
    uint32_t road_version = 1;
    LaneKey lane{};
    double s = 0.0;
    std::optional<double> speed_limit_mps;
    bool speed_limit_unknown = true;
    std::string speed_rule_source = "unknown";
    std::pair<double, double> valid_s_range{0.0, 0.0};
    TravelDirection travel_direction = TravelDirection::kForwardS;
    std::vector<std::string> allowed_turns;
    bool turn_rules_unknown = true;
    std::vector<LaneKey> yield_to_lanes;
    std::vector<TrafficSignalState> active_signals;
    bool has_unknown_tags = false;
};

class TrafficRulesEngine {
public:
    void Clear() { overrides_.clear(); }
    void AddRuleOverride(const TrafficRuleOverride& rule) { overrides_.push_back(rule); }

    TrafficRulesQueryResult QueryRules(const RoadGeometry& geometry,
                                       const LaneTopology& topology,
                                       const JunctionRegistry& junctions,
                                       const TrafficSignalController& signals,
                                       const LaneKey& lane,
                                       double s,
                                       RationalTime t,
                                       uint32_t road_version = 1) const;

private:
    std::vector<TrafficRuleOverride> overrides_;
};

// ---------------------------------------------------------------------------
// Module 8: RoadSpatialIndex
// ---------------------------------------------------------------------------

struct RoadSpatialCellEntry {
    int64_t road_id = 0;
    double s_start = 0.0;
    double s_end = 0.0;
    int32_t tile_x = 0;
    int32_t tile_y = 0;
    int32_t elevation_level = 0;
    bool is_tunnel = false;
    Aabb3f bounds{};
};

class RoadSpatialIndex {
public:
    explicit RoadSpatialIndex(float cell_size_m = 32.0f);

    void Clear();
    void Rebuild(const RoadGeometry& geometry, float tile_size_m = kDefaultEnuTileSizeM);

    // Returns deduplicated candidate road IDs overlapping the XY search box.
    std::vector<int64_t> QueryCandidateRoads(const Vec3f& enu_pos, float search_radius_m) const;
    std::vector<RoadSpatialCellEntry> QueryEntries(const Vec3f& enu_pos, float search_radius_m) const;
    size_t EntryCount() const { return entries_.size(); }

private:
    struct CellKey {
        int32_t cx = 0;
        int32_t cy = 0;
        bool operator<(const CellKey& o) const {
            return cx != o.cx ? cx < o.cx : cy < o.cy;
        }
    };

    float cell_size_m_ = 32.0f;
    std::vector<RoadSpatialCellEntry> entries_;
    std::map<CellKey, std::vector<size_t>> grid_;
};

// ---------------------------------------------------------------------------
// Module 3: RoadQuery
// ---------------------------------------------------------------------------

struct RoadQueryCandidate {
    int64_t road_id = 0;
    int32_t lane_section_index = 0;
    int32_t lane_id = 0;
    int32_t elevation_level = 0;
    bool is_tunnel = false;
    double s = 0.0;
    double t = 0.0;
    double road_z_m = 0.0;
    double vertical_error_m = 0.0;
    double lateral_distance_m = 0.0;
    double heading_error_rad = 0.0;
    double dist_to_left_boundary_m = 0.0;
    double dist_to_right_boundary_m = 0.0;
    RoadMarkType outer_marking = RoadMarkType::kNone;
    std::optional<double> forward_stop_line_dist_m;
    RoadPose pose{};
};

struct RoadQueryResult {
    bool ok = false;
    SimErrorCode error_code = SimErrorCode::kOk;
    uint32_t road_version = 1;
    bool ambiguous = false;
    std::string ambiguity_reason;  // e.g., "overpass_multi_level", "junction_overlap"
    std::vector<RoadQueryCandidate> candidates;

    const RoadQueryCandidate* Best() const {
        return candidates.empty() ? nullptr : &candidates.front();
    }
};

// ---------------------------------------------------------------------------
// Module 7: RouteQuery
// ---------------------------------------------------------------------------

struct RouteSegmentInfo {
    LaneKey lane{};
    double s_start = 0.0;
    double s_end = 0.0;
    double cumulative_distance_m = 0.0;
    int64_t junction_id = -1;
    bool has_bifurcation = false;
    std::optional<double> speed_limit_mps;
};

struct BrokenLinkReport {
    LaneKey from_lane{};
    int64_t expected_next_road_id = 0;
    std::string reason;
};

struct RouteQueryResult {
    bool ok = false;
    bool has_broken_link = false;
    uint32_t road_version = 1;
    double total_length_m = 0.0;
    std::vector<RouteSegmentInfo> segments;
    std::vector<BrokenLinkReport> broken_links;
};

// ---------------------------------------------------------------------------
// Unified RoadNetwork (owns all 8 modules + OpenDRIVE XML parser + builtins)
// ---------------------------------------------------------------------------

struct RoadLoadResult {
    bool ok = false;
    SimErrorCode error_code = SimErrorCode::kOk;
    std::string error;
    uint32_t road_version = 1;
};

class RoadNetwork {
public:
    RoadNetwork() = default;

    // Builtin 600 m 4-lane East-heading straight road (builtin/straight_road_v1).
    static RoadNetwork BuildBuiltinStraightRoadV1();

    // Lightweight OpenDRIVE (.xodr) XML parser supporting lines, arcs, spirals,
    // elevation/crossfall, laneSections, widths, lane links, junctions, and signals.
    RoadLoadResult LoadFromOpenDriveXml(const std::string& xml_content,
                                        const std::string& map_id = "xodr_map",
                                        uint32_t road_version = 1);
    RoadLoadResult LoadFromOpenDriveFile(const std::string& file_path,
                                         uint32_t road_version = 1);

    // Programmatic assembly + index rebuild.
    void AddRoad(RoadDefinition road);
    void AddJunction(JunctionDef junction);
    void RegisterSignal(const TrafficSignalDef& signal);
    void RebuildIndices();

    // Version & origin metadata.
    const std::string& MapId() const { return map_id_; }
    uint32_t RoadVersion() const { return road_version_; }
    void SetRoadVersion(uint32_t v) { road_version_ = v; }
    const EnuOrigin& Origin() const { return origin_; }
    void SetOrigin(const EnuOrigin& o) { origin_ = o; }

    // Direct access to the 8 modules.
    const RoadGeometry& Geometry() const { return geometry_; }
    RoadGeometry& MutableGeometry() { return geometry_; }
    const LaneTopology& Topology() const { return topology_; }
    const JunctionRegistry& Junctions() const { return junctions_; }
    const TrafficSignalController& Signals() const { return signals_; }
    TrafficSignalController& MutableSignals() { return signals_; }
    const TrafficRulesEngine& Rules() const { return rules_; }
    TrafficRulesEngine& MutableRules() { return rules_; }
    const RoadSpatialIndex& SpatialIndex() const { return spatial_index_; }

    // Module 3: Multi-candidate RoadQuery with overpass ambiguity detection.
    RoadQueryResult QueryPosition(const Vec3f& enu_pos,
                                  std::optional<float> heading_rad = std::nullopt,
                                  float max_lateral_m = 25.0f,
                                  float max_vertical_m = 10.0f,
                                  uint32_t expected_road_version = 0) const;

    // Module 6 convenience wrapper.
    TrafficRulesQueryResult QueryTrafficRules(const LaneKey& lane,
                                              double s,
                                              RationalTime t) const;

    // Module 7: RouteQuery along an explicit road/lane sequence or start->goal lane search.
    RouteQueryResult QueryRouteByRoads(const std::vector<int64_t>& road_sequence,
                                       int32_t initial_lane_id,
                                       double start_s = 0.0) const;
    RouteQueryResult QueryRouteBetweenLanes(const LaneKey& start_lane,
                                            const LaneKey& goal_lane) const;

private:
    std::string map_id_ = "empty";
    uint32_t road_version_ = 1;
    EnuOrigin origin_{};

    RoadGeometry geometry_;
    LaneTopology topology_;
    JunctionRegistry junctions_;
    TrafficSignalController signals_;
    TrafficRulesEngine rules_;
    RoadSpatialIndex spatial_index_;
};

}  // namespace gs
