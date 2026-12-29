#pragma once

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "engine/core/math/geo_coord.hpp"
#include "engine/core/math/math_types.hpp"

namespace gs::tools {

struct XodrHeader {
    int rev_major = 1;
    int rev_minor = 6;
    std::string name;
    std::string version = "1.0";
    std::string date;
    std::string geo_reference;
    double offset_x = 0.0;
    double offset_y = 0.0;
    double offset_z = 0.0;
    double offset_hdg = 0.0;
};

enum class PlanViewType {
    kLine,
    kArc,
    kSpiral,
    kPoly3,
    kParamPoly3,
};

struct PlanViewGeometry {
    double s = 0.0;
    double x = 0.0;
    double y = 0.0;
    double hdg = 0.0;
    double length = 0.0;
    PlanViewType type = PlanViewType::kLine;

    // Arc
    double curvature = 0.0;
    // Spiral (clothoid)
    double curv_start = 0.0;
    double curv_end = 0.0;
    // Poly3: v(u) = a + b*u + c*u^2 + d*u^3
    double a = 0.0, b = 0.0, c = 0.0, d = 0.0;
    // ParamPoly3: u(p), v(p)
    double aU = 0.0, bU = 0.0, cU = 0.0, dU = 0.0;
    double aV = 0.0, bV = 0.0, cV = 0.0, dV = 0.0;
    bool p_range_arc_length = false;  // false = normalized [0, 1], true = arcLength [0, length]
};

struct CubicPoly {
    double s = 0.0;
    double a = 0.0;
    double b = 0.0;
    double c = 0.0;
    double d = 0.0;

    double Eval(double s_abs) const {
        double ds = s_abs - s;
        return a + ds * (b + ds * (c + ds * d));
    }

    double Deriv(double s_abs) const {
        double ds = s_abs - s;
        return b + ds * (2.0 * c + 3.0 * d * ds);
    }
};

struct XodrRoadMark {
    double s_offset = 0.0;
    std::string type = "none";   // solid, broken, solid solid, none
    std::string color = "standard";  // white, yellow, standard
    double width = 0.12;
};

struct XodrLaneHeight {
    double s_offset = 0.0;
    double inner = 0.0;
    double outer = 0.0;
};

struct XodrLane {
    int32_t id = 0;
    std::string type = "driving";  // driving, shoulder, sidewalk, curb, border, median, none
    bool level = false;
    int32_t predecessor_id = 0;
    int32_t successor_id = 0;
    bool has_predecessor = false;
    bool has_successor = false;
    std::vector<CubicPoly> widths;   // s is sOffset relative to laneSection.s
    std::vector<CubicPoly> borders;  // s is sOffset relative to laneSection.s (non-cumulative)
    std::vector<XodrLaneHeight> heights;
    std::vector<XodrRoadMark> road_marks;
};

struct XodrLaneSection {
    double s = 0.0;
    bool single_side = false;
    std::vector<XodrLane> left_lanes;    // sorted by id ascending (+1, +2, ...)
    XodrLane center_lane;
    std::vector<XodrLane> right_lanes;   // sorted by id descending (-1, -2, ...)
};

struct XodrRoadObject {
    std::string id;
    std::string name;
    std::string type;
    double s = 0.0;
    double t = 0.0;
    double z_offset = 0.0;
    double hdg = 0.0;
    double length = 0.0;
    double width = 0.0;
    double height = 0.0;
};

struct XodrSignal {
    std::string id;
    std::string name;
    double s = 0.0;
    double t = 0.0;
    bool dynamic = false;
    std::string orientation = "+";
    double z_offset = 0.0;
    std::string type;
    std::string subtype;
    double value = 0.0;
    double h_offset = 0.0;
};

struct XodrBridge {
    std::string id;
    std::string name;
    std::string type = "concrete";
    double s = 0.0;
    double length = 0.0;
};

struct XodrRoadLink {
    std::string element_type;  // "road" or "junction"
    int64_t element_id = -1;
    std::string contact_point; // "start" or "end"
};

struct XodrRoad {
    int64_t id = 0;
    std::string name;
    double length = 0.0;
    int64_t junction_id = -1;  // -1 if not a connecting road
    int32_t elevation_level = 0;  // OpenDRIVE <road elevationLevel="..."> (default 0)
    XodrRoadLink predecessor;
    XodrRoadLink successor;
    std::vector<PlanViewGeometry> plan_view;
    std::vector<CubicPoly> elevations;
    std::vector<CubicPoly> superelevations;
    std::vector<CubicPoly> lane_offsets;
    std::vector<XodrLaneSection> lane_sections;
    std::vector<XodrRoadObject> objects;
    std::vector<XodrSignal> signals;
    std::vector<XodrBridge> bridges;
};

struct XodrLaneLink {
    int32_t from = 0;
    int32_t to = 0;
};

struct XodrJunctionConnection {
    std::string id;
    int64_t incoming_road = -1;
    int64_t connecting_road = -1;
    std::string contact_point = "start";
    std::vector<XodrLaneLink> lane_links;
};

struct XodrJunction {
    int64_t id = 0;
    std::string name;
    std::vector<XodrJunctionConnection> connections;
};

struct XodrMap {
    XodrHeader header;
    std::vector<XodrRoad> roads;
    std::vector<XodrJunction> junctions;
};

// Evaluated reference-line pose at arc-length s.
struct RefPose {
    double s = 0.0;
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double hdg = 0.0;
    double dz_ds = 0.0;
    double superelevation = 0.0;  // radians
};

struct EvaluatedLaneSlice {
    int32_t lane_id = 0;
    std::string type;
    double t_inner = 0.0;
    double t_outer = 0.0;
    double width = 0.0;
    double h_inner = 0.0;
    double h_outer = 0.0;
    Vec3d p_inner{};
    Vec3d p_outer{};
    Vec3d normal{};
    XodrRoadMark road_mark;
};

struct EvaluatedCrossSection {
    int64_t road_id = 0;
    double s = 0.0;
    size_t lane_section_idx = 0;
    RefPose ref_pose{};
    double lane_offset = 0.0;
    Vec3d center_point{};
    std::vector<EvaluatedLaneSlice> lanes;  // left & right lanes
    XodrRoadMark center_mark;
};

}  // namespace gs::tools
