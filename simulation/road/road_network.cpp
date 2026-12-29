#include "simulation/road/road_network.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <queue>
#include <set>
#include <sstream>

namespace gs {

namespace {

double WrapAnglePi(double a) {
    while (a > kPiD) a -= 2.0 * kPiD;
    while (a < -kPiD) a += 2.0 * kPiD;
    return a;
}

double EvalPolyList(const std::vector<CubicPoly>& polys, double s, double default_val = 0.0) {
    if (polys.empty()) return default_val;
    const CubicPoly* chosen = &polys.front();
    for (const auto& p : polys) {
        if (p.s_offset <= s + 1e-9) {
            chosen = &p;
        } else {
            break;
        }
    }
    return chosen->Eval(s);
}

double EvalPolyListDeriv(const std::vector<CubicPoly>& polys, double s) {
    if (polys.empty()) return 0.0;
    const CubicPoly* chosen = &polys.front();
    for (const auto& p : polys) {
        if (p.s_offset <= s + 1e-9) {
            chosen = &p;
        } else {
            break;
        }
    }
    return chosen->EvalDeriv(s);
}

void EvalPlanSegment(const PlanGeometrySegment& seg, double ds,
                     double& out_x, double& out_y, double& out_hdg, double& out_curv) {
    ds = std::clamp(ds, 0.0, seg.length);
    if (seg.kind == PlanGeometryKind::kLine ||
        (seg.kind == PlanGeometryKind::kArc && std::abs(seg.curvature) < 1e-12)) {
        out_x = seg.x + ds * std::cos(seg.hdg);
        out_y = seg.y + ds * std::sin(seg.hdg);
        out_hdg = seg.hdg;
        out_curv = 0.0;
        return;
    }
    if (seg.kind == PlanGeometryKind::kArc) {
        double k = seg.curvature;
        double dtheta = k * ds;
        out_hdg = seg.hdg + dtheta;
        out_x = seg.x + (std::sin(out_hdg) - std::sin(seg.hdg)) / k;
        out_y = seg.y + (-std::cos(out_hdg) + std::cos(seg.hdg)) / k;
        out_curv = k;
        return;
    }
    if (seg.kind == PlanGeometryKind::kParamPoly3 || seg.kind == PlanGeometryKind::kPoly3) {
        const double au = (seg.kind == PlanGeometryKind::kPoly3) ? 0.0 : seg.a_u;
        const double bu = (seg.kind == PlanGeometryKind::kPoly3) ? 1.0 : seg.b_u;
        const double cu = (seg.kind == PlanGeometryKind::kPoly3) ? 0.0 : seg.c_u;
        const double du_c = (seg.kind == PlanGeometryKind::kPoly3) ? 0.0 : seg.d_u;
        const double av = seg.a_v;
        const double bv = seg.b_v;
        const double cv = seg.c_v;
        const double dv_c = seg.d_v;

        auto speed_at = [&](double p) {
            double dp_u = bu + p * (2.0 * cu + 3.0 * p * du_c);
            double dp_v = bv + p * (2.0 * cv + 3.0 * p * dv_c);
            return std::hypot(dp_u, dp_v);
        };
        auto arc_len = [&](double p_end) {
            if (p_end <= 0.0) return 0.0;
            constexpr int kN = 16;
            double h = p_end / kN;
            double acc = 0.0;
            for (int i = 0; i <= kN; ++i) {
                double w = (i == 0 || i == kN) ? 1.0 : ((i % 2 == 1) ? 4.0 : 2.0);
                acc += w * speed_at(h * i);
            }
            return acc * (h / 3.0);
        };

        double p_val = 0.0;
        if (seg.kind == PlanGeometryKind::kPoly3) {
            // Invert arc_len(u) = ds on u in [0, seg.length] via safeguarded Newton/bisection.
            double lo = 0.0;
            double hi = std::max(0.0, seg.length);
            p_val = ds;
            for (int it = 0; it < 14; ++it) {
                double f = arc_len(p_val) - ds;
                if (std::abs(f) < 1e-9) break;
                if (f < 0.0) lo = p_val;
                else hi = p_val;
                double df = speed_at(p_val);
                double next_p = (df > 1e-9) ? (p_val - f / df) : 0.5 * (lo + hi);
                if (next_p <= lo || next_p >= hi) next_p = 0.5 * (lo + hi);
                p_val = next_p;
            }
        } else {
            // OpenDRIVE <paramPoly3>: pRange="normalized" -> p in [0,1], "arcLength" -> p in [0,length].
            const double p_max = seg.p_range_arc_length ? seg.length : 1.0;
            if (p_max > 1e-12 && seg.length > 1e-12) {
                const double total_arc = arc_len(p_max);
                const double target_arc = (total_arc > 1e-9) ? (ds * (total_arc / seg.length)) : ds;
                double lo = 0.0;
                double hi = p_max;
                p_val = p_max * (ds / seg.length);
                for (int it = 0; it < 14; ++it) {
                    double f = arc_len(p_val) - target_arc;
                    if (std::abs(f) < 1e-9) break;
                    if (f < 0.0) lo = p_val;
                    else hi = p_val;
                    double df = speed_at(p_val);
                    double next_p = (df > 1e-9) ? (p_val - f / df) : 0.5 * (lo + hi);
                    if (next_p <= lo || next_p >= hi) next_p = 0.5 * (lo + hi);
                    p_val = next_p;
                }
            }
        }

        const double u = au + p_val * (bu + p_val * (cu + p_val * du_c));
        const double v = av + p_val * (bv + p_val * (cv + p_val * dv_c));
        const double du = bu + p_val * (2.0 * cu + 3.0 * p_val * du_c);
        const double dv = bv + p_val * (2.0 * cv + 3.0 * p_val * dv_c);
        const double ddu = 2.0 * cu + 6.0 * p_val * du_c;
        const double ddv = 2.0 * cv + 6.0 * p_val * dv_c;

        const double ch = std::cos(seg.hdg);
        const double sh = std::sin(seg.hdg);
        out_x = seg.x + u * ch - v * sh;
        out_y = seg.y + u * sh + v * ch;
        out_hdg = seg.hdg + std::atan2(dv, du);
        const double spd2 = du * du + dv * dv;
        out_curv = (spd2 > 1e-12) ? ((du * ddv - dv * ddu) / std::pow(spd2, 1.5)) : 0.0;
        return;
    }

    // Spiral (Euler clothoid): adaptive composite Simpson integration based on length & curvature delta.
    const double dk = seg.length > 1e-9 ? (seg.curvature_end - seg.curvature) / seg.length : 0.0;
    const double dtheta_est =
        std::abs(seg.curvature) * ds + 0.5 * std::abs(seg.curvature_end - seg.curvature) * ds;
    int steps = std::max(16, static_cast<int>(std::ceil(std::max(ds / 1.0, dtheta_est * 32.0))));
    if (steps % 2 != 0) ++steps;
    steps = std::min(steps, 1024);

    double h = ds / steps;
    double ix = 0.0;
    double iy = 0.0;
    for (int i = 0; i <= steps; ++i) {
        double u = h * i;
        double theta = seg.hdg + seg.curvature * u + 0.5 * dk * u * u;
        double w = (i == 0 || i == steps) ? 1.0 : ((i % 2 == 1) ? 4.0 : 2.0);
        ix += w * std::cos(theta);
        iy += w * std::sin(theta);
    }
    out_x = seg.x + ix * (h / 3.0);
    out_y = seg.y + iy * (h / 3.0);
    out_hdg = seg.hdg + seg.curvature * ds + 0.5 * dk * ds * ds;
    out_curv = seg.curvature + dk * ds;
}

// ---------------------------------------------------------------------------
// Minimal Lightweight Self-Contained XML DOM Parser for OpenDRIVE (.xodr)
// ---------------------------------------------------------------------------

struct XmlNode {
    std::string tag;
    std::map<std::string, std::string> attrs;
    std::vector<XmlNode> children;

    bool HasAttr(const std::string& k) const { return attrs.find(k) != attrs.end(); }
    std::string AttrStr(const std::string& k, const std::string& def = "") const {
        auto it = attrs.find(k);
        return it == attrs.end() ? def : it->second;
    }
    double AttrDouble(const std::string& k, double def = 0.0) const {
        auto it = attrs.find(k);
        if (it == attrs.end() || it->second.empty()) return def;
        try {
            return std::stod(it->second);
        } catch (...) {
            return def;
        }
    }
    int64_t AttrInt64(const std::string& k, int64_t def = 0) const {
        auto it = attrs.find(k);
        if (it == attrs.end() || it->second.empty()) return def;
        try {
            return std::stoll(it->second);
        } catch (...) {
            return def;
        }
    }
    const XmlNode* FindChild(const std::string& name) const {
        for (const auto& c : children) {
            if (c.tag == name) return &c;
        }
        return nullptr;
    }
    std::vector<const XmlNode*> FindChildren(const std::string& name) const {
        std::vector<const XmlNode*> out;
        for (const auto& c : children) {
            if (c.tag == name) out.push_back(&c);
        }
        return out;
    }
};

class SimpleXmlParser {
public:
    explicit SimpleXmlParser(const std::string& src) : src_(src) {}

    bool Parse(XmlNode& root, std::string* err) {
        SkipWhitespaceAndMeta();
        if (pos_ >= src_.size() || src_[pos_] != '<') {
            if (err) *err = "Expected XML root element";
            return false;
        }
        return ParseElement(root, err);
    }

private:
    void SkipWs() {
        while (pos_ < src_.size() && std::isspace(static_cast<unsigned char>(src_[pos_]))) {
            ++pos_;
        }
    }

    void SkipWhitespaceAndMeta() {
        while (pos_ < src_.size()) {
            SkipWs();
            if (pos_ + 1 < src_.size() && src_[pos_] == '<' && src_[pos_ + 1] == '?') {
                size_t end = src_.find("?>", pos_ + 2);
                pos_ = (end == std::string::npos) ? src_.size() : end + 2;
                continue;
            }
            if (pos_ + 3 < src_.size() && src_.compare(pos_, 4, "<!--") == 0) {
                size_t end = src_.find("-->", pos_ + 4);
                pos_ = (end == std::string::npos) ? src_.size() : end + 3;
                continue;
            }
            if (pos_ + 8 < src_.size() && src_.compare(pos_, 9, "<![CDATA[") == 0) {
                size_t end = src_.find("]]>", pos_ + 9);
                pos_ = (end == std::string::npos) ? src_.size() : end + 3;
                continue;
            }
            break;
        }
    }

    std::string ParseName() {
        size_t start = pos_;
        while (pos_ < src_.size()) {
            unsigned char ch = static_cast<unsigned char>(src_[pos_]);
            if (std::isalnum(ch) || ch == '_' || ch == '-' || ch == ':' || ch == '.') {
                ++pos_;
            } else {
                break;
            }
        }
        return src_.substr(start, pos_ - start);
    }

    bool ParseElement(XmlNode& node, std::string* err) {
        if (pos_ >= src_.size() || src_[pos_] != '<') {
            if (err) *err = "Expected '<'";
            return false;
        }
        ++pos_;
        node.tag = ParseName();
        if (node.tag.empty()) {
            if (err) *err = "Empty XML tag name";
            return false;
        }

        // Parse attributes.
        while (pos_ < src_.size()) {
            SkipWs();
            if (pos_ >= src_.size()) {
                if (err) *err = "Unexpected EOF in tag <" + node.tag + ">";
                return false;
            }
            if (src_[pos_] == '/' && pos_ + 1 < src_.size() && src_[pos_ + 1] == '>') {
                pos_ += 2;
                return true;
            }
            if (src_[pos_] == '>') {
                ++pos_;
                break;
            }
            std::string attr_name = ParseName();
            if (attr_name.empty()) {
                if (err) *err = "Invalid attribute in <" + node.tag + ">";
                return false;
            }
            SkipWs();
            if (pos_ >= src_.size() || src_[pos_] != '=') {
                if (err) *err = "Expected '=' after attribute " + attr_name;
                return false;
            }
            ++pos_;
            SkipWs();
            if (pos_ >= src_.size() || (src_[pos_] != '"' && src_[pos_] != '\'')) {
                if (err) *err = "Expected quoted attribute value for " + attr_name;
                return false;
            }
            char quote = src_[pos_++];
            size_t val_start = pos_;
            while (pos_ < src_.size() && src_[pos_] != quote) {
                ++pos_;
            }
            if (pos_ >= src_.size()) {
                if (err) *err = "Unterminated attribute value for " + attr_name;
                return false;
            }
            node.attrs[attr_name] = src_.substr(val_start, pos_ - val_start);
            ++pos_;
        }

        // Parse child nodes until closing tag.
        while (pos_ < src_.size()) {
            SkipWhitespaceAndMeta();
            if (pos_ >= src_.size()) {
                if (err) *err = "Missing closing tag </" + node.tag + ">";
                return false;
            }
            if (src_[pos_] != '<') {
                // Skip text content until next '<'.
                size_t next_lt = src_.find('<', pos_);
                pos_ = (next_lt == std::string::npos) ? src_.size() : next_lt;
                continue;
            }
            if (pos_ + 1 < src_.size() && src_[pos_ + 1] == '/') {
                pos_ += 2;
                std::string close_name = ParseName();
                SkipWs();
                if (pos_ < src_.size() && src_[pos_] == '>') ++pos_;
                if (close_name != node.tag) {
                    if (err) {
                        *err = "Mismatched closing tag </" + close_name + "> for <" + node.tag + ">";
                    }
                    return false;
                }
                return true;
            }
            XmlNode child;
            if (!ParseElement(child, err)) return false;
            node.children.push_back(std::move(child));
        }
        return true;
    }

    const std::string& src_;
    size_t pos_ = 0;
};

LaneType ParseLaneType(const std::string& s) {
    if (s == "driving") return LaneType::kDriving;
    if (s == "shoulder") return LaneType::kShoulder;
    if (s == "sidewalk") return LaneType::kSidewalk;
    if (s == "border") return LaneType::kBorder;
    if (s == "parking") return LaneType::kParking;
    if (s == "biking") return LaneType::kBiking;
    if (s == "restricted") return LaneType::kRestricted;
    return LaneType::kNone;
}

RoadMarkType ParseRoadMarkType(const std::string& s) {
    if (s == "solid") return RoadMarkType::kSolid;
    if (s == "broken") return RoadMarkType::kBroken;
    if (s == "solid solid") return RoadMarkType::kSolidSolid;
    if (s == "broken solid") return RoadMarkType::kBrokenSolid;
    if (s == "solid broken") return RoadMarkType::kSolidBroken;
    return RoadMarkType::kNone;
}

double ConvertSpeedToMps(double val, const std::string& unit) {
    if (unit == "km/h") return val / 3.6;
    if (unit == "mph") return val * 0.44704;
    return val;  // default m/s
}

}  // namespace

// ---------------------------------------------------------------------------
// Module 1: RoadGeometry
// ---------------------------------------------------------------------------

void RoadGeometry::AddRoad(RoadDefinition road) {
    // Ensure plan_view & polynomials are sorted by s.
    std::sort(road.plan_view.begin(), road.plan_view.end(),
              [](const PlanGeometrySegment& a, const PlanGeometrySegment& b) { return a.s < b.s; });
    auto sort_poly = [](std::vector<CubicPoly>& v) {
        std::sort(v.begin(), v.end(),
                  [](const CubicPoly& a, const CubicPoly& b) { return a.s_offset < b.s_offset; });
    };
    sort_poly(road.elevations);
    sort_poly(road.crossfalls);
    sort_poly(road.crossfall_left);
    sort_poly(road.crossfall_right);
    sort_poly(road.lane_offsets);

    std::sort(road.lane_sections.begin(), road.lane_sections.end(),
              [](const LaneSectionDef& a, const LaneSectionDef& b) { return a.s_start < b.s_start; });
    for (size_t i = 0; i < road.lane_sections.size(); ++i) {
        auto& sec = road.lane_sections[i];
        if (sec.s_end <= sec.s_start) {
            sec.s_end = (i + 1 < road.lane_sections.size())
                            ? road.lane_sections[i + 1].s_start
                            : road.length;
        }
        std::sort(sec.left_lanes.begin(), sec.left_lanes.end(),
                  [](const LaneDefinition& a, const LaneDefinition& b) { return a.lane_id < b.lane_id; });
        std::sort(sec.right_lanes.begin(), sec.right_lanes.end(),
                  [](const LaneDefinition& a, const LaneDefinition& b) { return a.lane_id > b.lane_id; });
        for (auto& l : sec.left_lanes) sort_poly(l.widths);
        for (auto& r : sec.right_lanes) sort_poly(r.widths);
    }

    int64_t id = road.road_id;
    roads_[id] = std::move(road);
}

const RoadDefinition* RoadGeometry::FindRoad(int64_t road_id) const {
    auto it = roads_.find(road_id);
    return it == roads_.end() ? nullptr : &it->second;
}

int32_t RoadGeometry::FindLaneSectionIndex(const RoadDefinition& road, double s) const {
    if (road.lane_sections.empty()) return -1;
    int32_t chosen = 0;
    for (size_t i = 0; i < road.lane_sections.size(); ++i) {
        if (road.lane_sections[i].s_start <= s + 1e-9) {
            chosen = static_cast<int32_t>(i);
        } else {
            break;
        }
    }
    return chosen;
}

double RoadGeometry::EvaluateLaneOffset(const RoadDefinition& road, double s) const {
    return EvalPolyList(road.lane_offsets, s, 0.0);
}

double RoadGeometry::EvaluateLaneWidth(const LaneDefinition& lane, double ds_in_section) const {
    return std::max(0.0, EvalPolyList(lane.widths, ds_in_section, 0.0));
}

std::optional<std::pair<double, double>> RoadGeometry::LaneLateralBounds(
    const RoadDefinition& road, int32_t lane_section_idx, int32_t lane_id, double s) const {
    if (lane_section_idx < 0 ||
        lane_section_idx >= static_cast<int32_t>(road.lane_sections.size()) ||
        lane_id == 0) {
        return std::nullopt;
    }
    const auto& sec = road.lane_sections[static_cast<size_t>(lane_section_idx)];
    double ds = std::max(0.0, s - sec.s_start);
    double offset = EvaluateLaneOffset(road, s);

    if (lane_id > 0) {
        double t_acc = offset;
        for (const auto& lane : sec.left_lanes) {
            double w = EvaluateLaneWidth(lane, ds);
            double t_inner = t_acc;
            double t_outer = t_acc + w;
            if (lane.lane_id == lane_id) {
                return std::make_pair(t_inner, t_outer);
            }
            t_acc = t_outer;
        }
    } else {
        double t_acc = offset;
        for (const auto& lane : sec.right_lanes) {
            double w = EvaluateLaneWidth(lane, ds);
            double t_inner = t_acc;
            double t_outer = t_acc - w;
            if (lane.lane_id == lane_id) {
                return std::make_pair(t_inner, t_outer);
            }
            t_acc = t_outer;
        }
    }
    return std::nullopt;
}

int32_t RoadGeometry::FindLaneAtLateralOffset(const RoadDefinition& road, double s, double t,
                                              double* dist_left_boundary,
                                              double* dist_right_boundary) const {
    int32_t sec_idx = FindLaneSectionIndex(road, s);
    if (sec_idx < 0) return 0;
    const auto& sec = road.lane_sections[static_cast<size_t>(sec_idx)];
    double ds = std::max(0.0, s - sec.s_start);
    double offset = EvaluateLaneOffset(road, s);

    if (t >= offset) {
        double t_acc = offset;
        for (const auto& lane : sec.left_lanes) {
            double w = EvaluateLaneWidth(lane, ds);
            double t_outer = t_acc + w;
            if (t >= t_acc - 1e-6 && t <= t_outer + 1e-6) {
                if (dist_left_boundary) *dist_left_boundary = t_outer - t;
                if (dist_right_boundary) *dist_right_boundary = t - t_acc;
                return lane.lane_id;
            }
            t_acc = t_outer;
        }
    } else {
        double t_acc = offset;
        for (const auto& lane : sec.right_lanes) {
            double w = EvaluateLaneWidth(lane, ds);
            double t_outer = t_acc - w;
            if (t <= t_acc + 1e-6 && t >= t_outer - 1e-6) {
                if (dist_left_boundary) *dist_left_boundary = t_acc - t;
                if (dist_right_boundary) *dist_right_boundary = t - t_outer;
                return lane.lane_id;
            }
            t_acc = t_outer;
        }
    }
    return 0;
}

RoadPose RoadGeometry::EvaluatePose(int64_t road_id, double s, double t) const {
    RoadPose out;
    const RoadDefinition* road = FindRoad(road_id);
    if (!road || road->plan_view.empty()) return out;

    double s_clamped = std::clamp(s, 0.0, road->length);
    const PlanGeometrySegment* seg = &road->plan_view.front();
    for (const auto& p : road->plan_view) {
        if (p.s <= s_clamped + 1e-9) {
            seg = &p;
        } else {
            break;
        }
    }

    double rx = 0.0, ry = 0.0, hdg = 0.0, curv = 0.0;
    EvalPlanSegment(*seg, s_clamped - seg->s, rx, ry, hdg, curv);

    double elev = EvalPolyList(road->elevations, s_clamped, 0.0);
    double delev_ds = EvalPolyListDeriv(road->elevations, s_clamped);
    double superelev = EvalPolyList(road->crossfalls, s_clamped, 0.0);
    double eff_cf = superelev;
    if (t > 1e-9 && !road->crossfall_left.empty()) {
        // Positive OpenDRIVE crossfall slopes downward away from the reference line.
        eff_cf -= EvalPolyList(road->crossfall_left, s_clamped, 0.0);
    } else if (t < -1e-9 && !road->crossfall_right.empty()) {
        eff_cf += EvalPolyList(road->crossfall_right, s_clamped, 0.0);
    }

    // Normal vector to reference line pointing left (+t): (-sin(hdg), cos(hdg)).
    double nx = -std::sin(hdg);
    double ny = std::cos(hdg);
    double cos_cf = std::cos(eff_cf);
    double sin_cf = std::sin(eff_cf);
    double px = rx + t * cos_cf * nx;
    double py = ry + t * cos_cf * ny;
    double pz = elev + t * sin_cf;

    // Pitch: rising elevation along +s means positive slope -> negative pitch in right-handed ENU
    // where +Y is left and positive Ry pitches nose down.
    double pitch = -std::atan(delev_ds);
    double roll = eff_cf;

    out.valid = true;
    out.road_id = road_id;
    out.s = s_clamped;
    out.t = t;
    out.position_enu = {px, py, pz};
    out.yaw_rad = hdg;
    out.pitch_rad = pitch;
    out.roll_rad = roll;
    out.curvature = curv;
    out.elevation_m = elev;
    out.crossfall_rad = eff_cf;
    out.pose_enu.translation = {static_cast<float>(px), static_cast<float>(py), static_cast<float>(pz)};
    out.pose_enu.rotation = Quatf::FromEulerZYX(
        static_cast<float>(roll), static_cast<float>(pitch), static_cast<float>(hdg));

    int32_t sec_idx = FindLaneSectionIndex(*road, s_clamped);
    out.lane_id = FindLaneAtLateralOffset(*road, s_clamped, t);
    if (sec_idx >= 0 && out.lane_id != 0) {
        const auto& sec = road->lane_sections[static_cast<size_t>(sec_idx)];
        double ds = std::max(0.0, s_clamped - sec.s_start);
        const auto& list = out.lane_id > 0 ? sec.left_lanes : sec.right_lanes;
        for (const auto& l : list) {
            if (l.lane_id == out.lane_id) {
                out.lane_width_m = EvaluateLaneWidth(l, ds);
                out.surface_material = l.surface_material;
                break;
            }
        }
    }
    return out;
}

RoadPose RoadGeometry::EvaluateLaneCenter(int64_t road_id, int32_t lane_id, double s) const {
    const RoadDefinition* road = FindRoad(road_id);
    if (!road) return {};
    double s_clamped = std::clamp(s, 0.0, road->length);
    int32_t sec_idx = FindLaneSectionIndex(*road, s_clamped);
    auto bounds = LaneLateralBounds(*road, sec_idx, lane_id, s_clamped);
    if (!bounds) return {};
    double t_center = 0.5 * (bounds->first + bounds->second);
    RoadPose p = EvaluatePose(road_id, s_clamped, t_center);
    p.lane_id = lane_id;
    p.lane_width_m = std::abs(bounds->second - bounds->first);
    return p;
}

// ---------------------------------------------------------------------------
// Module 2: LaneTopology
// ---------------------------------------------------------------------------

void LaneTopology::Rebuild(const RoadGeometry& geometry,
                           const std::vector<JunctionDef>& junctions) {
    nodes_.clear();

    auto blocks_crossing_outward = [](RoadMarkType m) {
        return m == RoadMarkType::kSolid || m == RoadMarkType::kSolidSolid ||
               m == RoadMarkType::kSolidBroken;
    };
    auto blocks_crossing_inward = [](RoadMarkType m) {
        return m == RoadMarkType::kSolid || m == RoadMarkType::kSolidSolid ||
               m == RoadMarkType::kBrokenSolid;
    };

    // 1. Create nodes for all non-center lanes.
    for (const auto& kv : geometry.Roads()) {
        const auto& road = kv.second;
        for (size_t si = 0; si < road.lane_sections.size(); ++si) {
            const auto& sec = road.lane_sections[si];
            auto add_lane = [&](const LaneDefinition& ld, bool is_left, RoadMarkType inner_mark) {
                LaneTopologyNode node;
                node.key = {road.road_id, static_cast<int32_t>(si), ld.lane_id};
                node.type = ld.type;
                if (ld.type != LaneType::kDriving) {
                    node.direction = TravelDirection::kNonDriving;
                } else {
                    // Right-hand traffic convention (OpenDRIVE default):
                    // lane_id < 0 drives +s, lane_id > 0 drives -s.
                    node.direction = is_left ? TravelDirection::kBackwardS : TravelDirection::kForwardS;
                }
                if (is_left) {
                    // In t-space: left_neighbor (+t) is outward (outer_mark),
                    // right_neighbor (-t) is inward (inner_mark).
                    node.legal_change_left = ld.allow_lane_change_left &&
                                             !blocks_crossing_outward(ld.outer_mark);
                    node.legal_change_right = ld.allow_lane_change_right &&
                                              !blocks_crossing_inward(inner_mark);
                } else {
                    // In t-space: right_neighbor (-t) is outward (outer_mark),
                    // left_neighbor (+t) is inward (inner_mark).
                    node.legal_change_right = ld.allow_lane_change_right &&
                                              !blocks_crossing_outward(ld.outer_mark);
                    node.legal_change_left = ld.allow_lane_change_left &&
                                             !blocks_crossing_inward(inner_mark);
                }
                nodes_[node.key] = std::move(node);
            };
            for (size_t i = 0; i < sec.left_lanes.size(); ++i) {
                RoadMarkType inner_mark = (i == 0) ? sec.center_mark : sec.left_lanes[i - 1].outer_mark;
                add_lane(sec.left_lanes[i], true, inner_mark);
            }
            for (size_t i = 0; i < sec.right_lanes.size(); ++i) {
                RoadMarkType inner_mark = (i == 0) ? sec.center_mark : sec.right_lanes[i - 1].outer_mark;
                add_lane(sec.right_lanes[i], false, inner_mark);
            }
        }
    }

    // 2. Wire left/right geometric neighbors & intra-road / inter-road pred/succ links.
    auto add_unique = [](std::vector<LaneKey>& vec, const LaneKey& k) {
        if (std::find(vec.begin(), vec.end(), k) == vec.end()) vec.push_back(k);
    };

    for (const auto& kv : geometry.Roads()) {
        const auto& road = kv.second;
        for (size_t si = 0; si < road.lane_sections.size(); ++si) {
            const auto& sec = road.lane_sections[si];

            // Order all lanes from rightmost to leftmost in t-space:
            // right_lanes reversed (-N .. -1), then left_lanes (+1 .. +M).
            std::vector<int32_t> ordered_ids;
            for (auto rit = sec.right_lanes.rbegin(); rit != sec.right_lanes.rend(); ++rit) {
                ordered_ids.push_back(rit->lane_id);
            }
            for (const auto& l : sec.left_lanes) {
                ordered_ids.push_back(l.lane_id);
            }
            for (size_t i = 0; i < ordered_ids.size(); ++i) {
                LaneKey cur{road.road_id, static_cast<int32_t>(si), ordered_ids[i]};
                auto it = nodes_.find(cur);
                if (it == nodes_.end()) continue;
                if (i > 0) {
                    it->second.right_neighbor =
                        LaneKey{road.road_id, static_cast<int32_t>(si), ordered_ids[i - 1]};
                }
                if (i + 1 < ordered_ids.size()) {
                    it->second.left_neighbor =
                        LaneKey{road.road_id, static_cast<int32_t>(si), ordered_ids[i + 1]};
                }
            }

            auto wire_lane_links = [&](const LaneDefinition& ld) {
                LaneKey cur{road.road_id, static_cast<int32_t>(si), ld.lane_id};
                auto it = nodes_.find(cur);
                if (it == nodes_.end()) return;
                // Left lanes (lane_id > 0) travel in the -s direction, so the s=s_start
                // (OpenDRIVE predecessor) boundary is their travel successor and the
                // s=s_end (OpenDRIVE successor) boundary is their travel predecessor.
                const bool backward_s = (ld.lane_id > 0);
                auto& s_start_target = backward_s ? it->second.successors : it->second.predecessors;
                auto& s_end_target = backward_s ? it->second.predecessors : it->second.successors;

                // OpenDRIVE predecessor link (s = s_start side)
                if (ld.predecessor_lane_id.has_value()) {
                    if (si > 0) {
                        LaneKey linked{road.road_id, static_cast<int32_t>(si - 1),
                                       *ld.predecessor_lane_id};
                        if (nodes_.count(linked)) add_unique(s_start_target, linked);
                    } else if (road.predecessor && road.predecessor->element_type == "road") {
                        const auto* pr = geometry.FindRoad(road.predecessor->element_id);
                        if (pr && !pr->lane_sections.empty()) {
                            int32_t target_sec =
                                (road.predecessor->contact_point == "start")
                                    ? 0
                                    : static_cast<int32_t>(pr->lane_sections.size() - 1);
                            LaneKey linked{pr->road_id, target_sec, *ld.predecessor_lane_id};
                            if (nodes_.count(linked)) add_unique(s_start_target, linked);
                        }
                    }
                }

                // OpenDRIVE successor link (s = s_end side)
                if (ld.successor_lane_id.has_value()) {
                    if (si + 1 < road.lane_sections.size()) {
                        LaneKey linked{road.road_id, static_cast<int32_t>(si + 1),
                                       *ld.successor_lane_id};
                        if (nodes_.count(linked)) add_unique(s_end_target, linked);
                    } else if (road.successor && road.successor->element_type == "road") {
                        const auto* sr = geometry.FindRoad(road.successor->element_id);
                        if (sr && !sr->lane_sections.empty()) {
                            int32_t target_sec =
                                (road.successor->contact_point == "end")
                                    ? static_cast<int32_t>(sr->lane_sections.size() - 1)
                                    : 0;
                            LaneKey linked{sr->road_id, target_sec, *ld.successor_lane_id};
                            if (nodes_.count(linked)) add_unique(s_end_target, linked);
                        }
                    }
                }
            };

            for (const auto& l : sec.left_lanes) wire_lane_links(l);
            for (const auto& r : sec.right_lanes) wire_lane_links(r);
        }
    }

    // 3. Wire junction incoming -> connecting -> ... -> outgoing links.
    for (const auto& j : junctions) {
        for (const auto& link : j.links) {
            if (nodes_.count(link.incoming) && nodes_.count(link.connecting)) {
                add_unique(nodes_[link.incoming].successors, link.connecting);
                add_unique(nodes_[link.connecting].predecessors, link.incoming);
            }
            if (nodes_.count(link.connecting) && nodes_.count(link.outgoing)) {
                // If the connecting road has multiple lane sections, follow intra-road
                // successors from the entry connecting lane to its exit lane before
                // attaching the outgoing link.
                LaneKey exit_connecting = link.connecting;
                std::set<LaneKey> visited_conn;
                visited_conn.insert(exit_connecting);
                while (true) {
                    const auto& n = nodes_[exit_connecting];
                    bool advanced = false;
                    for (const auto& succ : n.successors) {
                        if (succ.road_id == exit_connecting.road_id &&
                            visited_conn.insert(succ).second) {
                            exit_connecting = succ;
                            advanced = true;
                            break;
                        }
                    }
                    if (!advanced) break;
                }
                add_unique(nodes_[exit_connecting].successors, link.outgoing);
                add_unique(nodes_[link.outgoing].predecessors, exit_connecting);
            }
        }
    }
}

const LaneTopologyNode* LaneTopology::FindNode(const LaneKey& key) const {
    auto it = nodes_.find(key);
    return it == nodes_.end() ? nullptr : &it->second;
}

std::vector<LaneKey> LaneTopology::Predecessors(const LaneKey& key) const {
    const auto* n = FindNode(key);
    return n ? n->predecessors : std::vector<LaneKey>{};
}

std::vector<LaneKey> LaneTopology::Successors(const LaneKey& key) const {
    const auto* n = FindNode(key);
    return n ? n->successors : std::vector<LaneKey>{};
}

std::optional<LaneKey> LaneTopology::LeftNeighbor(const LaneKey& key) const {
    const auto* n = FindNode(key);
    return n ? n->left_neighbor : std::nullopt;
}

std::optional<LaneKey> LaneTopology::RightNeighbor(const LaneKey& key) const {
    const auto* n = FindNode(key);
    return n ? n->right_neighbor : std::nullopt;
}

bool LaneTopology::AreGeometricallyAdjacent(const LaneKey& a, const LaneKey& b) const {
    const auto* na = FindNode(a);
    if (!na) return false;
    return (na->left_neighbor && *na->left_neighbor == b) ||
           (na->right_neighbor && *na->right_neighbor == b);
}

bool LaneTopology::CanLegallyChangeLane(const LaneKey& from, const LaneKey& to) const {
    const auto* nf = FindNode(from);
    const auto* nt = FindNode(to);
    if (!nf || !nt) return false;
    if (nf->type != LaneType::kDriving || nt->type != LaneType::kDriving) return false;
    if (nf->direction != nt->direction) return false;  // Cannot cross opposing traffic legally.
    if (nf->left_neighbor && *nf->left_neighbor == to) return nf->legal_change_left;
    if (nf->right_neighbor && *nf->right_neighbor == to) return nf->legal_change_right;
    return false;
}

bool LaneTopology::IsReachable(const LaneKey& from, const LaneKey& to, uint32_t max_hops) const {
    if (from == to) return FindNode(from) != nullptr;
    if (!FindNode(from) || !FindNode(to)) return false;

    std::queue<std::pair<LaneKey, uint32_t>> q;
    std::set<LaneKey> visited;
    q.push({from, 0});
    visited.insert(from);

    while (!q.empty()) {
        auto [cur, hops] = q.front();
        q.pop();
        if (hops >= max_hops) continue;

        const auto* node = FindNode(cur);
        if (!node) continue;

        auto push_if_new = [&](const LaneKey& nxt) {
            if (nxt == to) return true;
            if (visited.insert(nxt).second) {
                q.push({nxt, hops + 1});
            }
            return false;
        };

        for (const auto& s : node->successors) {
            if (push_if_new(s)) return true;
        }
        if (node->left_neighbor && CanLegallyChangeLane(cur, *node->left_neighbor)) {
            if (push_if_new(*node->left_neighbor)) return true;
        }
        if (node->right_neighbor && CanLegallyChangeLane(cur, *node->right_neighbor)) {
            if (push_if_new(*node->right_neighbor)) return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Module 4: JunctionRegistry
// ---------------------------------------------------------------------------

void JunctionRegistry::AddJunction(JunctionDef junction) {
    int64_t id = junction.junction_id;
    junctions_[id] = std::move(junction);
}

const JunctionDef* JunctionRegistry::FindJunction(int64_t junction_id) const {
    auto it = junctions_.find(junction_id);
    return it == junctions_.end() ? nullptr : &it->second;
}

std::vector<JunctionLaneLink> JunctionRegistry::ConnectionsFromIncoming(
    const LaneKey& incoming) const {
    std::vector<JunctionLaneLink> out;
    for (const auto& kv : junctions_) {
        for (const auto& link : kv.second.links) {
            if (link.incoming == incoming) out.push_back(link);
        }
    }
    return out;
}

std::vector<ConflictZone> JunctionRegistry::ConflictZonesForLane(const LaneKey& lane) const {
    std::vector<ConflictZone> out;
    for (const auto& kv : junctions_) {
        for (const auto& cz : kv.second.conflict_zones) {
            if (cz.lane_a == lane || cz.lane_b == lane) out.push_back(cz);
        }
    }
    return out;
}

std::vector<CrosswalkDef> JunctionRegistry::CrosswalksOnRoad(int64_t road_id) const {
    std::vector<CrosswalkDef> out;
    for (const auto& kv : junctions_) {
        for (const auto& cw : kv.second.crosswalks) {
            if (cw.road_id == road_id) out.push_back(cw);
        }
    }
    return out;
}

std::vector<JunctionDef> JunctionRegistry::AllJunctions() const {
    std::vector<JunctionDef> out;
    out.reserve(junctions_.size());
    for (const auto& kv : junctions_) out.push_back(kv.second);
    return out;
}

// ---------------------------------------------------------------------------
// Module 5: TrafficSignalController
// ---------------------------------------------------------------------------

void TrafficSignalController::Clear() {
    signals_.clear();
    overrides_.clear();
}

void TrafficSignalController::RegisterSignal(const TrafficSignalDef& def) {
    signals_[def.signal_id] = def;
}

const TrafficSignalDef* TrafficSignalController::FindSignal(const std::string& signal_id) const {
    auto it = signals_.find(signal_id);
    return it == signals_.end() ? nullptr : &it->second;
}

std::vector<const TrafficSignalDef*> TrafficSignalController::SignalsInGroup(
    const std::string& group_id) const {
    std::vector<const TrafficSignalDef*> out;
    for (const auto& kv : signals_) {
        if (kv.second.group_id == group_id) out.push_back(&kv.second);
    }
    return out;
}

std::vector<const TrafficSignalDef*> TrafficSignalController::SignalsControllingLane(
    int64_t road_id, int32_t lane_id) const {
    std::vector<const TrafficSignalDef*> out;
    for (const auto& kv : signals_) {
        const auto& sig = kv.second;
        if (sig.road_id != road_id) continue;
        // OpenDRIVE signal orientation: "+" applies to +s travel (lane_id < 0),
        // "-" applies to -s travel (lane_id > 0), "none"/empty applies to both.
        if (lane_id < 0 && sig.orientation == "-") continue;
        if (lane_id > 0 && sig.orientation == "+") continue;
        if (sig.controlled_lanes.empty() ||
            std::find(sig.controlled_lanes.begin(), sig.controlled_lanes.end(), lane_id) !=
                sig.controlled_lanes.end()) {
            out.push_back(&sig);
        }
    }
    return out;
}

void TrafficSignalController::SetScenarioOverride(const std::string& signal_id,
                                                  SignalPhase phase,
                                                  RationalTime effective_time,
                                                  const std::string& source_id) {
    auto& list = overrides_[signal_id];
    OverrideEvent ev{effective_time, true, phase, source_id};
    auto pos = std::upper_bound(
        list.begin(), list.end(), effective_time,
        [](const RationalTime& lhs, const OverrideEvent& rhs) { return lhs < rhs.effective_time; });
    list.insert(pos, std::move(ev));
}

void TrafficSignalController::ClearScenarioOverride(const std::string& signal_id,
                                                    RationalTime restore_time) {
    auto& list = overrides_[signal_id];
    OverrideEvent ev{restore_time, false, SignalPhase::kOff, ""};
    auto pos = std::upper_bound(
        list.begin(), list.end(), restore_time,
        [](const RationalTime& lhs, const OverrideEvent& rhs) { return lhs < rhs.effective_time; });
    list.insert(pos, std::move(ev));
}

SignalPhase TrafficSignalController::EvaluateDefaultCycle(const TrafficSignalDef& def,
                                                          double t_s,
                                                          double* remaining_s) const {
    if (def.default_cycle.empty()) {
        if (remaining_s) *remaining_s = 0.0;
        return SignalPhase::kGreen;
    }
    double total = 0.0;
    for (const auto& p : def.default_cycle) {
        total += std::max(0.0, p.duration_s);
    }
    if (total <= 1e-9) {
        if (remaining_s) *remaining_s = 0.0;
        return def.default_cycle.front().phase;
    }
    double mod = std::fmod(t_s + def.cycle_phase_offset_s, total);
    if (mod < 0.0) mod += total;
    double acc = 0.0;
    for (const auto& p : def.default_cycle) {
        double dur = std::max(0.0, p.duration_s);
        if (mod < acc + dur) {
            if (remaining_s) *remaining_s = (acc + dur) - mod;
            return p.phase;
        }
        acc += dur;
    }
    if (remaining_s) *remaining_s = 0.0;
    return def.default_cycle.back().phase;
}

TrafficSignalState TrafficSignalController::Evaluate(const std::string& signal_id,
                                                     RationalTime t,
                                                     uint32_t road_version) const {
    TrafficSignalState st;
    st.signal_id = signal_id;
    st.evaluated_time = t;
    st.road_version = road_version;

    const auto* def = FindSignal(signal_id);
    if (!def) return st;

    st.valid = true;
    st.group_id = def->group_id;
    st.stop_line_s = def->stop_line_s > 0.0 ? def->stop_line_s : def->s;

    // Check latest scenario override event with effective_time <= t.
    auto oit = overrides_.find(signal_id);
    if (oit != overrides_.end()) {
        const OverrideEvent* latest = nullptr;
        for (const auto& ev : oit->second) {
            if (ev.effective_time <= t) {
                latest = &ev;
            } else {
                break;
            }
        }
        if (latest && latest->active) {
            st.phase = latest->phase;
            st.control_source = SignalControlSource::kScenarioOverride;
            st.override_source_id = latest->source_id;
            st.remaining_phase_time_s = 0.0;
            return st;
        }
    }

    st.control_source = SignalControlSource::kDefaultController;
    st.phase = EvaluateDefaultCycle(*def, t.ToSecondsDouble(), &st.remaining_phase_time_s);
    return st;
}

std::optional<TrafficSignalState> TrafficSignalController::QueryAheadSignal(
    int64_t road_id, int32_t lane_id, double current_s, RationalTime t,
    double lookahead_m, uint32_t road_version) const {
    auto list = SignalsControllingLane(road_id, lane_id);
    const TrafficSignalDef* best = nullptr;
    double best_dist = lookahead_m + 1.0;

    for (const auto* sig : list) {
        double stop_s = sig->stop_line_s > 0.0 ? sig->stop_line_s : sig->s;
        double dist = (lane_id > 0) ? (current_s - stop_s) : (stop_s - current_s);
        if (dist >= 0.0 && dist <= lookahead_m && dist < best_dist) {
            best_dist = dist;
            best = sig;
        }
    }
    if (!best) return std::nullopt;
    TrafficSignalState st = Evaluate(best->signal_id, t, road_version);
    st.distance_to_stop_line_m = best_dist;
    return st;
}

// ---------------------------------------------------------------------------
// Module 6: TrafficRulesEngine
// ---------------------------------------------------------------------------

TrafficRulesQueryResult TrafficRulesEngine::QueryRules(
    const RoadGeometry& geometry,
    const LaneTopology& topology,
    const JunctionRegistry& junctions,
    const TrafficSignalController& signals,
    const LaneKey& lane,
    double s,
    RationalTime t,
    uint32_t road_version) const {
    TrafficRulesQueryResult res;
    res.lane = lane;
    res.s = s;
    res.road_version = road_version;

    const auto* road = geometry.FindRoad(lane.road_id);
    if (!road) return res;
    res.valid = true;
    res.valid_s_range = {0.0, road->length};

    if (const auto* node = topology.FindNode(lane)) {
        res.travel_direction = node->direction;
    }

    // 1. Check lane-level speed limit, then road default.
    if (lane.lane_section_index >= 0 &&
        lane.lane_section_index < static_cast<int32_t>(road->lane_sections.size())) {
        const auto& sec = road->lane_sections[static_cast<size_t>(lane.lane_section_index)];
        res.valid_s_range = {sec.s_start, sec.s_end};
        const auto& list = lane.lane_id > 0 ? sec.left_lanes : sec.right_lanes;
        for (const auto& ld : list) {
            if (ld.lane_id == lane.lane_id) {
                if (ld.speed_limit_mps.has_value()) {
                    res.speed_limit_mps = ld.speed_limit_mps;
                    res.speed_limit_unknown = false;
                    res.speed_rule_source =
                        ld.speed_rule_source.empty() ? "opendrive_lane_speed" : ld.speed_rule_source;
                }
                break;
            }
        }
    }

    if (res.speed_limit_unknown && road->default_speed_limit_mps.has_value()) {
        res.speed_limit_mps = road->default_speed_limit_mps;
        res.speed_limit_unknown = false;
        res.speed_rule_source =
            road->speed_rule_source.empty() ? "road_default" : road->speed_rule_source;
    }

    // 2. Junction turn rules & yield conflicts.
    auto jlinks = junctions.ConnectionsFromIncoming(lane);
    if (!jlinks.empty()) {
        res.turn_rules_unknown = false;
        for (const auto& jl : jlinks) {
            if (std::find(res.allowed_turns.begin(), res.allowed_turns.end(), jl.movement) ==
                res.allowed_turns.end()) {
                res.allowed_turns.push_back(jl.movement);
            }
        }
    }
    for (const auto& cz : junctions.ConflictZonesForLane(lane)) {
        if (cz.priority_lane.IsValid() && cz.priority_lane != lane) {
            res.yield_to_lanes.push_back(cz.priority_lane);
        }
    }

    // 3. Apply explicit rule overrides.
    for (const auto& ov : overrides_) {
        if (ov.lane == lane && s >= ov.s_start - 1e-6 && s <= ov.s_end + 1e-6) {
            if (ov.speed_limit_mps.has_value()) {
                res.speed_limit_mps = ov.speed_limit_mps;
                res.speed_limit_unknown = false;
                res.speed_rule_source = ov.rule_source;
                res.valid_s_range = {ov.s_start, ov.s_end};
            }
            if (!ov.allowed_turns.empty()) {
                res.allowed_turns = ov.allowed_turns;
                res.turn_rules_unknown = false;
            }
            for (const auto& yl : ov.yield_to_lanes) {
                res.yield_to_lanes.push_back(yl);
            }
        }
    }

    // 4. Attach active signals controlling this lane.
    for (const auto* sig : signals.SignalsControllingLane(lane.road_id, lane.lane_id)) {
        auto st = signals.Evaluate(sig->signal_id, t, road_version);
        st.distance_to_stop_line_m =
            (lane.lane_id > 0) ? (s - st.stop_line_s) : (st.stop_line_s - s);
        res.active_signals.push_back(std::move(st));
    }

    res.has_unknown_tags = res.speed_limit_unknown || res.turn_rules_unknown;
    return res;
}

// ---------------------------------------------------------------------------
// Module 8: RoadSpatialIndex
// ---------------------------------------------------------------------------

RoadSpatialIndex::RoadSpatialIndex(float cell_size_m)
    : cell_size_m_(std::max(1.0f, cell_size_m)) {}

void RoadSpatialIndex::Clear() {
    entries_.clear();
    grid_.clear();
}

void RoadSpatialIndex::Rebuild(const RoadGeometry& geometry, float tile_size_m) {
    Clear();
    const double step_m = 20.0;

    for (const auto& kv : geometry.Roads()) {
        const auto& road = kv.second;
        if (road.length <= 0.0) continue;

        double s = 0.0;
        while (s < road.length - 1e-6) {
            double s_end = std::min(road.length, s + step_m);
            RoadSpatialCellEntry entry;
            entry.road_id = road.road_id;
            entry.s_start = s;
            entry.s_end = s_end;
            entry.elevation_level = road.elevation_level;
            entry.is_tunnel = road.is_tunnel;

            // Sample start, mid, end across actual left/right road lane width envelope.
            double samples[3] = {s, 0.5 * (s + s_end), s_end};
            double max_half_width = 0.0;
            for (double ss : samples) {
                double offset = geometry.EvaluateLaneOffset(road, ss);
                double t_left = offset;
                double t_right = offset;
                int32_t sec_idx = geometry.FindLaneSectionIndex(road, ss);
                if (sec_idx >= 0) {
                    const auto& sec = road.lane_sections[static_cast<size_t>(sec_idx)];
                    double ds = std::max(0.0, ss - sec.s_start);
                    for (const auto& l : sec.left_lanes) t_left += geometry.EvaluateLaneWidth(l, ds);
                    for (const auto& r : sec.right_lanes) t_right -= geometry.EvaluateLaneWidth(r, ds);
                }
                max_half_width = std::max({max_half_width, std::abs(t_left), std::abs(t_right)});
                const double t_samples[3] = {t_right, 0.0, t_left};
                for (double tt : t_samples) {
                    RoadPose p = geometry.EvaluatePose(road.road_id, ss, tt);
                    if (!p.valid) continue;
                    Vec3f pt{static_cast<float>(p.position_enu.x),
                             static_cast<float>(p.position_enu.y),
                             static_cast<float>(p.position_enu.z)};
                    entry.bounds.Expand(pt);
                }
            }
            // Small safety padding beyond actual road edges (or 4 m if road has no lanes).
            float pad_m = (max_half_width > 1e-3) ? 2.0f : 4.0f;
            entry.bounds.ExpandMargin(pad_m);

            Vec3f center = entry.bounds.Center();
            ChunkedEnuPos chunk = ChunkedEnuPos::FromEnuFloat(center, tile_size_m);
            entry.tile_x = chunk.tile_x;
            entry.tile_y = chunk.tile_y;

            size_t idx = entries_.size();
            entries_.push_back(entry);

            int32_t cx_min = static_cast<int32_t>(std::floor(entry.bounds.min.x / cell_size_m_));
            int32_t cx_max = static_cast<int32_t>(std::floor(entry.bounds.max.x / cell_size_m_));
            int32_t cy_min = static_cast<int32_t>(std::floor(entry.bounds.min.y / cell_size_m_));
            int32_t cy_max = static_cast<int32_t>(std::floor(entry.bounds.max.y / cell_size_m_));
            for (int32_t cx = cx_min; cx <= cx_max; ++cx) {
                for (int32_t cy = cy_min; cy <= cy_max; ++cy) {
                    grid_[{cx, cy}].push_back(idx);
                }
            }
            s = s_end;
        }
    }
}

std::vector<RoadSpatialCellEntry> RoadSpatialIndex::QueryEntries(const Vec3f& enu_pos,
                                                                 float search_radius_m) const {
    std::vector<RoadSpatialCellEntry> out;
    int32_t cx_min = static_cast<int32_t>(std::floor((enu_pos.x - search_radius_m) / cell_size_m_));
    int32_t cx_max = static_cast<int32_t>(std::floor((enu_pos.x + search_radius_m) / cell_size_m_));
    int32_t cy_min = static_cast<int32_t>(std::floor((enu_pos.y - search_radius_m) / cell_size_m_));
    int32_t cy_max = static_cast<int32_t>(std::floor((enu_pos.y + search_radius_m) / cell_size_m_));

    std::set<size_t> seen;
    for (int32_t cx = cx_min; cx <= cx_max; ++cx) {
        for (int32_t cy = cy_min; cy <= cy_max; ++cy) {
            auto it = grid_.find({cx, cy});
            if (it == grid_.end()) continue;
            for (size_t idx : it->second) {
                if (seen.insert(idx).second) {
                    out.push_back(entries_[idx]);
                }
            }
        }
    }
    return out;
}

std::vector<int64_t> RoadSpatialIndex::QueryCandidateRoads(const Vec3f& enu_pos,
                                                           float search_radius_m) const {
    auto entries = QueryEntries(enu_pos, search_radius_m);
    std::set<int64_t> ids;
    for (const auto& e : entries) ids.insert(e.road_id);
    return {ids.begin(), ids.end()};
}

// ---------------------------------------------------------------------------
// RoadNetwork Unified Implementation (including Module 3 & Module 7 & XODR)
// ---------------------------------------------------------------------------

void RoadNetwork::AddRoad(RoadDefinition road) {
    geometry_.AddRoad(std::move(road));
}

void RoadNetwork::AddJunction(JunctionDef junction) {
    junctions_.AddJunction(std::move(junction));
}

void RoadNetwork::RegisterSignal(const TrafficSignalDef& signal) {
    signals_.RegisterSignal(signal);
}

void RoadNetwork::RebuildIndices() {
    topology_.Rebuild(geometry_, junctions_.AllJunctions());
    spatial_index_.Rebuild(geometry_);
}

RoadNetwork RoadNetwork::BuildBuiltinStraightRoadV1() {
    RoadNetwork net;
    net.map_id_ = "builtin/straight_road_v1";
    net.road_version_ = 1;

    RoadDefinition road;
    road.road_id = 1;
    road.name = "builtin_straight_road_v1";
    road.length = 600.0;
    road.elevation_level = 0;
    road.default_speed_limit_mps = 22.222222;  // 80 km/h
    road.speed_rule_source = "builtin_default";

    PlanGeometrySegment line;
    line.kind = PlanGeometryKind::kLine;
    line.s = 0.0;
    line.x = 0.0;
    line.y = 0.0;
    line.hdg = 0.0;  // East (+X)
    line.length = 600.0;
    road.plan_view.push_back(line);

    LaneSectionDef sec;
    sec.s_start = 0.0;
    sec.s_end = 600.0;

    auto make_lane = [](int32_t id, RoadMarkType mark, bool left_ok, bool right_ok) {
        LaneDefinition ld;
        ld.lane_id = id;
        ld.type = LaneType::kDriving;
        ld.widths.push_back(CubicPoly{0.0, 3.5, 0.0, 0.0, 0.0});
        ld.speed_limit_mps = 22.222222;
        ld.speed_rule_source = "builtin_straight_road_v1";
        ld.outer_mark = mark;
        ld.allow_lane_change_left = left_ok;
        ld.allow_lane_change_right = right_ok;
        ld.surface_material = MaterialHandle{BuiltinMaterialId::kAsphalt, 1};
        return ld;
    };

    // 4 driving lanes: +1, +2 (North/left, Westbound), -1, -2 (South/right, Eastbound)
    sec.left_lanes.push_back(make_lane(1, RoadMarkType::kBroken, true, false));
    sec.left_lanes.push_back(make_lane(2, RoadMarkType::kSolid, false, true));
    sec.right_lanes.push_back(make_lane(-1, RoadMarkType::kBroken, false, true));
    sec.right_lanes.push_back(make_lane(-2, RoadMarkType::kSolid, true, false));
    road.lane_sections.push_back(std::move(sec));

    net.AddRoad(std::move(road));
    net.RebuildIndices();
    return net;
}

RoadLoadResult RoadNetwork::LoadFromOpenDriveFile(const std::string& file_path,
                                                  uint32_t road_version) {
    std::ifstream ifs(file_path);
    if (!ifs.is_open()) {
        return {false, SimErrorCode::kMapAssetMissing,
                "Failed to open OpenDRIVE file: " + file_path, road_version};
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return LoadFromOpenDriveXml(oss.str(), file_path, road_version);
}

RoadLoadResult RoadNetwork::LoadFromOpenDriveXml(const std::string& xml_content,
                                                 const std::string& map_id,
                                                 uint32_t road_version) {
    XmlNode root;
    std::string parse_err;
    SimpleXmlParser parser(xml_content);
    if (!parser.Parse(root, &parse_err)) {
        return {false, SimErrorCode::kInvalidArgument,
                "OpenDRIVE XML parse failed: " + parse_err, road_version};
    }
    if (root.tag != "OpenDRIVE") {
        return {false, SimErrorCode::kInvalidArgument,
                "Expected <OpenDRIVE> root element, got <" + root.tag + ">", road_version};
    }

    geometry_.Clear();
    junctions_.Clear();
    signals_.Clear();
    rules_.Clear();
    map_id_ = map_id;
    road_version_ = road_version;

    // Parse <road> elements.
    for (const XmlNode* rnode : root.FindChildren("road")) {
        RoadDefinition road;
        road.road_id = rnode->AttrInt64("id", 0);
        road.name = rnode->AttrStr("name");
        road.length = rnode->AttrDouble("length", 0.0);
        road.junction_id = rnode->AttrInt64("junction", -1);
        road.elevation_level = static_cast<int32_t>(rnode->AttrInt64("elevationLevel", 0));

        if (const XmlNode* link = rnode->FindChild("link")) {
            if (const XmlNode* pred = link->FindChild("predecessor")) {
                road.predecessor = RoadLinkRef{
                    pred->AttrStr("elementType"), pred->AttrInt64("elementId", 0),
                    pred->AttrStr("contactPoint", "end")};
            }
            if (const XmlNode* succ = link->FindChild("successor")) {
                road.successor = RoadLinkRef{
                    succ->AttrStr("elementType"), succ->AttrInt64("elementId", 0),
                    succ->AttrStr("contactPoint", "start")};
            }
        }

        if (const XmlNode* type_node = rnode->FindChild("type")) {
            if (const XmlNode* sp = type_node->FindChild("speed")) {
                road.default_speed_limit_mps =
                    ConvertSpeedToMps(sp->AttrDouble("max", 0.0), sp->AttrStr("unit", "m/s"));
                road.speed_rule_source = "opendrive_road_type";
            }
        }

        if (const XmlNode* pv = rnode->FindChild("planView")) {
            for (const XmlNode* g : pv->FindChildren("geometry")) {
                PlanGeometrySegment seg;
                seg.s = g->AttrDouble("s", 0.0);
                seg.x = g->AttrDouble("x", 0.0);
                seg.y = g->AttrDouble("y", 0.0);
                seg.hdg = g->AttrDouble("hdg", 0.0);
                seg.length = g->AttrDouble("length", 0.0);
                if (const XmlNode* line = g->FindChild("line")) {
                    (void)line;
                    seg.kind = PlanGeometryKind::kLine;
                } else if (const XmlNode* arc = g->FindChild("arc")) {
                    seg.kind = PlanGeometryKind::kArc;
                    seg.curvature = arc->AttrDouble("curvature", 0.0);
                } else if (const XmlNode* sp = g->FindChild("spiral")) {
                    seg.kind = PlanGeometryKind::kSpiral;
                    seg.curvature = sp->AttrDouble("curvStart", 0.0);
                    seg.curvature_end = sp->AttrDouble("curvEnd", 0.0);
                } else if (const XmlNode* p3 = g->FindChild("poly3")) {
                    seg.kind = PlanGeometryKind::kPoly3;
                    seg.a_v = p3->AttrDouble("a", 0.0);
                    seg.b_v = p3->AttrDouble("b", 0.0);
                    seg.c_v = p3->AttrDouble("c", 0.0);
                    seg.d_v = p3->AttrDouble("d", 0.0);
                } else if (const XmlNode* pp3 = g->FindChild("paramPoly3")) {
                    seg.kind = PlanGeometryKind::kParamPoly3;
                    seg.a_u = pp3->AttrDouble("aU", 0.0);
                    seg.b_u = pp3->AttrDouble("bU", 1.0);
                    seg.c_u = pp3->AttrDouble("cU", 0.0);
                    seg.d_u = pp3->AttrDouble("dU", 0.0);
                    seg.a_v = pp3->AttrDouble("aV", 0.0);
                    seg.b_v = pp3->AttrDouble("bV", 0.0);
                    seg.c_v = pp3->AttrDouble("cV", 0.0);
                    seg.d_v = pp3->AttrDouble("dV", 0.0);
                    const std::string p_range = pp3->AttrStr("pRange", "normalized");
                    seg.p_range_arc_length = (p_range == "arcLength");
                } else {
                    std::string unknown_tag = g->children.empty() ? "<empty>" : ("<" + g->children.front().tag + ">");
                    return {false, SimErrorCode::kInvalidArgument,
                            "Unsupported or missing OpenDRIVE <geometry> child " + unknown_tag +
                                " on road " + std::to_string(road.road_id),
                            road_version};
                }
                road.plan_view.push_back(seg);
            }
        }

        if (const XmlNode* ep = rnode->FindChild("elevationProfile")) {
            for (const XmlNode* el : ep->FindChildren("elevation")) {
                CubicPoly p{el->AttrDouble("s", 0.0), el->AttrDouble("a", 0.0),
                            el->AttrDouble("b", 0.0), el->AttrDouble("c", 0.0),
                            el->AttrDouble("d", 0.0)};
                road.elevations.push_back(p);
            }
            // Infer elevation_level if not explicitly tagged and road sits significantly elevated.
            if (!rnode->HasAttr("elevationLevel") && !road.elevations.empty()) {
                double z0 = road.elevations.front().a;
                if (z0 >= 3.0) road.elevation_level = 1;
                else if (z0 <= -3.0) road.elevation_level = -1;
            }
        }

        if (const XmlNode* lp = rnode->FindChild("lateralProfile")) {
            for (const XmlNode* se : lp->FindChildren("superelevation")) {
                CubicPoly p{se->AttrDouble("s", 0.0), se->AttrDouble("a", 0.0),
                            se->AttrDouble("b", 0.0), se->AttrDouble("c", 0.0),
                            se->AttrDouble("d", 0.0)};
                road.crossfalls.push_back(p);
            }
            for (const XmlNode* cf : lp->FindChildren("crossfall")) {
                CubicPoly p{cf->AttrDouble("s", 0.0), cf->AttrDouble("a", 0.0),
                            cf->AttrDouble("b", 0.0), cf->AttrDouble("c", 0.0),
                            cf->AttrDouble("d", 0.0)};
                std::string side = cf->AttrStr("side", "both");
                if (side == "left" || side == "both" || side.empty()) {
                    road.crossfall_left.push_back(p);
                }
                if (side == "right" || side == "both" || side.empty()) {
                    road.crossfall_right.push_back(p);
                }
            }
        }

        if (const XmlNode* lanes_node = rnode->FindChild("lanes")) {
            for (const XmlNode* lo : lanes_node->FindChildren("laneOffset")) {
                road.lane_offsets.push_back(CubicPoly{
                    lo->AttrDouble("s", 0.0), lo->AttrDouble("a", 0.0),
                    lo->AttrDouble("b", 0.0), lo->AttrDouble("c", 0.0),
                    lo->AttrDouble("d", 0.0)});
            }

            for (const XmlNode* ls : lanes_node->FindChildren("laneSection")) {
                LaneSectionDef sec;
                sec.s_start = ls->AttrDouble("s", 0.0);

                // Parse center lane (id=0) roadMark for centerline marking rules.
                if (const XmlNode* center_node = ls->FindChild("center")) {
                    for (const XmlNode* ln : center_node->FindChildren("lane")) {
                        if (ln->AttrInt64("id", 0) == 0) {
                            if (const XmlNode* rm = ln->FindChild("roadMark")) {
                                sec.center_mark = ParseRoadMarkType(rm->AttrStr("type", "solid"));
                            }
                            break;
                        }
                    }
                }

                auto parse_side = [&](const XmlNode* side_node, std::vector<LaneDefinition>& dst) {
                    if (!side_node) return;
                    for (const XmlNode* ln : side_node->FindChildren("lane")) {
                        int32_t lid = static_cast<int32_t>(ln->AttrInt64("id", 0));
                        if (lid == 0) continue;
                        LaneDefinition ld;
                        ld.lane_id = lid;
                        ld.type = ParseLaneType(ln->AttrStr("type", "driving"));
                        if (const XmlNode* ll = ln->FindChild("link")) {
                            if (const XmlNode* p = ll->FindChild("predecessor")) {
                                ld.predecessor_lane_id =
                                    static_cast<int32_t>(p->AttrInt64("id", 0));
                            }
                            if (const XmlNode* s = ll->FindChild("successor")) {
                                ld.successor_lane_id =
                                    static_cast<int32_t>(s->AttrInt64("id", 0));
                            }
                        }
                        for (const XmlNode* w : ln->FindChildren("width")) {
                            ld.widths.push_back(CubicPoly{
                                w->AttrDouble("sOffset", 0.0), w->AttrDouble("a", 3.5),
                                w->AttrDouble("b", 0.0), w->AttrDouble("c", 0.0),
                                w->AttrDouble("d", 0.0)});
                        }
                        if (const XmlNode* sp = ln->FindChild("speed")) {
                            ld.speed_limit_mps = ConvertSpeedToMps(
                                sp->AttrDouble("max", 0.0), sp->AttrStr("unit", "m/s"));
                            ld.speed_rule_source = "opendrive_lane_speed";
                        }
                        if (const XmlNode* rm = ln->FindChild("roadMark")) {
                            ld.outer_mark = ParseRoadMarkType(rm->AttrStr("type", "broken"));
                            // Solid outer_mark restricts ONLY outward lane change (not inward!).
                            if (ld.outer_mark == RoadMarkType::kSolid ||
                                ld.outer_mark == RoadMarkType::kSolidSolid ||
                                ld.outer_mark == RoadMarkType::kSolidBroken) {
                                if (lid < 0) {
                                    ld.allow_lane_change_right = false;
                                } else {
                                    ld.allow_lane_change_left = false;
                                }
                            }
                        }
                        dst.push_back(std::move(ld));
                    }
                };

                parse_side(ls->FindChild("left"), sec.left_lanes);
                parse_side(ls->FindChild("right"), sec.right_lanes);
                road.lane_sections.push_back(std::move(sec));
            }
        }

        if (const XmlNode* sigs_node = rnode->FindChild("signals")) {
            for (const XmlNode* sn : sigs_node->FindChildren("signal")) {
                TrafficSignalDef sig;
                sig.signal_id = sn->AttrStr("id");
                sig.group_id = sn->AttrStr("name", sig.signal_id);
                sig.road_id = road.road_id;
                sig.s = sn->AttrDouble("s", 0.0);
                sig.t = sn->AttrDouble("t", 0.0);
                sig.z_offset = sn->AttrDouble("zOffset", 4.5);
                sig.orientation = sn->AttrStr("orientation", "+");
                sig.stop_line_s = sig.s;
                for (const XmlNode* v : sn->FindChildren("validity")) {
                    int32_t from_l = static_cast<int32_t>(v->AttrInt64("fromLane", 0));
                    int32_t to_l = static_cast<int32_t>(v->AttrInt64("toLane", 0));
                    int32_t lo = std::min(from_l, to_l);
                    int32_t hi = std::max(from_l, to_l);
                    for (int32_t l = lo; l <= hi; ++l) {
                        if (l != 0) sig.controlled_lanes.push_back(l);
                    }
                }
                sig.default_cycle = {
                    {SignalPhase::kGreen, 30.0},
                    {SignalPhase::kYellow, 3.0},
                    {SignalPhase::kRed, 27.0},
                };
                road.stop_lines_s.push_back(sig.stop_line_s);
                road.directional_stop_lines.push_back(RoadStopLine{sig.stop_line_s, sig.orientation});
                signals_.RegisterSignal(sig);
            }
        }

        geometry_.AddRoad(std::move(road));
    }

    // Parse <junction> elements.
    for (const XmlNode* jnode : root.FindChildren("junction")) {
        JunctionDef jdef;
        jdef.junction_id = jnode->AttrInt64("id", 0);
        jdef.name = jnode->AttrStr("name");

        for (const XmlNode* conn : jnode->FindChildren("connection")) {
            int64_t inc_road = conn->AttrInt64("incomingRoad", 0);
            int64_t conn_road = conn->AttrInt64("connectingRoad", 0);
            std::string contact_point = conn->AttrStr("contactPoint", "start");
            const RoadDefinition* cr = geometry_.FindRoad(conn_road);
            const RoadDefinition* ir = geometry_.FindRoad(inc_road);

            bool ir_pred_is_junction = ir && ir->predecessor &&
                                       ir->predecessor->element_type == "junction" &&
                                       ir->predecessor->element_id == jdef.junction_id;
            bool ir_succ_is_junction = ir && ir->successor &&
                                       ir->successor->element_type == "junction" &&
                                       ir->successor->element_id == jdef.junction_id;

            int32_t conn_entry_sec = 0;
            if (cr && !cr->lane_sections.empty()) {
                conn_entry_sec = (contact_point == "end")
                                     ? static_cast<int32_t>(cr->lane_sections.size() - 1)
                                     : 0;
            }

            for (const XmlNode* ll : conn->FindChildren("laneLink")) {
                int32_t from_l = static_cast<int32_t>(ll->AttrInt64("from", 0));
                int32_t to_l = static_cast<int32_t>(ll->AttrInt64("to", 0));

                int32_t inc_sec = 0;
                if (ir && !ir->lane_sections.empty()) {
                    if (ir_pred_is_junction && !ir_succ_is_junction) {
                        inc_sec = 0;
                    } else if (ir_succ_is_junction && !ir_pred_is_junction) {
                        inc_sec = static_cast<int32_t>(ir->lane_sections.size() - 1);
                    } else {
                        // Both or neither linked explicitly: use lane travel direction.
                        inc_sec = (from_l > 0)
                                      ? 0
                                      : static_cast<int32_t>(ir->lane_sections.size() - 1);
                    }
                }

                JunctionLaneLink jlink;
                jlink.incoming = {inc_road, inc_sec, from_l};
                jlink.connecting = {conn_road, conn_entry_sec, to_l};

                // Resolve outgoing from connecting road's exit boundary based on contactPoint:
                // contactPoint="start" exits at s=length (cr->successor),
                // contactPoint="end" exits at s=0 (cr->predecessor).
                if (cr) {
                    const bool enter_at_end = (contact_point == "end");
                    const std::optional<RoadLinkRef>& exit_link =
                        enter_at_end ? cr->predecessor : cr->successor;
                    if (exit_link && exit_link->element_type == "road") {
                        int32_t cur_lane_id = to_l;
                        int32_t out_lane_id = to_l;
                        if (!cr->lane_sections.empty()) {
                            auto find_lane_def = [](const LaneSectionDef& sec, int32_t lid)
                                -> const LaneDefinition* {
                                const auto& list = lid > 0 ? sec.left_lanes : sec.right_lanes;
                                for (const auto& ld : list) {
                                    if (ld.lane_id == lid) return &ld;
                                }
                                return nullptr;
                            };
                            if (enter_at_end) {
                                for (int32_t si = static_cast<int32_t>(cr->lane_sections.size()) - 1;
                                     si >= 0; --si) {
                                    const auto* ld = find_lane_def(
                                        cr->lane_sections[static_cast<size_t>(si)], cur_lane_id);
                                    if (ld && ld->predecessor_lane_id.has_value()) {
                                        if (si > 0) {
                                            cur_lane_id = *ld->predecessor_lane_id;
                                        } else {
                                            out_lane_id = *ld->predecessor_lane_id;
                                        }
                                    } else if (si == 0) {
                                        out_lane_id = cur_lane_id;
                                    }
                                }
                            } else {
                                const int32_t nsec = static_cast<int32_t>(cr->lane_sections.size());
                                for (int32_t si = 0; si < nsec; ++si) {
                                    const auto* ld = find_lane_def(
                                        cr->lane_sections[static_cast<size_t>(si)], cur_lane_id);
                                    if (ld && ld->successor_lane_id.has_value()) {
                                        if (si + 1 < nsec) {
                                            cur_lane_id = *ld->successor_lane_id;
                                        } else {
                                            out_lane_id = *ld->successor_lane_id;
                                        }
                                    } else if (si + 1 == nsec) {
                                        out_lane_id = cur_lane_id;
                                    }
                                }
                            }
                        }
                        int32_t out_sec = 0;
                        if (const auto* out_road = geometry_.FindRoad(exit_link->element_id);
                            out_road && !out_road->lane_sections.empty()) {
                            out_sec = (exit_link->contact_point == "end")
                                          ? static_cast<int32_t>(out_road->lane_sections.size() - 1)
                                          : 0;
                        }
                        jlink.outgoing = {exit_link->element_id, out_sec, out_lane_id};
                    }
                }
                jdef.incoming_lanes.push_back(jlink.incoming);
                jdef.connecting_lanes.push_back(jlink.connecting);
                if (jlink.outgoing.IsValid()) jdef.outgoing_lanes.push_back(jlink.outgoing);
                jdef.links.push_back(jlink);
            }
        }
        junctions_.AddJunction(std::move(jdef));
    }

    RebuildIndices();
    return {true, SimErrorCode::kOk, "", road_version_};
}

RoadQueryResult RoadNetwork::QueryPosition(const Vec3f& enu_pos,
                                           std::optional<float> heading_rad,
                                           float max_lateral_m,
                                           float max_vertical_m,
                                           uint32_t expected_road_version) const {
    RoadQueryResult result;
    result.road_version = road_version_;

    if (expected_road_version != 0 && expected_road_version != road_version_) {
        result.ok = false;
        result.error_code = SimErrorCode::kMapVersionMismatch;
        return result;
    }

    auto candidate_road_ids = spatial_index_.QueryCandidateRoads(enu_pos, max_lateral_m + 20.0f);
    if (candidate_road_ids.empty()) {
        // Fallback scan if spatial index has not been built or position is outside indexed grid.
        for (const auto& kv : geometry_.Roads()) candidate_road_ids.push_back(kv.first);
    }

    for (int64_t rid : candidate_road_ids) {
        const auto* road = geometry_.FindRoad(rid);
        if (!road || road->plan_view.empty() || road->length <= 0.0) continue;

        // Coarse-to-fine projection onto road reference line.
        const int coarse_steps = std::max(8, static_cast<int>(std::ceil(road->length / 4.0)));
        double best_s = 0.0;
        double best_d2 = 1e30;
        for (int i = 0; i <= coarse_steps; ++i) {
            double s = road->length * static_cast<double>(i) / coarse_steps;
            RoadPose p = geometry_.EvaluatePose(rid, s, 0.0);
            double dx = enu_pos.x - p.position_enu.x;
            double dy = enu_pos.y - p.position_enu.y;
            double d2 = dx * dx + dy * dy;
            if (d2 < best_d2) {
                best_d2 = d2;
                best_s = s;
            }
        }

        // Refine s with local golden-section / Newton-like projection (6 iterations).
        double step = road->length / coarse_steps;
        for (int iter = 0; iter < 8; ++iter) {
            RoadPose p = geometry_.EvaluatePose(rid, best_s, 0.0);
            double dx = enu_pos.x - p.position_enu.x;
            double dy = enu_pos.y - p.position_enu.y;
            double tx = std::cos(p.yaw_rad);
            double ty = std::sin(p.yaw_rad);
            double along = dx * tx + dy * ty;
            best_s = std::clamp(best_s + std::clamp(along, -step, step), 0.0, road->length);
            step *= 0.5;
        }

        RoadPose ref = geometry_.EvaluatePose(rid, best_s, 0.0);
        double dx = enu_pos.x - ref.position_enu.x;
        double dy = enu_pos.y - ref.position_enu.y;
        double nx = -std::sin(ref.yaw_rad);
        double ny = std::cos(ref.yaw_rad);
        double t_val = dx * nx + dy * ny;

        // Check longitudinal projection didn't miss road ends far away.
        double along_err = dx * std::cos(ref.yaw_rad) + dy * std::sin(ref.yaw_rad);
        if (std::abs(along_err) > max_lateral_m) continue;
        if (std::abs(t_val) > max_lateral_m) continue;

        RoadPose full_pose = geometry_.EvaluatePose(rid, best_s, t_val);
        double dz = std::abs(static_cast<double>(enu_pos.z) - full_pose.position_enu.z);
        if (dz > max_vertical_m) continue;

        double dist_left = 0.0, dist_right = 0.0;
        int32_t sec_idx = geometry_.FindLaneSectionIndex(*road, best_s);
        int32_t lid = geometry_.FindLaneAtLateralOffset(*road, best_s, t_val, &dist_left, &dist_right);

        RoadQueryCandidate cand;
        cand.road_id = rid;
        cand.lane_section_index = sec_idx;
        cand.lane_id = lid;
        cand.elevation_level = road->elevation_level;
        cand.is_tunnel = road->is_tunnel;
        cand.s = best_s;
        cand.t = t_val;
        cand.road_z_m = full_pose.position_enu.z;
        cand.vertical_error_m = dz;
        cand.lateral_distance_m = std::abs(t_val);
        cand.dist_to_left_boundary_m = dist_left;
        cand.dist_to_right_boundary_m = dist_right;
        cand.pose = full_pose;

        if (heading_rad.has_value()) {
            double lane_hdg = full_pose.yaw_rad;
            if (lid > 0) lane_hdg = WrapAnglePi(lane_hdg + kPiD);
            cand.heading_error_rad = std::abs(WrapAnglePi(*heading_rad - lane_hdg));
        }

        if (sec_idx >= 0 && lid != 0) {
            const auto& sec = road->lane_sections[static_cast<size_t>(sec_idx)];
            const auto& list = lid > 0 ? sec.left_lanes : sec.right_lanes;
            for (const auto& l : list) {
                if (l.lane_id == lid) {
                    cand.outer_marking = l.outer_mark;
                    break;
                }
            }
        }

        if (!road->directional_stop_lines.empty()) {
            for (const auto& sl : road->directional_stop_lines) {
                if (lid < 0 && sl.orientation == "-") continue;
                if (lid > 0 && sl.orientation == "+") continue;
                double d = (lid > 0) ? (best_s - sl.s) : (sl.s - best_s);
                if (d >= 0.0) {
                    if (!cand.forward_stop_line_dist_m || d < *cand.forward_stop_line_dist_m) {
                        cand.forward_stop_line_dist_m = d;
                    }
                }
            }
        } else {
            for (double sl_s : road->stop_lines_s) {
                double d = (lid > 0) ? (best_s - sl_s) : (sl_s - best_s);
                if (d >= 0.0) {
                    if (!cand.forward_stop_line_dist_m || d < *cand.forward_stop_line_dist_m) {
                        cand.forward_stop_line_dist_m = d;
                    }
                }
            }
        }

        result.candidates.push_back(std::move(cand));
    }

    auto candidate_score = [](const RoadQueryCandidate& c) {
        return c.vertical_error_m * 4.0 +
               (c.lane_id == 0 ? 5.0 : 0.0) +
               c.heading_error_rad * 2.0 +
               c.lateral_distance_m * 0.25;
    };

    // Sort candidates: vertical fit first, then on-lane match, then heading fit, then lateral distance.
    std::sort(result.candidates.begin(), result.candidates.end(),
              [&](const RoadQueryCandidate& a, const RoadQueryCandidate& b) {
                  double score_a = candidate_score(a);
                  double score_b = candidate_score(b);
                  if (std::abs(score_a - score_b) > 1e-6) return score_a < score_b;
                  return a.road_id < b.road_id;
              });

    if (result.candidates.size() >= 2) {
        const auto& c0 = result.candidates[0];
        const auto& c1 = result.candidates[1];
        const double s0 = candidate_score(c0);
        const double s1 = candidate_score(c1);

        auto are_sequential_joint = [&](const RoadQueryCandidate& a,
                                        const RoadQueryCandidate& b) -> bool {
            if (a.road_id == b.road_id) return false;
            const auto* ra = geometry_.FindRoad(a.road_id);
            const auto* rb = geometry_.FindRoad(b.road_id);
            if (!ra || !rb) return false;
            const double end_tol = 2.0;
            bool a_near_end = (a.s <= end_tol) || (a.s >= ra->length - end_tol);
            bool b_near_end = (b.s <= end_tol) || (b.s >= rb->length - end_tol);
            if (!a_near_end || !b_near_end) return false;
            bool road_linked =
                (ra->predecessor && ra->predecessor->element_type == "road" &&
                 ra->predecessor->element_id == rb->road_id) ||
                (ra->successor && ra->successor->element_type == "road" &&
                 ra->successor->element_id == rb->road_id) ||
                (rb->predecessor && rb->predecessor->element_type == "road" &&
                 rb->predecessor->element_id == ra->road_id) ||
                (rb->successor && rb->successor->element_type == "road" &&
                 rb->successor->element_id == ra->road_id);
            if (road_linked) return true;
            LaneKey ka{a.road_id, a.lane_section_index, a.lane_id};
            if (const auto* na = topology_.FindNode(ka)) {
                for (const auto& s : na->successors) {
                    if (s.road_id == b.road_id) return true;
                }
                for (const auto& p : na->predecessors) {
                    if (p.road_id == b.road_id) return true;
                }
            }
            return false;
        };

        const bool multi_level =
            (c1.elevation_level != c0.elevation_level) ||
            (std::abs(c1.road_z_m - c0.road_z_m) >= 2.0);
        if (multi_level) {
            // Only flag overpass ambiguity when the query z does not clearly disambiguate
            // the decks (e.g., mid-height between decks, not cleanly on a 6 m overpass).
            if (std::abs(c1.vertical_error_m - c0.vertical_error_m) <= 1.5 &&
                (s1 - s0) <= 6.0) {
                result.ambiguous = true;
                result.ambiguity_reason = "overpass_multi_level";
            }
        } else if (!are_sequential_joint(c0, c1)) {
            if ((s1 - s0) <= 1.5 &&
                ((c0.lane_id != 0 && c1.lane_id != 0) ||
                 (c0.lateral_distance_m <= 3.5 && c1.lateral_distance_m <= 3.5))) {
                result.ambiguous = true;
                result.ambiguity_reason = "junction_overlap";
            }
        }
    }

    result.ok = !result.candidates.empty();
    result.error_code = result.ok ? SimErrorCode::kOk : SimErrorCode::kNotFound;
    return result;
}

TrafficRulesQueryResult RoadNetwork::QueryTrafficRules(const LaneKey& lane,
                                                       double s,
                                                       RationalTime t) const {
    return rules_.QueryRules(geometry_, topology_, junctions_, signals_, lane, s, t, road_version_);
}

RouteQueryResult RoadNetwork::QueryRouteByRoads(const std::vector<int64_t>& road_sequence,
                                                int32_t initial_lane_id,
                                                double start_s) const {
    RouteQueryResult res;
    res.road_version = road_version_;
    if (road_sequence.empty()) {
        res.ok = false;
        return res;
    }

    int32_t current_lane_id = initial_lane_id;
    std::optional<int32_t> expected_entry_sec;
    double cum_dist = 0.0;

    for (size_t idx = 0; idx < road_sequence.size(); ++idx) {
        int64_t rid = road_sequence[idx];
        const auto* road = geometry_.FindRoad(rid);
        if (!road || road->lane_sections.empty()) {
            res.has_broken_link = true;
            res.broken_links.push_back(BrokenLinkReport{
                idx > 0 && !res.segments.empty()
                    ? res.segments.back().lane
                    : LaneKey{rid, 0, current_lane_id},
                rid, "missing_road_definition"});
            expected_entry_sec.reset();
            continue;
        }

        int32_t entry_sec = 0;
        if (idx == 0) {
            entry_sec = geometry_.FindLaneSectionIndex(*road, std::clamp(start_s, 0.0, road->length));
            if (entry_sec < 0) entry_sec = 0;
        } else if (expected_entry_sec.has_value()) {
            entry_sec = *expected_entry_sec;
        } else {
            entry_sec = (current_lane_id > 0)
                            ? static_cast<int32_t>(road->lane_sections.size() - 1)
                            : 0;
        }
        expected_entry_sec.reset();

        LaneKey cur_key{rid, entry_sec, current_lane_id};
        const auto* node = topology_.FindNode(cur_key);
        if (!node) {
            res.has_broken_link = true;
            res.broken_links.push_back(BrokenLinkReport{
                cur_key, rid, "lane_not_found_on_road"});
            continue;
        }

        // Walk all intra-road lane sections in travel direction before transitioning to next_rid.
        std::set<LaneKey> visited_on_road;
        bool first_sec_on_road = true;
        LaneKey exit_key = cur_key;
        const LaneTopologyNode* exit_node = node;

        while (node && visited_on_road.insert(cur_key).second) {
            const auto& sec = road->lane_sections[static_cast<size_t>(cur_key.lane_section_index)];
            const bool backward_s = (node->direction == TravelDirection::kBackwardS) ||
                                    (cur_key.lane_id > 0);
            double s0 = 0.0;
            double s1 = 0.0;
            if (backward_s) {
                s0 = (idx == 0 && first_sec_on_road)
                         ? std::clamp(start_s, sec.s_start, sec.s_end)
                         : sec.s_end;
                s1 = sec.s_start;
            } else {
                s0 = (idx == 0 && first_sec_on_road)
                         ? std::clamp(start_s, sec.s_start, sec.s_end)
                         : sec.s_start;
                s1 = sec.s_end;
            }
            double seg_len = std::abs(s1 - s0);
            cum_dist += seg_len;

            RouteSegmentInfo seg_info;
            seg_info.lane = cur_key;
            seg_info.s_start = s0;
            seg_info.s_end = s1;
            seg_info.cumulative_distance_m = cum_dist;
            seg_info.junction_id = road->junction_id;
            seg_info.has_bifurcation = node->successors.size() > 1;
            auto rule = QueryTrafficRules(cur_key, s0, RationalTime(0, 1));
            seg_info.speed_limit_mps = rule.speed_limit_mps;
            res.segments.push_back(seg_info);

            exit_key = cur_key;
            exit_node = node;
            first_sec_on_road = false;

            // Advance along intra-road section link if present.
            bool advanced_intra = false;
            for (const auto& succ : node->successors) {
                if (succ.road_id == rid &&
                    succ.lane_section_index != cur_key.lane_section_index &&
                    !visited_on_road.count(succ)) {
                    cur_key = succ;
                    node = topology_.FindNode(cur_key);
                    advanced_intra = (node != nullptr);
                    break;
                }
            }
            if (!advanced_intra) break;
        }

        // Verify link from exit section to next road in sequence.
        if (idx + 1 < road_sequence.size()) {
            int64_t next_rid = road_sequence[idx + 1];
            bool found_link = false;
            if (exit_node) {
                for (const auto& succ : exit_node->successors) {
                    if (succ.road_id == next_rid) {
                        current_lane_id = succ.lane_id;
                        expected_entry_sec = succ.lane_section_index;
                        found_link = true;
                        break;
                    }
                }
            }
            if (!found_link) {
                res.has_broken_link = true;
                res.broken_links.push_back(BrokenLinkReport{
                    exit_key, next_rid, "no_lane_successor_link_to_next_road"});
            }
        }
    }

    res.total_length_m = cum_dist;
    res.ok = !res.segments.empty() && !res.has_broken_link;
    return res;
}

RouteQueryResult RoadNetwork::QueryRouteBetweenLanes(const LaneKey& start_lane,
                                                     const LaneKey& goal_lane) const {
    RouteQueryResult res;
    res.road_version = road_version_;

    if (!topology_.FindNode(start_lane) || !topology_.FindNode(goal_lane)) {
        res.has_broken_link = true;
        res.broken_links.push_back({start_lane, goal_lane.road_id, "start_or_goal_lane_missing"});
        return res;
    }

    // BFS over successor lane graph to find lane succession.
    std::queue<LaneKey> q;
    std::map<LaneKey, LaneKey> parent;
    std::set<LaneKey> visited;
    q.push(start_lane);
    visited.insert(start_lane);

    bool reached = (start_lane == goal_lane);
    while (!q.empty() && !reached) {
        LaneKey cur = q.front();
        q.pop();
        const auto* node = topology_.FindNode(cur);
        if (!node) continue;
        for (const auto& succ : node->successors) {
            if (visited.insert(succ).second) {
                parent[succ] = cur;
                if (succ == goal_lane) {
                    reached = true;
                    break;
                }
                q.push(succ);
            }
        }
    }

    if (!reached) {
        res.has_broken_link = true;
        res.broken_links.push_back({start_lane, goal_lane.road_id, "unreachable_goal_lane"});
        return res;
    }

    std::vector<LaneKey> path;
    for (LaneKey k = goal_lane;; k = parent[k]) {
        path.push_back(k);
        if (k == start_lane) break;
    }
    std::reverse(path.begin(), path.end());

    double cum_dist = 0.0;
    for (const auto& k : path) {
        const auto* road = geometry_.FindRoad(k.road_id);
        double s0 = 0.0;
        double s1 = road ? road->length : 0.0;
        if (road && k.lane_section_index >= 0 &&
            k.lane_section_index < static_cast<int32_t>(road->lane_sections.size())) {
            s0 = road->lane_sections[static_cast<size_t>(k.lane_section_index)].s_start;
            s1 = road->lane_sections[static_cast<size_t>(k.lane_section_index)].s_end;
        }
        cum_dist += std::max(0.0, s1 - s0);
        const auto* node = topology_.FindNode(k);
        RouteSegmentInfo seg;
        seg.lane = k;
        seg.s_start = s0;
        seg.s_end = s1;
        seg.cumulative_distance_m = cum_dist;
        seg.junction_id = road ? road->junction_id : -1;
        seg.has_bifurcation = node && node->successors.size() > 1;
        seg.speed_limit_mps = QueryTrafficRules(k, s0, RationalTime(0, 1)).speed_limit_mps;
        res.segments.push_back(seg);
    }

    res.total_length_m = cum_dist;
    res.ok = true;
    return res;
}

}  // namespace gs
