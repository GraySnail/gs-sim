#include "tools/map_converter/xodr_parser.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <sstream>

#include "tools/map_converter/xml_dom.hpp"

namespace gs::tools {

namespace {

// 8-point Gauss-Legendre nodes and weights on [-1, 1] for high-precision Fresnel/clothoid integration.
constexpr std::array<double, 8> kGlNodes = {
    -0.96028985649753623, -0.79666647741362674, -0.52553240991632899, -0.18343464249564980,
     0.18343464249564980,  0.52553240991632899,  0.79666647741362674,  0.96028985649753623,
};
constexpr std::array<double, 8> kGlWeights = {
     0.10122853629037626,  0.22238103445337447,  0.31370664587788729,  0.36268378337836198,
     0.36268378337836198,  0.31370664587788729,  0.22238103445337447,  0.10122853629037626,
};

CubicPoly ParseCubic(const XmlNode& n, const char* s_attr = "s") {
    CubicPoly p;
    p.s = n.AttrDouble(s_attr, 0.0);
    p.a = n.AttrDouble("a", 0.0);
    p.b = n.AttrDouble("b", 0.0);
    p.c = n.AttrDouble("c", 0.0);
    p.d = n.AttrDouble("d", 0.0);
    return p;
}

XodrLane ParseLaneNode(const XmlNode& lane_node) {
    XodrLane lane;
    lane.id = lane_node.AttrInt32("id", 0);
    lane.type = lane_node.Attr("type", "none");
    lane.level = (lane_node.Attr("level", "false") == "true");

    if (const auto* link = lane_node.FindChild("link")) {
        if (const auto* pred = link->FindChild("predecessor")) {
            lane.has_predecessor = true;
            lane.predecessor_id = pred->AttrInt32("id", 0);
        }
        if (const auto* succ = link->FindChild("successor")) {
            lane.has_successor = true;
            lane.successor_id = succ->AttrInt32("id", 0);
        }
    }

    for (const auto* w : lane_node.FindChildren("width")) {
        lane.widths.push_back(ParseCubic(*w, "sOffset"));
    }
    std::sort(lane.widths.begin(), lane.widths.end(),
              [](const CubicPoly& x, const CubicPoly& y) { return x.s < y.s; });

    for (const auto* b : lane_node.FindChildren("border")) {
        lane.borders.push_back(ParseCubic(*b, "sOffset"));
    }
    std::sort(lane.borders.begin(), lane.borders.end(),
              [](const CubicPoly& x, const CubicPoly& y) { return x.s < y.s; });

    for (const auto* h : lane_node.FindChildren("height")) {
        XodrLaneHeight lh;
        lh.s_offset = h->AttrDouble("sOffset", 0.0);
        lh.inner = h->AttrDouble("inner", 0.0);
        lh.outer = h->AttrDouble("outer", 0.0);
        lane.heights.push_back(lh);
    }
    std::sort(lane.heights.begin(), lane.heights.end(),
              [](const XodrLaneHeight& x, const XodrLaneHeight& y) { return x.s_offset < y.s_offset; });

    for (const auto* rm : lane_node.FindChildren("roadMark")) {
        XodrRoadMark m;
        m.s_offset = rm->AttrDouble("sOffset", 0.0);
        m.type = rm->Attr("type", "none");
        m.color = rm->Attr("color", "standard");
        m.width = rm->AttrDouble("width", 0.12);
        lane.road_marks.push_back(std::move(m));
    }
    std::sort(lane.road_marks.begin(), lane.road_marks.end(),
              [](const XodrRoadMark& x, const XodrRoadMark& y) { return x.s_offset < y.s_offset; });

    return lane;
}

XodrRoadMark FindActiveRoadMark(const std::vector<XodrRoadMark>& marks, double ds_section) {
    XodrRoadMark active;
    for (const auto& m : marks) {
        if (m.s_offset <= ds_section + 1e-9) {
            active = m;
        } else {
            break;
        }
    }
    return active;
}

std::pair<double, double> FindActiveLaneHeight(const std::vector<XodrLaneHeight>& heights,
                                               double ds_section) {
    double hi = 0.0, ho = 0.0;
    for (const auto& h : heights) {
        if (h.s_offset <= ds_section + 1e-9) {
            hi = h.inner;
            ho = h.outer;
        } else {
            break;
        }
    }
    return {hi, ho};
}

}  // namespace

double EvaluateCubicList(const std::vector<CubicPoly>& polys, double s, double default_val) {
    if (polys.empty()) return default_val;
    const CubicPoly* active = &polys.front();
    for (const auto& p : polys) {
        if (p.s <= s + 1e-9) {
            active = &p;
        } else {
            break;
        }
    }
    return active->Eval(s);
}

double EvaluateCubicDeriv(const std::vector<CubicPoly>& polys, double s) {
    if (polys.empty()) return 0.0;
    const CubicPoly* active = &polys.front();
    for (const auto& p : polys) {
        if (p.s <= s + 1e-9) {
            active = &p;
        } else {
            break;
        }
    }
    return active->Deriv(s);
}

std::optional<XodrMap> ParseXodrString(const std::string& xml_content,
                                       const std::string& source_label,
                                       std::string* error_out) {
    auto root_opt = XmlParser::ParseString(xml_content, error_out);
    if (!root_opt) {
        if (error_out) *error_out = source_label + ": " + *error_out;
        return std::nullopt;
    }
    const XmlNode& root = *root_opt;
    if (root.tag != "OpenDRIVE") {
        if (error_out) {
            *error_out = source_label + ": Root XML tag must be <OpenDRIVE>, got <" + root.tag + ">";
        }
        return std::nullopt;
    }

    XodrMap map;
    if (const auto* hdr = root.FindChild("header")) {
        map.header.rev_major = static_cast<int>(hdr->AttrInt64("revMajor", 1));
        map.header.rev_minor = static_cast<int>(hdr->AttrInt64("revMinor", 6));
        map.header.name = hdr->Attr("name", "");
        map.header.version = hdr->Attr("version", "1.0");
        map.header.date = hdr->Attr("date", "");
        if (const auto* gr = hdr->FindChild("geoReference")) {
            map.header.geo_reference = gr->text;
        }
        if (const auto* off = hdr->FindChild("offset")) {
            map.header.offset_x = off->AttrDouble("x", 0.0);
            map.header.offset_y = off->AttrDouble("y", 0.0);
            map.header.offset_z = off->AttrDouble("z", 0.0);
            map.header.offset_hdg = off->AttrDouble("hdg", 0.0);
        }
    }

    for (const auto* rnode : root.FindChildren("road")) {
        XodrRoad road;
        road.id = rnode->AttrInt64("id", 0);
        road.name = rnode->Attr("name", "road_" + std::to_string(road.id));
        road.length = rnode->AttrDouble("length", 0.0);
        road.junction_id = rnode->AttrInt64("junction", -1);
        road.elevation_level = rnode->AttrInt32("elevationLevel", 0);
        if (road.length <= 0.0) {
            if (error_out) {
                *error_out = source_label + ": road id=" + std::to_string(road.id) +
                             " has non-positive length";
            }
            return std::nullopt;
        }

        if (const auto* link = rnode->FindChild("link")) {
            if (const auto* pred = link->FindChild("predecessor")) {
                road.predecessor.element_type = pred->Attr("elementType");
                road.predecessor.element_id = pred->AttrInt64("elementId", -1);
                road.predecessor.contact_point = pred->Attr("contactPoint");
            }
            if (const auto* succ = link->FindChild("successor")) {
                road.successor.element_type = succ->Attr("elementType");
                road.successor.element_id = succ->AttrInt64("elementId", -1);
                road.successor.contact_point = succ->Attr("contactPoint");
            }
        }

        const auto* pv = rnode->FindChild("planView");
        if (!pv) {
            if (error_out) {
                *error_out = source_label + ": road id=" + std::to_string(road.id) +
                             " missing <planView>";
            }
            return std::nullopt;
        }
        for (const auto* gnode : pv->FindChildren("geometry")) {
            PlanViewGeometry g;
            g.s = gnode->AttrDouble("s", 0.0);
            g.x = gnode->AttrDouble("x", 0.0);
            g.y = gnode->AttrDouble("y", 0.0);
            g.hdg = gnode->AttrDouble("hdg", 0.0);
            g.length = gnode->AttrDouble("length", 0.0);

            if (const auto* ln = gnode->FindChild("line")) {
                (void)ln;
                g.type = PlanViewType::kLine;
            } else if (const auto* arc = gnode->FindChild("arc")) {
                g.type = PlanViewType::kArc;
                g.curvature = arc->AttrDouble("curvature", 0.0);
            } else if (const auto* sp = gnode->FindChild("spiral")) {
                g.type = PlanViewType::kSpiral;
                g.curv_start = sp->AttrDouble("curvStart", 0.0);
                g.curv_end = sp->AttrDouble("curvEnd", 0.0);
            } else if (const auto* p3 = gnode->FindChild("poly3")) {
                g.type = PlanViewType::kPoly3;
                g.a = p3->AttrDouble("a", 0.0);
                g.b = p3->AttrDouble("b", 0.0);
                g.c = p3->AttrDouble("c", 0.0);
                g.d = p3->AttrDouble("d", 0.0);
            } else if (const auto* pp3 = gnode->FindChild("paramPoly3")) {
                g.type = PlanViewType::kParamPoly3;
                g.aU = pp3->AttrDouble("aU", 0.0);
                g.bU = pp3->AttrDouble("bU", 0.0);
                g.cU = pp3->AttrDouble("cU", 0.0);
                g.dU = pp3->AttrDouble("dU", 0.0);
                g.aV = pp3->AttrDouble("aV", 0.0);
                g.bV = pp3->AttrDouble("bV", 0.0);
                g.cV = pp3->AttrDouble("cV", 0.0);
                g.dV = pp3->AttrDouble("dV", 0.0);
                g.p_range_arc_length = (pp3->Attr("pRange", "normalized") == "arcLength");
            } else {
                if (error_out) {
                    *error_out = source_label + ": road id=" + std::to_string(road.id) +
                                 " s=" + std::to_string(g.s) +
                                 " has unsupported planView geometry element";
                }
                return std::nullopt;
            }
            road.plan_view.push_back(g);
        }
        std::sort(road.plan_view.begin(), road.plan_view.end(),
                  [](const PlanViewGeometry& a, const PlanViewGeometry& b) { return a.s < b.s; });
        if (road.plan_view.empty()) {
            if (error_out) {
                *error_out = source_label + ": road id=" + std::to_string(road.id) +
                             " has empty <planView>";
            }
            return std::nullopt;
        }

        if (const auto* ep = rnode->FindChild("elevationProfile")) {
            for (const auto* el : ep->FindChildren("elevation")) {
                road.elevations.push_back(ParseCubic(*el, "s"));
            }
            std::sort(road.elevations.begin(), road.elevations.end(),
                      [](const CubicPoly& a, const CubicPoly& b) { return a.s < b.s; });
        }

        if (const auto* lp = rnode->FindChild("lateralProfile")) {
            for (const auto* se : lp->FindChildren("superelevation")) {
                road.superelevations.push_back(ParseCubic(*se, "s"));
            }
            std::sort(road.superelevations.begin(), road.superelevations.end(),
                      [](const CubicPoly& a, const CubicPoly& b) { return a.s < b.s; });
        }

        const auto* lanes_node = rnode->FindChild("lanes");
        if (!lanes_node) {
            if (error_out) {
                *error_out = source_label + ": road id=" + std::to_string(road.id) +
                             " missing <lanes>";
            }
            return std::nullopt;
        }
        for (const auto* lo : lanes_node->FindChildren("laneOffset")) {
            road.lane_offsets.push_back(ParseCubic(*lo, "s"));
        }
        std::sort(road.lane_offsets.begin(), road.lane_offsets.end(),
                  [](const CubicPoly& a, const CubicPoly& b) { return a.s < b.s; });

        for (const auto* ls_node : lanes_node->FindChildren("laneSection")) {
            XodrLaneSection sec;
            sec.s = ls_node->AttrDouble("s", 0.0);
            sec.single_side = (ls_node->Attr("singleSide", "false") == "true");
            if (const auto* left = ls_node->FindChild("left")) {
                for (const auto* ln : left->FindChildren("lane")) {
                    sec.left_lanes.push_back(ParseLaneNode(*ln));
                }
                std::sort(sec.left_lanes.begin(), sec.left_lanes.end(),
                          [](const XodrLane& a, const XodrLane& b) { return a.id < b.id; });
            }
            if (const auto* center = ls_node->FindChild("center")) {
                if (const auto* cl = center->FindChild("lane")) {
                    sec.center_lane = ParseLaneNode(*cl);
                }
            }
            if (const auto* right = ls_node->FindChild("right")) {
                for (const auto* ln : right->FindChildren("lane")) {
                    sec.right_lanes.push_back(ParseLaneNode(*ln));
                }
                std::sort(sec.right_lanes.begin(), sec.right_lanes.end(),
                          [](const XodrLane& a, const XodrLane& b) { return a.id > b.id; });
            }
            road.lane_sections.push_back(std::move(sec));
        }
        std::sort(road.lane_sections.begin(), road.lane_sections.end(),
                  [](const XodrLaneSection& a, const XodrLaneSection& b) { return a.s < b.s; });
        if (road.lane_sections.empty()) {
            if (error_out) {
                *error_out = source_label + ": road id=" + std::to_string(road.id) +
                             " missing <laneSection>";
            }
            return std::nullopt;
        }

        if (const auto* objs = rnode->FindChild("objects")) {
            for (const auto* o : objs->FindChildren("object")) {
                XodrRoadObject ro;
                ro.id = o->Attr("id");
                ro.name = o->Attr("name");
                ro.type = o->Attr("type");
                ro.s = o->AttrDouble("s", 0.0);
                ro.t = o->AttrDouble("t", 0.0);
                ro.z_offset = o->AttrDouble("zOffset", 0.0);
                ro.hdg = o->AttrDouble("hdg", 0.0);
                ro.length = o->AttrDouble("length", 0.0);
                ro.width = o->AttrDouble("width", 0.0);
                ro.height = o->AttrDouble("height", 0.0);
                road.objects.push_back(std::move(ro));
            }
            for (const auto* br : objs->FindChildren("bridge")) {
                XodrBridge b;
                b.id = br->Attr("id");
                b.name = br->Attr("name");
                b.type = br->Attr("type", "concrete");
                b.s = br->AttrDouble("s", 0.0);
                b.length = br->AttrDouble("length", 0.0);
                road.bridges.push_back(std::move(b));
            }
        }

        if (const auto* sigs = rnode->FindChild("signals")) {
            for (const auto* sg : sigs->FindChildren("signal")) {
                XodrSignal sig;
                sig.id = sg->Attr("id");
                sig.name = sg->Attr("name");
                sig.s = sg->AttrDouble("s", 0.0);
                sig.t = sg->AttrDouble("t", 0.0);
                sig.dynamic = (sg->Attr("dynamic", "no") == "yes");
                sig.orientation = sg->Attr("orientation", "+");
                sig.z_offset = sg->AttrDouble("zOffset", 0.0);
                sig.type = sg->Attr("type");
                sig.subtype = sg->Attr("subtype");
                sig.value = sg->AttrDouble("value", 0.0);
                sig.h_offset = sg->AttrDouble("hOffset", 0.0);
                road.signals.push_back(std::move(sig));
            }
        }

        map.roads.push_back(std::move(road));
    }

    for (const auto* jnode : root.FindChildren("junction")) {
        XodrJunction junc;
        junc.id = jnode->AttrInt64("id", 0);
        junc.name = jnode->Attr("name", "junction_" + std::to_string(junc.id));
        for (const auto* cnode : jnode->FindChildren("connection")) {
            XodrJunctionConnection conn;
            conn.id = cnode->Attr("id");
            conn.incoming_road = cnode->AttrInt64("incomingRoad", -1);
            conn.connecting_road = cnode->AttrInt64("connectingRoad", -1);
            conn.contact_point = cnode->Attr("contactPoint", "start");
            for (const auto* llnode : cnode->FindChildren("laneLink")) {
                XodrLaneLink ll;
                ll.from = llnode->AttrInt32("from", 0);
                ll.to = llnode->AttrInt32("to", 0);
                conn.lane_links.push_back(ll);
            }
            junc.connections.push_back(std::move(conn));
        }
        map.junctions.push_back(std::move(junc));
    }

    if (map.roads.empty()) {
        if (error_out) *error_out = source_label + ": OpenDRIVE contains zero <road> elements";
        return std::nullopt;
    }

    return map;
}

std::optional<XodrMap> ParseXodrFile(const std::string& file_path, std::string* error_out) {
    std::ifstream ifs(file_path);
    if (!ifs.is_open()) {
        if (error_out) *error_out = "Unable to open OpenDRIVE file: " + file_path;
        return std::nullopt;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return ParseXodrString(oss.str(), file_path, error_out);
}

RefPose EvaluateRefPose(const XodrRoad& road, double s_in) {
    double s = std::clamp(s_in, 0.0, road.length);
    const PlanViewGeometry* geom = &road.plan_view.front();
    for (const auto& g : road.plan_view) {
        if (g.s <= s + 1e-9) {
            geom = &g;
        } else {
            break;
        }
    }

    double ds = std::clamp(s - geom->s, 0.0, geom->length);
    RefPose pose;
    pose.s = s;

    switch (geom->type) {
        case PlanViewType::kLine: {
            pose.x = geom->x + ds * std::cos(geom->hdg);
            pose.y = geom->y + ds * std::sin(geom->hdg);
            pose.hdg = geom->hdg;
            break;
        }
        case PlanViewType::kArc: {
            double k = geom->curvature;
            if (std::abs(k) < 1e-12) {
                pose.x = geom->x + ds * std::cos(geom->hdg);
                pose.y = geom->y + ds * std::sin(geom->hdg);
                pose.hdg = geom->hdg;
            } else {
                double theta = geom->hdg + k * ds;
                pose.x = geom->x + (std::sin(theta) - std::sin(geom->hdg)) / k;
                pose.y = geom->y + (std::cos(geom->hdg) - std::cos(theta)) / k;
                pose.hdg = theta;
            }
            break;
        }
        case PlanViewType::kSpiral: {
            double c0 = geom->curv_start;
            double c1 = geom->curv_end;
            double k_dot = (geom->length > 1e-12) ? (c1 - c0) / geom->length : 0.0;
            // Integrate dx = cos(hdg + c0*u + 0.5*k_dot*u^2) du on [0, ds] using composite 8-pt GL.
            int sub_segs = std::max(1, static_cast<int>(std::ceil(ds / 5.0)));
            double h = ds / static_cast<double>(sub_segs);
            double dx = 0.0, dy = 0.0;
            for (int seg = 0; seg < sub_segs; ++seg) {
                double a = seg * h;
                double mid = a + 0.5 * h;
                double half = 0.5 * h;
                for (size_t i = 0; i < kGlNodes.size(); ++i) {
                    double u = mid + half * kGlNodes[i];
                    double th = geom->hdg + c0 * u + 0.5 * k_dot * u * u;
                    double w = half * kGlWeights[i];
                    dx += w * std::cos(th);
                    dy += w * std::sin(th);
                }
            }
            pose.x = geom->x + dx;
            pose.y = geom->y + dy;
            pose.hdg = geom->hdg + c0 * ds + 0.5 * k_dot * ds * ds;
            break;
        }
        case PlanViewType::kPoly3: {
            double u = ds;
            double v = geom->a + u * (geom->b + u * (geom->c + u * geom->d));
            double dv_du = geom->b + u * (2.0 * geom->c + 3.0 * geom->d * u);
            double ch = std::cos(geom->hdg);
            double sh = std::sin(geom->hdg);
            pose.x = geom->x + u * ch - v * sh;
            pose.y = geom->y + u * sh + v * ch;
            pose.hdg = geom->hdg + std::atan2(dv_du, 1.0);
            break;
        }
        case PlanViewType::kParamPoly3: {
            double p = geom->p_range_arc_length
                           ? ds
                           : (geom->length > 1e-12 ? ds / geom->length : 0.0);
            double u = geom->aU + p * (geom->bU + p * (geom->cU + p * geom->dU));
            double v = geom->aV + p * (geom->bV + p * (geom->cV + p * geom->dV));
            double du = geom->bU + p * (2.0 * geom->cU + 3.0 * geom->dU * p);
            double dv = geom->bV + p * (2.0 * geom->cV + 3.0 * geom->dV * p);
            double ch = std::cos(geom->hdg);
            double sh = std::sin(geom->hdg);
            pose.x = geom->x + u * ch - v * sh;
            pose.y = geom->y + u * sh + v * ch;
            pose.hdg = geom->hdg + std::atan2(dv, du);
            break;
        }
    }

    pose.z = EvaluateCubicList(road.elevations, s, 0.0);
    pose.dz_ds = EvaluateCubicDeriv(road.elevations, s);
    pose.superelevation = EvaluateCubicList(road.superelevations, s, 0.0);
    return pose;
}

Vec3d EvaluateRoadPoint(const XodrRoad& road, double s, double t, double h) {
    RefPose p = EvaluateRefPose(road, s);
    double nx = -std::sin(p.hdg);
    double ny = std::cos(p.hdg);
    double cphi = std::cos(p.superelevation);
    double sphi = std::sin(p.superelevation);

    // Local frame with superelevation roll around road tangent:
    // t_vec = (nx*cphi, ny*cphi, sphi)
    // h_vec = (-nx*sphi, -ny*sphi, cphi)
    double x = p.x + (t * cphi - h * sphi) * nx;
    double y = p.y + (t * cphi - h * sphi) * ny;
    double z = p.z + t * sphi + h * cphi;
    return {x, y, z};
}

Vec3d EvaluateSurfaceNormal(const XodrRoad& road, double s, double t) {
    // Finite difference in double precision along s and t ensures consistent outward +Z normal
    // accounting for both grade (dz/ds) and superelevation.
    double eps = 1e-3;
    double s0 = std::max(0.0, s - eps);
    double s1 = std::min(road.length, s + eps);
    if (s1 - s0 < 1e-6) {
        s0 = 0.0;
        s1 = std::min(road.length, 1e-3);
    }
    Vec3d ps0 = EvaluateRoadPoint(road, s0, t, 0.0);
    Vec3d ps1 = EvaluateRoadPoint(road, s1, t, 0.0);
    Vec3d pt0 = EvaluateRoadPoint(road, s, t - eps, 0.0);
    Vec3d pt1 = EvaluateRoadPoint(road, s, t + eps, 0.0);

    Vec3d ds_vec = ps1 - ps0;
    Vec3d dt_vec = pt1 - pt0;
    Vec3d n{
        ds_vec.y * dt_vec.z - ds_vec.z * dt_vec.y,
        ds_vec.z * dt_vec.x - ds_vec.x * dt_vec.z,
        ds_vec.x * dt_vec.y - ds_vec.y * dt_vec.x,
    };
    double len = n.Length();
    if (len < 1e-12) return {0.0, 0.0, 1.0};
    n = n * (1.0 / len);
    if (n.z < 0.0) n = n * -1.0;
    return n;
}

bool IsRoadPointOnBridge(const XodrRoad& road, double s) {
    for (const auto& br : road.bridges) {
        if (s >= br.s - 1e-6 && s <= br.s + br.length + 1e-6) {
            return true;
        }
    }
    return false;
}

EvaluatedCrossSection EvaluateCrossSection(const XodrRoad& road, double s_in) {
    double s = std::clamp(s_in, 0.0, road.length);
    EvaluatedCrossSection cs;
    cs.road_id = road.id;
    cs.s = s;
    cs.ref_pose = EvaluateRefPose(road, s);
    cs.lane_offset = EvaluateCubicList(road.lane_offsets, s, 0.0);
    cs.center_point = EvaluateRoadPoint(road, s, cs.lane_offset, 0.0);

    size_t sec_idx = 0;
    for (size_t i = 0; i < road.lane_sections.size(); ++i) {
        if (road.lane_sections[i].s <= s + 1e-9) {
            sec_idx = i;
        } else {
            break;
        }
    }
    cs.lane_section_idx = sec_idx;
    const auto& sec = road.lane_sections[sec_idx];
    double ds_sec = std::max(0.0, s - sec.s);
    cs.center_mark = FindActiveRoadMark(sec.center_lane.road_marks, ds_sec);

    // Evaluate left lanes (+1, +2, ...) moving outward from lane_offset
    double t_curr = cs.lane_offset;
    for (const auto& lane : sec.left_lanes) {
        double t_in = t_curr;
        double t_out = t_in;
        if (!lane.borders.empty()) {
            // Border specifies absolute t relative to reference line (do NOT accumulate!)
            t_out = EvaluateCubicList(lane.borders, ds_sec, t_in);
        } else if (!lane.widths.empty()) {
            double w = std::max(0.0, EvaluateCubicList(lane.widths, ds_sec, 0.0));
            t_out = t_in + w;
        }
        auto [h_in, h_out] = FindActiveLaneHeight(lane.heights, ds_sec);
        if (lane.type == "sidewalk" && h_in == 0.0 && h_out == 0.0) {
            h_in = 0.15;
            h_out = 0.15;
        } else if (lane.type == "curb" && h_in == 0.0 && h_out == 0.0) {
            h_in = 0.0;
            h_out = 0.15;
        }

        EvaluatedLaneSlice slice;
        slice.lane_id = lane.id;
        slice.type = lane.type;
        slice.t_inner = t_in;
        slice.t_outer = t_out;
        slice.width = std::abs(t_out - t_in);
        slice.h_inner = h_in;
        slice.h_outer = h_out;
        slice.p_inner = EvaluateRoadPoint(road, s, t_in, h_in);
        slice.p_outer = EvaluateRoadPoint(road, s, t_out, h_out);
        slice.normal = EvaluateSurfaceNormal(road, s, 0.5 * (t_in + t_out));
        slice.road_mark = FindActiveRoadMark(lane.road_marks, ds_sec);
        cs.lanes.push_back(std::move(slice));
        t_curr = t_out;
    }

    // Evaluate right lanes (-1, -2, ...) moving outward from lane_offset
    t_curr = cs.lane_offset;
    for (const auto& lane : sec.right_lanes) {
        double t_in = t_curr;
        double t_out = t_in;
        if (!lane.borders.empty()) {
            t_out = EvaluateCubicList(lane.borders, ds_sec, t_in);
        } else if (!lane.widths.empty()) {
            double w = std::max(0.0, EvaluateCubicList(lane.widths, ds_sec, 0.0));
            t_out = t_in - w;
        }
        auto [h_in, h_out] = FindActiveLaneHeight(lane.heights, ds_sec);
        if (lane.type == "sidewalk" && h_in == 0.0 && h_out == 0.0) {
            h_in = 0.15;
            h_out = 0.15;
        } else if (lane.type == "curb" && h_in == 0.0 && h_out == 0.0) {
            h_in = 0.0;
            h_out = 0.15;
        }

        EvaluatedLaneSlice slice;
        slice.lane_id = lane.id;
        slice.type = lane.type;
        slice.t_inner = t_in;
        slice.t_outer = t_out;
        slice.width = std::abs(t_out - t_in);
        slice.h_inner = h_in;
        slice.h_outer = h_out;
        slice.p_inner = EvaluateRoadPoint(road, s, t_in, h_in);
        slice.p_outer = EvaluateRoadPoint(road, s, t_out, h_out);
        slice.normal = EvaluateSurfaceNormal(road, s, 0.5 * (t_in + t_out));
        slice.road_mark = FindActiveRoadMark(lane.road_marks, ds_sec);
        cs.lanes.push_back(std::move(slice));
        t_curr = t_out;
    }

    return cs;
}

}  // namespace gs::tools
