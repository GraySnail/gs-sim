#include "tools/map_converter/road_builder.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <tuple>

#include <nlohmann/json.hpp>

#include "tools/common/glb_io.hpp"
#include "tools/common/sha256.hpp"
#include "tools/map_converter/xodr_parser.hpp"

namespace gs::tools {

namespace fs = std::filesystem;

namespace {

// Semantic class IDs matching engine/assets/mesh_asset.hpp
constexpr uint32_t kSemRoad = 1;
constexpr uint32_t kSemLaneMarking = 2;
constexpr uint32_t kSemCurb = 3;
constexpr uint32_t kSemTrafficSign = 6;

// Material IDs matching physical material library
constexpr uint32_t kMatAsphalt = 1;
constexpr uint32_t kMatMarkingWhite = 2;
constexpr uint32_t kMatMarkingYellow = 3;
constexpr uint32_t kMatCurbConcrete = 4;
constexpr uint32_t kMatSidewalkConcrete = 5;
constexpr uint32_t kMatBridgeDeck = 6;

struct DoubleVertex {
    Vec3d pos{};
    Vec3d normal{0.0, 0.0, 1.0};
    double u = 0.0;
    double v = 0.0;
};

struct WorldTriangle {
    DoubleVertex v[3];
    int material_index = 0;  // 0=asphalt, 1=sidewalk, 2=curb, 3=white_mark, 4=yellow_mark, 5=bridge
    ToolPrimitiveMapping mapping{};
};

std::vector<ToolMaterial> MakeWhiteboxMaterials() {
    return {
        {"mat_asphalt_road",       {0.18f, 0.19f, 0.21f, 1.0f}, 0.0f, 0.88f},
        {"mat_sidewalk_concrete",  {0.62f, 0.62f, 0.60f, 1.0f}, 0.0f, 0.85f},
        {"mat_curb_stone",         {0.48f, 0.48f, 0.46f, 1.0f}, 0.0f, 0.80f},
        {"mat_marking_white",      {0.94f, 0.94f, 0.92f, 1.0f}, 0.0f, 0.55f},
        {"mat_marking_yellow",     {0.92f, 0.76f, 0.15f, 1.0f}, 0.0f, 0.55f},
        {"mat_bridge_deck",        {0.26f, 0.28f, 0.34f, 1.0f}, 0.0f, 0.82f},
    };
}

double TriArea(const Vec3d& a, const Vec3d& b, const Vec3d& c) {
    Vec3d ab = b - a;
    Vec3d ac = c - a;
    Vec3d cr{
        ab.y * ac.z - ab.z * ac.y,
        ab.z * ac.x - ab.x * ac.z,
        ab.x * ac.y - ab.y * ac.x,
    };
    return 0.5 * cr.Length();
}

void EmitTriangle(std::vector<WorldTriangle>& out,
                  const DoubleVertex& a, const DoubleVertex& b, const DoubleVertex& c,
                  int mat_idx, const ToolPrimitiveMapping& mapping) {
    Vec3d ab = b.pos - a.pos;
    Vec3d ac = c.pos - a.pos;
    Vec3d cr{
        ab.y * ac.z - ab.z * ac.y,
        ab.z * ac.x - ab.x * ac.z,
        ab.x * ac.y - ab.y * ac.x,
    };
    double area2 = cr.Length();
    if (area2 < 1e-8) return;  // Skip degenerate sliver triangles cleanly

    WorldTriangle tri;
    tri.material_index = mat_idx;
    tri.mapping = mapping;
    // Enforce outward +Z winding
    if (cr.z >= 0.0) {
        tri.v[0] = a;
        tri.v[1] = b;
        tri.v[2] = c;
    } else {
        tri.v[0] = a;
        tri.v[1] = c;
        tri.v[2] = b;
    }
    out.push_back(tri);
}

DoubleVertex LerpVertex(const DoubleVertex& a, const DoubleVertex& b, double t) {
    DoubleVertex out;
    out.pos = a.pos + (b.pos - a.pos) * t;
    Vec3d n = a.normal + (b.normal - a.normal) * t;
    double nl = n.Length();
    out.normal = (nl > 1e-12) ? (n * (1.0 / nl)) : Vec3d{0.0, 0.0, 1.0};
    out.u = a.u + (b.u - a.u) * t;
    out.v = a.v + (b.v - a.v) * t;
    return out;
}

// Clips a convex polygon against a single axis-aligned half-plane.
// axis: 0 for X, 1 for Y; keep_ge: true keeps coord >= plane, false keeps coord <= plane.
std::vector<DoubleVertex> ClipPolyAgainstPlane(const std::vector<DoubleVertex>& poly,
                                               int axis, double plane, bool keep_ge) {
    if (poly.empty()) return {};
    auto eval = [&](const DoubleVertex& v) -> double {
        double c = (axis == 0) ? v.pos.x : v.pos.y;
        return keep_ge ? (c - plane) : (plane - c);
    };

    std::vector<DoubleVertex> out;
    out.reserve(poly.size() + 2);
    constexpr double kEps = -1e-11;

    for (size_t i = 0; i < poly.size(); ++i) {
        const auto& cur = poly[i];
        const auto& nxt = poly[(i + 1) % poly.size()];
        double dc = eval(cur);
        double dn = eval(nxt);
        bool c_in = dc >= kEps;
        bool n_in = dn >= kEps;

        if (c_in) {
            out.push_back(cur);
        }
        if (c_in != n_in) {
            double denom = dc - dn;
            double t = (std::abs(denom) > 1e-15) ? std::clamp(dc / denom, 0.0, 1.0) : 0.5;
            DoubleVertex iv = LerpVertex(cur, nxt, t);
            // Lock exact boundary coordinate so adjacent tiles share bitwise-identical seam vertices!
            if (axis == 0) iv.pos.x = plane;
            else iv.pos.y = plane;
            out.push_back(iv);
        }
    }
    return out;
}

std::vector<DoubleVertex> ClipTriangleToTile(const WorldTriangle& tri,
                                             double xmin, double xmax,
                                             double ymin, double ymax) {
    std::vector<DoubleVertex> poly = {tri.v[0], tri.v[1], tri.v[2]};
    poly = ClipPolyAgainstPlane(poly, 0, xmin, true);
    poly = ClipPolyAgainstPlane(poly, 0, xmax, false);
    poly = ClipPolyAgainstPlane(poly, 1, ymin, true);
    poly = ClipPolyAgainstPlane(poly, 1, ymax, false);

    // Snap vertices within 1e-7 m of boundary onto exact boundary value for seam locking
    for (auto& v : poly) {
        if (std::abs(v.pos.x - xmin) < 1e-7) v.pos.x = xmin;
        if (std::abs(v.pos.x - xmax) < 1e-7) v.pos.x = xmax;
        if (std::abs(v.pos.y - ymin) < 1e-7) v.pos.y = ymin;
        if (std::abs(v.pos.y - ymax) < 1e-7) v.pos.y = ymax;
    }
    return poly;
}

std::vector<double> CollectForcedBreakpoints(const XodrRoad& road,
                                             double s_start, double s_end) {
    std::vector<double> pts = {s_start, s_end};
    auto add = [&](double s) {
        if (s > s_start + 1e-7 && s < s_end - 1e-7) {
            pts.push_back(s);
        }
    };

    for (const auto& g : road.plan_view) {
        add(g.s);
        add(g.s + g.length);
    }
    for (const auto& e : road.elevations) add(e.s);
    for (const auto& se : road.superelevations) add(se.s);
    for (const auto& lo : road.lane_offsets) add(lo.s);
    for (const auto& br : road.bridges) {
        add(br.s);
        add(br.s + br.length);
    }

    for (const auto& sec : road.lane_sections) {
        add(sec.s);
        auto add_lane_bps = [&](const XodrLane& ln) {
            for (const auto& w : ln.widths) add(sec.s + w.s);
            for (const auto& b : ln.borders) add(sec.s + b.s);
            for (const auto& h : ln.heights) add(sec.s + h.s_offset);
            for (const auto& rm : ln.road_marks) add(sec.s + rm.s_offset);
        };
        add_lane_bps(sec.center_lane);
        for (const auto& ln : sec.left_lanes) add_lane_bps(ln);
        for (const auto& ln : sec.right_lanes) add_lane_bps(ln);
    }

    std::sort(pts.begin(), pts.end());
    std::vector<double> dedup;
    for (double s : pts) {
        if (dedup.empty() || s - dedup.back() > 1e-6) {
            dedup.push_back(s);
        }
    }
    return dedup;
}

void AdaptiveSubdivide(const XodrRoad& road, double s0, double s1,
                       const MapConvertOptions& opts, int depth,
                       std::vector<double>& out_s) {
    if (s1 - s0 <= 1e-5) return;
    if (depth >= 12) {
        out_s.push_back(s1);
        return;
    }

    double sm = 0.5 * (s0 + s1);
    EvaluatedCrossSection c0 = EvaluateCrossSection(road, s0);
    EvaluatedCrossSection cm = EvaluateCrossSection(road, sm);
    EvaluatedCrossSection c1 = EvaluateCrossSection(road, s1);

    double max_h_err = 0.0;
    double max_z_err = 0.0;

    auto check_pt = [&](const Vec3d& p0, const Vec3d& pm, const Vec3d& p1) {
        Vec3d mid = (p0 + p1) * 0.5;
        double dx = pm.x - mid.x;
        double dy = pm.y - mid.y;
        double dz = std::abs(pm.z - mid.z);
        max_h_err = std::max(max_h_err, std::sqrt(dx * dx + dy * dy));
        max_z_err = std::max(max_z_err, dz);
    };

    check_pt(c0.center_point, cm.center_point, c1.center_point);

    std::map<int32_t, const EvaluatedLaneSlice*> m0, mm, m1;
    for (const auto& l : c0.lanes) m0[l.lane_id] = &l;
    for (const auto& l : cm.lanes) mm[l.lane_id] = &l;
    for (const auto& l : c1.lanes) m1[l.lane_id] = &l;
    for (const auto& [lid, l0] : m0) {
        auto itm = mm.find(lid);
        auto it1 = m1.find(lid);
        if (itm != mm.end() && it1 != m1.end()) {
            check_pt(l0->p_inner, itm->second->p_inner, it1->second->p_inner);
            check_pt(l0->p_outer, itm->second->p_outer, it1->second->p_outer);
        }
    }

    double d_hdg = std::abs(c1.ref_pose.hdg - c0.ref_pose.hdg);
    while (d_hdg > kPiD) d_hdg = std::abs(d_hdg - 2.0 * kPiD);

    bool need_split = (s1 - s0 > opts.max_segment_len_m) ||
                      (max_h_err > opts.max_horiz_chord_err_m) ||
                      (max_z_err > opts.max_elev_err_m) ||
                      (d_hdg > opts.max_heading_step_rad);

    if (need_split) {
        AdaptiveSubdivide(road, s0, sm, opts, depth + 1, out_s);
        AdaptiveSubdivide(road, sm, s1, opts, depth + 1, out_s);
    } else {
        out_s.push_back(s1);
    }
}

void EmitRoadMarkStrip(std::vector<WorldTriangle>& tris,
                       const XodrRoad& road,
                       double s0, double s1,
                       double t0, double t1,
                       double h0, double h1,
                       const XodrRoadMark& mark,
                       int32_t lane_id,
                       int32_t elev_layer,
                       uint32_t part_id,
                       nlohmann::json& protection_masks) {
    if (mark.type == "none" || mark.type.empty()) return;
    double half_w = std::max(0.04, 0.5 * mark.width);
    bool is_yellow = (mark.color == "yellow");
    int mat_idx = is_yellow ? 4 : 3;
    uint32_t mat_id = is_yellow ? kMatMarkingYellow : kMatMarkingWhite;

    // For broken markings, draw continuous dash segments in continuous-s phase (3m dash, 6m gap)
    auto emit_dash = [&](double a, double b) {
        double frac0 = (s1 > s0) ? (a - s0) / (s1 - s0) : 0.0;
        double frac1 = (s1 > s0) ? (b - s0) / (s1 - s0) : 1.0;
        double ta = t0 + (t1 - t0) * frac0;
        double tb = t0 + (t1 - t0) * frac1;
        double ha = h0 + (h1 - h0) * frac0 + 0.002;  // 2 mm lift above asphalt
        double hb = h0 + (h1 - h0) * frac1 + 0.002;

        Vec3d p0l = EvaluateRoadPoint(road, a, ta + half_w, ha);
        Vec3d p0r = EvaluateRoadPoint(road, a, ta - half_w, ha);
        Vec3d p1l = EvaluateRoadPoint(road, b, tb + half_w, hb);
        Vec3d p1r = EvaluateRoadPoint(road, b, tb - half_w, hb);
        Vec3d n0 = EvaluateSurfaceNormal(road, a, ta);
        Vec3d n1 = EvaluateSurfaceNormal(road, b, tb);

        DoubleVertex v0l{p0l, n0, a / 4.0, (ta + half_w) / 4.0};
        DoubleVertex v0r{p0r, n0, a / 4.0, (ta - half_w) / 4.0};
        DoubleVertex v1l{p1l, n1, b / 4.0, (tb + half_w) / 4.0};
        DoubleVertex v1r{p1r, n1, b / 4.0, (tb - half_w) / 4.0};

        ToolPrimitiveMapping pm;
        pm.part_id = part_id;
        pm.material_id = mat_id;
        pm.semantic_class_id = kSemLaneMarking;
        pm.source_road_id = road.id;
        pm.source_lane_id = lane_id;
        pm.elevation_layer = elev_layer;

        EmitTriangle(tris, v0r, v1r, v1l, mat_idx, pm);
        EmitTriangle(tris, v0r, v1l, v0l, mat_idx, pm);

        double minx = std::min({p0l.x, p0r.x, p1l.x, p1r.x});
        double maxx = std::max({p0l.x, p0r.x, p1l.x, p1r.x});
        double miny = std::min({p0l.y, p0r.y, p1l.y, p1r.y});
        double maxy = std::max({p0l.y, p0r.y, p1l.y, p1r.y});
        protection_masks.push_back({
            {"mask_id", "mark_r" + std::to_string(road.id) + "_l" + std::to_string(lane_id) +
                        "_s" + std::to_string(static_cast<int>(a * 100.0))},
            {"kind", "road_marking"},
            {"mark_type", mark.type},
            {"road_id", road.id},
            {"lane_id", lane_id},
            {"elevation_layer", elev_layer},
            {"bbox_xy", {minx, miny, maxx, maxy}},
        });
    };

    if (mark.type == "broken") {
        constexpr double kPeriod = 9.0;
        constexpr double kDash = 3.0;
        double k0 = std::floor(s0 / kPeriod);
        double k1 = std::floor(s1 / kPeriod);
        for (double k = k0; k <= k1; k += 1.0) {
            double ds_a = std::max(s0, k * kPeriod);
            double ds_b = std::min(s1, k * kPeriod + kDash);
            if (ds_b - ds_a > 0.05) {
                emit_dash(ds_a, ds_b);
            }
        }
    } else {
        emit_dash(s0, s1);
    }
}

void AddWorldTriangleToScene(ToolScene& scene, const WorldTriangle& wt,
                             const Vec3d& origin_offset) {
    // Group into one primitive per material_index so GLB stays compact while preserving
    // per-triangle PrimitiveMapping arrays!
    int mi = wt.material_index;
    while (static_cast<int>(scene.primitives.size()) <= mi) {
        ToolMeshPrimitive p;
        p.material_index = static_cast<int>(scene.primitives.size());
        p.name = (p.material_index < static_cast<int>(scene.materials.size()))
                     ? scene.materials[p.material_index].name
                     : ("prim_" + std::to_string(p.material_index));
        scene.primitives.push_back(std::move(p));
    }
    auto& prim = scene.primitives[mi];
    uint32_t base = static_cast<uint32_t>(prim.vertices.size());
    for (int k = 0; k < 3; ++k) {
        Vec3d lp = wt.v[k].pos - origin_offset;
        ToolVertex tv;
        tv.position = {static_cast<float>(lp.x), static_cast<float>(lp.y), static_cast<float>(lp.z)};
        tv.normal = {static_cast<float>(wt.v[k].normal.x),
                     static_cast<float>(wt.v[k].normal.y),
                     static_cast<float>(wt.v[k].normal.z)};
        tv.uv = {static_cast<float>(wt.v[k].u), static_cast<float>(wt.v[k].v)};
        prim.vertices.push_back(tv);
    }
    prim.indices.push_back(base + 0);
    prim.indices.push_back(base + 1);
    prim.indices.push_back(base + 2);
    prim.primitive_mappings.push_back(wt.mapping);
}

bool WritePrimitiveMappingsSidecar(const ToolScene& scene,
                                   const std::string& glb_filename,
                                   const fs::path& sidecar_path,
                                   std::string* error_out) {
    nlohmann::json prims_j = nlohmann::json::array();
    size_t out_idx = 0;
    for (const auto& prim : scene.primitives) {
        if (prim.vertices.empty() || prim.indices.empty()) continue;
        std::string mat_name = prim.name;
        if (prim.material_index >= 0 &&
            static_cast<size_t>(prim.material_index) < scene.materials.size()) {
            mat_name = scene.materials[static_cast<size_t>(prim.material_index)].name;
        }
        nlohmann::json maps_j = nlohmann::json::array();
        for (const auto& pm : prim.primitive_mappings) {
            maps_j.push_back({
                {"part_id", pm.part_id},
                {"material_id", pm.material_id},
                {"semantic_class_id", pm.semantic_class_id},
                {"source_road_id", pm.source_road_id},
                {"source_lane_id", pm.source_lane_id},
                {"elevation_layer", pm.elevation_layer},
            });
        }
        nlohmann::json entry = {
            {"primitive_index", out_idx++},
            {"name", prim.name},
            {"material_name", mat_name},
            {"triangle_count", prim.indices.size() / 3},
            {"primitive_mappings", std::move(maps_j)},
        };
        if (!prim.primitive_mappings.empty()) {
            const auto& first = prim.primitive_mappings.front();
            entry["uniform_mapping"] = {
                {"part_id", first.part_id},
                {"material_id", first.material_id},
                {"semantic_class_id", first.semantic_class_id},
                {"source_road_id", first.source_road_id},
                {"source_lane_id", first.source_lane_id},
                {"elevation_layer", first.elevation_layer},
            };
        }
        prims_j.push_back(std::move(entry));
    }

    nlohmann::json root = {
        {"schema_version", 1},
        {"glb_file", glb_filename},
        {"primitives", std::move(prims_j)},
    };
    std::ofstream ofs(sidecar_path);
    if (!ofs.is_open()) {
        if (error_out) *error_out = "Unable to write primitive mappings sidecar: " + sidecar_path.string();
        return false;
    }
    ofs << root.dump(2) << "\n";
    return ofs.good();
}

int32_t EvaluateElevationLayer(const XodrRoad& road, double s) {
    return (road.elevation_level > 0 || IsRoadPointOnBridge(road, s)) ? 1 : 0;
}

}  // namespace

MapConvertSummary ConvertXodrMapToDirectory(const XodrMap& map,
                                            const std::string& source_xodr_path,
                                            const std::string& output_dir,
                                            const MapConvertOptions& options) {
    MapConvertSummary summary;
    std::error_code ec;
    fs::path out_root(output_dir);
    fs::create_directories(out_root / "roads", ec);
    fs::create_directories(out_root / "editor", ec);
    fs::create_directories(out_root / "runtime" / "tiles", ec);
    fs::create_directories(out_root / "reports", ec);
    if (ec) {
        summary.error = "Failed to create output directories: " + ec.message();
        return summary;
    }

    std::string map_id = options.map_id;
    if (map_id.empty()) {
        map_id = !map.header.name.empty()
                     ? map.header.name
                     : fs::path(source_xodr_path).stem().string();
    }
    if (map_id.empty()) map_id = "converted_map";

    // Copy source .xodr into output directory so the directory is self-contained.
    std::string xodr_filename = map_id + ".xodr";
    fs::path dst_xodr = out_root / xodr_filename;
    if (!source_xodr_path.empty() && fs::exists(source_xodr_path)) {
        fs::path src_canon = fs::weakly_canonical(source_xodr_path, ec);
        fs::path dst_canon = fs::weakly_canonical(dst_xodr, ec);
        if (src_canon != dst_canon) {
            fs::copy_file(source_xodr_path, dst_xodr, fs::copy_options::overwrite_existing, ec);
        }
    }

    std::vector<WorldTriangle> all_world_tris;
    nlohmann::json road_network = {
        {"schema_version", 1},
        {"map_id", map_id},
        {"tile_size_m", options.tile_size_m},
        {"enu_origin", {
            {"has_georef", !map.header.geo_reference.empty()},
            {"projection", map.header.geo_reference.empty() ? "local_enu" : map.header.geo_reference},
            {"elevation_datum", "ellipsoidal"},
            {"offset", {map.header.offset_x, map.header.offset_y, map.header.offset_z}},
        }},
        {"roads", nlohmann::json::array()},
        {"junctions", nlohmann::json::array()},
        {"signals", nlohmann::json::array()},
    };

    nlohmann::json facility_anchors = {
        {"schema_version", 1},
        {"map_id", map_id},
        {"anchors", nlohmann::json::array()},
    };

    nlohmann::json exclusion_zones = {
        {"schema_version", 1},
        {"map_id", map_id},
        {"drivable_zones", nlohmann::json::array()},
        {"marking_protection_masks", nlohmann::json::array()},
        {"signal_sightlines", nlohmann::json::array()},
        {"under_bridge_clearances", nlohmann::json::array()},
    };

    nlohmann::json ground_truth = {
        {"schema_version", 1},
        {"map_id", map_id},
        {"source_xodr", xodr_filename},
        {"sampling_note", "Independent analytical cross-sections distinct from mesh vertices"},
        {"sections", nlohmann::json::array()},
    };

    // Deterministic junction connecting-road layer rank by sorted road ID to prevent coplanar
    // Z-fighting (e.g. Map05 Conn_EW vs Conn_SN) while remaining flush at junction entry/exit seams.
    std::map<int64_t, std::vector<int64_t>> junction_road_ids;
    for (const auto& r : map.roads) {
        if (r.junction_id >= 0) {
            junction_road_ids[r.junction_id].push_back(r.id);
        }
    }
    std::map<int64_t, size_t> connecting_road_layer_rank;
    std::map<int64_t, size_t> junction_max_rank;
    for (auto& [jid, rids] : junction_road_ids) {
        std::sort(rids.begin(), rids.end());
        rids.erase(std::unique(rids.begin(), rids.end()), rids.end());
        junction_max_rank[jid] = (rids.size() > 1) ? (rids.size() - 1) : 1;
        for (size_t idx = 0; idx < rids.size(); ++idx) {
            connecting_road_layer_rank[rids[idx]] = idx;
        }
    }
    auto junction_z_offset = [&](const XodrRoad& r, double s) -> double {
        if (r.junction_id < 0) return 0.0;
        auto it = connecting_road_layer_rank.find(r.id);
        if (it == connecting_road_layer_rank.end() || it->second == 0) return 0.0;
        size_t max_rank = 1;
        auto mit = junction_max_rank.find(r.junction_id);
        if (mit != junction_max_rank.end()) {
            max_rank = mit->second;
        }
        const double layer_step_m =
            std::min(0.0005, 0.0025 / static_cast<double>(std::max<size_t>(1, max_rank)));
        const double max_off = std::min(static_cast<double>(it->second) * layer_step_m, 0.0025);
        const double ramp = std::min(1.0, 0.1 * r.length);
        if (ramp <= 1e-6) return max_off;
        const double w_start = std::clamp(s / ramp, 0.0, 1.0);
        const double w_end = std::clamp((r.length - s) / ramp, 0.0, 1.0);
        return max_off * std::min(w_start, w_end);
    };

    uint32_t next_part_id = 1;

    for (const auto& road : map.roads) {
        nlohmann::json road_j = {
            {"id", road.id},
            {"name", road.name},
            {"length", road.length},
            {"junction_id", road.junction_id},
            {"elevation_level", road.elevation_level},
            {"has_bridge", !road.bridges.empty()},
            {"predecessor", {
                {"element_type", road.predecessor.element_type},
                {"element_id", road.predecessor.element_id},
                {"contact_point", road.predecessor.contact_point},
            }},
            {"successor", {
                {"element_type", road.successor.element_type},
                {"element_id", road.successor.element_id},
                {"contact_point", road.successor.contact_point},
            }},
            {"reference_line", nlohmann::json::array()},
            {"lane_sections", nlohmann::json::array()},
        };

        // Process each laneSection independently so transitions never interpolate across sections
        for (size_t si = 0; si < road.lane_sections.size(); ++si) {
            double sec_start = road.lane_sections[si].s;
            double sec_end = (si + 1 < road.lane_sections.size())
                                 ? road.lane_sections[si + 1].s
                                 : road.length;
            if (sec_end <= sec_start + 1e-6) continue;

            std::vector<double> forced = CollectForcedBreakpoints(road, sec_start, sec_end);
            std::vector<double> samples;
            samples.push_back(forced.front());
            for (size_t bi = 0; bi + 1 < forced.size(); ++bi) {
                AdaptiveSubdivide(road, forced[bi], forced[bi + 1], options, 0, samples);
            }

            // Emit reference line polyline samples for road_network.json
            for (double s : samples) {
                RefPose rp = EvaluateRefPose(road, s);
                int elev_layer = EvaluateElevationLayer(road, s);
                road_j["reference_line"].push_back({
                    {"s", s},
                    {"x", rp.x},
                    {"y", rp.y},
                    {"z", rp.z},
                    {"hdg", rp.hdg},
                    {"superelevation", rp.superelevation},
                    {"elevation_layer", elev_layer},
                });
            }

            // Record lane section metadata
            nlohmann::json sec_j = {
                {"s_start", sec_start},
                {"s_end", sec_end},
                {"lanes", nlohmann::json::array()},
            };
            auto add_lane_meta = [&](const XodrLane& ln) {
                sec_j["lanes"].push_back({
                    {"id", ln.id},
                    {"type", ln.type},
                    {"has_predecessor", ln.has_predecessor},
                    {"predecessor_id", ln.predecessor_id},
                    {"has_successor", ln.has_successor},
                    {"successor_id", ln.successor_id},
                });
            };
            for (const auto& ln : road.lane_sections[si].left_lanes) add_lane_meta(ln);
            for (const auto& ln : road.lane_sections[si].right_lanes) add_lane_meta(ln);
            road_j["lane_sections"].push_back(std::move(sec_j));

            // Assign stable per-(road, section, lane) part_ids
            std::map<int32_t, uint32_t> lane_part_ids;
            uint32_t center_mark_part_id = next_part_id++;

            // Build cross-section mesh strips
            // Slightly inset s at section ends by 1e-9 when evaluating so we stay strictly inside section si
            for (size_t k = 0; k + 1 < samples.size(); ++k) {
                double s0 = samples[k];
                double s1 = samples[k + 1];
                if (s1 - s0 < 1e-6) continue;

                double eval_s0 = (k == 0) ? (s0 + 1e-7) : s0;
                double eval_s1 = (k + 1 == samples.size() - 1) ? (s1 - 1e-7) : s1;
                if (eval_s0 > eval_s1) {
                    eval_s0 = s0;
                    eval_s1 = s1;
                }

                EvaluatedCrossSection c0 = EvaluateCrossSection(road, eval_s0);
                EvaluatedCrossSection c1 = EvaluateCrossSection(road, eval_s1);
                // Re-evaluate exact boundary endpoints while preserving section si's widths via
                // clamp to exact s0/s1 if they are interior
                if (k == 0) {
                    c0.s = s0;
                    c0.center_point = EvaluateRoadPoint(road, s0, c0.lane_offset, 0.0);
                    for (auto& l : c0.lanes) {
                        l.p_inner = EvaluateRoadPoint(road, s0, l.t_inner, l.h_inner);
                        l.p_outer = EvaluateRoadPoint(road, s0, l.t_outer, l.h_outer);
                    }
                }
                if (k + 1 == samples.size() - 1) {
                    c1.s = s1;
                    c1.center_point = EvaluateRoadPoint(road, s1, c1.lane_offset, 0.0);
                    for (auto& l : c1.lanes) {
                        l.p_inner = EvaluateRoadPoint(road, s1, l.t_inner, l.h_inner);
                        l.p_outer = EvaluateRoadPoint(road, s1, l.t_outer, l.h_outer);
                    }
                }

                const double jz0 = junction_z_offset(road, s0);
                const double jz1 = junction_z_offset(road, s1);

                double smid = 0.5 * (s0 + s1);
                bool on_bridge = IsRoadPointOnBridge(road, smid);
                int32_t elev_layer = EvaluateElevationLayer(road, smid);

                // Center road marking
                EmitRoadMarkStrip(all_world_tris, road, s0, s1,
                                  c0.lane_offset, c1.lane_offset, jz0, jz1,
                                  c0.center_mark, 0, elev_layer, center_mark_part_id,
                                  exclusion_zones["marking_protection_masks"]);

                std::map<int32_t, const EvaluatedLaneSlice*> m1;
                for (const auto& l : c1.lanes) m1[l.lane_id] = &l;

                for (const auto& l0 : c0.lanes) {
                    auto it1 = m1.find(l0.lane_id);
                    if (it1 == m1.end()) continue;
                    const auto& l1 = *it1->second;

                    if (l0.width < 1e-4 && l1.width < 1e-4) continue;  // Pinch-to-zero skip

                    if (lane_part_ids.find(l0.lane_id) == lane_part_ids.end()) {
                        lane_part_ids[l0.lane_id] = next_part_id++;
                    }
                    uint32_t part_id = lane_part_ids[l0.lane_id];

                    int mat_idx = 0;
                    uint32_t mat_id = kMatAsphalt;
                    uint32_t sem_id = kSemRoad;
                    if (l0.type == "sidewalk") {
                        mat_idx = 1;
                        mat_id = kMatSidewalkConcrete;
                        sem_id = kSemCurb;
                    } else if (l0.type == "curb" || l0.type == "border") {
                        mat_idx = 2;
                        mat_id = kMatCurbConcrete;
                        sem_id = kSemCurb;
                    } else if (on_bridge) {
                        mat_idx = 5;
                        mat_id = kMatBridgeDeck;
                        sem_id = kSemRoad;
                    }

                    ToolPrimitiveMapping pm;
                    pm.part_id = part_id;
                    pm.material_id = mat_id;
                    pm.semantic_class_id = sem_id;
                    pm.source_road_id = road.id;
                    pm.source_lane_id = l0.lane_id;
                    pm.elevation_layer = elev_layer;

                    Vec3d p0_in = l0.p_inner + Vec3d{0.0, 0.0, jz0};
                    Vec3d p0_out = l0.p_outer + Vec3d{0.0, 0.0, jz0};
                    Vec3d p1_in = l1.p_inner + Vec3d{0.0, 0.0, jz1};
                    Vec3d p1_out = l1.p_outer + Vec3d{0.0, 0.0, jz1};

                    DoubleVertex v0_in{p0_in, l0.normal, s0 / 4.0, l0.t_inner / 4.0};
                    DoubleVertex v0_out{p0_out, l0.normal, s0 / 4.0, l0.t_outer / 4.0};
                    DoubleVertex v1_in{p1_in, l1.normal, s1 / 4.0, l1.t_inner / 4.0};
                    DoubleVertex v1_out{p1_out, l1.normal, s1 / 4.0, l1.t_outer / 4.0};

                    if (l0.width < 1e-4) {
                        // Widening from zero: emit single clean triangle
                        EmitTriangle(all_world_tris, v0_in, v1_in, v1_out, mat_idx, pm);
                    } else if (l1.width < 1e-4) {
                        // Pinching to zero: emit single clean triangle
                        EmitTriangle(all_world_tris, v0_in, v0_out, v1_in, mat_idx, pm);
                    } else {
                        EmitTriangle(all_world_tris, v0_in, v1_in, v1_out, mat_idx, pm);
                        EmitTriangle(all_world_tris, v0_in, v1_out, v0_out, mat_idx, pm);
                    }

                    // Emit vertical curb riser wall when sidewalk/curb steps up from adjacent road
                    if (l0.type == "sidewalk" && l0.h_inner > 0.02) {
                        Vec3d base0 = EvaluateRoadPoint(road, s0, l0.t_inner, jz0);
                        Vec3d base1 = EvaluateRoadPoint(road, s1, l1.t_inner, jz1);
                        Vec3d riser_n = (l0.lane_id > 0)
                                            ? Vec3d{std::sin(c0.ref_pose.hdg), -std::cos(c0.ref_pose.hdg), 0.0}
                                            : Vec3d{-std::sin(c0.ref_pose.hdg), std::cos(c0.ref_pose.hdg), 0.0};
                        DoubleVertex rb0{base0, riser_n, s0 / 4.0, 0.0};
                        DoubleVertex rb1{base1, riser_n, s1 / 4.0, 0.0};
                        DoubleVertex rt0{p0_in, riser_n, s0 / 4.0, l0.h_inner / 4.0};
                        DoubleVertex rt1{p1_in, riser_n, s1 / 4.0, l1.h_inner / 4.0};
                        ToolPrimitiveMapping curb_pm = pm;
                        curb_pm.material_id = kMatCurbConcrete;
                        curb_pm.semantic_class_id = kSemCurb;
                        // Preserve exact riser orientation
                        WorldTriangle t_a{{rb0, rb1, rt1}, 2, curb_pm};
                        WorldTriangle t_b{{rb0, rt1, rt0}, 2, curb_pm};
                        if (TriArea(rb0.pos, rb1.pos, rt1.pos) > 1e-8) all_world_tris.push_back(t_a);
                        if (TriArea(rb0.pos, rt1.pos, rt0.pos) > 1e-8) all_world_tris.push_back(t_b);
                    }

                    // Outer lane road mark
                    if (l0.type == "driving" && l0.road_mark.type != "none") {
                        EmitRoadMarkStrip(all_world_tris, road, s0, s1,
                                          l0.t_outer, l1.t_outer, l0.h_outer + jz0, l1.h_outer + jz1,
                                          l0.road_mark, l0.lane_id, elev_layer,
                                          part_id + 100000U,
                                          exclusion_zones["marking_protection_masks"]);
                    }
                }
            }
        }

        // Record drivable bounding exclusion zone for this road
        {
            double minx = 1e30, miny = 1e30, maxx = -1e30, maxy = -1e30;
            double minz = 1e30, maxz = -1e30;
            int n_ex = std::max(4, static_cast<int>(std::ceil(road.length / 10.0)));
            for (int i = 0; i <= n_ex; ++i) {
                double s = road.length * static_cast<double>(i) / static_cast<double>(n_ex);
                auto cs = EvaluateCrossSection(road, s);
                for (const auto& l : cs.lanes) {
                    if (l.type != "driving") continue;
                    for (const auto& pt : {l.p_inner, l.p_outer}) {
                        minx = std::min(minx, pt.x); maxx = std::max(maxx, pt.x);
                        miny = std::min(miny, pt.y); maxy = std::max(maxy, pt.y);
                        minz = std::min(minz, pt.z); maxz = std::max(maxz, pt.z);
                    }
                }
            }
            if (minx <= maxx) {
                exclusion_zones["drivable_zones"].push_back({
                    {"zone_id", "drivable_road_" + std::to_string(road.id)},
                    {"road_id", road.id},
                    {"junction_id", road.junction_id},
                    {"bbox_xyz", {minx, miny, minz, maxx, maxy, maxz}},
                });
            }
        }

        // Bridges -> under-bridge clearance exclusion zones
        for (const auto& br : road.bridges) {
            Vec3d p0 = EvaluateRoadPoint(road, br.s, 0.0, 0.0);
            Vec3d p1 = EvaluateRoadPoint(road, br.s + br.length, 0.0, 0.0);
            exclusion_zones["under_bridge_clearances"].push_back({
                {"bridge_id", br.id},
                {"road_id", road.id},
                {"s_start", br.s},
                {"s_end", br.s + br.length},
                {"deck_z_min", std::min(p0.z, p1.z)},
                {"min_vertical_clearance_m", 4.5},
                {"bbox_xy", {std::min(p0.x, p1.x) - 10.0, std::min(p0.y, p1.y) - 10.0,
                             std::max(p0.x, p1.x) + 10.0, std::max(p0.y, p1.y) + 10.0}},
            });
        }

        // Objects -> facility anchors & stop-line protection masks
        for (const auto& obj : road.objects) {
            Vec3d pos = EvaluateRoadPoint(road, obj.s, obj.t, obj.z_offset);
            RefPose rp = EvaluateRefPose(road, obj.s);
            double world_hdg = rp.hdg + obj.hdg;
            facility_anchors["anchors"].push_back({
                {"anchor_id", "obj_r" + std::to_string(road.id) + "_" + obj.id},
                {"source_kind", "object"},
                {"source_id", obj.id},
                {"road_id", road.id},
                {"s", obj.s},
                {"t", obj.t},
                {"z_offset", obj.z_offset},
                {"type", obj.type},
                {"name", obj.name},
                {"position_enu", {pos.x, pos.y, pos.z}},
                {"heading_rad", world_hdg},
                {"dimensions_m", {obj.length, obj.width, obj.height}},
            });

            if (obj.type == "stopLine" || obj.name.find("stop") != std::string::npos ||
                obj.name.find("Stop") != std::string::npos) {
                double half_l = std::max(0.25, 0.5 * obj.length);
                double half_w = std::max(1.5, 0.5 * obj.width);
                exclusion_zones["marking_protection_masks"].push_back({
                    {"mask_id", "stopline_r" + std::to_string(road.id) + "_" + obj.id},
                    {"kind", "stop_line"},
                    {"road_id", road.id},
                    {"s", obj.s},
                    {"t", obj.t},
                    {"protected_object_id", "stop_line_" + obj.id},
                    {"bbox_xy", {pos.x - half_w, pos.y - half_w, pos.x + half_w, pos.y + half_w}},
                    {"half_length_m", half_l},
                    {"half_width_m", half_w},
                });
            }
        }

        // Signals -> facility anchors, road_network signals, and sightline exclusions
        for (const auto& sig : road.signals) {
            Vec3d pos = EvaluateRoadPoint(road, sig.s, sig.t, sig.z_offset);
            RefPose rp = EvaluateRefPose(road, sig.s);
            double world_hdg = rp.hdg + sig.h_offset;
            nlohmann::json sig_j = {
                {"anchor_id", "sig_r" + std::to_string(road.id) + "_" + sig.id},
                {"source_kind", "signal"},
                {"source_id", sig.id},
                {"road_id", road.id},
                {"s", sig.s},
                {"t", sig.t},
                {"z_offset", sig.z_offset},
                {"dynamic", sig.dynamic},
                {"orientation", sig.orientation},
                {"type", sig.type},
                {"subtype", sig.subtype},
                {"name", sig.name},
                {"position_enu", {pos.x, pos.y, pos.z}},
                {"heading_rad", world_hdg},
            };
            facility_anchors["anchors"].push_back(sig_j);
            road_network["signals"].push_back(sig_j);

            // Sightline corridor 30 m upstream of signal
            double s_approach = (sig.orientation == "+")
                                    ? std::max(0.0, sig.s - 30.0)
                                    : std::min(road.length, sig.s + 30.0);
            Vec3d p_app = EvaluateRoadPoint(road, s_approach, 0.0, 1.5);
            exclusion_zones["signal_sightlines"].push_back({
                {"signal_id", sig.id},
                {"road_id", road.id},
                {"from_enu", {p_app.x, p_app.y, p_app.z}},
                {"to_enu", {pos.x, pos.y, pos.z}},
                {"corridor_radius_m", 2.0},
            });
        }

        // Independent ground-truth cross-sections (irrational fractions strictly off mesh grid!)
        constexpr double kFracs[] = {0.0731, 0.2117, 0.3819, 0.5173, 0.6841, 0.8293, 0.9417};
        for (double f : kFracs) {
            double s_gt = road.length * f;
            auto cs = EvaluateCrossSection(road, s_gt);
            int elev_layer = EvaluateElevationLayer(road, s_gt);
            nlohmann::json sec_gt = {
                {"road_id", road.id},
                {"s", s_gt},
                {"elevation_layer", elev_layer},
                {"center_enu", {cs.center_point.x, cs.center_point.y, cs.center_point.z}},
                {"hdg", cs.ref_pose.hdg},
                {"superelevation", cs.ref_pose.superelevation},
                {"lanes", nlohmann::json::array()},
            };
            for (const auto& l : cs.lanes) {
                if (l.width < 0.05) continue;
                Vec3d mid_pt = EvaluateRoadPoint(road, s_gt, 0.5 * (l.t_inner + l.t_outer),
                                                 0.5 * (l.h_inner + l.h_outer));
                sec_gt["lanes"].push_back({
                    {"lane_id", l.lane_id},
                    {"type", l.type},
                    {"t_inner", l.t_inner},
                    {"t_outer", l.t_outer},
                    {"width", l.width},
                    {"p_inner_enu", {l.p_inner.x, l.p_inner.y, l.p_inner.z}},
                    {"p_outer_enu", {l.p_outer.x, l.p_outer.y, l.p_outer.z}},
                    {"p_mid_enu", {mid_pt.x, mid_pt.y, mid_pt.z}},
                });
            }
            ground_truth["sections"].push_back(std::move(sec_gt));
        }

        road_network["roads"].push_back(std::move(road_j));
    }

    // Export junctions into road_network.json
    for (const auto& junc : map.junctions) {
        nlohmann::json jj = {
            {"id", junc.id},
            {"name", junc.name},
            {"connections", nlohmann::json::array()},
        };
        for (const auto& c : junc.connections) {
            nlohmann::json cj = {
                {"id", c.id},
                {"incoming_road", c.incoming_road},
                {"connecting_road", c.connecting_road},
                {"contact_point", c.contact_point},
                {"lane_links", nlohmann::json::array()},
            };
            for (const auto& ll : c.lane_links) {
                cj["lane_links"].push_back({{"from", ll.from}, {"to", ll.to}});
            }
            jj["connections"].push_back(std::move(cj));
        }
        road_network["junctions"].push_back(std::move(jj));
    }

    // Build combined whitebox GLB (world ENU coordinates)
    ToolScene whitebox;
    whitebox.unit = "meters";
    whitebox.coord_frame = "enu";
    whitebox.asset_name = "Road_" + map_id + "_Whitebox_LOD0";
    whitebox.materials = MakeWhiteboxMaterials();
    for (const auto& wt : all_world_tris) {
        AddWorldTriangleToScene(whitebox, wt, {0.0, 0.0, 0.0});
    }
    if (!WriteGlb(whitebox, (out_root / "editor" / "whitebox.glb").string(), &summary.error)) {
        return summary;
    }
    if (options.export_primitive_mappings_sidecar) {
        if (!WritePrimitiveMappingsSidecar(
                whitebox, "whitebox.glb", out_root / "editor" / "whitebox.primitive_mappings.json",
                &summary.error)) {
            return summary;
        }
    }

    // Partition and clip triangles into exact locked-boundary ENU tiles
    double ts = static_cast<double>(options.tile_size_m);
    std::map<std::pair<int32_t, int32_t>, std::vector<WorldTriangle>> tile_tris;

    for (const auto& wt : all_world_tris) {
        double minx = std::min({wt.v[0].pos.x, wt.v[1].pos.x, wt.v[2].pos.x});
        double maxx = std::max({wt.v[0].pos.x, wt.v[1].pos.x, wt.v[2].pos.x});
        double miny = std::min({wt.v[0].pos.y, wt.v[1].pos.y, wt.v[2].pos.y});
        double maxy = std::max({wt.v[0].pos.y, wt.v[1].pos.y, wt.v[2].pos.y});

        int32_t tx0 = static_cast<int32_t>(std::floor(minx / ts));
        int32_t tx1 = static_cast<int32_t>(std::floor((maxx - 1e-9) / ts));
        int32_t ty0 = static_cast<int32_t>(std::floor(miny / ts));
        int32_t ty1 = static_cast<int32_t>(std::floor((maxy - 1e-9) / ts));
        if (tx1 < tx0) tx1 = tx0;
        if (ty1 < ty0) ty1 = ty0;

        for (int32_t tx = tx0; tx <= tx1; ++tx) {
            for (int32_t ty = ty0; ty <= ty1; ++ty) {
                double xmin = static_cast<double>(tx) * ts;
                double xmax = static_cast<double>(tx + 1) * ts;
                double ymin = static_cast<double>(ty) * ts;
                double ymax = static_cast<double>(ty + 1) * ts;
                auto poly = ClipTriangleToTile(wt, xmin, xmax, ymin, ymax);
                if (poly.size() < 3) continue;
                for (size_t i = 1; i + 1 < poly.size(); ++i) {
                    if (TriArea(poly[0].pos, poly[i].pos, poly[i + 1].pos) < 1e-8) continue;
                    WorldTriangle sub;
                    sub.v[0] = poly[0];
                    sub.v[1] = poly[i];
                    sub.v[2] = poly[i + 1];
                    sub.material_index = wt.material_index;
                    sub.mapping = wt.mapping;
                    tile_tris[{tx, ty}].push_back(sub);
                }
            }
        }
    }

    // Write each ENU tile GLB + meta JSON
    nlohmann::json scene_json = {
        {"schema_version", 1},
        {"map_id", map_id},
        {"unit", "meters"},
        {"coord_frame", "enu"},
        {"tile_size_m", options.tile_size_m},
        {"source_xodr", xodr_filename},
        {"tiles", nlohmann::json::array()},
        {"instances", nlohmann::json::array()},
    };

    size_t total_tile_tris = 0;
    for (const auto& [key, tris] : tile_tris) {
        int32_t tx = key.first;
        int32_t ty = key.second;
        double origin_x = static_cast<double>(tx) * ts;
        double origin_y = static_cast<double>(ty) * ts;
        std::string chunk_id = "tile_" + std::to_string(tx) + "_" + std::to_string(ty);

        ToolScene tile_scene;
        tile_scene.unit = "meters";
        tile_scene.coord_frame = "enu";
        tile_scene.asset_name = "Road_" + map_id + "_" + chunk_id + "_LOD0";
        tile_scene.materials = MakeWhiteboxMaterials();
        tile_scene.extra_metadata = {
            {"tile_x", tx},
            {"tile_y", ty},
            {"tile_size_m", options.tile_size_m},
            {"tile_origin_enu", {origin_x, origin_y, 0.0}},
        };

        nlohmann::json boundary_verts = nlohmann::json::array();
        std::set<std::tuple<int64_t, int64_t, int64_t>> seen_bverts;

        for (const auto& wt : tris) {
            AddWorldTriangleToScene(tile_scene, wt, {origin_x, origin_y, 0.0});
            for (int k = 0; k < 3; ++k) {
                const auto& p = wt.v[k].pos;
                bool on_x_min = std::abs(p.x - origin_x) < 1e-5;
                bool on_x_max = std::abs(p.x - (origin_x + ts)) < 1e-5;
                bool on_y_min = std::abs(p.y - origin_y) < 1e-5;
                bool on_y_max = std::abs(p.y - (origin_y + ts)) < 1e-5;
                if (on_x_min || on_x_max || on_y_min || on_y_max) {
                    auto q = std::make_tuple(
                        static_cast<int64_t>(std::llround(p.x * 1e5)),
                        static_cast<int64_t>(std::llround(p.y * 1e5)),
                        static_cast<int64_t>(std::llround(p.z * 1e5)));
                    if (seen_bverts.insert(q).second) {
                        boundary_verts.push_back({
                            {"x", p.x}, {"y", p.y}, {"z", p.z},
                            {"edge", on_x_min ? "west" : on_x_max ? "east" : on_y_min ? "south" : "north"},
                            {"road_id", wt.mapping.source_road_id},
                            {"lane_id", wt.mapping.source_lane_id},
                            {"elevation_layer", wt.mapping.elevation_layer},
                        });
                    }
                }
            }
        }

        std::string rel_glb = "runtime/tiles/" + chunk_id + ".glb";
        std::string rel_meta = "runtime/tiles/" + chunk_id + ".meta.json";
        std::string rel_sidecar = "runtime/tiles/" + chunk_id + ".primitive_mappings.json";
        if (!WriteGlb(tile_scene, (out_root / rel_glb).string(), &summary.error)) {
            return summary;
        }
        if (options.export_primitive_mappings_sidecar) {
            if (!WritePrimitiveMappingsSidecar(
                    tile_scene, chunk_id + ".glb", out_root / rel_sidecar, &summary.error)) {
                return summary;
            }
        }

        nlohmann::json tile_meta = {
            {"schema_version", 1},
            {"chunk_id", chunk_id},
            {"tile_x", tx},
            {"tile_y", ty},
            {"tile_size_m", options.tile_size_m},
            {"tile_origin_enu", {origin_x, origin_y, 0.0}},
            {"glb_path", rel_glb},
            {"triangle_count", tris.size()},
            {"boundary_vertices", std::move(boundary_verts)},
        };
        if (options.export_primitive_mappings_sidecar) {
            tile_meta["primitive_mappings_path"] = rel_sidecar;
        }
        {
            std::ofstream mofs(out_root / rel_meta);
            mofs << tile_meta.dump(2) << "\n";
        }

        nlohmann::json tile_entry = {
            {"chunk_id", chunk_id},
            {"tile_x", tx},
            {"tile_y", ty},
            {"glb_path", rel_glb},
            {"meta_path", rel_meta},
            {"triangle_count", tris.size()},
        };
        if (options.export_primitive_mappings_sidecar) {
            tile_entry["primitive_mappings_path"] = rel_sidecar;
        }
        scene_json["tiles"].push_back(std::move(tile_entry));
        total_tile_tris += tris.size();
    }

    // Add facility instances into editor/scene.json
    for (const auto& anc : facility_anchors["anchors"]) {
        scene_json["instances"].push_back({
            {"instance_id", anc["anchor_id"]},
            {"template_id", anc["type"].get<std::string>().empty() ? "generic_facility" : anc["type"]},
            {"source_id", anc["source_id"]},
            {"position_enu", anc["position_enu"]},
            {"heading_rad", anc["heading_rad"]},
            {"visible", true},
        });
    }

    // Write JSON artifacts
    auto write_json = [&](const fs::path& p, const nlohmann::json& j) -> bool {
        std::ofstream ofs(p);
        if (!ofs.is_open()) {
            summary.error = "Unable to write file: " + p.string();
            return false;
        }
        ofs << j.dump(2) << "\n";
        return ofs.good();
    };

    if (!write_json(out_root / "roads" / "road_network.json", road_network)) return summary;
    if (!write_json(out_root / "editor" / "facility_anchors.json", facility_anchors)) return summary;
    if (!write_json(out_root / "editor" / "exclusion_zones.json", exclusion_zones)) return summary;
    if (!write_json(out_root / "editor" / "scene.json", scene_json)) return summary;
    if (!write_json(out_root / "reports" / "ground_truth_cross_sections.json", ground_truth)) return summary;

    // Write editor/generation.yaml
    {
        std::ofstream yofs(out_root / "editor" / "generation.yaml");
        yofs << "schema_version: 1\n"
             << "map_id: " << map_id << "\n"
             << "source_xodr: " << xodr_filename << "\n"
             << "tile_size_m: " << options.tile_size_m << "\n"
             << "map_seed: 42\n"
             << "surface_variant: 0\n"
             << "max_horiz_chord_err_m: " << options.max_horiz_chord_err_m << "\n"
             << "max_elev_err_m: " << options.max_elev_err_m << "\n"
             << "converter_version: 1.0.0\n";
    }

    summary.ok = true;
    summary.road_count = map.roads.size();
    summary.tile_count = tile_tris.size();
    summary.total_triangles = total_tile_tris;
    summary.facility_anchor_count = facility_anchors["anchors"].size();
    summary.exclusion_zone_count =
        exclusion_zones["drivable_zones"].size() +
        exclusion_zones["marking_protection_masks"].size() +
        exclusion_zones["signal_sightlines"].size() +
        exclusion_zones["under_bridge_clearances"].size();
    summary.ground_truth_section_count = ground_truth["sections"].size();
    return summary;
}

}  // namespace gs::tools
