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
constexpr uint32_t kSemGuardrail = 4;
constexpr uint32_t kSemTrafficSign = 6;

// Material IDs matching physical material library & PhotorealMaterialSlot
constexpr uint32_t kMatAsphalt = 1;
constexpr uint32_t kMatMarkingWhite = 2;
constexpr uint32_t kMatMarkingYellow = 3;
constexpr uint32_t kMatCurbConcrete = 4;
constexpr uint32_t kMatSidewalkConcrete = 5;
constexpr uint32_t kMatBridgeDeck = 6;
constexpr uint32_t kMatPropMetal = 18;      // PhotorealMaterialSlot::kMetalDark
constexpr uint32_t kMatPropConcrete = 4;    // Concrete barrier / plinth
constexpr uint32_t kMatPropSignRetro = 22;  // PhotorealMaterialSlot::kSignReflective
constexpr uint32_t kMatPropTlGreen = 19;    // PhotorealMaterialSlot::kEmissiveGreen
constexpr uint32_t kMatPropTlRed = 20;      // PhotorealMaterialSlot::kEmissiveRed
constexpr uint32_t kMatPropTlYellow = 21;   // PhotorealMaterialSlot::kEmissiveYellow
constexpr uint32_t kMatPropLuminaire = 9;   // PhotorealMaterialSlot::kEmissiveHeadlight

constexpr int kMatIdxPropMetal = 10;
constexpr int kMatIdxPropConcrete = 11;
constexpr int kMatIdxPropSignRetro = 12;
constexpr int kMatIdxPropTlRed = 13;
constexpr int kMatIdxPropTlYellow = 14;
constexpr int kMatIdxPropTlGreen = 15;
constexpr int kMatIdxPropLuminaire = 16;

enum class SurfaceDetailKind : uint8_t {
    kNone = 0,
    kPatch = 1,
    kCrack = 2,
    kManhole = 3,
    kDrain = 4,
};

struct SurfaceDetailStats {
    uint32_t patch_count = 0;
    uint32_t crack_count = 0;
    uint32_t manhole_count = 0;
    uint32_t drain_count = 0;
    uint32_t crosswalk_count = 0;
    uint32_t stopline_count = 0;
    uint32_t lane_arrow_count = 0;
    uint32_t prop_3d_count = 0;
    uint32_t junction_apron_count = 0;
};

struct DoubleVertex {
    Vec3d pos{};
    Vec3d normal{0.0, 0.0, 1.0};
    double u = 0.0;
    double v = 0.0;
    double col[4] = {1.0, 1.0, 1.0, 1.0};
};

struct WorldTriangle {
    DoubleVertex v[3];
    // 0=asphalt, 1=sidewalk, 2=curb, 3=white_mark, 4=yellow_mark, 5=bridge,
    // 6=patch, 7=crack, 8=manhole, 9=drain, 10=prop_metal, 11=prop_concrete,
    // 12=prop_sign_retro, 13=tl_red, 14=tl_yellow, 15=tl_green, 16=luminaire
    int material_index = 0;
    ToolPrimitiveMapping mapping{};
    SurfaceDetailKind detail_kind = SurfaceDetailKind::kNone;
    uint32_t detail_instance_id = 0;
};

std::string ToLowerStr(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::vector<ToolMaterial> MakeRoadPbrMaterials() {
    auto make_mat = [](const char* name,
                       float r, float g, float b, float a,
                       float metallic, float roughness,
                       const char* preset, float uv_scale) {
        ToolMaterial m;
        m.name = name;
        m.base_color[0] = r;
        m.base_color[1] = g;
        m.base_color[2] = b;
        m.base_color[3] = a;
        m.metallic = metallic;
        m.roughness = roughness;
        m.pbr_preset = preset;
        m.uv_scale = uv_scale;
        return m;
    };
    return {
        make_mat("mat_asphalt_road",      0.20f, 0.21f, 0.23f, 1.0f, 0.00f, 0.86f, "asphalt_road",      1.0f),
        make_mat("mat_sidewalk_concrete", 0.60f, 0.59f, 0.56f, 1.0f, 0.00f, 0.84f, "sidewalk_concrete", 1.0f),
        make_mat("mat_curb_stone",        0.48f, 0.47f, 0.45f, 1.0f, 0.00f, 0.80f, "curb_stone",        1.0f),
        make_mat("mat_marking_white",     0.93f, 0.93f, 0.90f, 1.0f, 0.00f, 0.54f, "marking_white",     1.0f),
        make_mat("mat_marking_yellow",    0.91f, 0.75f, 0.16f, 1.0f, 0.00f, 0.54f, "marking_yellow",    1.0f),
        make_mat("mat_bridge_deck",       0.28f, 0.30f, 0.35f, 1.0f, 0.00f, 0.82f, "bridge_deck",       1.0f),
        make_mat("mat_asphalt_patch",     0.13f, 0.14f, 0.15f, 1.0f, 0.00f, 0.72f, "asphalt_patch",     1.5f),
        make_mat("mat_crack_tar",         0.06f, 0.06f, 0.07f, 1.0f, 0.00f, 0.38f, "crack_tar",         2.0f),
        make_mat("mat_manhole_iron",      0.22f, 0.21f, 0.20f, 1.0f, 0.75f, 0.48f, "manhole_iron",      1.0f),
        make_mat("mat_storm_drain",       0.26f, 0.27f, 0.28f, 1.0f, 0.70f, 0.52f, "storm_drain_grate", 1.0f),
        make_mat("mat_prop_metal",        0.34f, 0.36f, 0.39f, 1.0f, 0.85f, 0.34f, "prop_metal",        1.0f),
        make_mat("mat_prop_concrete",     0.56f, 0.55f, 0.52f, 1.0f, 0.00f, 0.82f, "prop_concrete",     1.0f),
        make_mat("mat_prop_sign_retro",   0.88f, 0.88f, 0.86f, 1.0f, 0.05f, 0.24f, "sign_retro",        1.0f),
        make_mat("mat_prop_tl_red",       0.95f, 0.14f, 0.10f, 1.0f, 0.00f, 0.20f, "traffic_light_red", 1.0f),
        make_mat("mat_prop_tl_yellow",    0.96f, 0.74f, 0.10f, 1.0f, 0.00f, 0.20f, "traffic_light_yel", 1.0f),
        make_mat("mat_prop_tl_green",     0.12f, 0.88f, 0.32f, 1.0f, 0.00f, 0.20f, "traffic_light_grn", 1.0f),
        make_mat("mat_prop_luminaire",    0.98f, 0.94f, 0.82f, 1.0f, 0.00f, 0.18f, "street_luminaire",  1.0f),
    };
}

uint64_t SplitMix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

double UnitHash(uint64_t a, uint64_t b, uint64_t c = 0ULL) {
    uint64_t h = SplitMix64(a ^ (b * 0x9e3779b97f4a7c15ULL) ^ (c * 0xbf58476d1ce4e5b9ULL));
    return static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
}

double Hash2D(int64_t ix, int64_t iy, uint64_t seed) {
    uint64_t h = seed ^ (static_cast<uint64_t>(ix) * 0x9e3779b97f4a7c15ULL) ^
                 (static_cast<uint64_t>(iy) * 0xbf58476d1ce4e5b9ULL);
    h = SplitMix64(h);
    return static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
}

double ValueNoise2D(double x, double y, uint64_t seed) {
    int64_t ix = static_cast<int64_t>(std::floor(x));
    int64_t iy = static_cast<int64_t>(std::floor(y));
    double fx = x - static_cast<double>(ix);
    double fy = y - static_cast<double>(iy);
    double ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
    double uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0);
    double v00 = Hash2D(ix, iy, seed);
    double v10 = Hash2D(ix + 1, iy, seed);
    double v01 = Hash2D(ix, iy + 1, seed);
    double v11 = Hash2D(ix + 1, iy + 1, seed);
    double a = v00 + (v10 - v00) * ux;
    double b = v01 + (v11 - v01) * ux;
    return a + (b - a) * uy;
}

double Fbm2D(double x, double y, uint64_t seed, int octaves = 3) {
    double sum = 0.0;
    double amp = 0.5;
    double freq = 1.0;
    double norm = 0.0;
    for (int i = 0; i < octaves; ++i) {
        sum += amp * ValueNoise2D(x * freq, y * freq,
                                  seed + static_cast<uint64_t>(i) * 0x517cc1b727220a95ULL);
        norm += amp;
        amp *= 0.5;
        freq *= 2.03;
    }
    return (norm > 0.0) ? (sum / norm) : 0.5;
}

void ComputeDrivingSurfaceColor(int64_t road_id, int32_t lane_id,
                                double s, double t_rel,
                                const Vec3d& world_pos,
                                bool is_outermost_driving,
                                bool on_bridge,
                                double out_col[4]) {
    constexpr uint64_t kSeedAgeLow = 0x243f6a8885a308d3ULL;
    constexpr uint64_t kSeedAgeMid = 0x13198a2e03707344ULL;
    constexpr uint64_t kSeedTire = 0xa4093822299f31d0ULL;
    constexpr uint64_t kSeedPuddle = 0x082efa98ec4e6c89ULL;
    constexpr uint64_t kSeedGrime = 0x452821e638d01377ULL;

    const double road_age_bias = 0.12 * (UnitHash(static_cast<uint64_t>(road_id), 1ULL) - 0.5);
    const double fbm_low = Fbm2D(world_pos.x * 0.025, world_pos.y * 0.025, kSeedAgeLow, 3);
    const double fbm_mid = Fbm2D(world_pos.x * 0.14 + 17.3, world_pos.y * 0.14 - 9.1, kSeedAgeMid, 3);
    const double r_age = std::clamp(0.15 + 0.50 * fbm_low + 0.30 * fbm_mid + road_age_bias, 0.0, 1.0);

    // Twin tire tracks at t_rel = 0.28 and 0.72 + subtle center oil strip at t_rel = 0.50
    const double d_left = (t_rel - 0.28) / 0.105;
    const double d_right = (t_rel - 0.72) / 0.105;
    const double d_oil = (t_rel - 0.50) / 0.095;
    const double left_rut = std::exp(-0.5 * d_left * d_left);
    const double right_rut = std::exp(-0.5 * d_right * d_right);
    const double rut_peak = std::max(left_rut, right_rut);
    const double oil_strip = 0.26 * std::exp(-0.5 * d_oil * d_oil);
    const double lane_y_seed = static_cast<double>(road_id * 13 + lane_id * 7) * 0.37;
    const double long_mod = 0.72 + 0.28 * ValueNoise2D(s * 0.045, lane_y_seed, kSeedTire);
    const double g_tire = std::clamp((0.86 * rut_peak + oil_strip) * long_mod, 0.0, 1.0);

    // Micro-depression + rut pooling + curb-gutter retention
    const double dep_noise = Fbm2D(world_pos.x * 0.09 + 31.7, world_pos.y * 0.09 + 11.3, kSeedPuddle, 3);
    const double gutter_frac = is_outermost_driving ? std::clamp((t_rel - 0.65) / 0.35, 0.0, 1.0) : 0.0;
    const double gutter_bias = 0.42 * gutter_frac * gutter_frac;
    const double b_puddle = std::clamp(0.42 * dep_noise + 0.22 * rut_peak + gutter_bias, 0.0, 1.0);

    // Curb-edge grime, inner-edge dirt, expansion joints, organic grime noise
    const double curb_frac = is_outermost_driving ? std::clamp((t_rel - 0.68) / 0.32, 0.0, 1.0) : 0.0;
    const double inner_frac = std::clamp((0.18 - t_rel) / 0.18, 0.0, 1.0);
    const double joint_period = on_bridge ? 12.0 : 24.0;
    const double j_phase = std::fmod(std::abs(s), joint_period);
    const double j_dist = std::min(j_phase, joint_period - j_phase);
    const double joint_dark = std::exp(-0.5 * (j_dist / 0.35) * (j_dist / 0.35)) * (on_bridge ? 0.45 : 0.16);
    const double grime_noise = Fbm2D(world_pos.x * 0.18 - 5.2, world_pos.y * 0.18 + 23.4, kSeedGrime, 2);
    const double a_grime = std::clamp(
        0.52 * std::pow(curb_frac, 1.7) + 0.16 * inner_frac * inner_frac + joint_dark + 0.22 * grime_noise,
        0.0, 1.0);

    out_col[0] = r_age;
    out_col[1] = g_tire;
    out_col[2] = b_puddle;
    out_col[3] = a_grime;
}

void ComputeSidewalkCurbColor(double s, double t_rel,
                              const Vec3d& world_pos,
                              bool is_curb_riser,
                              double riser_h_frac,
                              double out_col[4]) {
    constexpr uint64_t kSeedConcrete = 0xbe5466cf34e90c6cULL;
    constexpr uint64_t kSeedGrime = 0xc0ac29b7c97c50ddULL;

    const double fbm = Fbm2D(world_pos.x * 0.08 + 3.1, world_pos.y * 0.08 - 7.4, kSeedConcrete, 3);
    const double r_age = std::clamp(0.25 + 0.55 * fbm, 0.0, 1.0);

    double g_wear = 0.08;
    if (!is_curb_riser) {
        const double d_ped = (t_rel - 0.50) / 0.24;
        g_wear = std::clamp(0.32 * std::exp(-0.5 * d_ped * d_ped), 0.0, 1.0);
    }

    const double b_puddle = is_curb_riser
        ? std::clamp(0.50 * (1.0 - riser_h_frac) + 0.20 * fbm, 0.0, 1.0)
        : std::clamp(0.18 + 0.35 * (1.0 - t_rel) * fbm, 0.0, 1.0);

    const double slab_phase = std::fmod(std::abs(s), 2.0);
    const double slab_dist = std::min(slab_phase, 2.0 - slab_phase);
    const double slab_joint = 0.28 * std::exp(-0.5 * (slab_dist / 0.08) * (slab_dist / 0.08));
    const double grime_n = Fbm2D(world_pos.x * 0.20, world_pos.y * 0.20, kSeedGrime, 2);
    const double base_grime = is_curb_riser ? (0.48 * (1.0 - riser_h_frac) + 0.14) : (0.12 + 0.24 * (1.0 - t_rel));
    const double a_grime = std::clamp(base_grime + slab_joint + 0.18 * grime_n, 0.0, 1.0);

    out_col[0] = r_age;
    out_col[1] = g_wear;
    out_col[2] = b_puddle;
    out_col[3] = a_grime;
}

void ComputeMarkingColor(double s, double t,
                         const Vec3d& world_pos,
                         bool is_broken,
                         double out_col[4]) {
    constexpr uint64_t kSeedMarkAge = 0x3f84d5b5b5470917ULL;
    constexpr uint64_t kSeedMarkWear = 0x9216d5d98979fb1bULL;

    const double fbm_age = Fbm2D(world_pos.x * 0.12, world_pos.y * 0.12, kSeedMarkAge, 2);
    const double wear_noise = Fbm2D(s * 0.08 + 5.7, t * 0.45 - 2.3, kSeedMarkWear, 3);
    const double r_age = std::clamp(0.30 + 0.45 * fbm_age, 0.0, 1.0);
    const double g_tire = std::clamp((is_broken ? 0.62 : 0.34) * wear_noise, 0.0, 1.0);
    const double b_puddle = std::clamp(0.12 + 0.22 * fbm_age, 0.0, 1.0);
    const double a_wear = std::clamp(0.12 + (is_broken ? 0.62 : 0.42) * wear_noise, 0.0, 1.0);

    out_col[0] = r_age;
    out_col[1] = g_tire;
    out_col[2] = b_puddle;
    out_col[3] = a_wear;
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
                  int mat_idx, const ToolPrimitiveMapping& mapping,
                  SurfaceDetailKind detail_kind = SurfaceDetailKind::kNone,
                  uint32_t detail_instance_id = 0) {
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
    tri.detail_kind = detail_kind;
    tri.detail_instance_id = detail_instance_id;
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
    for (int c = 0; c < 4; ++c) {
        out.col[c] = a.col[c] + (b.col[c] - a.col[c]) * t;
    }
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

void EmitOrientedTriangle(std::vector<WorldTriangle>& out,
                          const DoubleVertex& a,
                          const DoubleVertex& b,
                          const DoubleVertex& c,
                          int mat_idx,
                          const ToolPrimitiveMapping& mapping) {
    Vec3d ab = b.pos - a.pos;
    Vec3d ac = c.pos - a.pos;
    Vec3d cr{
        ab.y * ac.z - ab.z * ac.y,
        ab.z * ac.x - ab.x * ac.z,
        ab.x * ac.y - ab.y * ac.x,
    };
    double len = cr.Length();
    if (len < 1e-8) return;
    Vec3d fn = cr * (1.0 / len);

    WorldTriangle tri;
    tri.material_index = mat_idx;
    tri.mapping = mapping;
    tri.v[0] = a;
    tri.v[1] = b;
    tri.v[2] = c;
    for (int k = 0; k < 3; ++k) {
        double nl = tri.v[k].normal.Length();
        if (nl < 0.5 || nl > 1.5) {
            tri.v[k].normal = fn;
        }
    }
    out.push_back(tri);
}

void EmitOrientedQuad(std::vector<WorldTriangle>& out,
                      const Vec3d& p00, const Vec3d& p10,
                      const Vec3d& p11, const Vec3d& p01,
                      const Vec3d& n,
                      int mat_idx,
                      const ToolPrimitiveMapping& mapping,
                      double uv_u = 1.0, double uv_v = 1.0) {
    DoubleVertex v00{p00, n, 0.0, 0.0};
    DoubleVertex v10{p10, n, uv_u, 0.0};
    DoubleVertex v11{p11, n, uv_u, uv_v};
    DoubleVertex v01{p01, n, 0.0, uv_v};
    EmitOrientedTriangle(out, v00, v10, v11, mat_idx, mapping);
    EmitOrientedTriangle(out, v00, v11, v01, mat_idx, mapping);
}

// Emits a watertight oriented 3D box subdivided vertically so no triangle exceeds 1.5 m Z-span.
void EmitBox3D(std::vector<WorldTriangle>& out,
               const Vec3d& center,
               const Vec3d& ax, const Vec3d& ay, const Vec3d& az,
               double hx, double hy, double hz,
               int mat_idx,
               const ToolPrimitiveMapping& mapping) {
    const int z_segs = std::max(1, static_cast<int>(std::ceil((2.0 * hz) / 1.5)));
    const double seg_h = (2.0 * hz) / static_cast<double>(z_segs);
    const Vec3d nx_pos = ax;
    const Vec3d nx_neg = ax * -1.0;
    const Vec3d ny_pos = ay;
    const Vec3d ny_neg = ay * -1.0;
    const Vec3d nz_pos = az;
    const Vec3d nz_neg = az * -1.0;

    for (int s = 0; s < z_segs; ++s) {
        const double z0 = -hz + seg_h * static_cast<double>(s);
        const double z1 = z0 + seg_h;
        auto pt = [&](double x, double y, double z) {
            return center + ax * x + ay * y + az * z;
        };
        Vec3d b00 = pt(-hx, -hy, z0), b10 = pt(hx, -hy, z0), b11 = pt(hx, hy, z0), b01 = pt(-hx, hy, z0);
        Vec3d t00 = pt(-hx, -hy, z1), t10 = pt(hx, -hy, z1), t11 = pt(hx, hy, z1), t01 = pt(-hx, hy, z1);

        // 4 side faces (outward CCW winding)
        EmitOrientedQuad(out, b00, b10, t10, t00, ny_neg, mat_idx, mapping, 2.0 * hx, seg_h);
        EmitOrientedQuad(out, b10, b11, t11, t10, nx_pos, mat_idx, mapping, 2.0 * hy, seg_h);
        EmitOrientedQuad(out, b11, b01, t01, t11, ny_pos, mat_idx, mapping, 2.0 * hx, seg_h);
        EmitOrientedQuad(out, b01, b00, t00, t01, nx_neg, mat_idx, mapping, 2.0 * hy, seg_h);
        if (s == 0) {
            EmitOrientedQuad(out, b01, b11, b10, b00, nz_neg, mat_idx, mapping, 2.0 * hx, 2.0 * hy);
        }
        if (s + 1 == z_segs) {
            EmitOrientedQuad(out, t00, t10, t11, t01, nz_pos, mat_idx, mapping, 2.0 * hx, 2.0 * hy);
        }
    }
}

// Emits a vertically segmented tapered cylinder/pole (each segment <= 1.5 m Z-span).
void EmitSegmentedCylinder3D(std::vector<WorldTriangle>& out,
                             const Vec3d& base_pos,
                             double r_bot, double r_top,
                             double height, int sides,
                             int mat_idx,
                             const ToolPrimitiveMapping& mapping) {
    if (height < 1e-3 || sides < 3) return;
    const int z_segs = std::max(1, static_cast<int>(std::ceil(height / 1.5)));
    for (int s = 0; s < z_segs; ++s) {
        const double f0 = static_cast<double>(s) / static_cast<double>(z_segs);
        const double f1 = static_cast<double>(s + 1) / static_cast<double>(z_segs);
        const double z0 = height * f0;
        const double z1 = height * f1;
        const double r0 = r_bot + (r_top - r_bot) * f0;
        const double r1 = r_bot + (r_top - r_bot) * f1;

        for (int k = 0; k < sides; ++k) {
            const double a0 = (2.0 * kPiD * static_cast<double>(k)) / static_cast<double>(sides);
            const double a1 = (2.0 * kPiD * static_cast<double>(k + 1)) / static_cast<double>(sides);
            const double c0 = std::cos(a0), s0 = std::sin(a0);
            const double c1 = std::cos(a1), s1 = std::sin(a1);
            Vec3d n0{c0, s0, 0.0};
            Vec3d n1{c1, s1, 0.0};
            Vec3d p00 = base_pos + Vec3d{r0 * c0, r0 * s0, z0};
            Vec3d p10 = base_pos + Vec3d{r0 * c1, r0 * s1, z0};
            Vec3d p11 = base_pos + Vec3d{r1 * c1, r1 * s1, z1};
            Vec3d p01 = base_pos + Vec3d{r1 * c0, r1 * s0, z1};

            DoubleVertex v00{p00, n0, static_cast<double>(k) / sides, z0};
            DoubleVertex v10{p10, n1, static_cast<double>(k + 1) / sides, z0};
            DoubleVertex v11{p11, n1, static_cast<double>(k + 1) / sides, z1};
            DoubleVertex v01{p01, n0, static_cast<double>(k) / sides, z1};
            EmitOrientedTriangle(out, v00, v10, v11, mat_idx, mapping);
            EmitOrientedTriangle(out, v00, v11, v01, mat_idx, mapping);
        }
    }
    // Top cap
    Vec3d top_c = base_pos + Vec3d{0.0, 0.0, height};
    DoubleVertex vc{top_c, {0.0, 0.0, 1.0}, 0.5, 0.5};
    for (int k = 0; k < sides; ++k) {
        const double a0 = (2.0 * kPiD * static_cast<double>(k)) / static_cast<double>(sides);
        const double a1 = (2.0 * kPiD * static_cast<double>(k + 1)) / static_cast<double>(sides);
        DoubleVertex va{top_c + Vec3d{r_top * std::cos(a0), r_top * std::sin(a0), 0.0}, {0.0, 0.0, 1.0}, 0.5, 0.5};
        DoubleVertex vb{top_c + Vec3d{r_top * std::cos(a1), r_top * std::sin(a1), 0.0}, {0.0, 0.0, 1.0}, 0.5, 0.5};
        EmitOrientedTriangle(out, vc, va, vb, mat_idx, mapping);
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
    const std::string mtype = ToLowerStr(mark.type);
    const double half_w = std::max(0.04, 0.5 * mark.width);
    const bool is_yellow = (ToLowerStr(mark.color) == "yellow");
    const int mat_idx = is_yellow ? 4 : 3;
    const uint32_t mat_id = is_yellow ? kMatMarkingYellow : kMatMarkingWhite;

    struct SubLineSpec {
        double t_shift = 0.0;
        bool broken = false;
    };
    std::vector<SubLineSpec> sublines;
    const double dbl_offset = std::max(0.08, half_w + 0.05);
    if (mtype == "solid solid" || mtype == "solid_solid") {
        sublines.push_back({+dbl_offset, false});
        sublines.push_back({-dbl_offset, false});
    } else if (mtype == "broken broken" || mtype == "broken_broken") {
        sublines.push_back({+dbl_offset, true});
        sublines.push_back({-dbl_offset, true});
    } else if (mtype == "broken solid" || mtype == "broken_solid") {
        sublines.push_back({+dbl_offset, true});
        sublines.push_back({-dbl_offset, false});
    } else if (mtype == "solid broken" || mtype == "solid_broken") {
        sublines.push_back({+dbl_offset, false});
        sublines.push_back({-dbl_offset, true});
    } else {
        sublines.push_back({0.0, (mtype == "broken")});
    }

    auto emit_dash = [&](double a, double b, double t_shift, bool is_broken, int sub_idx) {
        double frac0 = (s1 > s0) ? (a - s0) / (s1 - s0) : 0.0;
        double frac1 = (s1 > s0) ? (b - s0) / (s1 - s0) : 1.0;
        double ta = t0 + (t1 - t0) * frac0 + t_shift;
        double tb = t0 + (t1 - t0) * frac1 + t_shift;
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
        ComputeMarkingColor(a, ta + half_w, p0l, is_broken, v0l.col);
        ComputeMarkingColor(a, ta - half_w, p0r, is_broken, v0r.col);
        ComputeMarkingColor(b, tb + half_w, p1l, is_broken, v1l.col);
        ComputeMarkingColor(b, tb - half_w, p1r, is_broken, v1r.col);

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
        std::string mask_id = "mark_r" + std::to_string(road.id) + "_l" + std::to_string(lane_id) +
                              "_s" + std::to_string(static_cast<int>(a * 100.0));
        if (sublines.size() > 1) {
            mask_id += "_d" + std::to_string(sub_idx);
        }
        protection_masks.push_back({
            {"mask_id", mask_id},
            {"kind", "road_marking"},
            {"mark_type", mark.type},
            {"road_id", road.id},
            {"lane_id", lane_id},
            {"elevation_layer", elev_layer},
            {"bbox_xy", {minx, miny, maxx, maxy}},
        });
    };

    for (size_t si = 0; si < sublines.size(); ++si) {
        const auto& sl = sublines[si];
        if (sl.broken) {
            constexpr double kPeriod = 9.0;
            constexpr double kDash = 3.0;
            double k0 = std::floor(s0 / kPeriod);
            double k1 = std::floor(s1 / kPeriod);
            for (double k = k0; k <= k1; k += 1.0) {
                double ds_a = std::max(s0, k * kPeriod);
                double ds_b = std::min(s1, k * kPeriod + kDash);
                if (ds_b - ds_a > 0.05) {
                    emit_dash(ds_a, ds_b, sl.t_shift, true, static_cast<int>(si));
                }
            }
        } else {
            emit_dash(s0, s1, sl.t_shift, false, static_cast<int>(si));
        }
    }
}

void EmitStopLineGeometry(std::vector<WorldTriangle>& tris,
                          const XodrRoad& road,
                          double s_center, double t_center,
                          double length_s, double width_t,
                          int32_t elev_layer,
                          uint32_t part_id,
                          SurfaceDetailStats& stats) {
    const double hl = std::max(0.15, 0.5 * length_s);
    const double hw = std::max(0.5, 0.5 * width_t - 0.12);
    const double s0 = std::clamp(s_center - hl, 0.02, road.length - 0.02);
    const double s1 = std::clamp(s_center + hl, 0.02, road.length - 0.02);
    if (s1 - s0 < 0.05) return;

    constexpr double kLift = 0.0025;
    Vec3d p0r = EvaluateRoadPoint(road, s0, t_center - hw, kLift);
    Vec3d p0l = EvaluateRoadPoint(road, s0, t_center + hw, kLift);
    Vec3d p1r = EvaluateRoadPoint(road, s1, t_center - hw, kLift);
    Vec3d p1l = EvaluateRoadPoint(road, s1, t_center + hw, kLift);
    Vec3d n = EvaluateSurfaceNormal(road, s_center, t_center);

    DoubleVertex v0r{p0r, n, 0.0, 0.0};
    DoubleVertex v0l{p0l, n, 0.0, 1.0};
    DoubleVertex v1r{p1r, n, 1.0, 0.0};
    DoubleVertex v1l{p1l, n, 1.0, 1.0};
    ComputeMarkingColor(s0, t_center - hw, p0r, false, v0r.col);
    ComputeMarkingColor(s0, t_center + hw, p0l, false, v0l.col);
    ComputeMarkingColor(s1, t_center - hw, p1r, false, v1r.col);
    ComputeMarkingColor(s1, t_center + hw, p1l, false, v1l.col);

    ToolPrimitiveMapping pm;
    pm.part_id = part_id;
    pm.material_id = kMatMarkingWhite;
    pm.semantic_class_id = kSemLaneMarking;
    pm.source_road_id = road.id;
    pm.source_lane_id = 0;
    pm.elevation_layer = elev_layer;

    EmitTriangle(tris, v0r, v1r, v1l, 3, pm);
    EmitTriangle(tris, v0r, v1l, v0l, 3, pm);
    stats.stopline_count++;
}

void EmitCrosswalkGeometry(std::vector<WorldTriangle>& tris,
                           const XodrRoad& road,
                           double s_center,
                           double t_min, double t_max,
                           double bar_len_s,
                           int32_t elev_layer,
                           uint32_t part_id,
                           nlohmann::json& protection_masks,
                           SurfaceDetailStats& stats) {
    if (t_max <= t_min + 0.6) return;
    const double hl = std::max(0.5, 0.5 * bar_len_s);
    const double s0 = std::clamp(s_center - hl, 0.05, road.length - 0.05);
    const double s1 = std::clamp(s_center + hl, 0.05, road.length - 0.05);
    if (s1 - s0 < 0.4) return;

    constexpr double kBarW = 0.45;
    constexpr double kGapW = 0.45;
    constexpr double kPitch = kBarW + kGapW;
    constexpr double kLift = 0.0025;

    ToolPrimitiveMapping pm;
    pm.part_id = part_id;
    pm.material_id = kMatMarkingWhite;
    pm.semantic_class_id = kSemLaneMarking;
    pm.source_road_id = road.id;
    pm.source_lane_id = 0;
    pm.elevation_layer = elev_layer;

    double minx = 1e30, maxx = -1e30, miny = 1e30, maxy = -1e30;
    bool emitted = false;
    for (double t = t_min + 0.25; t + kBarW <= t_max - 0.15; t += kPitch) {
        Vec3d p0r = EvaluateRoadPoint(road, s0, t, kLift);
        Vec3d p0l = EvaluateRoadPoint(road, s0, t + kBarW, kLift);
        Vec3d p1r = EvaluateRoadPoint(road, s1, t, kLift);
        Vec3d p1l = EvaluateRoadPoint(road, s1, t + kBarW, kLift);
        Vec3d n = EvaluateSurfaceNormal(road, s_center, t + 0.5 * kBarW);

        DoubleVertex v0r{p0r, n, 0.0, 0.0};
        DoubleVertex v0l{p0l, n, 0.0, 1.0};
        DoubleVertex v1r{p1r, n, 1.0, 0.0};
        DoubleVertex v1l{p1l, n, 1.0, 1.0};
        ComputeMarkingColor(s0, t, p0r, false, v0r.col);
        ComputeMarkingColor(s0, t + kBarW, p0l, false, v0l.col);
        ComputeMarkingColor(s1, t, p1r, false, v1r.col);
        ComputeMarkingColor(s1, t + kBarW, p1l, false, v1l.col);

        EmitTriangle(tris, v0r, v1r, v1l, 3, pm);
        EmitTriangle(tris, v0r, v1l, v0l, 3, pm);

        for (const auto& pt : {p0r, p0l, p1r, p1l}) {
            minx = std::min(minx, pt.x); maxx = std::max(maxx, pt.x);
            miny = std::min(miny, pt.y); maxy = std::max(maxy, pt.y);
        }
        emitted = true;
    }

    if (emitted) {
        stats.crosswalk_count++;
        protection_masks.push_back({
            {"mask_id", "crosswalk_r" + std::to_string(road.id) + "_s" +
                        std::to_string(static_cast<int>(s_center * 100.0))},
            {"kind", "crosswalk"},
            {"road_id", road.id},
            {"s", s_center},
            {"elevation_layer", elev_layer},
            {"bbox_xy", {minx, miny, maxx, maxy}},
        });
    }
}

// Emits a crisp painted lane directional arrow (straight, left, or right) on the road surface.
void EmitLaneArrowGeometry(std::vector<WorldTriangle>& tris,
                           const XodrRoad& road,
                           double s_center, double t_center,
                           double dir_sign,  // +1.0 along +s, -1.0 along -s
                           const std::string& arrow_kind,  // "straight", "left", "right"
                           int32_t lane_id,
                           int32_t elev_layer,
                           uint32_t part_id,
                           nlohmann::json& protection_masks,
                           SurfaceDetailStats& stats) {
    if (s_center < 3.0 || s_center > road.length - 3.0) return;
    constexpr double kLift = 0.0025;
    Vec3d n = EvaluateSurfaceNormal(road, s_center, t_center);

    ToolPrimitiveMapping pm;
    pm.part_id = part_id;
    pm.material_id = kMatMarkingWhite;
    pm.semantic_class_id = kSemLaneMarking;
    pm.source_road_id = road.id;
    pm.source_lane_id = lane_id;
    pm.elevation_layer = elev_layer;

    double minx = 1e30, maxx = -1e30, miny = 1e30, maxy = -1e30;
    auto mk = [&](double ds, double dt) -> DoubleVertex {
        double s = std::clamp(s_center + dir_sign * ds, 0.05, road.length - 0.05);
        double t = t_center + dir_sign * dt;
        Vec3d p = EvaluateRoadPoint(road, s, t, kLift);
        minx = std::min(minx, p.x); maxx = std::max(maxx, p.x);
        miny = std::min(miny, p.y); maxy = std::max(maxy, p.y);
        DoubleVertex dv{p, n, (ds + 2.5) / 5.0, (dt + 0.8) / 1.6};
        ComputeMarkingColor(s, t, p, false, dv.col);
        return dv;
    };

    // Main shaft: ds in [-2.0, +0.9], dt in [-0.14, +0.14]
    DoubleVertex sh0 = mk(-2.0, -0.14);
    DoubleVertex sh1 = mk(0.9, -0.14);
    DoubleVertex sh2 = mk(0.9, 0.14);
    DoubleVertex sh3 = mk(-2.0, 0.14);
    EmitTriangle(tris, sh0, sh1, sh2, 3, pm);
    EmitTriangle(tris, sh0, sh2, sh3, 3, pm);

    // Straight arrowhead: ds in [0.9, 2.3], dt in [-0.48, +0.48]
    DoubleVertex ah0 = mk(0.9, -0.48);
    DoubleVertex ah1 = mk(2.3, 0.0);
    DoubleVertex ah2 = mk(0.9, 0.48);
    EmitTriangle(tris, ah0, ah1, ah2, 3, pm);

    // Optional left/right turn branch
    if (arrow_kind == "left" || arrow_kind == "right") {
        const double side = (arrow_kind == "left") ? 1.0 : -1.0;
        DoubleVertex b0 = mk(-0.2, 0.0);
        DoubleVertex b1 = mk(0.3, 0.0);
        DoubleVertex b2 = mk(0.5, side * 0.72);
        DoubleVertex b3 = mk(0.0, side * 0.72);
        EmitTriangle(tris, b0, b1, b2, 3, pm);
        EmitTriangle(tris, b0, b2, b3, 3, pm);

        DoubleVertex th0 = mk(-0.25, side * 0.70);
        DoubleVertex th1 = mk(0.75, side * 0.70);
        DoubleVertex th2 = mk(0.25, side * 1.18);
        EmitTriangle(tris, th0, th1, th2, 3, pm);
    }

    stats.lane_arrow_count++;
    protection_masks.push_back({
        {"mask_id", "arrow_r" + std::to_string(road.id) + "_l" + std::to_string(lane_id) +
                    "_s" + std::to_string(static_cast<int>(s_center * 100.0))},
        {"kind", "lane_arrow"},
        {"arrow_kind", arrow_kind},
        {"road_id", road.id},
        {"lane_id", lane_id},
        {"elevation_layer", elev_layer},
        {"bbox_xy", {minx, miny, maxx, maxy}},
    });
}

// Emits procedural 3D streetlight: concrete plinth + segmented pole + overhang arm + luminaire.
void EmitStreetlightProp(std::vector<WorldTriangle>& tris,
                         const XodrRoad& road,
                         const XodrRoadObject& obj,
                         int32_t elev_layer,
                         uint32_t part_id,
                         SurfaceDetailStats& stats) {
    const double pole_h = std::clamp(obj.height > 0.5 ? obj.height : 6.0, 3.0, 12.0);
    Vec3d base = EvaluateRoadPoint(road, obj.s, obj.t, obj.z_offset);
    RefPose rp = EvaluateRefPose(road, obj.s);
    const double ch = std::cos(rp.hdg), sh = std::sin(rp.hdg);
    const Vec3d fwd{ch, sh, 0.0};
    // Direction pointing from roadside pole inward toward road centerline (t -> 0)
    const double inward_sign = (obj.t >= 0.0) ? -1.0 : 1.0;
    const Vec3d inward{-sh * inward_sign, ch * inward_sign, 0.0};
    const Vec3d up{0.0, 0.0, 1.0};

    ToolPrimitiveMapping pm_metal;
    pm_metal.part_id = part_id;
    pm_metal.material_id = kMatPropMetal;
    pm_metal.semantic_class_id = kSemTrafficSign;
    pm_metal.source_road_id = road.id;
    pm_metal.source_lane_id = 0;
    pm_metal.elevation_layer = elev_layer;

    ToolPrimitiveMapping pm_conc = pm_metal;
    pm_conc.material_id = kMatPropConcrete;

    ToolPrimitiveMapping pm_lum = pm_metal;
    pm_lum.material_id = kMatPropLuminaire;

    // 1. Concrete pedestal base
    EmitBox3D(tris, base + Vec3d{0.0, 0.0, 0.18}, fwd, inward, up, 0.22, 0.22, 0.18,
              kMatIdxPropConcrete, pm_conc);
    // 2. Segmented tapered steel pole
    EmitSegmentedCylinder3D(tris, base + Vec3d{0.0, 0.0, 0.36}, 0.11, 0.065, pole_h - 0.36, 6,
                            kMatIdxPropMetal, pm_metal);
    // 3. Cantilever mast arm reaching 1.7 m toward road
    const double arm_len = 1.7;
    Vec3d arm_center = base + inward * (0.5 * arm_len) + Vec3d{0.0, 0.0, pole_h - 0.12};
    EmitBox3D(tris, arm_center, fwd, inward, up, 0.045, 0.5 * arm_len, 0.045,
              kMatIdxPropMetal, pm_metal);
    // 4. Luminaire housing + bottom emissive lamp lens
    Vec3d head_c = base + inward * (arm_len + 0.18) + Vec3d{0.0, 0.0, pole_h - 0.14};
    EmitBox3D(tris, head_c, fwd, inward, up, 0.18, 0.32, 0.06, kMatIdxPropMetal, pm_metal);
    EmitBox3D(tris, head_c + Vec3d{0.0, 0.0, -0.065}, fwd, inward, up, 0.14, 0.26, 0.015,
              kMatIdxPropLuminaire, pm_lum);
    stats.prop_3d_count++;
}

// Emits procedural 3D guardrail (W-beam + posts) or concrete jersey barrier along the road.
void EmitGuardrailOrBarrierProp(std::vector<WorldTriangle>& tris,
                                const XodrRoad& road,
                                double s_start, double s_end,
                                double t_offset, double z_offset,
                                bool is_jersey_concrete,
                                int32_t elev_layer,
                                uint32_t part_id,
                                SurfaceDetailStats& stats) {
    s_start = std::clamp(s_start, 0.05, road.length - 0.05);
    s_end = std::clamp(s_end, 0.05, road.length - 0.05);
    if (s_end - s_start < 0.5) return;

    ToolPrimitiveMapping pm;
    pm.part_id = part_id;
    pm.material_id = is_jersey_concrete ? kMatPropConcrete : kMatPropMetal;
    pm.semantic_class_id = kSemGuardrail;
    pm.source_road_id = road.id;
    pm.source_lane_id = 0;
    pm.elevation_layer = elev_layer;

    const int n_bays = std::max(1, static_cast<int>(std::ceil((s_end - s_start) / 3.0)));
    const double ds = (s_end - s_start) / static_cast<double>(n_bays);

    for (int i = 0; i < n_bays; ++i) {
        const double sa = s_start + ds * static_cast<double>(i);
        const double sb = s_start + ds * static_cast<double>(i + 1);
        const double sm = 0.5 * (sa + sb);
        RefPose rp = EvaluateRefPose(road, sm);
        const Vec3d ax{std::cos(rp.hdg), std::sin(rp.hdg), 0.0};
        const Vec3d ay{-std::sin(rp.hdg), std::cos(rp.hdg), 0.0};
        const Vec3d az{0.0, 0.0, 1.0};
        Vec3d p_mid = EvaluateRoadPoint(road, sm, t_offset, z_offset);

        if (is_jersey_concrete) {
            // Stepped concrete jersey barrier (base plinth + narrower upper parapet)
            EmitBox3D(tris, p_mid + Vec3d{0.0, 0.0, 0.18}, ax, ay, az, 0.5 * ds, 0.28, 0.18,
                      kMatIdxPropConcrete, pm);
            EmitBox3D(tris, p_mid + Vec3d{0.0, 0.0, 0.60}, ax, ay, az, 0.5 * ds, 0.13, 0.24,
                      kMatIdxPropConcrete, pm);
        } else {
            // W-beam steel guardrail horizontal beam + end support post
            EmitBox3D(tris, p_mid + Vec3d{0.0, 0.0, 0.68}, ax, ay, az, 0.5 * ds, 0.09, 0.15,
                      kMatIdxPropMetal, pm);
            Vec3d p_post = EvaluateRoadPoint(road, sa, t_offset, z_offset);
            EmitBox3D(tris, p_post + Vec3d{0.0, 0.0, 0.42}, ax, ay, az, 0.06, 0.06, 0.42,
                      kMatIdxPropMetal, pm);
        }
    }
    if (!is_jersey_concrete) {
        RefPose rp = EvaluateRefPose(road, s_end);
        Vec3d p_end = EvaluateRoadPoint(road, s_end, t_offset, z_offset);
        EmitBox3D(tris, p_end + Vec3d{0.0, 0.0, 0.42},
                  {std::cos(rp.hdg), std::sin(rp.hdg), 0.0},
                  {-std::sin(rp.hdg), std::cos(rp.hdg), 0.0},
                  {0.0, 0.0, 1.0}, 0.06, 0.06, 0.42, kMatIdxPropMetal, pm);
    }
    stats.prop_3d_count++;
}

// Emits procedural 3D traffic light gantry/pole + cantilevered arm + 3-lens signal head.
void EmitTrafficLightProp(std::vector<WorldTriangle>& tris,
                          const XodrRoad& road,
                          const XodrSignal& sig,
                          int32_t elev_layer,
                          uint32_t part_id,
                          SurfaceDetailStats& stats) {
    Vec3d ground_base = EvaluateRoadPoint(road, sig.s, sig.t, 0.0);
    RefPose rp = EvaluateRefPose(road, sig.s);
    const double ch = std::cos(rp.hdg), sh = std::sin(rp.hdg);
    // Signal faces approaching traffic: orientation="+" means drivers traveling in +s see it (face points -s)
    const double face_sign = (sig.orientation == "-") ? 1.0 : -1.0;
    const Vec3d face_dir{ch * face_sign, sh * face_sign, 0.0};
    const double inward_sign = (sig.t >= 0.0) ? -1.0 : 1.0;
    const Vec3d inward{-sh * inward_sign, ch * inward_sign, 0.0};
    const Vec3d up{0.0, 0.0, 1.0};
    const Vec3d right{inward.y * up.z - inward.z * up.y,
                      inward.z * up.x - inward.x * up.z,
                      inward.x * up.y - inward.y * up.x};

    const double head_z = std::clamp(sig.z_offset > 1.5 ? sig.z_offset : 4.5, 3.0, 7.5);
    const double pole_h = head_z + 0.75;

    ToolPrimitiveMapping pm_metal;
    pm_metal.part_id = part_id;
    pm_metal.material_id = kMatPropMetal;
    pm_metal.semantic_class_id = kSemTrafficSign;
    pm_metal.source_road_id = road.id;
    pm_metal.source_lane_id = 0;
    pm_metal.elevation_layer = elev_layer;

    ToolPrimitiveMapping pm_conc = pm_metal;
    pm_conc.material_id = kMatPropConcrete;

    // 1. Concrete foundation plinth
    EmitBox3D(tris, ground_base + Vec3d{0.0, 0.0, 0.20}, right, inward, up, 0.26, 0.26, 0.20,
              kMatIdxPropConcrete, pm_conc);
    // 2. Vertical segmented gantry mast
    EmitSegmentedCylinder3D(tris, ground_base + Vec3d{0.0, 0.0, 0.40}, 0.14, 0.095, pole_h - 0.40, 6,
                            kMatIdxPropMetal, pm_metal);
    // 3. Horizontal cantilever arm reaching over approaching lane
    const double arm_len = 2.6;
    Vec3d arm_c = ground_base + inward * (0.5 * arm_len) + Vec3d{0.0, 0.0, pole_h - 0.18};
    EmitBox3D(tris, arm_c, right, inward, up, 0.06, 0.5 * arm_len, 0.06, kMatIdxPropMetal, pm_metal);

    // 4. 3-lens signal head housing + Red / Yellow / Green lens faces
    Vec3d head_c = ground_base + inward * (arm_len - 0.35) + Vec3d{0.0, 0.0, head_z};
    EmitBox3D(tris, head_c, face_dir, inward, up, 0.16, 0.19, 0.52, kMatIdxPropMetal, pm_metal);

    struct LensSpec {
        double dz;
        int mat_idx;
        uint32_t mat_id;
    };
    const LensSpec lenses[3] = {
        {+0.31, kMatIdxPropTlRed, kMatPropTlRed},
        { 0.00, kMatIdxPropTlYellow, kMatPropTlYellow},
        {-0.31, kMatIdxPropTlGreen, kMatPropTlGreen},
    };
    for (const auto& ln : lenses) {
        ToolPrimitiveMapping pm_lens = pm_metal;
        pm_lens.material_id = ln.mat_id;
        Vec3d lc = head_c + face_dir * 0.175 + Vec3d{0.0, 0.0, ln.dz};
        EmitBox3D(tris, lc, face_dir, inward, up, 0.02, 0.11, 0.11, ln.mat_idx, pm_lens);
    }
    stats.prop_3d_count++;
}

// Emits procedural 3D signpost + retroreflective sign board.
void EmitSignpostProp(std::vector<WorldTriangle>& tris,
                      const XodrRoad& road,
                      double s, double t, double z_base,
                      const std::string& orientation,
                      int32_t elev_layer,
                      uint32_t part_id,
                      SurfaceDetailStats& stats) {
    Vec3d base = EvaluateRoadPoint(road, s, t, z_base);
    RefPose rp = EvaluateRefPose(road, s);
    const double ch = std::cos(rp.hdg), sh = std::sin(rp.hdg);
    const double face_sign = (orientation == "-") ? 1.0 : -1.0;
    const Vec3d face_dir{ch * face_sign, sh * face_sign, 0.0};
    const Vec3d side_dir{-sh * face_sign, ch * face_sign, 0.0};
    const Vec3d up{0.0, 0.0, 1.0};

    ToolPrimitiveMapping pm_metal;
    pm_metal.part_id = part_id;
    pm_metal.material_id = kMatPropMetal;
    pm_metal.semantic_class_id = kSemTrafficSign;
    pm_metal.source_road_id = road.id;
    pm_metal.source_lane_id = 0;
    pm_metal.elevation_layer = elev_layer;

    ToolPrimitiveMapping pm_sign = pm_metal;
    pm_sign.material_id = kMatPropSignRetro;

    EmitSegmentedCylinder3D(tris, base, 0.05, 0.045, 2.2, 6, kMatIdxPropMetal, pm_metal);
    Vec3d board_c = base + Vec3d{0.0, 0.0, 2.35};
    EmitBox3D(tris, board_c, face_dir, side_dir, up, 0.02, 0.38, 0.38, kMatIdxPropMetal, pm_metal);
    EmitBox3D(tris, board_c + face_dir * 0.025, face_dir, side_dir, up, 0.01, 0.36, 0.36,
              kMatIdxPropSignRetro, pm_sign);
    stats.prop_3d_count++;
}

// Emits clean stitched convex-hull junction apron patches under multi-road junctions
// to eliminate open corner gaps and create continuous intersection pavement without Z-fighting.
void EmitJunctionApronPatches(std::vector<WorldTriangle>& tris,
                              const XodrMap& map,
                              uint32_t& next_part_id,
                              SurfaceDetailStats& stats) {
    for (const auto& junc : map.junctions) {
        std::vector<Vec3d> corners;
        for (const auto& r : map.roads) {
            if (r.junction_id != junc.id) continue;
            for (double s : {0.0, r.length}) {
                EvaluatedCrossSection cs = EvaluateCrossSection(r, s);
                for (const auto& l : cs.lanes) {
                    if (l.width < 0.05) continue;
                    corners.push_back(l.p_inner);
                    corners.push_back(l.p_outer);
                }
            }
        }
        if (corners.size() < 4) continue;

        // Deduplicate XY points and compute 2D convex hull (Andrew's monotone chain).
        std::sort(corners.begin(), corners.end(), [](const Vec3d& a, const Vec3d& b) {
            if (std::abs(a.x - b.x) > 1e-4) return a.x < b.x;
            return a.y < b.y;
        });
        std::vector<Vec3d> pts;
        for (const auto& p : corners) {
            if (pts.empty() || std::hypot(p.x - pts.back().x, p.y - pts.back().y) > 1e-3) {
                pts.push_back(p);
            }
        }
        if (pts.size() < 3) continue;

        auto cross2d = [](const Vec3d& o, const Vec3d& a, const Vec3d& b) {
            return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
        };
        std::vector<Vec3d> hull;
        for (const auto& p : pts) {
            while (hull.size() >= 2 && cross2d(hull[hull.size() - 2], hull.back(), p) <= 1e-6) {
                hull.pop_back();
            }
            hull.push_back(p);
        }
        const size_t lower_sz = hull.size() + 1;
        for (size_t i = pts.size(); i-- > 0;) {
            const auto& p = pts[i];
            while (hull.size() >= lower_sz && cross2d(hull[hull.size() - 2], hull.back(), p) <= 1e-6) {
                hull.pop_back();
            }
            hull.push_back(p);
        }
        if (hull.size() > 1) hull.pop_back();
        if (hull.size() < 3) continue;

        Vec3d centroid{0.0, 0.0, 0.0};
        for (const auto& p : hull) centroid = centroid + p;
        centroid = centroid * (1.0 / static_cast<double>(hull.size()));

        // Seat apron patch cleanly 1.5 mm below connecting road surfaces to prevent Z-fighting.
        constexpr double kApronSinkM = 0.0015;
        DoubleVertex vc{centroid - Vec3d{0.0, 0.0, kApronSinkM}, {0.0, 0.0, 1.0},
                        centroid.x / 4.0, centroid.y / 4.0};
        ComputeDrivingSurfaceColor(junc.id + 9000, 0, 0.0, 0.5, vc.pos, false, false, vc.col);

        ToolPrimitiveMapping pm;
        pm.part_id = next_part_id++;
        pm.material_id = kMatAsphalt;
        pm.semantic_class_id = kSemRoad;
        // Distinct negative road_id so validator per-road lane checks never mix apron triangles with lane strips
        pm.source_road_id = -(junc.id + 1000);
        pm.source_lane_id = 0;
        pm.elevation_layer = 0;

        for (size_t i = 0; i < hull.size(); ++i) {
            const Vec3d& a = hull[i];
            const Vec3d& b = hull[(i + 1) % hull.size()];
            DoubleVertex va{a - Vec3d{0.0, 0.0, kApronSinkM}, {0.0, 0.0, 1.0}, a.x / 4.0, a.y / 4.0};
            DoubleVertex vb{b - Vec3d{0.0, 0.0, kApronSinkM}, {0.0, 0.0, 1.0}, b.x / 4.0, b.y / 4.0};
            ComputeDrivingSurfaceColor(junc.id + 9000, 0, 0.0, 0.5, va.pos, false, false, va.col);
            ComputeDrivingSurfaceColor(junc.id + 9000, 0, 0.0, 0.5, vb.pos, false, false, vb.col);
            EmitTriangle(tris, vc, va, vb, 0, pm);
        }
        stats.junction_apron_count++;
    }
}

void EmitRoadSurfaceDetails(std::vector<WorldTriangle>& tris,
                            const XodrRoad& road,
                            double sec_start, double sec_end,
                            const std::vector<double>& samples,
                            const std::vector<int32_t>& strip_elev_layers,
                            uint32_t& next_part_id,
                            uint32_t& next_detail_id,
                            SurfaceDetailStats& stats) {
    constexpr double kDetailZOffset = 0.003;  // +3 mm lift: avoids z-fighting, stays < 5 mm tolerance
    const double sec_len = sec_end - sec_start;
    if (sec_len < 14.0) return;

    // Verify all underlying road strips overlapping [s_lo, s_hi] (with safety margin)
    // share the exact same elevation_layer as the road mesh, so no detail overlay can
    // straddle a bridge/layer transition and create a false overpass_clearance defect.
    auto resolve_uniform_elev_layer = [&](double s_lo, double s_hi, int32_t* out_layer) -> bool {
        if (samples.size() < 2 || strip_elev_layers.size() + 1 != samples.size()) return false;
        const double q_lo = s_lo - 0.5;
        const double q_hi = s_hi + 0.5;
        bool found = false;
        int32_t layer = 0;
        for (size_t k = 0; k + 1 < samples.size(); ++k) {
            if (samples[k + 1] < q_lo || samples[k] > q_hi) continue;
            if (!found) {
                layer = strip_elev_layers[k];
                found = true;
            } else if (strip_elev_layers[k] != layer) {
                return false;  // Straddles an elevation layer transition; skip detail here
            }
        }
        if (!found) return false;
        if (out_layer) *out_layer = layer;
        return true;
    };

    const double s_probe = 0.5 * (sec_start + sec_end);
    EvaluatedCrossSection cs_probe = EvaluateCrossSection(road, s_probe);
    std::vector<int32_t> driving_lanes;
    int32_t outer_left_driving = 0;
    int32_t outer_right_driving = 0;
    for (const auto& l : cs_probe.lanes) {
        if (l.type != "driving" || l.width < 1.8) continue;
        driving_lanes.push_back(l.lane_id);
        if (l.lane_id > 0 && l.lane_id > outer_left_driving) outer_left_driving = l.lane_id;
        if (l.lane_id < 0 && l.lane_id < outer_right_driving) outer_right_driving = l.lane_id;
    }
    if (driving_lanes.empty()) return;

    auto find_lane_at = [&](double s, int32_t lane_id, EvaluatedLaneSlice* out_lane,
                            bool* out_on_bridge) -> bool {
        double s_clamped = std::clamp(s, sec_start + 1e-4, sec_end - 1e-4);
        EvaluatedCrossSection cs = EvaluateCrossSection(road, s_clamped);
        bool br = IsRoadPointOnBridge(road, s_clamped) || (cs.ref_pose.z > 3.0);
        if (out_on_bridge) *out_on_bridge = br;
        for (const auto& l : cs.lanes) {
            if (l.lane_id == lane_id && l.type == "driving" && l.width >= 1.8) {
                *out_lane = l;
                return true;
            }
        }
        return false;
    };

    auto make_detail_vert = [&](double s, double t, double h, double u, double v,
                                const double col[4]) -> DoubleVertex {
        DoubleVertex dv;
        dv.pos = EvaluateRoadPoint(road, s, t, h + kDetailZOffset);
        dv.normal = EvaluateSurfaceNormal(road, s, t);
        dv.u = u;
        dv.v = v;
        for (int c = 0; c < 4; ++c) dv.col[c] = col[c];
        return dv;
    };

    const uint64_t rkey = static_cast<uint64_t>(road.id) + 10007ULL;

    for (int32_t lid : driving_lanes) {
        const uint64_t lkey = static_cast<uint64_t>(static_cast<int64_t>(lid) + 64);
        const bool is_outer = (lid == outer_left_driving || lid == outer_right_driving);

        // 1. Deterministic asphalt repair patches (every ~35-55 m)
        {
            uint32_t patch_part_id = next_part_id++;
            double s = sec_start + 12.0 + 18.0 * UnitHash(rkey, lkey, 101ULL);
            uint64_t idx = 0;
            while (s + 4.5 < sec_end - 4.0) {
                const double patch_len = 2.2 + 2.0 * UnitHash(rkey, lkey, 1000ULL + idx * 7ULL);
                const double t_center_rel = 0.36 + 0.28 * UnitHash(rkey, lkey, 1001ULL + idx * 7ULL);
                const double half_w_rel = 0.16 + 0.09 * UnitHash(rkey, lkey, 1002ULL + idx * 7ULL);
                const double taper0 = (UnitHash(rkey, lkey, 1003ULL + idx * 7ULL) - 0.5) * 0.05;
                const double taper1 = (UnitHash(rkey, lkey, 1004ULL + idx * 7ULL) - 0.5) * 0.05;

                const double s_pts[3] = {s, s + 0.5 * patch_len, s + patch_len};
                const double w_scale[3] = {
                    std::clamp(half_w_rel + taper0, 0.12, 0.28),
                    half_w_rel,
                    std::clamp(half_w_rel + taper1, 0.12, 0.28),
                };

                DoubleVertex v_a[3], v_b[3];
                int32_t elev_layer = 0;
                bool valid = resolve_uniform_elev_layer(s_pts[0], s_pts[2], &elev_layer);
                for (int k = 0; valid && k < 3; ++k) {
                    EvaluatedLaneSlice ls;
                    bool br = false;
                    if (!find_lane_at(s_pts[k], lid, &ls, &br)) {
                        valid = false;
                        break;
                    }
                    double tr_a = std::clamp(t_center_rel - w_scale[k], 0.14, 0.86);
                    double tr_b = std::clamp(t_center_rel + w_scale[k], 0.14, 0.86);
                    double ta = ls.t_inner + (ls.t_outer - ls.t_inner) * tr_a;
                    double tb = ls.t_inner + (ls.t_outer - ls.t_inner) * tr_b;
                    double ha = ls.h_inner + (ls.h_outer - ls.h_inner) * tr_a;
                    double hb = ls.h_inner + (ls.h_outer - ls.h_inner) * tr_b;

                    double col_a[4], col_b[4];
                    Vec3d pa = EvaluateRoadPoint(road, s_pts[k], ta, ha + kDetailZOffset);
                    Vec3d pb = EvaluateRoadPoint(road, s_pts[k], tb, hb + kDetailZOffset);
                    ComputeDrivingSurfaceColor(road.id, lid, s_pts[k], tr_a, pa, is_outer, br, col_a);
                    ComputeDrivingSurfaceColor(road.id, lid, s_pts[k], tr_b, pb, is_outer, br, col_b);
                    // Fresh patch has lower age (R) and slightly higher tar-edge grime (A)
                    col_a[0] = std::clamp(col_a[0] * 0.45, 0.0, 1.0);
                    col_b[0] = std::clamp(col_b[0] * 0.45, 0.0, 1.0);
                    col_a[3] = std::clamp(col_a[3] + 0.25, 0.0, 1.0);
                    col_b[3] = std::clamp(col_b[3] + 0.25, 0.0, 1.0);

                    v_a[k] = make_detail_vert(s_pts[k], ta, ha, (s_pts[k] - s) / 2.0, 0.0, col_a);
                    v_b[k] = make_detail_vert(s_pts[k], tb, hb, (s_pts[k] - s) / 2.0, 1.0, col_b);
                }

                if (valid) {
                    uint32_t did = next_detail_id++;
                    ToolPrimitiveMapping pm;
                    pm.part_id = patch_part_id;
                    pm.material_id = kMatAsphalt;
                    pm.semantic_class_id = kSemRoad;
                    pm.source_road_id = road.id;
                    pm.source_lane_id = lid;
                    pm.elevation_layer = elev_layer;

                    for (int k = 0; k < 2; ++k) {
                        EmitTriangle(tris, v_a[k], v_a[k + 1], v_b[k + 1], 6, pm,
                                     SurfaceDetailKind::kPatch, did);
                        EmitTriangle(tris, v_a[k], v_b[k + 1], v_b[k], 6, pm,
                                     SurfaceDetailKind::kPatch, did);
                    }
                    stats.patch_count++;
                }

                s += 35.0 + 20.0 * UnitHash(rkey, lkey, 1005ULL + idx * 7ULL);
                ++idx;
            }
        }

        // 2. Deterministic tar-sealed transverse & longitudinal crack strips (every ~24-42 m)
        {
            uint32_t crack_part_id = next_part_id++;
            double s = sec_start + 7.5 + 16.0 * UnitHash(rkey, lkey, 201ULL);
            uint64_t idx = 0;
            while (s + 5.5 < sec_end - 3.5) {
                const bool is_transverse = ((idx + static_cast<uint64_t>(std::abs(lid))) % 2ULL == 0ULL);
                const double half_w = 0.024 + 0.010 * UnitHash(rkey, lkey, 2000ULL + idx * 11ULL);
                constexpr int kPts = 5;
                double s_node[kPts];
                double t_rel_node[kPts];

                if (is_transverse) {
                    double tr0 = 0.16 + 0.14 * UnitHash(rkey, lkey, 2001ULL + idx * 11ULL);
                    double tr1 = 0.66 + 0.18 * UnitHash(rkey, lkey, 2002ULL + idx * 11ULL);
                    double diag = (UnitHash(rkey, lkey, 2003ULL + idx * 11ULL) - 0.5) * 1.4;
                    for (int k = 0; k < kPts; ++k) {
                        double f = static_cast<double>(k) / static_cast<double>(kPts - 1);
                        double jitter = (UnitHash(rkey, lkey, 2004ULL + idx * 11ULL + static_cast<uint64_t>(k)) - 0.5) * 0.28;
                        s_node[k] = s + diag * f + jitter;
                        t_rel_node[k] = std::clamp(tr0 + (tr1 - tr0) * f, 0.15, 0.85);
                    }
                } else {
                    double clen = 2.6 + 2.2 * UnitHash(rkey, lkey, 2001ULL + idx * 11ULL);
                    double tr_base = (UnitHash(rkey, lkey, 2002ULL + idx * 11ULL) < 0.5) ? 0.30 : 0.70;
                    for (int k = 0; k < kPts; ++k) {
                        double f = static_cast<double>(k) / static_cast<double>(kPts - 1);
                        double meander = (UnitHash(rkey, lkey, 2004ULL + idx * 11ULL + static_cast<uint64_t>(k)) - 0.5) * 0.08;
                        s_node[k] = s + clen * f;
                        t_rel_node[k] = std::clamp(tr_base + meander, 0.16, 0.84);
                    }
                }

                double s_min = s_node[0], s_max = s_node[0];
                for (int k = 1; k < kPts; ++k) {
                    s_min = std::min(s_min, s_node[k]);
                    s_max = std::max(s_max, s_node[k]);
                }

                DoubleVertex vl[kPts], vr[kPts];
                double t_val[kPts], h_val[kPts];
                int32_t elev_layer = 0;
                bool valid = resolve_uniform_elev_layer(s_min - half_w, s_max + half_w, &elev_layer);
                for (int k = 0; valid && k < kPts; ++k) {
                    EvaluatedLaneSlice ls;
                    if (!find_lane_at(s_node[k], lid, &ls, nullptr)) {
                        valid = false;
                        break;
                    }
                    t_val[k] = ls.t_inner + (ls.t_outer - ls.t_inner) * t_rel_node[k];
                    h_val[k] = ls.h_inner + (ls.h_outer - ls.h_inner) * t_rel_node[k];
                }

                if (valid) {
                    const double tar_col[4] = {0.08, 0.15, 0.30, 0.85};
                    for (int k = 0; k < kPts; ++k) {
                        int k0 = std::max(0, k - 1);
                        int k1 = std::min(kPts - 1, k + 1);
                        double ds = s_node[k1] - s_node[k0];
                        double dt = t_val[k1] - t_val[k0];
                        double len = std::hypot(ds, dt);
                        if (len < 1e-6) {
                            ds = 1.0;
                            dt = 0.0;
                            len = 1.0;
                        }
                        double ps = (-dt / len) * half_w;
                        double pt = (ds / len) * half_w;
                        double u_coord = static_cast<double>(k) * 0.5;
                        vl[k] = make_detail_vert(s_node[k] + ps, t_val[k] + pt, h_val[k], u_coord, 0.0, tar_col);
                        vr[k] = make_detail_vert(s_node[k] - ps, t_val[k] - pt, h_val[k], u_coord, 1.0, tar_col);
                    }

                    uint32_t did = next_detail_id++;
                    ToolPrimitiveMapping pm;
                    pm.part_id = crack_part_id;
                    pm.material_id = kMatAsphalt;
                    pm.semantic_class_id = kSemRoad;
                    pm.source_road_id = road.id;
                    pm.source_lane_id = lid;
                    pm.elevation_layer = elev_layer;

                    for (int k = 0; k + 1 < kPts; ++k) {
                        EmitTriangle(tris, vl[k], vl[k + 1], vr[k + 1], 7, pm,
                                     SurfaceDetailKind::kCrack, did);
                        EmitTriangle(tris, vl[k], vr[k + 1], vr[k], 7, pm,
                                     SurfaceDetailKind::kCrack, did);
                    }
                    stats.crack_count++;
                }

                s += 24.0 + 18.0 * UnitHash(rkey, lkey, 2009ULL + idx * 11ULL);
                ++idx;
            }
        }

        // 3. Deterministic cast-iron utility manholes (every ~40-60 m, non-bridge, non-junction)
        if (road.junction_id < 0) {
            uint32_t mh_part_id = next_part_id++;
            double s = sec_start + 16.0 + 22.0 * UnitHash(rkey, lkey, 301ULL);
            uint64_t idx = 0;
            constexpr double kRadius = 0.35;
            constexpr int kSides = 8;

            while (s + 1.0 < sec_end - 4.0) {
                EvaluatedLaneSlice ls;
                int32_t elev_layer = 0;
                bool on_bridge = false;
                if (resolve_uniform_elev_layer(s - kRadius, s + kRadius, &elev_layer) &&
                    elev_layer == 0 &&
                    find_lane_at(s, lid, &ls, &on_bridge) && !on_bridge && ls.width >= 2.2) {
                    const double t_rel_c = 0.44 + 0.12 * UnitHash(rkey, lkey, 3000ULL + idx * 5ULL);
                    const double t_c = ls.t_inner + (ls.t_outer - ls.t_inner) * t_rel_c;
                    const double h_c = ls.h_inner + (ls.h_outer - ls.h_inner) * t_rel_c;
                    const double t_lo = std::min(ls.t_inner, ls.t_outer) + 0.20;
                    const double t_hi = std::max(ls.t_inner, ls.t_outer) - 0.20;

                    if (t_c - kRadius >= t_lo && t_c + kRadius <= t_hi) {
                        const double center_col[4] = {0.35, 0.45, 0.25, 0.55};
                        const double rim_col[4] = {0.42, 0.35, 0.35, 0.72};
                        DoubleVertex vc = make_detail_vert(s, t_c, h_c, 0.5, 0.5, center_col);
                        DoubleVertex vrim[kSides];
                        for (int k = 0; k < kSides; ++k) {
                            double ang = (2.0 * kPiD * static_cast<double>(k)) / static_cast<double>(kSides);
                            double ca = std::cos(ang);
                            double sa = std::sin(ang);
                            vrim[k] = make_detail_vert(s + kRadius * ca, t_c + kRadius * sa, h_c,
                                                       0.5 + 0.5 * ca, 0.5 + 0.5 * sa, rim_col);
                        }

                        uint32_t did = next_detail_id++;
                        ToolPrimitiveMapping pm;
                        pm.part_id = mh_part_id;
                        pm.material_id = kMatAsphalt;
                        pm.semantic_class_id = kSemRoad;
                        pm.source_road_id = road.id;
                        pm.source_lane_id = lid;
                        pm.elevation_layer = elev_layer;

                        for (int k = 0; k < kSides; ++k) {
                            EmitTriangle(tris, vc, vrim[k], vrim[(k + 1) % kSides], 8, pm,
                                         SurfaceDetailKind::kManhole, did);
                        }
                        stats.manhole_count++;
                    }
                }

                s += 40.0 + 20.0 * UnitHash(rkey, lkey, 3001ULL + idx * 5ULL);
                ++idx;
            }
        }

        // 4. Deterministic curb-side storm drain grates along outer road edges (every ~25-35 m)
        if (is_outer && road.junction_id < 0) {
            uint32_t drain_part_id = next_part_id++;
            double s = sec_start + 9.0 + 14.0 * UnitHash(rkey, lkey, 401ULL);
            uint64_t idx = 0;
            constexpr double kHalfLen = 0.38;
            constexpr double kInset = 0.06;
            constexpr double kGrateW = 0.42;

            while (s + kHalfLen < sec_end - 3.5) {
                EvaluatedLaneSlice ls0, ls1;
                int32_t elev_layer = 0;
                if (resolve_uniform_elev_layer(s - kHalfLen, s + kHalfLen, &elev_layer) &&
                    find_lane_at(s - kHalfLen, lid, &ls0, nullptr) &&
                    find_lane_at(s + kHalfLen, lid, &ls1, nullptr) &&
                    ls0.width >= 2.0 && ls1.width >= 2.0) {
                    const double inward0 = (ls0.t_outer > ls0.t_inner) ? -1.0 : 1.0;
                    const double inward1 = (ls1.t_outer > ls1.t_inner) ? -1.0 : 1.0;
                    const double t0_out = ls0.t_outer + inward0 * kInset;
                    const double t0_in = ls0.t_outer + inward0 * (kInset + kGrateW);
                    const double t1_out = ls1.t_outer + inward1 * kInset;
                    const double t1_in = ls1.t_outer + inward1 * (kInset + kGrateW);

                    const double h0_out = ls0.h_outer;
                    const double h0_in = ls0.h_outer + (ls0.h_inner - ls0.h_outer) * ((kInset + kGrateW) / ls0.width);
                    const double h1_out = ls1.h_outer;
                    const double h1_in = ls1.h_outer + (ls1.h_inner - ls1.h_outer) * ((kInset + kGrateW) / ls1.width);

                    const double drain_in_col[4] = {0.38, 0.20, 0.68, 0.65};
                    const double drain_out_col[4] = {0.42, 0.15, 0.85, 0.82};
                    DoubleVertex v0i = make_detail_vert(s - kHalfLen, t0_in, h0_in, 0.0, 0.0, drain_in_col);
                    DoubleVertex v0o = make_detail_vert(s - kHalfLen, t0_out, h0_out, 0.0, 1.0, drain_out_col);
                    DoubleVertex v1i = make_detail_vert(s + kHalfLen, t1_in, h1_in, 1.0, 0.0, drain_in_col);
                    DoubleVertex v1o = make_detail_vert(s + kHalfLen, t1_out, h1_out, 1.0, 1.0, drain_out_col);

                    uint32_t did = next_detail_id++;
                    ToolPrimitiveMapping pm;
                    pm.part_id = drain_part_id;
                    pm.material_id = kMatCurbConcrete;
                    pm.semantic_class_id = kSemCurb;
                    pm.source_road_id = road.id;
                    pm.source_lane_id = lid;
                    pm.elevation_layer = elev_layer;

                    EmitTriangle(tris, v0i, v1i, v1o, 9, pm, SurfaceDetailKind::kDrain, did);
                    EmitTriangle(tris, v0i, v1o, v0o, 9, pm, SurfaceDetailKind::kDrain, did);
                    stats.drain_count++;
                }

                s += 25.0 + 10.0 * UnitHash(rkey, lkey, 4001ULL + idx * 5ULL);
                ++idx;
            }
        }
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
        p.has_vertex_color = true;
        scene.primitives.push_back(std::move(p));
    }
    auto& prim = scene.primitives[mi];
    prim.has_vertex_color = true;
    uint32_t base = static_cast<uint32_t>(prim.vertices.size());
    for (int k = 0; k < 3; ++k) {
        Vec3d lp = wt.v[k].pos - origin_offset;
        ToolVertex tv;
        tv.position = {static_cast<float>(lp.x), static_cast<float>(lp.y), static_cast<float>(lp.z)};
        tv.normal = {static_cast<float>(wt.v[k].normal.x),
                     static_cast<float>(wt.v[k].normal.y),
                     static_cast<float>(wt.v[k].normal.z)};
        tv.uv = {static_cast<float>(wt.v[k].u), static_cast<float>(wt.v[k].v)};
        for (int c = 0; c < 4; ++c) {
            tv.color[c] = static_cast<float>(std::clamp(wt.v[k].col[c], 0.0, 1.0));
        }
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
        const double ramp = std::min(1.5, 0.15 * r.length);
        if (ramp <= 1e-6) return max_off;
        const double u_start = std::clamp(s / ramp, 0.0, 1.0);
        const double u_end = std::clamp((r.length - s) / ramp, 0.0, 1.0);
        const double u = std::min(u_start, u_end);
        const double smooth = u * u * (3.0 - 2.0 * u);
        return max_off * smooth;
    };

    uint32_t next_part_id = 1;
    uint32_t next_detail_id = 1;
    SurfaceDetailStats surface_stats{};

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
            std::vector<int32_t> strip_elev_layers(samples.size() > 1 ? samples.size() - 1 : 0, 0);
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
                strip_elev_layers[k] = elev_layer;

                // Center road marking
                EmitRoadMarkStrip(all_world_tris, road, s0, s1,
                                  c0.lane_offset, c1.lane_offset, jz0, jz1,
                                  c0.center_mark, 0, elev_layer, center_mark_part_id,
                                  exclusion_zones["marking_protection_masks"]);

                std::map<int32_t, const EvaluatedLaneSlice*> m1;
                for (const auto& l : c1.lanes) m1[l.lane_id] = &l;

                int32_t outer_left_driving = 0;
                int32_t outer_right_driving = 0;
                for (const auto& l : c0.lanes) {
                    if (l.type != "driving" || l.width < 1e-4) continue;
                    if (l.lane_id > 0 && l.lane_id > outer_left_driving) outer_left_driving = l.lane_id;
                    if (l.lane_id < 0 && l.lane_id < outer_right_driving) outer_right_driving = l.lane_id;
                }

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

                    const bool is_driving = (l0.type == "driving");
                    const bool is_outer_driving =
                        is_driving && (l0.lane_id == outer_left_driving || l0.lane_id == outer_right_driving);
                    const bool is_sidewalk_or_curb =
                        (l0.type == "sidewalk" || l0.type == "curb" || l0.type == "border");

                    auto fill_lane_vert = [&](double s_val, const EvaluatedLaneSlice& ls,
                                              double t_rel, double jz) -> DoubleVertex {
                        Vec3d p = ls.p_inner + (ls.p_outer - ls.p_inner) * t_rel + Vec3d{0.0, 0.0, jz};
                        double t_val = ls.t_inner + (ls.t_outer - ls.t_inner) * t_rel;
                        DoubleVertex dv{p, ls.normal, s_val / 4.0, t_val / 4.0};
                        if (is_sidewalk_or_curb) {
                            ComputeSidewalkCurbColor(s_val, t_rel, p, false, 1.0, dv.col);
                        } else {
                            ComputeDrivingSurfaceColor(road.id, ls.lane_id, s_val, t_rel, p,
                                                       is_outer_driving, on_bridge, dv.col);
                        }
                        return dv;
                    };

                    if (l0.width < 1e-4) {
                        // Widening from zero: emit single clean triangle
                        DoubleVertex v0_in = fill_lane_vert(s0, l0, 0.0, jz0);
                        DoubleVertex v1_in = fill_lane_vert(s1, l1, 0.0, jz1);
                        DoubleVertex v1_out = fill_lane_vert(s1, l1, 1.0, jz1);
                        EmitTriangle(all_world_tris, v0_in, v1_in, v1_out, mat_idx, pm);
                    } else if (l1.width < 1e-4) {
                        // Pinching to zero: emit single clean triangle
                        DoubleVertex v0_in = fill_lane_vert(s0, l0, 0.0, jz0);
                        DoubleVertex v0_out = fill_lane_vert(s0, l0, 1.0, jz0);
                        DoubleVertex v1_in = fill_lane_vert(s1, l1, 0.0, jz1);
                        EmitTriangle(all_world_tris, v0_in, v0_out, v1_in, mat_idx, pm);
                    } else if (is_driving && l0.width >= 1.5 && l1.width >= 1.5) {
                        // Subdivide driving lanes laterally so twin tire-track ruts & center oil strip
                        // resolve cleanly in lane-local COLOR_0 while keeping exact boundary endpoints!
                        static constexpr double kLaneSubStops[] = {0.0, 0.14, 0.28, 0.50, 0.72, 0.86, 1.0};
                        constexpr size_t kNumStops = sizeof(kLaneSubStops) / sizeof(kLaneSubStops[0]);
                        DoubleVertex row0[kNumStops];
                        DoubleVertex row1[kNumStops];
                        for (size_t j = 0; j < kNumStops; ++j) {
                            row0[j] = fill_lane_vert(s0, l0, kLaneSubStops[j], jz0);
                            row1[j] = fill_lane_vert(s1, l1, kLaneSubStops[j], jz1);
                        }
                        for (size_t j = 0; j + 1 < kNumStops; ++j) {
                            EmitTriangle(all_world_tris, row0[j], row1[j], row1[j + 1], mat_idx, pm);
                            EmitTriangle(all_world_tris, row0[j], row1[j + 1], row0[j + 1], mat_idx, pm);
                        }
                    } else {
                        DoubleVertex v0_in = fill_lane_vert(s0, l0, 0.0, jz0);
                        DoubleVertex v0_out = fill_lane_vert(s0, l0, 1.0, jz0);
                        DoubleVertex v1_in = fill_lane_vert(s1, l1, 0.0, jz1);
                        DoubleVertex v1_out = fill_lane_vert(s1, l1, 1.0, jz1);
                        EmitTriangle(all_world_tris, v0_in, v1_in, v1_out, mat_idx, pm);
                        EmitTriangle(all_world_tris, v0_in, v1_out, v0_out, mat_idx, pm);
                    }

                    // Emit vertical curb riser wall when sidewalk/curb steps up from adjacent road
                    if (l0.type == "sidewalk" && l0.h_inner > 0.02) {
                        Vec3d base0 = EvaluateRoadPoint(road, s0, l0.t_inner, jz0);
                        Vec3d base1 = EvaluateRoadPoint(road, s1, l1.t_inner, jz1);
                        Vec3d p0_in = l0.p_inner + Vec3d{0.0, 0.0, jz0};
                        Vec3d p1_in = l1.p_inner + Vec3d{0.0, 0.0, jz1};
                        Vec3d riser_n = (l0.lane_id > 0)
                                            ? Vec3d{std::sin(c0.ref_pose.hdg), -std::cos(c0.ref_pose.hdg), 0.0}
                                            : Vec3d{-std::sin(c0.ref_pose.hdg), std::cos(c0.ref_pose.hdg), 0.0};
                        DoubleVertex rb0{base0, riser_n, s0 / 4.0, 0.0};
                        DoubleVertex rb1{base1, riser_n, s1 / 4.0, 0.0};
                        DoubleVertex rt0{p0_in, riser_n, s0 / 4.0, l0.h_inner / 4.0};
                        DoubleVertex rt1{p1_in, riser_n, s1 / 4.0, l1.h_inner / 4.0};
                        ComputeSidewalkCurbColor(s0, 0.0, base0, true, 0.0, rb0.col);
                        ComputeSidewalkCurbColor(s1, 0.0, base1, true, 0.0, rb1.col);
                        ComputeSidewalkCurbColor(s0, 0.0, p0_in, true, 1.0, rt0.col);
                        ComputeSidewalkCurbColor(s1, 0.0, p1_in, true, 1.0, rt1.col);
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

            // Emit deterministic geometry-anchored surface details (patches, tar cracks, manholes, storm drains)
            EmitRoadSurfaceDetails(all_world_tris, road, sec_start, sec_end,
                                   samples, strip_elev_layers,
                                   next_part_id, next_detail_id, surface_stats);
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

        // Bridges -> under-bridge clearance exclusion zones + 3D bridge deck safety guardrails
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

            // Emit left & right bridge deck guardrails on elevation layer 1
            EvaluatedCrossSection cs_br = EvaluateCrossSection(road, br.s + 0.5 * br.length);
            double t_left_max = 0.0, t_right_min = 0.0;
            for (const auto& l : cs_br.lanes) {
                t_left_max = std::max(t_left_max, std::max(l.t_inner, l.t_outer));
                t_right_min = std::min(t_right_min, std::min(l.t_inner, l.t_outer));
            }
            const int32_t br_layer = EvaluateElevationLayer(road, br.s + 0.5 * br.length);
            if (t_left_max > 0.5) {
                EmitGuardrailOrBarrierProp(all_world_tris, road, br.s, br.s + br.length,
                                           t_left_max + 0.15, 0.0, false, br_layer,
                                           next_part_id++, surface_stats);
            }
            if (t_right_min < -0.5) {
                EmitGuardrailOrBarrierProp(all_world_tris, road, br.s, br.s + br.length,
                                           t_right_min - 0.15, 0.0, false, br_layer,
                                           next_part_id++, surface_stats);
            }
        }

        // Objects -> facility anchors, physical road markings (stop lines, crosswalks, arrows),
        // and procedural 3D roadside props (streetlights, guardrails/jersey barriers, signposts)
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

            const std::string otype = ToLowerStr(obj.type);
            const std::string oname = ToLowerStr(obj.name);
            const int32_t obj_layer = EvaluateElevationLayer(road, obj.s);

            if (otype == "stopline" || oname.find("stop") != std::string::npos) {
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

                // Emit physical white stop-line strip
                EmitStopLineGeometry(all_world_tris, road, obj.s, obj.t,
                                     obj.length > 0.05 ? obj.length : 0.40,
                                     obj.width > 0.5 ? obj.width : 3.5,
                                     obj_layer, next_part_id++, surface_stats);

                // Emit zebra crosswalk between stop line and junction end (when road approaches a junction)
                EvaluatedCrossSection cs_sl = EvaluateCrossSection(road, obj.s);
                double drv_tmin = 1e9, drv_tmax = -1e9;
                for (const auto& l : cs_sl.lanes) {
                    if (l.type != "driving" || l.width < 1.0) continue;
                    drv_tmin = std::min(drv_tmin, std::min(l.t_inner, l.t_outer));
                    drv_tmax = std::max(drv_tmax, std::max(l.t_inner, l.t_outer));
                }
                if (drv_tmax > drv_tmin + 1.0) {
                    if (road.successor.element_type == "junction" && obj.s > road.length - 5.0) {
                        double cw_s = std::min(road.length - 0.85, obj.s + 1.15);
                        if (cw_s > obj.s + 0.45) {
                            EmitCrosswalkGeometry(all_world_tris, road, cw_s, drv_tmin, drv_tmax,
                                                  1.4, obj_layer, next_part_id++,
                                                  exclusion_zones["marking_protection_masks"], surface_stats);
                        }
                    } else if (road.predecessor.element_type == "junction" && obj.s < 5.0) {
                        double cw_s = std::max(0.85, obj.s - 1.15);
                        if (cw_s < obj.s - 0.45) {
                            EmitCrosswalkGeometry(all_world_tris, road, cw_s, drv_tmin, drv_tmax,
                                                  1.4, obj_layer, next_part_id++,
                                                  exclusion_zones["marking_protection_masks"], surface_stats);
                        }
                    }
                }

                // Emit directional lane arrow ~12 m upstream of stop line in the stopped lane
                const double approach_dir = (obj.t < 0.0) ? 1.0 : -1.0;
                const double arrow_s = obj.s - approach_dir * 12.0;
                if (arrow_s > 4.0 && arrow_s < road.length - 4.0) {
                    int32_t lane_hint = (obj.t < 0.0) ? -1 : 1;
                    EmitLaneArrowGeometry(all_world_tris, road, arrow_s, obj.t, approach_dir,
                                          "straight", lane_hint, obj_layer, next_part_id++,
                                          exclusion_zones["marking_protection_masks"], surface_stats);
                }
            } else if (otype == "crosswalk" || oname.find("crosswalk") != std::string::npos ||
                       oname.find("zebra") != std::string::npos) {
                double half_w = std::max(2.0, 0.5 * obj.width);
                double bar_len = std::max(1.5, obj.length > 0.1 ? obj.length : 2.6);
                EmitCrosswalkGeometry(all_world_tris, road, obj.s, obj.t - half_w, obj.t + half_w,
                                      bar_len, obj_layer, next_part_id++,
                                      exclusion_zones["marking_protection_masks"], surface_stats);
            } else if (otype == "arrow" || otype == "lanearrow" || otype == "turnarrow" ||
                       oname.find("arrow") != std::string::npos) {
                std::string akind = "straight";
                if (oname.find("left") != std::string::npos || otype.find("left") != std::string::npos) {
                    akind = "left";
                } else if (oname.find("right") != std::string::npos || otype.find("right") != std::string::npos) {
                    akind = "right";
                }
                const double dir_sign = (obj.t <= 0.0) ? 1.0 : -1.0;
                EmitLaneArrowGeometry(all_world_tris, road, obj.s, obj.t, dir_sign, akind,
                                      (obj.t < 0.0) ? -1 : 1, obj_layer, next_part_id++,
                                      exclusion_zones["marking_protection_masks"], surface_stats);
            } else if (otype == "pole" || otype == "streetlamp" || otype == "lamp" ||
                       oname.find("lamp") != std::string::npos || oname.find("light") != std::string::npos ||
                       oname.find("pole") != std::string::npos) {
                EmitStreetlightProp(all_world_tris, road, obj, obj_layer, next_part_id++, surface_stats);
            } else if (otype == "barrier" || otype == "guardrail" || otype == "railing" ||
                       otype == "jerseybarrier" || oname.find("guardrail") != std::string::npos ||
                       oname.find("barrier") != std::string::npos || oname.find("rail") != std::string::npos) {
                const bool is_jersey = (otype.find("jersey") != std::string::npos ||
                                        oname.find("jersey") != std::string::npos ||
                                        oname.find("concrete") != std::string::npos);
                const double len = std::max(2.0, obj.length > 0.1 ? obj.length : 6.0);
                EmitGuardrailOrBarrierProp(all_world_tris, road,
                                           obj.s - 0.5 * len, obj.s + 0.5 * len,
                                           obj.t, obj.z_offset, is_jersey, obj_layer,
                                           next_part_id++, surface_stats);
            } else if (otype == "sign" || otype == "trafficsign" ||
                       oname.find("sign") != std::string::npos) {
                EmitSignpostProp(all_world_tris, road, obj.s, obj.t, obj.z_offset,
                                 (obj.t <= 0.0) ? "+" : "-", obj_layer, next_part_id++, surface_stats);
            }
        }

        // Signals -> facility anchors, road_network signals, sightline exclusions, and 3D signal props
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

            // Emit real 3D traffic light gantry/pole or roadside signpost
            const int32_t sig_layer = EvaluateElevationLayer(road, sig.s);
            const std::string sname = ToLowerStr(sig.name);
            const bool is_traffic_light =
                sig.dynamic || sig.type == "1000001" ||
                sname.find("trafficlight") != std::string::npos ||
                sname.find("traffic_light") != std::string::npos;
            if (is_traffic_light) {
                EmitTrafficLightProp(all_world_tris, road, sig, sig_layer, next_part_id++, surface_stats);
            } else {
                EmitSignpostProp(all_world_tris, road, sig.s, sig.t, 0.0,
                                 sig.orientation, sig_layer, next_part_id++, surface_stats);
            }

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

    // Build stitched convex-hull apron patches for junctions to fill corner gaps cleanly.
    EmitJunctionApronPatches(all_world_tris, map, next_part_id, surface_stats);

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

    auto make_surface_variation_json = [&](uint32_t patches, uint32_t cracks,
                                           uint32_t manholes, uint32_t drains) {
        return nlohmann::json{
            {"enabled", true},
            {"color0_channels", {"asphalt_blend", "tire_wear", "puddle_bias", "grime_wear"}},
            {"patch_count", patches},
            {"crack_count", cracks},
            {"manhole_count", manholes},
            {"drain_count", drains},
            {"crosswalk_count", surface_stats.crosswalk_count},
            {"stopline_count", surface_stats.stopline_count},
            {"lane_arrow_count", surface_stats.lane_arrow_count},
            {"prop_3d_count", surface_stats.prop_3d_count},
            {"junction_apron_count", surface_stats.junction_apron_count},
        };
    };
    road_network["surface_variation"] = make_surface_variation_json(
        surface_stats.patch_count, surface_stats.crack_count,
        surface_stats.manhole_count, surface_stats.drain_count);

    // Build combined whitebox GLB (world ENU coordinates)
    ToolScene whitebox;
    whitebox.unit = "meters";
    whitebox.coord_frame = "enu";
    whitebox.asset_name = "Road_" + map_id + "_Whitebox_LOD0";
    whitebox.materials = MakeRoadPbrMaterials();
    whitebox.extra_metadata = {
        {"surface_variation", make_surface_variation_json(
            surface_stats.patch_count, surface_stats.crack_count,
            surface_stats.manhole_count, surface_stats.drain_count)},
    };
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
                    sub.detail_kind = wt.detail_kind;
                    sub.detail_instance_id = wt.detail_instance_id;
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
        tile_scene.materials = MakeRoadPbrMaterials();

        nlohmann::json boundary_verts = nlohmann::json::array();
        std::set<std::tuple<int64_t, int64_t, int64_t>> seen_bverts;
        std::set<uint32_t> tile_patches, tile_cracks, tile_manholes, tile_drains;

        for (const auto& wt : tris) {
            if (wt.detail_instance_id != 0) {
                switch (wt.detail_kind) {
                    case SurfaceDetailKind::kPatch: tile_patches.insert(wt.detail_instance_id); break;
                    case SurfaceDetailKind::kCrack: tile_cracks.insert(wt.detail_instance_id); break;
                    case SurfaceDetailKind::kManhole: tile_manholes.insert(wt.detail_instance_id); break;
                    case SurfaceDetailKind::kDrain: tile_drains.insert(wt.detail_instance_id); break;
                    case SurfaceDetailKind::kNone: break;
                }
            }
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

        tile_scene.extra_metadata = {
            {"tile_x", tx},
            {"tile_y", ty},
            {"tile_size_m", options.tile_size_m},
            {"tile_origin_enu", {origin_x, origin_y, 0.0}},
            {"surface_variation", make_surface_variation_json(
                static_cast<uint32_t>(tile_patches.size()),
                static_cast<uint32_t>(tile_cracks.size()),
                static_cast<uint32_t>(tile_manholes.size()),
                static_cast<uint32_t>(tile_drains.size()))},
        };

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
