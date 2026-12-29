#include "tools/asset_compiler/mesh_compiler.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <map>
#include <tuple>

#include <meshoptimizer.h>
#include <nlohmann/json.hpp>

#include "tools/asset_compiler/budget_tables.hpp"
#include "tools/common/sha256.hpp"

namespace gs::tools {

namespace fs = std::filesystem;

namespace {

static_assert(offsetof(ToolVertex, position) == 0,
              "ToolVertex::position must be at byte offset 0 for meshoptimizer");
static_assert(sizeof(ToolVertex) == 12 * sizeof(float),
              "ToolVertex must be tightly packed without padding for meshopt_generateVertexRemap");

constexpr uint32_t kVertexCacheSize = 16;
constexpr size_t kMeshletMaxVertices = 64;
constexpr size_t kMeshletMaxTriangles = 124;
constexpr float kMeshletConeWeight = 0.25f;
constexpr float kOverdrawThreshold = 1.05f;

bool IsFiniteVec3(const Vec3f& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

using MappingGroupKey = std::tuple<uint32_t, uint32_t, uint32_t, int64_t, int32_t, int32_t>;

MappingGroupKey MakeMappingKey(const ToolPrimitiveMapping& pm) {
    return {pm.part_id, pm.material_id, pm.semantic_class_id,
            pm.source_road_id, pm.source_lane_id, pm.elevation_layer};
}

ToolPrimitiveMapping KeyToMapping(const MappingGroupKey& k) {
    ToolPrimitiveMapping pm;
    pm.part_id = std::get<0>(k);
    pm.material_id = std::get<1>(k);
    pm.semantic_class_id = std::get<2>(k);
    pm.source_road_id = std::get<3>(k);
    pm.source_lane_id = std::get<4>(k);
    pm.elevation_layer = std::get<5>(k);
    return pm;
}

// Welds exact duplicate ToolVertex entries while preserving triangle order and primitive_mappings.
ToolMeshPrimitive WeldDuplicateVertices(const ToolMeshPrimitive& src) {
    if (src.vertices.empty() || src.indices.empty()) {
        return src;
    }

    std::vector<unsigned int> remap(src.vertices.size(), 0u);
    size_t unique_verts = meshopt_generateVertexRemap(
        remap.data(),
        src.indices.data(),
        src.indices.size(),
        src.vertices.data(),
        src.vertices.size(),
        sizeof(ToolVertex));

    ToolMeshPrimitive welded;
    welded.name = src.name;
    welded.material_index = src.material_index;
    welded.has_vertex_color = src.has_vertex_color;
    welded.vertices.resize(unique_verts);
    welded.indices.resize(src.indices.size());
    welded.primitive_mappings = src.primitive_mappings;

    meshopt_remapVertexBuffer(welded.vertices.data(), src.vertices.data(),
                              src.vertices.size(), sizeof(ToolVertex), remap.data());
    meshopt_remapIndexBuffer(welded.indices.data(), src.indices.data(),
                             src.indices.size(), remap.data());
    return welded;
}

void AppendMeshletsForGroup(const ToolMeshPrimitive& prim,
                            uint32_t primitive_index,
                            const std::vector<uint32_t>& group_indices,
                            const ToolPrimitiveMapping& group_mapping,
                            MeshOptimizationStats& stats) {
    if (group_indices.empty() || prim.vertices.empty()) return;

    size_t max_meshlets = meshopt_buildMeshletsBound(
        group_indices.size(), kMeshletMaxVertices, kMeshletMaxTriangles);
    if (max_meshlets == 0) return;

    std::vector<meshopt_Meshlet> meshlets(max_meshlets);
    std::vector<unsigned int> meshlet_vertices(max_meshlets * kMeshletMaxVertices);
    std::vector<unsigned char> meshlet_triangles(max_meshlets * kMeshletMaxTriangles * 3);

    size_t meshlet_count = meshopt_buildMeshlets(
        meshlets.data(),
        meshlet_vertices.data(),
        meshlet_triangles.data(),
        group_indices.data(),
        group_indices.size(),
        &prim.vertices[0].position.x,
        prim.vertices.size(),
        sizeof(ToolVertex),
        kMeshletMaxVertices,
        kMeshletMaxTriangles,
        kMeshletConeWeight);

    meshlets.resize(meshlet_count);
    for (const auto& m : meshlets) {
        meshopt_Bounds bounds = meshopt_computeMeshletBounds(
            &meshlet_vertices[m.vertex_offset],
            &meshlet_triangles[m.triangle_offset],
            m.triangle_count,
            &prim.vertices[0].position.x,
            prim.vertices.size(),
            sizeof(ToolVertex));

        MeshletBoundsInfo info;
        info.primitive_index = primitive_index;
        info.vertex_offset = m.vertex_offset;
        info.triangle_offset = m.triangle_offset;
        info.vertex_count = m.vertex_count;
        info.triangle_count = m.triangle_count;
        for (int k = 0; k < 3; ++k) {
            info.center[k] = bounds.center[k];
            info.cone_apex[k] = bounds.cone_apex[k];
            info.cone_axis[k] = bounds.cone_axis[k];
            info.cone_axis_s8[k] = bounds.cone_axis_s8[k];
        }
        info.radius = bounds.radius;
        info.cone_cutoff = bounds.cone_cutoff;
        info.cone_cutoff_s8 = bounds.cone_cutoff_s8;
        info.part_id = group_mapping.part_id;
        info.material_id = group_mapping.material_id;
        info.semantic_class_id = group_mapping.semantic_class_id;

        stats.total_meshlet_triangles += m.triangle_count;
        stats.meshlets.push_back(info);
    }
    stats.meshlet_count = stats.meshlets.size();
}

void AccumulateSceneStats(MeshOptimizationStats& total,
                          const MeshOptimizationStats& prim_stats) {
    size_t prev_tris_before = total.triangle_count_before;
    size_t add_tris_before = prim_stats.triangle_count_before;
    if (prev_tris_before + add_tris_before > 0) {
        double wb = static_cast<double>(prev_tris_before);
        double wa = static_cast<double>(add_tris_before);
        double wsum = wb + wa;
        total.acmr_before = static_cast<float>((total.acmr_before * wb + prim_stats.acmr_before * wa) / wsum);
        total.atvr_before = static_cast<float>((total.atvr_before * wb + prim_stats.atvr_before * wa) / wsum);
        total.overdraw_before = static_cast<float>((total.overdraw_before * wb + prim_stats.overdraw_before * wa) / wsum);
    }

    size_t prev_tris_after = total.triangle_count_after;
    size_t add_tris_after = prim_stats.triangle_count_after;
    if (prev_tris_after + add_tris_after > 0) {
        double wb = static_cast<double>(prev_tris_after);
        double wa = static_cast<double>(add_tris_after);
        double wsum = wb + wa;
        total.acmr_after = static_cast<float>((total.acmr_after * wb + prim_stats.acmr_after * wa) / wsum);
        total.atvr_after = static_cast<float>((total.atvr_after * wb + prim_stats.atvr_after * wa) / wsum);
        total.overdraw_after = static_cast<float>((total.overdraw_after * wb + prim_stats.overdraw_after * wa) / wsum);
    }

    total.vertex_count_before += prim_stats.vertex_count_before;
    total.vertex_count_after += prim_stats.vertex_count_after;
    total.triangle_count_before += prim_stats.triangle_count_before;
    total.triangle_count_after += prim_stats.triangle_count_after;
    total.total_meshlet_triangles += prim_stats.total_meshlet_triangles;
    total.meshlets.insert(total.meshlets.end(),
                          prim_stats.meshlets.begin(),
                          prim_stats.meshlets.end());
    total.meshlet_count = total.meshlets.size();
}

nlohmann::json SerializeMeshOptStatsJson(const MeshOptimizationStats& stats) {
    nlohmann::json meshlets_arr = nlohmann::json::array();
    for (const auto& m : stats.meshlets) {
        meshlets_arr.push_back({
            {"primitive_index", m.primitive_index},
            {"vertex_count", m.vertex_count},
            {"triangle_count", m.triangle_count},
            {"center", {m.center[0], m.center[1], m.center[2]}},
            {"radius", m.radius},
            {"cone_apex", {m.cone_apex[0], m.cone_apex[1], m.cone_apex[2]}},
            {"cone_axis", {m.cone_axis[0], m.cone_axis[1], m.cone_axis[2]}},
            {"cone_cutoff", m.cone_cutoff},
            {"part_id", m.part_id},
            {"material_id", m.material_id},
            {"semantic_class_id", m.semantic_class_id},
        });
    }
    return {
        {"acmr_before", stats.acmr_before},
        {"acmr_after", stats.acmr_after},
        {"atvr_before", stats.atvr_before},
        {"atvr_after", stats.atvr_after},
        {"overdraw_before", stats.overdraw_before},
        {"overdraw_after", stats.overdraw_after},
        {"vertex_count_before", stats.vertex_count_before},
        {"vertex_count_after", stats.vertex_count_after},
        {"triangle_count_before", stats.triangle_count_before},
        {"triangle_count_after", stats.triangle_count_after},
        {"meshlet_count", stats.meshlet_count},
        {"total_meshlet_triangles", stats.total_meshlet_triangles},
        {"meshlets", std::move(meshlets_arr)},
    };
}

// Filters primitives for physical collision (excludes decorative 2 mm paint decals so road
// contact height strictly follows road/curb/bridge geometry, while preserving all mappings).
ToolScene BuildCollisionProxyScene(const ToolScene& src) {
    ToolScene proxy = src;
    proxy.asset_name = src.asset_name + "_CollisionProxy";
    proxy.primitives.clear();

    for (const auto& prim : src.primitives) {
        ToolMeshPrimitive p;
        p.name = prim.name + "_col";
        p.material_index = prim.material_index;
        p.has_vertex_color = prim.has_vertex_color;
        p.vertices = prim.vertices;

        size_t n_tris = prim.indices.size() / 3;
        for (size_t ti = 0; ti < n_tris; ++ti) {
            const auto& pm = prim.primitive_mappings[ti];
            // Skip pure paint decals (semantic_class_id == 2 = kLaneMarking) from contact mesh
            // unless the whole asset is only markings.
            if (pm.semantic_class_id == 2 && src.primitives.size() > 1) {
                continue;
            }
            p.indices.push_back(prim.indices[ti * 3 + 0]);
            p.indices.push_back(prim.indices[ti * 3 + 1]);
            p.indices.push_back(prim.indices[ti * 3 + 2]);
            p.primitive_mappings.push_back(pm);
        }
        if (!p.indices.empty()) {
            proxy.primitives.push_back(std::move(p));
        }
    }
    if (proxy.primitives.empty()) {
        proxy.primitives = src.primitives;
    }
    return proxy;
}

// Builds independent ranging (raytracing/LiDAR) proxy preserving all key boundaries,
// markings (for intensity contrast), curbs, and exact primitive-to-(part, material, semantic) table.
ToolScene BuildRangingProxyScene(const ToolScene& src) {
    ToolScene proxy = src;
    proxy.asset_name = src.asset_name + "_RangingProxy";
    return proxy;
}

size_t CountTriangles(const ToolScene& scene) {
    size_t n = 0;
    for (const auto& p : scene.primitives) {
        n += p.indices.size() / 3;
    }
    return n;
}

}  // namespace

ToolMeshPrimitive OptimizePrimitiveWithMeshopt(const ToolMeshPrimitive& src,
                                               uint32_t primitive_index,
                                               MeshOptimizationStats* stats_out) {
    MeshOptimizationStats stats;
    if (src.vertices.empty() || src.indices.size() < 3 || src.indices.size() % 3 != 0) {
        if (stats_out) *stats_out = stats;
        return src;
    }

    stats.vertex_count_before = src.vertices.size();
    stats.triangle_count_before = src.indices.size() / 3;

    // Measure pre-optimization vertex cache & overdraw metrics on original layout.
    auto vc_before = meshopt_analyzeVertexCache(
        src.indices.data(), src.indices.size(), src.vertices.size(), kVertexCacheSize, 0, 0);
    auto od_before = meshopt_analyzeOverdraw(
        src.indices.data(), src.indices.size(),
        &src.vertices[0].position.x, src.vertices.size(), sizeof(ToolVertex));
    stats.acmr_before = vc_before.acmr;
    stats.atvr_before = vc_before.atvr;
    stats.overdraw_before = od_before.overdraw;

    // Weld exact duplicate vertices (preserves triangle order and every mapping).
    ToolMeshPrimitive welded = WeldDuplicateVertices(src);

    // Group triangles by their exact ToolPrimitiveMapping so vertex-cache & overdraw
    // reordering NEVER loses or mixes (part_id, material_id, semantic_class_id).
    const size_t n_tris = welded.indices.size() / 3;
    const bool has_mappings = (welded.primitive_mappings.size() == n_tris);

    std::map<MappingGroupKey, std::vector<uint32_t>> grouped_indices;
    if (has_mappings) {
        for (size_t ti = 0; ti < n_tris; ++ti) {
            MappingGroupKey key = MakeMappingKey(welded.primitive_mappings[ti]);
            auto& dst = grouped_indices[key];
            dst.push_back(welded.indices[ti * 3 + 0]);
            dst.push_back(welded.indices[ti * 3 + 1]);
            dst.push_back(welded.indices[ti * 3 + 2]);
        }
    } else {
        MappingGroupKey default_key{0u, 0u, 0u, 0, 0, 0};
        grouped_indices[default_key] = welded.indices;
    }

    ToolMeshPrimitive out;
    out.name = src.name;
    out.material_index = src.material_index;
    out.has_vertex_color = src.has_vertex_color;
    out.indices.reserve(welded.indices.size());
    if (has_mappings) {
        out.primitive_mappings.reserve(n_tris);
    }

    // Store slice ranges for each mapping group so we can emit per-group meshlets after vertex fetch.
    struct GroupSlice {
        ToolPrimitiveMapping mapping;
        size_t index_offset = 0;
        size_t index_count = 0;
    };
    std::vector<GroupSlice> group_slices;
    group_slices.reserve(grouped_indices.size());

    for (const auto& kv : grouped_indices) {
        const auto& grp_in = kv.second;
        if (grp_in.empty()) continue;

        std::vector<uint32_t> opt_vc(grp_in.size());
        meshopt_optimizeVertexCache(
            opt_vc.data(), grp_in.data(), grp_in.size(), welded.vertices.size());

        std::vector<uint32_t> opt_od(grp_in.size());
        meshopt_optimizeOverdraw(
            opt_od.data(), opt_vc.data(), opt_vc.size(),
            &welded.vertices[0].position.x, welded.vertices.size(),
            sizeof(ToolVertex), kOverdrawThreshold);

        ToolPrimitiveMapping pm = KeyToMapping(kv.first);
        GroupSlice slice;
        slice.mapping = pm;
        slice.index_offset = out.indices.size();
        slice.index_count = opt_od.size();
        group_slices.push_back(slice);

        out.indices.insert(out.indices.end(), opt_od.begin(), opt_od.end());
        if (has_mappings) {
            out.primitive_mappings.insert(out.primitive_mappings.end(), opt_od.size() / 3, pm);
        }
    }

    // Optimize vertex fetch order (reorders vertices and rewrites indices; triangle order and
    // primitive_mappings stay strictly 1-to-1 invariant!).
    out.vertices.resize(welded.vertices.size());
    size_t unique_after = meshopt_optimizeVertexFetch(
        out.vertices.data(),
        out.indices.data(),
        out.indices.size(),
        welded.vertices.data(),
        welded.vertices.size(),
        sizeof(ToolVertex));
    out.vertices.resize(unique_after);

    // Measure post-optimization vertex cache & overdraw metrics.
    auto vc_after = meshopt_analyzeVertexCache(
        out.indices.data(), out.indices.size(), out.vertices.size(), kVertexCacheSize, 0, 0);
    auto od_after = meshopt_analyzeOverdraw(
        out.indices.data(), out.indices.size(),
        &out.vertices[0].position.x, out.vertices.size(), sizeof(ToolVertex));

    stats.acmr_after = vc_after.acmr;
    stats.atvr_after = vc_after.atvr;
    stats.overdraw_after = od_after.overdraw;
    stats.vertex_count_after = out.vertices.size();
    stats.triangle_count_after = out.indices.size() / 3;

    // Build GPU meshlets & normal bounding cones per mapping group.
    for (const auto& slice : group_slices) {
        std::vector<uint32_t> grp_final(
            out.indices.begin() + static_cast<std::ptrdiff_t>(slice.index_offset),
            out.indices.begin() + static_cast<std::ptrdiff_t>(slice.index_offset + slice.index_count));
        AppendMeshletsForGroup(out, primitive_index, grp_final, slice.mapping, stats);
    }

    if (stats_out) *stats_out = std::move(stats);
    return out;
}

ToolMeshPrimitive SimplifyPrimitiveWithMeshopt(const ToolMeshPrimitive& src,
                                               float target_ratio,
                                               float target_error,
                                               bool lock_borders,
                                               uint32_t primitive_index,
                                               MeshOptimizationStats* stats_out) {
    if (src.vertices.empty() || src.indices.size() < 3 || src.indices.size() % 3 != 0) {
        if (stats_out) *stats_out = MeshOptimizationStats{};
        return src;
    }

    // Weld exact duplicates first so meshopt_simplify sees true edge connectivity.
    ToolMeshPrimitive welded = WeldDuplicateVertices(src);
    const size_t n_tris = welded.indices.size() / 3;
    const bool has_mappings = (welded.primitive_mappings.size() == n_tris);

    std::map<MappingGroupKey, std::vector<uint32_t>> grouped_indices;
    if (has_mappings) {
        for (size_t ti = 0; ti < n_tris; ++ti) {
            MappingGroupKey key = MakeMappingKey(welded.primitive_mappings[ti]);
            auto& dst = grouped_indices[key];
            dst.push_back(welded.indices[ti * 3 + 0]);
            dst.push_back(welded.indices[ti * 3 + 1]);
            dst.push_back(welded.indices[ti * 3 + 2]);
        }
    } else {
        grouped_indices[{0u, 0u, 0u, 0, 0, 0}] = welded.indices;
    }

    // Lock topological borders whenever road tile boundaries must be preserved OR
    // multiple part/material groups share edges inside the primitive.
    unsigned int simplify_options =
        (lock_borders || grouped_indices.size() > 1)
            ? static_cast<unsigned int>(meshopt_SimplifyLockBorder)
            : 0u;

    ToolMeshPrimitive simplified_prim;
    simplified_prim.name = src.name;
    simplified_prim.material_index = src.material_index;
    simplified_prim.has_vertex_color = src.has_vertex_color;
    simplified_prim.vertices = welded.vertices;

    for (const auto& kv : grouped_indices) {
        const auto& grp_idx = kv.second;
        const size_t grp_tris = grp_idx.size() / 3;
        ToolPrimitiveMapping pm = KeyToMapping(kv.first);

        std::vector<uint32_t> dst_idx;
        if (grp_tris >= 4 && target_ratio < 0.999f) {
            size_t target_tris = std::max<size_t>(
                1u, static_cast<size_t>(std::floor(static_cast<double>(grp_tris) * target_ratio)));
            size_t target_idx_count = target_tris * 3;

            dst_idx.resize(grp_idx.size());
            float result_error = 0.0f;
            size_t new_count = meshopt_simplify(
                dst_idx.data(),
                grp_idx.data(),
                grp_idx.size(),
                &welded.vertices[0].position.x,
                welded.vertices.size(),
                sizeof(ToolVertex),
                target_idx_count,
                target_error,
                simplify_options,
                &result_error);
            dst_idx.resize(new_count);
        }

        // Filter any degenerate triangle and fall back to original group if empty.
        std::vector<uint32_t> clean_idx;
        clean_idx.reserve(dst_idx.empty() ? grp_idx.size() : dst_idx.size());
        const auto& chosen = dst_idx.empty() ? grp_idx : dst_idx;
        for (size_t i = 0; i + 2 < chosen.size(); i += 3) {
            uint32_t i0 = chosen[i + 0];
            uint32_t i1 = chosen[i + 1];
            uint32_t i2 = chosen[i + 2];
            if (i0 == i1 || i1 == i2 || i2 == i0) continue;
            clean_idx.push_back(i0);
            clean_idx.push_back(i1);
            clean_idx.push_back(i2);
        }
        if (clean_idx.empty()) {
            clean_idx = grp_idx;
        }

        simplified_prim.indices.insert(simplified_prim.indices.end(),
                                       clean_idx.begin(), clean_idx.end());
        if (has_mappings) {
            simplified_prim.primitive_mappings.insert(
                simplified_prim.primitive_mappings.end(), clean_idx.size() / 3, pm);
        }
    }

    // Re-optimize vertex cache, overdraw, vertex fetch, and generate meshlets on the simplified LOD.
    return OptimizePrimitiveWithMeshopt(simplified_prim, primitive_index, stats_out);
}

AssetValidationResult ValidateToolScene(const ToolScene& scene,
                                        const AssetValidationOptions& opts) {
    AssetValidationResult res;
    res.asset_name = scene.asset_name;

    if (scene.unit != "meters") {
        res.error = "Invalid unit '" + scene.unit + "' (must be 'meters')";
        return res;
    }
    if (scene.coord_frame != "enu") {
        res.error = "Invalid coordinate frame '" + scene.coord_frame + "' (must be 'enu')";
        return res;
    }

    if (opts.enforce_naming) {
        auto nc = ValidateAssetNamingConvention(scene.asset_name);
        if (!nc.valid) {
            res.error = nc.error;
            return res;
        }
    }

    if (scene.primitives.empty()) {
        res.error = "Asset contains zero mesh primitives";
        return res;
    }

    size_t total_tris = 0;
    for (size_t pi = 0; pi < scene.primitives.size(); ++pi) {
        const auto& prim = scene.primitives[pi];
        if (prim.vertices.empty() || prim.indices.empty()) continue;
        if (prim.indices.size() % 3 != 0) {
            res.error = "Primitive " + std::to_string(pi) + " has non-triangle index count";
            return res;
        }
        size_t n_tris = prim.indices.size() / 3;
        total_tris += n_tris;

        if (opts.require_primitive_mappings) {
            if (prim.primitive_mappings.size() != n_tris) {
                res.error = "Primitive " + std::to_string(pi) + " ('" + prim.name +
                            "') missing primitive mappings: expected " + std::to_string(n_tris) +
                            ", got " + std::to_string(prim.primitive_mappings.size());
                return res;
            }
            for (size_t ti = 0; ti < n_tris; ++ti) {
                const auto& pm = prim.primitive_mappings[ti];
                if (pm.part_id == 0 || pm.material_id == 0 || pm.semantic_class_id == 0) {
                    res.error = "Primitive " + std::to_string(pi) + " triangle " + std::to_string(ti) +
                                " has incomplete (part_id, material_id, semantic_class_id) mapping";
                    return res;
                }
            }
        }

        for (size_t vi = 0; vi < prim.vertices.size(); ++vi) {
            const auto& v = prim.vertices[vi];
            if (!IsFiniteVec3(v.position) || !IsFiniteVec3(v.normal)) {
                res.error = "Non-finite vertex position or normal in primitive " + std::to_string(pi);
                return res;
            }
            float nlen = v.normal.Length();
            if (nlen < 0.5f || nlen > 1.5f) {
                res.error = "Non-unit normal in primitive " + std::to_string(pi) +
                            " vertex " + std::to_string(vi);
                return res;
            }
        }

        for (size_t ti = 0; ti < n_tris; ++ti) {
            uint32_t i0 = prim.indices[ti * 3 + 0];
            uint32_t i1 = prim.indices[ti * 3 + 1];
            uint32_t i2 = prim.indices[ti * 3 + 2];
            if (i0 >= prim.vertices.size() || i1 >= prim.vertices.size() || i2 >= prim.vertices.size()) {
                res.error = "Out-of-bounds triangle index in primitive " + std::to_string(pi);
                return res;
            }
            if (i0 == i1 || i1 == i2 || i2 == i0) {
                res.error = "Degenerate triangle (duplicate index) in primitive " + std::to_string(pi);
                return res;
            }
        }
    }

    if (total_tris == 0) {
        res.error = "Asset contains zero triangles";
        return res;
    }
    res.triangle_count = total_tris;

    if (opts.enforce_budget && !opts.category_key.empty()) {
        auto budget = LookupTriangleBudget(opts.category_key, opts.lod_level);
        if (budget) {
            res.triangle_budget = *budget;
            if (total_tris > *budget) {
                res.error = "Triangle budget exceeded for category '" + opts.category_key +
                            "' LOD" + std::to_string(opts.lod_level) + ": " +
                            std::to_string(total_tris) + " > " + std::to_string(*budget);
                return res;
            }
        }
    }

    res.ok = true;
    return res;
}

AssetValidationResult ValidateAssetFile(const std::string& glb_path,
                                        const AssetValidationOptions& opts,
                                        ToolScene* loaded_scene_out) {
    AssetValidationResult res;
    ToolScene scene;
    GlbReadOptions ropts;
    ropts.require_primitive_mappings = opts.require_primitive_mappings;
    ropts.allow_yup_conversion = true;

    std::string read_err;
    if (!ReadGltfOrGlb(glb_path, &scene, ropts, &read_err)) {
        res.error = read_err;
        return res;
    }

    res = ValidateToolScene(scene, opts);
    if (res.ok && loaded_scene_out) {
        *loaded_scene_out = std::move(scene);
    }
    return res;
}

CompiledMeshOutputs CompileMeshHierarchy(const ToolScene& src_scene,
                                         bool preserve_road_boundary_vertices) {
    CompiledMeshOutputs out;
    AssetValidationOptions vopts;
    vopts.enforce_naming = false;
    vopts.enforce_budget = false;
    vopts.require_primitive_mappings = true;
    auto vr = ValidateToolScene(src_scene, vopts);
    if (!vr.ok) {
        out.error = vr.error;
        return out;
    }

    // 1. Optimize LOD0 via meshoptimizer (vertex cache + overdraw + vertex fetch + meshlets)
    //    while preserving 100% of every triangle's (part_id, material_id, semantic_class_id).
    out.lod0 = src_scene;
    out.lod0.primitives.clear();
    out.lod0.primitives.reserve(src_scene.primitives.size());
    for (size_t pi = 0; pi < src_scene.primitives.size(); ++pi) {
        MeshOptimizationStats pstats;
        out.lod0.primitives.push_back(
            OptimizePrimitiveWithMeshopt(src_scene.primitives[pi], static_cast<uint32_t>(pi), &pstats));
        AccumulateSceneStats(out.lod0_stats, pstats);
    }

    // 2. Build LOD1 (~50% triangles) via meshopt_simplify grouped by (part_id, material_id, semantic)
    out.lod1 = src_scene;
    out.lod1.asset_name = src_scene.asset_name + "_LOD1";
    out.lod1.primitives.clear();
    out.lod1.primitives.reserve(src_scene.primitives.size());
    for (size_t pi = 0; pi < src_scene.primitives.size(); ++pi) {
        MeshOptimizationStats pstats;
        out.lod1.primitives.push_back(
            SimplifyPrimitiveWithMeshopt(src_scene.primitives[pi], 0.50f, 0.02f,
                                         preserve_road_boundary_vertices,
                                         static_cast<uint32_t>(pi), &pstats));
        AccumulateSceneStats(out.lod1_stats, pstats);
    }

    // 3. Build LOD2 (~25% triangles) via meshopt_simplify grouped by (part_id, material_id, semantic)
    out.lod2 = src_scene;
    out.lod2.asset_name = src_scene.asset_name + "_LOD2";
    out.lod2.primitives.clear();
    out.lod2.primitives.reserve(src_scene.primitives.size());
    for (size_t pi = 0; pi < src_scene.primitives.size(); ++pi) {
        MeshOptimizationStats pstats;
        out.lod2.primitives.push_back(
            SimplifyPrimitiveWithMeshopt(src_scene.primitives[pi], 0.25f, 0.05f,
                                         preserve_road_boundary_vertices,
                                         static_cast<uint32_t>(pi), &pstats));
        AccumulateSceneStats(out.lod2_stats, pstats);
    }

    // 4. Independent collision proxy & ranging proxy (built from optimized LOD0 geometry).
    out.collision_proxy = BuildCollisionProxyScene(out.lod0);
    out.ranging_proxy = BuildRangingProxyScene(out.lod0);

    // Strictly verify primitive mappings survived across every compiled output!
    for (const auto* s : {&out.lod0, &out.lod1, &out.lod2, &out.collision_proxy, &out.ranging_proxy}) {
        auto check = ValidateToolScene(*s, vopts);
        if (!check.ok) {
            out.error = "Post-compile mapping verification failed: " + check.error;
            return out;
        }
    }

    // Verify lossless mapping histogram preservation on LOD0!
    std::map<MappingGroupKey, size_t> src_counts, lod0_counts;
    for (const auto& p : src_scene.primitives) {
        for (const auto& pm : p.primitive_mappings) {
            src_counts[MakeMappingKey(pm)]++;
        }
    }
    for (const auto& p : out.lod0.primitives) {
        for (const auto& pm : p.primitive_mappings) {
            lod0_counts[MakeMappingKey(pm)]++;
        }
    }
    if (src_counts != lod0_counts) {
        out.error = "Post-compile LOD0 primitive mapping histogram mismatch after meshopt optimization";
        return out;
    }

    out.lod0_triangles = CountTriangles(out.lod0);
    out.lod1_triangles = CountTriangles(out.lod1);
    out.lod2_triangles = CountTriangles(out.lod2);
    out.collision_triangles = CountTriangles(out.collision_proxy);
    out.ranging_triangles = CountTriangles(out.ranging_proxy);
    out.ok = true;
    return out;
}

bool CompileSingleAssetToDir(const std::string& glb_path,
                             const std::string& out_dir,
                             const AssetValidationOptions& opts,
                             std::string* error_out) {
    ToolScene scene;
    auto vr = ValidateAssetFile(glb_path, opts, &scene);
    if (!vr.ok) {
        if (error_out) *error_out = vr.error;
        return false;
    }

    auto compiled = CompileMeshHierarchy(scene, false);
    if (!compiled.ok) {
        if (error_out) *error_out = compiled.error;
        return false;
    }

    std::error_code ec;
    fs::path root(out_dir);
    fs::create_directories(root, ec);
    if (ec) {
        if (error_out) *error_out = "Unable to create asset output dir: " + ec.message();
        return false;
    }

    std::string lod0_rel = "lod0.glb";
    std::string lod1_rel = "lod1.glb";
    std::string lod2_rel = "lod2.glb";
    std::string col_rel = "collision_proxy.glb";
    std::string rng_rel = "ranging_proxy.glb";

    if (!WriteGlb(compiled.lod0, (root / lod0_rel).string(), error_out)) return false;
    if (!WriteGlb(compiled.lod1, (root / lod1_rel).string(), error_out)) return false;
    if (!WriteGlb(compiled.lod2, (root / lod2_rel).string(), error_out)) return false;
    if (!WriteGlb(compiled.collision_proxy, (root / col_rel).string(), error_out)) return false;
    if (!WriteGlb(compiled.ranging_proxy, (root / rng_rel).string(), error_out)) return false;

    auto src_sha = ComputeFileSha256Hex(glb_path, error_out);
    auto lod0_sha = ComputeFileSha256Hex((root / lod0_rel).string(), error_out);
    auto lod1_sha = ComputeFileSha256Hex((root / lod1_rel).string(), error_out);
    auto lod2_sha = ComputeFileSha256Hex((root / lod2_rel).string(), error_out);
    auto col_sha = ComputeFileSha256Hex((root / col_rel).string(), error_out);
    auto rng_sha = ComputeFileSha256Hex((root / rng_rel).string(), error_out);
    if (!src_sha || !lod0_sha || !lod1_sha || !lod2_sha || !col_sha || !rng_sha) return false;

    nlohmann::json manifest = {
        {"schema_version", 1},
        {"compiler_version", "1.1.0"},
        {"meshoptimizer_version", MESHOPTIMIZER_VERSION},
        {"asset_id", scene.asset_name},
        {"source_sha256", *src_sha},
        {"unit", scene.unit},
        {"coord_frame", scene.coord_frame},
        {"lods", {
            {
                {"lod", 0},
                {"path", lod0_rel},
                {"triangles", compiled.lod0_triangles},
                {"sha256", *lod0_sha},
                {"meshopt", SerializeMeshOptStatsJson(compiled.lod0_stats)},
            },
            {
                {"lod", 1},
                {"path", lod1_rel},
                {"triangles", compiled.lod1_triangles},
                {"sha256", *lod1_sha},
                {"meshopt", SerializeMeshOptStatsJson(compiled.lod1_stats)},
            },
            {
                {"lod", 2},
                {"path", lod2_rel},
                {"triangles", compiled.lod2_triangles},
                {"sha256", *lod2_sha},
                {"meshopt", SerializeMeshOptStatsJson(compiled.lod2_stats)},
            },
        }},
        {"meshlets", {
            {"max_vertices", kMeshletMaxVertices},
            {"max_triangles", kMeshletMaxTriangles},
            {"lod0_meshlet_count", compiled.lod0_stats.meshlet_count},
            {"lod0_total_triangles", compiled.lod0_stats.total_meshlet_triangles},
            {"lod1_meshlet_count", compiled.lod1_stats.meshlet_count},
            {"lod2_meshlet_count", compiled.lod2_stats.meshlet_count},
            {"lod0_bounds", SerializeMeshOptStatsJson(compiled.lod0_stats)["meshlets"]},
        }},
        {"collision_proxy", {{"path", col_rel}, {"triangles", compiled.collision_triangles}, {"sha256", *col_sha}}},
        {"ranging_proxy", {{"path", rng_rel}, {"triangles", compiled.ranging_triangles}, {"sha256", *rng_sha}}},
        {"primitive_mappings_verified", true},
    };

    std::ofstream ofs(root / "compiled_asset.json");
    ofs << manifest.dump(2) << "\n";
    return ofs.good();
}

}  // namespace gs::tools
