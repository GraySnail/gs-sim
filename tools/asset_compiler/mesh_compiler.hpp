#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "tools/common/glb_io.hpp"

namespace gs::tools {

struct AssetValidationOptions {
    std::string category_key;       // Optional budget table key (e.g. "sedan", "road", "building")
    uint32_t lod_level = 0;
    bool enforce_naming = true;
    bool enforce_budget = true;
    bool require_primitive_mappings = true;
};

struct AssetValidationResult {
    bool ok = false;
    std::string error;
    size_t triangle_count = 0;
    uint32_t triangle_budget = 0;
    std::string asset_name;
    std::vector<std::string> warnings;
};

struct MeshletBoundsInfo {
    uint32_t primitive_index = 0;
    uint32_t vertex_offset = 0;
    uint32_t triangle_offset = 0;
    uint32_t vertex_count = 0;
    uint32_t triangle_count = 0;
    float center[3] = {0.0f, 0.0f, 0.0f};
    float radius = 0.0f;
    float cone_apex[3] = {0.0f, 0.0f, 0.0f};
    float cone_axis[3] = {0.0f, 0.0f, 0.0f};
    float cone_cutoff = 1.0f;
    int8_t cone_axis_s8[3] = {0, 0, 0};
    int8_t cone_cutoff_s8 = 127;
    uint32_t part_id = 0;
    uint32_t material_id = 0;
    uint32_t semantic_class_id = 0;
};

struct MeshOptimizationStats {
    float acmr_before = 0.0f;
    float acmr_after = 0.0f;
    float atvr_before = 0.0f;
    float atvr_after = 0.0f;
    float overdraw_before = 0.0f;
    float overdraw_after = 0.0f;
    size_t vertex_count_before = 0;
    size_t vertex_count_after = 0;
    size_t triangle_count_before = 0;
    size_t triangle_count_after = 0;
    size_t meshlet_count = 0;
    size_t total_meshlet_triangles = 0;
    std::vector<MeshletBoundsInfo> meshlets;
};

struct CompiledMeshOutputs {
    bool ok = false;
    std::string error;
    ToolScene lod0;
    ToolScene lod1;
    ToolScene lod2;
    ToolScene collision_proxy;
    ToolScene ranging_proxy;
    size_t lod0_triangles = 0;
    size_t lod1_triangles = 0;
    size_t lod2_triangles = 0;
    size_t collision_triangles = 0;
    size_t ranging_triangles = 0;
    MeshOptimizationStats lod0_stats;
    MeshOptimizationStats lod1_stats;
    MeshOptimizationStats lod2_stats;
};

AssetValidationResult ValidateToolScene(const ToolScene& scene,
                                        const AssetValidationOptions& opts = {});

AssetValidationResult ValidateAssetFile(const std::string& glb_path,
                                        const AssetValidationOptions& opts = {},
                                        ToolScene* loaded_scene_out = nullptr);

// Runs meshoptimizer vertex-cache, overdraw, and vertex-fetch optimization plus meshlet
// clustering & bounding cone generation while strictly preserving per-triangle primitive mappings.
ToolMeshPrimitive OptimizePrimitiveWithMeshopt(const ToolMeshPrimitive& src,
                                               uint32_t primitive_index,
                                               MeshOptimizationStats* stats_out = nullptr);

// Runs meshoptimizer simplification within each (part_id, material_id, semantic_class_id) group
// so part/material boundaries and tile seam borders are strictly preserved.
ToolMeshPrimitive SimplifyPrimitiveWithMeshopt(const ToolMeshPrimitive& src,
                                               float target_ratio,
                                               float target_error,
                                               bool lock_borders,
                                               uint32_t primitive_index,
                                               MeshOptimizationStats* stats_out = nullptr);

// Compiles LOD0 (meshopt optimized + meshlets), LOD1, LOD2 (meshopt simplified within part/material
// groups), independent collision proxy, and independent ranging proxy while strictly preserving
// every triangle's (part_id, material_id, semantic_class_id) mapping.
CompiledMeshOutputs CompileMeshHierarchy(const ToolScene& src_scene,
                                         bool preserve_road_boundary_vertices = true);

// Compiles a single glTF/GLB asset to out_dir with LOD0/LOD1/LOD2, meshlet metadata,
// optimization stats, manifest & SHA-256 digests.
bool CompileSingleAssetToDir(const std::string& glb_path,
                             const std::string& out_dir,
                             const AssetValidationOptions& opts,
                             std::string* error_out = nullptr);

}  // namespace gs::tools
