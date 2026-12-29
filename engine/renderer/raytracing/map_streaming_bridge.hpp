#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/assets/bc_codec.hpp"
#include "engine/assets/mesh_asset.hpp"
#include "engine/core/math/math_types.hpp"
#include "engine/renderer/raytracing/photoreal_vulkan_renderer.hpp"
#include "engine/streaming/chunk_streamer.hpp"

namespace gs {

struct StreamingBridgeConfig {
    StreamingConfig streaming{};
    uint32_t chunk_mesh_id_base = 100000u;
    uint32_t chunk_instance_id_base = 100000u;
    bool load_gstex_textures = true;
    bool allow_candidate_maps = true;
    bool use_lod_for_far_hlod = true;
};

struct StreamingBridgeStats {
    size_t manifest_chunks = 0;
    size_t loaded_chunks = 0;            // Currently published chunks
    size_t active_blas_meshes = 0;       // Active chunk meshes resident in bridge/TLAS
    size_t evicted_chunks = 0;           // Cumulative chunks retired & unloaded
    size_t total_chunk_loads = 0;        // Cumulative successful chunk loads
    size_t cancelled_prefetches = 0;     // Cumulative cancelled prefetches before publish
    size_t failed_chunk_loads = 0;       // Explicit offline chunk load failures

    // Per-tier counts across manifest chunks on latest Update()
    size_t core_chunks = 0;
    size_t active_tier_chunks = 0;
    size_t preload_chunks = 0;
    size_t far_hlod_chunks = 0;
    size_t release_chunks = 0;

    // .gstex BC5/BC7 compressed texture telemetry
    size_t loaded_gstex_count = 0;
    size_t uploaded_gstex_count = 0;
    uint64_t compressed_texture_bytes = 0;
    uint64_t uncompressed_equivalent_bytes = 0;

    // Acceleration structure counters from attached PhotorealVulkanRenderer
    uint64_t renderer_blas_builds = 0;
    uint64_t renderer_tlas_builds = 0;
};

struct StreamingBridgeStepReport {
    bool ok = false;
    std::string error;
    StreamingUpdateReport streamer_report;
    std::vector<ChunkId> newly_cpu_loaded;
    std::vector<ChunkId> newly_published;
    std::vector<ChunkId> newly_evicted;
    std::vector<uint32_t> newly_evicted_mesh_ids;
    bool renderer_synced = false;
};

// Bridges offline standalone map.json packages + 5-tier ChunkStreamer (Core/Active/Preload/
// FarHlod/Release with velocity/route lookahead) + BC5/BC7 .gstex textures to
// PhotorealVulkanRenderer BLAS/TLAS updates.
class MapStreamingSceneBridge {
public:
    explicit MapStreamingSceneBridge(PhotorealVulkanRenderer* renderer = nullptr,
                                     StreamingBridgeConfig config = {});

    void AttachRenderer(PhotorealVulkanRenderer* renderer);

    // Load & verify an offline map.json package (or builtin/straight_road_v1),
    // bind ChunkStreamer to its chunks, and load bundled .gstex BC5/BC7 textures.
    bool LoadMapPackage(const std::string& map_package_ref,
                        const std::string& base_dir = "",
                        const std::string& expected_map_version = "",
                        std::string* error_out = nullptr);

    // Advance 5-tier streaming lifecycle for one snapshot boundary:
    //   Requested -> CpuReady -> GpuReady -> Published -> Retired -> Unloaded
    // Incrementally uploads newly resident chunk BLASes and refreshes TLAS instances.
    StreamingBridgeStepReport Update(const std::vector<StreamingViewpoint>& viewpoints,
                                     uint64_t snapshot_version = 1,
                                     const std::vector<PhotorealInstanceInput>& dynamic_instances = {});

    // Convenience helper for a single ego viewpoint with velocity lookahead
    // (default 5.0 s, e.g. 120 km/h * 5 s = 166.67 m).
    StreamingBridgeStepReport UpdateForEgo(const Vec3d& ego_pos_enu,
                                           const Vec3f& ego_vel_mps,
                                           uint64_t snapshot_version = 1,
                                           float lookahead_s = 5.0f,
                                           const std::vector<PhotorealInstanceInput>& dynamic_instances = {});

    void Reset();

    bool IsMapLoaded() const { return map_loaded_; }
    const MapPackageManifest& Manifest() const { return manifest_; }
    const ChunkStreamer& Streamer() const { return streamer_; }
    const StreamingBridgeStats& Stats() const { return stats_; }
    const std::unordered_map<std::string, GsTexImage>& LoadedTextures() const { return loaded_textures_; }

    bool HasActiveChunk(const ChunkId& id) const;
    std::optional<uint32_t> MeshIdForChunk(const ChunkId& id) const;
    std::vector<uint32_t> ActiveMeshIds() const;
    const std::vector<uint32_t>& LastEvictedMeshIds() const { return last_evicted_mesh_ids_; }
    std::vector<PhotorealInstanceInput> ActiveChunkInstances() const;

private:
    struct ChunkAssetSpec {
        ChunkId id{};
        std::string chunk_name;
        uint32_t mesh_id = 0;
        uint32_t instance_id = 0;
        std::string visual_lod0_path;
        std::string visual_lod1_path;
        std::string visual_lod2_path;
        std::string sha256;
        Aabb3f bounds{};
    };

    struct LoadedChunkData {
        ChunkId id{};
        uint32_t mesh_id = 0;
        uint32_t instance_id = 0;
        uint32_t loaded_lod = 0;
        uint64_t request_generation = 0;
        MeshGeometry geometry;
        std::vector<MeshMaterialPbr> materials;
        bool uploaded_to_renderer = false;
    };

    bool LoadBundledGsTexTextures(std::string* error_out);
    void UploadLoadedTexturesToRenderer();
    std::optional<MeshGeometry> LoadChunkGeometry(const ChunkAssetSpec& spec,
                                                  ResidencyTier tier,
                                                  uint32_t& out_lod_level,
                                                  std::vector<MeshMaterialPbr>* out_materials,
                                                  std::string* error_out) const;
    void RefreshStats();

    PhotorealVulkanRenderer* renderer_ = nullptr;
    StreamingBridgeConfig config_{};
    ChunkStreamer streamer_;
    MapPackageManifest manifest_{};
    bool map_loaded_ = false;

    std::map<ChunkId, ChunkAssetSpec> chunk_specs_;
    std::map<ChunkId, LoadedChunkData> staged_chunks_;   // CpuReady / GpuReady
    std::map<ChunkId, LoadedChunkData> active_chunks_;   // Published
    std::unordered_map<std::string, GsTexImage> loaded_textures_;
    std::vector<uint32_t> last_evicted_mesh_ids_;
    StreamingBridgeStats stats_{};
};

}  // namespace gs
