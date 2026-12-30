#pragma once

#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/assets/mesh_asset.hpp"
#include "engine/core/interfaces/sim_interfaces.hpp"
#include "engine/core/math/math_types.hpp"
#include "engine/renderer/temporal_history.hpp"
#include "engine/renderer/vulkan_renderer.hpp"
#include "engine/rhi/vulkan/vulkan_context.hpp"
#include "sensors/camera/distortion/ray_lut.hpp"
#include "sensors/camera/isp/pixel_format.hpp"
#include "sensors/camera/models/camera_models.hpp"

namespace gs {

enum class PhotorealEnvPreset : uint8_t {
    kDaySunny = 0,
    kPostRainWet = 1,
    kSunsetGolden = 2,
    kNightRain = 3,
};

struct PhotorealEnvConfig {
    PhotorealEnvPreset preset = PhotorealEnvPreset::kDaySunny;
    float wetness = 0.0f;                 // [0, 1] road dampness & fBm water puddles
    Vec3f sun_dir{0.42f, 0.28f, 0.86f};   // Unit direction TO sun (ENU +Z up)
    Vec3f sun_color{1.0f, 0.96f, 0.90f};
    float sun_irradiance = 4.2f;
    float sun_angular_radius_rad = 0.016f;
    float sun_disk_scale = 1.0f;

    float exposure = 0.85f;               // Linear ISP exposure multiplier before ACES
    float hdri_exposure = 1.0f;           // HDRI sky radiance multiplier
    float hdri_rotation_rad = 0.0f;
    float fog_density = 0.0008f;          // Exponential aerial perspective extinction (1/m)
    Vec3f haze_color{0.68f, 0.78f, 0.92f};
    float emissive_boost = 1.0f;
    std::string hdri_path;                // Path to 2K equirectangular .hdr sky (empty = default)

    uint32_t spp = 4;                     // Path-tracing samples per pixel
    uint32_t max_bounces = 3;             // Multi-bounce path depth
    bool enable_denoiser = true;          // 3-pass Edge-Avoiding A-Trous bilateral wavelet denoiser
    bool enable_bloom = true;             // Separable HDR Bloom around sun / LED lights
    float bloom_threshold = 1.6f;
    float bloom_strength = 0.18f;
    float vignette_strength = 0.12f;

    bool enable_ddgi = true;              // Real 3-tier Vulkan compute DDGI irradiance probes
    uint32_t ddgi_rays_per_probe = 24;
    float ddgi_intensity = 0.65f;
    float ddgi_hysteresis = 0.82f;
    bool enable_procedural_road_markings = true;  // Legacy diorama markings; false for authored map tiles

    static PhotorealEnvConfig FromPreset(PhotorealEnvPreset preset,
                                         const std::string& asset_library_dir = "");
};

struct PhotorealMeshInput {
    uint32_t mesh_id = 0;
    MeshGeometry geometry;
    std::vector<MeshMaterialPbr> materials;

    PhotorealMeshInput() = default;
    PhotorealMeshInput(uint32_t id,
                       MeshGeometry geom,
                       std::vector<MeshMaterialPbr> mats = {})
        : mesh_id(id), geometry(std::move(geom)), materials(std::move(mats)) {}
};

struct PhotorealInstanceInput {
    uint32_t mesh_id = 0;
    uint32_t instance_id = 0;
    Transform3f transform = Transform3f::Identity();
    Vec3f scale{1.0f, 1.0f, 1.0f};
    uint32_t material_override = 0;        // 0 = use per-triangle PrimitiveMapping::material_id
    uint32_t semantic_override = 0;        // 0 = use per-triangle PrimitiveMapping::semantic_class_id
    Vec4f paint_tint_rgba{0.0f, 0.0f, 0.0f, 0.0f};  // a > 0 overrides/blends automotive clearcoat paint
    uint8_t mask = 0xFFu;
    Transform3f prev_transform = Transform3f::Identity();
    bool has_prev_transform = false;
};

struct ShutterConfig {
    bool enable_rolling_shutter = false;
    float row_readout_time_s = 0.0f;
    bool enable_motion_blur = false;
    float exposure_time_s = 0.0f;
    Transform3f t_world_cam_end = Transform3f::Identity();
    bool enable_auto_exposure = false;
    float ae_target_luma = 0.22f;
    float ae_adapt_speed = 0.35f;
    float frame_duration_s = 0.0f;         // Optional shutter window reference (0 = 1/30s default or rt+et)
    bool ae_group_lock = false;            // Optional cross-camera synchronized AE exposure lock
    std::string ae_group_id;               // Group key when ae_group_lock == true
};

struct MultiCamOverlapStats {
    uint64_t total_primary_rays = 0;
    uint64_t sharc_cache_hits = 0;
    uint64_t sharc_cache_misses = 0;
    double secondary_rays_saved_ratio = 0.0;
    uint32_t overlap_camera_pairs = 0;
    double total_suite_gpu_ms = 0.0;
};

struct PhotorealCameraView {
    std::string camera_id;
    CameraProjectionKind projection_kind = CameraProjectionKind::kPerspective;
    uint32_t width = 320;
    uint32_t height = 180;
    CameraIntrinsics intrinsics{};         // Used when projection_kind == kPerspective
    Vec4f brown_conrady_k{0.0f, 0.0f, 0.0f, 0.0f};  // (k1, k2, p1, p2)
    std::shared_ptr<const RayDirectionLut> ray_lut; // Used when projection_kind == kFisheye
    Transform3f t_world_cam = Transform3f::Identity();

    PixelFormat output_format = PixelFormat::kRGB24;
    ColorMatrix color_matrix = ColorMatrix::kBT709;
    ColorRange color_range = ColorRange::kFull;
    uint32_t frame_index = 0;

    bool readback_hdr = true;
    bool readback_raw_hdr = false;         // Optional pre-denoiser HDR readback for variance checks
    bool readback_depth = true;
    bool readback_normals = true;
    bool readback_ids = true;
    bool readback_motion_vectors = false;  // Optional screen-space motion vector readback
    bool readback_svgf_history_len = false; // Optional per-pixel SVGF temporal history length readback

    Transform3f prev_t_world_cam = Transform3f::Identity();
    bool has_prev_pose = false;
    bool enable_svgf = true;
    bool reset_temporal_history = false;
    bool enable_sharc = true;
    ShutterConfig shutter{};

    int64_t sim_timestamp_ns = -1;         // Optional simulation timestamp (deduplicates SHaRC aging)
    bool has_ego_pos = false;              // Optional shared ego world position for DDGI/SHaRC anchoring
    Vec3f ego_pos_world{0.0f, 0.0f, 0.0f};
};

struct PhotorealRenderOutput {
    bool ok = false;
    std::string message;
    uint32_t width = 0;
    uint32_t height = 0;

    PixelLayoutDescriptor color_layout{};
    std::vector<uint8_t> encoded_color;    // RGB24 / RGBA32 / NV12 / YUV420 from ACES ISP
    std::vector<Vec4f> hdr_color;          // Post-denoise (or raw) linear HDR RGBA
    std::vector<Vec4f> raw_hdr_color;      // Pre-denoiser linear HDR RGBA (when requested)
    std::vector<float> depth_m;            // Linear hit distance (m); 0.0 for sky / invalid
    std::vector<Vec3f> world_normals;      // World-space shading normal
    std::vector<uint32_t> instance_ids;    // Exact discrete instance_id (zero filtering)
    std::vector<uint32_t> material_ids;    // Exact discrete material_id (zero filtering)
    std::vector<uint32_t> semantic_ids;    // Exact discrete semantic_id (zero filtering)
    std::vector<Vec2f> motion_vectors;     // Screen-space pixel displacement (curr_px - prev_px)
    std::vector<float> svgf_history_len;   // Per-pixel SVGF temporal history length (when requested)
    float adapted_exposure = 0.0f;         // Effective linear exposure applied by ACES ISP

    std::array<double, static_cast<size_t>(GpuTimingStage::kCount)> stage_gpu_ms{};
    double total_gpu_ms = 0.0;
};

struct DdgiProbeData {
    Vec4f sh_dc{};
    Vec4f sh_x{};
    Vec4f sh_y{};
    Vec4f sh_z{};
};

struct PhotorealTextureStats {
    uint32_t pbr_slots_total = 8;
    uint32_t pbr_base_loaded_from_disk = 0;
    uint32_t pbr_normal_loaded_from_disk = 0;
    uint32_t pbr_rough_loaded_from_disk = 0;
    uint32_t max_pbr_texture_width = 0;
    uint32_t max_pbr_texture_height = 0;
    bool hdri_loaded_from_disk = false;
    uint32_t hdri_width = 0;
    uint32_t hdri_height = 0;
    std::string active_hdri_path;
};

// High-Level Photorealistic Vulkan 1.3 Path/Ray-Traced Renderer.
// Owns static triangle BLASes, dynamic TLAS, 2K CC0 PBR texture arrays, 2K HDRI sky,
// real 3-tier compute DDGI irradiance cascade, World-Space SHaRC radiance cache,
// per-camera isolated SVGF temporal denoiser, photoreal_pt.comp, and denoise_isp.comp.
class PhotorealVulkanRenderer {
public:
    static constexpr uint32_t kPbrTextureSlots = 8;
    static constexpr uint32_t kMaxBindlessTextures = 256;
    static constexpr uint32_t kDynamicMaterialBase = 32;
    static constexpr uint32_t kMaxDynamicMaterials = 256;
    static constexpr uint32_t kDdgiGridX = 8;
    static constexpr uint32_t kDdgiGridY = 8;
    static constexpr uint32_t kDdgiGridZ = 4;
    static constexpr uint32_t kDdgiProbesPerTier = kDdgiGridX * kDdgiGridY * kDdgiGridZ;
    static constexpr uint32_t kDdgiTotalProbes = kDdgiProbesPerTier * 3;
    static constexpr uint32_t kSharcCapacity = 262144u;

    PhotorealVulkanRenderer() = default;
    ~PhotorealVulkanRenderer();

    PhotorealVulkanRenderer(const PhotorealVulkanRenderer&) = delete;
    PhotorealVulkanRenderer& operator=(const PhotorealVulkanRenderer&) = delete;

    bool Initialize(VulkanContext* ctx,
                    const std::string& asset_library_dir = "",
                    const std::string& spv_dir = "",
                    std::string* error_out = nullptr);
    void Shutdown();

    bool IsInitialized() const { return initialized_; }

    // Configures lighting, wetness/puddles, HDRI sky, SPP, denoiser, bloom, and DDGI settings.
    bool SetEnvironment(const PhotorealEnvConfig& env, std::string* error_out = nullptr);
    const PhotorealEnvConfig& Environment() const { return env_; }
    void SetProceduralRoadMarkings(bool enable) { env_.enable_procedural_road_markings = enable; }
    void SetPbrSlotOrmPacked(uint32_t slot, bool is_orm);

    // Uploads static mesh BLASes (cached by mesh_id; unchanged meshes are not rebuilt)
    // and builds/updates the scene TLAS + per-instance descriptors.
    bool UploadSceneMeshesAndInstances(const std::vector<PhotorealMeshInput>& meshes,
                                       const std::vector<PhotorealInstanceInput>& instances,
                                       std::string* error_out = nullptr);

    // Updates dynamic instance transforms / paint tints / masks via TLAS rebuild/update
    // without touching static BLASes.
    bool UpdateInstances(const std::vector<PhotorealInstanceInput>& instances,
                         std::string* error_out = nullptr);

    // Explicitly clears/destroys the active TLAS (must be called before unloading the last BLAS).
    void ClearInstances();

    // Dispatches ddgi_update.comp on the real Vulkan TLAS for the ego-centered 3-tier cascade.
    bool UpdateDdgiProbes(const Vec3f& ego_pos_world,
                          bool force_reset = false,
                          double* out_gpu_ms = nullptr,
                          std::string* error_out = nullptr);

    // Renders a single Perspective or 190-deg Fisheye camera through photoreal_pt + SVGF + denoise_isp.
    bool RenderCamera(const PhotorealCameraView& view,
                      PhotorealRenderOutput& out,
                      std::string* error_out = nullptr);

    // Renders an overlapping multi-camera AV suite ordered narrow-FOV-first with intra-suite SHaRC sharing.
    bool RenderCameraSuite(const std::vector<PhotorealCameraView>& views,
                           std::vector<PhotorealRenderOutput>& outputs,
                           MultiCamOverlapStats* stats_out = nullptr,
                           std::string* error_out = nullptr);

    // Explicitly resets isolated per-camera SVGF temporal history (empty camera_id resets all cameras + SHaRC).
    void ResetTemporalHistory(const std::string& camera_id = "");
    void ResetSharcCache();

    // Reads back current 768 DDGI probes (3 tiers x 8x8x4) for telemetry & test verification.
    bool ReadbackDdgiProbes(std::vector<DdgiProbeData>& out_probes) const;

    // Diagnostic readback of SHaRC table occupancy & tombstone counts for tests/telemetry.
    bool ReadbackSharcDebugStats(uint32_t& out_occupied, uint32_t& out_tombstones) const;

    // Clean read-only Vulkan resource accessors for downstream streaming & ranging sensor modules.
    VulkanContext* Context() const { return vk_; }
    VkAccelerationStructureKHR TlasHandle() const { return tlas_; }
    VkBuffer VertexBuffer() const { return combined_vert_buf_.buffer; }
    VkBuffer IndexBuffer() const { return combined_idx_buf_.buffer; }
    VkBuffer TriMetaBuffer() const { return combined_tri_buf_.buffer; }
    VkBuffer InstanceDescBuffer() const { return inst_desc_buf_.buffer; }
    uint32_t ActiveInstanceCount() const { return tlas_instance_count_; }
    size_t ActiveBlasCount() const { return blas_map_.size(); }
    bool HasBlas(uint32_t mesh_id) const { return blas_map_.find(mesh_id) != blas_map_.end(); }

    // Destroys stale BLAS entries not present in keep_mesh_ids cleanly via VMA.
    bool UnloadUnusedMeshes(const std::vector<uint32_t>& keep_mesh_ids);

    // Uploads a block-compressed PBR texture (BC7 sRGB/UNORM or BC5 UNORM) into a PBR slot.
    // channel_kind: 0 = base color, 1 = normal, 2 = roughness/ORM.
    bool UploadCompressedPbrSlot(uint32_t slot,
                                 VkFormat format,
                                 uint32_t width,
                                 uint32_t height,
                                 uint32_t mip_levels,
                                 const std::vector<uint8_t>& compressed_data,
                                 const std::vector<size_t>& mip_offsets,
                                 int channel_kind /*0=base,1=normal,2=rough*/,
                                 std::string* error_out = nullptr);

    // Registers a per-asset glTF 2.0 PBR material (uploading its textures via single-path BC5/BC7
    // into the bindless texture array) and returns a dynamic material_id >= kDynamicMaterialBase (0 on error).
    uint32_t RegisterPbrMaterial(const MeshMaterialPbr& mat, std::string* error_out = nullptr);

    uint32_t BindlessTextureCount() const {
        return kPbrTextureSlots * 3u + static_cast<uint32_t>(extra_bindless_textures_.size());
    }
    uint32_t RegisteredMaterialCount() const {
        return static_cast<uint32_t>(pbr_materials_host_.size());
    }

    const PhotorealTextureStats& TextureStats() const { return tex_stats_; }
    const TemporalHistoryManager& TemporalHistory() const { return temporal_mgr_; }
    uint64_t BlasBuildCount() const { return blas_build_count_; }
    uint64_t TlasBuildCount() const { return tlas_build_count_; }
    uint64_t TlasUpdateCount() const { return tlas_update_count_; }
    uint64_t DdgiUpdateCount() const { return ddgi_update_count_; }
    uint64_t SharcAgeDispatchCount() const { return sharc_age_dispatch_count_; }
    uint64_t BatchSubmitCount() const { return batch_submit_count_; }
    uint64_t StagingAllocCount() const { return staging_alloc_count_; }
    uint64_t SceneDescUpdateCount() const { return scene_desc_update_count_; }
    uint64_t GeometryFullRebuildCount() const { return geometry_full_rebuild_count_; }
    uint64_t ArenaIncrementalUploadCount() const { return arena_incremental_upload_count_; }

    static bool SaveRgb24AsPpm(const std::string& path,
                               uint32_t width,
                               uint32_t height,
                               const std::vector<uint8_t>& rgb24,
                               std::string* error_out = nullptr);

private:
    static constexpr size_t kMaxPooledRenderTargets = 16;
    static constexpr size_t kMaxCachedRayLuts = 16;
    static constexpr uint32_t kMaxBatchedSuiteCameras = 16;

    // Coalescing free-list sub-allocator over element indices in DEVICE_LOCAL geometry arenas.
    struct FreeListArena {
        struct Range {
            uint32_t offset = 0;
            uint32_t count = 0;
        };
        uint32_t capacity = 0;
        uint32_t high_water = 0;
        std::vector<Range> free_ranges;

        void Reset(uint32_t initial_capacity = 0) {
            capacity = initial_capacity;
            high_water = 0;
            free_ranges.clear();
        }
        bool Allocate(uint32_t count, uint32_t& out_offset);
        void Free(uint32_t offset, uint32_t count);
    };

    struct DeferredDestroyItem {
        uint64_t retire_serial = 0;
        VkAccelerationStructureKHR accel = VK_NULL_HANDLE;
        std::vector<VulkanBuffer> buffers;
        uint32_t vert_offset = 0;
        uint32_t vert_count = 0;
        uint32_t idx_offset = 0;
        uint32_t idx_count = 0;
        uint32_t tri_offset = 0;
        uint32_t tri_count = 0;
    };

    struct alignas(16) GpuPbrMaterialEntry {
        std::array<float, 4> base_color_factor{1.0f, 1.0f, 1.0f, 1.0f};
        std::array<float, 4> emissive_alpha_cutoff{0.0f, 0.0f, 0.0f, 0.5f};
        std::array<float, 4> pbr_params{0.8f, 0.0f, 1.5f, 0.0f};
        std::array<uint32_t, 4> tex_indices{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
        std::array<uint32_t, 4> flags{0u, 0u, 0u, 0u};
    };
    static_assert(sizeof(GpuPbrMaterialEntry) == 80, "GpuPbrMaterialEntry std430 size mismatch");

    struct PackedVertex {
        std::array<float, 4> pos_u{};
        std::array<float, 4> norm_v{};
        std::array<float, 4> tangent_w{};
        std::array<float, 4> color{1.0f, 1.0f, 1.0f, 1.0f};
    };
    static_assert(sizeof(PackedVertex) == 64, "PackedVertex size mismatch");

    struct PackedTriMeta {
        uint32_t material_id = 1;
        uint32_t part_id = 0;
        uint32_t semantic_id = 0;
        uint32_t flags = 0;
    };
    static_assert(sizeof(PackedTriMeta) == 16, "PackedTriMeta size mismatch");

    struct BlasEntry {
        uint32_t mesh_id = 0;
        uint64_t geom_hash = 0;
        bool has_alpha_mask = false;
        VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
        VkDeviceAddress device_address = 0;
        VulkanBuffer as_buffer{};
        VulkanBuffer blas_vert_buf{};
        VulkanBuffer blas_idx_buf{};
        uint32_t combined_vert_offset = 0;
        uint32_t combined_vert_count = 0;
        uint32_t combined_idx_offset = 0;
        uint32_t combined_idx_count = 0;
        uint32_t combined_tri_offset = 0;
        uint32_t combined_tri_count = 0;
        bool arena_allocated = false;
        bool arena_uploaded = false;
        std::vector<PackedVertex> host_verts;
        std::vector<uint32_t> host_indices;
        std::vector<PackedTriMeta> host_tris;
    };

    struct RenderTargets {
        uint32_t width = 0;
        uint32_t height = 0;
        VulkanImage hdr_raw{};            // rgba16f (photoreal_pt output)
        VulkanImage hdr_ping{};           // rgba16f (A-Trous ping-pong, .a = variance)
        VulkanImage hdr_pong{};           // rgba16f (A-Trous ping-pong, .a = variance)
        VulkanImage bloom_h{};            // rgba16f (Bloom bright + H)
        VulkanImage bloom_v{};            // rgba16f (Bloom V)
        VulkanImage svgf_variance_hist{}; // rg16f   (transient per-frame SVGF variance + history_len)
        VulkanImage albedo{};             // rgba16f (denoiser guide)
        VulkanImage normal_depth{};       // rgba32f (xyz = normal, w = linear depth)
        VulkanImage ids{};                // rg32ui  (x = instance_id, y = mat | sem<<16)
        VulkanImage motion_vec{};         // rgba16f (xy = mv, z = expected_prev_depth)
        VulkanBuffer out_packed_buf{};    // DEVICE_LOCAL GPU-encoded RGBA32/RGB24/NV12/YUV420 output
        uint64_t lru_tick = 0;
    };

    // Persistent host-cached readback staging buffers per batched camera slot (zero steady-state allocs).
    struct ReadbackSlot {
        VulkanBuffer stg_packed{};
        VulkanBuffer stg_ae{};
        VulkanBuffer stg_hdr{};
        VulkanBuffer stg_raw_hdr{};
        VulkanBuffer stg_nd{};
        VulkanBuffer stg_ids{};
        VulkanBuffer stg_mv{};
        VulkanBuffer stg_vh{};
    };

    struct CachedRayLutBuffer {
        VulkanBuffer buf{};
        std::weak_ptr<const RayDirectionLut> lut_owner;
        RayLutKey lut_key{};
        size_t ray_count = 0;
        uint64_t lru_tick = 0;
    };

    struct CameraTemporalKey {
        std::string camera_id;
        uint32_t width = 0;
        uint32_t height = 0;
        CameraProjectionKind projection_kind = CameraProjectionKind::kPerspective;

        bool operator==(const CameraTemporalKey& o) const {
            return camera_id == o.camera_id &&
                   width == o.width &&
                   height == o.height &&
                   projection_kind == o.projection_kind;
        }
    };

    struct CameraTemporalKeyHash {
        size_t operator()(const CameraTemporalKey& k) const {
            size_t h = std::hash<std::string>{}(k.camera_id);
            h ^= std::hash<uint32_t>{}(k.width) + 0x9e3779b9u + (h << 6) + (h >> 2);
            h ^= std::hash<uint32_t>{}(k.height) + 0x9e3779b9u + (h << 6) + (h >> 2);
            h ^= std::hash<uint8_t>{}(static_cast<uint8_t>(k.projection_kind)) +
                 0x9e3779b9u + (h << 6) + (h >> 2);
            return h;
        }
    };

    struct CameraTemporalState {
        std::array<VulkanImage, 2> hdr{};          // rgba16f (rgb = temporal hdr, a = history_len)
        std::array<VulkanImage, 2> moments{};      // rg16f   (m1, m2)
        std::array<VulkanImage, 2> normal_depth{}; // rgba16f (xyz = normal, w = linear depth)
        std::array<VulkanImage, 2> ids{};          // r32ui   (packed inst16 | mat16<<16)
        uint32_t write_idx = 0;
        bool has_valid_history = false;
        uint64_t frame_count = 0;
        Transform3f last_t_world_cam = Transform3f::Identity();
        bool has_last_pose = false;
        float adapted_exposure = 0.0f;
        bool ae_initialized = false;
    };

    struct PreparedBatchCamera {
        const PhotorealCameraView* view = nullptr;
        PhotorealRenderOutput* out = nullptr;
        uint32_t slot = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        RenderTargets* rt = nullptr;
        CameraTemporalState* temp_state = nullptr;
        std::string cam_id;
        std::string ae_key;
        ViewHistoryKey vhk{};
        PixelLayoutDescriptor layout{};
        uint32_t gpu_pack_format = 0;  // 0=RGBA32, 1=RGB24, 2=NV12, 3=YUV420
        uint32_t color_flags = 3;
        bool gpu_direct_packed = false;
        VkDeviceSize packed_copy_bytes = 0;
        bool is_fisheye = false;
        bool reset_hist = false;
        uint32_t prev_idx = 0;
        uint32_t curr_idx = 0;
        float active_exposure = 1.0f;
        bool need_full_hdr_readback = false;
        bool need_strided_ae_copy = false;
        bool need_vh_readback = false;
        uint32_t ae_rows = 0;
        bool final_hdr_is_temporal = false;
        bool standalone_sharc_age = false;
        bool do_sharc_resolve_after = false;
        uint32_t ts_base = UINT32_MAX;
        uint64_t* out_primary_rays = nullptr;
        uint64_t* out_sharc_hits = nullptr;
        uint64_t* out_sharc_misses = nullptr;
    };

    bool CreateSamplers(std::string* error_out);
    bool LoadPbrTextureLibrary(std::string* error_out);
    bool LoadHdriTexture(const std::string& hdr_path, std::string* error_out);
    bool UploadImageRgba8Mipped(const uint8_t* rgba,
                                uint32_t width,
                                uint32_t height,
                                VulkanImage& out_img,
                                std::string* error_out,
                                int channel_kind = 0);
    bool UploadImageRgba32f(const float* rgba,
                            uint32_t width,
                            uint32_t height,
                            VulkanImage& out_img,
                            std::string* error_out);
    bool UploadBufferDeviceLocal(const void* data,
                                 VkDeviceSize bytes,
                                 VkBufferUsageFlags usage,
                                 VramCategory category,
                                 VulkanBuffer& dst,
                                 std::string* error_out);
    bool EnsureArenaBufferCapacity(VulkanBuffer& buf,
                                   uint32_t& capacity_elems,
                                   uint32_t elem_bytes,
                                   uint32_t required_elems,
                                   uint32_t active_high_water,
                                   std::string* error_out);
    bool EnsureHostCachedStaging(VulkanBuffer& buf,
                                 VkDeviceSize required_bytes,
                                 std::string* error_out);
    void FlushDeferredDestroys(bool force_all);
    bool EnsureCachedRayLutBuffer(const std::string& cam_id,
                                  const std::shared_ptr<const RayDirectionLut>& lut,
                                  VkBuffer& out_vk_buf,
                                  std::string* error_out);
    bool EvaluateCameraDiscontinuity(const PhotorealCameraView& view,
                                     const CameraTemporalState* st,
                                     const ViewHistoryKey& vhk,
                                     bool& out_reset_ddgi);

    bool CreatePipelines(const std::string& spv_dir, std::string* error_out);
    bool BuildBlasEntry(const PhotorealMeshInput& mesh, BlasEntry& out_entry, std::string* error_out);
    bool UploadCombinedSceneBuffers(std::string* error_out);
    RenderTargets* AcquireRenderTargets(uint32_t width, uint32_t height, std::string* error_out);
    void DestroyRenderTargets();
    void DestroyReadbackSlots();
    CameraTemporalState* EnsureCameraTemporalState(const CameraTemporalKey& key, std::string* error_out);
    void DestroyCameraTemporalStates();
    void DestroyTlas();
    void UpdateDdgiDescriptorSet();
    void UpdatePtDescriptorSetSlot(uint32_t slot,
                                   const RenderTargets& rt,
                                   VkBuffer ray_lut_buf,
                                   VkBuffer prev_inst_buf);
    void UpdateSharcResolveDescriptorSet();
    void UpdateSvgfDescriptorSetSlot(uint32_t slot,
                                     const RenderTargets& rt,
                                     const CameraTemporalState& st,
                                     uint32_t prev_idx,
                                     uint32_t curr_idx);
    void UpdateDenoiseDescriptorSet(const RenderTargets& rt,
                                    VkImageView in_hdr,
                                    VkImageView bloom_in,
                                    VkImageView out_hdr,
                                    VkBuffer out_packed_buf,
                                    VkImageView variance_view,
                                    VkDescriptorSet target_set);
    void RecordSharcResolve(VkCommandBuffer cmd, uint32_t mode);
    bool DispatchSharcResolve(uint32_t mode, double* out_gpu_ms, std::string* error_out);
    bool PrepareBatchCamera(const PhotorealCameraView& view,
                            PhotorealRenderOutput& out,
                            uint32_t slot,
                            const Vec3f* shared_sharc_ego,
                            bool in_suite,
                            uint64_t* out_primary_rays,
                            uint64_t* out_sharc_hits,
                            uint64_t* out_sharc_misses,
                            PreparedBatchCamera& prep,
                            std::string* error_out);
    void RecordBatchCamera(VkCommandBuffer cmd, const PreparedBatchCamera& prep);
    bool FinalizeBatchCamera(const PreparedBatchCamera& prep,
                             const std::vector<double>* all_ts_ns,
                             double fallback_wall_ms,
                             double ddgi_ms,
                             bool in_suite,
                             std::string* error_out);
    bool RenderCameraInternal(const PhotorealCameraView& view,
                              PhotorealRenderOutput& out,
                              const Vec3f* shared_sharc_ego,
                              bool in_suite,
                              uint64_t* out_primary_rays,
                              uint64_t* out_sharc_hits,
                              uint64_t* out_sharc_misses,
                              std::string* error_out);

    VulkanContext* vk_ = nullptr;
    bool initialized_ = false;
    std::string asset_library_dir_;
    PhotorealEnvConfig env_{};
    PhotorealTextureStats tex_stats_{};
    uint32_t base_srgb_mask_ = 0;
    uint32_t normal_bc5_mask_ = 0;
    uint32_t rough_orm_mask_ = 0;

    // Reusable command buffer & fence + submission serial for deferred destruction.
    VkCommandBuffer render_cmd_ = VK_NULL_HANDLE;
    VkFence render_fence_ = VK_NULL_HANDLE;
    uint64_t submit_serial_ = 0;
    std::vector<DeferredDestroyItem> deferred_destroys_;

    // Samplers & CC0 PBR / HDRI textures.
    VkSampler pbr_sampler_ = VK_NULL_HANDLE;
    VkSampler hdri_sampler_ = VK_NULL_HANDLE;
    uint32_t EnsureBindlessTexture(const MeshTextureRef& ref, int channel_kind /*0=base,1=normal,2=orm,3=emissive*/);
    bool SyncBindlessBuffers(std::string* error_out);

    std::array<VulkanImage, kPbrTextureSlots> tex_base_{};
    std::array<VulkanImage, kPbrTextureSlots> tex_normal_{};
    std::array<VulkanImage, kPbrTextureSlots> tex_rough_{};
    std::vector<VulkanImage> extra_bindless_textures_;
    std::unordered_map<std::string, uint32_t> bindless_tex_cache_;
    std::array<uint32_t, kMaxBindlessTextures> tex_flags_host_{};
    std::vector<GpuPbrMaterialEntry> pbr_materials_host_;
    bool pbr_materials_dirty_ = true;
    VulkanImage tex_hdri_{};

    // Pipelines & Descriptor sets.
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout ddgi_dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout ddgi_pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline ddgi_pipe_ = VK_NULL_HANDLE;
    VkDescriptorSet ddgi_ds_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout pt_dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout pt_pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline pt_pipe_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, kMaxBatchedSuiteCameras> pt_ds_slots_{};
    std::array<uint64_t, kMaxBatchedSuiteCameras> pt_ds_scene_epoch_{};
    uint64_t scene_desc_epoch_ = 1;

    VkDescriptorSetLayout sharc_resolve_dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout sharc_resolve_pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline sharc_resolve_pipe_ = VK_NULL_HANDLE;
    VkDescriptorSet sharc_resolve_ds_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout svgf_dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout svgf_pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline svgf_pipe_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, kMaxBatchedSuiteCameras> svgf_ds_slots_{};

    VkDescriptorSetLayout denoise_dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout denoise_pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline denoise_pipe_ = VK_NULL_HANDLE;
    // Per-slot 6 pre-allocated descriptor sets for the multi-pass denoiser + bloom + ISP chain:
    // [0] A-Trous step 1 (raw/temporal -> ping)
    // [1] A-Trous step 2 (ping -> pong)
    // [2] A-Trous step 4 (pong -> ping, remodulates crisp primary albedo)
    // [3] Bloom H (denoised -> bloom_h)
    // [4] Bloom V (bloom_h -> bloom_v)
    // [5] ACES ISP (denoised + bloom_v -> out_packed_buf)
    std::array<std::array<VkDescriptorSet, 6>, kMaxBatchedSuiteCameras> denoise_ds_slots_{};

    // Scene BLAS/TLAS & Free-List Sub-Allocated GPU Geometry Arenas.
    std::unordered_map<uint32_t, BlasEntry> blas_map_;
    std::unordered_map<uint32_t, Mat4f> last_instance_model_mats_;
    std::vector<uint32_t> current_instance_ids_;
    std::vector<Mat4f> current_instance_model_mats_;
    std::vector<Mat4f> explicit_prev_instance_mats_;
    std::vector<bool> has_explicit_prev_mat_;
    std::unordered_map<std::string, std::unordered_map<uint32_t, Mat4f>> camera_prev_instance_mats_;
    bool combined_geom_dirty_ = true;

    FreeListArena vert_arena_{};
    FreeListArena idx_arena_{};
    FreeListArena tri_arena_{};
    uint32_t combined_vert_cap_ = 0;
    uint32_t combined_idx_cap_ = 0;
    uint32_t combined_tri_cap_ = 0;

    VkAccelerationStructureKHR tlas_ = VK_NULL_HANDLE;
    VulkanBuffer tlas_buf_{};
    VulkanBuffer tlas_insts_buf_{};
    VulkanBuffer tlas_scratch_buf_{};
    uint32_t tlas_instance_count_ = 0;
    VkDeviceSize tlas_update_scratch_size_ = 0;

    VulkanBuffer combined_vert_buf_{};
    VulkanBuffer combined_idx_buf_{};
    VulkanBuffer combined_tri_buf_{};
    VulkanBuffer inst_desc_buf_{};
    std::array<VulkanBuffer, kMaxBatchedSuiteCameras> prev_inst_mat_slots_{};
    VulkanBuffer dummy_ray_lut_buf_{};
    std::unordered_map<std::string, CachedRayLutBuffer> ray_lut_cache_;
    uint64_t ray_lut_lru_tick_ = 0;

    VulkanBuffer ddgi_ubo_buf_{};
    VulkanBuffer ddgi_probe_buf_{};
    VulkanBuffer ddgi_readback_stg_{};
    VulkanBuffer pt_ubo_buf_{};
    VkDeviceSize pt_ubo_stride_ = 0;
    VulkanBuffer sharc_accum_buf_{};
    VulkanBuffer sharc_resolved_buf_{};
    VulkanBuffer sharc_stats_buf_{};
    VkDeviceSize sharc_stats_stride_ = 0;
    VulkanBuffer pbr_material_buf_{};
    VulkanBuffer tex_flags_buf_{};

    std::unordered_map<uint64_t, std::unique_ptr<RenderTargets>> targets_pool_;
    uint64_t targets_pool_lru_tick_ = 0;
    std::array<ReadbackSlot, kMaxBatchedSuiteCameras> readback_slots_{};
    std::unordered_map<CameraTemporalKey, CameraTemporalState, CameraTemporalKeyHash>
        camera_temporal_states_;
    std::unordered_map<std::string, float> camera_ae_exposure_;
    TemporalHistoryManager temporal_mgr_{};
    bool sharc_dirty_reset_ = true;

    // DDGI state.
    bool ddgi_valid_ = false;
    Vec3f ddgi_last_ego_{0.0f, 0.0f, 0.0f};
    std::array<Vec4f, 3> ddgi_tier_origin_{};
    std::array<Vec4f, 3> ddgi_tier_spacing_{};
    std::array<std::array<int32_t, 3>, 3> ddgi_scroll_offset_{};
    uint64_t ddgi_last_updated_scene_epoch_ = UINT64_MAX;

    // Frame / SHaRC aging deduplication & counters.
    uint64_t scene_epoch_ = 0;
    int64_t sharc_last_aged_sim_time_ns_ = -2;
    uint64_t sharc_last_aged_scene_epoch_ = UINT64_MAX;
    uint32_t sharc_last_aged_frame_index_ = UINT32_MAX;
    std::string sharc_last_aged_cam_id_;

    uint64_t blas_build_count_ = 0;
    uint64_t tlas_build_count_ = 0;
    uint64_t tlas_update_count_ = 0;
    uint64_t ddgi_update_count_ = 0;
    uint64_t sharc_age_dispatch_count_ = 0;
    uint64_t batch_submit_count_ = 0;
    uint64_t staging_alloc_count_ = 0;
    uint64_t scene_desc_update_count_ = 0;
    uint64_t geometry_full_rebuild_count_ = 0;
    uint64_t arena_incremental_upload_count_ = 0;
    uint64_t last_tlas_gpu_ns_ = 0;
};

}  // namespace gs
