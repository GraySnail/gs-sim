#pragma once

#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <functional>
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
#include "engine/rhi/vulkan/vulkan_external_interop.hpp"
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

enum class AnalyticLightType : uint32_t {
    kPoint = 0,
    kHeadlight = 1,
    kTaillight = 2,
    kStreetlight = 3,
    kTunnel = 4,
    kTrafficSignal = 5,
};

struct PhotorealAnalyticLight {
    Vec3f position{0.0f, 0.0f, 0.0f};
    float range_m = 40.0f;
    Vec3f direction{1.0f, 0.0f, 0.0f};
    AnalyticLightType type = AnalyticLightType::kPoint;
    Vec3f color{1.0f, 1.0f, 1.0f};
    float intensity = 10.0f;
    float inner_cone_rad = 0.35f;         // Spotlight inner half-angle (rad)
    float outer_cone_rad = 0.65f;         // Spotlight outer half-angle (rad)
    float source_radius_m = 0.12f;        // Physical emitter radius for soft falloff & shadow offset
    uint32_t flags = 0u;
};

struct IspSim2RealConfig {
    bool enable = false;                  // Default false so existing golden tests remain deterministic
    Vec3f white_balance_gains{1.0f, 1.0f, 1.0f};
    std::array<float, 9> ccm{1.0f, 0.0f, 0.0f,
                             0.0f, 1.0f, 0.0f,
                             0.0f, 0.0f, 1.0f};
    float shot_noise_scale = 0.0f;        // Photon shot noise std coefficient (sigma ~ scale * sqrt(signal))
    float read_noise_std = 0.0f;          // Additive Gaussian readout / dark-current noise std
    float chromatic_aberration_px = 0.0f; // Lateral R/B chromatic aberration shift at image corners (px)
    float starburst_strength = 0.0f;      // 6-point diffraction starburst intensity on bright headlights/sun
    float lens_droplet_strength = 0.0f;   // Wet-weather lens droplet refraction/blur strength [0, 1]
};

struct ExternalExportBufferInfo {
    std::string camera_id;
    uint32_t width = 0;
    uint32_t height = 0;
    PixelFormat format = PixelFormat::kRGB24;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize size_bytes = 0;
    int opaque_fd = -1;                   // Borrowed POSIX OPAQUE_FD owned by renderer's RenderTargets
    uint64_t frame_index = 0;
};

using ExternalExportHook = std::function<void(const ExternalExportBufferInfo&)>;

struct CompressedPbrUploadDesc {
    uint32_t slot = 0;
    VkFormat format = VK_FORMAT_BC7_UNORM_BLOCK;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mip_levels = 1;
    const std::vector<uint8_t>* compressed_data = nullptr;
    std::vector<size_t> mip_offsets;
    int channel_kind = 0;                 // 0 = base, 1 = normal, 2 = rough/ORM
    bool is_orm_packed = false;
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
    Vec3f linear_velocity_mps{0.0f, 0.0f, 0.0f};    // World-space linear velocity for intra-frame RS/MB skew
    Vec3f angular_velocity_rps{0.0f, 0.0f, 0.0f};   // World-space angular velocity (rad/s) for RS/MB skew
};

struct ShutterConfig {
    bool enable_rolling_shutter = false;
    float row_readout_time_s = 0.0f;       // Per-row readout time (s); total = row_readout_time_s * height
    bool enable_motion_blur = false;
    float exposure_time_s = 0.0f;
    Transform3f t_world_cam_end = Transform3f::Identity();
    bool enable_auto_exposure = false;
    float ae_target_luma = 0.22f;
    float ae_adapt_speed = 0.35f;
    float frame_duration_s = 0.0f;         // Optional shutter window reference (0 = end pose already at readout end)
    bool ae_group_lock = false;            // Optional cross-camera synchronized AE exposure lock
    std::string ae_group_id;               // Group key when ae_group_lock == true
    float frame_readout_time_s = 0.0f;     // Explicit total frame readout time (s); overrides row_readout_time_s * H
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

    IspSim2RealConfig isp_sim2real{};      // Optional physical Sim2Real ISP noise/WB/CCM/CA/starburst/droplets
    bool enable_external_memory_export = false;  // Allocate OPAQUE_FD exportable packed output buffer
    bool skip_host_readback = false;             // When external export is active, skip PCIe staging copy & CPU memcpy
    bool use_pooled_color_buffer = false;        // Populate pooled_encoded_color from pre-faulted host pool (0 page faults)
};

struct PhotorealRenderOutput {
    bool ok = false;
    std::string message;
    uint32_t width = 0;
    uint32_t height = 0;

    PixelLayoutDescriptor color_layout{};
    std::vector<uint8_t> encoded_color;    // RGB24 / RGBA32 / NV12 / YUV420 from ACES ISP
    std::shared_ptr<std::vector<uint8_t>> pooled_encoded_color;  // Pre-faulted pooled color buffer (when requested)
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
    int exported_packed_fd = -1;           // Valid OPAQUE_FD when enable_external_memory_export == true

    std::array<double, static_cast<size_t>(GpuTimingStage::kCount)> stage_gpu_ms{};
    double total_gpu_ms = 0.0;

    const uint8_t* ColorData() const noexcept {
        if (pooled_encoded_color && !pooled_encoded_color->empty()) {
            return pooled_encoded_color->data();
        }
        return encoded_color.empty() ? nullptr : encoded_color.data();
    }
    size_t ColorSize() const noexcept {
        if (pooled_encoded_color && !pooled_encoded_color->empty()) {
            return pooled_encoded_color->size();
        }
        return encoded_color.size();
    }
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
// ReSTIR DI analytic multi-light solver, diffuse/specular split SVGF temporal denoiser,
// 2-frame in-flight pipelining, photoreal_pt.comp, and denoise_isp.comp.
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
    static constexpr uint32_t kMaxFramesInFlight = 2u;

    PhotorealVulkanRenderer();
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

    // Analytic multi-light control for ReSTIR DI (night headlights, taillights, streetlamps, tunnels).
    void SetAnalyticLights(const std::vector<PhotorealAnalyticLight>& lights);
    void ClearAnalyticLights();
    void SetAutoGenerateVehicleLights(bool enable);
    uint32_t ActiveAnalyticLightCount() const { return active_analytic_light_count_; }

    // Optional hook invoked after GPU completion when enable_external_memory_export is set on a view.
    void SetExternalExportHook(ExternalExportHook hook) { external_export_hook_ = std::move(hook); }

    // Uploads static mesh BLASes (cached by mesh_id; unchanged meshes are not rebuilt)
    // and builds/updates the scene TLAS + per-instance descriptors.
    bool UploadSceneMeshesAndInstances(const std::vector<PhotorealMeshInput>& meshes,
                                       const std::vector<PhotorealInstanceInput>& instances,
                                       std::string* error_out = nullptr);

    // Updates dynamic instance transforms / velocities / paint tints / masks via TLAS rebuild/update
    // without touching static BLASes. When defer_gpu_build == true, the TLAS build/update is recorded
    // into the next RenderCamera / RenderCameraSuite command buffer to eliminate an extra vkQueueSubmit.
    bool UpdateInstances(const std::vector<PhotorealInstanceInput>& instances,
                         std::string* error_out = nullptr,
                         bool defer_gpu_build = false);

    // Explicitly executes any deferred TLAS build/update (e.g. before standalone GPU LiDAR/Radar).
    bool FlushPendingTlasBuild(std::string* error_out = nullptr);
    bool HasPendingTlasBuild() const { return pending_tlas_build_.pending; }

    // Explicitly clears/destroys the active TLAS via deferred zero-stall retirement.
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
    // Explicitly releases and retires temporal history GPU images for a removed camera (zero stall).
    void ReleaseCameraTemporalState(const std::string& camera_id);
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
    size_t CameraTemporalStateCount() const { return camera_temporal_states_.size(); }

    // Destroys stale BLAS entries not present in keep_mesh_ids cleanly via deferred retirement & recycles materials.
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

    // Batched upload of multiple block-compressed PBR slots in a SINGLE GPU submission (zero per-texture stalls).
    bool UploadCompressedPbrSlotsBatch(const std::vector<CompressedPbrUploadDesc>& uploads,
                                       size_t* out_uploaded_count = nullptr,
                                       std::string* error_out = nullptr);

    // Registers a per-asset glTF 2.0 PBR material (uploading its textures via single-path BC5/BC7
    // into the bindless texture array) and returns a dynamic material_id >= kDynamicMaterialBase (0 on error).
    uint32_t RegisterPbrMaterial(const MeshMaterialPbr& mat, std::string* error_out = nullptr);

    uint32_t BindlessTextureCount() const {
        return kPbrTextureSlots * 3u + active_extra_bindless_count_;
    }
    uint32_t RegisteredMaterialCount() const {
        return kDynamicMaterialBase + active_dyn_material_count_;
    }

    const PhotorealTextureStats& TextureStats() const { return tex_stats_; }
    const TemporalHistoryManager& TemporalHistory() const { return temporal_mgr_; }
    uint64_t BlasBuildCount() const { return blas_build_count_; }
    uint64_t TlasBuildCount() const { return tlas_build_count_; }
    uint64_t TlasUpdateCount() const { return tlas_update_count_; }
    uint64_t DdgiUpdateCount() const { return ddgi_update_count_; }
    uint64_t SharcAgeDispatchCount() const { return sharc_age_dispatch_count_; }
    uint64_t BatchSubmitCount() const { return batch_submit_count_; }
    uint64_t TotalQueueSubmitCount() const { return submit_serial_; }
    uint64_t HostColorPoolHits() const;
    uint64_t HostColorPoolMisses() const;
    uint64_t StagingAllocCount() const { return staging_alloc_count_; }
    uint64_t SceneDescUpdateCount() const { return scene_desc_update_count_; }
    uint64_t DescriptorUpdateCount() const { return descriptor_update_count_; }
    uint64_t GeometryFullRebuildCount() const { return geometry_full_rebuild_count_; }
    uint64_t ArenaIncrementalUploadCount() const { return arena_incremental_upload_count_; }

    static bool SaveRgb24AsPpm(const std::string& path,
                               uint32_t width,
                               uint32_t height,
                               const std::vector<uint8_t>& rgb24,
                               std::string* error_out = nullptr);

private:
    static constexpr size_t kMaxPooledRenderTargets = 32;
    static constexpr size_t kMaxCameraTemporalStates = 32;
    static constexpr size_t kMaxCachedRayLuts = 16;
    static constexpr uint32_t kMaxBatchedSuiteCameras = 16;
    static constexpr uint32_t kMaxExtraBindlessTextures = kMaxBindlessTextures - kPbrTextureSlots * 3u;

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
        std::vector<VulkanImage> images;
        std::vector<ExportedExternalBuffer> exported_buffers;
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

    struct AutoLightAnchor {
        Vec3f local_pos{0.0f, 0.0f, 0.0f};
        Vec3f local_dir{1.0f, 0.0f, 0.0f};
        uint32_t mat_id = 9;
    };

    struct BindlessTexSlot {
        VulkanImage image{};
        uint32_t ref_count = 0;
        std::string cache_key;
        bool in_use = false;
    };

    struct BlasEntry {
        uint32_t mesh_id = 0;
        uint64_t geom_hash = 0;
        bool has_alpha_mask = false;
        VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
        VkDeviceAddress device_address = 0;
        VulkanBuffer as_buffer{};
        uint32_t combined_vert_offset = 0;
        uint32_t combined_vert_count = 0;
        uint32_t combined_idx_offset = 0;
        uint32_t combined_idx_count = 0;
        uint32_t combined_tri_offset = 0;
        uint32_t combined_tri_count = 0;
        bool arena_allocated = false;
        bool arena_uploaded = false;
        Vec3f local_aabb_min{0.0f, 0.0f, 0.0f};
        Vec3f local_aabb_max{0.0f, 0.0f, 0.0f};
        std::vector<uint32_t> owned_dyn_material_ids;
        std::vector<AutoLightAnchor> auto_light_anchors;
        // Host copies are released immediately after GPU arena upload completes.
        std::vector<PackedVertex> host_verts;
        std::vector<uint32_t> host_indices;
        std::vector<PackedTriMeta> host_tris;
    };

    struct RenderTargetsKey {
        uint32_t slot = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        bool external_export = false;

        bool operator==(const RenderTargetsKey& o) const {
            return slot == o.slot && width == o.width && height == o.height &&
                   external_export == o.external_export;
        }
    };

    struct RenderTargetsKeyHash {
        size_t operator()(const RenderTargetsKey& k) const {
            size_t h = std::hash<uint32_t>{}(k.slot);
            h ^= std::hash<uint32_t>{}(k.width) + 0x9e3779b9u + (h << 6) + (h >> 2);
            h ^= std::hash<uint32_t>{}(k.height) + 0x9e3779b9u + (h << 6) + (h >> 2);
            h ^= std::hash<bool>{}(k.external_export) + 0x9e3779b9u + (h << 6) + (h >> 2);
            return h;
        }
    };

    struct RenderTargets {
        uint32_t width = 0;
        uint32_t height = 0;
        VulkanImage hdr_raw{};            // rgba16f (photoreal_pt diffuse/combined output)
        VulkanImage hdr_spec_raw{};       // rgba16f (photoreal_pt un-demodulated specular/clearcoat output)
        VulkanImage hdr_ping{};           // rgba16f (A-Trous ping-pong, .a = variance)
        VulkanImage hdr_pong{};           // rgba16f (A-Trous ping-pong, .a = variance)
        VulkanImage bloom_h{};            // rgba16f (Bloom bright + H)
        VulkanImage bloom_v{};            // rgba16f (Bloom V)
        VulkanImage svgf_variance_hist{}; // rg16f   (transient per-frame SVGF variance + history_len)
        VulkanImage albedo{};             // rgba16f (denoiser guide, .a = demod/emissive flag)
        VulkanImage normal_depth{};       // rgba32f (xyz = normal, w = linear depth)
        VulkanImage ids{};                // rg32ui  (x = instance_id, y = mat | sem<<16)
        VulkanImage motion_vec{};         // rgba16f (xy = mv, z = expected_prev_depth, w = has_spec_mv)
        VulkanImage spec_motion_vec{};    // rg16f   (xy = virtual reflection motion vector)
        VulkanBuffer out_packed_buf{};    // DEVICE_LOCAL GPU-encoded RGBA32/RGB24/NV12/YUV420 output
        ExportedExternalBuffer out_packed_export{};  // Optional OPAQUE_FD exportable packed output buffer
        uint64_t lru_tick = 0;
    };

    // Persistent host-cached readback staging buffers per frame-in-flight and batched camera slot.
    struct ReadbackSlot {
        VulkanBuffer stg_packed{};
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
        std::array<VulkanImage, 2> hdr{};               // rgba16f (rgb = temporal diffuse/combined hdr, a = hist_len)
        std::array<VulkanImage, 2> spec_hdr{};          // rgba16f (rgb = temporal split specular hdr)
        std::array<VulkanImage, 2> moments{};           // rg16f   (m1, m2)
        std::array<VulkanImage, 2> normal_depth{};      // rgba16f (xyz = normal, w = linear depth)
        std::array<VulkanImage, 2> ids{};               // r32ui   (packed inst16 | mat16<<16)
        std::array<VulkanImage, 2> restir_reservoirs{}; // rg32ui  (lazily allocated only when analytic lights > 0)
        uint32_t write_idx = 0;
        bool has_valid_history = false;
        bool has_valid_restir = false;
        uint64_t frame_count = 0;
        uint64_t lru_tick = 0;
        Transform3f last_t_world_cam = Transform3f::Identity();
        Transform3f last_t_world_cam_end = Transform3f::Identity();
        float last_rs_weight = 0.0f;
        bool last_has_rs = false;
        bool has_last_pose = false;
        float adapted_exposure = 0.0f;
        bool ae_initialized = false;
    };

    // Cached descriptor-set binding keys (0 steady-state vkUpdateDescriptorSets!).
    struct PtDsCacheKey {
        uint64_t scene_epoch = 0;
        const RenderTargets* rt = nullptr;
        VkBuffer ray_lut_buf = VK_NULL_HANDLE;
        VkBuffer prev_inst_buf = VK_NULL_HANDLE;
        VkImageView prev_restir_view = VK_NULL_HANDLE;
        VkImageView curr_restir_view = VK_NULL_HANDLE;
    };

    struct SvgfDsCacheKey {
        const RenderTargets* rt = nullptr;
        const CameraTemporalState* st = nullptr;
        uint32_t prev_idx = UINT32_MAX;
        uint32_t curr_idx = UINT32_MAX;
    };

    struct DenoiseDsCacheKey {
        const RenderTargets* rt = nullptr;
        VkImageView pre_atrous_view = VK_NULL_HANDLE;
        VkImageView final_hdr_view = VK_NULL_HANDLE;
        VkImageView spec_hdr_view = VK_NULL_HANDLE;
        VkBuffer out_packed_buf = VK_NULL_HANDLE;
    };

    struct PreparedBatchCamera {
        const PhotorealCameraView* view = nullptr;
        PhotorealRenderOutput* out = nullptr;
        uint32_t frame_idx = 0;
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
        bool need_zero_packed_buf = false;
        bool skip_packed_readback = false;
        bool use_pooled_color = false;
        VkBuffer active_packed_buf = VK_NULL_HANDLE;
        int active_exported_fd = -1;
        VkDeviceSize packed_copy_bytes = 0;
        bool is_fisheye = false;
        bool reset_hist = false;
        uint32_t prev_idx = 0;
        uint32_t curr_idx = 0;
        float active_exposure = 1.0f;
        float current_rs_weight = 0.0f;
        bool current_has_rs = false;
        Transform3f current_t_world_cam_end = Transform3f::Identity();
        bool need_full_hdr_readback = false;
        bool need_vh_readback = false;
        bool final_hdr_is_temporal = false;
        bool standalone_sharc_age = false;
        bool do_sharc_resolve_after = false;
        uint32_t ts_base = UINT32_MAX;
        uint64_t* out_primary_rays = nullptr;
        uint64_t* out_sharc_hits = nullptr;
        uint64_t* out_sharc_misses = nullptr;
    };

    struct PendingTlasBuild {
        bool pending = false;
        bool do_update = false;
        uint32_t inst_count = 0;
        VkDeviceAddress insts_addr = 0;
        VkDeviceAddress scratch_addr = 0;
    };

    struct PreparedDdgiUpdate {
        bool active = false;
        Vec3f ego_pos_world{};
        std::array<std::array<int32_t, 3>, 3> next_scroll{};
        uint32_t ts_base = UINT32_MAX;
    };

    struct HostColorBufferPool;
    struct ReadbackWorkerPool;

    // Frame-in-flight synchronization helpers (2-frame pipelining).
    uint32_t AcquireFrameSlot();
    void WaitFrameSlot(uint32_t frame_idx);
    void WaitAllFramesInFlight();
    bool SubmitAndWaitSlot(uint32_t frame_idx, std::string* error_out);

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
    void RetireRenderTargetsDeferred(RenderTargets& rt);
    void RetireTemporalStateDeferred(CameraTemporalState& st);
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
    bool SyncAnalyticLightsBuffer(std::string* error_out);
    void ReleaseDynamicMaterials(const std::vector<uint32_t>& mat_ids);
    void ReleaseBindlessTextureRef(uint32_t slot);
    RenderTargets* AcquireRenderTargets(uint32_t slot,
                                        uint32_t width,
                                        uint32_t height,
                                        bool enable_external_export,
                                        std::string* error_out);
    void DestroyRenderTargets();
    void DestroyReadbackSlots();
    CameraTemporalState* EnsureCameraTemporalState(const CameraTemporalKey& key, std::string* error_out);
    bool EnsureTemporalRestirBuffers(CameraTemporalState& st,
                                     uint32_t width,
                                     uint32_t height,
                                     std::string* error_out);
    void DestroyCameraTemporalStates();
    void DestroyTlas();
    void RecordPendingTlasBuild(VkCommandBuffer cmd, uint32_t ts_base);
    void CompletePendingTlasBuild(const std::vector<double>* all_ts_ns, uint32_t ts_base);
    bool PrepareDdgiUpdate(const Vec3f& ego_pos_world,
                           bool force_reset,
                           PreparedDdgiUpdate& out_prep,
                           std::string* error_out);
    void RecordDdgiUpdate(VkCommandBuffer cmd, uint32_t ts_base);
    void CompleteDdgiUpdate(const PreparedDdgiUpdate& prep);
    void UpdateDdgiDescriptorSet();
    void EnsurePtDescriptorSetsCached(uint32_t slot,
                                      const RenderTargets& rt,
                                      const CameraTemporalState* st,
                                      VkBuffer ray_lut_buf);
    void UpdateSharcResolveDescriptorSet();
    void EnsureSvgfDescriptorSetsCached(uint32_t slot,
                                        const RenderTargets& rt,
                                        const CameraTemporalState& st);
    void EnsureDenoiseDescriptorSetsCached(uint32_t slot,
                                           const RenderTargets& rt,
                                           const CameraTemporalState* st,
                                           bool enable_svgf,
                                           bool enable_denoiser,
                                           VkBuffer out_packed_buf);
    void RecordSharcResolve(VkCommandBuffer cmd, uint32_t mode);
    bool DispatchSharcResolve(uint32_t mode, double* out_gpu_ms, std::string* error_out);
    bool PrepareBatchCamera(const PhotorealCameraView& view,
                            PhotorealRenderOutput& out,
                            uint32_t frame_idx,
                            uint32_t slot,
                            const Vec3f* shared_sharc_ego,
                            bool in_suite,
                            bool is_last_in_suite,
                            uint64_t* out_primary_rays,
                            uint64_t* out_sharc_hits,
                            uint64_t* out_sharc_misses,
                            PreparedBatchCamera& prep,
                            std::string* error_out);
    void RecordBatchCamera(VkCommandBuffer cmd, const PreparedBatchCamera& prep);
    void InvalidateBatchCameraStaging(const PreparedBatchCamera& prep);
    bool CopyBatchCameraReadback(const PreparedBatchCamera& prep, std::string* error_out);
    bool FinalizeBatchCamera(const PreparedBatchCamera& prep,
                             const std::vector<double>* all_ts_ns,
                             double fallback_wall_ms,
                             double ddgi_ms,
                             bool in_suite,
                             bool already_copied,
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
    ExternalExportHook external_export_hook_{};
    std::shared_ptr<HostColorBufferPool> host_color_pool_;
    std::unique_ptr<ReadbackWorkerPool> readback_pool_;
    PendingTlasBuild pending_tlas_build_{};

    // 2-frame in-flight pipelined command buffers, fences & completion serials.
    std::array<VkCommandBuffer, kMaxFramesInFlight> render_cmds_{};
    std::array<VkFence, kMaxFramesInFlight> render_fences_{};
    std::array<uint64_t, kMaxFramesInFlight> frame_submit_serials_{};
    uint32_t current_frame_slot_ = 0;
    uint64_t submit_serial_ = 0;
    uint64_t completed_serial_ = 0;
    std::vector<DeferredDestroyItem> deferred_destroys_;

    // Samplers & CC0 PBR / HDRI / Bindless ref-counted textures.
    VkSampler pbr_sampler_ = VK_NULL_HANDLE;
    VkSampler hdri_sampler_ = VK_NULL_HANDLE;
    uint32_t EnsureBindlessTexture(const MeshTextureRef& ref, int channel_kind /*0=base,1=normal,2=orm,3=emissive*/);
    bool SyncBindlessBuffers(std::string* error_out);

    std::array<VulkanImage, kPbrTextureSlots> tex_base_{};
    std::array<VulkanImage, kPbrTextureSlots> tex_normal_{};
    std::array<VulkanImage, kPbrTextureSlots> tex_rough_{};
    std::array<BindlessTexSlot, kMaxExtraBindlessTextures> extra_bindless_slots_{};
    std::vector<uint32_t> free_bindless_slots_;
    uint32_t extra_bindless_high_water_ = 0;
    uint32_t active_extra_bindless_count_ = 0;
    std::unordered_map<std::string, uint32_t> bindless_tex_cache_;
    std::array<uint32_t, kMaxBindlessTextures> tex_flags_host_{};

    std::vector<GpuPbrMaterialEntry> pbr_materials_host_;
    std::array<uint32_t, kMaxDynamicMaterials> mat_ref_counts_{};
    std::array<uint64_t, kMaxDynamicMaterials> mat_dedup_keys_{};
    std::unordered_map<uint64_t, uint32_t> mat_dedup_cache_;
    std::vector<uint32_t> free_mat_slots_;
    uint32_t active_dyn_material_count_ = 0;
    bool pbr_materials_dirty_ = true;
    VulkanImage tex_hdri_{};
    VulkanImage dummy_restir_img_{};

    // Analytic Lights & Dynamic Motion State.
    std::vector<PhotorealAnalyticLight> user_analytic_lights_;
    std::vector<PhotorealAnalyticLight> auto_analytic_lights_;
    bool auto_generate_lights_ = true;
    bool analytic_lights_dirty_ = true;
    uint32_t active_analytic_light_count_ = 0;
    uint32_t active_moving_instance_count_ = 0;
    VulkanBuffer analytic_light_buf_{};
    VulkanBuffer inst_motion_buf_{};

    // Pipelines & Cached Descriptor Sets (0 steady-state vkUpdateDescriptorSets).
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout ddgi_dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout ddgi_pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline ddgi_pipe_ = VK_NULL_HANDLE;
    VkDescriptorSet ddgi_ds_ = VK_NULL_HANDLE;
    uint64_t ddgi_ds_scene_epoch_ = 0;

    VkDescriptorSetLayout pt_dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout pt_pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline pt_pipe_ = VK_NULL_HANDLE;
    std::array<std::array<std::array<VkDescriptorSet, 2>, kMaxBatchedSuiteCameras>, kMaxFramesInFlight> pt_ds_slots_{};
    std::array<std::array<std::array<PtDsCacheKey, 2>, kMaxBatchedSuiteCameras>, kMaxFramesInFlight> pt_ds_cache_{};
    uint64_t scene_desc_epoch_ = 1;

    VkDescriptorSetLayout sharc_resolve_dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout sharc_resolve_pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline sharc_resolve_pipe_ = VK_NULL_HANDLE;
    VkDescriptorSet sharc_resolve_ds_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout svgf_dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout svgf_pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline svgf_pipe_ = VK_NULL_HANDLE;
    std::array<std::array<VkDescriptorSet, 2>, kMaxBatchedSuiteCameras> svgf_ds_slots_{};
    std::array<std::array<SvgfDsCacheKey, 2>, kMaxBatchedSuiteCameras> svgf_ds_cache_{};

    VkDescriptorSetLayout denoise_dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout denoise_pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline denoise_pipe_ = VK_NULL_HANDLE;
    // Per-[frame_idx][slot][parity] 6 pre-allocated descriptor sets for denoiser + bloom + ISP chain.
    std::array<std::array<std::array<std::array<VkDescriptorSet, 6>, 2>, kMaxBatchedSuiteCameras>, kMaxFramesInFlight>
        denoise_ds_slots_{};
    std::array<std::array<std::array<DenoiseDsCacheKey, 2>, kMaxBatchedSuiteCameras>, kMaxFramesInFlight>
        denoise_ds_cache_{};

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
    std::array<std::array<VulkanBuffer, kMaxBatchedSuiteCameras>, kMaxFramesInFlight> prev_inst_mat_slots_{};
    VulkanBuffer dummy_ray_lut_buf_{};
    std::unordered_map<std::string, CachedRayLutBuffer> ray_lut_cache_;
    uint64_t ray_lut_lru_tick_ = 0;

    VulkanBuffer ddgi_ubo_buf_{};
    VulkanBuffer ddgi_probe_buf_{};
    VulkanBuffer ddgi_readback_stg_{};
    std::array<VulkanBuffer, kMaxFramesInFlight> pt_ubo_buf_{};
    VkDeviceSize pt_ubo_stride_ = 0;
    std::array<VulkanBuffer, kMaxFramesInFlight> isp_ubo_buf_{};
    VkDeviceSize isp_ubo_stride_ = 0;
    std::array<VulkanBuffer, kMaxFramesInFlight> ae_stats_buf_{};
    VkDeviceSize ae_stats_stride_ = 0;
    VulkanBuffer sharc_accum_buf_{};
    VulkanBuffer sharc_resolved_buf_{};
    std::array<VulkanBuffer, kMaxFramesInFlight> sharc_stats_buf_{};
    VkDeviceSize sharc_stats_stride_ = 0;
    VulkanBuffer pbr_material_buf_{};
    VulkanBuffer tex_flags_buf_{};

    std::unordered_map<RenderTargetsKey, std::unique_ptr<RenderTargets>, RenderTargetsKeyHash> targets_pool_;
    uint64_t targets_pool_lru_tick_ = 0;
    std::array<std::array<ReadbackSlot, kMaxBatchedSuiteCameras>, kMaxFramesInFlight> readback_slots_{};
    std::unordered_map<CameraTemporalKey, CameraTemporalState, CameraTemporalKeyHash>
        camera_temporal_states_;
    uint64_t temporal_lru_tick_ = 0;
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
    uint64_t descriptor_update_count_ = 0;
    uint64_t geometry_full_rebuild_count_ = 0;
    uint64_t arena_incremental_upload_count_ = 0;
    uint64_t last_tlas_gpu_ns_ = 0;
};

}  // namespace gs
