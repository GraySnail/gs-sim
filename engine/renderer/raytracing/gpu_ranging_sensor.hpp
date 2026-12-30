#pragma once

#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/assets/mesh_asset.hpp"
#include "engine/core/interfaces/sim_interfaces.hpp"
#include "engine/core/math/math_types.hpp"
#include "engine/core/types/common_types.hpp"
#include "engine/renderer/raytracing/photoreal_vulkan_renderer.hpp"
#include "engine/rhi/vulkan/vulkan_context.hpp"
#include "sensors/lidar/lidar_sensor.hpp"
#include "sensors/radar/radar_sensor.hpp"

namespace gs {

// Shared read-only Vulkan 1.3 RT scene bindings that plug directly into
// PhotorealVulkanRenderer's BLAS/TLAS + combined geometry buffers with zero duplicate VRAM.
struct GpuRangingSceneBindings {
    VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
    VkBuffer verts = VK_NULL_HANDLE;
    VkBuffer indices = VK_NULL_HANDLE;
    VkBuffer tris = VK_NULL_HANDLE;
    VkBuffer insts = VK_NULL_HANDLE;
    uint32_t inst_count = 0;

    bool IsValid() const {
        return tlas != VK_NULL_HANDLE &&
               verts != VK_NULL_HANDLE &&
               indices != VK_NULL_HANDLE &&
               tris != VK_NULL_HANDLE &&
               insts != VK_NULL_HANDLE &&
               inst_count > 0;
    }
};

// Self-contained Vulkan BLAS/TLAS scene for isolated ranging-sensor execution & unit tests.
struct StandaloneRangingScene {
    std::vector<VkAccelerationStructureKHR> blases;
    std::vector<VulkanBuffer> blas_buffers;
    std::vector<VulkanBuffer> blas_vert_buffers;
    std::vector<VulkanBuffer> blas_idx_buffers;

    VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
    VulkanBuffer tlas_buffer{};
    VulkanBuffer tlas_insts_buffer{};

    VulkanBuffer vert_buffer{};
    VulkanBuffer idx_buffer{};
    VulkanBuffer tri_buffer{};
    VulkanBuffer inst_desc_buffer{};
    uint32_t inst_count = 0;

    GpuRangingSceneBindings Bindings() const {
        return {
            tlas,
            vert_buffer.buffer,
            idx_buffer.buffer,
            tri_buffer.buffer,
            inst_desc_buffer.buffer,
            inst_count,
        };
    }

    void Destroy(VulkanContext* ctx);
};

// Raw per-ray GPU radar hit layout matching engine/shaders/radar_rt.comp (std430).
struct alignas(16) GpuRadarHit {
    std::array<float, 4> range_az_el_vel{};      // x=range_m, y=azimuth_rad, z=elevation_rad, w=radial_vel_mps
    std::array<float, 4> intensity_d1_d2_rcs{};  // x=intensity_db, y=d1_m, z=d2_m, w=rcs_dbm2
    std::array<uint32_t, 4> meta{};              // x=valid, y=bounce_flag (0=direct,1=2b,2=3b,3=sidelobe,4=clutter), z=target_inst_id, w=reflector_inst_id
};
static_assert(sizeof(GpuRadarHit) == 48, "GpuRadarHit std430 size mismatch");

// Per-detection clustering metadata aligned 1:1 with RadarFrameOutput::detections.
struct GpuRadarClusterMeta {
    bool is_multipath = false;
    uint32_t hit_count = 0;
    uint32_t target_instance_id = 0;
    uint32_t reflector_instance_id = 0;
    float bounce1_range_m = 0.0f;
    float bounce2_range_m = 0.0f;
    float peak_intensity_db = -120.0f;
    uint32_t bounce_count = 1;  // 1=direct, 2=2-bounce, 3=3-bounce
};

// Selects how triangle/instance material_id values in the Vulkan scene map to MaterialDatabase IDs.
enum class MaterialIdNamespace : uint8_t {
    kBuiltin = 0,       // material_id directly indexes BuiltinMaterialId (1..8) / custom DB IDs
    kPhotorealSlot = 1, // material_id indexes PhotorealMaterialSlot (1..27) + dynamic glTF (>=32)
};

// Selects reference timestamp frame for LiDAR ego-motion deskewing.
enum class LidarDeskewTarget : uint8_t {
    kWindowEnd = 0,   // Aligns deskewed cloud with TLAS build timestamp (window_end, recommended)
    kWindowStart = 1, // Legacy scan-start sensor frame (window_start)
};

// Sim2Real RF / CFAR / Multipath / Micro-Doppler / Resolution configuration for GPU mmWave Radar.
struct GpuRadarSim2RealConfig {
    bool enable_three_bounce_multipath = true;
    bool enable_rcs_speckle = true;            // Rayleigh/Weibull Swerling fluctuation (kRealistic)
    float weibull_shape_k = 1.0f;              // 1.0 = exponential/Rayleigh power (unit mean)
    bool enable_cfar_gating = true;            // Thermal noise floor + CFAR SNR gating (kRealistic)
    float thermal_noise_floor_db = -95.0f;     // Receiver thermal noise floor (dB)
    float cfar_snr_threshold_db = 12.0f;       // Minimum SNR above noise+clutter floor (dB)
    float cfar_pfa = 1e-4f;                    // Configurable false-alarm probability per ray (kRealistic)
    bool enable_mimo_sidelobes = true;         // MIMO azimuth sidelobe / ambiguity lobe (kRealistic)
    float sidelobe_level_db = -18.0f;          // Peak-to-first-sidelobe ratio (dB)
    float sidelobe_offset_rad = 0.28f;         // First sidelobe angular offset (~16 deg)
    bool enable_rain_clutter = true;           // Volumetric rain backscatter clutter (kRealistic, rain > 1 mm/h)
    bool enable_doppler_wrapping = true;       // Fold radial velocity into [-v_max, +v_max]
    float v_max_unambiguous_mps = 60.0f;       // Unambiguous FMCW Doppler limit (m/s; 0 = disabled)
    float elevation_noise_stddev_rad = 0.015f; // Realistic elevation angle noise (rad, kRealistic)
    bool enable_micro_doppler = true;          // Wheel-rotation & pedestrian limb-swing micro-Doppler
    // Optional explicit clustering gate overrides (<= 0 derives dynamically from RadarConfig).
    float range_resolution_m = 0.0f;
    float azimuth_resolution_rad = 0.0f;
    float elevation_resolution_rad = 0.0f;
    float doppler_resolution_mps = 0.0f;
};

// Unified Vulkan 1.3 GL_EXT_ray_query compute pipeline for GPU LiDAR & SBR 3-Bounce Radar.
// Works seamlessly on NVIDIA RTX hardware RT and Mesa Lavapipe software Vulkan 1.3.
class GpuRangingSensorPipeline {
public:
    static constexpr uint32_t kMaxMaterialSlots = 256;
    // Reference solid angle (sr) of the default 96x16 radar ray grid over 120x20 deg FOV.
    // Used to normalize accumulated cluster power so reported dB intensity is invariant to ray density.
    static constexpr double kRadarRefSolidAngleSr =
        (120.0 * 3.14159265358979323846 / 180.0 / 95.0) *
        (20.0 * 3.14159265358979323846 / 180.0 / 15.0);

    GpuRangingSensorPipeline() = default;
    ~GpuRangingSensorPipeline();

    GpuRangingSensorPipeline(const GpuRangingSensorPipeline&) = delete;
    GpuRangingSensorPipeline& operator=(const GpuRangingSensorPipeline&) = delete;

    bool Initialize(VulkanContext* ctx,
                    const std::string& spv_dir = "",
                    std::string* err = nullptr);
    void Shutdown();

    bool IsInitialized() const { return initialized_; }

    // Evaluates 5-domain physical materials (LiDAR 905/1550 nm + Radar 77 GHz) for the current
    // environmental surface state and uploads DEVICE_LOCAL GPU material lookup SSBOs.
    // Covers builtin materials, PhotorealMaterialSlot 1..27, and registered dynamic glTF PBR >= 32.
    bool UploadMaterialTables(const IMaterialDatabase* materials,
                              const DynamicSurfaceState& env_state,
                              std::string* err = nullptr,
                              MaterialIdNamespace id_namespace = MaterialIdNamespace::kBuiltin);
    bool UploadMaterialTables(const IMaterialDatabase* materials,
                              const DynamicSurfaceState& env_state,
                              MaterialIdNamespace id_namespace,
                              std::string* err = nullptr);

    // Registers per-asset glTF 2.0 PBR materials (mat_id >= 32) so LiDAR & Radar derive physical
    // NIR reflectance, alpha-mask porosity, and 77 GHz RCS/specularity instead of generic fallbacks.
    bool RegisterDynamicPbrMaterial(uint32_t mat_id,
                                    const MeshMaterialPbr& pbr,
                                    const DynamicSurfaceState& env_state = {},
                                    std::string* err = nullptr);
    bool UploadDynamicPbrMaterials(uint32_t base_mat_id,
                                   const std::vector<MeshMaterialPbr>& pbr_materials,
                                   const DynamicSurfaceState& env_state = {},
                                   std::string* err = nullptr);

    // Configures LiDAR deskew target (default: kWindowEnd aligned to TLAS), solar background, and beam cache.
    void SetLidarDeskewTarget(LidarDeskewTarget target) { lidar_deskew_target_ = target; }
    LidarDeskewTarget GetLidarDeskewTarget() const { return lidar_deskew_target_; }
    void SetAmbientSolarIrradiance(float irradiance_w_m2) {
        ambient_solar_irradiance_ = (irradiance_w_m2 > 0.0f) ? irradiance_w_m2 : 0.0f;
    }
    void SetLidarRetroBloomEnabled(bool enable) { lidar_retro_bloom_enabled_ = enable; }
    void InvalidateLidarBeamCache() { lidar_beam_cache_valid_ = false; }

    // Configures SBR radar beam grid resolution (default: 96 azimuth x 16 elevation = 1536 rays),
    // dielectric specular threshold (calibrated to 0.15 for 77 GHz dry asphalt), and Sim2Real model.
    void SetRadarGridResolution(uint32_t az_bins, uint32_t el_bins);
    void SetRadarSpecularThreshold(float threshold);
    void SetRadarCullMask(uint8_t mask) { radar_cull_mask_ = mask; }
    void SetRadarSim2RealConfig(const GpuRadarSim2RealConfig& cfg) { radar_sim2real_ = cfg; }
    const GpuRadarSim2RealConfig& RadarSim2RealConfig() const { return radar_sim2real_; }

    // Optional per-instance world Center-of-Mass / AABB centers (aligned with TLAS instance order)
    // for exact rigid-body rotational lever arms in LiDAR & Radar. Clear with empty vector for auto.
    void SetInstanceComWorld(const std::vector<Vec3f>& instance_com_world) {
        instance_com_world_ = instance_com_world;
    }

    // Dispatches lidar_rt.comp against the shared Vulkan 1.3 TLAS with per-beam motion distortion,
    // 1 or 5 subray beam divergence, transparent multi-echo marching, weather/wet-road/retro physics,
    // and GPU atomic stream compaction.
    bool TraceLidarScan(const GpuRangingSceneBindings& scene,
                        const LidarConfig& cfg,
                        const Transform3f& ego_start,
                        const Transform3f& ego_end,
                        const DynamicSurfaceState& env_state,
                        const SensorSampleHeader& header,
                        uint64_t seed,
                        LidarScanOutput& out_scan,
                        double* out_gpu_ms = nullptr,
                        std::string* err = nullptr);

    // Overload accepting per-instance linear & angular velocities (world ENU) for dynamic NPC
    // intra-scan motion distortion evaluated at (t_beam - t_tlas).
    bool TraceLidarScan(const GpuRangingSceneBindings& scene,
                        const LidarConfig& cfg,
                        const Transform3f& ego_start,
                        const Transform3f& ego_end,
                        const std::vector<Vec3f>& instance_velocities,
                        const std::vector<Vec3f>& instance_angular_velocities,
                        const DynamicSurfaceState& env_state,
                        const SensorSampleHeader& header,
                        uint64_t seed,
                        LidarScanOutput& out_scan,
                        double* out_gpu_ms = nullptr,
                        std::string* err = nullptr);

    // Dispatches radar_rt.comp (SBR 3-bounce multipath + Sim2Real CFAR/micro-Doppler) against the
    // shared Vulkan 1.3 TLAS and clusters direct & multipath returns with resolution-derived gates.
    bool TraceRadarFrame(const GpuRangingSceneBindings& scene,
                         const RadarConfig& cfg,
                         const ActorSnapshot& ego_actor,
                         const std::vector<Vec3f>& instance_velocities,
                         const DynamicSurfaceState& env_state,
                         const SensorSampleHeader& header,
                         uint64_t seed,
                         RadarFrameOutput& out_frame,
                         double* out_gpu_ms = nullptr,
                         std::string* err = nullptr);

    // Overload accepting per-instance angular velocities (world ENU rad/s) for rotational micro-Doppler.
    bool TraceRadarFrame(const GpuRangingSceneBindings& scene,
                         const RadarConfig& cfg,
                         const ActorSnapshot& ego_actor,
                         const std::vector<Vec3f>& instance_velocities,
                         const std::vector<Vec3f>& instance_angular_velocities,
                         const DynamicSurfaceState& env_state,
                         const SensorSampleHeader& header,
                         uint64_t seed,
                         RadarFrameOutput& out_frame,
                         double* out_gpu_ms = nullptr,
                         std::string* err = nullptr);

    // Diagnostics from the most recent dispatches.
    const std::vector<GpuRadarClusterMeta>& LastRadarClusterMeta() const { return last_radar_clusters_; }
    const std::vector<GpuRadarHit>& LastRawRadarHits() const { return last_raw_radar_hits_; }
    uint64_t LidarBeamTableUploadCount() const { return lidar_beam_upload_count_; }
    uint64_t LidarDescriptorUpdateCount() const { return lidar_desc_update_count_; }
    uint64_t RadarDescriptorUpdateCount() const { return radar_desc_update_count_; }
    uint32_t LastLidarCompactCount() const { return last_lidar_compact_count_; }
    VkDeviceSize LastLidarReadbackBytes() const { return last_lidar_readback_bytes_; }
    uint32_t LastLidarBloomCount() const { return last_lidar_bloom_count_; }
    uint32_t LastLidarRainClutterCount() const { return last_lidar_rain_clutter_count_; }
    uint32_t LastRadarCompactCount() const { return last_radar_compact_count_; }
    VkDeviceSize LastRadarReadbackBytes() const { return last_radar_readback_bytes_; }

    // Computes the solid-angle ray-density normalization factor for a single radar ray.
    static double ComputeRadarRaySolidAngleScale(const RadarConfig& cfg,
                                                 uint32_t az_bins,
                                                 uint32_t el_bins,
                                                 float elevation_rad);

    // Helper to build a standalone BLAS/TLAS scene with the exact packed vertex/tri/instance
    // binary layout expected by photoreal_pt.comp, lidar_rt.comp, and radar_rt.comp.
    static bool BuildStandaloneScene(VulkanContext* ctx,
                                     const std::vector<PhotorealMeshInput>& meshes,
                                     const std::vector<PhotorealInstanceInput>& instances,
                                     StandaloneRangingScene& out_scene,
                                     std::string* err = nullptr);

private:
    struct LidarDescCacheKey {
        VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
        VkBuffer verts = VK_NULL_HANDLE;
        VkBuffer indices = VK_NULL_HANDLE;
        VkBuffer tris = VK_NULL_HANDLE;
        VkBuffer insts = VK_NULL_HANDLE;
        VkBuffer ubo = VK_NULL_HANDLE;
        VkBuffer mat = VK_NULL_HANDLE;
        VkBuffer beam = VK_NULL_HANDLE;
        VkBuffer echo = VK_NULL_HANDLE;
        VkBuffer vel = VK_NULL_HANDLE;

        bool operator==(const LidarDescCacheKey& o) const {
            return tlas == o.tlas && verts == o.verts && indices == o.indices &&
                   tris == o.tris && insts == o.insts && ubo == o.ubo &&
                   mat == o.mat && beam == o.beam && echo == o.echo && vel == o.vel;
        }
    };

    struct RadarDescCacheKey {
        VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
        VkBuffer verts = VK_NULL_HANDLE;
        VkBuffer indices = VK_NULL_HANDLE;
        VkBuffer tris = VK_NULL_HANDLE;
        VkBuffer insts = VK_NULL_HANDLE;
        VkBuffer ubo = VK_NULL_HANDLE;
        VkBuffer mat = VK_NULL_HANDLE;
        VkBuffer vel = VK_NULL_HANDLE;
        VkBuffer hit = VK_NULL_HANDLE;

        bool operator==(const RadarDescCacheKey& o) const {
            return tlas == o.tlas && verts == o.verts && indices == o.indices &&
                   tris == o.tris && insts == o.insts && ubo == o.ubo &&
                   mat == o.mat && vel == o.vel && hit == o.hit;
        }
    };

    bool CreatePipelines(const std::string& spv_dir, std::string* err);
    bool EnsureStagingBuffer(VkDeviceSize bytes, std::string* err);
    bool UploadToDeviceBuffer(const void* src_data,
                              VkDeviceSize bytes,
                              VulkanBuffer& dst_dev_buf,
                              VkDeviceSize dst_offset,
                              std::string* err);
    bool EnsureLidarBuffers(uint32_t beam_count,
                            uint32_t max_echoes,
                            uint32_t inst_count,
                            uint32_t& out_compact_capacity,
                            std::string* err);
    bool EnsureRadarBuffers(uint32_t inst_count,
                            uint32_t az_bins,
                            uint32_t el_bins,
                            uint32_t& out_compact_capacity,
                            std::string* err);

    VulkanContext* vk_ = nullptr;
    bool initialized_ = false;

    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout lidar_dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout lidar_pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline lidar_pipe_ = VK_NULL_HANDLE;
    VkDescriptorSet lidar_ds_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout radar_dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout radar_pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline radar_pipe_ = VK_NULL_HANDLE;
    VkDescriptorSet radar_ds_ = VK_NULL_HANDLE;

    // Reusable command buffers & fences (zero per-frame allocation/destruction).
    VkCommandBuffer lidar_cmd_ = VK_NULL_HANDLE;
    VkFence lidar_fence_ = VK_NULL_HANDLE;
    VkCommandBuffer radar_cmd_ = VK_NULL_HANDLE;
    VkFence radar_fence_ = VK_NULL_HANDLE;
    VkCommandBuffer upload_cmd_ = VK_NULL_HANDLE;
    VkFence upload_fence_ = VK_NULL_HANDLE;

    // Descriptor caching keys (eliminate redundant per-scan vkUpdateDescriptorSets).
    bool lidar_desc_cache_valid_ = false;
    LidarDescCacheKey lidar_desc_cache_key_{};
    uint64_t lidar_desc_update_count_ = 0;

    bool radar_desc_cache_valid_ = false;
    RadarDescCacheKey radar_desc_cache_key_{};
    uint64_t radar_desc_update_count_ = 0;

    // Reusable host-visible upload staging buffer.
    VulkanBuffer upload_staging_buf_{};

    // LiDAR GPU buffers (beam/mat/echo_dev in DEVICE_LOCAL; ubo/vel/readback host-visible).
    VulkanBuffer lidar_ubo_buf_{};
    VulkanBuffer lidar_mat_buf_{};
    VulkanBuffer lidar_beam_buf_{};
    VulkanBuffer lidar_vel_buf_{};
    VulkanBuffer lidar_echo_dev_buf_{};
    VulkanBuffer lidar_echo_readback_buf_{};
    uint32_t lidar_echo_capacity_ = 0;

    // Radar GPU buffers (mat/hit_dev in DEVICE_LOCAL; ubo/vel/readback host-visible).
    VulkanBuffer radar_ubo_buf_{};
    VulkanBuffer radar_mat_buf_{};
    VulkanBuffer radar_vel_buf_{};
    VulkanBuffer radar_hit_dev_buf_{};
    VulkanBuffer radar_hit_readback_buf_{};
    uint32_t radar_hit_capacity_ = 0;

    // O(1) firing-table upload cache.
    bool lidar_beam_cache_valid_ = false;
    const void* lidar_beam_cache_ptr_ = nullptr;
    uint32_t lidar_beam_cache_count_ = 0;
    uint64_t lidar_beam_cache_fingerprint_ = 0;
    uint64_t lidar_beam_upload_count_ = 0;

    // LiDAR & Radar Sim2Real parameters.
    LidarDeskewTarget lidar_deskew_target_ = LidarDeskewTarget::kWindowEnd;
    float ambient_solar_irradiance_ = 0.0f;
    bool lidar_retro_bloom_enabled_ = true;

    uint32_t radar_az_bins_ = 96;
    uint32_t radar_el_bins_ = 16;
    float radar_spec_threshold_ = 0.15f;
    uint8_t radar_cull_mask_ = 0xFFu;
    GpuRadarSim2RealConfig radar_sim2real_{};

    // Optional explicit per-instance world CoM centers + dynamic glTF PBR material registry.
    std::vector<Vec3f> instance_com_world_;
    std::unordered_map<uint32_t, MeshMaterialPbr> dynamic_pbr_materials_;

    // Diagnostics.
    uint32_t last_lidar_compact_count_ = 0;
    VkDeviceSize last_lidar_readback_bytes_ = 0;
    uint32_t last_lidar_bloom_count_ = 0;
    uint32_t last_lidar_rain_clutter_count_ = 0;
    uint32_t last_radar_compact_count_ = 0;
    VkDeviceSize last_radar_readback_bytes_ = 0;

    std::vector<GpuRadarClusterMeta> last_radar_clusters_;
    std::vector<GpuRadarHit> last_raw_radar_hits_;
};

}  // namespace gs
