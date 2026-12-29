#pragma once

#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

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
    std::array<uint32_t, 4> meta{};              // x=valid, y=is_multipath, z=target_inst_id, w=reflector_inst_id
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
};

// Selects how triangle/instance material_id values in the Vulkan scene map to MaterialDatabase IDs.
enum class MaterialIdNamespace : uint8_t {
    kBuiltin = 0,       // material_id directly indexes BuiltinMaterialId (1..8) / custom DB IDs
    kPhotorealSlot = 1, // material_id indexes PhotorealMaterialSlot (1..23) -> PhotorealSlotToBuiltinMaterialId()
};

// Unified Vulkan 1.3 GL_EXT_ray_query compute pipeline for GPU LiDAR & SBR 2-Bounce Radar.
// Works seamlessly on NVIDIA RTX hardware RT and Mesa Lavapipe software Vulkan 1.3.
class GpuRangingSensorPipeline {
public:
    static constexpr uint32_t kMaxMaterialSlots = 256;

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
    // environmental surface state and uploads GPU material lookup SSBOs.
    bool UploadMaterialTables(const IMaterialDatabase* materials,
                              const DynamicSurfaceState& env_state,
                              std::string* err = nullptr,
                              MaterialIdNamespace id_namespace = MaterialIdNamespace::kBuiltin);
    bool UploadMaterialTables(const IMaterialDatabase* materials,
                              const DynamicSurfaceState& env_state,
                              MaterialIdNamespace id_namespace,
                              std::string* err = nullptr);

    // Configures SBR radar beam grid resolution (default: 96 azimuth x 16 elevation = 1536 rays).
    void SetRadarGridResolution(uint32_t az_bins, uint32_t el_bins);
    void SetRadarSpecularThreshold(float threshold);
    void SetRadarCullMask(uint8_t mask) { radar_cull_mask_ = mask; }

    // Dispatches lidar_rt.comp against the shared Vulkan 1.3 TLAS with per-beam motion distortion,
    // 1 or 5 subray beam divergence, transparent multi-echo marching, and 5-domain materials.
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

    // Dispatches radar_rt.comp (SBR 2-bounce multipath + exact Doppler velocity) against the
    // shared Vulkan 1.3 TLAS and clusters direct & multipath ghost returns into RadarFrameOutput.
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

    // Diagnostics from the most recent TraceRadarFrame() call (aligned 1:1 with out_frame.detections).
    const std::vector<GpuRadarClusterMeta>& LastRadarClusterMeta() const { return last_radar_clusters_; }
    const std::vector<GpuRadarHit>& LastRawRadarHits() const { return last_raw_radar_hits_; }
    uint64_t LidarBeamTableUploadCount() const { return lidar_beam_upload_count_; }

    // Helper to build a standalone BLAS/TLAS scene with the exact packed vertex/tri/instance
    // binary layout expected by photoreal_pt.comp, lidar_rt.comp, and radar_rt.comp.
    static bool BuildStandaloneScene(VulkanContext* ctx,
                                     const std::vector<PhotorealMeshInput>& meshes,
                                     const std::vector<PhotorealInstanceInput>& instances,
                                     StandaloneRangingScene& out_scene,
                                     std::string* err = nullptr);

private:
    bool CreatePipelines(const std::string& spv_dir, std::string* err);
    bool EnsureLidarBuffers(uint32_t beam_count, uint32_t max_echoes, std::string* err);
    bool EnsureRadarBuffers(uint32_t inst_count, uint32_t az_bins, uint32_t el_bins, std::string* err);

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

    VulkanBuffer lidar_ubo_buf_{};
    VulkanBuffer lidar_mat_buf_{};
    VulkanBuffer lidar_beam_buf_{};
    VulkanBuffer lidar_echo_buf_{};

    VulkanBuffer radar_ubo_buf_{};
    VulkanBuffer radar_mat_buf_{};
    VulkanBuffer radar_vel_buf_{};
    VulkanBuffer radar_hit_buf_{};

    bool lidar_beam_cache_valid_ = false;
    uint64_t lidar_beam_cache_hash_ = 0;
    uint32_t lidar_beam_cache_count_ = 0;
    uint64_t lidar_beam_upload_count_ = 0;

    uint32_t radar_az_bins_ = 96;
    uint32_t radar_el_bins_ = 16;
    float radar_spec_threshold_ = 0.25f;
    uint8_t radar_cull_mask_ = 0xFFu;

    std::vector<GpuRadarClusterMeta> last_radar_clusters_;
    std::vector<GpuRadarHit> last_raw_radar_hits_;
};

}  // namespace gs
