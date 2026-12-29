#pragma once

#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/assets/mesh_asset.hpp"
#include "engine/core/math/math_types.hpp"
#include "engine/rhi/vulkan/vulkan_context.hpp"
#include "sensors/camera/distortion/ray_lut.hpp"

namespace gs {

// 8-bit hardware TLAS instance mask bits for independent proxy filtering.
namespace RtProxyMask {
constexpr uint8_t kVisual = 1u << 0;      // 0x01: Primary camera visual geometry
constexpr uint8_t kShadow = 1u << 1;      // 0x02: Shadow-casting proxy
constexpr uint8_t kReflection = 1u << 2;  // 0x04: Reflection proxy
constexpr uint8_t kRanging = 1u << 3;     // 0x08: LiDAR / ranging proxy
constexpr uint8_t kAll = 0xFFu;
}  // namespace RtProxyMask

struct RtBlasInfo {
    uint32_t mesh_id = 0;
    uint32_t vertex_count = 0;
    uint32_t triangle_count = 0;
    uint64_t uncompacted_bytes = 0;
    uint64_t compacted_bytes = 0;
    bool compacted = false;
    VkDeviceAddress device_address = 0;
};

struct RtInstanceDesc {
    uint32_t mesh_id = 0;
    uint32_t custom_id = 0;        // 24-bit VkAccelerationStructureInstanceKHR::instanceCustomIndex
    uint8_t mask = RtProxyMask::kAll;
    Transform3f transform = Transform3f::Identity();

    Vec3f base_color{0.6f, 0.6f, 0.6f};
    float roughness = 0.4f;
    float metallic = 0.0f;
    float reflectivity = 0.0f;     // >0 enables 1-bounce RT reflection ray
    float emissive_scale = 0.0f;
    uint32_t material_id = 1;
};

struct RtFisheyeRequest {
    std::shared_ptr<const RayDirectionLut> ray_lut;
    Transform3f t_world_cam = Transform3f::Identity();

    Vec3f sun_dir{0.5f, 0.3f, 0.8f};
    float sun_irradiance = 3.5f;
    Vec3f sun_color{1.0f, 0.96f, 0.90f};
    float ambient_strength = 0.25f;
    Vec3f sky_color{0.30f, 0.55f, 0.95f};
    float reflection_strength = 1.0f;
    Vec3f ground_color{0.18f, 0.16f, 0.14f};
    float shadow_bias_m = 0.01f;

    float t_min = 0.05f;
    float t_max = 500.0f;
    uint8_t primary_mask = RtProxyMask::kVisual;
    uint8_t shadow_mask = RtProxyMask::kShadow;
    uint8_t reflection_mask = RtProxyMask::kReflection;
    bool enable_shadows = true;
    bool enable_reflections = true;
};

struct RtFisheyePixelResult {
    Vec4f hdr_color{};
    float hit_distance = 0.0f;
    float shadow_visibility = 1.0f;  // 1.0 = lit, 0.0 = occluded by shadow ray
    bool reflection_hit = false;
    float reflection_distance = 0.0f;
    uint32_t instance_custom_id = 0;
    uint32_t primitive_id = 0;
    uint32_t material_id = 0;
    uint32_t reflection_custom_id = 0;
};

struct RtFisheyeResult {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<RtFisheyePixelResult> pixels;
    double gpu_ms = 0.0;
};

struct RtBatchRayQuery {
    Vec3f origin{};
    float t_min = 0.01f;
    Vec3f direction{1.0f, 0.0f, 0.0f};
    float t_max = 200.0f;
    uint8_t cull_mask = 0;  // 0 -> use default_mask passed to TraceBatchRays
};

struct RtBatchRayHit {
    bool hit = false;
    float distance = 0.0f;
    uint32_t instance_custom_id = 0;
    uint32_t primitive_id = 0;
    uint32_t instance_index = 0;
    Vec3f world_normal{};
};

// Real Vulkan 1.3 Hardware Ray Tracing Engine (VK_KHR_acceleration_structure + VK_KHR_ray_query).
// Manages triangle-mesh BLASes, dynamic TLAS builds/updates, and GL_EXT_ray_query compute execution.
class VulkanRtPipeline {
public:
    VulkanRtPipeline() = default;
    ~VulkanRtPipeline();

    VulkanRtPipeline(const VulkanRtPipeline&) = delete;
    VulkanRtPipeline& operator=(const VulkanRtPipeline&) = delete;

    bool Initialize(VulkanContext& vk,
                    const std::string& spv_dir = "",
                    std::string* error_out = nullptr);
    void Shutdown();

    bool IsInitialized() const { return initialized_; }

    // Builds (or rebuilds) a real Vulkan triangle-mesh BLAS with optional compaction size query.
    bool BuildBlas(uint32_t mesh_id,
                   const MeshGeometry& geometry,
                   bool allow_compaction = true,
                   RtBlasInfo* out_info = nullptr,
                   std::string* error_out = nullptr);

    const RtBlasInfo* FindBlas(uint32_t mesh_id) const;

    // Builds or updates the TLAS with per-instance transforms, custom IDs, and proxy masks.
    // Never rebuilds static BLASes!
    bool BuildOrUpdateTlas(const std::vector<RtInstanceDesc>& instances,
                           bool prefer_in_place_update = true,
                           double* out_gpu_ms = nullptr,
                           std::string* error_out = nullptr);

    // Mode 0: Fisheye primary rays (from RayDirectionLut) + 1-bounce RT reflection + sun shadow ray.
    bool TraceFisheye(const RtFisheyeRequest& request,
                      RtFisheyeResult& out_result,
                      std::string* error_out = nullptr);

    // Mode 1: Batch LiDAR / ranging ray queries directly against TLAS.
    bool TraceBatchRays(const std::vector<RtBatchRayQuery>& queries,
                        uint8_t default_mask,
                        std::vector<RtBatchRayHit>& out_hits,
                        double* out_gpu_ms = nullptr,
                        std::string* error_out = nullptr);

    uint64_t BlasBuildCount() const { return blas_build_count_; }
    uint64_t TlasBuildCount() const { return tlas_build_count_; }
    uint64_t TlasUpdateCount() const { return tlas_update_count_; }
    uint32_t TlasInstanceCount() const { return tlas_instance_count_; }
    VkAccelerationStructureKHR TlasHandle() const { return tlas_; }

private:
    struct BlasRecord {
        RtBlasInfo info{};
        VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
        VulkanBuffer as_buffer{};
        VulkanBuffer vertex_buffer{};
        VulkanBuffer index_buffer{};
        uint32_t combined_vertex_offset = 0;
        uint32_t combined_index_offset = 0;
        std::vector<Vec4f> host_positions;
        std::vector<uint32_t> host_indices;
    };

    bool UploadCombinedGeometryIfDirty(std::string* error_out);
    void UpdateDescriptorSet();
    void DestroyTlas();

    VulkanContext* vk_ = nullptr;
    bool initialized_ = false;

    VkDescriptorSetLayout desc_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkDescriptorSet desc_set_ = VK_NULL_HANDLE;

    VulkanBuffer ubo_buf_{};
    VulkanBuffer ray_lut_buf_{};
    VulkanBuffer inst_meta_buf_{};
    VulkanBuffer combined_vert_buf_{};
    VulkanBuffer combined_idx_buf_{};
    VulkanBuffer batch_in_buf_{};
    VulkanBuffer batch_out_buf_{};
    VulkanBuffer fisheye_out_buf_{};

    std::unordered_map<uint32_t, BlasRecord> blas_map_;
    bool combined_geom_dirty_ = true;

    VkAccelerationStructureKHR tlas_ = VK_NULL_HANDLE;
    VulkanBuffer tlas_buffer_{};
    VulkanBuffer tlas_instances_buf_{};
    VulkanBuffer tlas_scratch_buf_{};
    uint32_t tlas_instance_count_ = 0;
    VkDeviceSize tlas_update_scratch_size_ = 0;

    uint64_t blas_build_count_ = 0;
    uint64_t tlas_build_count_ = 0;
    uint64_t tlas_update_count_ = 0;
};

}  // namespace gs
