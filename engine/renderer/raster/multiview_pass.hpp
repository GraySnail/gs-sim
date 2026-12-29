#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>
#include <vector>

#include "engine/assets/mesh_asset.hpp"
#include "engine/core/math/math_types.hpp"
#include "engine/rhi/vulkan/vulkan_context.hpp"
#include "engine/scene/gpu_scene.hpp"

namespace gs {

struct MultiviewInstanceInput {
    uint32_t entity_id = 1;
    uint32_t material_id = 1;
    uint32_t semantic_id = 0;
    Transform3f transform = Transform3f::Identity();
    Vec3f base_color{0.6f, 0.6f, 0.6f};
    float roughness = 0.4f;
    uint32_t first_index = 0;
    uint32_t index_count = 0;
    int32_t vertex_offset = 0;
};

struct MultiviewLayerOutput {
    uint32_t view_index = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<Vec4f> hdr_color;
    std::vector<uint32_t> instance_ids;
};

struct MultiviewRenderResult {
    bool ok = false;
    std::string message;
    uint32_t view_count = 0;
    uint32_t render_pass_count = 0;
    uint32_t draw_call_count = 0;
    double gpu_ms = 0.0;
    double wall_ms = 0.0;
    std::vector<MultiviewLayerOutput> layers;
};

struct IndirectVsMultiviewBenchmarkResult {
    bool ok = false;
    std::string message;
    uint32_t view_count = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t iterations = 0;

    double multiview_mean_gpu_ms = 0.0;
    double multiview_mean_wall_ms = 0.0;
    uint32_t multiview_render_passes_per_iter = 0;
    uint32_t multiview_draw_calls_per_iter = 0;

    double indirect_mean_gpu_ms = 0.0;
    double indirect_mean_wall_ms = 0.0;
    uint32_t indirect_render_passes_per_iter = 0;
    uint32_t indirect_draw_calls_per_iter = 0;

    float max_color_abs_diff = 0.0f;
    uint32_t instance_id_mismatches = 0;
    std::vector<MultiviewLayerOutput> multiview_layers;
};

// Real Vulkan VK_KHR_multiview layered 2D array render pass + Per-View Indirect Draw comparator.
class MultiviewPass {
public:
    static constexpr uint32_t kMaxViewsPerPass = 6;

    MultiviewPass() = default;
    ~MultiviewPass();

    MultiviewPass(const MultiviewPass&) = delete;
    MultiviewPass& operator=(const MultiviewPass&) = delete;

    bool Initialize(VulkanContext& vk,
                    uint32_t width,
                    uint32_t height,
                    uint32_t view_count,
                    const std::string& spv_dir = "",
                    std::string* error_out = nullptr);
    void Shutdown();

    bool IsInitialized() const { return initialized_; }
    uint32_t ViewCount() const { return view_count_; }
    uint32_t ViewMask() const { return (view_count_ > 0) ? ((1u << view_count_) - 1u) : 0u; }

    // Uploads shared vertex/index geometry used by Multiview and Per-View Indirect draw calls.
    bool UploadGeometry(const std::vector<MeshVertex>& vertices,
                        const std::vector<uint32_t>& indices,
                        std::string* error_out = nullptr);

    // Executes a single VK_KHR_multiview render pass rendering all views into a layered 2D array.
    MultiviewRenderResult RenderMultiview(const std::vector<ViewDescriptor>& views,
                                          const std::vector<MultiviewInstanceInput>& instances);

    // Executes N separate per-view render passes using vkCmdDrawIndexedIndirect.
    MultiviewRenderResult RenderPerViewIndirect(const std::vector<ViewDescriptor>& views,
                                                const std::vector<MultiviewInstanceInput>& instances);

    // Benchmarks Per-View Indirect Draw vs VK_KHR_multiview on identical cameras & geometry.
    IndirectVsMultiviewBenchmarkResult BenchmarkIndirectVsMultiview(
        const std::vector<ViewDescriptor>& views,
        const std::vector<MultiviewInstanceInput>& instances,
        uint32_t iterations = 3);

private:
    bool UploadPerFrameBuffers(const std::vector<ViewDescriptor>& views,
                               const std::vector<MultiviewInstanceInput>& instances,
                               std::string* error_out);
    bool ReadbackLayers(std::vector<MultiviewLayerOutput>& out_layers, std::string* error_out);

    VulkanContext* vk_ = nullptr;
    bool initialized_ = false;
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    uint32_t view_count_ = 0;

    VkRenderPass mv_render_pass_ = VK_NULL_HANDLE;
    VkRenderPass single_render_pass_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout desc_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;
    VkPipeline mv_pipeline_ = VK_NULL_HANDLE;
    VkPipeline single_pipeline_ = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkDescriptorSet desc_set_ = VK_NULL_HANDLE;

    VulkanImage color_array_{};    // VK_FORMAT_R32G32B32A32_SFLOAT, arrayLayers = view_count_
    VulkanImage inst_id_array_{};  // VK_FORMAT_R32_UINT, arrayLayers = view_count_
    VulkanImage depth_array_{};    // VK_FORMAT_D32_SFLOAT, arrayLayers = view_count_

    VkFramebuffer mv_framebuffer_ = VK_NULL_HANDLE;
    std::vector<VkImageView> per_layer_color_views_;
    std::vector<VkImageView> per_layer_inst_views_;
    std::vector<VkImageView> per_layer_depth_views_;
    std::vector<VkFramebuffer> per_layer_framebuffers_;

    VulkanBuffer ubo_buf_{};
    VulkanBuffer inst_ssbo_{};
    VulkanBuffer indirect_buf_{};
    VulkanBuffer vertex_buf_{};
    VulkanBuffer index_buf_{};
    VulkanBuffer color_readback_buf_{};
    VulkanBuffer inst_readback_buf_{};
};

}  // namespace gs
