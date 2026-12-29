#include "engine/renderer/raster/multiview_pass.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>

namespace gs {

namespace {

struct alignas(16) GpuMultiviewCameraData {
    std::array<float, 16> view_proj{};
    std::array<float, 16> view_matrix{};
    std::array<float, 4> camera_pos_world{};
};
static_assert(sizeof(GpuMultiviewCameraData) == 144, "GpuMultiviewCameraData size mismatch");

struct alignas(16) GpuMultiviewUbo {
    std::array<GpuMultiviewCameraData, 6> views{};
    std::array<float, 4> sun_dir_intensity{};
    std::array<float, 4> sun_color_ambient{};
    std::array<float, 4> sky_color{};
    std::array<float, 4> ground_color{};
};
static_assert(sizeof(GpuMultiviewUbo) == 6 * 144 + 64, "GpuMultiviewUbo std140 size mismatch");

struct alignas(16) GpuMultiviewInstance {
    std::array<float, 16> model{};
    std::array<float, 4> base_color_roughness{};
    std::array<uint32_t, 4> ids{};
};
static_assert(sizeof(GpuMultiviewInstance) == 96, "GpuMultiviewInstance std430 size mismatch");

std::string DefaultMvSpvDir() {
#ifdef GS_SHADER_SPV_DIR
    return std::string(GS_SHADER_SPV_DIR);
#else
    return ".";
#endif
}

VkRenderPass CreatePassInternal(VkDevice dev, bool enable_multiview, uint32_t view_mask) {
    std::array<VkAttachmentDescription, 3> attachments{};
    // 0: Color RGBA32F
    attachments[0].format = VK_FORMAT_R32G32B32A32_SFLOAT;
    attachments[0].samples = VK_SAMPLE_COUNT_1_BIT;
    attachments[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachments[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    attachments[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    attachments[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachments[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    attachments[0].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

    // 1: Instance ID R32_UINT
    attachments[1].format = VK_FORMAT_R32_UINT;
    attachments[1].samples = VK_SAMPLE_COUNT_1_BIT;
    attachments[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachments[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    attachments[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    attachments[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachments[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    attachments[1].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

    // 2: Depth D32_SFLOAT
    attachments[2].format = VK_FORMAT_D32_SFLOAT;
    attachments[2].samples = VK_SAMPLE_COUNT_1_BIT;
    attachments[2].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachments[2].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachments[2].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    attachments[2].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachments[2].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    attachments[2].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    std::array<VkAttachmentReference, 2> color_refs{};
    color_refs[0] = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    color_refs[1] = {1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference depth_ref{2, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};

    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = static_cast<uint32_t>(color_refs.size());
    subpass.pColorAttachments = color_refs.data();
    subpass.pDepthStencilAttachment = &depth_ref;

    VkSubpassDependency dep{};
    dep.srcSubpass = VK_SUBPASS_EXTERNAL;
    dep.dstSubpass = 0;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

    VkRenderPassMultiviewCreateInfo mv_ci{};
    mv_ci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_MULTIVIEW_CREATE_INFO;
    mv_ci.subpassCount = 1;
    mv_ci.pViewMasks = &view_mask;
    mv_ci.correlationMaskCount = 1;
    mv_ci.pCorrelationMasks = &view_mask;

    VkRenderPassCreateInfo rp_ci{};
    rp_ci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rp_ci.pNext = enable_multiview ? &mv_ci : nullptr;
    rp_ci.attachmentCount = static_cast<uint32_t>(attachments.size());
    rp_ci.pAttachments = attachments.data();
    rp_ci.subpassCount = 1;
    rp_ci.pSubpasses = &subpass;
    rp_ci.dependencyCount = 1;
    rp_ci.pDependencies = &dep;

    VkRenderPass rp = VK_NULL_HANDLE;
    if (vkCreateRenderPass(dev, &rp_ci, nullptr, &rp) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return rp;
}

VkPipeline CreateGraphicsPipelineInternal(VkDevice dev,
                                          VkPipelineCache cache,
                                          VkRenderPass rp,
                                          VkPipelineLayout layout,
                                          VkShaderModule vert_mod,
                                          VkShaderModule frag_mod,
                                          uint32_t width,
                                          uint32_t height) {
    std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vert_mod;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = frag_mod;
    stages[1].pName = "main";

    VkVertexInputBindingDescription vbind{};
    vbind.binding = 0;
    vbind.stride = sizeof(MeshVertex);
    vbind.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    std::array<VkVertexInputAttributeDescription, 3> vattrs{};
    vattrs[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT, static_cast<uint32_t>(offsetof(MeshVertex, position))};
    vattrs[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT, static_cast<uint32_t>(offsetof(MeshVertex, normal))};
    vattrs[2] = {2, 0, VK_FORMAT_R32G32_SFLOAT, static_cast<uint32_t>(offsetof(MeshVertex, uv))};

    VkPipelineVertexInputStateCreateInfo vi_ci{};
    vi_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vi_ci.vertexBindingDescriptionCount = 1;
    vi_ci.pVertexBindingDescriptions = &vbind;
    vi_ci.vertexAttributeDescriptionCount = static_cast<uint32_t>(vattrs.size());
    vi_ci.pVertexAttributeDescriptions = vattrs.data();

    VkPipelineInputAssemblyStateCreateInfo ia_ci{};
    ia_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia_ci.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkViewport vp{0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f, 1.0f};
    VkRect2D scissor{{0, 0}, {width, height}};
    VkPipelineViewportStateCreateInfo vp_ci{};
    vp_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp_ci.viewportCount = 1;
    vp_ci.pViewports = &vp;
    vp_ci.scissorCount = 1;
    vp_ci.pScissors = &scissor;

    VkPipelineRasterizationStateCreateInfo rast_ci{};
    rast_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rast_ci.polygonMode = VK_POLYGON_MODE_FILL;
    rast_ci.cullMode = VK_CULL_MODE_NONE;
    rast_ci.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rast_ci.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms_ci{};
    ms_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms_ci.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo ds_ci{};
    ds_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds_ci.depthTestEnable = VK_TRUE;
    ds_ci.depthWriteEnable = VK_TRUE;
    ds_ci.depthCompareOp = VK_COMPARE_OP_LESS;

    std::array<VkPipelineColorBlendAttachmentState, 2> blend_atts{};
    for (auto& a : blend_atts) {
        a.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                           VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    }
    VkPipelineColorBlendStateCreateInfo cb_ci{};
    cb_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb_ci.attachmentCount = static_cast<uint32_t>(blend_atts.size());
    cb_ci.pAttachments = blend_atts.data();

    VkGraphicsPipelineCreateInfo pipe_ci{};
    pipe_ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipe_ci.stageCount = static_cast<uint32_t>(stages.size());
    pipe_ci.pStages = stages.data();
    pipe_ci.pVertexInputState = &vi_ci;
    pipe_ci.pInputAssemblyState = &ia_ci;
    pipe_ci.pViewportState = &vp_ci;
    pipe_ci.pRasterizationState = &rast_ci;
    pipe_ci.pMultisampleState = &ms_ci;
    pipe_ci.pDepthStencilState = &ds_ci;
    pipe_ci.pColorBlendState = &cb_ci;
    pipe_ci.layout = layout;
    pipe_ci.renderPass = rp;
    pipe_ci.subpass = 0;

    VkPipeline pipe = VK_NULL_HANDLE;
    if (vkCreateGraphicsPipelines(dev, cache, 1, &pipe_ci, nullptr, &pipe) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return pipe;
}

}  // namespace

MultiviewPass::~MultiviewPass() {
    Shutdown();
}

bool MultiviewPass::Initialize(VulkanContext& vk,
                               uint32_t width,
                               uint32_t height,
                               uint32_t view_count,
                               const std::string& spv_dir,
                               std::string* error_out) {
    Shutdown();

    if (!vk.IsInitialized()) {
        if (error_out) *error_out = "VulkanContext is not initialized";
        return false;
    }
    if (!vk.IsMultiviewEnabled()) {
        if (error_out) *error_out = "VK_KHR_multiview is not enabled on this Vulkan device";
        return false;
    }
    uint32_t max_views = std::min(kMaxViewsPerPass, vk.Capabilities().max_multiview_view_count);
    if (width == 0 || height == 0 || view_count == 0 || view_count > max_views) {
        if (error_out) {
            *error_out = "Invalid MultiviewPass dimensions or view_count=" +
                         std::to_string(view_count) + " (max=" + std::to_string(max_views) + ")";
        }
        return false;
    }

    vk_ = &vk;
    width_ = width;
    height_ = height;
    view_count_ = view_count;
    VkDevice dev = vk_->Device();

    const uint32_t view_mask = (1u << view_count_) - 1u;

    // 1. Render passes (Multiview + Single-view per-layer comparison).
    mv_render_pass_ = CreatePassInternal(dev, true, view_mask);
    single_render_pass_ = CreatePassInternal(dev, false, 0u);
    if (mv_render_pass_ == VK_NULL_HANDLE || single_render_pass_ == VK_NULL_HANDLE) {
        Shutdown();
        if (error_out) *error_out = "Failed to create multiview/single render passes";
        return false;
    }

    // 2. Descriptor layout & pipeline layout (with push constant view_override).
    std::array<VkDescriptorSetLayoutBinding, 2> bindings{};
    bindings[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr};

    VkDescriptorSetLayoutCreateInfo dsl_ci{};
    dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl_ci.bindingCount = static_cast<uint32_t>(bindings.size());
    dsl_ci.pBindings = bindings.data();
    if (vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &desc_layout_) != VK_SUCCESS) {
        Shutdown();
        if (error_out) *error_out = "Failed to create multiview descriptor set layout";
        return false;
    }

    VkPushConstantRange pc_range{};
    pc_range.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    pc_range.offset = 0;
    pc_range.size = sizeof(int32_t);

    VkPipelineLayoutCreateInfo pl_ci{};
    pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount = 1;
    pl_ci.pSetLayouts = &desc_layout_;
    pl_ci.pushConstantRangeCount = 1;
    pl_ci.pPushConstantRanges = &pc_range;
    if (vkCreatePipelineLayout(dev, &pl_ci, nullptr, &pipeline_layout_) != VK_SUCCESS) {
        Shutdown();
        if (error_out) *error_out = "Failed to create multiview pipeline layout";
        return false;
    }

    // 3. Load shaders and build both graphics pipelines.
    std::string dir = spv_dir.empty() ? DefaultMvSpvDir() : spv_dir;
    VkShaderModule vert_mod = vk_->LoadShaderModule(dir + "/multiview_pbr.vert.spv", error_out);
    VkShaderModule frag_mod = vk_->LoadShaderModule(dir + "/multiview_pbr.frag.spv", error_out);
    if (vert_mod == VK_NULL_HANDLE || frag_mod == VK_NULL_HANDLE) {
        if (vert_mod != VK_NULL_HANDLE) vkDestroyShaderModule(dev, vert_mod, nullptr);
        if (frag_mod != VK_NULL_HANDLE) vkDestroyShaderModule(dev, frag_mod, nullptr);
        Shutdown();
        return false;
    }

    mv_pipeline_ = CreateGraphicsPipelineInternal(
        dev, vk_->PipelineCache(), mv_render_pass_, pipeline_layout_, vert_mod, frag_mod, width_, height_);
    single_pipeline_ = CreateGraphicsPipelineInternal(
        dev, vk_->PipelineCache(), single_render_pass_, pipeline_layout_, vert_mod, frag_mod, width_, height_);
    vkDestroyShaderModule(dev, vert_mod, nullptr);
    vkDestroyShaderModule(dev, frag_mod, nullptr);
    if (mv_pipeline_ == VK_NULL_HANDLE || single_pipeline_ == VK_NULL_HANDLE) {
        Shutdown();
        if (error_out) *error_out = "Failed to create multiview graphics pipelines";
        return false;
    }

    // 4. Layered 2D array render targets + Multiview framebuffer + Per-layer framebuffers.
    if (!vk_->CreateImage2DArray(width_, height_, view_count_, VK_FORMAT_R32G32B32A32_SFLOAT,
                                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
                                 VramCategory::kRenderTargets, color_array_, error_out) ||
        !vk_->CreateImage2DArray(width_, height_, view_count_, VK_FORMAT_R32_UINT,
                                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
                                 VramCategory::kRenderTargets, inst_id_array_, error_out) ||
        !vk_->CreateImage2DArray(width_, height_, view_count_, VK_FORMAT_D32_SFLOAT,
                                 VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_IMAGE_ASPECT_DEPTH_BIT,
                                 VramCategory::kRenderTargets, depth_array_, error_out)) {
        Shutdown();
        return false;
    }

    // Multiview framebuffer uses 2D_ARRAY views and layers = 1 per Vulkan multiview spec.
    std::array<VkImageView, 3> mv_views = {color_array_.view, inst_id_array_.view, depth_array_.view};
    VkFramebufferCreateInfo fb_ci{};
    fb_ci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fb_ci.renderPass = mv_render_pass_;
    fb_ci.attachmentCount = static_cast<uint32_t>(mv_views.size());
    fb_ci.pAttachments = mv_views.data();
    fb_ci.width = width_;
    fb_ci.height = height_;
    fb_ci.layers = 1;
    if (vkCreateFramebuffer(dev, &fb_ci, nullptr, &mv_framebuffer_) != VK_SUCCESS) {
        Shutdown();
        if (error_out) *error_out = "Failed to create multiview framebuffer";
        return false;
    }

    // Per-layer 2D image views + framebuffers for per-view indirect draw comparison.
    per_layer_color_views_.resize(view_count_, VK_NULL_HANDLE);
    per_layer_inst_views_.resize(view_count_, VK_NULL_HANDLE);
    per_layer_depth_views_.resize(view_count_, VK_NULL_HANDLE);
    per_layer_framebuffers_.resize(view_count_, VK_NULL_HANDLE);

    for (uint32_t v = 0; v < view_count_; ++v) {
        auto make_layer_view = [&](VkImage img, VkFormat fmt, VkImageAspectFlags aspect, VkImageView& out_v) {
            VkImageViewCreateInfo vci{};
            vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vci.image = img;
            vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vci.format = fmt;
            vci.subresourceRange.aspectMask = aspect;
            vci.subresourceRange.baseMipLevel = 0;
            vci.subresourceRange.levelCount = 1;
            vci.subresourceRange.baseArrayLayer = v;
            vci.subresourceRange.layerCount = 1;
            return vkCreateImageView(dev, &vci, nullptr, &out_v) == VK_SUCCESS;
        };
        if (!make_layer_view(color_array_.image, VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
                             per_layer_color_views_[v]) ||
            !make_layer_view(inst_id_array_.image, VK_FORMAT_R32_UINT, VK_IMAGE_ASPECT_COLOR_BIT,
                             per_layer_inst_views_[v]) ||
            !make_layer_view(depth_array_.image, VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT,
                             per_layer_depth_views_[v])) {
            Shutdown();
            if (error_out) *error_out = "Failed to create per-layer image views";
            return false;
        }
        std::array<VkImageView, 3> lviews = {
            per_layer_color_views_[v], per_layer_inst_views_[v], per_layer_depth_views_[v]};
        VkFramebufferCreateInfo lfb_ci{};
        lfb_ci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        lfb_ci.renderPass = single_render_pass_;
        lfb_ci.attachmentCount = static_cast<uint32_t>(lviews.size());
        lfb_ci.pAttachments = lviews.data();
        lfb_ci.width = width_;
        lfb_ci.height = height_;
        lfb_ci.layers = 1;
        if (vkCreateFramebuffer(dev, &lfb_ci, nullptr, &per_layer_framebuffers_[v]) != VK_SUCCESS) {
            Shutdown();
            if (error_out) *error_out = "Failed to create per-layer framebuffer";
            return false;
        }
    }

    // 5. Descriptor pool, set, UBO, and readback staging buffers.
    std::array<VkDescriptorPoolSize, 2> pool_sizes{};
    pool_sizes[0] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2};
    pool_sizes[1] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};

    VkDescriptorPoolCreateInfo pool_ci{};
    pool_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_ci.maxSets = 2;
    pool_ci.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
    pool_ci.pPoolSizes = pool_sizes.data();
    if (vkCreateDescriptorPool(dev, &pool_ci, nullptr, &desc_pool_) != VK_SUCCESS) {
        Shutdown();
        if (error_out) *error_out = "Failed to create multiview descriptor pool";
        return false;
    }

    VkDescriptorSetAllocateInfo ds_ai{};
    ds_ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ds_ai.descriptorPool = desc_pool_;
    ds_ai.descriptorSetCount = 1;
    ds_ai.pSetLayouts = &desc_layout_;
    if (vkAllocateDescriptorSets(dev, &ds_ai, &desc_set_) != VK_SUCCESS) {
        Shutdown();
        if (error_out) *error_out = "Failed to allocate multiview descriptor set";
        return false;
    }

    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkDeviceSize total_pixels = static_cast<VkDeviceSize>(width_) * height_ * view_count_;
    if (!vk_->CreateBuffer(sizeof(GpuMultiviewUbo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, host_mem,
                           VramCategory::kOther, ubo_buf_, error_out) ||
        !vk_->CreateBuffer(total_pixels * sizeof(Vec4f), VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_mem,
                           VramCategory::kOutputBuffers, color_readback_buf_, error_out) ||
        !vk_->CreateBuffer(total_pixels * sizeof(uint32_t), VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_mem,
                           VramCategory::kOutputBuffers, inst_readback_buf_, error_out)) {
        Shutdown();
        return false;
    }

    initialized_ = true;
    return true;
}

void MultiviewPass::Shutdown() {
    if (vk_ && vk_->IsInitialized()) {
        VkDevice dev = vk_->Device();
        vkDeviceWaitIdle(dev);

        for (VkFramebuffer fb : per_layer_framebuffers_) {
            if (fb != VK_NULL_HANDLE) vkDestroyFramebuffer(dev, fb, nullptr);
        }
        per_layer_framebuffers_.clear();
        for (VkImageView v : per_layer_color_views_) {
            if (v != VK_NULL_HANDLE) vkDestroyImageView(dev, v, nullptr);
        }
        per_layer_color_views_.clear();
        for (VkImageView v : per_layer_inst_views_) {
            if (v != VK_NULL_HANDLE) vkDestroyImageView(dev, v, nullptr);
        }
        per_layer_inst_views_.clear();
        for (VkImageView v : per_layer_depth_views_) {
            if (v != VK_NULL_HANDLE) vkDestroyImageView(dev, v, nullptr);
        }
        per_layer_depth_views_.clear();

        if (mv_framebuffer_ != VK_NULL_HANDLE) {
            vkDestroyFramebuffer(dev, mv_framebuffer_, nullptr);
            mv_framebuffer_ = VK_NULL_HANDLE;
        }

        vk_->DestroyImage(color_array_);
        vk_->DestroyImage(inst_id_array_);
        vk_->DestroyImage(depth_array_);

        vk_->DestroyBuffer(ubo_buf_);
        vk_->DestroyBuffer(inst_ssbo_);
        vk_->DestroyBuffer(indirect_buf_);
        vk_->DestroyBuffer(vertex_buf_);
        vk_->DestroyBuffer(index_buf_);
        vk_->DestroyBuffer(color_readback_buf_);
        vk_->DestroyBuffer(inst_readback_buf_);

        if (mv_pipeline_ != VK_NULL_HANDLE) {
            vkDestroyPipeline(dev, mv_pipeline_, nullptr);
            mv_pipeline_ = VK_NULL_HANDLE;
        }
        if (single_pipeline_ != VK_NULL_HANDLE) {
            vkDestroyPipeline(dev, single_pipeline_, nullptr);
            single_pipeline_ = VK_NULL_HANDLE;
        }
        if (pipeline_layout_ != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(dev, pipeline_layout_, nullptr);
            pipeline_layout_ = VK_NULL_HANDLE;
        }
        if (desc_layout_ != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(dev, desc_layout_, nullptr);
            desc_layout_ = VK_NULL_HANDLE;
        }
        if (desc_pool_ != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(dev, desc_pool_, nullptr);
            desc_pool_ = VK_NULL_HANDLE;
            desc_set_ = VK_NULL_HANDLE;
        }
        if (mv_render_pass_ != VK_NULL_HANDLE) {
            vkDestroyRenderPass(dev, mv_render_pass_, nullptr);
            mv_render_pass_ = VK_NULL_HANDLE;
        }
        if (single_render_pass_ != VK_NULL_HANDLE) {
            vkDestroyRenderPass(dev, single_render_pass_, nullptr);
            single_render_pass_ = VK_NULL_HANDLE;
        }
    }
    vk_ = nullptr;
    initialized_ = false;
    width_ = 0;
    height_ = 0;
    view_count_ = 0;
}

bool MultiviewPass::UploadGeometry(const std::vector<MeshVertex>& vertices,
                                   const std::vector<uint32_t>& indices,
                                   std::string* error_out) {
    if (!initialized_ || vertices.empty() || indices.empty()) {
        if (error_out) *error_out = "Invalid UploadGeometry arguments";
        return false;
    }
    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkDeviceSize vbytes = vertices.size() * sizeof(MeshVertex);
    VkDeviceSize ibytes = indices.size() * sizeof(uint32_t);
    if (!vk_->CreateBuffer(vbytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, host_mem,
                           VramCategory::kMeshes, vertex_buf_, error_out) ||
        !vk_->CreateBuffer(ibytes, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, host_mem,
                           VramCategory::kMeshes, index_buf_, error_out)) {
        return false;
    }
    std::memcpy(vertex_buf_.mapped, vertices.data(), static_cast<size_t>(vbytes));
    std::memcpy(index_buf_.mapped, indices.data(), static_cast<size_t>(ibytes));
    return true;
}

bool MultiviewPass::UploadPerFrameBuffers(const std::vector<ViewDescriptor>& views,
                                          const std::vector<MultiviewInstanceInput>& instances,
                                          std::string* error_out) {
    if (views.size() != view_count_ || instances.empty()) {
        if (error_out) *error_out = "View count mismatch or empty instance list";
        return false;
    }

    GpuMultiviewUbo ubo{};
    for (uint32_t i = 0; i < view_count_; ++i) {
        Mat4f view_mat = views[i].ViewMatrix();
        Mat4f proj_mat = views[i].ProjMatrix();
        Mat4f vp = proj_mat * view_mat;
        ubo.views[i].view_proj = vp.m;
        ubo.views[i].view_matrix = view_mat.m;
        const auto& pos = views[i].t_world_cam.translation;
        ubo.views[i].camera_pos_world = {pos.x, pos.y, pos.z, 1.0f};
    }
    Vec3f sun = Vec3f{0.4f, 0.25f, 0.88f}.Normalized();
    ubo.sun_dir_intensity = {sun.x, sun.y, sun.z, 3.2f};
    ubo.sun_color_ambient = {1.0f, 0.96f, 0.90f, 0.28f};
    ubo.sky_color = {0.30f, 0.55f, 0.95f, 1.0f};
    ubo.ground_color = {0.18f, 0.16f, 0.14f, 1.0f};
    std::memcpy(ubo_buf_.mapped, &ubo, sizeof(ubo));

    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    VkDeviceSize inst_bytes = instances.size() * sizeof(GpuMultiviewInstance);
    bool rebind = false;
    if (inst_ssbo_.size < inst_bytes) {
        if (!vk_->CreateBuffer(inst_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                               VramCategory::kOther, inst_ssbo_, error_out)) {
            return false;
        }
        rebind = true;
    }

    std::vector<GpuMultiviewInstance> gpu_insts(instances.size());
    std::vector<VkDrawIndexedIndirectCommand> cmds(instances.size());
    for (size_t i = 0; i < instances.size(); ++i) {
        gpu_insts[i].model = instances[i].transform.ToMatrix().m;
        gpu_insts[i].base_color_roughness = {
            instances[i].base_color.x, instances[i].base_color.y,
            instances[i].base_color.z, instances[i].roughness};
        gpu_insts[i].ids = {instances[i].entity_id, instances[i].material_id,
                            instances[i].semantic_id, 0u};

        cmds[i].indexCount = instances[i].index_count;
        cmds[i].instanceCount = 1;
        cmds[i].firstIndex = instances[i].first_index;
        cmds[i].vertexOffset = instances[i].vertex_offset;
        cmds[i].firstInstance = static_cast<uint32_t>(i);
    }
    std::memcpy(inst_ssbo_.mapped, gpu_insts.data(), static_cast<size_t>(inst_bytes));

    VkDeviceSize ind_bytes = cmds.size() * sizeof(VkDrawIndexedIndirectCommand);
    if (indirect_buf_.size < ind_bytes) {
        if (!vk_->CreateBuffer(ind_bytes, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, host_mem,
                               VramCategory::kOther, indirect_buf_, error_out)) {
            return false;
        }
    }
    std::memcpy(indirect_buf_.mapped, cmds.data(), static_cast<size_t>(ind_bytes));

    if (rebind) {
        VkDescriptorBufferInfo ubo_info{ubo_buf_.buffer, 0, sizeof(GpuMultiviewUbo)};
        VkDescriptorBufferInfo ssbo_info{inst_ssbo_.buffer, 0, VK_WHOLE_SIZE};
        std::array<VkWriteDescriptorSet, 2> writes{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = desc_set_;
        writes[0].dstBinding = 0;
        writes[0].descriptorCount = 1;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        writes[0].pBufferInfo = &ubo_info;

        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = desc_set_;
        writes[1].dstBinding = 1;
        writes[1].descriptorCount = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[1].pBufferInfo = &ssbo_info;

        vkUpdateDescriptorSets(vk_->Device(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }
    return true;
}

bool MultiviewPass::ReadbackLayers(std::vector<MultiviewLayerOutput>& out_layers,
                                   std::string* error_out) {
    VkCommandBuffer cmd = vk_->BeginSingleTimeCommands();
    if (cmd == VK_NULL_HANDLE) {
        if (error_out) *error_out = "Failed to begin readback command buffer";
        return false;
    }

    VkBufferImageCopy region{};
    region.bufferOffset = 0;
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.mipLevel = 0;
    region.imageSubresource.baseArrayLayer = 0;
    region.imageSubresource.layerCount = view_count_;
    region.imageOffset = {0, 0, 0};
    region.imageExtent = {width_, height_, 1};

    vkCmdCopyImageToBuffer(cmd, color_array_.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           color_readback_buf_.buffer, 1, &region);
    vkCmdCopyImageToBuffer(cmd, inst_id_array_.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           inst_readback_buf_.buffer, 1, &region);

    if (!vk_->EndSingleTimeCommands(cmd)) {
        if (error_out) *error_out = "Multiview readback copy failed";
        return false;
    }

    const size_t layer_pixels = static_cast<size_t>(width_) * height_;
    const auto* all_colors = reinterpret_cast<const Vec4f*>(color_readback_buf_.mapped);
    const auto* all_ids = reinterpret_cast<const uint32_t*>(inst_readback_buf_.mapped);

    out_layers.resize(view_count_);
    for (uint32_t v = 0; v < view_count_; ++v) {
        out_layers[v].view_index = v;
        out_layers[v].width = width_;
        out_layers[v].height = height_;
        out_layers[v].hdr_color.assign(
            all_colors + static_cast<size_t>(v) * layer_pixels,
            all_colors + static_cast<size_t>(v + 1) * layer_pixels);
        out_layers[v].instance_ids.assign(
            all_ids + static_cast<size_t>(v) * layer_pixels,
            all_ids + static_cast<size_t>(v + 1) * layer_pixels);
    }
    return true;
}

MultiviewRenderResult MultiviewPass::RenderMultiview(
    const std::vector<ViewDescriptor>& views,
    const std::vector<MultiviewInstanceInput>& instances) {
    MultiviewRenderResult res{};
    if (!initialized_ || !vertex_buf_.IsValid() || !index_buf_.IsValid()) {
        res.message = "MultiviewPass not initialized or geometry not uploaded";
        return res;
    }
    if (!UploadPerFrameBuffers(views, instances, &res.message)) {
        return res;
    }

    const bool use_ts = (vk_->TimestampQueryPool() != VK_NULL_HANDLE &&
                         vk_->TimestampQueryCapacity() >= 2);
    auto t0 = std::chrono::steady_clock::now();

    VkCommandBuffer cmd = vk_->BeginSingleTimeCommands();
    if (use_ts) {
        vkCmdResetQueryPool(cmd, vk_->TimestampQueryPool(), 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk_->TimestampQueryPool(), 0);
    }

    std::array<VkClearValue, 3> clears{};
    clears[0].color.float32[0] = 0.05f;
    clears[0].color.float32[1] = 0.08f;
    clears[0].color.float32[2] = 0.14f;
    clears[0].color.float32[3] = 1.0f;
    clears[1].color.uint32[0] = 0u;
    clears[2].depthStencil = {1.0f, 0u};

    VkRenderPassBeginInfo rp_bi{};
    rp_bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rp_bi.renderPass = mv_render_pass_;
    rp_bi.framebuffer = mv_framebuffer_;
    rp_bi.renderArea = {{0, 0}, {width_, height_}};
    rp_bi.clearValueCount = static_cast<uint32_t>(clears.size());
    rp_bi.pClearValues = clears.data();

    vkCmdBeginRenderPass(cmd, &rp_bi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mv_pipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout_,
                            0, 1, &desc_set_, 0, nullptr);
    int32_t view_override = -1;  // Use hardware gl_ViewIndex!
    vkCmdPushConstants(cmd, pipeline_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(int32_t), &view_override);
    VkDeviceSize vb_offset = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buf_.buffer, &vb_offset);
    vkCmdBindIndexBuffer(cmd, index_buf_.buffer, 0, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexedIndirect(cmd, indirect_buf_.buffer, 0,
                             static_cast<uint32_t>(instances.size()),
                             sizeof(VkDrawIndexedIndirectCommand));
    vkCmdEndRenderPass(cmd);

    if (use_ts) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk_->TimestampQueryPool(), 1);
    }

    if (!vk_->EndSingleTimeCommands(cmd)) {
        res.message = "Multiview render submission failed";
        return res;
    }

    auto t1 = std::chrono::steady_clock::now();
    res.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (use_ts) {
        std::vector<double> ts;
        if (vk_->ReadTimestampsNs(0, 2, ts) && ts.size() == 2 && ts[1] >= ts[0]) {
            res.gpu_ms = (ts[1] - ts[0]) * 1e-6;
        }
    }

    if (!ReadbackLayers(res.layers, &res.message)) {
        return res;
    }

    res.ok = true;
    res.view_count = view_count_;
    res.render_pass_count = 1;
    res.draw_call_count = 1;
    return res;
}

MultiviewRenderResult MultiviewPass::RenderPerViewIndirect(
    const std::vector<ViewDescriptor>& views,
    const std::vector<MultiviewInstanceInput>& instances) {
    MultiviewRenderResult res{};
    if (!initialized_ || !vertex_buf_.IsValid() || !index_buf_.IsValid()) {
        res.message = "MultiviewPass not initialized or geometry not uploaded";
        return res;
    }
    if (!UploadPerFrameBuffers(views, instances, &res.message)) {
        return res;
    }

    const bool use_ts = (vk_->TimestampQueryPool() != VK_NULL_HANDLE &&
                         vk_->TimestampQueryCapacity() >= 2);
    auto t0 = std::chrono::steady_clock::now();

    VkCommandBuffer cmd = vk_->BeginSingleTimeCommands();
    if (use_ts) {
        vkCmdResetQueryPool(cmd, vk_->TimestampQueryPool(), 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk_->TimestampQueryPool(), 0);
    }

    std::array<VkClearValue, 3> clears{};
    clears[0].color.float32[0] = 0.05f;
    clears[0].color.float32[1] = 0.08f;
    clears[0].color.float32[2] = 0.14f;
    clears[0].color.float32[3] = 1.0f;
    clears[1].color.uint32[0] = 0u;
    clears[2].depthStencil = {1.0f, 0u};

    VkDeviceSize vb_offset = 0;
    for (uint32_t v = 0; v < view_count_; ++v) {
        VkRenderPassBeginInfo rp_bi{};
        rp_bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rp_bi.renderPass = single_render_pass_;
        rp_bi.framebuffer = per_layer_framebuffers_[v];
        rp_bi.renderArea = {{0, 0}, {width_, height_}};
        rp_bi.clearValueCount = static_cast<uint32_t>(clears.size());
        rp_bi.pClearValues = clears.data();

        vkCmdBeginRenderPass(cmd, &rp_bi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, single_pipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout_,
                                0, 1, &desc_set_, 0, nullptr);
        int32_t view_override = static_cast<int32_t>(v);
        vkCmdPushConstants(cmd, pipeline_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(int32_t), &view_override);
        vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buf_.buffer, &vb_offset);
        vkCmdBindIndexBuffer(cmd, index_buf_.buffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexedIndirect(cmd, indirect_buf_.buffer, 0,
                                 static_cast<uint32_t>(instances.size()),
                                 sizeof(VkDrawIndexedIndirectCommand));
        vkCmdEndRenderPass(cmd);
    }

    if (use_ts) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk_->TimestampQueryPool(), 1);
    }

    if (!vk_->EndSingleTimeCommands(cmd)) {
        res.message = "Per-view indirect render submission failed";
        return res;
    }

    auto t1 = std::chrono::steady_clock::now();
    res.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (use_ts) {
        std::vector<double> ts;
        if (vk_->ReadTimestampsNs(0, 2, ts) && ts.size() == 2 && ts[1] >= ts[0]) {
            res.gpu_ms = (ts[1] - ts[0]) * 1e-6;
        }
    }

    if (!ReadbackLayers(res.layers, &res.message)) {
        return res;
    }

    res.ok = true;
    res.view_count = view_count_;
    res.render_pass_count = view_count_;
    res.draw_call_count = view_count_;
    return res;
}

IndirectVsMultiviewBenchmarkResult MultiviewPass::BenchmarkIndirectVsMultiview(
    const std::vector<ViewDescriptor>& views,
    const std::vector<MultiviewInstanceInput>& instances,
    uint32_t iterations) {
    IndirectVsMultiviewBenchmarkResult out{};
    out.view_count = view_count_;
    out.width = width_;
    out.height = height_;
    out.iterations = std::max(1u, iterations);

    // 1. Run Per-View Indirect benchmark.
    double ind_gpu_sum = 0.0;
    double ind_wall_sum = 0.0;
    MultiviewRenderResult last_ind{};
    for (uint32_t i = 0; i < out.iterations; ++i) {
        last_ind = RenderPerViewIndirect(views, instances);
        if (!last_ind.ok) {
            out.message = "Per-view indirect failed: " + last_ind.message;
            return out;
        }
        ind_gpu_sum += last_ind.gpu_ms;
        ind_wall_sum += last_ind.wall_ms;
    }

    // 2. Run Multiview benchmark.
    double mv_gpu_sum = 0.0;
    double mv_wall_sum = 0.0;
    MultiviewRenderResult last_mv{};
    for (uint32_t i = 0; i < out.iterations; ++i) {
        last_mv = RenderMultiview(views, instances);
        if (!last_mv.ok) {
            out.message = "Multiview failed: " + last_mv.message;
            return out;
        }
        mv_gpu_sum += last_mv.gpu_ms;
        mv_wall_sum += last_mv.wall_ms;
    }

    // 3. Verify pixel-by-pixel equivalence between Multiview and Per-View Indirect outputs.
    float max_diff = 0.0f;
    uint32_t mismatches = 0;
    for (uint32_t v = 0; v < view_count_; ++v) {
        const auto& a = last_ind.layers[v];
        const auto& b = last_mv.layers[v];
        for (size_t i = 0; i < a.instance_ids.size(); ++i) {
            if (a.instance_ids[i] != b.instance_ids[i]) {
                mismatches++;
            }
            max_diff = std::max(max_diff, std::abs(a.hdr_color[i].x - b.hdr_color[i].x));
            max_diff = std::max(max_diff, std::abs(a.hdr_color[i].y - b.hdr_color[i].y));
            max_diff = std::max(max_diff, std::abs(a.hdr_color[i].z - b.hdr_color[i].z));
        }
    }

    out.ok = true;
    out.multiview_mean_gpu_ms = mv_gpu_sum / static_cast<double>(out.iterations);
    out.multiview_mean_wall_ms = mv_wall_sum / static_cast<double>(out.iterations);
    out.multiview_render_passes_per_iter = last_mv.render_pass_count;
    out.multiview_draw_calls_per_iter = last_mv.draw_call_count;

    out.indirect_mean_gpu_ms = ind_gpu_sum / static_cast<double>(out.iterations);
    out.indirect_mean_wall_ms = ind_wall_sum / static_cast<double>(out.iterations);
    out.indirect_render_passes_per_iter = last_ind.render_pass_count;
    out.indirect_draw_calls_per_iter = last_ind.draw_call_count;

    out.max_color_abs_diff = max_diff;
    out.instance_id_mismatches = mismatches;
    out.multiview_layers = std::move(last_mv.layers);
    return out;
}

}  // namespace gs
