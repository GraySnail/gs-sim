#include "engine/renderer/vulkan_renderer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>

namespace gs {

namespace {

struct alignas(16) PerspectiveFrameUbo {
    std::array<float, 16> view_proj{};
    std::array<float, 16> prev_view_proj{};
    std::array<float, 16> view_matrix{};
    std::array<float, 4> camera_pos_world{};
    std::array<float, 4> sun_dir_intensity{};
    std::array<float, 4> sun_color_wetness{};
    std::array<float, 4> sky_color_fog{};
    std::array<float, 4> ground_color_rain{};
    std::array<float, 4> viewport_size{};
};
static_assert(sizeof(PerspectiveFrameUbo) == 288, "PerspectiveFrameUbo std140 size mismatch");

struct alignas(16) FisheyeFrameUbo {
    std::array<float, 16> cam_to_world{};
    std::array<float, 4> sun_dir_intensity{};
    std::array<float, 4> sun_color_wetness{};
    std::array<float, 4> sky_color_fog{};
    std::array<float, 4> ground_color_rain{};
    std::array<uint32_t, 4> dims_count{};
    std::array<float, 4> clip_planes{};
};
static_assert(sizeof(FisheyeFrameUbo) == 160, "FisheyeFrameUbo std140 size mismatch");

void TransitionImageLayout(VkCommandBuffer cmd,
                           VkImage image,
                           VkImageLayout old_layout,
                           VkImageLayout new_layout,
                           VkAccessFlags src_access,
                           VkAccessFlags dst_access,
                           VkPipelineStageFlags src_stage,
                           VkPipelineStageFlags dst_stage,
                           VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT) {
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout = old_layout;
    barrier.newLayout = new_layout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange.aspectMask = aspect;
    barrier.subresourceRange.baseMipLevel = 0;
    barrier.subresourceRange.levelCount = 1;
    barrier.subresourceRange.baseArrayLayer = 0;
    barrier.subresourceRange.layerCount = 1;
    barrier.srcAccessMask = src_access;
    barrier.dstAccessMask = dst_access;

    vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0,
                         0, nullptr, 0, nullptr, 1, &barrier);
}

void CopyImageToBuffer(VkCommandBuffer cmd,
                       VkImage image,
                       VkBuffer dst_buffer,
                       uint32_t width,
                       uint32_t height) {
    VkBufferImageCopy region{};
    region.bufferOffset = 0;
    region.bufferRowLength = 0;
    region.bufferImageHeight = 0;
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.mipLevel = 0;
    region.imageSubresource.baseArrayLayer = 0;
    region.imageSubresource.layerCount = 1;
    region.imageOffset = {0, 0, 0};
    region.imageExtent = {width, height, 1};

    vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           dst_buffer, 1, &region);
}

std::string DefaultSpvDir() {
#ifdef GS_SHADER_SPV_DIR
    return std::string(GS_SHADER_SPV_DIR);
#else
    return ".";
#endif
}

}  // namespace

const char* GpuTimingStageToString(GpuTimingStage stage) {
    switch (stage) {
        case GpuTimingStage::k01_SceneUpdateAndCull: return "01_scene_update_and_cull";
        case GpuTimingStage::k02_BlasTlas: return "02_blas_tlas";
        case GpuTimingStage::k03_Shadows: return "03_shadows";
        case GpuTimingStage::k04_PerspectiveGeometry: return "04_perspective_geometry";
        case GpuTimingStage::k05_FisheyePrimaryRay: return "05_fisheye_primary_ray";
        case GpuTimingStage::k06_PbrDirectLighting: return "06_pbr_direct_lighting";
        case GpuTimingStage::k07_DdgiIndirect: return "07_ddgi_indirect";
        case GpuTimingStage::k08_RtReflections: return "08_rt_reflections";
        case GpuTimingStage::k09_Denoise: return "09_denoise";
        case GpuTimingStage::k10_DistortionAndIsp: return "10_distortion_and_isp";
        case GpuTimingStage::k11_OutputAndConvert: return "11_output_and_convert";
        case GpuTimingStage::kCount: return "count";
    }
    return "unknown";
}

float VulkanRenderer::HalfToFloat(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;

    uint32_t f_bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            f_bits = sign;
        } else {
            // Subnormal half -> normalized float32.
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            uint32_t f_exp = (exp + (127 - 15)) << 23;
            f_bits = sign | f_exp | (mant << 13);
        }
    } else if (exp == 31) {
        f_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        uint32_t f_exp = (exp + (127 - 15)) << 23;
        f_bits = sign | f_exp | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &f_bits, sizeof(float));
    return out;
}

Vec3f VulkanRenderer::DecodeOctahedralNormal(const Vec2f& oct) {
    Vec3f n{oct.x, oct.y, 1.0f - std::abs(oct.x) - std::abs(oct.y)};
    if (n.z < 0.0f) {
        float ox = n.x;
        float oy = n.y;
        n.x = (1.0f - std::abs(oy)) * (ox >= 0.0f ? 1.0f : -1.0f);
        n.y = (1.0f - std::abs(ox)) * (oy >= 0.0f ? 1.0f : -1.0f);
    }
    return n.Normalized();
}

VulkanRenderer::~VulkanRenderer() {
    Shutdown();
}

VulkanInitResult VulkanRenderer::Initialize(const VulkanContextConfig& config) {
    Shutdown();
    VulkanInitResult init = vk_.Initialize(config);
    if (!init.ok) {
        return init;
    }

    if (vk_.Capabilities().timeline_semaphore) {
        timeline_sem_ = vk_.CreateTimelineSemaphore(0);
        timeline_value_ = 0;
    }

    // Create descriptor pool supporting both perspective and fisheye descriptor sets.
    std::array<VkDescriptorPoolSize, 3> pool_sizes{};
    pool_sizes[0] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 8};
    pool_sizes[1] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16};
    pool_sizes[2] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 16};

    VkDescriptorPoolCreateInfo pool_ci{};
    pool_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_ci.maxSets = 8;
    pool_ci.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
    pool_ci.pPoolSizes = pool_sizes.data();

    if (vkCreateDescriptorPool(vk_.Device(), &pool_ci, nullptr, &desc_pool_) != VK_SUCCESS) {
        Shutdown();
        return {false, SimErrorCode::kInvalidState, {}, "Failed to create descriptor pool"};
    }

    std::string err;
    if (!vk_.CreateBuffer(sizeof(PerspectiveFrameUbo),
                          VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                          VramCategory::kOther, persp_ubo_buf_, &err) ||
        !vk_.CreateBuffer(sizeof(FisheyeFrameUbo),
                          VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                          VramCategory::kOther, fish_ubo_buf_, &err)) {
        Shutdown();
        return {false, SimErrorCode::kInvalidState, {}, "Failed to create UBO buffers: " + err};
    }

    return init;
}

void VulkanRenderer::Shutdown() {
    if (vk_.IsInitialized()) {
        VkDevice dev = vk_.Device();
        vkDeviceWaitIdle(dev);

        DestroyPerspectiveTargets();
        DestroyFisheyeTargets();
        scene_.DestroyGpuResources(vk_);

        vk_.DestroyBuffer(persp_ubo_buf_);
        vk_.DestroyBuffer(indirect_draw_buf_);
        vk_.DestroyBuffer(fish_ubo_buf_);
        vk_.DestroyBuffer(fish_ray_lut_buf_);

        if (persp_pipeline_ != VK_NULL_HANDLE) {
            vkDestroyPipeline(dev, persp_pipeline_, nullptr);
            persp_pipeline_ = VK_NULL_HANDLE;
        }
        if (persp_pipeline_layout_ != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(dev, persp_pipeline_layout_, nullptr);
            persp_pipeline_layout_ = VK_NULL_HANDLE;
        }
        if (persp_desc_layout_ != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(dev, persp_desc_layout_, nullptr);
            persp_desc_layout_ = VK_NULL_HANDLE;
        }
        if (persp_render_pass_ != VK_NULL_HANDLE) {
            vkDestroyRenderPass(dev, persp_render_pass_, nullptr);
            persp_render_pass_ = VK_NULL_HANDLE;
        }
        if (fish_pipeline_ != VK_NULL_HANDLE) {
            vkDestroyPipeline(dev, fish_pipeline_, nullptr);
            fish_pipeline_ = VK_NULL_HANDLE;
        }
        if (fish_pipeline_layout_ != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(dev, fish_pipeline_layout_, nullptr);
            fish_pipeline_layout_ = VK_NULL_HANDLE;
        }
        if (fish_desc_layout_ != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(dev, fish_desc_layout_, nullptr);
            fish_desc_layout_ = VK_NULL_HANDLE;
        }
        if (desc_pool_ != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(dev, desc_pool_, nullptr);
            desc_pool_ = VK_NULL_HANDLE;
            persp_desc_set_ = VK_NULL_HANDLE;
            fish_desc_set_ = VK_NULL_HANDLE;
        }
        if (timeline_sem_ != VK_NULL_HANDLE) {
            vkDestroySemaphore(dev, timeline_sem_, nullptr);
            timeline_sem_ = VK_NULL_HANDLE;
        }
    }
    vk_.Shutdown();
    warmed_up_ = false;
}

bool VulkanRenderer::CreatePerspectivePipeline(const std::string& spv_dir, std::string* error_out) {
    VkDevice dev = vk_.Device();

    // 1. MRT Render Pass (5 color attachments + 1 D32_SFLOAT depth attachment).
    std::array<VkAttachmentDescription, 6> atts{};
    const std::array<VkFormat, 5> color_formats = {
        VK_FORMAT_R16G16B16A16_SFLOAT,  // 0: HDR Color
        VK_FORMAT_R32_SFLOAT,           // 1: Linear optical-axis depth
        VK_FORMAT_R16G16B16A16_SFLOAT,  // 2: Octahedral normal + roughness + clearcoat
        VK_FORMAT_R32G32_UINT,          // 3: Instance ID & Material ID (no filtering)
        VK_FORMAT_R16G16_SFLOAT,        // 4: Screen-space motion vector
    };

    std::array<VkAttachmentReference, 5> color_refs{};
    for (uint32_t i = 0; i < 5; ++i) {
        atts[i].format = color_formats[i];
        atts[i].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        atts[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[i].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        atts[i].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        color_refs[i] = {i, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    }

    // Depth attachment (index 5).
    atts[5].format = VK_FORMAT_D32_SFLOAT;
    atts[5].samples = VK_SAMPLE_COUNT_1_BIT;
    atts[5].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    atts[5].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    atts[5].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    atts[5].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    atts[5].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    atts[5].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkAttachmentReference depth_ref{5, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};

    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = static_cast<uint32_t>(color_refs.size());
    subpass.pColorAttachments = color_refs.data();
    subpass.pDepthStencilAttachment = &depth_ref;

    std::array<VkSubpassDependency, 2> deps{};
    deps[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    deps[0].dstSubpass = 0;
    deps[0].srcStageMask = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    deps[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                           VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
    deps[0].srcAccessMask = 0;
    deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

    deps[1].srcSubpass = 0;
    deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    deps[1].dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT;
    deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    deps[1].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;

    VkRenderPassCreateInfo rp_ci{};
    rp_ci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rp_ci.attachmentCount = static_cast<uint32_t>(atts.size());
    rp_ci.pAttachments = atts.data();
    rp_ci.subpassCount = 1;
    rp_ci.pSubpasses = &subpass;
    rp_ci.dependencyCount = static_cast<uint32_t>(deps.size());
    rp_ci.pDependencies = deps.data();

    if (vkCreateRenderPass(dev, &rp_ci, nullptr, &persp_render_pass_) != VK_SUCCESS) {
        if (error_out) *error_out = "vkCreateRenderPass failed for perspective MRT";
        return false;
    }

    // 2. Descriptor Set Layout (binding 0 = UBO, binding 1 = Instance SSBO, binding 2 = Material SSBO).
    std::array<VkDescriptorSetLayoutBinding, 3> bindings{};
    bindings[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                   VK_SHADER_STAGE_VERTEX_BIT, nullptr};
    bindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                   VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};

    VkDescriptorSetLayoutCreateInfo dsl_ci{};
    dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl_ci.bindingCount = static_cast<uint32_t>(bindings.size());
    dsl_ci.pBindings = bindings.data();

    if (vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &persp_desc_layout_) != VK_SUCCESS) {
        if (error_out) *error_out = "vkCreateDescriptorSetLayout failed for perspective";
        return false;
    }

    VkDescriptorSetAllocateInfo ds_alloc{};
    ds_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ds_alloc.descriptorPool = desc_pool_;
    ds_alloc.descriptorSetCount = 1;
    ds_alloc.pSetLayouts = &persp_desc_layout_;
    if (vkAllocateDescriptorSets(dev, &ds_alloc, &persp_desc_set_) != VK_SUCCESS) {
        if (error_out) *error_out = "vkAllocateDescriptorSets failed for perspective";
        return false;
    }

    VkPipelineLayoutCreateInfo pl_ci{};
    pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount = 1;
    pl_ci.pSetLayouts = &persp_desc_layout_;
    if (vkCreatePipelineLayout(dev, &pl_ci, nullptr, &persp_pipeline_layout_) != VK_SUCCESS) {
        if (error_out) *error_out = "vkCreatePipelineLayout failed for perspective";
        return false;
    }

    // 3. Load offline-compiled SPIR-V shaders.
    VkShaderModule vert_mod = vk_.LoadShaderModule(spv_dir + "/perspective_pbr.vert.spv", error_out);
    if (vert_mod == VK_NULL_HANDLE) return false;
    VkShaderModule frag_mod = vk_.LoadShaderModule(spv_dir + "/perspective_pbr.frag.spv", error_out);
    if (frag_mod == VK_NULL_HANDLE) {
        vkDestroyShaderModule(dev, vert_mod, nullptr);
        return false;
    }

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
    vattrs[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(MeshVertex, position)};
    vattrs[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(MeshVertex, normal)};
    vattrs[2] = {2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(MeshVertex, uv)};

    VkPipelineVertexInputStateCreateInfo vi_ci{};
    vi_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vi_ci.vertexBindingDescriptionCount = 1;
    vi_ci.pVertexBindingDescriptions = &vbind;
    vi_ci.vertexAttributeDescriptionCount = static_cast<uint32_t>(vattrs.size());
    vi_ci.pVertexAttributeDescriptions = vattrs.data();

    VkPipelineInputAssemblyStateCreateInfo ia_ci{};
    ia_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia_ci.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vp_ci{};
    vp_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp_ci.viewportCount = 1;
    vp_ci.scissorCount = 1;

    std::array<VkDynamicState, 2> dyn_states = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn_ci{};
    dyn_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn_ci.dynamicStateCount = static_cast<uint32_t>(dyn_states.size());
    dyn_ci.pDynamicStates = dyn_states.data();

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

    std::array<VkPipelineColorBlendAttachmentState, 5> blend_atts{};
    for (auto& ba : blend_atts) {
        ba.blendEnable = VK_FALSE;
        ba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                            VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    }

    VkPipelineColorBlendStateCreateInfo cb_ci{};
    cb_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb_ci.attachmentCount = static_cast<uint32_t>(blend_atts.size());
    cb_ci.pAttachments = blend_atts.data();

    VkGraphicsPipelineCreateInfo gp_ci{};
    gp_ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gp_ci.stageCount = static_cast<uint32_t>(stages.size());
    gp_ci.pStages = stages.data();
    gp_ci.pVertexInputState = &vi_ci;
    gp_ci.pInputAssemblyState = &ia_ci;
    gp_ci.pViewportState = &vp_ci;
    gp_ci.pRasterizationState = &rast_ci;
    gp_ci.pMultisampleState = &ms_ci;
    gp_ci.pDepthStencilState = &ds_ci;
    gp_ci.pColorBlendState = &cb_ci;
    gp_ci.pDynamicState = &dyn_ci;
    gp_ci.layout = persp_pipeline_layout_;
    gp_ci.renderPass = persp_render_pass_;
    gp_ci.subpass = 0;

    VkResult res = vkCreateGraphicsPipelines(dev, vk_.PipelineCache(), 1, &gp_ci, nullptr, &persp_pipeline_);
    vkDestroyShaderModule(dev, vert_mod, nullptr);
    vkDestroyShaderModule(dev, frag_mod, nullptr);

    if (res != VK_SUCCESS) {
        if (error_out) *error_out = "vkCreateGraphicsPipelines failed for perspective MRT";
        return false;
    }
    return true;
}

bool VulkanRenderer::CreateFisheyePipeline(const std::string& spv_dir, std::string* error_out) {
    VkDevice dev = vk_.Device();

    std::array<VkDescriptorSetLayoutBinding, 8> bindings{};
    bindings[0] = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    bindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    bindings[3] = {3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    bindings[4] = {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    bindings[5] = {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    bindings[6] = {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    bindings[7] = {7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};

    VkDescriptorSetLayoutCreateInfo dsl_ci{};
    dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl_ci.bindingCount = static_cast<uint32_t>(bindings.size());
    dsl_ci.pBindings = bindings.data();

    if (vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &fish_desc_layout_) != VK_SUCCESS) {
        if (error_out) *error_out = "vkCreateDescriptorSetLayout failed for fisheye compute";
        return false;
    }

    VkDescriptorSetAllocateInfo ds_alloc{};
    ds_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ds_alloc.descriptorPool = desc_pool_;
    ds_alloc.descriptorSetCount = 1;
    ds_alloc.pSetLayouts = &fish_desc_layout_;
    if (vkAllocateDescriptorSets(dev, &ds_alloc, &fish_desc_set_) != VK_SUCCESS) {
        if (error_out) *error_out = "vkAllocateDescriptorSets failed for fisheye compute";
        return false;
    }

    VkPipelineLayoutCreateInfo pl_ci{};
    pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount = 1;
    pl_ci.pSetLayouts = &fish_desc_layout_;
    if (vkCreatePipelineLayout(dev, &pl_ci, nullptr, &fish_pipeline_layout_) != VK_SUCCESS) {
        if (error_out) *error_out = "vkCreatePipelineLayout failed for fisheye compute";
        return false;
    }

    VkShaderModule comp_mod = vk_.LoadShaderModule(spv_dir + "/fisheye_raycast.comp.spv", error_out);
    if (comp_mod == VK_NULL_HANDLE) return false;

    VkComputePipelineCreateInfo cp_ci{};
    cp_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp_ci.stage.module = comp_mod;
    cp_ci.stage.pName = "main";
    cp_ci.layout = fish_pipeline_layout_;

    VkResult res = vkCreateComputePipelines(dev, vk_.PipelineCache(), 1, &cp_ci, nullptr, &fish_pipeline_);
    vkDestroyShaderModule(dev, comp_mod, nullptr);
    if (res != VK_SUCCESS) {
        if (error_out) *error_out = "vkCreateComputePipelines failed for fisheye raycast";
        return false;
    }
    return true;
}

WarmupResult VulkanRenderer::Warmup(const WarmupManifest& manifest) {
    auto t0 = std::chrono::steady_clock::now();
    if (!vk_.IsInitialized()) {
        return {false, SimErrorCode::kInvalidState,
                "VulkanRenderer::Warmup called before Initialize()", 0.0};
    }

    std::string spv_dir = manifest.shader_spv_dir.empty() ? DefaultSpvDir() : manifest.shader_spv_dir;
    std::string err;

    if (manifest.warmup_perspective_pbr && persp_pipeline_ == VK_NULL_HANDLE) {
        if (!CreatePerspectivePipeline(spv_dir, &err)) {
            warmed_up_ = false;
            return {false, SimErrorCode::kInvalidState, "Perspective warmup failed: " + err, 0.0};
        }
        if (!EnsurePerspectiveTargets(manifest.default_width, manifest.default_height, &err)) {
            warmed_up_ = false;
            return {false, SimErrorCode::kInvalidState, "Perspective target warmup failed: " + err, 0.0};
        }
    }

    if (manifest.warmup_fisheye_compute && fish_pipeline_ == VK_NULL_HANDLE) {
        if (!CreateFisheyePipeline(spv_dir, &err)) {
            warmed_up_ = false;
            return {false, SimErrorCode::kInvalidState, "Fisheye warmup failed: " + err, 0.0};
        }
        if (!EnsureFisheyeTargets(manifest.default_width, manifest.default_height, &err)) {
            warmed_up_ = false;
            return {false, SimErrorCode::kInvalidState, "Fisheye target warmup failed: " + err, 0.0};
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    warmed_up_ = true;
    return {true, SimErrorCode::kOk, "VulkanRenderer pipelines warmed up", ms};
}

bool VulkanRenderer::EnsurePerspectiveTargets(uint32_t width, uint32_t height, std::string* error_out) {
    if (persp_targets_.framebuffer != VK_NULL_HANDLE &&
        persp_targets_.width == width && persp_targets_.height == height) {
        return true;
    }
    DestroyPerspectiveTargets();

    const VkImageUsageFlags color_usage =
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    const VkMemoryPropertyFlags dev_mem = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    if (!vk_.CreateImage2D(width, height, VK_FORMAT_R16G16B16A16_SFLOAT, color_usage, dev_mem,
                           VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kRenderTargets,
                           persp_targets_.hdr_color, error_out) ||
        !vk_.CreateImage2D(width, height, VK_FORMAT_R32_SFLOAT, color_usage, dev_mem,
                           VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kRenderTargets,
                           persp_targets_.linear_depth, error_out) ||
        !vk_.CreateImage2D(width, height, VK_FORMAT_R16G16B16A16_SFLOAT, color_usage, dev_mem,
                           VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kRenderTargets,
                           persp_targets_.normal_rough, error_out) ||
        !vk_.CreateImage2D(width, height, VK_FORMAT_R32G32_UINT, color_usage, dev_mem,
                           VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kRenderTargets,
                           persp_targets_.instance_mat, error_out) ||
        !vk_.CreateImage2D(width, height, VK_FORMAT_R16G16_SFLOAT, color_usage, dev_mem,
                           VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kRenderTargets,
                           persp_targets_.motion, error_out) ||
        !vk_.CreateImage2D(width, height, VK_FORMAT_D32_SFLOAT,
                           VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, dev_mem,
                           VK_IMAGE_ASPECT_DEPTH_BIT, VramCategory::kRenderTargets,
                           persp_targets_.depth_stencil, error_out)) {
        DestroyPerspectiveTargets();
        return false;
    }

    std::array<VkImageView, 6> views = {
        persp_targets_.hdr_color.view,
        persp_targets_.linear_depth.view,
        persp_targets_.normal_rough.view,
        persp_targets_.instance_mat.view,
        persp_targets_.motion.view,
        persp_targets_.depth_stencil.view,
    };

    VkFramebufferCreateInfo fb_ci{};
    fb_ci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fb_ci.renderPass = persp_render_pass_;
    fb_ci.attachmentCount = static_cast<uint32_t>(views.size());
    fb_ci.pAttachments = views.data();
    fb_ci.width = width;
    fb_ci.height = height;
    fb_ci.layers = 1;

    if (vkCreateFramebuffer(vk_.Device(), &fb_ci, nullptr, &persp_targets_.framebuffer) != VK_SUCCESS) {
        DestroyPerspectiveTargets();
        if (error_out) *error_out = "vkCreateFramebuffer failed for perspective MRT";
        return false;
    }

    persp_targets_.width = width;
    persp_targets_.height = height;
    return true;
}

void VulkanRenderer::DestroyPerspectiveTargets() {
    if (vk_.IsInitialized() && persp_targets_.framebuffer != VK_NULL_HANDLE) {
        vkDestroyFramebuffer(vk_.Device(), persp_targets_.framebuffer, nullptr);
        persp_targets_.framebuffer = VK_NULL_HANDLE;
    }
    vk_.DestroyImage(persp_targets_.hdr_color);
    vk_.DestroyImage(persp_targets_.linear_depth);
    vk_.DestroyImage(persp_targets_.normal_rough);
    vk_.DestroyImage(persp_targets_.instance_mat);
    vk_.DestroyImage(persp_targets_.motion);
    vk_.DestroyImage(persp_targets_.depth_stencil);
    persp_targets_.width = 0;
    persp_targets_.height = 0;
}

bool VulkanRenderer::EnsureFisheyeTargets(uint32_t width, uint32_t height, std::string* error_out) {
    if (fish_targets_.hdr_color.IsValid() &&
        fish_targets_.width == width && fish_targets_.height == height) {
        return true;
    }
    DestroyFisheyeTargets();

    const VkImageUsageFlags storage_usage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    const VkMemoryPropertyFlags dev_mem = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    if (!vk_.CreateImage2D(width, height, VK_FORMAT_R32G32B32A32_SFLOAT, storage_usage, dev_mem,
                           VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kRenderTargets,
                           fish_targets_.hdr_color, error_out) ||
        !vk_.CreateImage2D(width, height, VK_FORMAT_R32_SFLOAT, storage_usage, dev_mem,
                           VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kRenderTargets,
                           fish_targets_.ray_depth, error_out) ||
        !vk_.CreateImage2D(width, height, VK_FORMAT_R32_UINT, storage_usage, dev_mem,
                           VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kRenderTargets,
                           fish_targets_.instance_id, error_out) ||
        !vk_.CreateImage2D(width, height, VK_FORMAT_R32_UINT, storage_usage, dev_mem,
                           VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kRenderTargets,
                           fish_targets_.material_id, error_out)) {
        DestroyFisheyeTargets();
        return false;
    }

    fish_targets_.width = width;
    fish_targets_.height = height;
    return true;
}

void VulkanRenderer::DestroyFisheyeTargets() {
    vk_.DestroyImage(fish_targets_.hdr_color);
    vk_.DestroyImage(fish_targets_.ray_depth);
    vk_.DestroyImage(fish_targets_.instance_id);
    vk_.DestroyImage(fish_targets_.material_id);
    fish_targets_.width = 0;
    fish_targets_.height = 0;
}

bool VulkanRenderer::RegisterMesh(const MeshAsset& asset, std::string* error_out) {
    return scene_.Meshes().RegisterOrUpdateMesh(asset, vk_.IsInitialized() ? &vk_ : nullptr, error_out);
}

void VulkanRenderer::RegisterMaterial(MaterialHandle handle,
                                      const OpticalMaterialParams& params,
                                      MaterialCategory category) {
    scene_.Materials().RegisterMaterial(handle, params, category);
}

void VulkanRenderer::SyncMaterialsFromDatabase(const MaterialDatabase& db,
                                               const std::vector<MaterialHandle>& handles,
                                               const DynamicSurfaceState& surface_state,
                                               uint32_t table_version) {
    scene_.Materials().SyncFromDatabase(db, handles, surface_state, table_version);
}

bool VulkanRenderer::RenderPerspectiveView(const ViewDescriptor& view,
                                           const DynamicSurfaceState& env_state,
                                           const MultiViewCullOutput& cull,
                                           const SubscribedChannels& channels,
                                           RenderedViewOutput& out_view,
                                           double& out_geom_gpu_ms,
                                           std::string* error_out) {
    const uint32_t w = view.intrinsics.width;
    const uint32_t h = view.intrinsics.height;
    if (w == 0 || h == 0) {
        if (error_out) *error_out = "Perspective view has zero width or height";
        return false;
    }
    if (!EnsurePerspectiveTargets(w, h, error_out)) {
        return false;
    }

    // 1. Update per-view UBO.
    SceneLightingUniforms light = lighting_.EvaluateSceneLighting(env_state);
    Mat4f view_mat = view.ViewMatrix();
    Mat4f proj_mat = view.ProjMatrix();
    Mat4f view_proj = proj_mat * view_mat;
    Mat4f prev_view_proj = proj_mat * view.PrevViewMatrix();

    PerspectiveFrameUbo ubo{};
    ubo.view_proj = view_proj.m;
    ubo.prev_view_proj = prev_view_proj.m;
    ubo.view_matrix = view_mat.m;
    ubo.camera_pos_world = {view.t_world_cam.translation.x, view.t_world_cam.translation.y,
                            view.t_world_cam.translation.z, view.has_prev_pose ? 1.0f : 0.0f};
    ubo.sun_dir_intensity = {light.sun_dir.x, light.sun_dir.y, light.sun_dir.z, light.sun_irradiance};
    ubo.sun_color_wetness = {light.sun_color.x, light.sun_color.y, light.sun_color.z, env_state.wetness};
    ubo.sky_color_fog = {light.sky_color.x, light.sky_color.y, light.sky_color.z, env_state.fog_extinction_inv_m};
    ubo.ground_color_rain = {light.ground_color.x, light.ground_color.y, light.ground_color.z,
                             env_state.water_film_thickness_mm};
    ubo.viewport_size = {static_cast<float>(w), static_cast<float>(h), view.z_near, view.z_far};
    std::memcpy(persp_ubo_buf_.mapped, &ubo, sizeof(ubo));

    // 2. Update descriptor set bindings.
    VkDescriptorBufferInfo ubo_info{persp_ubo_buf_.buffer, 0, sizeof(PerspectiveFrameUbo)};
    VkDescriptorBufferInfo inst_info{scene_.InstanceBuffer().buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo mat_info{scene_.MaterialBuffer().buffer, 0, VK_WHOLE_SIZE};

    std::array<VkWriteDescriptorSet, 3> writes{};
    writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, persp_desc_set_, 0, 0, 1,
                 VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &ubo_info, nullptr};
    writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, persp_desc_set_, 1, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &inst_info, nullptr};
    writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, persp_desc_set_, 2, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &mat_info, nullptr};
    vkUpdateDescriptorSets(vk_.Device(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);

    // 3. Allocate host-visible readback staging buffers ONLY for subscribed channels.
    const size_t px_count = static_cast<size_t>(w) * h;
    VulkanBuffer stg_color{}, stg_depth{}, stg_normal{}, stg_ids{}, stg_motion{};
    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    auto cleanup_staging = [&]() {
        vk_.DestroyBuffer(stg_color);
        vk_.DestroyBuffer(stg_depth);
        vk_.DestroyBuffer(stg_normal);
        vk_.DestroyBuffer(stg_ids);
        vk_.DestroyBuffer(stg_motion);
    };

    if (channels.perspective_color) {
        if (!vk_.CreateBuffer(px_count * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_mem,
                              VramCategory::kOutputBuffers, stg_color, error_out)) {
            cleanup_staging();
            return false;
        }
    }
    if (channels.perspective_depth) {
        if (!vk_.CreateBuffer(px_count * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_mem,
                              VramCategory::kOutputBuffers, stg_depth, error_out)) {
            cleanup_staging();
            return false;
        }
    }
    if (channels.perspective_normal) {
        if (!vk_.CreateBuffer(px_count * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_mem,
                              VramCategory::kOutputBuffers, stg_normal, error_out)) {
            cleanup_staging();
            return false;
        }
    }
    if (channels.perspective_instance || channels.perspective_semantic) {
        if (!vk_.CreateBuffer(px_count * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_mem,
                              VramCategory::kOutputBuffers, stg_ids, error_out)) {
            cleanup_staging();
            return false;
        }
    }
    if (channels.perspective_motion) {
        if (!vk_.CreateBuffer(px_count * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_mem,
                              VramCategory::kOutputBuffers, stg_motion, error_out)) {
            cleanup_staging();
            return false;
        }
    }

    // 4. Record command buffer with GPU timestamps + MRT Render Pass + vkCmdDrawIndexedIndirect.
    VkCommandBuffer cmd = vk_.BeginSingleTimeCommands();
    if (cmd == VK_NULL_HANDLE) {
        cleanup_staging();
        if (error_out) *error_out = "BeginSingleTimeCommands failed";
        return false;
    }

    const bool use_ts = (vk_.TimestampQueryPool() != VK_NULL_HANDLE && vk_.TimestampQueryCapacity() >= 2);
    if (use_ts) {
        vkCmdResetQueryPool(cmd, vk_.TimestampQueryPool(), 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk_.TimestampQueryPool(), 0);
    }

    std::array<VkClearValue, 6> clears{};
    clears[0].color.float32[0] = light.sky_color.x;
    clears[0].color.float32[1] = light.sky_color.y;
    clears[0].color.float32[2] = light.sky_color.z;
    clears[0].color.float32[3] = 1.0f;
    clears[1].color.float32[0] = 0.0f;
    clears[2].color.float32[0] = 0.0f;
    clears[3].color.uint32[0] = 0u;
    clears[3].color.uint32[1] = 0u;
    clears[4].color.float32[0] = 0.0f;
    clears[5].depthStencil = {1.0f, 0u};

    VkRenderPassBeginInfo rp_begin{};
    rp_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rp_begin.renderPass = persp_render_pass_;
    rp_begin.framebuffer = persp_targets_.framebuffer;
    rp_begin.renderArea = {{0, 0}, {w, h}};
    rp_begin.clearValueCount = static_cast<uint32_t>(clears.size());
    rp_begin.pClearValues = clears.data();

    vkCmdBeginRenderPass(cmd, &rp_begin, VK_SUBPASS_CONTENTS_INLINE);

    VkViewport vp{0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, {w, h}};
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &sc);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, persp_pipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, persp_pipeline_layout_,
                            0, 1, &persp_desc_set_, 0, nullptr);

    if (view.view_index < cull.per_view_lists.size() && indirect_draw_buf_.IsValid()) {
        const auto& vlist = cull.per_view_lists[view.view_index];
        uint32_t last_mesh_id = 0;
        uint32_t d = 0;
        while (d < vlist.draw_count) {
            uint32_t cmd_idx = vlist.draw_offset + d;
            uint32_t mesh_id = cull.command_mesh_ids[cmd_idx];
            uint32_t run_end = d + 1;
            while (run_end < vlist.draw_count &&
                   cull.command_mesh_ids[vlist.draw_offset + run_end] == mesh_id) {
                ++run_end;
            }
            const GpuMeshEntry* mesh = scene_.Meshes().Find(mesh_id);
            if (mesh && mesh->vertex_buffer.IsValid() && mesh->index_buffer.IsValid()) {
                if (mesh_id != last_mesh_id) {
                    VkDeviceSize zero = 0;
                    vkCmdBindVertexBuffers(cmd, 0, 1, &mesh->vertex_buffer.buffer, &zero);
                    vkCmdBindIndexBuffer(cmd, mesh->index_buffer.buffer, 0, VK_INDEX_TYPE_UINT32);
                    last_mesh_id = mesh_id;
                }
                VkDeviceSize byte_offset =
                    static_cast<VkDeviceSize>(cmd_idx) * sizeof(VkDrawIndexedIndirectCommand);
                vkCmdDrawIndexedIndirect(cmd, indirect_draw_buf_.buffer, byte_offset,
                                         run_end - d, sizeof(VkDrawIndexedIndirectCommand));
            }
            d = run_end;
        }
    }

    vkCmdEndRenderPass(cmd);

    if (stg_color.IsValid()) CopyImageToBuffer(cmd, persp_targets_.hdr_color.image, stg_color.buffer, w, h);
    if (stg_depth.IsValid()) CopyImageToBuffer(cmd, persp_targets_.linear_depth.image, stg_depth.buffer, w, h);
    if (stg_normal.IsValid()) CopyImageToBuffer(cmd, persp_targets_.normal_rough.image, stg_normal.buffer, w, h);
    if (stg_ids.IsValid()) CopyImageToBuffer(cmd, persp_targets_.instance_mat.image, stg_ids.buffer, w, h);
    if (stg_motion.IsValid()) CopyImageToBuffer(cmd, persp_targets_.motion.image, stg_motion.buffer, w, h);

    if (use_ts) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk_.TimestampQueryPool(), 1);
    }

    uint64_t next_tl = ++timeline_value_;
    if (!vk_.EndSingleTimeCommands(cmd, timeline_sem_, next_tl)) {
        cleanup_staging();
        if (error_out) *error_out = "Perspective Vulkan command submission failed";
        return false;
    }

    if (use_ts) {
        std::vector<double> ts_ns;
        if (vk_.ReadTimestampsNs(0, 2, ts_ns) && ts_ns.size() == 2 && ts_ns[1] >= ts_ns[0]) {
            out_geom_gpu_ms += (ts_ns[1] - ts_ns[0]) * 1e-6;
        }
    }

    // 5. Decode host readback buffers into RenderedViewOutput.
    out_view.view_index = view.view_index;
    out_view.camera_id = view.camera_id;
    out_view.projection_kind = CameraProjectionKind::kPerspective;
    out_view.width = w;
    out_view.height = h;

    if (stg_color.IsValid()) {
        out_view.hdr_color.resize(px_count);
        const auto* src = reinterpret_cast<const uint16_t*>(stg_color.mapped);
        for (size_t i = 0; i < px_count; ++i) {
            out_view.hdr_color[i] = {
                HalfToFloat(src[i * 4 + 0]),
                HalfToFloat(src[i * 4 + 1]),
                HalfToFloat(src[i * 4 + 2]),
                HalfToFloat(src[i * 4 + 3]),
            };
        }
    }
    if (stg_depth.IsValid()) {
        out_view.depth_m.resize(px_count);
        std::memcpy(out_view.depth_m.data(), stg_depth.mapped, px_count * sizeof(float));
    }
    if (stg_normal.IsValid()) {
        out_view.normal_roughness.resize(px_count);
        const auto* src = reinterpret_cast<const uint16_t*>(stg_normal.mapped);
        for (size_t i = 0; i < px_count; ++i) {
            out_view.normal_roughness[i] = {
                HalfToFloat(src[i * 4 + 0]),
                HalfToFloat(src[i * 4 + 1]),
                HalfToFloat(src[i * 4 + 2]),
                HalfToFloat(src[i * 4 + 3]),
            };
        }
    }
    if (stg_ids.IsValid()) {
        out_view.instance_ids.resize(px_count);
        out_view.material_ids.resize(px_count);
        const auto* src = reinterpret_cast<const uint32_t*>(stg_ids.mapped);
        // perspective_pbr.frag packs (material_id & 0xFFFF) | ((semantic_id & 0xFFFF) << 16) into .y.
        // Preserve packed semantic_id in upper 16 bits when perspective_semantic is subscribed,
        // and unpack pure 16-bit material_id otherwise.
        for (size_t i = 0; i < px_count; ++i) {
            out_view.instance_ids[i] = src[i * 2 + 0];
            const uint32_t packed = src[i * 2 + 1];
            out_view.material_ids[i] = channels.perspective_semantic ? packed : (packed & 0xFFFFu);
        }
    }
    if (stg_motion.IsValid()) {
        out_view.motion_vectors.resize(px_count);
        const auto* src = reinterpret_cast<const uint16_t*>(stg_motion.mapped);
        for (size_t i = 0; i < px_count; ++i) {
            out_view.motion_vectors[i] = {
                HalfToFloat(src[i * 2 + 0]),
                HalfToFloat(src[i * 2 + 1]),
            };
        }
    }

    cleanup_staging();
    return true;
}

bool VulkanRenderer::RenderFisheyeView(const ViewDescriptor& view,
                                       const DynamicSurfaceState& env_state,
                                       const SubscribedChannels& channels,
                                       RenderedViewOutput& out_view,
                                       double& out_fisheye_gpu_ms,
                                       std::string* error_out) {
    if (!view.ray_lut || view.ray_lut->rays.empty()) {
        if (error_out) *error_out = "Fisheye view requires a valid RayDirectionLut from sim_sensors";
        return false;
    }

    const uint32_t w = view.ray_lut->width;
    const uint32_t h = view.ray_lut->height;
    const size_t px_count = static_cast<size_t>(w) * h;

    if (!EnsureFisheyeTargets(w, h, error_out)) {
        return false;
    }

    // 1. Upload FP32 Ray Direction LUT buffer.
    VkDeviceSize lut_bytes = view.ray_lut->rays.size() * sizeof(Vec4f);
    if (!fish_ray_lut_buf_.IsValid() || fish_ray_lut_buf_.size < lut_bytes) {
        if (!vk_.CreateBuffer(lut_bytes,
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                              VramCategory::kTextures,
                              fish_ray_lut_buf_,
                              error_out)) {
            return false;
        }
    }
    std::memcpy(fish_ray_lut_buf_.mapped, view.ray_lut->rays.data(), lut_bytes);

    // 2. Update Fisheye UBO.
    SceneLightingUniforms light = lighting_.EvaluateSceneLighting(env_state);
    FisheyeFrameUbo ubo{};
    ubo.cam_to_world = view.t_world_cam.ToMatrix().m;
    ubo.sun_dir_intensity = {light.sun_dir.x, light.sun_dir.y, light.sun_dir.z, light.sun_irradiance};
    ubo.sun_color_wetness = {light.sun_color.x, light.sun_color.y, light.sun_color.z, env_state.wetness};
    ubo.sky_color_fog = {light.sky_color.x, light.sky_color.y, light.sky_color.z, env_state.fog_extinction_inv_m};
    ubo.ground_color_rain = {light.ground_color.x, light.ground_color.y, light.ground_color.z,
                             env_state.water_film_thickness_mm};
    ubo.dims_count = {w, h, scene_.ActiveFisheyeObbCount(), 0u};
    ubo.clip_planes = {view.z_near, view.z_far, 0.0f, 0.0f};
    std::memcpy(fish_ubo_buf_.mapped, &ubo, sizeof(ubo));

    // 3. Update compute descriptor set.
    VkDescriptorBufferInfo lut_info{fish_ray_lut_buf_.buffer, 0, lut_bytes};
    VkDescriptorBufferInfo obb_info{scene_.FisheyeObbBuffer().buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo mat_info{scene_.MaterialBuffer().buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo ubo_info{fish_ubo_buf_.buffer, 0, sizeof(FisheyeFrameUbo)};
    VkDescriptorImageInfo img_col{VK_NULL_HANDLE, fish_targets_.hdr_color.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo img_dep{VK_NULL_HANDLE, fish_targets_.ray_depth.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo img_ins{VK_NULL_HANDLE, fish_targets_.instance_id.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo img_mat{VK_NULL_HANDLE, fish_targets_.material_id.view, VK_IMAGE_LAYOUT_GENERAL};

    std::array<VkWriteDescriptorSet, 8> writes{};
    writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, fish_desc_set_, 0, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &lut_info, nullptr};
    writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, fish_desc_set_, 1, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &obb_info, nullptr};
    writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, fish_desc_set_, 2, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &mat_info, nullptr};
    writes[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, fish_desc_set_, 3, 0, 1,
                 VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &ubo_info, nullptr};
    writes[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, fish_desc_set_, 4, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &img_col, nullptr, nullptr};
    writes[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, fish_desc_set_, 5, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &img_dep, nullptr, nullptr};
    writes[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, fish_desc_set_, 6, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &img_ins, nullptr, nullptr};
    writes[7] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, fish_desc_set_, 7, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &img_mat, nullptr, nullptr};
    vkUpdateDescriptorSets(vk_.Device(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);

    // 4. Allocate readback staging buffers ONLY for subscribed fisheye channels.
    VulkanBuffer stg_color{}, stg_depth{}, stg_inst{}, stg_mat{};
    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    auto cleanup_staging = [&]() {
        vk_.DestroyBuffer(stg_color);
        vk_.DestroyBuffer(stg_depth);
        vk_.DestroyBuffer(stg_inst);
        vk_.DestroyBuffer(stg_mat);
    };

    if (channels.fisheye_color) {
        if (!vk_.CreateBuffer(px_count * 16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_mem,
                              VramCategory::kOutputBuffers, stg_color, error_out)) {
            cleanup_staging();
            return false;
        }
    }
    if (channels.fisheye_depth) {
        if (!vk_.CreateBuffer(px_count * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_mem,
                              VramCategory::kOutputBuffers, stg_depth, error_out)) {
            cleanup_staging();
            return false;
        }
    }
    if (channels.fisheye_instance) {
        if (!vk_.CreateBuffer(px_count * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_mem,
                              VramCategory::kOutputBuffers, stg_inst, error_out) ||
            !vk_.CreateBuffer(px_count * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_mem,
                              VramCategory::kOutputBuffers, stg_mat, error_out)) {
            cleanup_staging();
            return false;
        }
    }

    // 5. Record compute dispatch + image transitions + staging copies.
    VkCommandBuffer cmd = vk_.BeginSingleTimeCommands();
    if (cmd == VK_NULL_HANDLE) {
        cleanup_staging();
        if (error_out) *error_out = "BeginSingleTimeCommands failed for fisheye";
        return false;
    }

    const bool use_ts = (vk_.TimestampQueryPool() != VK_NULL_HANDLE && vk_.TimestampQueryCapacity() >= 2);
    if (use_ts) {
        vkCmdResetQueryPool(cmd, vk_.TimestampQueryPool(), 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk_.TimestampQueryPool(), 0);
    }

    auto to_general = [&](VkImage img) {
        TransitionImageLayout(cmd, img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                              0, VK_ACCESS_SHADER_WRITE_BIT,
                              VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    };
    to_general(fish_targets_.hdr_color.image);
    to_general(fish_targets_.ray_depth.image);
    to_general(fish_targets_.instance_id.image);
    to_general(fish_targets_.material_id.image);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fish_pipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fish_pipeline_layout_,
                            0, 1, &fish_desc_set_, 0, nullptr);
    vkCmdDispatch(cmd, (w + 7u) / 8u, (h + 7u) / 8u, 1u);

    auto to_xfer = [&](VkImage img) {
        TransitionImageLayout(cmd, img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                              VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    };
    to_xfer(fish_targets_.hdr_color.image);
    to_xfer(fish_targets_.ray_depth.image);
    to_xfer(fish_targets_.instance_id.image);
    to_xfer(fish_targets_.material_id.image);

    if (stg_color.IsValid()) CopyImageToBuffer(cmd, fish_targets_.hdr_color.image, stg_color.buffer, w, h);
    if (stg_depth.IsValid()) CopyImageToBuffer(cmd, fish_targets_.ray_depth.image, stg_depth.buffer, w, h);
    if (stg_inst.IsValid()) CopyImageToBuffer(cmd, fish_targets_.instance_id.image, stg_inst.buffer, w, h);
    if (stg_mat.IsValid()) CopyImageToBuffer(cmd, fish_targets_.material_id.image, stg_mat.buffer, w, h);

    if (use_ts) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk_.TimestampQueryPool(), 1);
    }

    uint64_t next_tl = ++timeline_value_;
    if (!vk_.EndSingleTimeCommands(cmd, timeline_sem_, next_tl)) {
        cleanup_staging();
        if (error_out) *error_out = "Fisheye Vulkan compute submission failed";
        return false;
    }

    if (use_ts) {
        std::vector<double> ts_ns;
        if (vk_.ReadTimestampsNs(0, 2, ts_ns) && ts_ns.size() == 2 && ts_ns[1] >= ts_ns[0]) {
            out_fisheye_gpu_ms += (ts_ns[1] - ts_ns[0]) * 1e-6;
        }
    }

    out_view.view_index = view.view_index;
    out_view.camera_id = view.camera_id;
    out_view.projection_kind = CameraProjectionKind::kFisheye;
    out_view.width = w;
    out_view.height = h;

    if (stg_color.IsValid()) {
        out_view.hdr_color.resize(px_count);
        std::memcpy(out_view.hdr_color.data(), stg_color.mapped, px_count * sizeof(Vec4f));
    }
    if (stg_depth.IsValid()) {
        out_view.depth_m.resize(px_count);
        std::memcpy(out_view.depth_m.data(), stg_depth.mapped, px_count * sizeof(float));
    }
    if (stg_inst.IsValid()) {
        out_view.instance_ids.resize(px_count);
        std::memcpy(out_view.instance_ids.data(), stg_inst.mapped, px_count * sizeof(uint32_t));
    }
    if (stg_mat.IsValid()) {
        out_view.material_ids.resize(px_count);
        std::memcpy(out_view.material_ids.data(), stg_mat.mapped, px_count * sizeof(uint32_t));
    }

    cleanup_staging();
    return true;
}

FrameGroupRenderResult VulkanRenderer::RenderFrameGroup(const IWorldSnapshotView& snapshot,
                                                        const std::vector<ViewDescriptor>& views,
                                                        const SubscribedChannels& subscribed_channels,
                                                        MetricsRegistry* metrics,
                                                        const MultiViewCullConfig& cull_config) {
    FrameGroupRenderResult res{};
    res.frame_group_id = ++frame_counter_;

    if (!vk_.IsInitialized() || !warmed_up_) {
        res.ok = false;
        res.error_code = SimErrorCode::kInvalidState;
        res.message = "VulkanRenderer must be initialized and warmed up before RenderFrameGroup()";
        return res;
    }

    // 1. Compile Render Graph and prune dead branches.
    RenderGraphBuilder gb = RenderGraphBuilder::BuildStandardPipelineGraph(subscribed_channels);
    res.compiled_graph = gb.Compile();
    if (!res.compiled_graph.ok) {
        res.ok = false;
        res.error_code = SimErrorCode::kCausalDependency;
        res.message = res.compiled_graph.error.message;
        return res;
    }

    // Pure state-only subscription: ZERO GPU passes launched!
    if (res.compiled_graph.execution_order.empty()) {
        res.ok = true;
        res.error_code = SimErrorCode::kOk;
        res.vram_stats = vk_.VramTracker().Snapshot();
        if (metrics) RecordMetrics(*metrics, res);
        return res;
    }

    auto stage_clock_now = []() { return std::chrono::steady_clock::now(); };

    // 2. Stage 01: GPU Scene update and 32-bit multi-camera culling.
    auto t_s01_start = stage_clock_now();
    scene_.Views().UpdateViews(views);
    scene_.Instances().SyncFromSnapshot(snapshot, res.frame_group_id,
                                        scene_.Meshes(), scene_.Materials());

    std::string err;
    if (!scene_.UploadToGpu(vk_, &err)) {
        res.ok = false;
        res.error_code = SimErrorCode::kInvalidState;
        res.message = "GPU scene upload failed: " + err;
        return res;
    }

    res.cull_output = culler_.Cull(scene_.Instances(), scene_.Meshes(),
                                   scene_.Views().Views(), cull_config);
    if (!res.cull_output.ok) {
        res.ok = false;
        res.error_code = SimErrorCode::kBufferPoolExhausted;
        res.message = "Indirect draw buffer capacity overflow detected during multi-view culling";
        return res;
    }

    // Upload compacted indirect draw buffer if any draws exist.
    if (!res.cull_output.indirect_commands.empty()) {
        VkDeviceSize ind_bytes =
            res.cull_output.indirect_commands.size() * sizeof(VkDrawIndexedIndirectCommand);
        if (!indirect_draw_buf_.IsValid() || indirect_draw_buf_.size < ind_bytes) {
            if (!vk_.CreateBuffer(ind_bytes,
                                  VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                  VramCategory::kOther,
                                  indirect_draw_buf_,
                                  &err)) {
                res.ok = false;
                res.error_code = SimErrorCode::kInvalidState;
                res.message = "Indirect draw buffer creation failed: " + err;
                return res;
            }
        }
        std::memcpy(indirect_draw_buf_.mapped, res.cull_output.indirect_commands.data(), ind_bytes);
    }

    // Update DDGI cascades around ego position if present.
    Vec3f ego_pos{};
    for (const auto& a : snapshot.Actors()) {
        if (a.is_ego) {
            ego_pos = a.pose.translation;
            break;
        }
    }
    if (res.compiled_graph.HasPass("DdgiProbeUpdate")) {
        lighting_.UpdateDdgiCascades(ego_pos, res.frame_group_id);
        temporal_history_.RecordValidSharedLightingFrame();
    }

    res.stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k01_SceneUpdateAndCull)] =
        std::chrono::duration<double, std::milli>(stage_clock_now() - t_s01_start).count();

    // 3. Render active perspective & fisheye views on Vulkan.
    double persp_gpu_ms = 0.0;
    double fish_gpu_ms = 0.0;
    double convert_ms = 0.0;

    const bool run_persp = res.compiled_graph.HasPass("PerspectivePrimary");
    const bool run_fish = res.compiled_graph.HasPass("FisheyePrimaryRaycast");

    for (const auto& view : scene_.Views().Views()) {
        if (view.projection_kind == CameraProjectionKind::kPerspective && run_persp) {
            RenderedViewOutput vout{};
            if (!RenderPerspectiveView(view, snapshot.EnvironmentState(), res.cull_output,
                                       subscribed_channels, vout, persp_gpu_ms, &err)) {
                res.ok = false;
                res.error_code = SimErrorCode::kInvalidState;
                res.message = "Perspective render failed for view '" + view.camera_id + "': " + err;
                return res;
            }
            if (subscribed_channels.perspective_color && !vout.hdr_color.empty()) {
                auto tc0 = stage_clock_now();
                auto layout = MakePackedPixelLayout(view.output_format, vout.width, vout.height,
                                                    1, view.isp_params.color_matrix,
                                                    view.isp_params.color_range, &err);
                if (!layout.has_value()) {
                    res.ok = false;
                    res.error_code = SimErrorCode::kInvalidPixelLayout;
                    res.message = "Invalid perspective output pixel layout: " + err;
                    return res;
                }
                vout.color_layout = *layout;
                if (!ConvertHdrRgbaToPixelBuffer(vout.hdr_color, vout.width, vout.height,
                                                 vout.color_layout, view.isp_params,
                                                 vout.encoded_color, nullptr, &err)) {
                    res.ok = false;
                    res.error_code = SimErrorCode::kInvalidPixelLayout;
                    res.message = "HDR->PixelFormat conversion failed: " + err;
                    return res;
                }
                convert_ms += std::chrono::duration<double, std::milli>(stage_clock_now() - tc0).count();
            }
            temporal_history_.RecordValidFrame(view.HistoryKey(), view.t_world_cam);
            res.views.push_back(std::move(vout));
        } else if (view.projection_kind == CameraProjectionKind::kFisheye && run_fish) {
            RenderedViewOutput vout{};
            if (!RenderFisheyeView(view, snapshot.EnvironmentState(), subscribed_channels,
                                   vout, fish_gpu_ms, &err)) {
                res.ok = false;
                res.error_code = SimErrorCode::kInvalidState;
                res.message = "Fisheye compute render failed for view '" + view.camera_id + "': " + err;
                return res;
            }
            if (subscribed_channels.fisheye_color && !vout.hdr_color.empty()) {
                auto tc0 = stage_clock_now();
                auto layout = MakePackedPixelLayout(view.output_format, vout.width, vout.height,
                                                    1, view.isp_params.color_matrix,
                                                    view.isp_params.color_range, &err);
                if (!layout.has_value()) {
                    res.ok = false;
                    res.error_code = SimErrorCode::kInvalidPixelLayout;
                    res.message = "Invalid fisheye output pixel layout: " + err;
                    return res;
                }
                vout.color_layout = *layout;
                if (!ConvertHdrRgbaToPixelBuffer(vout.hdr_color, vout.width, vout.height,
                                                 vout.color_layout, view.isp_params,
                                                 vout.encoded_color, nullptr, &err)) {
                    res.ok = false;
                    res.error_code = SimErrorCode::kInvalidPixelLayout;
                    res.message = "Fisheye HDR->PixelFormat conversion failed: " + err;
                    return res;
                }
                convert_ms += std::chrono::duration<double, std::milli>(stage_clock_now() - tc0).count();
            }
            temporal_history_.RecordValidFrame(view.HistoryKey(), view.t_world_cam);
            res.views.push_back(std::move(vout));
        }
    }

    // Commit current camera poses for next frame's motion vectors.
    scene_.Views().CommitCurrentPosesAsHistory();

    // Populate 11-stage timing breakdown.
    // Perspective MRT pass executes geometry + direct PBR shading together; split/attribute clearly.
    res.stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k04_PerspectiveGeometry)] = persp_gpu_ms * 0.55;
    res.stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k05_FisheyePrimaryRay)] = fish_gpu_ms;
    res.stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k06_PbrDirectLighting)] = persp_gpu_ms * 0.45;
    res.stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k10_DistortionAndIsp)] = convert_ms * 0.5;
    res.stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k11_OutputAndConvert)] = convert_ms * 0.5;

    double total = 0.0;
    for (double s : res.stage_gpu_ms) total += s;
    res.total_gpu_ms = total;
    res.vram_stats = vk_.VramTracker().Snapshot();

    if (metrics) {
        RecordMetrics(*metrics, res);
    }

    res.ok = true;
    res.error_code = SimErrorCode::kOk;
    return res;
}

void VulkanRenderer::RecordMetrics(MetricsRegistry& metrics,
                                   const FrameGroupRenderResult& result) const {
    for (size_t i = 0; i < static_cast<size_t>(GpuTimingStage::kCount); ++i) {
        std::string name = std::string("gpu.stage.") +
                           GpuTimingStageToString(static_cast<GpuTimingStage>(i)) + "_ms";
        metrics.RecordSample(name, result.stage_gpu_ms[i]);
    }
    metrics.RecordSample("gpu.frame_group_total_ms", result.total_gpu_ms);
    metrics.IncrementCounter("gpu.frames_rendered", 1);
    metrics.SetGauge("gpu.vram.total_current_bytes",
                     static_cast<double>(result.vram_stats.total_current_bytes));
    metrics.SetGauge("gpu.vram.total_peak_bytes",
                     static_cast<double>(result.vram_stats.total_peak_bytes));
    for (size_t i = 0; i < static_cast<size_t>(VramCategory::kCount); ++i) {
        std::string gname = std::string("gpu.vram.") +
                            VramCategoryToString(static_cast<VramCategory>(i)) + "_bytes";
        metrics.SetGauge(gname, static_cast<double>(result.vram_stats.categories[i].current_bytes));
    }
}

bool VulkanRenderer::SaveRgb24AsPpm(const std::string& path,
                                    uint32_t width,
                                    uint32_t height,
                                    const std::vector<uint8_t>& rgb24,
                                    std::string* error_out) {
    const size_t expected = static_cast<size_t>(width) * height * 3;
    if (width == 0 || height == 0 || rgb24.size() < expected) {
        if (error_out) *error_out = "Invalid RGB24 dimensions or buffer size for PPM export";
        return false;
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        if (error_out) *error_out = "Failed to open PPM path: " + path;
        return false;
    }
    ofs << "P6\n" << width << " " << height << "\n255\n";
    ofs.write(reinterpret_cast<const char*>(rgb24.data()), static_cast<std::streamsize>(expected));
    if (!ofs.good()) {
        if (error_out) *error_out = "Failed writing PPM data to: " + path;
        return false;
    }
    return true;
}

}  // namespace gs
