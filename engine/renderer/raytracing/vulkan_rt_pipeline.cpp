#include "engine/renderer/raytracing/vulkan_rt_pipeline.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace gs {

namespace {

struct alignas(16) GpuRtParamsUbo {
    std::array<float, 16> cam_to_world{};
    std::array<float, 4> sun_dir_intensity{};
    std::array<float, 4> sun_color_ambient{};
    std::array<float, 4> sky_color_reflect{};
    std::array<float, 4> ground_color_shadow{};
    std::array<uint32_t, 4> dims_mode_mask{};
    std::array<uint32_t, 4> ray_masks{};
    std::array<float, 4> clip_planes{};
};
static_assert(sizeof(GpuRtParamsUbo) == 176, "GpuRtParamsUbo std140 size mismatch");

struct alignas(16) GpuRtInstanceMeta {
    std::array<float, 4> base_color_roughness{};
    std::array<float, 4> metallic_reflectivity{};
    std::array<uint32_t, 4> geom_ids{};  // custom_id, vert_offset, idx_offset, mat_id
};
static_assert(sizeof(GpuRtInstanceMeta) == 48, "GpuRtInstanceMeta std430 size mismatch");

struct alignas(16) GpuRtBatchRayInput {
    std::array<float, 4> origin_tmin{};
    std::array<float, 4> dir_tmax{};
    std::array<uint32_t, 4> mask_pad{};
};
static_assert(sizeof(GpuRtBatchRayInput) == 48, "GpuRtBatchRayInput std430 size mismatch");

struct alignas(16) GpuRtBatchRayOutput {
    std::array<float, 4> normal_distance{};
    std::array<uint32_t, 4> hit_ids{};
};
static_assert(sizeof(GpuRtBatchRayOutput) == 32, "GpuRtBatchRayOutput std430 size mismatch");

struct alignas(16) GpuRtFisheyePixel {
    std::array<float, 4> hdr_color{};
    std::array<float, 4> aux_data{};
    std::array<uint32_t, 4> ids{};
};
static_assert(sizeof(GpuRtFisheyePixel) == 48, "GpuRtFisheyePixel std430 size mismatch");

std::string DefaultRtSpvDir() {
#ifdef GS_SHADER_SPV_DIR
    return std::string(GS_SHADER_SPV_DIR);
#else
    return ".";
#endif
}

VkDeviceAddress AlignUpAddress(VkDeviceAddress addr, VkDeviceSize align) {
    if (align <= 1) return addr;
    return (addr + align - 1) & ~(align - 1);
}

VkTransformMatrixKHR TransformToVkMatrix3x4(const Transform3f& tf) {
    Mat4f m = tf.ToMatrix();
    VkTransformMatrixKHR out{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) {
            out.matrix[r][c] = m.At(r, c);
        }
    }
    return out;
}

}  // namespace

VulkanRtPipeline::~VulkanRtPipeline() {
    Shutdown();
}

bool VulkanRtPipeline::Initialize(VulkanContext& vk,
                                  const std::string& spv_dir,
                                  std::string* error_out) {
    Shutdown();

    if (!vk.IsInitialized()) {
        if (error_out) *error_out = "VulkanContext is not initialized";
        return false;
    }
    if (!vk.IsAccelerationStructureEnabled() || !vk.IsRayQueryEnabled()) {
        if (error_out) {
            *error_out = "Device does not have VK_KHR_acceleration_structure + VK_KHR_ray_query enabled";
        }
        return false;
    }

    const auto& fn = vk.ExtFunctions();
    if (!fn.vkCreateAccelerationStructureKHR || !fn.vkDestroyAccelerationStructureKHR ||
        !fn.vkGetAccelerationStructureBuildSizesKHR || !fn.vkCmdBuildAccelerationStructuresKHR ||
        !fn.vkGetAccelerationStructureDeviceAddressKHR || !fn.vkGetBufferDeviceAddress) {
        if (error_out) *error_out = "Missing required Vulkan RT extension function pointers";
        return false;
    }

    vk_ = &vk;
    VkDevice dev = vk_->Device();

    // 1. Descriptor set layout (bindings 0..8 matching ray_query_rt.comp).
    std::array<VkDescriptorSetLayoutBinding, 9> bindings{};
    bindings[0] = {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    bindings[1] = {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    for (uint32_t b = 2; b <= 8; ++b) {
        bindings[b] = {b, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }

    VkDescriptorSetLayoutCreateInfo dsl_ci{};
    dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl_ci.bindingCount = static_cast<uint32_t>(bindings.size());
    dsl_ci.pBindings = bindings.data();
    if (vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &desc_layout_) != VK_SUCCESS) {
        Shutdown();
        if (error_out) *error_out = "Failed to create RT descriptor set layout";
        return false;
    }

    // 2. Pipeline layout & compute pipeline.
    VkPipelineLayoutCreateInfo pl_ci{};
    pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount = 1;
    pl_ci.pSetLayouts = &desc_layout_;
    if (vkCreatePipelineLayout(dev, &pl_ci, nullptr, &pipeline_layout_) != VK_SUCCESS) {
        Shutdown();
        if (error_out) *error_out = "Failed to create RT pipeline layout";
        return false;
    }

    std::string dir = spv_dir.empty() ? DefaultRtSpvDir() : spv_dir;
    std::string spv_path = dir + "/ray_query_rt.comp.spv";
    VkShaderModule mod = vk_->LoadShaderModule(spv_path, error_out);
    if (mod == VK_NULL_HANDLE) {
        Shutdown();
        return false;
    }

    VkPipelineShaderStageCreateInfo stage_ci{};
    stage_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage_ci.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage_ci.module = mod;
    stage_ci.pName = "main";

    VkComputePipelineCreateInfo pipe_ci{};
    pipe_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipe_ci.stage = stage_ci;
    pipe_ci.layout = pipeline_layout_;

    VkResult pipe_res = vkCreateComputePipelines(dev, vk_->PipelineCache(), 1, &pipe_ci, nullptr, &pipeline_);
    vkDestroyShaderModule(dev, mod, nullptr);
    if (pipe_res != VK_SUCCESS) {
        Shutdown();
        if (error_out) *error_out = "vkCreateComputePipelines failed for ray_query_rt.comp";
        return false;
    }

    // 3. Descriptor pool & set.
    std::array<VkDescriptorPoolSize, 3> pool_sizes{};
    pool_sizes[0] = {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 2};
    pool_sizes[1] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2};
    pool_sizes[2] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16};

    VkDescriptorPoolCreateInfo pool_ci{};
    pool_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_ci.maxSets = 2;
    pool_ci.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
    pool_ci.pPoolSizes = pool_sizes.data();
    if (vkCreateDescriptorPool(dev, &pool_ci, nullptr, &desc_pool_) != VK_SUCCESS) {
        Shutdown();
        if (error_out) *error_out = "Failed to create RT descriptor pool";
        return false;
    }

    VkDescriptorSetAllocateInfo ds_ai{};
    ds_ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ds_ai.descriptorPool = desc_pool_;
    ds_ai.descriptorSetCount = 1;
    ds_ai.pSetLayouts = &desc_layout_;
    if (vkAllocateDescriptorSets(dev, &ds_ai, &desc_set_) != VK_SUCCESS) {
        Shutdown();
        if (error_out) *error_out = "Failed to allocate RT descriptor set";
        return false;
    }

    // 4. Create initial UBO & placeholder SSBOs so all bindings are always valid.
    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    if (!vk_->CreateBuffer(sizeof(GpuRtParamsUbo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                           host_mem, VramCategory::kRtAs, ubo_buf_, error_out) ||
        !vk_->CreateBuffer(64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem, VramCategory::kRtAs, ray_lut_buf_, error_out) ||
        !vk_->CreateBuffer(64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem, VramCategory::kRtAs, inst_meta_buf_, error_out) ||
        !vk_->CreateBuffer(64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem, VramCategory::kRtAs, combined_vert_buf_, error_out) ||
        !vk_->CreateBuffer(64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem, VramCategory::kRtAs, combined_idx_buf_, error_out) ||
        !vk_->CreateBuffer(64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem, VramCategory::kRtAs, batch_in_buf_, error_out) ||
        !vk_->CreateBuffer(64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem, VramCategory::kRtAs, batch_out_buf_, error_out) ||
        !vk_->CreateBuffer(64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem, VramCategory::kRtAs, fisheye_out_buf_, error_out)) {
        Shutdown();
        return false;
    }

    initialized_ = true;
    return true;
}

void VulkanRtPipeline::DestroyTlas() {
    if (!vk_ || !vk_->IsInitialized()) {
        tlas_ = VK_NULL_HANDLE;
        tlas_instance_count_ = 0;
        return;
    }
    VkDevice dev = vk_->Device();
    if (tlas_ != VK_NULL_HANDLE && vk_->ExtFunctions().vkDestroyAccelerationStructureKHR) {
        vk_->ExtFunctions().vkDestroyAccelerationStructureKHR(dev, tlas_, nullptr);
        tlas_ = VK_NULL_HANDLE;
    }
    vk_->DestroyBuffer(tlas_buffer_);
    vk_->DestroyBuffer(tlas_instances_buf_);
    vk_->DestroyBuffer(tlas_scratch_buf_);
    tlas_instance_count_ = 0;
    tlas_update_scratch_size_ = 0;
}

void VulkanRtPipeline::Shutdown() {
    if (vk_ && vk_->IsInitialized()) {
        VkDevice dev = vk_->Device();
        vkDeviceWaitIdle(dev);

        DestroyTlas();

        for (auto& kv : blas_map_) {
            if (kv.second.handle != VK_NULL_HANDLE &&
                vk_->ExtFunctions().vkDestroyAccelerationStructureKHR) {
                vk_->ExtFunctions().vkDestroyAccelerationStructureKHR(dev, kv.second.handle, nullptr);
            }
            vk_->DestroyBuffer(kv.second.as_buffer);
            vk_->DestroyBuffer(kv.second.vertex_buffer);
            vk_->DestroyBuffer(kv.second.index_buffer);
        }
        blas_map_.clear();

        vk_->DestroyBuffer(ubo_buf_);
        vk_->DestroyBuffer(ray_lut_buf_);
        vk_->DestroyBuffer(inst_meta_buf_);
        vk_->DestroyBuffer(combined_vert_buf_);
        vk_->DestroyBuffer(combined_idx_buf_);
        vk_->DestroyBuffer(batch_in_buf_);
        vk_->DestroyBuffer(batch_out_buf_);
        vk_->DestroyBuffer(fisheye_out_buf_);

        if (pipeline_ != VK_NULL_HANDLE) {
            vkDestroyPipeline(dev, pipeline_, nullptr);
            pipeline_ = VK_NULL_HANDLE;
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
    }
    vk_ = nullptr;
    initialized_ = false;
    combined_geom_dirty_ = true;
    blas_build_count_ = 0;
    tlas_build_count_ = 0;
    tlas_update_count_ = 0;
}

bool VulkanRtPipeline::BuildBlas(uint32_t mesh_id,
                                 const MeshGeometry& geometry,
                                 bool allow_compaction,
                                 RtBlasInfo* out_info,
                                 std::string* error_out) {
    if (!initialized_) {
        if (error_out) *error_out = "VulkanRtPipeline is not initialized";
        return false;
    }
    if (geometry.vertices.empty() || geometry.indices.size() < 3 || (geometry.indices.size() % 3) != 0) {
        if (error_out) *error_out = "Invalid mesh geometry for BLAS build";
        return false;
    }

    VkDevice dev = vk_->Device();
    const auto& fn = vk_->ExtFunctions();
    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    // Clean up prior BLAS for this mesh_id if replacing.
    auto existing = blas_map_.find(mesh_id);
    if (existing != blas_map_.end()) {
        vkDeviceWaitIdle(dev);
        if (existing->second.handle != VK_NULL_HANDLE) {
            fn.vkDestroyAccelerationStructureKHR(dev, existing->second.handle, nullptr);
        }
        vk_->DestroyBuffer(existing->second.as_buffer);
        vk_->DestroyBuffer(existing->second.vertex_buffer);
        vk_->DestroyBuffer(existing->second.index_buffer);
        blas_map_.erase(existing);
    }

    BlasRecord rec{};
    rec.info.mesh_id = mesh_id;
    rec.info.vertex_count = static_cast<uint32_t>(geometry.vertices.size());
    rec.info.triangle_count = static_cast<uint32_t>(geometry.indices.size() / 3);
    rec.host_positions.resize(geometry.vertices.size());
    for (size_t i = 0; i < geometry.vertices.size(); ++i) {
        const auto& p = geometry.vertices[i].position;
        rec.host_positions[i] = {p.x, p.y, p.z, 0.0f};
    }
    rec.host_indices = geometry.indices;

    const VkBufferUsageFlags geom_usage =
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

    VkDeviceSize vert_bytes = rec.host_positions.size() * sizeof(Vec4f);
    VkDeviceSize idx_bytes = rec.host_indices.size() * sizeof(uint32_t);
    if (!vk_->CreateBuffer(vert_bytes, geom_usage, host_mem, VramCategory::kMeshes, rec.vertex_buffer, error_out) ||
        !vk_->CreateBuffer(idx_bytes, geom_usage, host_mem, VramCategory::kMeshes, rec.index_buffer, error_out)) {
        vk_->DestroyBuffer(rec.vertex_buffer);
        vk_->DestroyBuffer(rec.index_buffer);
        return false;
    }
    std::memcpy(rec.vertex_buffer.mapped, rec.host_positions.data(), static_cast<size_t>(vert_bytes));
    std::memcpy(rec.index_buffer.mapped, rec.host_indices.data(), static_cast<size_t>(idx_bytes));

    VkAccelerationStructureGeometryTrianglesDataKHR tri_data{};
    tri_data.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    tri_data.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    tri_data.vertexData.deviceAddress = vk_->GetBufferDeviceAddress(rec.vertex_buffer.buffer);
    tri_data.vertexStride = sizeof(Vec4f);
    tri_data.maxVertex = rec.info.vertex_count - 1;
    tri_data.indexType = VK_INDEX_TYPE_UINT32;
    tri_data.indexData.deviceAddress = vk_->GetBufferDeviceAddress(rec.index_buffer.buffer);

    VkAccelerationStructureGeometryKHR as_geom{};
    as_geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    as_geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    as_geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    as_geom.geometry.triangles = tri_data;

    VkBuildAccelerationStructureFlagsKHR build_flags =
        VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    if (allow_compaction) {
        build_flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
    }

    VkAccelerationStructureBuildGeometryInfoKHR build_info{};
    build_info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    build_info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    build_info.flags = build_flags;
    build_info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    build_info.geometryCount = 1;
    build_info.pGeometries = &as_geom;

    uint32_t prim_count = rec.info.triangle_count;
    VkAccelerationStructureBuildSizesInfoKHR size_info{};
    size_info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    fn.vkGetAccelerationStructureBuildSizesKHR(
        dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
        &build_info, &prim_count, &size_info);

    rec.info.uncompacted_bytes = size_info.accelerationStructureSize;
    rec.info.compacted_bytes = size_info.accelerationStructureSize;

    const VkBufferUsageFlags as_usage =
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (!vk_->CreateBuffer(std::max<VkDeviceSize>(size_info.accelerationStructureSize, 256),
                           as_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                           VramCategory::kRtAs, rec.as_buffer, error_out)) {
        vk_->DestroyBuffer(rec.vertex_buffer);
        vk_->DestroyBuffer(rec.index_buffer);
        return false;
    }

    VkAccelerationStructureCreateInfoKHR as_ci{};
    as_ci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    as_ci.buffer = rec.as_buffer.buffer;
    as_ci.size = size_info.accelerationStructureSize;
    as_ci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    if (fn.vkCreateAccelerationStructureKHR(dev, &as_ci, nullptr, &rec.handle) != VK_SUCCESS) {
        vk_->DestroyBuffer(rec.as_buffer);
        vk_->DestroyBuffer(rec.vertex_buffer);
        vk_->DestroyBuffer(rec.index_buffer);
        if (error_out) *error_out = "vkCreateAccelerationStructureKHR (BLAS) failed";
        return false;
    }

    const VkDeviceSize scratch_align =
        std::max<VkDeviceSize>(vk_->Capabilities().min_as_scratch_offset_alignment, 16);
    VulkanBuffer scratch_buf{};
    if (!vk_->CreateBuffer(size_info.buildScratchSize + scratch_align,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VramCategory::kRtAs,
                           scratch_buf, error_out)) {
        fn.vkDestroyAccelerationStructureKHR(dev, rec.handle, nullptr);
        vk_->DestroyBuffer(rec.as_buffer);
        vk_->DestroyBuffer(rec.vertex_buffer);
        vk_->DestroyBuffer(rec.index_buffer);
        return false;
    }

    build_info.dstAccelerationStructure = rec.handle;
    build_info.scratchData.deviceAddress =
        AlignUpAddress(vk_->GetBufferDeviceAddress(scratch_buf.buffer), scratch_align);

    VkAccelerationStructureBuildRangeInfoKHR range_info{};
    range_info.primitiveCount = prim_count;
    range_info.primitiveOffset = 0;
    range_info.firstVertex = 0;
    range_info.transformOffset = 0;
    const VkAccelerationStructureBuildRangeInfoKHR* p_range = &range_info;

    VkQueryPool compact_pool = VK_NULL_HANDLE;
    const bool query_compact =
        allow_compaction && fn.vkCmdWriteAccelerationStructuresPropertiesKHR != nullptr;
    if (query_compact) {
        VkQueryPoolCreateInfo qp_ci{};
        qp_ci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qp_ci.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
        qp_ci.queryCount = 1;
        vkCreateQueryPool(dev, &qp_ci, nullptr, &compact_pool);
    }

    VkCommandBuffer cmd = vk_->BeginSingleTimeCommands();
    if (compact_pool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cmd, compact_pool, 0, 1);
    }
    fn.vkCmdBuildAccelerationStructuresKHR(cmd, 1, &build_info, &p_range);

    if (compact_pool != VK_NULL_HANDLE) {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        mb.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
        vkCmdPipelineBarrier(cmd,
                             VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                             VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
        fn.vkCmdWriteAccelerationStructuresPropertiesKHR(
            cmd, 1, &rec.handle,
            VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, compact_pool, 0);
    }

    bool ok = vk_->EndSingleTimeCommands(cmd);
    vk_->DestroyBuffer(scratch_buf);

    if (!ok) {
        if (compact_pool != VK_NULL_HANDLE) vkDestroyQueryPool(dev, compact_pool, nullptr);
        fn.vkDestroyAccelerationStructureKHR(dev, rec.handle, nullptr);
        vk_->DestroyBuffer(rec.as_buffer);
        vk_->DestroyBuffer(rec.vertex_buffer);
        vk_->DestroyBuffer(rec.index_buffer);
        if (error_out) *error_out = "BLAS build command submission failed";
        return false;
    }

    // Optional compaction copy when driver reports a strictly smaller compacted size.
    if (compact_pool != VK_NULL_HANDLE) {
        VkDeviceSize compacted_sz = 0;
        VkResult qres = vkGetQueryPoolResults(
            dev, compact_pool, 0, 1, sizeof(VkDeviceSize), &compacted_sz, sizeof(VkDeviceSize),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        vkDestroyQueryPool(dev, compact_pool, nullptr);

        if (qres == VK_SUCCESS && compacted_sz > 0) {
            rec.info.compacted_bytes = compacted_sz;
            if (compacted_sz < size_info.accelerationStructureSize &&
                fn.vkCmdCopyAccelerationStructureKHR != nullptr) {
                VulkanBuffer compact_buf{};
                if (vk_->CreateBuffer(compacted_sz, as_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                      VramCategory::kRtAs, compact_buf)) {
                    VkAccelerationStructureCreateInfoKHR c_ci{};
                    c_ci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
                    c_ci.buffer = compact_buf.buffer;
                    c_ci.size = compacted_sz;
                    c_ci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
                    VkAccelerationStructureKHR compact_as = VK_NULL_HANDLE;
                    if (fn.vkCreateAccelerationStructureKHR(dev, &c_ci, nullptr, &compact_as) == VK_SUCCESS) {
                        VkCopyAccelerationStructureInfoKHR copy_info{};
                        copy_info.sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR;
                        copy_info.src = rec.handle;
                        copy_info.dst = compact_as;
                        copy_info.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
                        VkCommandBuffer ccmd = vk_->BeginSingleTimeCommands();
                        fn.vkCmdCopyAccelerationStructureKHR(ccmd, &copy_info);
                        if (vk_->EndSingleTimeCommands(ccmd)) {
                            fn.vkDestroyAccelerationStructureKHR(dev, rec.handle, nullptr);
                            vk_->DestroyBuffer(rec.as_buffer);
                            rec.handle = compact_as;
                            rec.as_buffer = compact_buf;
                            rec.info.compacted = true;
                        } else {
                            fn.vkDestroyAccelerationStructureKHR(dev, compact_as, nullptr);
                            vk_->DestroyBuffer(compact_buf);
                        }
                    } else {
                        vk_->DestroyBuffer(compact_buf);
                    }
                }
            }
        }
    }

    VkAccelerationStructureDeviceAddressInfoKHR addr_info{};
    addr_info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    addr_info.accelerationStructure = rec.handle;
    rec.info.device_address = fn.vkGetAccelerationStructureDeviceAddressKHR(dev, &addr_info);
    if (rec.info.device_address == 0) {
        fn.vkDestroyAccelerationStructureKHR(dev, rec.handle, nullptr);
        vk_->DestroyBuffer(rec.as_buffer);
        vk_->DestroyBuffer(rec.vertex_buffer);
        vk_->DestroyBuffer(rec.index_buffer);
        if (error_out) *error_out = "Failed to get BLAS device address";
        return false;
    }

    blas_build_count_++;
    combined_geom_dirty_ = true;
    if (out_info) *out_info = rec.info;
    blas_map_.emplace(mesh_id, std::move(rec));
    return true;
}

const RtBlasInfo* VulkanRtPipeline::FindBlas(uint32_t mesh_id) const {
    auto it = blas_map_.find(mesh_id);
    return (it != blas_map_.end()) ? &it->second.info : nullptr;
}

bool VulkanRtPipeline::UploadCombinedGeometryIfDirty(std::string* error_out) {
    if (!combined_geom_dirty_) {
        return true;
    }

    std::vector<Vec4f> all_verts;
    std::vector<uint32_t> all_indices;
    for (auto& kv : blas_map_) {
        kv.second.combined_vertex_offset = static_cast<uint32_t>(all_verts.size());
        kv.second.combined_index_offset = static_cast<uint32_t>(all_indices.size());
        all_verts.insert(all_verts.end(), kv.second.host_positions.begin(), kv.second.host_positions.end());
        all_indices.insert(all_indices.end(), kv.second.host_indices.begin(), kv.second.host_indices.end());
    }
    if (all_verts.empty()) all_verts.push_back({0, 0, 0, 0});
    if (all_indices.empty()) all_indices.push_back(0);

    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkDeviceSize vbytes = all_verts.size() * sizeof(Vec4f);
    VkDeviceSize ibytes = all_indices.size() * sizeof(uint32_t);

    if (!vk_->CreateBuffer(vbytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                           VramCategory::kRtAs, combined_vert_buf_, error_out) ||
        !vk_->CreateBuffer(ibytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                           VramCategory::kRtAs, combined_idx_buf_, error_out)) {
        return false;
    }

    std::memcpy(combined_vert_buf_.mapped, all_verts.data(), static_cast<size_t>(vbytes));
    std::memcpy(combined_idx_buf_.mapped, all_indices.data(), static_cast<size_t>(ibytes));
    combined_geom_dirty_ = false;
    return true;
}

void VulkanRtPipeline::UpdateDescriptorSet() {
    if (!initialized_ || tlas_ == VK_NULL_HANDLE) return;

    VkWriteDescriptorSetAccelerationStructureKHR as_write{};
    as_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
    as_write.accelerationStructureCount = 1;
    as_write.pAccelerationStructures = &tlas_;

    VkDescriptorBufferInfo ubo_info{ubo_buf_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo lut_info{ray_lut_buf_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo meta_info{inst_meta_buf_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo vert_info{combined_vert_buf_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo idx_info{combined_idx_buf_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bin_info{batch_in_buf_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bout_info{batch_out_buf_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo fout_info{fisheye_out_buf_.buffer, 0, VK_WHOLE_SIZE};

    std::array<VkWriteDescriptorSet, 9> writes{};
    for (uint32_t i = 0; i < 9; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = desc_set_;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
    }

    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    writes[0].pNext = &as_write;

    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    writes[1].pBufferInfo = &ubo_info;

    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[2].pBufferInfo = &lut_info;
    writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[3].pBufferInfo = &meta_info;
    writes[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[4].pBufferInfo = &vert_info;
    writes[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[5].pBufferInfo = &idx_info;
    writes[6].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[6].pBufferInfo = &bin_info;
    writes[7].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[7].pBufferInfo = &bout_info;
    writes[8].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[8].pBufferInfo = &fout_info;

    vkUpdateDescriptorSets(vk_->Device(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

bool VulkanRtPipeline::BuildOrUpdateTlas(const std::vector<RtInstanceDesc>& instances,
                                         bool prefer_in_place_update,
                                         double* out_gpu_ms,
                                         std::string* error_out) {
    if (!initialized_) {
        if (error_out) *error_out = "VulkanRtPipeline is not initialized";
        return false;
    }
    if (instances.empty()) {
        if (error_out) *error_out = "TLAS requires at least one instance";
        return false;
    }
    if (!UploadCombinedGeometryIfDirty(error_out)) {
        return false;
    }

    std::vector<VkAccelerationStructureInstanceKHR> vk_insts;
    std::vector<GpuRtInstanceMeta> metas;
    vk_insts.reserve(instances.size());
    metas.reserve(instances.size());

    for (const auto& inst : instances) {
        auto it = blas_map_.find(inst.mesh_id);
        if (it == blas_map_.end()) {
            if (error_out) {
                *error_out = "TLAS references unknown mesh_id " + std::to_string(inst.mesh_id);
            }
            return false;
        }
        VkAccelerationStructureInstanceKHR vi{};
        vi.transform = TransformToVkMatrix3x4(inst.transform);
        vi.instanceCustomIndex = inst.custom_id & 0x00FFFFFFu;
        vi.mask = inst.mask;
        vi.instanceShaderBindingTableRecordOffset = 0;
        vi.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        vi.accelerationStructureReference = it->second.info.device_address;
        vk_insts.push_back(vi);

        GpuRtInstanceMeta meta{};
        meta.base_color_roughness = {inst.base_color.x, inst.base_color.y, inst.base_color.z, inst.roughness};
        meta.metallic_reflectivity = {inst.metallic, inst.reflectivity, inst.emissive_scale, 0.0f};
        meta.geom_ids = {inst.custom_id, it->second.combined_vertex_offset,
                         it->second.combined_index_offset, inst.material_id};
        metas.push_back(meta);
    }

    VkDevice dev = vk_->Device();
    const auto& fn = vk_->ExtFunctions();
    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    // Upload instance metadata SSBO.
    VkDeviceSize meta_bytes = metas.size() * sizeof(GpuRtInstanceMeta);
    if (inst_meta_buf_.size < meta_bytes) {
        if (!vk_->CreateBuffer(meta_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                               VramCategory::kRtAs, inst_meta_buf_, error_out)) {
            return false;
        }
    }
    std::memcpy(inst_meta_buf_.mapped, metas.data(), static_cast<size_t>(meta_bytes));

    // Upload VkAccelerationStructureInstanceKHR array buffer.
    VkDeviceSize inst_bytes = vk_insts.size() * sizeof(VkAccelerationStructureInstanceKHR);
    const VkBufferUsageFlags inst_buf_usage =
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (tlas_instances_buf_.size < inst_bytes) {
        if (!vk_->CreateBuffer(inst_bytes, inst_buf_usage, host_mem,
                               VramCategory::kRtAs, tlas_instances_buf_, error_out)) {
            return false;
        }
    }
    std::memcpy(tlas_instances_buf_.mapped, vk_insts.data(), static_cast<size_t>(inst_bytes));

    VkAccelerationStructureGeometryInstancesDataKHR inst_data{};
    inst_data.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    inst_data.arrayOfPointers = VK_FALSE;
    inst_data.data.deviceAddress = vk_->GetBufferDeviceAddress(tlas_instances_buf_.buffer);

    VkAccelerationStructureGeometryKHR as_geom{};
    as_geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    as_geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    as_geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    as_geom.geometry.instances = inst_data;

    const uint32_t inst_count = static_cast<uint32_t>(vk_insts.size());
    const bool do_update = prefer_in_place_update &&
                           tlas_ != VK_NULL_HANDLE &&
                           tlas_instance_count_ == inst_count;

    VkAccelerationStructureBuildGeometryInfoKHR build_info{};
    build_info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    build_info.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    build_info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                       VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    build_info.mode = do_update ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
                                : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    build_info.geometryCount = 1;
    build_info.pGeometries = &as_geom;

    VkAccelerationStructureBuildSizesInfoKHR size_info{};
    size_info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    fn.vkGetAccelerationStructureBuildSizesKHR(
        dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
        &build_info, &inst_count, &size_info);

    const VkDeviceSize scratch_align =
        std::max<VkDeviceSize>(vk_->Capabilities().min_as_scratch_offset_alignment, 16);

    if (!do_update) {
        if (tlas_ != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(dev);
            fn.vkDestroyAccelerationStructureKHR(dev, tlas_, nullptr);
            tlas_ = VK_NULL_HANDLE;
        }
        const VkBufferUsageFlags as_usage =
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        if (!vk_->CreateBuffer(std::max<VkDeviceSize>(size_info.accelerationStructureSize, 256),
                               as_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                               VramCategory::kRtAs, tlas_buffer_, error_out)) {
            return false;
        }
        VkAccelerationStructureCreateInfoKHR as_ci{};
        as_ci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
        as_ci.buffer = tlas_buffer_.buffer;
        as_ci.size = size_info.accelerationStructureSize;
        as_ci.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        if (fn.vkCreateAccelerationStructureKHR(dev, &as_ci, nullptr, &tlas_) != VK_SUCCESS) {
            if (error_out) *error_out = "vkCreateAccelerationStructureKHR (TLAS) failed";
            return false;
        }
        tlas_instance_count_ = inst_count;
        tlas_update_scratch_size_ = size_info.updateScratchSize;
    }

    VkDeviceSize needed_scratch =
        (do_update ? std::max(size_info.updateScratchSize, tlas_update_scratch_size_)
                   : size_info.buildScratchSize) + scratch_align;
    if (tlas_scratch_buf_.size < needed_scratch) {
        if (!vk_->CreateBuffer(std::max<VkDeviceSize>(needed_scratch, 256),
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                               VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VramCategory::kRtAs,
                               tlas_scratch_buf_, error_out)) {
            return false;
        }
    }

    if (do_update) {
        build_info.srcAccelerationStructure = tlas_;
    }
    build_info.dstAccelerationStructure = tlas_;
    build_info.scratchData.deviceAddress =
        AlignUpAddress(vk_->GetBufferDeviceAddress(tlas_scratch_buf_.buffer), scratch_align);

    VkAccelerationStructureBuildRangeInfoKHR range_info{};
    range_info.primitiveCount = inst_count;
    const VkAccelerationStructureBuildRangeInfoKHR* p_range = &range_info;

    const bool use_ts = (vk_->TimestampQueryPool() != VK_NULL_HANDLE &&
                         vk_->TimestampQueryCapacity() >= 2);
    VkCommandBuffer cmd = vk_->BeginSingleTimeCommands();
    if (use_ts) {
        vkCmdResetQueryPool(cmd, vk_->TimestampQueryPool(), 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk_->TimestampQueryPool(), 0);
    }
    fn.vkCmdBuildAccelerationStructuresKHR(cmd, 1, &build_info, &p_range);

    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    mb.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
    if (use_ts) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk_->TimestampQueryPool(), 1);
    }

    if (!vk_->EndSingleTimeCommands(cmd)) {
        if (error_out) *error_out = "TLAS build/update submission failed";
        return false;
    }

    if (out_gpu_ms) {
        *out_gpu_ms = 0.0;
        if (use_ts) {
            std::vector<double> ts;
            if (vk_->ReadTimestampsNs(0, 2, ts) && ts.size() == 2 && ts[1] >= ts[0]) {
                *out_gpu_ms = (ts[1] - ts[0]) * 1e-6;
            }
        }
    }

    if (do_update) {
        tlas_update_count_++;
    } else {
        tlas_build_count_++;
    }

    UpdateDescriptorSet();
    return true;
}

bool VulkanRtPipeline::TraceFisheye(const RtFisheyeRequest& request,
                                    RtFisheyeResult& out_result,
                                    std::string* error_out) {
    if (!initialized_ || tlas_ == VK_NULL_HANDLE) {
        if (error_out) *error_out = "VulkanRtPipeline not initialized or TLAS not built";
        return false;
    }
    if (!request.ray_lut || request.ray_lut->width == 0 || request.ray_lut->height == 0 ||
        request.ray_lut->rays.size() !=
            static_cast<size_t>(request.ray_lut->width) * request.ray_lut->height) {
        if (error_out) *error_out = "Invalid RayDirectionLut for TraceFisheye";
        return false;
    }

    const uint32_t width = request.ray_lut->width;
    const uint32_t height = request.ray_lut->height;
    const size_t pixel_count = static_cast<size_t>(width) * height;
    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    VkDeviceSize lut_bytes = pixel_count * sizeof(Vec4f);
    VkDeviceSize out_bytes = pixel_count * sizeof(GpuRtFisheyePixel);
    bool rebind = false;
    if (ray_lut_buf_.size < lut_bytes) {
        if (!vk_->CreateBuffer(lut_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                               VramCategory::kRtAs, ray_lut_buf_, error_out)) {
            return false;
        }
        rebind = true;
    }
    if (fisheye_out_buf_.size < out_bytes) {
        if (!vk_->CreateBuffer(out_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                               VramCategory::kOutputBuffers, fisheye_out_buf_, error_out)) {
            return false;
        }
        rebind = true;
    }
    if (rebind) {
        UpdateDescriptorSet();
    }

    std::memcpy(ray_lut_buf_.mapped, request.ray_lut->rays.data(), static_cast<size_t>(lut_bytes));

    GpuRtParamsUbo ubo{};
    ubo.cam_to_world = request.t_world_cam.ToMatrix().m;
    Vec3f sdir = request.sun_dir.Normalized();
    ubo.sun_dir_intensity = {sdir.x, sdir.y, sdir.z, request.sun_irradiance};
    ubo.sun_color_ambient = {request.sun_color.x, request.sun_color.y, request.sun_color.z,
                             request.ambient_strength};
    ubo.sky_color_reflect = {request.sky_color.x, request.sky_color.y, request.sky_color.z,
                             request.reflection_strength};
    ubo.ground_color_shadow = {request.ground_color.x, request.ground_color.y, request.ground_color.z,
                               request.shadow_bias_m};
    ubo.dims_mode_mask = {width, height, 0u, request.primary_mask};
    ubo.ray_masks = {request.primary_mask, request.shadow_mask, request.reflection_mask, 0u};
    ubo.clip_planes = {request.t_min, request.t_max,
                       request.enable_shadows ? 1.0f : 0.0f,
                       request.enable_reflections ? 1.0f : 0.0f};
    std::memcpy(ubo_buf_.mapped, &ubo, sizeof(ubo));

    const bool use_ts = (vk_->TimestampQueryPool() != VK_NULL_HANDLE &&
                         vk_->TimestampQueryCapacity() >= 2);
    VkCommandBuffer cmd = vk_->BeginSingleTimeCommands();
    if (use_ts) {
        vkCmdResetQueryPool(cmd, vk_->TimestampQueryPool(), 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk_->TimestampQueryPool(), 0);
    }

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout_,
                            0, 1, &desc_set_, 0, nullptr);
    vkCmdDispatch(cmd, (width + 7u) / 8u, (height + 7u) / 8u, 1u);

    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);

    if (use_ts) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk_->TimestampQueryPool(), 1);
    }
    if (!vk_->EndSingleTimeCommands(cmd)) {
        if (error_out) *error_out = "TraceFisheye compute submission failed";
        return false;
    }

    out_result.width = width;
    out_result.height = height;
    out_result.pixels.resize(pixel_count);
    const auto* gpu_px = reinterpret_cast<const GpuRtFisheyePixel*>(fisheye_out_buf_.mapped);
    for (size_t i = 0; i < pixel_count; ++i) {
        auto& dst = out_result.pixels[i];
        const auto& src = gpu_px[i];
        dst.hdr_color = {src.hdr_color[0], src.hdr_color[1], src.hdr_color[2], src.hdr_color[3]};
        dst.hit_distance = src.aux_data[0];
        dst.shadow_visibility = src.aux_data[1];
        dst.reflection_hit = (src.aux_data[2] > 0.5f);
        dst.reflection_distance = src.aux_data[3];
        dst.instance_custom_id = src.ids[0];
        dst.primitive_id = src.ids[1];
        dst.material_id = src.ids[2];
        dst.reflection_custom_id = src.ids[3];
    }

    out_result.gpu_ms = 0.0;
    if (use_ts) {
        std::vector<double> ts;
        if (vk_->ReadTimestampsNs(0, 2, ts) && ts.size() == 2 && ts[1] >= ts[0]) {
            out_result.gpu_ms = (ts[1] - ts[0]) * 1e-6;
        }
    }
    return true;
}

bool VulkanRtPipeline::TraceBatchRays(const std::vector<RtBatchRayQuery>& queries,
                                      uint8_t default_mask,
                                      std::vector<RtBatchRayHit>& out_hits,
                                      double* out_gpu_ms,
                                      std::string* error_out) {
    if (!initialized_ || tlas_ == VK_NULL_HANDLE) {
        if (error_out) *error_out = "VulkanRtPipeline not initialized or TLAS not built";
        return false;
    }
    out_hits.clear();
    if (queries.empty()) {
        if (out_gpu_ms) *out_gpu_ms = 0.0;
        return true;
    }

    const uint32_t ray_count = static_cast<uint32_t>(queries.size());
    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    VkDeviceSize in_bytes = static_cast<VkDeviceSize>(ray_count) * sizeof(GpuRtBatchRayInput);
    VkDeviceSize out_bytes = static_cast<VkDeviceSize>(ray_count) * sizeof(GpuRtBatchRayOutput);
    bool rebind = false;
    if (batch_in_buf_.size < in_bytes) {
        if (!vk_->CreateBuffer(in_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                               VramCategory::kRtAs, batch_in_buf_, error_out)) {
            return false;
        }
        rebind = true;
    }
    if (batch_out_buf_.size < out_bytes) {
        if (!vk_->CreateBuffer(out_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                               VramCategory::kOutputBuffers, batch_out_buf_, error_out)) {
            return false;
        }
        rebind = true;
    }
    if (rebind) {
        UpdateDescriptorSet();
    }

    auto* gpu_in = reinterpret_cast<GpuRtBatchRayInput*>(batch_in_buf_.mapped);
    for (uint32_t i = 0; i < ray_count; ++i) {
        const auto& q = queries[i];
        Vec3f d = q.direction.Normalized();
        gpu_in[i].origin_tmin = {q.origin.x, q.origin.y, q.origin.z, q.t_min};
        gpu_in[i].dir_tmax = {d.x, d.y, d.z, q.t_max};
        gpu_in[i].mask_pad = {q.cull_mask, 0u, 0u, 0u};
    }

    GpuRtParamsUbo ubo{};
    ubo.cam_to_world = Mat4f::Identity().m;
    ubo.dims_mode_mask = {ray_count, 1u, 1u, default_mask};
    ubo.ray_masks = {default_mask, default_mask, default_mask, 0u};
    ubo.clip_planes = {0.01f, 500.0f, 0.0f, 0.0f};
    std::memcpy(ubo_buf_.mapped, &ubo, sizeof(ubo));

    const bool use_ts = (vk_->TimestampQueryPool() != VK_NULL_HANDLE &&
                         vk_->TimestampQueryCapacity() >= 2);
    VkCommandBuffer cmd = vk_->BeginSingleTimeCommands();
    if (use_ts) {
        vkCmdResetQueryPool(cmd, vk_->TimestampQueryPool(), 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk_->TimestampQueryPool(), 0);
    }

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout_,
                            0, 1, &desc_set_, 0, nullptr);
    vkCmdDispatch(cmd, (ray_count + 7u) / 8u, 1u, 1u);

    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);

    if (use_ts) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk_->TimestampQueryPool(), 1);
    }
    if (!vk_->EndSingleTimeCommands(cmd)) {
        if (error_out) *error_out = "TraceBatchRays compute submission failed";
        return false;
    }

    out_hits.resize(ray_count);
    const auto* gpu_out = reinterpret_cast<const GpuRtBatchRayOutput*>(batch_out_buf_.mapped);
    for (uint32_t i = 0; i < ray_count; ++i) {
        auto& h = out_hits[i];
        const auto& src = gpu_out[i];
        h.hit = (src.hit_ids[0] != 0u);
        h.instance_custom_id = src.hit_ids[1];
        h.primitive_id = src.hit_ids[2];
        h.instance_index = src.hit_ids[3];
        h.world_normal = {src.normal_distance[0], src.normal_distance[1], src.normal_distance[2]};
        h.distance = src.normal_distance[3];
    }

    if (out_gpu_ms) {
        *out_gpu_ms = 0.0;
        if (use_ts) {
            std::vector<double> ts;
            if (vk_->ReadTimestampsNs(0, 2, ts) && ts.size() == 2 && ts[1] >= ts[0]) {
                *out_gpu_ms = (ts[1] - ts[0]) * 1e-6;
            }
        }
    }
    return true;
}

}  // namespace gs
