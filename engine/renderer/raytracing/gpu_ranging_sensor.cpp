#include "engine/renderer/raytracing/gpu_ranging_sensor.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>

#include "engine/assets/mesh_asset.hpp"
#include "engine/materials/material_database.hpp"

namespace gs {

namespace {

constexpr uint32_t kLidarMatFlagTransparent = 1u;
constexpr uint32_t kLidarMatFlagThinGlass = 2u;

// Exact std140/std430 GPU layouts matching engine/shaders/lidar_rt.comp & radar_rt.comp.

struct alignas(16) GpuLidarUbo {
    std::array<float, 16> t_sensor_start{};
    std::array<float, 16> t_sensor_end{};
    std::array<float, 16> t_ref_inv{};
    std::array<float, 4> system_params{};  // system_k, tx_energy_j, detection_threshold, saturation_energy
    std::array<float, 4> range_params{};   // min_range_m, max_range_m, fog_extinction_inv_m, fixed_transmittance
    std::array<float, 4> noise_params{};   // range_noise_std, intensity_noise_std, beam_divergence_rad, scan_period_s
    std::array<uint32_t, 4> flags0{};      // beam_count, max_echoes, sub_rays_per_beam, realistic_mode
    std::array<uint32_t, 4> flags1{};      // enable_motion_distortion, deskew, wavelength_nm_code, rng_seed
    std::array<uint32_t, 4> flags2{};      // ranging_cull_mask, material_count, echo_selection_mode, reserved
    std::array<float, 4> quat_start{};     // x, y, z, w
    std::array<float, 4> quat_end{};       // x, y, z, w
};
static_assert(sizeof(GpuLidarUbo) == 320, "GpuLidarUbo std140 size mismatch");

struct alignas(16) GpuLidarMaterial {
    std::array<float, 4> refl_retro_trans{};            // refl_905, refl_1550, retro, trans_905
    std::array<float, 4> trans1550_rough_half_flags{};  // trans_1550, roughness, retro_half_angle_rad, uintBitsToFloat(flags)
};
static_assert(sizeof(GpuLidarMaterial) == 32, "GpuLidarMaterial std430 size mismatch");

struct alignas(16) GpuLidarEcho {
    std::array<float, 4> pos_range{};                   // xyz, range_m
    std::array<float, 4> intensity_energy_time_ring{};  // intensity, rx_energy, rel_time_s, uintBitsToFloat(ring)
    std::array<uint32_t, 4> meta{};                     // valid_reason, echo_index, instance_id, material_id
};
static_assert(sizeof(GpuLidarEcho) == 48, "GpuLidarEcho std430 size mismatch");

struct alignas(16) GpuRadarUbo {
    std::array<float, 16> t_world_sensor{};
    std::array<float, 16> t_sensor_world{};
    std::array<float, 4> sensor_vel_world{};  // xyz, frequency_hz
    std::array<float, 4> fov_range{};         // half_hfov, half_vfov, min_range, max_range
    std::array<float, 4> gain_params{};       // ref_tx_gain_db, default_rcs_dbm2, min_intensity_db, spec_thresh
    std::array<float, 4> noise_params{};      // range_std, az_std, vel_std, intensity_std_db
    std::array<float, 4> env_params{};        // rain_rate_mmph, fog_extinction_inv_m, wetness, reserved
    std::array<uint32_t, 4> grid_flags{};     // az_bins, el_bins, realistic_mode, rng_seed
    std::array<uint32_t, 4> scene_flags{};    // cull_mask, material_count, instance_count, ego_instance_id
};
static_assert(sizeof(GpuRadarUbo) == 240, "GpuRadarUbo std140 size mismatch");

struct alignas(16) GpuRadarMaterial {
    std::array<float, 4> rcs_spec_atten_refl{};  // rcs_dbm2, specularity, attenuation_db, reflectance
};
static_assert(sizeof(GpuRadarMaterial) == 16, "GpuRadarMaterial std430 size mismatch");

struct alignas(16) GpuInstanceVelocity {
    std::array<float, 4> vel_world_xyz{};
    std::array<float, 4> ang_vel_xyz{};
};
static_assert(sizeof(GpuInstanceVelocity) == 32, "GpuInstanceVelocity std430 size mismatch");

// Exact packed scene layouts matching PhotorealVulkanRenderer & photoreal_pt.comp.
struct alignas(16) PackedRangingVertex {
    std::array<float, 4> pos_u{};
    std::array<float, 4> norm_v{};
    std::array<float, 4> tangent_w{};
    std::array<float, 4> color{1.0f, 1.0f, 1.0f, 1.0f};
};
static_assert(sizeof(PackedRangingVertex) == 64, "PackedRangingVertex size mismatch");

struct alignas(16) PackedRangingTriMeta {
    uint32_t material_id = 1;
    uint32_t part_id = 0;
    uint32_t semantic_id = 0;
    uint32_t flags = 0;
};
static_assert(sizeof(PackedRangingTriMeta) == 16, "PackedRangingTriMeta size mismatch");

struct alignas(16) PackedRangingInstanceDesc {
    std::array<float, 16> model_mat{};
    std::array<float, 16> normal_mat{};
    std::array<uint32_t, 4> offsets_ids{};
    std::array<uint32_t, 4> mat_info{};
    std::array<float, 4> paint_tint_rgba{};
};
static_assert(sizeof(PackedRangingInstanceDesc) == 176, "PackedRangingInstanceDesc size mismatch");

inline float UintBitsToFloat(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint32_t FloatBitsToUint(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    return u;
}

uint64_t HashLidarFiringTable(const std::vector<LidarBeamSpec>& table) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(static_cast<uint64_t>(table.size()));
    for (const LidarBeamSpec& b : table) {
        mix(static_cast<uint64_t>(b.ring_id));
        mix(static_cast<uint64_t>(FloatBitsToUint(b.azimuth_rad)));
        mix(static_cast<uint64_t>(FloatBitsToUint(b.elevation_rad)));
        mix(static_cast<uint64_t>(FloatBitsToUint(b.time_offset_s)));
    }
    return h;
}

std::string DefaultSpvDir() {
#ifdef GS_SHADER_SPV_DIR
    return std::string(GS_SHADER_SPV_DIR);
#else
    return ".";
#endif
}

VkDeviceAddress AlignUpAddr(VkDeviceAddress addr, VkDeviceSize align) {
    if (align <= 1) return addr;
    return (addr + align - 1) & ~(align - 1);
}

Mat4f MakeModelMatrix(const Transform3f& tf, const Vec3f& scale) {
    Mat4f m = tf.ToMatrix();
    for (int r = 0; r < 3; ++r) {
        m.At(r, 0) *= scale.x;
        m.At(r, 1) *= scale.y;
        m.At(r, 2) *= scale.z;
    }
    return m;
}

Mat4f MakeNormalMatrix(const Transform3f& tf, const Vec3f& scale) {
    Mat4f m = tf.ToMatrix();
    float ix = (std::abs(scale.x) > 1e-6f) ? (1.0f / scale.x) : 1.0f;
    float iy = (std::abs(scale.y) > 1e-6f) ? (1.0f / scale.y) : 1.0f;
    float iz = (std::abs(scale.z) > 1e-6f) ? (1.0f / scale.z) : 1.0f;
    for (int r = 0; r < 3; ++r) {
        m.At(r, 0) *= ix;
        m.At(r, 1) *= iy;
        m.At(r, 2) *= iz;
    }
    m.At(0, 3) = 0.0f;
    m.At(1, 3) = 0.0f;
    m.At(2, 3) = 0.0f;
    return m;
}

VkTransformMatrixKHR MakeVkTransform3x4(const Mat4f& m) {
    VkTransformMatrixKHR out{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) {
            out.matrix[r][c] = m.At(r, c);
        }
    }
    return out;
}

GpuLidarMaterial MakeFallbackLidarMaterial(uint32_t mat_id) {
    GpuLidarMaterial m{};
    float r905 = 0.45f;
    float r1550 = 0.40f;
    float retro = 0.0f;
    float t905 = 0.0f;
    float t1550 = 0.0f;
    float rough = 0.5f;
    float half_ang = 0.25f;
    uint32_t flags = 0u;

    switch (mat_id) {
        case BuiltinMaterialId::kAsphalt:
            r905 = 0.14f; r1550 = 0.12f; rough = 0.82f; break;
        case BuiltinMaterialId::kConcrete:
            r905 = 0.42f; r1550 = 0.38f; rough = 0.78f; break;
        case BuiltinMaterialId::kCarPaint:
            r905 = 0.55f; r1550 = 0.48f; rough = 0.30f; break;
        case BuiltinMaterialId::kAutomotiveGlass:
            r905 = 0.08f; r1550 = 0.07f; t905 = 0.82f; t1550 = 0.75f; rough = 0.02f;
            flags = kLidarMatFlagTransparent | kLidarMatFlagThinGlass; break;
        case BuiltinMaterialId::kRetroreflectiveSign:
            r905 = 0.85f; r1550 = 0.80f; retro = 6.0f; half_ang = 0.30f; rough = 0.25f; break;
        case BuiltinMaterialId::kPedestrianRubber:
            r905 = 0.07f; r1550 = 0.06f; rough = 0.88f; break;
        case BuiltinMaterialId::kVegetation:
            r905 = 0.52f; r1550 = 0.25f; t905 = 0.28f; t1550 = 0.18f; rough = 0.72f;
            flags = kLidarMatFlagTransparent; break;
        case BuiltinMaterialId::kRoadMarkingPaint:
            r905 = 0.72f; r1550 = 0.65f; retro = 1.2f; half_ang = 0.35f; rough = 0.55f; break;
        case 12u:  // Photoreal building glass
            r905 = 0.10f; r1550 = 0.08f; t905 = 0.78f; t1550 = 0.70f; rough = 0.03f;
            flags = kLidarMatFlagTransparent | kLidarMatFlagThinGlass; break;
        case 18u:  // Metallic pole / guardrail
            r905 = 0.75f; r1550 = 0.72f; rough = 0.25f; break;
        default:
            break;
    }

    m.refl_retro_trans = {r905, r1550, retro, t905};
    m.trans1550_rough_half_flags = {t1550, rough, half_ang, UintBitsToFloat(flags)};
    return m;
}

GpuRadarMaterial MakeFallbackRadarMaterial(uint32_t mat_id, float wetness) {
    GpuRadarMaterial m{};
    float rcs = 0.0f;
    float spec = 0.20f;
    float atten = 8.0f;
    float refl = 0.45f;

    switch (mat_id) {
        case BuiltinMaterialId::kAsphalt:
            rcs = -12.0f; refl = 0.35f; spec = 0.20f + 0.55f * wetness; atten = 10.0f - 5.0f * wetness; break;
        case BuiltinMaterialId::kConcrete:
            rcs = -6.0f; refl = 0.48f; spec = 0.30f + 0.40f * wetness; atten = 8.0f - 3.5f * wetness; break;
        case BuiltinMaterialId::kCarPaint:
            rcs = 10.0f; refl = 0.94f; spec = 0.88f; atten = 3.0f; break;
        case BuiltinMaterialId::kAutomotiveGlass:
            rcs = -4.0f; refl = 0.35f; spec = 0.45f; atten = 7.0f; break;
        case BuiltinMaterialId::kRetroreflectiveSign:
            rcs = 2.0f; refl = 0.92f; spec = 0.85f; atten = 3.5f; break;
        case BuiltinMaterialId::kPedestrianRubber:
            rcs = -5.0f; refl = 0.30f; spec = 0.12f; atten = 12.0f; break;
        case BuiltinMaterialId::kVegetation:
            rcs = -8.0f; refl = 0.25f; spec = 0.08f; atten = 14.0f; break;
        case BuiltinMaterialId::kRoadMarkingPaint:
            rcs = -14.0f; refl = 0.36f; spec = 0.20f + 0.50f * wetness; atten = 10.0f - 4.5f * wetness; break;
        case 18u:  // Metallic pole / guardrail
            rcs = 12.0f; refl = 0.96f; spec = 0.92f; atten = 2.5f; break;
        default:
            break;
    }

    m.rcs_spec_atten_refl = {rcs, std::clamp(spec, 0.0f, 0.98f), std::max(0.0f, atten), refl};
    return m;
}

}  // namespace

// ============================================================================
// StandaloneRangingScene
// ============================================================================

void StandaloneRangingScene::Destroy(VulkanContext* ctx) {
    if (!ctx || !ctx->IsInitialized()) {
        blases.clear();
        blas_buffers.clear();
        blas_vert_buffers.clear();
        blas_idx_buffers.clear();
        tlas = VK_NULL_HANDLE;
        inst_count = 0;
        return;
    }

    VkDevice dev = ctx->Device();
    vkDeviceWaitIdle(dev);
    const auto& fn = ctx->ExtFunctions();

    if (tlas != VK_NULL_HANDLE && fn.vkDestroyAccelerationStructureKHR) {
        fn.vkDestroyAccelerationStructureKHR(dev, tlas, nullptr);
        tlas = VK_NULL_HANDLE;
    }
    ctx->DestroyBuffer(tlas_buffer);
    ctx->DestroyBuffer(tlas_insts_buffer);

    for (VkAccelerationStructureKHR blas : blases) {
        if (blas != VK_NULL_HANDLE && fn.vkDestroyAccelerationStructureKHR) {
            fn.vkDestroyAccelerationStructureKHR(dev, blas, nullptr);
        }
    }
    blases.clear();
    for (auto& b : blas_buffers) ctx->DestroyBuffer(b);
    for (auto& b : blas_vert_buffers) ctx->DestroyBuffer(b);
    for (auto& b : blas_idx_buffers) ctx->DestroyBuffer(b);
    blas_buffers.clear();
    blas_vert_buffers.clear();
    blas_idx_buffers.clear();

    ctx->DestroyBuffer(vert_buffer);
    ctx->DestroyBuffer(idx_buffer);
    ctx->DestroyBuffer(tri_buffer);
    ctx->DestroyBuffer(inst_desc_buffer);
    inst_count = 0;
}

// ============================================================================
// GpuRangingSensorPipeline Lifecycle
// ============================================================================

GpuRangingSensorPipeline::~GpuRangingSensorPipeline() {
    Shutdown();
}

bool GpuRangingSensorPipeline::Initialize(VulkanContext* ctx,
                                          const std::string& spv_dir,
                                          std::string* err) {
    Shutdown();
    if (!ctx || !ctx->IsInitialized()) {
        if (err) *err = "GpuRangingSensorPipeline requires an initialized VulkanContext";
        return false;
    }
    if (!ctx->IsAccelerationStructureEnabled() || !ctx->IsRayQueryEnabled()) {
        if (err) *err = "VulkanContext lacks acceleration_structure / ray_query extensions";
        return false;
    }

    vk_ = ctx;
    if (!CreatePipelines(spv_dir, err)) {
        Shutdown();
        return false;
    }

    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    if (!vk_->CreateBuffer(sizeof(GpuLidarUbo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, host_mem,
                           VramCategory::kOther, lidar_ubo_buf_, err) ||
        !vk_->CreateBuffer(sizeof(GpuRadarUbo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, host_mem,
                           VramCategory::kOther, radar_ubo_buf_, err) ||
        !vk_->CreateBuffer(sizeof(GpuLidarMaterial) * kMaxMaterialSlots,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                           VramCategory::kOther, lidar_mat_buf_, err) ||
        !vk_->CreateBuffer(sizeof(GpuRadarMaterial) * kMaxMaterialSlots,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                           VramCategory::kOther, radar_mat_buf_, err)) {
        Shutdown();
        return false;
    }

    initialized_ = true;

    // Populate default physical material tables immediately so sensors work out-of-the-box.
    DynamicSurfaceState default_env{};
    if (!UploadMaterialTables(nullptr, default_env, err)) {
        Shutdown();
        return false;
    }

    return true;
}

void GpuRangingSensorPipeline::Shutdown() {
    if (vk_ && vk_->IsInitialized()) {
        VkDevice dev = vk_->Device();
        vkDeviceWaitIdle(dev);

        if (lidar_pipe_ != VK_NULL_HANDLE) vkDestroyPipeline(dev, lidar_pipe_, nullptr);
        if (lidar_pipe_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev, lidar_pipe_layout_, nullptr);
        if (lidar_dsl_ != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(dev, lidar_dsl_, nullptr);

        if (radar_pipe_ != VK_NULL_HANDLE) vkDestroyPipeline(dev, radar_pipe_, nullptr);
        if (radar_pipe_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev, radar_pipe_layout_, nullptr);
        if (radar_dsl_ != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(dev, radar_dsl_, nullptr);

        if (desc_pool_ != VK_NULL_HANDLE) vkDestroyDescriptorPool(dev, desc_pool_, nullptr);

        vk_->DestroyBuffer(lidar_ubo_buf_);
        vk_->DestroyBuffer(lidar_mat_buf_);
        vk_->DestroyBuffer(lidar_beam_buf_);
        vk_->DestroyBuffer(lidar_echo_buf_);

        vk_->DestroyBuffer(radar_ubo_buf_);
        vk_->DestroyBuffer(radar_mat_buf_);
        vk_->DestroyBuffer(radar_vel_buf_);
        vk_->DestroyBuffer(radar_hit_buf_);
    }

    lidar_pipe_ = VK_NULL_HANDLE;
    lidar_pipe_layout_ = VK_NULL_HANDLE;
    lidar_dsl_ = VK_NULL_HANDLE;
    lidar_ds_ = VK_NULL_HANDLE;

    radar_pipe_ = VK_NULL_HANDLE;
    radar_pipe_layout_ = VK_NULL_HANDLE;
    radar_dsl_ = VK_NULL_HANDLE;
    radar_ds_ = VK_NULL_HANDLE;

    desc_pool_ = VK_NULL_HANDLE;
    vk_ = nullptr;
    initialized_ = false;
    lidar_beam_cache_valid_ = false;
    lidar_beam_cache_hash_ = 0;
    lidar_beam_cache_count_ = 0;
    lidar_beam_upload_count_ = 0;
    last_radar_clusters_.clear();
    last_raw_radar_hits_.clear();
}

bool GpuRangingSensorPipeline::CreatePipelines(const std::string& spv_dir, std::string* err) {
    VkDevice dev = vk_->Device();
    std::string dir = spv_dir.empty() ? DefaultSpvDir() : spv_dir;

    auto create_compute_pipe = [&](const std::string& filename, VkPipelineLayout layout,
                                   VkPipeline& out_pipe) -> bool {
        VkShaderModule mod = vk_->LoadShaderModule(dir + "/" + filename, err);
        if (mod == VK_NULL_HANDLE) return false;

        VkPipelineShaderStageCreateInfo st{};
        st.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        st.module = mod;
        st.pName = "main";

        VkComputePipelineCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        ci.stage = st;
        ci.layout = layout;
        VkResult res = vkCreateComputePipelines(dev, vk_->PipelineCache(), 1, &ci, nullptr, &out_pipe);
        vkDestroyShaderModule(dev, mod, nullptr);
        if (res != VK_SUCCESS) {
            if (err) *err = "vkCreateComputePipelines failed for " + filename;
            return false;
        }
        return true;
    };

    // Both lidar_rt.comp and radar_rt.comp share the exact same 9-binding signature:
    // 0: TLAS, 1: UBO, 2..8: SSBOs.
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

    if (vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &lidar_dsl_) != VK_SUCCESS ||
        vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &radar_dsl_) != VK_SUCCESS) {
        if (err) *err = "Failed to create ranging sensor descriptor set layouts";
        return false;
    }

    VkPipelineLayoutCreateInfo pl_ci{};
    pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount = 1;
    pl_ci.pSetLayouts = &lidar_dsl_;
    if (vkCreatePipelineLayout(dev, &pl_ci, nullptr, &lidar_pipe_layout_) != VK_SUCCESS) {
        if (err) *err = "Failed to create LiDAR pipeline layout";
        return false;
    }

    pl_ci.pSetLayouts = &radar_dsl_;
    if (vkCreatePipelineLayout(dev, &pl_ci, nullptr, &radar_pipe_layout_) != VK_SUCCESS) {
        if (err) *err = "Failed to create Radar pipeline layout";
        return false;
    }

    if (!create_compute_pipe("lidar_rt.comp.spv", lidar_pipe_layout_, lidar_pipe_) ||
        !create_compute_pipe("radar_rt.comp.spv", radar_pipe_layout_, radar_pipe_)) {
        return false;
    }

    std::array<VkDescriptorPoolSize, 3> pool_sizes{{
        {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 2},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 14},
    }};
    VkDescriptorPoolCreateInfo dp_ci{};
    dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_ci.maxSets = 2;
    dp_ci.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
    dp_ci.pPoolSizes = pool_sizes.data();
    if (vkCreateDescriptorPool(dev, &dp_ci, nullptr, &desc_pool_) != VK_SUCCESS) {
        if (err) *err = "Failed to create ranging sensor descriptor pool";
        return false;
    }

    std::array<VkDescriptorSetLayout, 2> layouts{lidar_dsl_, radar_dsl_};
    std::array<VkDescriptorSet, 2> sets{};
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = desc_pool_;
    ai.descriptorSetCount = 2;
    ai.pSetLayouts = layouts.data();
    if (vkAllocateDescriptorSets(dev, &ai, sets.data()) != VK_SUCCESS) {
        if (err) *err = "Failed to allocate ranging sensor descriptor sets";
        return false;
    }
    lidar_ds_ = sets[0];
    radar_ds_ = sets[1];
    return true;
}

// ============================================================================
// 5-Domain Material Table Upload (LiDAR 905/1550 nm + Radar 77 GHz)
// ============================================================================

bool GpuRangingSensorPipeline::UploadMaterialTables(const IMaterialDatabase* materials,
                                                    const DynamicSurfaceState& env_state,
                                                    MaterialIdNamespace id_namespace,
                                                    std::string* err) {
    return UploadMaterialTables(materials, env_state, err, id_namespace);
}

bool GpuRangingSensorPipeline::UploadMaterialTables(const IMaterialDatabase* materials,
                                                    const DynamicSurfaceState& env_state,
                                                    std::string* err,
                                                    MaterialIdNamespace id_namespace) {
    if (!initialized_) {
        if (err) *err = "GpuRangingSensorPipeline is not initialized";
        return false;
    }

    const float wetness = std::clamp(env_state.wetness, 0.0f, 1.0f);
    const auto* full_db = dynamic_cast<const MaterialDatabase*>(materials);

    std::vector<GpuLidarMaterial> lidar_mats(kMaxMaterialSlots);
    std::vector<GpuRadarMaterial> radar_mats(kMaxMaterialSlots);

    constexpr uint32_t kMaxPhotorealSlot =
        static_cast<uint32_t>(PhotorealMaterialSlot::kUrbanGround);

    for (uint32_t id = 0; id < kMaxMaterialSlots; ++id) {
        uint32_t phys_id = id;
        if (id_namespace == MaterialIdNamespace::kPhotorealSlot && id != 0u) {
            if (id <= kMaxPhotorealSlot) {
                phys_id = PhotorealSlotToBuiltinMaterialId(id);
            } else if (full_db == nullptr || !full_db->LatestHandle(id).has_value()) {
                phys_id = PhotorealSlotToBuiltinMaterialId(id);
            }
        }

        lidar_mats[id] = MakeFallbackLidarMaterial(phys_id);
        radar_mats[id] = MakeFallbackRadarMaterial(phys_id, wetness);

        if (materials == nullptr || id == 0u) {
            continue;
        }

        MaterialHandle handle{phys_id, 1u};
        if (full_db != nullptr) {
            if (auto latest = full_db->LatestHandle(phys_id)) {
                handle = *latest;
            }
        }

        // LiDAR domain at 905 nm and 1550 nm (normal incidence; shader applies cos(theta) & retro lobe).
        MaterialQuery q905{};
        q905.domain = MaterialDomain::kLidar;
        q905.wavelength_nm = 905.0f;
        q905.incidence_angle_rad = 0.0f;
        MaterialEvalResult e905 = materials->Evaluate(handle, env_state, q905);

        MaterialQuery q1550{};
        q1550.domain = MaterialDomain::kLidar;
        q1550.wavelength_nm = 1550.0f;
        q1550.incidence_angle_rad = 0.0f;
        MaterialEvalResult e1550 = materials->Evaluate(handle, env_state, q1550);

        if (e905.valid) {
            float r905 = std::max(0.0f, e905.reflectance);
            float r1550 = e1550.valid ? std::max(0.0f, e1550.reflectance) : r905;
            float retro = std::max(0.0f, e905.retro_reflection);
            float t905 = std::clamp(e905.transmittance, 0.0f, 1.0f);
            float t1550 = e1550.valid ? std::clamp(e1550.transmittance, 0.0f, 1.0f) : t905;
            float rough = 0.5f;
            float half_ang = 0.25f;

            bool is_trans = (t905 > 1e-4f || t1550 > 1e-4f);
            bool is_thin_glass = false;

            if (full_db != nullptr) {
                auto resolved = full_db->Resolve(handle, MaterialDomain::kLidar);
                if (resolved.valid && resolved.record != nullptr) {
                    half_ang = std::max(1e-3f, resolved.record->lidar.retro_half_angle_rad);
                    if (resolved.record->has_optical) {
                        rough = resolved.record->optical.roughness;
                    }
                    if (is_trans &&
                        resolved.record->header.category != MaterialCategory::kVegetation) {
                        is_thin_glass = resolved.record->has_optical
                                            ? (resolved.record->optical.transmission > 0.1f ||
                                               resolved.record->optical.roughness < 0.25f)
                                            : (phys_id == BuiltinMaterialId::kAutomotiveGlass);
                    }
                }
            } else if (is_trans) {
                is_thin_glass = (phys_id == BuiltinMaterialId::kAutomotiveGlass || phys_id == 12u);
            }

            uint32_t flags = (is_trans ? kLidarMatFlagTransparent : 0u) |
                             (is_thin_glass ? kLidarMatFlagThinGlass : 0u);
            lidar_mats[id].refl_retro_trans = {r905, r1550, retro, t905};
            lidar_mats[id].trans1550_rough_half_flags = {t1550, rough, half_ang, UintBitsToFloat(flags)};
        }

        // Radar domain at 77 GHz.
        MaterialQuery qrad{};
        qrad.domain = MaterialDomain::kRadar;
        qrad.frequency_hz = 77.0e9f;
        qrad.incidence_angle_rad = 0.0f;
        MaterialEvalResult erad = materials->Evaluate(handle, env_state, qrad);

        if (erad.valid) {
            float refl = std::clamp(erad.reflectance, 0.0f, 1.0f);
            float rcs = erad.radar_rcs_dbm2;
            float spec = std::clamp(refl * 0.65f, 0.05f, 0.90f);
            float atten = 6.0f + 8.0f * (1.0f - spec);

            bool is_metallic = false;
            if (full_db != nullptr) {
                auto resolved = full_db->Resolve(handle, MaterialDomain::kRadar);
                if (resolved.valid && resolved.record != nullptr) {
                    if (resolved.record->radar.conductivity_s_per_m > 1.0e3f ||
                        (resolved.record->has_optical && resolved.record->optical.metallic > 0.4f)) {
                        is_metallic = true;
                    }
                }
            }

            if (is_metallic || refl >= 0.75f) {
                spec = std::clamp(refl * 0.95f, 0.60f, 0.98f);
                atten = 3.0f;
            } else if (wetness > 0.05f) {
                spec = std::clamp(spec + 0.50f * wetness, 0.0f, 0.92f);
                atten = std::max(3.5f, atten - 4.5f * wetness);
            }

            radar_mats[id].rcs_spec_atten_refl = {rcs, spec, atten, refl};
        }
    }

    std::memcpy(lidar_mat_buf_.mapped, lidar_mats.data(),
                lidar_mats.size() * sizeof(GpuLidarMaterial));
    std::memcpy(radar_mat_buf_.mapped, radar_mats.data(),
                radar_mats.size() * sizeof(GpuRadarMaterial));
    return true;
}

void GpuRangingSensorPipeline::SetRadarGridResolution(uint32_t az_bins, uint32_t el_bins) {
    radar_az_bins_ = std::max<uint32_t>(1u, az_bins);
    radar_el_bins_ = std::max<uint32_t>(1u, el_bins);
}

void GpuRangingSensorPipeline::SetRadarSpecularThreshold(float threshold) {
    radar_spec_threshold_ = std::clamp(threshold, 0.0f, 1.0f);
}

// ============================================================================
// Buffer Sizing Helpers
// ============================================================================

bool GpuRangingSensorPipeline::EnsureLidarBuffers(uint32_t beam_count,
                                                  uint32_t max_echoes,
                                                  std::string* err) {
    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkDeviceSize beam_bytes = std::max<VkDeviceSize>(16, static_cast<VkDeviceSize>(beam_count) * 16);
    VkDeviceSize echo_bytes = std::max<VkDeviceSize>(
        sizeof(GpuLidarEcho),
        static_cast<VkDeviceSize>(beam_count) * max_echoes * sizeof(GpuLidarEcho));

    if (lidar_beam_buf_.size < beam_bytes) {
        if (!vk_->CreateBuffer(beam_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                               VramCategory::kOther, lidar_beam_buf_, err)) {
            return false;
        }
        lidar_beam_cache_valid_ = false;
    }
    if (lidar_echo_buf_.size < echo_bytes) {
        if (!vk_->CreateBuffer(echo_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               host_mem | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                               VramCategory::kOutputBuffers, lidar_echo_buf_, err)) {
            return false;
        }
    }
    return true;
}

bool GpuRangingSensorPipeline::EnsureRadarBuffers(uint32_t inst_count,
                                                  uint32_t az_bins,
                                                  uint32_t el_bins,
                                                  std::string* err) {
    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkDeviceSize vel_bytes = std::max<VkDeviceSize>(
        sizeof(GpuInstanceVelocity),
        static_cast<VkDeviceSize>(std::max<uint32_t>(1u, inst_count)) * sizeof(GpuInstanceVelocity));
    VkDeviceSize hit_bytes = std::max<VkDeviceSize>(
        sizeof(GpuRadarHit),
        static_cast<VkDeviceSize>(az_bins) * el_bins * 2u * sizeof(GpuRadarHit));

    if (radar_vel_buf_.size < vel_bytes) {
        if (!vk_->CreateBuffer(vel_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                               VramCategory::kOther, radar_vel_buf_, err)) {
            return false;
        }
    }
    if (radar_hit_buf_.size < hit_bytes) {
        if (!vk_->CreateBuffer(hit_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               host_mem | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                               VramCategory::kOutputBuffers, radar_hit_buf_, err)) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// Unified GPU Ray-Traced LiDAR Dispatch & Readback
// ============================================================================

bool GpuRangingSensorPipeline::TraceLidarScan(const GpuRangingSceneBindings& scene,
                                              const LidarConfig& cfg,
                                              const Transform3f& ego_start,
                                              const Transform3f& ego_end,
                                              const DynamicSurfaceState& env_state,
                                              const SensorSampleHeader& header,
                                              uint64_t seed,
                                              LidarScanOutput& out_scan,
                                              double* out_gpu_ms,
                                              std::string* err) {
    if (!initialized_) {
        if (err) *err = "GpuRangingSensorPipeline is not initialized";
        return false;
    }
    if (!scene.IsValid()) {
        if (err) *err = "Invalid GpuRangingSceneBindings passed to TraceLidarScan";
        return false;
    }

    out_scan = {};
    out_scan.header = header;
    out_scan.complete = true;
    out_scan.accumulated_azimuth_deg = cfg.horizontal_fov_deg;

    const uint32_t beam_count = static_cast<uint32_t>(cfg.firing_table.size());
    if (beam_count == 0u) {
        if (out_gpu_ms) *out_gpu_ms = 0.0;
        return true;
    }

    const uint32_t max_echoes = std::clamp(cfg.max_echoes_per_beam, 1u, 3u);
    if (!EnsureLidarBuffers(beam_count, max_echoes, err)) {
        return false;
    }

    const Transform3f t_s_start = ego_start * cfg.mount_t_vehicle_sensor;
    const Transform3f t_s_end = ego_end * cfg.mount_t_vehicle_sensor;
    const Transform3f t_ref_inv = t_s_start.Inverse();
    const Quatf q_start = t_s_start.rotation.Normalized();
    const Quatf q_end = t_s_end.rotation.Normalized();

    const float scan_period_s = ResolveLidarScanPeriodSeconds(cfg);

    GpuLidarUbo ubo{};
    ubo.t_sensor_start = t_s_start.ToMatrix().m;
    ubo.t_sensor_end = t_s_end.ToMatrix().m;
    ubo.t_ref_inv = t_ref_inv.ToMatrix().m;
    ubo.system_params = {
        cfg.system_constant_k,
        cfg.tx_energy_j,
        cfg.detection_threshold,
        cfg.saturation_energy,
    };
    ubo.range_params = {
        cfg.min_range_m,
        cfg.max_range_m,
        std::max(0.0f, env_state.fog_extinction_inv_m),
        cfg.fixed_one_way_transmittance,
    };
    ubo.noise_params = {
        cfg.range_noise_stddev_m,
        cfg.intensity_noise_stddev,
        cfg.beam_divergence_rad,
        scan_period_s,
    };
    ubo.flags0 = {
        beam_count,
        max_echoes,
        (cfg.sub_rays_per_beam >= 5u) ? 5u : 1u,
        (header.mode == MeasurementMode::kRealistic) ? 1u : 0u,
    };
    ubo.flags1 = {
        cfg.enable_motion_distortion ? 1u : 0u,
        cfg.output_deskewed_points ? 1u : 0u,
        (cfg.wavelength_nm > 1200.0f) ? 1u : 0u,
        static_cast<uint32_t>((seed ^ (header.sequence * 0x9E3779B97F4A7C15ULL)) & 0xFFFFFFFFu),
    };
    ubo.flags2 = {
        static_cast<uint32_t>(cfg.ranging_cull_mask),
        kMaxMaterialSlots,
        static_cast<uint32_t>(cfg.echo_selection_mode),
        0u,
    };
    ubo.quat_start = {q_start.x, q_start.y, q_start.z, q_start.w};
    ubo.quat_end = {q_end.x, q_end.y, q_end.z, q_end.w};
    std::memcpy(lidar_ubo_buf_.mapped, &ubo, sizeof(ubo));

    // Upload per-beam firing table only when the firing table contents or buffer allocation changed.
    const uint64_t beam_hash = HashLidarFiringTable(cfg.firing_table);
    if (!lidar_beam_cache_valid_ || lidar_beam_cache_hash_ != beam_hash ||
        lidar_beam_cache_count_ != beam_count) {
        auto* beam_dst = static_cast<std::array<float, 4>*>(lidar_beam_buf_.mapped);
        for (uint32_t i = 0; i < beam_count; ++i) {
            const LidarBeamSpec& b = cfg.firing_table[i];
            beam_dst[i] = {
                b.azimuth_rad,
                b.elevation_rad,
                b.time_offset_s,
                UintBitsToFloat(static_cast<uint32_t>(b.ring_id)),
            };
        }
        lidar_beam_cache_valid_ = true;
        lidar_beam_cache_hash_ = beam_hash;
        lidar_beam_cache_count_ = beam_count;
        ++lidar_beam_upload_count_;
    }

    // Update descriptor set.
    VkWriteDescriptorSetAccelerationStructureKHR as_write{};
    as_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
    as_write.accelerationStructureCount = 1;
    as_write.pAccelerationStructures = &scene.tlas;

    VkDescriptorBufferInfo bi_ubo{lidar_ubo_buf_.buffer, 0, sizeof(GpuLidarUbo)};
    VkDescriptorBufferInfo bi_v{scene.verts, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bi_i{scene.indices, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bi_t{scene.tris, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bi_inst{scene.insts, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bi_mat{lidar_mat_buf_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bi_beam{lidar_beam_buf_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bi_echo{lidar_echo_buf_.buffer, 0, VK_WHOLE_SIZE};

    std::array<VkWriteDescriptorSet, 9> writes{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].pNext = &as_write;
    writes[0].dstSet = lidar_ds_;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;

    auto set_buf = [&](uint32_t b, VkDescriptorType type, const VkDescriptorBufferInfo* info) {
        writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[b].dstSet = lidar_ds_;
        writes[b].dstBinding = b;
        writes[b].descriptorCount = 1;
        writes[b].descriptorType = type;
        writes[b].pBufferInfo = info;
    };
    set_buf(1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &bi_ubo);
    set_buf(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bi_v);
    set_buf(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bi_i);
    set_buf(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bi_t);
    set_buf(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bi_inst);
    set_buf(6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bi_mat);
    set_buf(7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bi_beam);
    set_buf(8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bi_echo);
    vkUpdateDescriptorSets(vk_->Device(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);

    const bool use_ts = (vk_->TimestampQueryPool() != VK_NULL_HANDLE &&
                         vk_->TimestampQueryCapacity() >= 2);
    auto t0_cpu = std::chrono::steady_clock::now();

    VkCommandBuffer cmd = vk_->BeginSingleTimeCommands();
    if (use_ts) {
        vkCmdResetQueryPool(cmd, vk_->TimestampQueryPool(), 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk_->TimestampQueryPool(), 0);
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, lidar_pipe_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, lidar_pipe_layout_,
                            0, 1, &lidar_ds_, 0, nullptr);
    const uint32_t groups_x = (beam_count + 63u) / 64u;
    vkCmdDispatch(cmd, groups_x, 1u, 1u);

    VkMemoryBarrier mem_barrier{};
    mem_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mem_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mem_barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mem_barrier, 0, nullptr, 0, nullptr);

    if (use_ts) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk_->TimestampQueryPool(), 1);
    }

    if (!vk_->EndSingleTimeCommands(cmd)) {
        if (err) *err = "Failed executing GPU LiDAR ray-query compute command buffer";
        return false;
    }

    auto t1_cpu = std::chrono::steady_clock::now();
    if (out_gpu_ms != nullptr) {
        std::vector<double> ts_ns;
        if (use_ts && vk_->ReadTimestampsNs(0, 2, ts_ns) && ts_ns.size() == 2 &&
            ts_ns[1] >= ts_ns[0]) {
            *out_gpu_ms = (ts_ns[1] - ts_ns[0]) * 1e-6;
        } else {
            *out_gpu_ms = std::chrono::duration<double, std::milli>(t1_cpu - t0_cpu).count();
        }
    }

    // Read back GPU echoes into LidarScanOutput.
    vk_->InvalidateBuffer(lidar_echo_buf_);
    const auto* echoes = static_cast<const GpuLidarEcho*>(lidar_echo_buf_.mapped);
    out_scan.points.reserve(beam_count);

    for (uint32_t b = 0; b < beam_count; ++b) {
        uint32_t valid_echoes = 0;
        LidarInvalidReason first_reason = LidarInvalidReason::kNoHit;
        for (uint32_t e = 0; e < max_echoes; ++e) {
            const GpuLidarEcho& ge = echoes[static_cast<size_t>(b) * max_echoes + e];
            const uint32_t reason = ge.meta[0];
            if (e == 0u) {
                first_reason = static_cast<LidarInvalidReason>(std::min<uint32_t>(reason, 5u));
            }
            if (reason != 0u) {
                continue;
            }
            LidarPoint pt;
            pt.position_sensor = {ge.pos_range[0], ge.pos_range[1], ge.pos_range[2]};
            pt.range_m = ge.pos_range[3];
            pt.intensity = ge.intensity_energy_time_ring[0];
            pt.rx_energy = ge.intensity_energy_time_ring[1];
            pt.saturated = (pt.rx_energy >= cfg.saturation_energy);
            pt.relative_time_s = ge.intensity_energy_time_ring[2];
            pt.ring_id = static_cast<uint16_t>(FloatBitsToUint(ge.intensity_energy_time_ring[3]));
            pt.echo_index = static_cast<uint8_t>(ge.meta[1]);
            pt.hit_entity = (ge.meta[2] != 0u) ? EntityId{ge.meta[2], 1u} : EntityId{};
            pt.material = (ge.meta[3] != 0u) ? MaterialHandle{ge.meta[3], 1u} : MaterialHandle{};
            out_scan.points.push_back(pt);
            ++valid_echoes;
        }
        if (valid_echoes == 0u) {
            out_scan.invalid_beams.push_back({b, first_reason});
        }
    }

    return true;
}

// ============================================================================
// GPU SBR 2-Bounce Multipath Radar Dispatch, Readback & Clustering
// ============================================================================

bool GpuRangingSensorPipeline::TraceRadarFrame(const GpuRangingSceneBindings& scene,
                                               const RadarConfig& cfg,
                                               const ActorSnapshot& ego_actor,
                                               const std::vector<Vec3f>& instance_velocities,
                                               const DynamicSurfaceState& env_state,
                                               const SensorSampleHeader& header,
                                               uint64_t seed,
                                               RadarFrameOutput& out_frame,
                                               double* out_gpu_ms,
                                               std::string* err) {
    static const std::vector<Vec3f> kEmptyAngularVelocities;
    return TraceRadarFrame(scene, cfg, ego_actor, instance_velocities, kEmptyAngularVelocities,
                           env_state, header, seed, out_frame, out_gpu_ms, err);
}

bool GpuRangingSensorPipeline::TraceRadarFrame(const GpuRangingSceneBindings& scene,
                                               const RadarConfig& cfg,
                                               const ActorSnapshot& ego_actor,
                                               const std::vector<Vec3f>& instance_velocities,
                                               const std::vector<Vec3f>& instance_angular_velocities,
                                               const DynamicSurfaceState& env_state,
                                               const SensorSampleHeader& header,
                                               uint64_t seed,
                                               RadarFrameOutput& out_frame,
                                               double* out_gpu_ms,
                                               std::string* err) {
    if (!initialized_) {
        if (err) *err = "GpuRangingSensorPipeline is not initialized";
        return false;
    }
    if (!scene.IsValid()) {
        if (err) *err = "Invalid GpuRangingSceneBindings passed to TraceRadarFrame";
        return false;
    }

    out_frame = {};
    out_frame.header = header;
    last_radar_clusters_.clear();
    last_raw_radar_hits_.clear();

    const uint32_t az_bins = radar_az_bins_;
    const uint32_t el_bins = radar_el_bins_;
    const uint32_t inst_count = std::max<uint32_t>(1u, scene.inst_count);
    if (!EnsureRadarBuffers(inst_count, az_bins, el_bins, err)) {
        return false;
    }

    const Transform3f t_w_s = ego_actor.pose * cfg.mount_t_vehicle_sensor;
    const Transform3f t_s_w = t_w_s.Inverse();
    const Vec3f lever_world = ego_actor.pose.TransformDirection(cfg.mount_t_vehicle_sensor.translation);
    const Vec3f sensor_vel_world = ego_actor.velocity + ego_actor.angular_velocity.Cross(lever_world);

    GpuRadarUbo ubo{};
    ubo.t_world_sensor = t_w_s.ToMatrix().m;
    ubo.t_sensor_world = t_s_w.ToMatrix().m;
    ubo.sensor_vel_world = {sensor_vel_world.x, sensor_vel_world.y, sensor_vel_world.z, cfg.frequency_hz};
    ubo.fov_range = {
        cfg.horizontal_fov_rad * 0.5f,
        cfg.vertical_fov_rad * 0.5f,
        cfg.min_range_m,
        cfg.max_range_m,
    };
    ubo.gain_params = {
        cfg.reference_tx_gain_db,
        cfg.default_rcs_dbm2,
        cfg.min_intensity_db,
        radar_spec_threshold_,
    };
    ubo.noise_params = {
        cfg.range_noise_stddev_m,
        cfg.azimuth_noise_stddev_rad,
        cfg.radial_vel_noise_stddev_mps,
        cfg.intensity_noise_stddev_db,
    };
    ubo.env_params = {
        std::max(0.0f, env_state.rain_rate_mmph),
        std::max(0.0f, env_state.fog_extinction_inv_m),
        std::clamp(env_state.wetness, 0.0f, 1.0f),
        0.0f,
    };
    ubo.grid_flags = {
        az_bins,
        el_bins,
        (header.mode == MeasurementMode::kRealistic) ? 1u : 0u,
        static_cast<uint32_t>((seed ^ (header.sequence * 0xBF58476D1CE4E5B9ULL)) & 0xFFFFFFFFu),
    };
    ubo.scene_flags = {
        static_cast<uint32_t>(radar_cull_mask_),
        kMaxMaterialSlots,
        inst_count,
        ego_actor.entity.id,
    };
    std::memcpy(radar_ubo_buf_.mapped, &ubo, sizeof(ubo));

    // Upload per-instance world linear & angular velocities.
    auto* vel_dst = static_cast<GpuInstanceVelocity*>(radar_vel_buf_.mapped);
    for (uint32_t i = 0; i < inst_count; ++i) {
        Vec3f v = (i < instance_velocities.size()) ? instance_velocities[i] : Vec3f{};
        Vec3f w = (i < instance_angular_velocities.size()) ? instance_angular_velocities[i] : Vec3f{};
        vel_dst[i].vel_world_xyz = {v.x, v.y, v.z, 0.0f};
        vel_dst[i].ang_vel_xyz = {w.x, w.y, w.z, 0.0f};
    }

    VkWriteDescriptorSetAccelerationStructureKHR as_write{};
    as_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
    as_write.accelerationStructureCount = 1;
    as_write.pAccelerationStructures = &scene.tlas;

    VkDescriptorBufferInfo bi_ubo{radar_ubo_buf_.buffer, 0, sizeof(GpuRadarUbo)};
    VkDescriptorBufferInfo bi_v{scene.verts, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bi_i{scene.indices, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bi_t{scene.tris, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bi_inst{scene.insts, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bi_mat{radar_mat_buf_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bi_vel{radar_vel_buf_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bi_hit{radar_hit_buf_.buffer, 0, VK_WHOLE_SIZE};

    std::array<VkWriteDescriptorSet, 9> writes{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].pNext = &as_write;
    writes[0].dstSet = radar_ds_;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;

    auto set_buf = [&](uint32_t b, VkDescriptorType type, const VkDescriptorBufferInfo* info) {
        writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[b].dstSet = radar_ds_;
        writes[b].dstBinding = b;
        writes[b].descriptorCount = 1;
        writes[b].descriptorType = type;
        writes[b].pBufferInfo = info;
    };
    set_buf(1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &bi_ubo);
    set_buf(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bi_v);
    set_buf(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bi_i);
    set_buf(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bi_t);
    set_buf(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bi_inst);
    set_buf(6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bi_mat);
    set_buf(7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bi_vel);
    set_buf(8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bi_hit);
    vkUpdateDescriptorSets(vk_->Device(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);

    const bool use_ts = (vk_->TimestampQueryPool() != VK_NULL_HANDLE &&
                         vk_->TimestampQueryCapacity() >= 2);
    auto t0_cpu = std::chrono::steady_clock::now();

    VkCommandBuffer cmd = vk_->BeginSingleTimeCommands();
    if (use_ts) {
        vkCmdResetQueryPool(cmd, vk_->TimestampQueryPool(), 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk_->TimestampQueryPool(), 0);
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, radar_pipe_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, radar_pipe_layout_,
                            0, 1, &radar_ds_, 0, nullptr);
    vkCmdDispatch(cmd, (az_bins + 7u) / 8u, (el_bins + 7u) / 8u, 1u);

    VkMemoryBarrier mem_barrier{};
    mem_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mem_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mem_barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mem_barrier, 0, nullptr, 0, nullptr);

    if (use_ts) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk_->TimestampQueryPool(), 1);
    }

    if (!vk_->EndSingleTimeCommands(cmd)) {
        if (err) *err = "Failed executing GPU Radar SBR ray-query compute command buffer";
        return false;
    }

    auto t1_cpu = std::chrono::steady_clock::now();
    if (out_gpu_ms != nullptr) {
        std::vector<double> ts_ns;
        if (use_ts && vk_->ReadTimestampsNs(0, 2, ts_ns) && ts_ns.size() == 2 &&
            ts_ns[1] >= ts_ns[0]) {
            *out_gpu_ms = (ts_ns[1] - ts_ns[0]) * 1e-6;
        } else {
            *out_gpu_ms = std::chrono::duration<double, std::milli>(t1_cpu - t0_cpu).count();
        }
    }

    // Read back GPU hits and cluster strictly in sensor measurement space
    // (range, azimuth, elevation, radial_velocity) using physical resolution gates.
    // Ground-truth IDs and multipath flags are aggregated only as diagnostic metadata.
    const size_t total_slots = static_cast<size_t>(az_bins) * el_bins * 2u;
    vk_->InvalidateBuffer(radar_hit_buf_);
    const auto* hits = static_cast<const GpuRadarHit*>(radar_hit_buf_.mapped);

    for (size_t i = 0; i < total_slots; ++i) {
        const GpuRadarHit& h = hits[i];
        if (h.meta[0] == 0u) continue;
        last_raw_radar_hits_.push_back(h);
    }

    // Peak-seeded deterministic clustering order (highest received power first).
    std::vector<size_t> hit_order(last_raw_radar_hits_.size());
    for (size_t i = 0; i < hit_order.size(); ++i) {
        hit_order[i] = i;
    }
    std::sort(hit_order.begin(), hit_order.end(), [&](size_t a, size_t b) {
        const float ia = last_raw_radar_hits_[a].intensity_d1_d2_rcs[0];
        const float ib = last_raw_radar_hits_[b].intensity_d1_d2_rcs[0];
        if (ia != ib) return ia > ib;
        return a < b;
    });

    constexpr float kRangeGateM = 2.5f;
    constexpr float kAzimuthGateRad = 0.20f;
    constexpr float kElevationGateRad = 0.20f;
    constexpr float kDopplerGateMps = 1.5f;

    struct ClusterAccum {
        bool dominant_is_multipath = false;
        uint32_t dominant_target_id = 0;
        uint32_t dominant_reflector_id = 0;
        uint32_t hit_count = 0;
        double weight_sum = 0.0;
        double range_sum = 0.0;
        double az_cos_sum = 0.0;
        double az_sin_sum = 0.0;
        double el_sum = 0.0;
        double vel_sum = 0.0;
        double d1_sum = 0.0;
        double d2_sum = 0.0;
        float peak_intensity_db = -200.0f;
    };
    std::vector<ClusterAccum> clusters;

    for (size_t idx : hit_order) {
        const GpuRadarHit& h = last_raw_radar_hits_[idx];
        const bool is_mp = (h.meta[1] != 0u);
        const uint32_t target_id = h.meta[2];
        const uint32_t refl_id = h.meta[3];
        const float r = h.range_az_el_vel[0];
        const float az = h.range_az_el_vel[1];
        const float el = h.range_az_el_vel[2];
        const float vel = h.range_az_el_vel[3];
        const float idb = h.intensity_d1_d2_rcs[0];
        const float d1 = h.intensity_d1_d2_rcs[1];
        const float d2 = h.intensity_d1_d2_rcs[2];

        const double w = std::pow(10.0, static_cast<double>(std::clamp(idb, -200.0f, 200.0f)) / 10.0);
        const double cos_az = std::cos(static_cast<double>(az));
        const double sin_az = std::sin(static_cast<double>(az));

        size_t best_cluster = clusters.size();
        float best_norm_dist_sq = std::numeric_limits<float>::infinity();
        for (size_t ci = 0; ci < clusters.size(); ++ci) {
            const ClusterAccum& c = clusters[ci];
            const float c_r = static_cast<float>(c.range_sum / c.weight_sum);
            const float c_az = static_cast<float>(std::atan2(c.az_sin_sum, c.az_cos_sum));
            const float c_el = static_cast<float>(c.el_sum / c.weight_sum);
            const float c_vel = static_cast<float>(c.vel_sum / c.weight_sum);

            const float dr = std::abs(c_r - r);
            const float daz = std::abs(std::remainder(az - c_az, 2.0f * kPiF));
            const float del = std::abs(c_el - el);
            const float dvel = std::abs(c_vel - vel);
            if (dr <= kRangeGateM && daz <= kAzimuthGateRad &&
                del <= kElevationGateRad && dvel <= kDopplerGateMps) {
                const float nr = dr / kRangeGateM;
                const float naz = daz / kAzimuthGateRad;
                const float nel = del / kElevationGateRad;
                const float nvel = dvel / kDopplerGateMps;
                const float d2_norm = nr * nr + naz * naz + nel * nel + nvel * nvel;
                if (d2_norm < best_norm_dist_sq) {
                    best_norm_dist_sq = d2_norm;
                    best_cluster = ci;
                }
            }
        }

        if (best_cluster < clusters.size()) {
            ClusterAccum& c = clusters[best_cluster];
            c.weight_sum += w;
            c.range_sum += w * r;
            c.az_cos_sum += w * cos_az;
            c.az_sin_sum += w * sin_az;
            c.el_sum += w * el;
            c.vel_sum += w * vel;
            c.d1_sum += w * d1;
            c.d2_sum += w * d2;
            if (idb > c.peak_intensity_db) {
                c.peak_intensity_db = idb;
                c.dominant_is_multipath = is_mp;
                c.dominant_target_id = target_id;
                c.dominant_reflector_id = refl_id;
            }
            c.hit_count++;
        } else {
            ClusterAccum c;
            c.dominant_is_multipath = is_mp;
            c.dominant_target_id = target_id;
            c.dominant_reflector_id = refl_id;
            c.hit_count = 1;
            c.weight_sum = w;
            c.range_sum = w * r;
            c.az_cos_sum = w * cos_az;
            c.az_sin_sum = w * sin_az;
            c.el_sum = w * el;
            c.vel_sum = w * vel;
            c.d1_sum = w * d1;
            c.d2_sum = w * d2;
            c.peak_intensity_db = idb;
            clusters.push_back(c);
        }
    }

    // Sort detections strictly in measurement space (ascending range, then azimuth, then elevation).
    std::sort(clusters.begin(), clusters.end(), [](const ClusterAccum& a, const ClusterAccum& b) {
        double ra = a.range_sum / a.weight_sum;
        double rb = b.range_sum / b.weight_sum;
        if (std::abs(ra - rb) > 1e-4) return ra < rb;
        double aza = std::atan2(a.az_sin_sum, a.az_cos_sum);
        double azb = std::atan2(b.az_sin_sum, b.az_cos_sum);
        if (std::abs(aza - azb) > 1e-4) return aza < azb;
        return (a.el_sum / a.weight_sum) < (b.el_sum / b.weight_sum);
    });

    out_frame.detections.reserve(clusters.size());
    last_radar_clusters_.reserve(clusters.size());

    for (const ClusterAccum& c : clusters) {
        // Incoherent power sum over all scatterer returns in this resolution cell.
        const float incoherent_power_db =
            static_cast<float>(10.0 * std::log10(std::max(c.weight_sum, 1e-20)));

        RadarDetection det;
        det.range_m = static_cast<float>(c.range_sum / c.weight_sum);
        det.azimuth_rad = static_cast<float>(std::atan2(c.az_sin_sum, c.az_cos_sum));
        det.elevation_rad = static_cast<float>(c.el_sum / c.weight_sum);
        det.radial_velocity_mps = static_cast<float>(c.vel_sum / c.weight_sum);
        det.intensity_db = incoherent_power_db;
        det.entity = (c.dominant_target_id != 0u) ? EntityId{c.dominant_target_id, 1u} : EntityId{};
        out_frame.detections.push_back(det);

        GpuRadarClusterMeta meta;
        meta.is_multipath = c.dominant_is_multipath;
        meta.hit_count = c.hit_count;
        meta.target_instance_id = c.dominant_target_id;
        meta.reflector_instance_id = c.dominant_reflector_id;
        meta.bounce1_range_m = static_cast<float>(c.d1_sum / c.weight_sum);
        meta.bounce2_range_m = static_cast<float>(c.d2_sum / c.weight_sum);
        meta.peak_intensity_db = c.peak_intensity_db;
        last_radar_clusters_.push_back(meta);
    }

    return true;
}

// ============================================================================
// Standalone Vulkan 1.3 BLAS/TLAS Scene Builder (Zero-Dependency Unit Helper)
// ============================================================================

bool GpuRangingSensorPipeline::BuildStandaloneScene(VulkanContext* ctx,
                                                    const std::vector<PhotorealMeshInput>& meshes,
                                                    const std::vector<PhotorealInstanceInput>& instances,
                                                    StandaloneRangingScene& out_scene,
                                                    std::string* err) {
    out_scene.Destroy(ctx);
    if (!ctx || !ctx->IsInitialized() || !ctx->IsAccelerationStructureEnabled()) {
        if (err) *err = "BuildStandaloneScene requires an initialized VulkanContext with RT AS support";
        return false;
    }
    if (meshes.empty() || instances.empty()) {
        if (err) *err = "BuildStandaloneScene requires at least one mesh and one instance";
        return false;
    }

    VkDevice dev = ctx->Device();
    const auto& fn = ctx->ExtFunctions();
    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkDeviceSize align = std::max<VkDeviceSize>(ctx->Capabilities().min_as_scratch_offset_alignment, 16);

    struct MeshMeta {
        VkDeviceAddress blas_addr = 0;
        uint32_t vert_offset = 0;
        uint32_t idx_offset = 0;
        uint32_t tri_offset = 0;
    };
    std::unordered_map<uint32_t, MeshMeta> mesh_table;

    std::vector<PackedRangingVertex> all_verts;
    std::vector<uint32_t> all_indices;
    std::vector<PackedRangingTriMeta> all_tris;

    for (const auto& mesh : meshes) {
        const MeshGeometry& g = mesh.geometry;
        if (g.vertices.empty() || g.indices.size() < 3 || (g.indices.size() % 3) != 0) {
            if (err) *err = "Invalid mesh geometry in BuildStandaloneScene";
            out_scene.Destroy(ctx);
            return false;
        }

        const size_t vcount = g.vertices.size();
        const size_t tcount = g.indices.size() / 3;

        MeshMeta mm{};
        mm.vert_offset = static_cast<uint32_t>(all_verts.size());
        mm.idx_offset = static_cast<uint32_t>(all_indices.size());
        mm.tri_offset = static_cast<uint32_t>(all_tris.size());

        std::vector<Vec4f> blas_pos(vcount);
        for (size_t i = 0; i < vcount; ++i) {
            const auto& v = g.vertices[i];
            Vec3f n = (v.normal.LengthSq() > 1e-8f) ? v.normal.Normalized() : Vec3f{0.0f, 0.0f, 1.0f};
            Vec3f up = (std::abs(n.z) < 0.99f) ? Vec3f{0.0f, 0.0f, 1.0f} : Vec3f{1.0f, 0.0f, 0.0f};
            Vec3f t = up.Cross(n).Normalized();
            PackedRangingVertex pv{};
            pv.pos_u = {v.position.x, v.position.y, v.position.z, v.uv.x};
            pv.norm_v = {n.x, n.y, n.z, v.uv.y};
            pv.tangent_w = {t.x, t.y, t.z, 1.0f};
            all_verts.push_back(pv);
            blas_pos[i] = {v.position.x, v.position.y, v.position.z, 0.0f};
        }
        all_indices.insert(all_indices.end(), g.indices.begin(), g.indices.end());
        for (size_t t = 0; t < tcount; ++t) {
            if (t < g.primitive_mappings.size()) {
                const auto& pm = g.primitive_mappings[t];
                all_tris.push_back({pm.material_id, pm.part_id, pm.semantic_class_id, 0u});
            } else {
                all_tris.push_back({1u, 0u, 0u, 0u});
            }
        }

        const VkBufferUsageFlags geom_usage =
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        VulkanBuffer bv{}, bi{};
        VkDeviceSize vbytes = blas_pos.size() * sizeof(Vec4f);
        VkDeviceSize ibytes = g.indices.size() * sizeof(uint32_t);
        if (!ctx->CreateBuffer(vbytes, geom_usage, host_mem, VramCategory::kMeshes, bv, err) ||
            !ctx->CreateBuffer(ibytes, geom_usage, host_mem, VramCategory::kMeshes, bi, err)) {
            ctx->DestroyBuffer(bv);
            ctx->DestroyBuffer(bi);
            out_scene.Destroy(ctx);
            return false;
        }
        std::memcpy(bv.mapped, blas_pos.data(), static_cast<size_t>(vbytes));
        std::memcpy(bi.mapped, g.indices.data(), static_cast<size_t>(ibytes));

        VkAccelerationStructureGeometryTrianglesDataKHR tri_data{};
        tri_data.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
        tri_data.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        tri_data.vertexData.deviceAddress = ctx->GetBufferDeviceAddress(bv.buffer);
        tri_data.vertexStride = sizeof(Vec4f);
        tri_data.maxVertex = static_cast<uint32_t>(vcount - 1);
        tri_data.indexType = VK_INDEX_TYPE_UINT32;
        tri_data.indexData.deviceAddress = ctx->GetBufferDeviceAddress(bi.buffer);

        VkAccelerationStructureGeometryKHR as_geom{};
        as_geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
        as_geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        as_geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
        as_geom.geometry.triangles = tri_data;

        VkAccelerationStructureBuildGeometryInfoKHR build_info{};
        build_info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
        build_info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        build_info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        build_info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        build_info.geometryCount = 1;
        build_info.pGeometries = &as_geom;

        uint32_t prim_count = static_cast<uint32_t>(tcount);
        VkAccelerationStructureBuildSizesInfoKHR size_info{};
        size_info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
        fn.vkGetAccelerationStructureBuildSizesKHR(
            dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build_info, &prim_count, &size_info);

        VulkanBuffer as_buf{};
        const VkBufferUsageFlags as_usage =
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        if (!ctx->CreateBuffer(std::max<VkDeviceSize>(size_info.accelerationStructureSize, 256),
                               as_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                               VramCategory::kRtAs, as_buf, err)) {
            ctx->DestroyBuffer(bv);
            ctx->DestroyBuffer(bi);
            out_scene.Destroy(ctx);
            return false;
        }

        VkAccelerationStructureKHR blas = VK_NULL_HANDLE;
        VkAccelerationStructureCreateInfoKHR as_ci{};
        as_ci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
        as_ci.buffer = as_buf.buffer;
        as_ci.size = size_info.accelerationStructureSize;
        as_ci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        if (fn.vkCreateAccelerationStructureKHR(dev, &as_ci, nullptr, &blas) != VK_SUCCESS) {
            ctx->DestroyBuffer(as_buf);
            ctx->DestroyBuffer(bv);
            ctx->DestroyBuffer(bi);
            out_scene.Destroy(ctx);
            if (err) *err = "vkCreateAccelerationStructureKHR (BLAS) failed in BuildStandaloneScene";
            return false;
        }

        VulkanBuffer scratch{};
        if (!ctx->CreateBuffer(size_info.buildScratchSize + align,
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                               VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VramCategory::kRtAs,
                               scratch, err)) {
            fn.vkDestroyAccelerationStructureKHR(dev, blas, nullptr);
            ctx->DestroyBuffer(as_buf);
            ctx->DestroyBuffer(bv);
            ctx->DestroyBuffer(bi);
            out_scene.Destroy(ctx);
            return false;
        }

        build_info.dstAccelerationStructure = blas;
        build_info.scratchData.deviceAddress = AlignUpAddr(ctx->GetBufferDeviceAddress(scratch.buffer), align);

        VkAccelerationStructureBuildRangeInfoKHR range{};
        range.primitiveCount = prim_count;
        const VkAccelerationStructureBuildRangeInfoKHR* p_range = &range;

        VkCommandBuffer cmd = ctx->BeginSingleTimeCommands();
        fn.vkCmdBuildAccelerationStructuresKHR(cmd, 1, &build_info, &p_range);
        bool ok = ctx->EndSingleTimeCommands(cmd);
        ctx->DestroyBuffer(scratch);
        if (!ok) {
            fn.vkDestroyAccelerationStructureKHR(dev, blas, nullptr);
            ctx->DestroyBuffer(as_buf);
            ctx->DestroyBuffer(bv);
            ctx->DestroyBuffer(bi);
            out_scene.Destroy(ctx);
            if (err) *err = "BLAS build command submission failed in BuildStandaloneScene";
            return false;
        }

        VkAccelerationStructureDeviceAddressInfoKHR addr_ci{};
        addr_ci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
        addr_ci.accelerationStructure = blas;
        mm.blas_addr = fn.vkGetAccelerationStructureDeviceAddressKHR(dev, &addr_ci);

        out_scene.blases.push_back(blas);
        out_scene.blas_buffers.push_back(as_buf);
        out_scene.blas_vert_buffers.push_back(bv);
        out_scene.blas_idx_buffers.push_back(bi);
        mesh_table[mesh.mesh_id] = mm;
    }

    // Upload combined scene geometry SSBOs.
    VkDeviceSize vb = all_verts.size() * sizeof(PackedRangingVertex);
    VkDeviceSize ib = all_indices.size() * sizeof(uint32_t);
    VkDeviceSize tb = all_tris.size() * sizeof(PackedRangingTriMeta);
    if (!ctx->CreateBuffer(vb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                           VramCategory::kMeshes, out_scene.vert_buffer, err) ||
        !ctx->CreateBuffer(ib, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                           VramCategory::kMeshes, out_scene.idx_buffer, err) ||
        !ctx->CreateBuffer(tb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                           VramCategory::kMeshes, out_scene.tri_buffer, err)) {
        out_scene.Destroy(ctx);
        return false;
    }
    std::memcpy(out_scene.vert_buffer.mapped, all_verts.data(), static_cast<size_t>(vb));
    std::memcpy(out_scene.idx_buffer.mapped, all_indices.data(), static_cast<size_t>(ib));
    std::memcpy(out_scene.tri_buffer.mapped, all_tris.data(), static_cast<size_t>(tb));

    // Build TLAS & InstanceDescBuffer.
    std::vector<VkAccelerationStructureInstanceKHR> vk_insts;
    std::vector<PackedRangingInstanceDesc> descs;
    vk_insts.reserve(instances.size());
    descs.reserve(instances.size());

    for (const auto& inst : instances) {
        auto it = mesh_table.find(inst.mesh_id);
        if (it == mesh_table.end()) {
            if (err) *err = "Instance references unknown mesh_id " + std::to_string(inst.mesh_id);
            out_scene.Destroy(ctx);
            return false;
        }
        Mat4f model = MakeModelMatrix(inst.transform, inst.scale);
        Mat4f normal_m = MakeNormalMatrix(inst.transform, inst.scale);

        VkAccelerationStructureInstanceKHR vi{};
        vi.transform = MakeVkTransform3x4(model);
        vi.instanceCustomIndex = inst.instance_id & 0x00FFFFFFu;
        vi.mask = inst.mask;
        vi.instanceShaderBindingTableRecordOffset = 0;
        vi.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        vi.accelerationStructureReference = it->second.blas_addr;
        vk_insts.push_back(vi);

        PackedRangingInstanceDesc d{};
        d.model_mat = model.m;
        d.normal_mat = normal_m.m;
        d.offsets_ids = {it->second.vert_offset, it->second.idx_offset, it->second.tri_offset, inst.instance_id};
        d.mat_info = {inst.material_override, inst.semantic_override, 0u, 0u};
        d.paint_tint_rgba = {inst.paint_tint_rgba.x, inst.paint_tint_rgba.y,
                             inst.paint_tint_rgba.z, inst.paint_tint_rgba.w};
        descs.push_back(d);
    }

    VkDeviceSize desc_bytes = descs.size() * sizeof(PackedRangingInstanceDesc);
    if (!ctx->CreateBuffer(desc_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                           VramCategory::kRtAs, out_scene.inst_desc_buffer, err)) {
        out_scene.Destroy(ctx);
        return false;
    }
    std::memcpy(out_scene.inst_desc_buffer.mapped, descs.data(), static_cast<size_t>(desc_bytes));

    VkDeviceSize inst_bytes = vk_insts.size() * sizeof(VkAccelerationStructureInstanceKHR);
    const VkBufferUsageFlags inst_usage =
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (!ctx->CreateBuffer(inst_bytes, inst_usage, host_mem, VramCategory::kRtAs,
                           out_scene.tlas_insts_buffer, err)) {
        out_scene.Destroy(ctx);
        return false;
    }
    std::memcpy(out_scene.tlas_insts_buffer.mapped, vk_insts.data(), static_cast<size_t>(inst_bytes));

    VkAccelerationStructureGeometryInstancesDataKHR inst_data{};
    inst_data.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    inst_data.arrayOfPointers = VK_FALSE;
    inst_data.data.deviceAddress = ctx->GetBufferDeviceAddress(out_scene.tlas_insts_buffer.buffer);

    VkAccelerationStructureGeometryKHR as_geom{};
    as_geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    as_geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    as_geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    as_geom.geometry.instances = inst_data;

    const uint32_t inst_count = static_cast<uint32_t>(vk_insts.size());
    VkAccelerationStructureBuildGeometryInfoKHR build_info{};
    build_info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    build_info.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    build_info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    build_info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    build_info.geometryCount = 1;
    build_info.pGeometries = &as_geom;

    VkAccelerationStructureBuildSizesInfoKHR size_info{};
    size_info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    fn.vkGetAccelerationStructureBuildSizesKHR(
        dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build_info, &inst_count, &size_info);

    const VkBufferUsageFlags as_usage =
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (!ctx->CreateBuffer(std::max<VkDeviceSize>(size_info.accelerationStructureSize, 256),
                           as_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                           VramCategory::kRtAs, out_scene.tlas_buffer, err)) {
        out_scene.Destroy(ctx);
        return false;
    }

    VkAccelerationStructureCreateInfoKHR as_ci{};
    as_ci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    as_ci.buffer = out_scene.tlas_buffer.buffer;
    as_ci.size = size_info.accelerationStructureSize;
    as_ci.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    if (fn.vkCreateAccelerationStructureKHR(dev, &as_ci, nullptr, &out_scene.tlas) != VK_SUCCESS) {
        out_scene.Destroy(ctx);
        if (err) *err = "vkCreateAccelerationStructureKHR (TLAS) failed in BuildStandaloneScene";
        return false;
    }

    VulkanBuffer scratch{};
    if (!ctx->CreateBuffer(size_info.buildScratchSize + align,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VramCategory::kRtAs,
                           scratch, err)) {
        out_scene.Destroy(ctx);
        return false;
    }

    build_info.dstAccelerationStructure = out_scene.tlas;
    build_info.scratchData.deviceAddress = AlignUpAddr(ctx->GetBufferDeviceAddress(scratch.buffer), align);

    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = inst_count;
    const VkAccelerationStructureBuildRangeInfoKHR* p_range = &range;

    VkCommandBuffer cmd = ctx->BeginSingleTimeCommands();
    fn.vkCmdBuildAccelerationStructuresKHR(cmd, 1, &build_info, &p_range);
    bool ok = ctx->EndSingleTimeCommands(cmd);
    ctx->DestroyBuffer(scratch);
    if (!ok) {
        out_scene.Destroy(ctx);
        if (err) *err = "TLAS build command submission failed in BuildStandaloneScene";
        return false;
    }

    out_scene.inst_count = inst_count;
    return true;
}

}  // namespace gs
