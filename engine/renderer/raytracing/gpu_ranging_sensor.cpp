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
constexpr uint32_t kLidarMatFlagAlphaMasked = 4u;
constexpr uint32_t kLidarMatFlagRetroreflective = 8u;

constexpr uint32_t kRadarFeatThreeBounce = 1u;
constexpr uint32_t kRadarFeatRcsSpeckle = 2u;
constexpr uint32_t kRadarFeatCfarGating = 4u;
constexpr uint32_t kRadarFeatMimoSidelobes = 8u;
constexpr uint32_t kRadarFeatRainClutter = 16u;
constexpr uint32_t kRadarFeatDopplerWrap = 32u;
constexpr uint32_t kRadarFeatMicroDoppler = 64u;

constexpr uint32_t kDynamicPbrMaterialBase = 32u;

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
    std::array<uint32_t, 4> flags2{};      // ranging_cull_mask, material_count, echo_selection_mode, max_compact_echoes
    std::array<float, 4> quat_start{};     // x, y, z, w
    std::array<float, 4> quat_end{};       // x, y, z, w
    std::array<float, 4> env_params{};     // rain_rate_mmph, wetness, ambient_solar_irradiance, rain_extinction_inv_m
    std::array<float, 4> motion_params{};  // t_tlas_offset_s, retro_walk_scale_m, retro_bloom_max_angle_rad, reserved
    std::array<uint32_t, 4> flags3{};      // inst_vel_count, enable_bloom_halo, reserved, reserved
};
static_assert(sizeof(GpuLidarUbo) == 368, "GpuLidarUbo std140 size mismatch");

struct alignas(16) GpuLidarMaterial {
    std::array<float, 4> refl_retro_trans{};            // refl_905, refl_1550, retro, trans_905
    std::array<float, 4> trans1550_rough_half_flags{};  // trans_1550, roughness, retro_half_angle_rad, uintBitsToFloat(flags)
};
static_assert(sizeof(GpuLidarMaterial) == 32, "GpuLidarMaterial std430 size mismatch");

struct alignas(16) GpuLidarEcho {
    std::array<float, 4> pos_range{};                   // xyz, range_m
    std::array<float, 4> intensity_energy_time_ring{};  // intensity, rx_energy, rel_time_s, uintBitsToFloat(ring)
    std::array<uint32_t, 4> meta{};                     // valid_reason, (beam_idx<<4)|flags|echo_idx, instance_id, material_id
};
static_assert(sizeof(GpuLidarEcho) == 48, "GpuLidarEcho std430 size mismatch");

struct alignas(16) GpuRadarUbo {
    std::array<float, 16> t_world_sensor{};
    std::array<float, 16> t_sensor_world{};
    std::array<float, 4> sensor_vel_world{};  // xyz, frequency_hz
    std::array<float, 4> fov_range{};         // half_hfov, half_vfov, min_range, max_range
    std::array<float, 4> gain_params{};       // ref_tx_gain_db, default_rcs_dbm2, min_intensity_db, spec_thresh
    std::array<float, 4> noise_params{};      // range_std, az_std, vel_std, intensity_std_db
    std::array<float, 4> env_params{};        // rain_rate_mmph, fog_extinction_inv_m, wetness, sim_time_s
    std::array<uint32_t, 4> grid_flags{};     // az_bins, el_bins, realistic_mode, rng_seed
    std::array<uint32_t, 4> scene_flags{};    // cull_mask, material_count, instance_count, ego_instance_id
    std::array<float, 4> sim2real0{};         // thermal_noise_floor_db, cfar_snr_thresh_db, cfar_pfa, weibull_shape_k
    std::array<float, 4> sim2real1{};         // sidelobe_level_db, sidelobe_offset_rad, v_max_unambiguous_mps, el_noise_std_rad
    std::array<uint32_t, 4> sim2real_flags{}; // feature_bitmask, max_compact_hits, reserved, reserved
};
static_assert(sizeof(GpuRadarUbo) == 288, "GpuRadarUbo std140 size mismatch");

struct alignas(16) GpuRadarMaterial {
    std::array<float, 4> rcs_spec_atten_refl{};  // rcs_dbm2, specularity, attenuation_db, reflectance
};
static_assert(sizeof(GpuRadarMaterial) == 16, "GpuRadarMaterial std430 size mismatch");

struct alignas(16) GpuInstanceVelocity {
    std::array<float, 4> vel_world_xyz{};  // xyz = linear vel (m/s)
    std::array<float, 4> ang_vel_xyz{};    // xyz = angular vel (rad/s)
    std::array<float, 4> com_world_xyz{};  // xyz = world CoM/AABB center, w = has_explicit_com
};
static_assert(sizeof(GpuInstanceVelocity) == 48, "GpuInstanceVelocity std430 size mismatch");

struct alignas(16) GpuCompactBufferHeader {
    uint32_t valid_count = 0;
    uint32_t aux_count0 = 0;
    uint32_t aux_count1 = 0;
    uint32_t max_capacity = 0;
};
static_assert(sizeof(GpuCompactBufferHeader) == 16, "GpuCompactBufferHeader size mismatch");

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

// O(1) firing-table fingerprint: samples config metadata + up to 32 strided beams (exact full scan
// for small tables <= 64 beams, constant time for 262k+ beam production spinning LiDARs).
uint64_t FingerprintLidarFiringTable(const LidarConfig& cfg) {
    const auto& table = cfg.firing_table;
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(static_cast<uint64_t>(table.size()));
    mix(static_cast<uint64_t>(FloatBitsToUint(cfg.rotation_hz)));
    mix(static_cast<uint64_t>(FloatBitsToUint(cfg.horizontal_fov_deg)));
    for (char c : cfg.sensor_id) {
        mix(static_cast<uint64_t>(static_cast<unsigned char>(c)));
    }
    const size_t n = table.size();
    auto mix_beam = [&](size_t idx) {
        const LidarBeamSpec& b = table[idx];
        mix(static_cast<uint64_t>(b.ring_id));
        mix(static_cast<uint64_t>(FloatBitsToUint(b.azimuth_rad)));
        mix(static_cast<uint64_t>(FloatBitsToUint(b.elevation_rad)));
        mix(static_cast<uint64_t>(FloatBitsToUint(b.time_offset_s)));
    };
    if (n <= 64u) {
        for (size_t i = 0; i < n; ++i) {
            mix_beam(i);
        }
    } else {
        constexpr size_t kSamples = 32u;
        for (size_t s = 0; s < kSamples; ++s) {
            const size_t idx = (s * (n - 1u)) / (kSamples - 1u);
            mix_beam(idx);
        }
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

// Physical Marshall-Palmer / Rasshofer NIR optical extinction (1/m) for rain.
float ComputeLidarRainExtinctionInvM(float rain_rate_mmph) {
    if (rain_rate_mmph <= 0.0f) return 0.0f;
    return 0.0029f * std::pow(rain_rate_mmph, 0.63f);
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
            r905 = 0.85f; r1550 = 0.80f; retro = 6.0f; half_ang = 0.30f; rough = 0.25f;
            flags = kLidarMatFlagRetroreflective; break;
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
        case 22u:  // Photoreal retroreflective road sign / license plate
            r905 = 0.85f; r1550 = 0.80f; retro = 6.0f; half_ang = 0.30f; rough = 0.22f;
            flags = kLidarMatFlagRetroreflective; break;
        case 24u:  // Fresh dark bitumen asphalt repair patch
            r905 = 0.08f; r1550 = 0.07f; rough = 0.62f; break;
        case 25u:  // Tar-sealed road crack strip (glossy dark bitumen)
            r905 = 0.05f; r1550 = 0.04f; rough = 0.34f; break;
        case 26u:  // Cast-iron utility manhole cover
            r905 = 0.38f; r1550 = 0.42f; rough = 0.46f; break;
        case 27u:  // Curb-side steel storm drain grate
            r905 = 0.32f; r1550 = 0.36f; rough = 0.55f; break;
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
    float spec = 0.25f;
    float atten = 8.0f;
    float refl = 0.45f;

    switch (mat_id) {
        case BuiltinMaterialId::kAsphalt:
            // At 77 GHz (lambda = 3.9 mm), dry asphalt is electromagnetically smooth under Rayleigh
            // roughness criteria => specular even when dry (~0.42 dry, ~0.88 wet).
            rcs = -12.0f; refl = 0.40f; spec = 0.42f + 0.46f * wetness; atten = 7.5f - 4.0f * wetness; break;
        case BuiltinMaterialId::kConcrete:
            rcs = -6.0f; refl = 0.50f; spec = 0.38f + 0.42f * wetness; atten = 7.0f - 3.5f * wetness; break;
        case BuiltinMaterialId::kCarPaint:
            rcs = 10.0f; refl = 0.94f; spec = 0.88f; atten = 3.0f; break;
        case BuiltinMaterialId::kAutomotiveGlass:
            rcs = -4.0f; refl = 0.38f; spec = 0.48f; atten = 7.0f; break;
        case BuiltinMaterialId::kRetroreflectiveSign:
            rcs = 2.0f; refl = 0.92f; spec = 0.85f; atten = 3.5f; break;
        case BuiltinMaterialId::kPedestrianRubber:
            rcs = -5.0f; refl = 0.30f; spec = 0.14f; atten = 12.0f; break;
        case BuiltinMaterialId::kVegetation:
            rcs = -8.0f; refl = 0.25f; spec = 0.08f; atten = 14.0f; break;
        case BuiltinMaterialId::kRoadMarkingPaint:
            rcs = -13.0f; refl = 0.40f; spec = 0.42f + 0.45f * wetness; atten = 7.5f - 4.0f * wetness; break;
        case 18u:  // Metallic pole / guardrail
            rcs = 12.0f; refl = 0.96f; spec = 0.92f; atten = 2.5f; break;
        case 24u:  // Fresh dark bitumen asphalt repair patch
            rcs = -13.0f; refl = 0.38f; spec = 0.46f + 0.42f * wetness; atten = 7.2f - 3.8f * wetness; break;
        case 25u:  // Tar-sealed road crack strip
            rcs = -14.0f; refl = 0.40f; spec = 0.52f + 0.38f * wetness; atten = 6.8f - 3.3f * wetness; break;
        case 26u:  // Cast-iron utility manhole cover (metallic 0.78)
            rcs = 6.0f; refl = 0.90f; spec = 0.86f; atten = 3.0f; break;
        case 27u:  // Curb-side steel storm drain grate (slotted steel)
            rcs = 4.0f; refl = 0.84f; spec = 0.78f; atten = 4.0f; break;
        default:
            break;
    }

    m.rcs_spec_atten_refl = {rcs, std::clamp(spec, 0.0f, 0.98f), std::max(0.0f, atten), refl};
    return m;
}

GpuLidarMaterial DeriveLidarFromPbr(const MeshMaterialPbr& pbr) {
    const float r = std::clamp(pbr.base_color_factor[0], 0.0f, 1.0f);
    const float g = std::clamp(pbr.base_color_factor[1], 0.0f, 1.0f);
    const float b = std::clamp(pbr.base_color_factor[2], 0.0f, 1.0f);
    const float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    const float metallic = std::clamp(pbr.metallic_factor, 0.0f, 1.0f);
    const float rough = std::clamp(pbr.roughness_factor, 0.02f, 1.0f);
    const float trans_fac = std::clamp(pbr.transmission_factor, 0.0f, 1.0f);

    float r905 = 0.0f;
    float r1550 = 0.0f;
    float retro = 0.0f;
    float t905 = 0.0f;
    float t1550 = 0.0f;
    uint32_t flags = 0u;

    if (trans_fac > 0.15f) {
        r905 = 0.08f + 0.06f * luma;
        r1550 = 0.07f + 0.05f * luma;
        t905 = std::clamp(trans_fac * 0.85f, 0.10f, 0.92f);
        t1550 = std::clamp(trans_fac * 0.78f, 0.08f, 0.88f);
        flags = kLidarMatFlagTransparent | kLidarMatFlagThinGlass;
    } else if (pbr.alpha_mode == AlphaMode::kMask) {
        // Alpha-masked foliage / mesh fence: chlorophyll NIR bump if green-dominant, porous transmittance.
        const bool is_foliage = (g > r * 1.15f && g > b * 1.15f);
        r905 = is_foliage ? (0.45f + 0.20f * g) : (0.12f + 0.55f * luma);
        r1550 = is_foliage ? (0.22f + 0.10f * g) : (0.10f + 0.48f * luma);
        t905 = std::clamp(1.0f - pbr.alpha_cutoff * 0.75f, 0.15f, 0.70f);
        t1550 = t905 * 0.85f;
        flags = kLidarMatFlagTransparent | kLidarMatFlagAlphaMasked;
    } else if (metallic >= 0.4f) {
        // Conductive metals reflect strongly in NIR (905 & 1550 nm).
        r905 = std::clamp(0.45f + 0.45f * luma + 0.10f * metallic, 0.35f, 0.95f);
        r1550 = std::clamp(r905 * 1.03f, 0.35f, 0.96f);
    } else {
        // Dielectric surfaces: baseColor luminance + green chlorophyll NIR boost for vegetation.
        const bool is_green_veg = (g > r * 1.2f && g > b * 1.2f && rough > 0.5f);
        if (is_green_veg) {
            r905 = std::clamp(0.48f + 0.18f * g, 0.30f, 0.75f);
            r1550 = std::clamp(0.22f + 0.10f * g, 0.15f, 0.40f);
        } else {
            r905 = std::clamp(0.06f + 0.78f * luma, 0.04f, 0.88f);
            r1550 = std::clamp(r905 * 0.88f, 0.04f, 0.82f);
        }
    }

    GpuLidarMaterial out{};
    out.refl_retro_trans = {r905, r1550, retro, t905};
    out.trans1550_rough_half_flags = {t1550, rough, 0.25f, UintBitsToFloat(flags)};
    return out;
}

GpuRadarMaterial DeriveRadarFromPbr(const MeshMaterialPbr& pbr, float wetness) {
    const float metallic = std::clamp(pbr.metallic_factor, 0.0f, 1.0f);
    const float rough = std::clamp(pbr.roughness_factor, 0.02f, 1.0f);
    const float trans_fac = std::clamp(pbr.transmission_factor, 0.0f, 1.0f);

    float rcs = 0.0f;
    float spec = 0.30f;
    float atten = 8.0f;
    float refl = 0.45f;

    if (metallic >= 0.4f) {
        rcs = 4.0f + 8.0f * metallic;
        refl = std::clamp(0.75f + 0.21f * metallic, 0.70f, 0.98f);
        spec = std::clamp(0.65f + 0.30f * (1.0f - rough * 0.5f), 0.55f, 0.96f);
        atten = 2.5f + 1.5f * rough;
    } else if (trans_fac > 0.15f) {
        rcs = -4.0f;
        refl = 0.38f;
        spec = 0.50f;
        atten = 7.0f;
    } else if (pbr.alpha_mode == AlphaMode::kMask) {
        rcs = -8.0f;
        refl = 0.25f;
        spec = 0.10f;
        atten = 13.0f;
    } else {
        const float smoothness = 1.0f - rough;
        rcs = -12.0f + 14.0f * smoothness;
        refl = std::clamp(0.32f + 0.38f * smoothness, 0.25f, 0.75f);
        spec = std::clamp(0.28f + 0.45f * smoothness + 0.35f * wetness, 0.15f, 0.92f);
        atten = std::max(3.5f, 9.5f - 4.5f * spec);
    }

    GpuRadarMaterial out{};
    out.rcs_spec_atten_refl = {rcs, spec, atten, refl};
    return out;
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

    // Allocate reusable command buffers & fences once (zero per-scan alloc/destroy stalls).
    lidar_cmd_ = vk_->AllocateCommandBuffer();
    lidar_fence_ = vk_->CreateFence(false);
    radar_cmd_ = vk_->AllocateCommandBuffer();
    radar_fence_ = vk_->CreateFence(false);
    upload_cmd_ = vk_->AllocateCommandBuffer();
    upload_fence_ = vk_->CreateFence(false);
    if (lidar_cmd_ == VK_NULL_HANDLE || lidar_fence_ == VK_NULL_HANDLE ||
        radar_cmd_ == VK_NULL_HANDLE || radar_fence_ == VK_NULL_HANDLE ||
        upload_cmd_ == VK_NULL_HANDLE || upload_fence_ == VK_NULL_HANDLE) {
        if (err) *err = "Failed to allocate reusable command buffers / fences for ranging pipeline";
        Shutdown();
        return false;
    }

    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags dev_mem = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    if (!vk_->CreateBuffer(sizeof(GpuLidarUbo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, host_mem,
                           VramCategory::kOther, lidar_ubo_buf_, err) ||
        !vk_->CreateBuffer(sizeof(GpuRadarUbo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, host_mem,
                           VramCategory::kOther, radar_ubo_buf_, err) ||
        !vk_->CreateBuffer(sizeof(GpuLidarMaterial) * kMaxMaterialSlots,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           dev_mem, VramCategory::kOther, lidar_mat_buf_, err) ||
        !vk_->CreateBuffer(sizeof(GpuRadarMaterial) * kMaxMaterialSlots,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           dev_mem, VramCategory::kOther, radar_mat_buf_, err)) {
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

        vk_->DestroyFence(lidar_fence_);
        vk_->FreeCommandBuffer(lidar_cmd_);
        vk_->DestroyFence(radar_fence_);
        vk_->FreeCommandBuffer(radar_cmd_);
        vk_->DestroyFence(upload_fence_);
        vk_->FreeCommandBuffer(upload_cmd_);

        vk_->DestroyBuffer(upload_staging_buf_);

        vk_->DestroyBuffer(lidar_ubo_buf_);
        vk_->DestroyBuffer(lidar_mat_buf_);
        vk_->DestroyBuffer(lidar_beam_buf_);
        vk_->DestroyBuffer(lidar_vel_buf_);
        vk_->DestroyBuffer(lidar_echo_dev_buf_);
        vk_->DestroyBuffer(lidar_echo_readback_buf_);

        vk_->DestroyBuffer(radar_ubo_buf_);
        vk_->DestroyBuffer(radar_mat_buf_);
        vk_->DestroyBuffer(radar_vel_buf_);
        vk_->DestroyBuffer(radar_hit_dev_buf_);
        vk_->DestroyBuffer(radar_hit_readback_buf_);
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
    lidar_cmd_ = VK_NULL_HANDLE;
    lidar_fence_ = VK_NULL_HANDLE;
    radar_cmd_ = VK_NULL_HANDLE;
    radar_fence_ = VK_NULL_HANDLE;
    upload_cmd_ = VK_NULL_HANDLE;
    upload_fence_ = VK_NULL_HANDLE;

    vk_ = nullptr;
    initialized_ = false;
    lidar_desc_cache_valid_ = false;
    lidar_desc_cache_key_ = {};
    lidar_desc_update_count_ = 0;
    radar_desc_cache_valid_ = false;
    radar_desc_cache_key_ = {};
    radar_desc_update_count_ = 0;

    lidar_beam_cache_valid_ = false;
    lidar_beam_cache_ptr_ = nullptr;
    lidar_beam_cache_count_ = 0;
    lidar_beam_cache_fingerprint_ = 0;
    lidar_beam_upload_count_ = 0;
    lidar_echo_capacity_ = 0;
    radar_hit_capacity_ = 0;

    last_lidar_compact_count_ = 0;
    last_lidar_readback_bytes_ = 0;
    last_lidar_bloom_count_ = 0;
    last_lidar_rain_clutter_count_ = 0;
    last_radar_compact_count_ = 0;
    last_radar_readback_bytes_ = 0;

    dynamic_pbr_materials_.clear();
    instance_com_world_.clear();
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

    // lidar_rt.comp has 10 bindings: 0=TLAS, 1=UBO, 2..9=SSBOs (9 = InstanceVelocityBuffer).
    std::array<VkDescriptorSetLayoutBinding, 10> lidar_bindings{};
    lidar_bindings[0] = {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    lidar_bindings[1] = {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    for (uint32_t b = 2; b <= 9; ++b) {
        lidar_bindings[b] = {b, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }

    // radar_rt.comp has 9 bindings: 0=TLAS, 1=UBO, 2..8=SSBOs.
    std::array<VkDescriptorSetLayoutBinding, 9> radar_bindings{};
    radar_bindings[0] = {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    radar_bindings[1] = {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    for (uint32_t b = 2; b <= 8; ++b) {
        radar_bindings[b] = {b, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }

    VkDescriptorSetLayoutCreateInfo lidar_dsl_ci{};
    lidar_dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    lidar_dsl_ci.bindingCount = static_cast<uint32_t>(lidar_bindings.size());
    lidar_dsl_ci.pBindings = lidar_bindings.data();

    VkDescriptorSetLayoutCreateInfo radar_dsl_ci{};
    radar_dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    radar_dsl_ci.bindingCount = static_cast<uint32_t>(radar_bindings.size());
    radar_dsl_ci.pBindings = radar_bindings.data();

    if (vkCreateDescriptorSetLayout(dev, &lidar_dsl_ci, nullptr, &lidar_dsl_) != VK_SUCCESS ||
        vkCreateDescriptorSetLayout(dev, &radar_dsl_ci, nullptr, &radar_dsl_) != VK_SUCCESS) {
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
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 15},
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

bool GpuRangingSensorPipeline::EnsureStagingBuffer(VkDeviceSize bytes, std::string* err) {
    const VkDeviceSize req = std::max<VkDeviceSize>(bytes, 64);
    if (upload_staging_buf_.size >= req && upload_staging_buf_.IsValid()) {
        return true;
    }
    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    return vk_->CreateBuffer(req, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_mem,
                             VramCategory::kOther, upload_staging_buf_, err);
}

bool GpuRangingSensorPipeline::UploadToDeviceBuffer(const void* src_data,
                                                    VkDeviceSize bytes,
                                                    VulkanBuffer& dst_dev_buf,
                                                    VkDeviceSize dst_offset,
                                                    std::string* err) {
    if (bytes == 0) return true;
    if (!EnsureStagingBuffer(bytes, err)) {
        return false;
    }
    std::memcpy(upload_staging_buf_.mapped, src_data, static_cast<size_t>(bytes));

    if (!vk_->BeginCommandBuffer(upload_cmd_, true)) {
        if (err) *err = "Failed to begin staging upload command buffer";
        return false;
    }
    VkBufferCopy region{};
    region.srcOffset = 0;
    region.dstOffset = dst_offset;
    region.size = bytes;
    vkCmdCopyBuffer(upload_cmd_, upload_staging_buf_.buffer, dst_dev_buf.buffer, 1, &region);

    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(upload_cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &barrier, 0, nullptr, 0, nullptr);

    if (!vk_->SubmitAndWaitFence(upload_cmd_, upload_fence_)) {
        if (err) *err = "Failed submitting staging upload command buffer";
        return false;
    }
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
        // 1) Dynamic glTF PBR materials registered for mat_id >= 32 take direct PBR derivation.
        if (id >= kDynamicPbrMaterialBase) {
            auto dit = dynamic_pbr_materials_.find(id);
            if (dit != dynamic_pbr_materials_.end()) {
                lidar_mats[id] = DeriveLidarFromPbr(dit->second);
                radar_mats[id] = DeriveRadarFromPbr(dit->second, wetness);
                continue;
            }
        }

        // 2) Extended photoreal road-detail slots 24..27 (bitumen patch, tar crack, cast-iron manhole, steel grate).
        if (id_namespace == MaterialIdNamespace::kPhotorealSlot && id >= 24u && id <= 27u) {
            lidar_mats[id] = MakeFallbackLidarMaterial(id);
            radar_mats[id] = MakeFallbackRadarMaterial(id, wetness);
            continue;
        }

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
            bool is_retro = (retro >= 1.5f) ||
                            (phys_id == BuiltinMaterialId::kRetroreflectiveSign) ||
                            (id_namespace == MaterialIdNamespace::kPhotorealSlot && id == 22u);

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
                             (is_thin_glass ? kLidarMatFlagThinGlass : 0u) |
                             (is_retro ? kLidarMatFlagRetroreflective : 0u);
            lidar_mats[id].refl_retro_trans = {r905, r1550, retro, t905};
            lidar_mats[id].trans1550_rough_half_flags = {t1550, rough, half_ang, UintBitsToFloat(flags)};
        } else if (full_db != nullptr) {
            // If a custom material >= 32 only defines optical PBR in MaterialDatabase, derive LiDAR from it.
            auto opt_res = full_db->Resolve(handle, MaterialDomain::kOptical);
            if (opt_res.valid && opt_res.record != nullptr && opt_res.record->has_optical) {
                MeshMaterialPbr pbr{};
                pbr.base_color_factor = {opt_res.record->optical.base_color.x,
                                         opt_res.record->optical.base_color.y,
                                         opt_res.record->optical.base_color.z, 1.0f};
                pbr.metallic_factor = opt_res.record->optical.metallic;
                pbr.roughness_factor = opt_res.record->optical.roughness;
                pbr.transmission_factor = opt_res.record->optical.transmission;
                lidar_mats[id] = DeriveLidarFromPbr(pbr);
            }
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
            // Calibrate 77 GHz dielectric specularity using Rayleigh smoothness (dry asphalt/concrete
            // are electromagnetically smooth at lambda = 3.9 mm and must support ground-bounce multipath).
            float spec = std::clamp(refl * 0.72f, 0.08f, 0.90f);
            float atten = 5.5f + 7.5f * (1.0f - spec);

            bool is_metallic = false;
            bool is_road_surface = (phys_id == BuiltinMaterialId::kAsphalt ||
                                    phys_id == BuiltinMaterialId::kConcrete ||
                                    phys_id == BuiltinMaterialId::kRoadMarkingPaint);
            if (full_db != nullptr) {
                auto resolved = full_db->Resolve(handle, MaterialDomain::kRadar);
                if (resolved.valid && resolved.record != nullptr) {
                    if (resolved.record->radar.conductivity_s_per_m > 1.0e3f ||
                        (resolved.record->has_optical && resolved.record->optical.metallic > 0.4f)) {
                        is_metallic = true;
                    }
                    if (resolved.record->header.category == MaterialCategory::kRoad) {
                        is_road_surface = true;
                    }
                    // Rayleigh smoothness boost for smooth dielectrics at 77 GHz (lambda ~ 3.9 mm).
                    const float rough_m = std::max(0.0f, resolved.record->radar.surface_roughness_m);
                    if (rough_m < 0.004f && !is_metallic) {
                        const float rayleigh_s = std::exp(-std::pow(4.0f * kPiF * rough_m * 0.25f / 0.00389f, 2.0f));
                        spec = std::max(spec, std::clamp(0.35f + 0.35f * rayleigh_s, 0.30f, 0.72f));
                    }
                }
            }

            if (is_metallic || refl >= 0.75f) {
                spec = std::clamp(refl * 0.95f, 0.60f, 0.98f);
                atten = 3.0f;
            } else {
                if (is_road_surface) {
                    spec = std::max(spec, 0.42f);
                    atten = std::min(atten, 7.5f);
                }
                if (wetness > 0.05f) {
                    spec = std::clamp(spec + 0.46f * wetness, 0.0f, 0.94f);
                    atten = std::max(3.5f, atten - 4.0f * wetness);
                }
            }

            radar_mats[id].rcs_spec_atten_refl = {rcs, spec, atten, refl};
        } else if (full_db != nullptr) {
            auto opt_res = full_db->Resolve(handle, MaterialDomain::kOptical);
            if (opt_res.valid && opt_res.record != nullptr && opt_res.record->has_optical) {
                MeshMaterialPbr pbr{};
                pbr.base_color_factor = {opt_res.record->optical.base_color.x,
                                         opt_res.record->optical.base_color.y,
                                         opt_res.record->optical.base_color.z, 1.0f};
                pbr.metallic_factor = opt_res.record->optical.metallic;
                pbr.roughness_factor = opt_res.record->optical.roughness;
                pbr.transmission_factor = opt_res.record->optical.transmission;
                radar_mats[id] = DeriveRadarFromPbr(pbr, wetness);
            }
        }
    }

    if (!UploadToDeviceBuffer(lidar_mats.data(), lidar_mats.size() * sizeof(GpuLidarMaterial),
                              lidar_mat_buf_, 0, err) ||
        !UploadToDeviceBuffer(radar_mats.data(), radar_mats.size() * sizeof(GpuRadarMaterial),
                              radar_mat_buf_, 0, err)) {
        return false;
    }
    return true;
}

bool GpuRangingSensorPipeline::RegisterDynamicPbrMaterial(uint32_t mat_id,
                                                          const MeshMaterialPbr& pbr,
                                                          const DynamicSurfaceState& env_state,
                                                          std::string* err) {
    if (!initialized_) {
        if (err) *err = "GpuRangingSensorPipeline is not initialized";
        return false;
    }
    if (mat_id < kDynamicPbrMaterialBase || mat_id >= kMaxMaterialSlots) {
        if (err) *err = "Dynamic PBR mat_id out of range [32, kMaxMaterialSlots)";
        return false;
    }

    dynamic_pbr_materials_[mat_id] = pbr;
    const float wetness = std::clamp(env_state.wetness, 0.0f, 1.0f);
    const GpuLidarMaterial lm = DeriveLidarFromPbr(pbr);
    const GpuRadarMaterial rm = DeriveRadarFromPbr(pbr, wetness);

    if (!UploadToDeviceBuffer(&lm, sizeof(GpuLidarMaterial), lidar_mat_buf_,
                              static_cast<VkDeviceSize>(mat_id) * sizeof(GpuLidarMaterial), err) ||
        !UploadToDeviceBuffer(&rm, sizeof(GpuRadarMaterial), radar_mat_buf_,
                              static_cast<VkDeviceSize>(mat_id) * sizeof(GpuRadarMaterial), err)) {
        return false;
    }
    return true;
}

bool GpuRangingSensorPipeline::UploadDynamicPbrMaterials(uint32_t base_mat_id,
                                                         const std::vector<MeshMaterialPbr>& pbr_materials,
                                                         const DynamicSurfaceState& env_state,
                                                         std::string* err) {
    if (!initialized_) {
        if (err) *err = "GpuRangingSensorPipeline is not initialized";
        return false;
    }
    if (pbr_materials.empty()) return true;
    if (base_mat_id < kDynamicPbrMaterialBase ||
        base_mat_id + pbr_materials.size() > kMaxMaterialSlots) {
        if (err) *err = "Dynamic PBR material batch exceeds [32, kMaxMaterialSlots)";
        return false;
    }

    const float wetness = std::clamp(env_state.wetness, 0.0f, 1.0f);
    std::vector<GpuLidarMaterial> lm(pbr_materials.size());
    std::vector<GpuRadarMaterial> rm(pbr_materials.size());
    for (size_t i = 0; i < pbr_materials.size(); ++i) {
        const uint32_t slot = base_mat_id + static_cast<uint32_t>(i);
        dynamic_pbr_materials_[slot] = pbr_materials[i];
        lm[i] = DeriveLidarFromPbr(pbr_materials[i]);
        rm[i] = DeriveRadarFromPbr(pbr_materials[i], wetness);
    }

    if (!UploadToDeviceBuffer(lm.data(), lm.size() * sizeof(GpuLidarMaterial), lidar_mat_buf_,
                              static_cast<VkDeviceSize>(base_mat_id) * sizeof(GpuLidarMaterial), err) ||
        !UploadToDeviceBuffer(rm.data(), rm.size() * sizeof(GpuRadarMaterial), radar_mat_buf_,
                              static_cast<VkDeviceSize>(base_mat_id) * sizeof(GpuRadarMaterial), err)) {
        return false;
    }
    return true;
}

void GpuRangingSensorPipeline::SetRadarGridResolution(uint32_t az_bins, uint32_t el_bins) {
    radar_az_bins_ = std::max<uint32_t>(1u, az_bins);
    radar_el_bins_ = std::max<uint32_t>(1u, el_bins);
}

void GpuRangingSensorPipeline::SetRadarSpecularThreshold(float threshold) {
    radar_spec_threshold_ = std::clamp(threshold, 0.0f, 1.0f);
}

double GpuRangingSensorPipeline::ComputeRadarRaySolidAngleScale(const RadarConfig& cfg,
                                                                uint32_t az_bins,
                                                                uint32_t el_bins,
                                                                float elevation_rad) {
    const double d_az = (az_bins > 1u)
                            ? (static_cast<double>(cfg.horizontal_fov_rad) / static_cast<double>(az_bins - 1u))
                            : static_cast<double>(cfg.horizontal_fov_rad);
    const double d_el = (el_bins > 1u)
                            ? (static_cast<double>(cfg.vertical_fov_rad) / static_cast<double>(el_bins - 1u))
                            : static_cast<double>(cfg.vertical_fov_rad);
    const double cos_el = std::max(0.01, std::cos(static_cast<double>(elevation_rad)));
    const double ray_omega_sr = d_az * d_el * cos_el;
    return ray_omega_sr / kRadarRefSolidAngleSr;
}

// ============================================================================
// Buffer Sizing Helpers (DEVICE_LOCAL + Compact Host-Cached Readback)
// ============================================================================

bool GpuRangingSensorPipeline::EnsureLidarBuffers(uint32_t beam_count,
                                                  uint32_t max_echoes,
                                                  uint32_t inst_count,
                                                  uint32_t& out_compact_capacity,
                                                  std::string* err) {
    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags dev_mem = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    const VkDeviceSize beam_bytes =
        std::max<VkDeviceSize>(16, static_cast<VkDeviceSize>(beam_count) * 16);
    const VkDeviceSize vel_bytes = std::max<VkDeviceSize>(
        sizeof(GpuInstanceVelocity),
        static_cast<VkDeviceSize>(std::max<uint32_t>(1u, inst_count)) * sizeof(GpuInstanceVelocity));

    // Compact capacity allows up to max_echoes per beam + blooming halo / rain clutter headroom.
    const uint32_t req_cap = beam_count * (max_echoes + 1u) + 64u;
    const VkDeviceSize echo_bytes =
        sizeof(GpuCompactBufferHeader) + static_cast<VkDeviceSize>(req_cap) * sizeof(GpuLidarEcho);

    if (lidar_beam_buf_.size < beam_bytes) {
        if (!vk_->CreateBuffer(beam_bytes,
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               dev_mem, VramCategory::kOther, lidar_beam_buf_, err)) {
            return false;
        }
        lidar_beam_cache_valid_ = false;
        lidar_desc_cache_valid_ = false;
    }
    if (lidar_vel_buf_.size < vel_bytes) {
        if (!vk_->CreateBuffer(vel_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                               VramCategory::kOther, lidar_vel_buf_, err)) {
            return false;
        }
        lidar_desc_cache_valid_ = false;
    }
    if (lidar_echo_dev_buf_.size < echo_bytes) {
        if (!vk_->CreateBuffer(echo_bytes,
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               dev_mem, VramCategory::kOutputBuffers, lidar_echo_dev_buf_, err)) {
            return false;
        }
        lidar_echo_capacity_ = static_cast<uint32_t>(
            (lidar_echo_dev_buf_.size - sizeof(GpuCompactBufferHeader)) / sizeof(GpuLidarEcho));
        lidar_desc_cache_valid_ = false;
    }
    if (lidar_echo_readback_buf_.size < echo_bytes) {
        if (!vk_->CreateBuffer(echo_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               host_mem | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                               VramCategory::kOutputBuffers, lidar_echo_readback_buf_, err)) {
            return false;
        }
    }
    out_compact_capacity = lidar_echo_capacity_;
    return true;
}

bool GpuRangingSensorPipeline::EnsureRadarBuffers(uint32_t inst_count,
                                                  uint32_t az_bins,
                                                  uint32_t el_bins,
                                                  uint32_t& out_compact_capacity,
                                                  std::string* err) {
    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags dev_mem = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    const VkDeviceSize vel_bytes = std::max<VkDeviceSize>(
        sizeof(GpuInstanceVelocity),
        static_cast<VkDeviceSize>(std::max<uint32_t>(1u, inst_count)) * sizeof(GpuInstanceVelocity));

    // Up to 4 compacted hits per ray (direct + 2-bounce + 3-bounce + sidelobe/clutter) + headroom.
    const uint32_t req_cap = az_bins * el_bins * 4u + 64u;
    const VkDeviceSize hit_bytes =
        sizeof(GpuCompactBufferHeader) + static_cast<VkDeviceSize>(req_cap) * sizeof(GpuRadarHit);

    if (radar_vel_buf_.size < vel_bytes) {
        if (!vk_->CreateBuffer(vel_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                               VramCategory::kOther, radar_vel_buf_, err)) {
            return false;
        }
        radar_desc_cache_valid_ = false;
    }
    if (radar_hit_dev_buf_.size < hit_bytes) {
        if (!vk_->CreateBuffer(hit_bytes,
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               dev_mem, VramCategory::kOutputBuffers, radar_hit_dev_buf_, err)) {
            return false;
        }
        radar_hit_capacity_ = static_cast<uint32_t>(
            (radar_hit_dev_buf_.size - sizeof(GpuCompactBufferHeader)) / sizeof(GpuRadarHit));
        radar_desc_cache_valid_ = false;
    }
    if (radar_hit_readback_buf_.size < hit_bytes) {
        if (!vk_->CreateBuffer(hit_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               host_mem | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                               VramCategory::kOutputBuffers, radar_hit_readback_buf_, err)) {
            return false;
        }
    }
    out_compact_capacity = radar_hit_capacity_;
    return true;
}

// ============================================================================
// Unified GPU Ray-Traced LiDAR Dispatch & Compact Readback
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
    static const std::vector<Vec3f> kEmptyVels;
    return TraceLidarScan(scene, cfg, ego_start, ego_end, kEmptyVels, kEmptyVels,
                          env_state, header, seed, out_scan, out_gpu_ms, err);
}

bool GpuRangingSensorPipeline::TraceLidarScan(const GpuRangingSceneBindings& scene,
                                              const LidarConfig& cfg,
                                              const Transform3f& ego_start,
                                              const Transform3f& ego_end,
                                              const std::vector<Vec3f>& instance_velocities,
                                              const std::vector<Vec3f>& instance_angular_velocities,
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
    last_lidar_compact_count_ = 0;
    last_lidar_readback_bytes_ = 0;
    last_lidar_bloom_count_ = 0;
    last_lidar_rain_clutter_count_ = 0;

    const uint32_t beam_count = static_cast<uint32_t>(cfg.firing_table.size());
    if (beam_count == 0u) {
        if (out_gpu_ms) *out_gpu_ms = 0.0;
        return true;
    }

    const uint32_t max_echoes = std::clamp(cfg.max_echoes_per_beam, 1u, 3u);
    const uint32_t inst_count = std::max<uint32_t>(1u, scene.inst_count);
    uint32_t compact_capacity = 0u;
    if (!EnsureLidarBuffers(beam_count, max_echoes, inst_count, compact_capacity, err)) {
        return false;
    }

    const Transform3f t_s_start = ego_start * cfg.mount_t_vehicle_sensor;
    const Transform3f t_s_end = ego_end * cfg.mount_t_vehicle_sensor;
    // Align deskew reference frame with TLAS build timestamp (window_end) by default,
    // or scan-start when explicitly configured via SetLidarDeskewTarget().
    const Transform3f t_ref_inv = (lidar_deskew_target_ == LidarDeskewTarget::kWindowStart)
                                      ? t_s_start.Inverse()
                                      : t_s_end.Inverse();
    const Quatf q_start = t_s_start.rotation.Normalized();
    const Quatf q_end = t_s_end.rotation.Normalized();

    const float scan_period_s = ResolveLidarScanPeriodSeconds(cfg);
    const float rain_mmph = std::max(0.0f, env_state.rain_rate_mmph);
    const float rain_ext_inv_m = ComputeLidarRainExtinctionInvM(rain_mmph);

    // Upload per-instance velocities for dynamic NPC intra-scan motion distortion.
    const bool has_inst_vels = !instance_velocities.empty() || !instance_angular_velocities.empty();
    const uint32_t vel_count = has_inst_vels ? inst_count : 0u;
    if (has_inst_vels) {
        auto* vel_dst = static_cast<GpuInstanceVelocity*>(lidar_vel_buf_.mapped);
        for (uint32_t i = 0; i < inst_count; ++i) {
            Vec3f v = (i < instance_velocities.size()) ? instance_velocities[i] : Vec3f{};
            Vec3f w = (i < instance_angular_velocities.size()) ? instance_angular_velocities[i] : Vec3f{};
            vel_dst[i].vel_world_xyz = {v.x, v.y, v.z, 0.0f};
            vel_dst[i].ang_vel_xyz = {w.x, w.y, w.z, 0.0f};
            if (i < instance_com_world_.size()) {
                const Vec3f& c = instance_com_world_[i];
                vel_dst[i].com_world_xyz = {c.x, c.y, c.z, 1.0f};
            } else {
                vel_dst[i].com_world_xyz = {0.0f, 0.0f, 0.0f, 0.0f};
            }
        }
    }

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
        compact_capacity,
    };
    ubo.quat_start = {q_start.x, q_start.y, q_start.z, q_start.w};
    ubo.quat_end = {q_end.x, q_end.y, q_end.z, q_end.w};
    ubo.env_params = {
        rain_mmph,
        std::clamp(env_state.wetness, 0.0f, 1.0f),
        ambient_solar_irradiance_,
        rain_ext_inv_m,
    };
    ubo.motion_params = {
        scan_period_s,  // TLAS is built at window_end (t = scan_period_s)
        0.045f,         // Retroreflective saturation range-walk scale (m per log2 overdrive)
        0.05f,          // Max neighbor angular span for blooming crosstalk halo (~2.86 deg)
        0.0f,
    };
    ubo.flags3 = {
        vel_count,
        lidar_retro_bloom_enabled_ ? 1u : 0u,
        0u,
        0u,
    };
    std::memcpy(lidar_ubo_buf_.mapped, &ubo, sizeof(ubo));

    // O(1) cached firing-table upload to DEVICE_LOCAL lidar_beam_buf_.
    const void* beam_ptr = cfg.firing_table.data();
    const uint64_t beam_fp = FingerprintLidarFiringTable(cfg);
    if (!lidar_beam_cache_valid_ ||
        lidar_beam_cache_ptr_ != beam_ptr ||
        lidar_beam_cache_count_ != beam_count ||
        lidar_beam_cache_fingerprint_ != beam_fp) {
        std::vector<std::array<float, 4>> packed_beams(beam_count);
        for (uint32_t i = 0; i < beam_count; ++i) {
            const LidarBeamSpec& b = cfg.firing_table[i];
            packed_beams[i] = {
                b.azimuth_rad,
                b.elevation_rad,
                b.time_offset_s,
                UintBitsToFloat(static_cast<uint32_t>(b.ring_id)),
            };
        }
        if (!UploadToDeviceBuffer(packed_beams.data(),
                                  packed_beams.size() * sizeof(std::array<float, 4>),
                                  lidar_beam_buf_, 0, err)) {
            return false;
        }
        lidar_beam_cache_valid_ = true;
        lidar_beam_cache_ptr_ = beam_ptr;
        lidar_beam_cache_count_ = beam_count;
        lidar_beam_cache_fingerprint_ = beam_fp;
        ++lidar_beam_upload_count_;
    }

    // Update descriptor set ONLY when TLAS or buffer handles changed.
    LidarDescCacheKey dkey{
        scene.tlas,
        scene.verts,
        scene.indices,
        scene.tris,
        scene.insts,
        lidar_ubo_buf_.buffer,
        lidar_mat_buf_.buffer,
        lidar_beam_buf_.buffer,
        lidar_echo_dev_buf_.buffer,
        lidar_vel_buf_.buffer,
    };
    if (!lidar_desc_cache_valid_ || !(lidar_desc_cache_key_ == dkey)) {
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
        VkDescriptorBufferInfo bi_echo{lidar_echo_dev_buf_.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bi_vel{lidar_vel_buf_.buffer, 0, VK_WHOLE_SIZE};

        std::array<VkWriteDescriptorSet, 10> writes{};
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
        set_buf(9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bi_vel);
        vkUpdateDescriptorSets(vk_->Device(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);

        lidar_desc_cache_key_ = dkey;
        lidar_desc_cache_valid_ = true;
        ++lidar_desc_update_count_;
    }

    const bool use_ts = (vk_->TimestampQueryPool() != VK_NULL_HANDLE &&
                         vk_->TimestampQueryCapacity() >= 2);
    auto t0_cpu = std::chrono::steady_clock::now();

    // Phase 1: Zero 16-byte atomic counter header -> dispatch lidar_rt.comp -> copy ONLY 16B header!
    if (!vk_->BeginCommandBuffer(lidar_cmd_, true)) {
        if (err) *err = "Failed to begin GPU LiDAR command buffer";
        return false;
    }
    if (use_ts) {
        vkCmdResetQueryPool(lidar_cmd_, vk_->TimestampQueryPool(), 0, 2);
        vkCmdWriteTimestamp(lidar_cmd_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk_->TimestampQueryPool(), 0);
    }

    vkCmdFillBuffer(lidar_cmd_, lidar_echo_dev_buf_.buffer, 0, sizeof(GpuCompactBufferHeader), 0u);
    VkMemoryBarrier clear_barrier{};
    clear_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    clear_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    clear_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(lidar_cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &clear_barrier, 0, nullptr, 0, nullptr);

    vkCmdBindPipeline(lidar_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, lidar_pipe_);
    vkCmdBindDescriptorSets(lidar_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, lidar_pipe_layout_,
                            0, 1, &lidar_ds_, 0, nullptr);
    const uint32_t groups_x = (beam_count + 63u) / 64u;
    vkCmdDispatch(lidar_cmd_, groups_x, 1u, 1u);

    VkMemoryBarrier compute_to_xfer{};
    compute_to_xfer.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    compute_to_xfer.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    compute_to_xfer.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(lidar_cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &compute_to_xfer, 0, nullptr, 0, nullptr);

    VkBufferCopy hdr_copy{0, 0, sizeof(GpuCompactBufferHeader)};
    vkCmdCopyBuffer(lidar_cmd_, lidar_echo_dev_buf_.buffer, lidar_echo_readback_buf_.buffer,
                    1, &hdr_copy);

    VkMemoryBarrier xfer_to_host{};
    xfer_to_host.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    xfer_to_host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    xfer_to_host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(lidar_cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &xfer_to_host, 0, nullptr, 0, nullptr);

    if (use_ts) {
        vkCmdWriteTimestamp(lidar_cmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk_->TimestampQueryPool(), 1);
    }

    if (!vk_->SubmitAndWaitFence(lidar_cmd_, lidar_fence_)) {
        if (err) *err = "Failed executing GPU LiDAR ray-query compute command buffer";
        return false;
    }

    vk_->InvalidateBuffer(lidar_echo_readback_buf_);
    GpuCompactBufferHeader compact_hdr{};
    std::memcpy(&compact_hdr, lidar_echo_readback_buf_.mapped, sizeof(compact_hdr));

    const uint32_t valid_count = std::min(compact_hdr.valid_count, compact_capacity);
    last_lidar_compact_count_ = valid_count;
    last_lidar_bloom_count_ = compact_hdr.aux_count0;
    last_lidar_rain_clutter_count_ = compact_hdr.aux_count1;
    last_lidar_readback_bytes_ = sizeof(GpuCompactBufferHeader) +
                                 static_cast<VkDeviceSize>(valid_count) * sizeof(GpuLidarEcho);

    // Phase 2: Copy ONLY valid_count compacted echoes over PCIe (zero empty-slot transfer!).
    if (valid_count > 0u) {
        if (!vk_->BeginCommandBuffer(lidar_cmd_, true)) {
            if (err) *err = "Failed to begin GPU LiDAR compact readback command buffer";
            return false;
        }
        VkBufferCopy payload_copy{
            sizeof(GpuCompactBufferHeader),
            sizeof(GpuCompactBufferHeader),
            static_cast<VkDeviceSize>(valid_count) * sizeof(GpuLidarEcho),
        };
        vkCmdCopyBuffer(lidar_cmd_, lidar_echo_dev_buf_.buffer, lidar_echo_readback_buf_.buffer,
                        1, &payload_copy);
        vkCmdPipelineBarrier(lidar_cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &xfer_to_host, 0, nullptr, 0, nullptr);
        if (!vk_->SubmitAndWaitFence(lidar_cmd_, lidar_fence_)) {
            if (err) *err = "Failed executing GPU LiDAR compact readback transfer";
            return false;
        }
        vk_->InvalidateBuffer(lidar_echo_readback_buf_);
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

    if (valid_count == 0u) {
        return true;
    }

    const auto* echoes = reinterpret_cast<const GpuLidarEcho*>(
        static_cast<const uint8_t*>(lidar_echo_readback_buf_.mapped) +
        sizeof(GpuCompactBufferHeader));

    // Deterministic ordering by (beam_idx, echo_idx) across GPU atomic stream compaction.
    std::vector<uint32_t> order(valid_count);
    for (uint32_t i = 0; i < valid_count; ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        const uint32_t ka = echoes[a].meta[1];
        const uint32_t kb = echoes[b].meta[1];
        const uint32_t ba = ka >> 4u;
        const uint32_t bb = kb >> 4u;
        if (ba != bb) return ba < bb;
        const uint32_t ea = ka & 0x3u;
        const uint32_t eb = kb & 0x3u;
        if (ea != eb) return ea < eb;
        return echoes[a].pos_range[3] < echoes[b].pos_range[3];
    });

    out_scan.points.reserve(valid_count);
    for (uint32_t idx : order) {
        const GpuLidarEcho& ge = echoes[idx];
        LidarPoint pt;
        pt.position_sensor = {ge.pos_range[0], ge.pos_range[1], ge.pos_range[2]};
        pt.range_m = ge.pos_range[3];
        pt.intensity = ge.intensity_energy_time_ring[0];
        pt.rx_energy = ge.intensity_energy_time_ring[1];
        pt.saturated = (pt.rx_energy >= cfg.saturation_energy);
        pt.relative_time_s = ge.intensity_energy_time_ring[2];
        pt.ring_id = static_cast<uint16_t>(FloatBitsToUint(ge.intensity_energy_time_ring[3]));
        pt.echo_index = static_cast<uint8_t>(ge.meta[1] & 0x3u);
        pt.hit_entity = (ge.meta[2] != 0u) ? EntityId{ge.meta[2], 1u} : EntityId{};
        pt.material = (ge.meta[3] != 0u) ? MaterialHandle{ge.meta[3], 1u} : MaterialHandle{};
        out_scan.points.push_back(pt);
    }

    return true;
}

// ============================================================================
// GPU SBR 3-Bounce Multipath Radar Dispatch, Compact Readback & Clustering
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
    last_radar_compact_count_ = 0;
    last_radar_readback_bytes_ = 0;

    const uint32_t az_bins = radar_az_bins_;
    const uint32_t el_bins = radar_el_bins_;
    const uint32_t inst_count = std::max<uint32_t>(1u, scene.inst_count);
    uint32_t compact_capacity = 0u;
    if (!EnsureRadarBuffers(inst_count, az_bins, el_bins, compact_capacity, err)) {
        return false;
    }

    const Transform3f t_w_s = ego_actor.pose * cfg.mount_t_vehicle_sensor;
    const Transform3f t_s_w = t_w_s.Inverse();
    const Vec3f lever_world = ego_actor.pose.TransformDirection(cfg.mount_t_vehicle_sensor.translation);
    const Vec3f sensor_vel_world = ego_actor.velocity + ego_actor.angular_velocity.Cross(lever_world);

    uint32_t feat_mask = 0u;
    if (radar_sim2real_.enable_three_bounce_multipath) feat_mask |= kRadarFeatThreeBounce;
    if (radar_sim2real_.enable_rcs_speckle) feat_mask |= kRadarFeatRcsSpeckle;
    if (radar_sim2real_.enable_cfar_gating) feat_mask |= kRadarFeatCfarGating;
    if (radar_sim2real_.enable_mimo_sidelobes) feat_mask |= kRadarFeatMimoSidelobes;
    if (radar_sim2real_.enable_rain_clutter) feat_mask |= kRadarFeatRainClutter;
    if (radar_sim2real_.enable_doppler_wrapping) feat_mask |= kRadarFeatDopplerWrap;
    if (radar_sim2real_.enable_micro_doppler) feat_mask |= kRadarFeatMicroDoppler;

    const float sim_time_s = static_cast<float>(header.sample_time_end.ToSecondsDouble());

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
        sim_time_s,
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
    ubo.sim2real0 = {
        radar_sim2real_.thermal_noise_floor_db,
        radar_sim2real_.cfar_snr_threshold_db,
        std::clamp(radar_sim2real_.cfar_pfa, 0.0f, 0.25f),
        std::max(0.35f, radar_sim2real_.weibull_shape_k),
    };
    ubo.sim2real1 = {
        radar_sim2real_.sidelobe_level_db,
        std::max(0.0f, radar_sim2real_.sidelobe_offset_rad),
        std::max(0.0f, radar_sim2real_.v_max_unambiguous_mps),
        std::max(0.0f, radar_sim2real_.elevation_noise_stddev_rad),
    };
    ubo.sim2real_flags = {
        feat_mask,
        compact_capacity,
        0u,
        0u,
    };
    std::memcpy(radar_ubo_buf_.mapped, &ubo, sizeof(ubo));

    // Upload per-instance world linear & angular velocities + optional explicit CoM.
    auto* vel_dst = static_cast<GpuInstanceVelocity*>(radar_vel_buf_.mapped);
    for (uint32_t i = 0; i < inst_count; ++i) {
        Vec3f v = (i < instance_velocities.size()) ? instance_velocities[i] : Vec3f{};
        Vec3f w = (i < instance_angular_velocities.size()) ? instance_angular_velocities[i] : Vec3f{};
        vel_dst[i].vel_world_xyz = {v.x, v.y, v.z, 0.0f};
        vel_dst[i].ang_vel_xyz = {w.x, w.y, w.z, 0.0f};
        if (i < instance_com_world_.size()) {
            const Vec3f& c = instance_com_world_[i];
            vel_dst[i].com_world_xyz = {c.x, c.y, c.z, 1.0f};
        } else {
            vel_dst[i].com_world_xyz = {0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    // Update descriptor set ONLY when TLAS or buffer handles changed.
    RadarDescCacheKey dkey{
        scene.tlas,
        scene.verts,
        scene.indices,
        scene.tris,
        scene.insts,
        radar_ubo_buf_.buffer,
        radar_mat_buf_.buffer,
        radar_vel_buf_.buffer,
        radar_hit_dev_buf_.buffer,
    };
    if (!radar_desc_cache_valid_ || !(radar_desc_cache_key_ == dkey)) {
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
        VkDescriptorBufferInfo bi_hit{radar_hit_dev_buf_.buffer, 0, VK_WHOLE_SIZE};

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

        radar_desc_cache_key_ = dkey;
        radar_desc_cache_valid_ = true;
        ++radar_desc_update_count_;
    }

    const bool use_ts = (vk_->TimestampQueryPool() != VK_NULL_HANDLE &&
                         vk_->TimestampQueryCapacity() >= 2);
    auto t0_cpu = std::chrono::steady_clock::now();

    // Phase 1: Zero 16-byte header -> dispatch radar_rt.comp -> copy ONLY 16B header.
    if (!vk_->BeginCommandBuffer(radar_cmd_, true)) {
        if (err) *err = "Failed to begin GPU Radar command buffer";
        return false;
    }
    if (use_ts) {
        vkCmdResetQueryPool(radar_cmd_, vk_->TimestampQueryPool(), 0, 2);
        vkCmdWriteTimestamp(radar_cmd_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk_->TimestampQueryPool(), 0);
    }

    vkCmdFillBuffer(radar_cmd_, radar_hit_dev_buf_.buffer, 0, sizeof(GpuCompactBufferHeader), 0u);
    VkMemoryBarrier clear_barrier{};
    clear_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    clear_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    clear_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(radar_cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &clear_barrier, 0, nullptr, 0, nullptr);

    vkCmdBindPipeline(radar_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, radar_pipe_);
    vkCmdBindDescriptorSets(radar_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, radar_pipe_layout_,
                            0, 1, &radar_ds_, 0, nullptr);
    vkCmdDispatch(radar_cmd_, (az_bins + 7u) / 8u, (el_bins + 7u) / 8u, 1u);

    VkMemoryBarrier compute_to_xfer{};
    compute_to_xfer.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    compute_to_xfer.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    compute_to_xfer.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(radar_cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &compute_to_xfer, 0, nullptr, 0, nullptr);

    VkBufferCopy hdr_copy{0, 0, sizeof(GpuCompactBufferHeader)};
    vkCmdCopyBuffer(radar_cmd_, radar_hit_dev_buf_.buffer, radar_hit_readback_buf_.buffer,
                    1, &hdr_copy);

    VkMemoryBarrier xfer_to_host{};
    xfer_to_host.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    xfer_to_host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    xfer_to_host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(radar_cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &xfer_to_host, 0, nullptr, 0, nullptr);

    if (use_ts) {
        vkCmdWriteTimestamp(radar_cmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk_->TimestampQueryPool(), 1);
    }

    if (!vk_->SubmitAndWaitFence(radar_cmd_, radar_fence_)) {
        if (err) *err = "Failed executing GPU Radar SBR ray-query compute command buffer";
        return false;
    }

    vk_->InvalidateBuffer(radar_hit_readback_buf_);
    GpuCompactBufferHeader compact_hdr{};
    std::memcpy(&compact_hdr, radar_hit_readback_buf_.mapped, sizeof(compact_hdr));

    const uint32_t valid_count = std::min(compact_hdr.valid_count, compact_capacity);
    last_radar_compact_count_ = valid_count;
    last_radar_readback_bytes_ = sizeof(GpuCompactBufferHeader) +
                                 static_cast<VkDeviceSize>(valid_count) * sizeof(GpuRadarHit);

    // Phase 2: Copy ONLY valid_count compacted radar hits over PCIe.
    if (valid_count > 0u) {
        if (!vk_->BeginCommandBuffer(radar_cmd_, true)) {
            if (err) *err = "Failed to begin GPU Radar compact readback command buffer";
            return false;
        }
        VkBufferCopy payload_copy{
            sizeof(GpuCompactBufferHeader),
            sizeof(GpuCompactBufferHeader),
            static_cast<VkDeviceSize>(valid_count) * sizeof(GpuRadarHit),
        };
        vkCmdCopyBuffer(radar_cmd_, radar_hit_dev_buf_.buffer, radar_hit_readback_buf_.buffer,
                        1, &payload_copy);
        vkCmdPipelineBarrier(radar_cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &xfer_to_host, 0, nullptr, 0, nullptr);
        if (!vk_->SubmitAndWaitFence(radar_cmd_, radar_fence_)) {
            if (err) *err = "Failed executing GPU Radar compact readback transfer";
            return false;
        }
        vk_->InvalidateBuffer(radar_hit_readback_buf_);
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

    if (valid_count == 0u) {
        return true;
    }

    const auto* hits = reinterpret_cast<const GpuRadarHit*>(
        static_cast<const uint8_t*>(radar_hit_readback_buf_.mapped) +
        sizeof(GpuCompactBufferHeader));

    last_raw_radar_hits_.assign(hits, hits + valid_count);

    // Peak-seeded deterministic clustering order (highest power first, deterministic tie-breakers
    // independent of GPU atomic insertion order).
    std::vector<size_t> hit_order(last_raw_radar_hits_.size());
    for (size_t i = 0; i < hit_order.size(); ++i) {
        hit_order[i] = i;
    }
    std::sort(hit_order.begin(), hit_order.end(), [&](size_t a, size_t b) {
        const auto& ha = last_raw_radar_hits_[a];
        const auto& hb = last_raw_radar_hits_[b];
        if (ha.intensity_d1_d2_rcs[0] != hb.intensity_d1_d2_rcs[0]) {
            return ha.intensity_d1_d2_rcs[0] > hb.intensity_d1_d2_rcs[0];
        }
        if (ha.range_az_el_vel[0] != hb.range_az_el_vel[0]) {
            return ha.range_az_el_vel[0] < hb.range_az_el_vel[0];
        }
        if (ha.range_az_el_vel[1] != hb.range_az_el_vel[1]) {
            return ha.range_az_el_vel[1] < hb.range_az_el_vel[1];
        }
        if (ha.range_az_el_vel[2] != hb.range_az_el_vel[2]) {
            return ha.range_az_el_vel[2] < hb.range_az_el_vel[2];
        }
        return ha.meta[1] < hb.meta[1];
    });

    // Derive physical resolution clustering gates dynamically from RadarConfig specs (with
    // optional explicit overrides in GpuRadarSim2RealConfig) so adjacent-lane vehicles at 30 m
    // (~6.6 deg apart) do NOT merge erroneously.
    const float ray_az_step = (az_bins > 1u)
                                  ? (cfg.horizontal_fov_rad / static_cast<float>(az_bins - 1u))
                                  : cfg.horizontal_fov_rad;
    const float ray_el_step = (el_bins > 1u)
                                  ? (cfg.vertical_fov_rad / static_cast<float>(el_bins - 1u))
                                  : cfg.vertical_fov_rad;

    const float range_gate_m = (radar_sim2real_.range_resolution_m > 0.0f)
                                   ? radar_sim2real_.range_resolution_m
                                   : std::clamp(cfg.range_noise_stddev_m * 8.0f, 0.4f, 1.5f);
    const float az_gate_rad = (radar_sim2real_.azimuth_resolution_rad > 0.0f)
                                  ? radar_sim2real_.azimuth_resolution_rad
                                  : std::clamp(std::max(cfg.azimuth_noise_stddev_rad * 12.0f,
                                                        ray_az_step * 2.5f),
                                               0.030f, 0.14f);
    const float el_gate_rad = (radar_sim2real_.elevation_resolution_rad > 0.0f)
                                  ? radar_sim2real_.elevation_resolution_rad
                                  : std::clamp(std::max(radar_sim2real_.elevation_noise_stddev_rad * 4.0f,
                                                        ray_el_step * 2.5f),
                                               0.035f, 0.15f);
    const float doppler_gate_mps = (radar_sim2real_.doppler_resolution_mps > 0.0f)
                                       ? radar_sim2real_.doppler_resolution_mps
                                       : std::clamp(cfg.radial_vel_noise_stddev_mps * 10.0f, 0.25f, 1.5f);

    struct ClusterAccum {
        bool dominant_is_multipath = false;
        uint32_t dominant_bounce_count = 1;
        uint32_t dominant_target_id = 0;
        uint32_t dominant_reflector_id = 0;
        uint32_t hit_count = 0;
        double norm_weight_sum = 0.0;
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
        const uint32_t bounce_flag = h.meta[1];
        const bool is_mp = (bounce_flag == 1u || bounce_flag == 2u);
        const uint32_t bounce_cnt = (bounce_flag == 2u) ? 3u : ((bounce_flag == 1u) ? 2u : 1u);
        const uint32_t target_id = h.meta[2];
        const uint32_t refl_id = h.meta[3];
        const float r = h.range_az_el_vel[0];
        const float az = h.range_az_el_vel[1];
        const float el = h.range_az_el_vel[2];
        const float vel = h.range_az_el_vel[3];
        const float idb = h.intensity_d1_d2_rcs[0];
        const float d1 = h.intensity_d1_d2_rcs[1];
        const float d2 = h.intensity_d1_d2_rcs[2];

        // Normalize linear power by solid-angle ray density so reported dB power is invariant
        // when doubling az_bins / el_bins (eliminates +3 dB per 2x grid-density inflation).
        const double w_raw = std::pow(10.0, static_cast<double>(std::clamp(idb, -200.0f, 200.0f)) / 10.0);
        const double omega_scale = ComputeRadarRaySolidAngleScale(cfg, az_bins, el_bins, el);
        const double w = w_raw * omega_scale;

        const double cos_az = std::cos(static_cast<double>(az));
        const double sin_az = std::sin(static_cast<double>(az));

        size_t best_cluster = clusters.size();
        float best_norm_dist_sq = std::numeric_limits<float>::infinity();
        for (size_t ci = 0; ci < clusters.size(); ++ci) {
            const ClusterAccum& c = clusters[ci];
            const float c_r = static_cast<float>(c.range_sum / c.norm_weight_sum);
            const float c_az = static_cast<float>(std::atan2(c.az_sin_sum, c.az_cos_sum));
            const float c_el = static_cast<float>(c.el_sum / c.norm_weight_sum);
            const float c_vel = static_cast<float>(c.vel_sum / c.norm_weight_sum);

            const float dr = std::abs(c_r - r);
            const float daz = std::abs(std::remainder(az - c_az, 2.0f * kPiF));
            const float del = std::abs(c_el - el);
            const float dvel = std::abs(c_vel - vel);
            if (dr <= range_gate_m && daz <= az_gate_rad &&
                del <= el_gate_rad && dvel <= doppler_gate_mps) {
                const float nr = dr / range_gate_m;
                const float naz = daz / az_gate_rad;
                const float nel = del / el_gate_rad;
                const float nvel = dvel / doppler_gate_mps;
                const float d2_norm = nr * nr + naz * naz + nel * nel + nvel * nvel;
                if (d2_norm < best_norm_dist_sq) {
                    best_norm_dist_sq = d2_norm;
                    best_cluster = ci;
                }
            }
        }

        if (best_cluster < clusters.size()) {
            ClusterAccum& c = clusters[best_cluster];
            c.norm_weight_sum += w;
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
                c.dominant_bounce_count = bounce_cnt;
                c.dominant_target_id = target_id;
                c.dominant_reflector_id = refl_id;
            }
            c.hit_count++;
        } else {
            ClusterAccum c;
            c.dominant_is_multipath = is_mp;
            c.dominant_bounce_count = bounce_cnt;
            c.dominant_target_id = target_id;
            c.dominant_reflector_id = refl_id;
            c.hit_count = 1;
            c.norm_weight_sum = w;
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
        double ra = a.range_sum / a.norm_weight_sum;
        double rb = b.range_sum / b.norm_weight_sum;
        if (std::abs(ra - rb) > 1e-4) return ra < rb;
        double aza = std::atan2(a.az_sin_sum, a.az_cos_sum);
        double azb = std::atan2(b.az_sin_sum, b.az_cos_sum);
        if (std::abs(aza - azb) > 1e-4) return aza < azb;
        return (a.el_sum / a.norm_weight_sum) < (b.el_sum / b.norm_weight_sum);
    });

    out_frame.detections.reserve(clusters.size());
    last_radar_clusters_.reserve(clusters.size());

    for (const ClusterAccum& c : clusters) {
        // Solid-angle-normalized incoherent power integral over the resolution cell.
        const float incoherent_power_db =
            static_cast<float>(10.0 * std::log10(std::max(c.norm_weight_sum, 1e-20)));

        RadarDetection det;
        det.range_m = static_cast<float>(c.range_sum / c.norm_weight_sum);
        det.azimuth_rad = static_cast<float>(std::atan2(c.az_sin_sum, c.az_cos_sum));
        det.elevation_rad = static_cast<float>(c.el_sum / c.norm_weight_sum);
        det.radial_velocity_mps = static_cast<float>(c.vel_sum / c.norm_weight_sum);
        det.intensity_db = incoherent_power_db;
        det.entity = (c.dominant_target_id != 0u) ? EntityId{c.dominant_target_id, 1u} : EntityId{};
        out_frame.detections.push_back(det);

        GpuRadarClusterMeta meta;
        meta.is_multipath = c.dominant_is_multipath;
        meta.hit_count = c.hit_count;
        meta.target_instance_id = c.dominant_target_id;
        meta.reflector_instance_id = c.dominant_reflector_id;
        meta.bounce1_range_m = static_cast<float>(c.d1_sum / c.norm_weight_sum);
        meta.bounce2_range_m = static_cast<float>(c.d2_sum / c.norm_weight_sum);
        meta.peak_intensity_db = c.peak_intensity_db;
        meta.bounce_count = c.dominant_bounce_count;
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
        bool has_alpha_mask = false;
        for (const auto& pm : mesh.materials) {
            if (pm.alpha_mode == AlphaMode::kMask) {
                has_alpha_mask = true;
                break;
            }
        }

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
        // Preserve opaque fast-path on solid meshes; allow candidate alpha-testing on alpha-masked meshes.
        as_geom.flags = has_alpha_mask ? 0u : static_cast<VkGeometryFlagsKHR>(VK_GEOMETRY_OPAQUE_BIT_KHR);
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
    as_geom.flags = 0u;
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
