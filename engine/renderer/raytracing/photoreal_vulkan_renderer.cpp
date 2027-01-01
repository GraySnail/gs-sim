#include "engine/renderer/raytracing/photoreal_vulkan_renderer.hpp"
#include "engine/assets/bc_codec.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <sstream>
#include <thread>
#include <unordered_set>

#include <unistd.h>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include <stb/stb_image.h>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace gs {

namespace {

struct alignas(16) GpuDdgiParamsUbo {
    std::array<std::array<float, 4>, 3> tier_origin_radius{};
    std::array<std::array<float, 4>, 3> tier_spacing_pad{};
    std::array<float, 4> sun_dir_intensity{};
    std::array<float, 4> sun_color_emissive{};
    std::array<float, 4> hdri_params{};
    std::array<uint32_t, 4> config{};
    std::array<std::array<int32_t, 4>, 3> tier_scroll{};
    std::array<std::array<int32_t, 4>, 3> tier_scroll_delta{};
    std::array<uint32_t, 4> extra_config{};  // x = dyn_mat_count, y = analytic_light_count
};
static_assert(sizeof(GpuDdgiParamsUbo) == 272, "GpuDdgiParamsUbo std140 size mismatch");

struct alignas(16) GpuPhotorealCameraUbo {
    std::array<float, 16> cam_to_world{};
    std::array<float, 4> intrinsics{};
    std::array<float, 4> distortion_k{};
    std::array<float, 4> sun_dir_intensity{};
    std::array<float, 4> sun_color_radius{};
    std::array<float, 4> env_params{};
    std::array<float, 4> haze_color_emissive{};
    std::array<uint32_t, 4> dims_spp{};
    std::array<uint32_t, 4> cam_flags{};
    std::array<float, 4> clip_planes{};
    std::array<std::array<float, 4>, 3> ddgi_tier_origin{};
    std::array<std::array<float, 4>, 3> ddgi_tier_spacing{};
    std::array<float, 16> prev_world_to_cam{};
    std::array<float, 4> cam_quat_start{};
    std::array<float, 4> cam_quat_end{};
    std::array<float, 4> cam_pos_start_rs{};
    std::array<float, 4> cam_pos_end_mb{};
    std::array<float, 4> sharc_ego_params{};
    std::array<uint32_t, 4> extra_flags{};
    std::array<float, 4> fisheye_intrinsics{};
    std::array<float, 4> fisheye_k1_k4{};
    std::array<float, 4> fisheye_k0_center_scale{};
    std::array<float, 4> fisheye_crop_fov{};
    std::array<uint32_t, 4> tex_format_flags{};
    std::array<std::array<int32_t, 4>, 3> ddgi_tier_scroll{};
    std::array<float, 4> prev_cam_quat_start{};
    std::array<float, 4> prev_cam_quat_end{};
    std::array<float, 4> prev_cam_pos_start_rs{};
    std::array<float, 4> prev_cam_pos_end_flags{};
    std::array<float, 4> shutter_time_params{};
    std::array<uint32_t, 4> light_motion_counts{};
};
static_assert(sizeof(GpuPhotorealCameraUbo) == 688, "GpuPhotorealCameraUbo std140 size mismatch");

struct alignas(16) GpuInstanceDesc {
    std::array<float, 16> model_mat{};
    std::array<float, 16> normal_mat{};
    std::array<uint32_t, 4> offsets_ids{};
    std::array<uint32_t, 4> mat_info{};
    std::array<float, 4> paint_tint_rgba{};
};
static_assert(sizeof(GpuInstanceDesc) == 176, "GpuInstanceDesc std430 size mismatch");

struct alignas(16) GpuAnalyticLight {
    std::array<float, 4> pos_range{};
    std::array<float, 4> dir_type{};
    std::array<float, 4> color_intensity{};
    std::array<float, 4> cone_radius{};
};
static_assert(sizeof(GpuAnalyticLight) == 64, "GpuAnalyticLight std430 size mismatch");

struct alignas(16) GpuInstanceMotion {
    std::array<float, 4> lin_vel_has{};
    std::array<float, 4> ang_vel_inst{};
    std::array<float, 4> aabb_min_pad{};
    std::array<float, 4> aabb_max_pad{};
};
static_assert(sizeof(GpuInstanceMotion) == 64, "GpuInstanceMotion std430 size mismatch");

struct alignas(16) GpuAeStats {
    uint32_t log_lum_fixed = 0;
    uint32_t valid_wg_cnt = 0;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
};
static_assert(sizeof(GpuAeStats) == 16, "GpuAeStats std430 size mismatch");

struct alignas(16) GpuIspSim2RealUbo {
    std::array<float, 4> wb_gains_enable{1.0f, 1.0f, 1.0f, 0.0f};
    std::array<float, 4> ccm_row0{1.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> ccm_row1{0.0f, 1.0f, 0.0f, 0.0f};
    std::array<float, 4> ccm_row2{0.0f, 0.0f, 1.0f, 0.0f};
    std::array<float, 4> lens_fx{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<uint32_t, 4> ae_flags{0u, 0u, 0u, 0u};
};
static_assert(sizeof(GpuIspSim2RealUbo) == 96, "GpuIspSim2RealUbo std140 size mismatch");

struct alignas(16) GpuDenoisePush {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mode = 0;
    int32_t step_size = 1;
    float exposure = 1.0f;
    float bloom_threshold = 1.6f;
    float bloom_strength = 0.18f;
    float vignette_strength = 0.12f;
    uint32_t use_svgf_variance = 0;
    uint32_t remodulate_out = 0;
    uint32_t out_format = 0;   // 0=RGBA32, 1=RGB24, 2=NV12, 3=YUV420
    uint32_t color_flags = 3;  // bit0: BT.709(1)/BT.601(0), bit1: Full(1)/Limited(0)
};
static_assert(sizeof(GpuDenoisePush) == 48, "GpuDenoisePush size mismatch");

struct alignas(16) GpuSharcAccumCell {
    uint32_t key_lo = 0;
    uint32_t key_hi = 0;
    uint32_t r_q = 0;
    uint32_t g_q = 0;
    uint32_t b_q = 0;
    uint32_t sample_cnt = 0;
    uint32_t age = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(GpuSharcAccumCell) == 32, "GpuSharcAccumCell std430 size mismatch");

struct alignas(16) GpuSharcResolvedCell {
    uint32_t key_lo = 0;
    uint32_t key_hi = 0;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
    std::array<float, 4> radiance_conf{};
};
static_assert(sizeof(GpuSharcResolvedCell) == 32, "GpuSharcResolvedCell std430 size mismatch");

struct alignas(16) GpuSharcStats {
    uint32_t primary_rays = 0;
    uint32_t sharc_hits = 0;
    uint32_t sharc_misses = 0;
    uint32_t reserved = 0;
};
static_assert(sizeof(GpuSharcStats) == 16, "GpuSharcStats std430 size mismatch");

struct alignas(16) GpuSharcResolvePush {
    uint32_t capacity = PhotorealVulkanRenderer::kSharcCapacity;
    uint32_t mode = 0;
    uint32_t max_age = 16;
    float decay_factor = 0.85f;
    float min_samples = 2.0f;
    uint32_t max_accum_cnt = 512;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
};
static_assert(sizeof(GpuSharcResolvePush) == 32, "GpuSharcResolvePush size mismatch");

struct alignas(16) GpuSvgfPush {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t has_prev_history = 0;
    uint32_t reset_history = 0;
    float alpha_min = 0.12f;
    float moments_alpha_min = 0.20f;
    float max_rel_depth = 0.05f;
    float min_normal_dot = 0.90f;
};
static_assert(sizeof(GpuSvgfPush) == 32, "GpuSvgfPush size mismatch");

float UintToFloatBits(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

GpuAnalyticLight PackAnalyticLight(const PhotorealAnalyticLight& l) {
    GpuAnalyticLight g{};
    Vec3f dir = (l.direction.LengthSq() > 1e-8f) ? l.direction.Normalized() : Vec3f{1.0f, 0.0f, 0.0f};
    g.pos_range = {l.position.x, l.position.y, l.position.z, std::max(l.range_m, 0.2f)};
    g.dir_type = {dir.x, dir.y, dir.z, UintToFloatBits(static_cast<uint32_t>(l.type))};
    g.color_intensity = {l.color.x, l.color.y, l.color.z, std::max(l.intensity, 0.0f)};
    float inner_cos = std::cos(std::clamp(l.inner_cone_rad, 0.01f, kPiF - 0.02f));
    float outer_cos = std::cos(std::clamp(l.outer_cone_rad, 0.02f, kPiF - 0.01f));
    if (inner_cos < outer_cos) std::swap(inner_cos, outer_cos);
    g.cone_radius = {inner_cos, outer_cos, std::max(l.source_radius_m, 0.05f), UintToFloatBits(l.flags)};
    return g;
}

float HalfToFloat(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16u;
    uint32_t exp = (h >> 10u) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f_bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            f_bits = sign;
        } else {
            // Subnormal fp16
            exp = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1u;
                --exp;
            }
            mant &= 0x03FFu;
            f_bits = sign | (exp << 23u) | (mant << 13u);
        }
    } else if (exp == 31u) {
        f_bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        f_bits = sign | ((exp + (127u - 15u)) << 23u) | (mant << 13u);
    }
    float out = 0.0f;
    std::memcpy(&out, &f_bits, sizeof(out));
    return out;
}

size_t CompressedBlockBytes(VkFormat fmt) {
    switch (fmt) {
        case VK_FORMAT_BC7_SRGB_BLOCK:
        case VK_FORMAT_BC7_UNORM_BLOCK:
        case VK_FORMAT_BC5_UNORM_BLOCK:
        case VK_FORMAT_BC5_SNORM_BLOCK:
        case VK_FORMAT_BC3_UNORM_BLOCK:
        case VK_FORMAT_BC3_SRGB_BLOCK:
            return 16;
        case VK_FORMAT_BC1_RGB_UNORM_BLOCK:
        case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
        case VK_FORMAT_BC4_UNORM_BLOCK:
            return 8;
        default:
            return 0;
    }
}

bool IsSrgbFormat(VkFormat fmt) {
    return fmt == VK_FORMAT_BC7_SRGB_BLOCK ||
           fmt == VK_FORMAT_BC3_SRGB_BLOCK ||
           fmt == VK_FORMAT_R8G8B8A8_SRGB;
}

void ComputeViewFovAndDensity(const PhotorealCameraView& view,
                              float& out_half_fov_rad,
                              float& out_angular_density) {
    const bool is_fisheye = (view.projection_kind == CameraProjectionKind::kFisheye);
    uint32_t w = (is_fisheye && view.ray_lut) ? view.ray_lut->width : view.width;
    uint32_t h = (is_fisheye && view.ray_lut) ? view.ray_lut->height : view.height;
    w = std::max(w, 1u);
    h = std::max(h, 1u);
    if (is_fisheye) {
        float max_fov = (view.ray_lut && view.ray_lut->key.max_fov_rad > 0.0f)
                            ? view.ray_lut->key.max_fov_rad
                            : (190.0f * kPiF / 180.0f);
        out_half_fov_rad = 0.5f * max_fov;
        out_angular_density = (view.ray_lut && view.ray_lut->key.fx > 0.0f)
                                  ? view.ray_lut->key.fx
                                  : (static_cast<float>(w) / std::max(max_fov, 0.1f));
        return;
    }
    float fx = view.intrinsics.fx;
    float fy = view.intrinsics.fy;
    if (fx <= 0.0f || fy <= 0.0f) {
        fx = static_cast<float>(w) * 0.866f;
        fy = fx;
    }
    float half_w = 0.5f * static_cast<float>(w) / fx;
    float half_h = 0.5f * static_cast<float>(h) / fy;
    out_half_fov_rad = std::atan(std::hypot(half_w, half_h));
    out_angular_density = std::min(fx, fy);
}

bool ViewsHaveFrustumOverlap(const PhotorealCameraView& a, float half_fov_a,
                             const PhotorealCameraView& b, float half_fov_b) {
    Vec3f fwd_a = a.t_world_cam.TransformDirection({0.0f, 0.0f, 1.0f}).Normalized();
    Vec3f fwd_b = b.t_world_cam.TransformDirection({0.0f, 0.0f, 1.0f}).Normalized();
    float cos_ang = std::clamp(fwd_a.Dot(fwd_b), -1.0f, 1.0f);
    float ang = std::acos(cos_ang);
    float baseline = (b.t_world_cam.translation - a.t_world_cam.translation).Length();
    float baseline_margin = std::atan2(baseline, 12.0f);
    return ang < (half_fov_a + half_fov_b + baseline_margin);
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

// Complete FNV-1a hash covering all vertex positions, normals, UVs, colors, indices, and primitive mappings.
uint64_t HashMeshGeometry(const MeshGeometry& g) {
    uint64_t h = 14695981039346656037ULL;
    auto mix_u64 = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    auto mix_f32 = [&](float f) {
        uint32_t bits = 0;
        std::memcpy(&bits, &f, 4);
        mix_u64(bits);
    };
    mix_u64(g.vertices.size());
    mix_u64(g.indices.size());
    mix_u64(g.primitive_mappings.size());
    mix_u64(g.has_vertex_color ? 1u : 0u);
    for (const auto& v : g.vertices) {
        mix_f32(v.position.x);
        mix_f32(v.position.y);
        mix_f32(v.position.z);
        mix_f32(v.normal.x);
        mix_f32(v.normal.y);
        mix_f32(v.normal.z);
        mix_f32(v.uv.x);
        mix_f32(v.uv.y);
        mix_f32(v.color.x);
        mix_f32(v.color.y);
        mix_f32(v.color.z);
        mix_f32(v.color.w);
    }
    for (uint32_t idx : g.indices) {
        mix_u64(idx);
    }
    for (const auto& pm : g.primitive_mappings) {
        mix_u64((static_cast<uint64_t>(pm.material_id) << 32) ^
                (static_cast<uint64_t>(pm.part_id) << 16) ^
                static_cast<uint64_t>(pm.semantic_class_id) ^
                (static_cast<uint64_t>(static_cast<uint32_t>(pm.gltf_material_index)) << 48));
    }
    return h;
}

std::string ResolveTextureStem(const std::string& base_dir, const std::string& rel_stem) {
    namespace fs = std::filesystem;
    if (base_dir.empty()) return "";
    static const std::array<const char*, 4> kExts = {".png", ".jpg", ".jpeg", ""};
    for (const char* ext : kExts) {
        fs::path p = fs::path(base_dir) / (rel_stem + ext);
        std::error_code ec;
        if (fs::is_regular_file(p, ec)) {
            return p.string();
        }
    }
    return "";
}

void TransitionImageLayout(VkCommandBuffer cmd,
                           VkImage image,
                           uint32_t mip_levels,
                           VkImageLayout old_layout,
                           VkImageLayout new_layout,
                           VkAccessFlags src_access,
                           VkAccessFlags dst_access,
                           VkPipelineStageFlags src_stage,
                           VkPipelineStageFlags dst_stage) {
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.oldLayout = old_layout;
    b.newLayout = new_layout;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    b.subresourceRange.baseMipLevel = 0;
    b.subresourceRange.levelCount = mip_levels;
    b.subresourceRange.baseArrayLayer = 0;
    b.subresourceRange.layerCount = 1;
    b.srcAccessMask = src_access;
    b.dstAccessMask = dst_access;
    vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &b);
}

void BatchTransitionImages(VkCommandBuffer cmd,
                           const VkImage* images,
                           uint32_t count,
                           VkImageLayout old_layout,
                           VkImageLayout new_layout,
                           VkAccessFlags src_access,
                           VkAccessFlags dst_access,
                           VkPipelineStageFlags src_stage,
                           VkPipelineStageFlags dst_stage) {
    if (count == 0) return;
    std::vector<VkImageMemoryBarrier> barriers(count);
    for (uint32_t i = 0; i < count; ++i) {
        auto& b = barriers[i];
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.oldLayout = old_layout;
        b.newLayout = new_layout;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = images[i];
        b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        b.subresourceRange.baseMipLevel = 0;
        b.subresourceRange.levelCount = 1;
        b.subresourceRange.baseArrayLayer = 0;
        b.subresourceRange.layerCount = 1;
        b.srcAccessMask = src_access;
        b.dstAccessMask = dst_access;
    }
    vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr,
                         count, barriers.data());
}

void GenerateFallbackBaseColor(uint32_t slot, uint32_t w, uint32_t h, std::vector<uint8_t>& out) {
    out.resize(static_cast<size_t>(w) * h * 4);
    std::array<uint8_t, 3> base{90, 92, 96};
    if (slot == 0 || slot == 1 || slot == 6) base = {68, 70, 74};       // asphalt
    else if (slot == 2 || slot == 3) base = {152, 150, 145};            // concrete
    else if (slot == 4) base = {148, 92, 74};                           // brick
    else if (slot == 5) base = {186, 180, 168};                         // plaster
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            uint32_t hsh = (x * 73856093u) ^ (y * 19349663u) ^ (slot * 83492791u);
            int delta = static_cast<int>(hsh % 25u) - 12;
            size_t idx = (static_cast<size_t>(y) * w + x) * 4;
            out[idx + 0] = static_cast<uint8_t>(std::clamp(static_cast<int>(base[0]) + delta, 0, 255));
            out[idx + 1] = static_cast<uint8_t>(std::clamp(static_cast<int>(base[1]) + delta, 0, 255));
            out[idx + 2] = static_cast<uint8_t>(std::clamp(static_cast<int>(base[2]) + delta, 0, 255));
            out[idx + 3] = 255;
        }
    }
}

void GenerateFallbackNormal(uint32_t w, uint32_t h, std::vector<uint8_t>& out) {
    out.resize(static_cast<size_t>(w) * h * 4);
    for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
        out[i * 4 + 0] = 128;
        out[i * 4 + 1] = 128;
        out[i * 4 + 2] = 255;
        out[i * 4 + 3] = 255;
    }
}

void GenerateFallbackRoughness(uint32_t slot, uint32_t w, uint32_t h, std::vector<uint8_t>& out) {
    out.resize(static_cast<size_t>(w) * h * 4);
    uint8_t r = (slot <= 1 || slot == 6) ? 185 : 170;
    for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
        out[i * 4 + 0] = r;
        out[i * 4 + 1] = r;
        out[i * 4 + 2] = r;
        out[i * 4 + 3] = 255;
    }
}

void GenerateFallbackHdriSky(uint32_t w, uint32_t h, std::vector<float>& out) {
    out.resize(static_cast<size_t>(w) * h * 4);
    for (uint32_t y = 0; y < h; ++y) {
        float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
        float theta = v * kPiF;
        float cos_z = std::cos(theta);
        Vec3f col{};
        if (cos_z >= 0.0f) {
            float t = std::pow(cos_z, 0.55f);
            Vec3f horizon{0.85f, 0.90f, 0.98f};
            Vec3f zenith{0.22f, 0.48f, 0.92f};
            col = horizon * (1.0f - t) + zenith * t;
        } else {
            float t = std::min(-cos_z * 2.5f, 1.0f);
            Vec3f horizon{0.62f, 0.64f, 0.68f};
            Vec3f ground{0.15f, 0.16f, 0.18f};
            col = horizon * (1.0f - t) + ground * t;
        }
        for (uint32_t x = 0; x < w; ++x) {
            size_t idx = (static_cast<size_t>(y) * w + x) * 4;
            out[idx + 0] = col.x;
            out[idx + 1] = col.y;
            out[idx + 2] = col.z;
            out[idx + 3] = 1.0f;
        }
    }
}

bool EncodeSrgbRgba8ToPixelFormat(const uint8_t* rgba8,
                                  uint32_t width,
                                  uint32_t height,
                                  const PixelLayoutDescriptor& layout,
                                  std::vector<uint8_t>& out_buf,
                                  std::string* error_out) {
    out_buf.resize(static_cast<size_t>(layout.total_bytes));
    if (layout.format == PixelFormat::kRGB24) {
        uint8_t* dst_base = out_buf.data() + layout.plane_offsets[0];
        const uint32_t stride = layout.row_strides[0];
        for (uint32_t y = 0; y < height; ++y) {
            uint8_t* row = dst_base + static_cast<size_t>(y) * stride;
            const uint8_t* src = rgba8 + static_cast<size_t>(y) * width * 4u;
            for (uint32_t x = 0; x < width; ++x) {
                const uint8_t* s = src + static_cast<size_t>(x) * 4u;
                uint8_t* d = row + static_cast<size_t>(x) * 3u;
                d[0] = s[0];
                d[1] = s[1];
                d[2] = s[2];
            }
        }
        return true;
    }
    if (layout.format == PixelFormat::kRGBA32) {
        uint8_t* dst_base = out_buf.data() + layout.plane_offsets[0];
        const uint32_t stride = layout.row_strides[0];
        const size_t row_bytes = static_cast<size_t>(width) * 4u;
        for (uint32_t y = 0; y < height; ++y) {
            uint8_t* row = dst_base + static_cast<size_t>(y) * stride;
            const uint8_t* src = rgba8 + static_cast<size_t>(y) * row_bytes;
            std::memcpy(row, src, row_bytes);
        }
        return true;
    }
    if (layout.format != PixelFormat::kNV12 && layout.format != PixelFormat::kYUV420) {
        if (error_out) *error_out = "Unsupported pixel format in photoreal encoder";
        return false;
    }

    // Fast single-pass row-pair Q14 integer fixed-point 4:2:0 YUV conversion (BT.709 / BT.601).
    const bool bt709 = (layout.color_matrix == ColorMatrix::kBT709);
    const double kr = bt709 ? 0.2126 : 0.2990;
    const double kb = bt709 ? 0.0722 : 0.1140;
    const double kg = 1.0 - kr - kb;
    const bool limited = (layout.color_range == ColorRange::kLimited);

    constexpr int32_t kShift = 14;
    constexpr int32_t kScale = 1 << kShift;
    constexpr int32_t kHalf = 1 << (kShift - 1);

    const double y_gain = limited ? (219.0 / 255.0) : 1.0;
    const int32_t c_yr = static_cast<int32_t>(std::lround(y_gain * kr * kScale));
    const int32_t c_yg = static_cast<int32_t>(std::lround(y_gain * kg * kScale));
    const int32_t c_yb = static_cast<int32_t>(std::lround(y_gain * kb * kScale));
    const int32_t y_bias = (limited ? 16 * kScale : 0) + kHalf;

    // Chroma operates directly on the 2x2 sum (R, G, B in [0..1020]), dividing by 4 inside the scale.
    const double uv_range = limited ? (224.0 / 255.0) : 1.0;
    const double u_scale = (uv_range * 0.5 / (1.0 - kb)) * 0.25 * kScale;
    const double v_scale = (uv_range * 0.5 / (1.0 - kr)) * 0.25 * kScale;
    const int32_t c_ur = static_cast<int32_t>(std::lround(-kr * u_scale));
    const int32_t c_ug = static_cast<int32_t>(std::lround(-kg * u_scale));
    const int32_t c_ub = static_cast<int32_t>(std::lround((1.0 - kb) * u_scale));
    const int32_t c_vr = static_cast<int32_t>(std::lround((1.0 - kr) * v_scale));
    const int32_t c_vg = static_cast<int32_t>(std::lround(-kg * v_scale));
    const int32_t c_vb = static_cast<int32_t>(std::lround(-kb * v_scale));
    const int32_t uv_bias = 128 * kScale + kHalf;

    auto clamp_u8 = [](int32_t v) -> uint8_t {
        if (v < 0) return 0u;
        if (v > 255) return 255u;
        return static_cast<uint8_t>(v);
    };

    uint8_t* y_plane = out_buf.data() + layout.plane_offsets[0];
    const uint32_t y_stride = layout.row_strides[0];
    const uint32_t cw = width / 2u;
    const uint32_t ch = height / 2u;
    const size_t src_row_stride = static_cast<size_t>(width) * 4u;

    const bool is_nv12 = (layout.format == PixelFormat::kNV12);
    uint8_t* uv_plane = is_nv12 ? (out_buf.data() + layout.plane_offsets[1]) : nullptr;
    uint8_t* u_plane = is_nv12 ? nullptr : (out_buf.data() + layout.plane_offsets[1]);
    uint8_t* v_plane = is_nv12 ? nullptr : (out_buf.data() + layout.plane_offsets[2]);
    const uint32_t uv_stride = is_nv12 ? layout.row_strides[1] : 0u;
    const uint32_t u_stride = is_nv12 ? 0u : layout.row_strides[1];
    const uint32_t v_stride = is_nv12 ? 0u : layout.row_strides[2];

    for (uint32_t cy = 0; cy < ch; ++cy) {
        const uint32_t y0 = cy * 2u;
        const uint8_t* s0 = rgba8 + static_cast<size_t>(y0) * src_row_stride;
        const uint8_t* s1 = s0 + src_row_stride;
        uint8_t* dy0 = y_plane + static_cast<size_t>(y0) * y_stride;
        uint8_t* dy1 = dy0 + y_stride;
        uint8_t* duv = is_nv12 ? (uv_plane + static_cast<size_t>(cy) * uv_stride) : nullptr;
        uint8_t* du = is_nv12 ? nullptr : (u_plane + static_cast<size_t>(cy) * u_stride);
        uint8_t* dv = is_nv12 ? nullptr : (v_plane + static_cast<size_t>(cy) * v_stride);

        for (uint32_t cx = 0; cx < cw; ++cx) {
            const size_t o0 = static_cast<size_t>(cx) * 8u;
            const int32_t r00 = s0[o0 + 0], g00 = s0[o0 + 1], b00 = s0[o0 + 2];
            const int32_t r01 = s0[o0 + 4], g01 = s0[o0 + 5], b01 = s0[o0 + 6];
            const int32_t r10 = s1[o0 + 0], g10 = s1[o0 + 1], b10 = s1[o0 + 2];
            const int32_t r11 = s1[o0 + 4], g11 = s1[o0 + 5], b11 = s1[o0 + 6];

            const uint32_t x0 = cx * 2u;
            dy0[x0 + 0] = clamp_u8((c_yr * r00 + c_yg * g00 + c_yb * b00 + y_bias) >> kShift);
            dy0[x0 + 1] = clamp_u8((c_yr * r01 + c_yg * g01 + c_yb * b01 + y_bias) >> kShift);
            dy1[x0 + 0] = clamp_u8((c_yr * r10 + c_yg * g10 + c_yb * b10 + y_bias) >> kShift);
            dy1[x0 + 1] = clamp_u8((c_yr * r11 + c_yg * g11 + c_yb * b11 + y_bias) >> kShift);

            const int32_t rsum = r00 + r01 + r10 + r11;
            const int32_t gsum = g00 + g01 + g10 + g11;
            const int32_t bsum = b00 + b01 + b10 + b11;
            const uint8_t u8 = clamp_u8((c_ur * rsum + c_ug * gsum + c_ub * bsum + uv_bias) >> kShift);
            const uint8_t v8 = clamp_u8((c_vr * rsum + c_vg * gsum + c_vb * bsum + uv_bias) >> kShift);
            if (is_nv12) {
                duv[cx * 2u + 0] = u8;
                duv[cx * 2u + 1] = v8;
            } else {
                du[cx] = u8;
                dv[cx] = v8;
            }
        }
        if ((width & 1u) != 0u) {
            const uint32_t x = width - 1u;
            const size_t o = static_cast<size_t>(x) * 4u;
            dy0[x] = clamp_u8((c_yr * s0[o + 0] + c_yg * s0[o + 1] + c_yb * s0[o + 2] + y_bias) >> kShift);
            dy1[x] = clamp_u8((c_yr * s1[o + 0] + c_yg * s1[o + 1] + c_yb * s1[o + 2] + y_bias) >> kShift);
        }
    }
    if ((height & 1u) != 0u) {
        const uint32_t y = height - 1u;
        const uint8_t* s = rgba8 + static_cast<size_t>(y) * src_row_stride;
        uint8_t* dy = y_plane + static_cast<size_t>(y) * y_stride;
        for (uint32_t x = 0; x < width; ++x) {
            const size_t o = static_cast<size_t>(x) * 4u;
            dy[x] = clamp_u8((c_yr * s[o + 0] + c_yg * s[o + 1] + c_yb * s[o + 2] + y_bias) >> kShift);
        }
    }
    return true;
}

}  // namespace

PhotorealEnvConfig PhotorealEnvConfig::FromPreset(PhotorealEnvPreset preset,
                                                  const std::string& asset_library_dir) {
    PhotorealEnvConfig cfg{};
    cfg.preset = preset;
    auto join_hdr = [&](const char* rel) -> std::string {
        if (asset_library_dir.empty()) return "";
        return (std::filesystem::path(asset_library_dir) / rel).string();
    };

    switch (preset) {
        case PhotorealEnvPreset::kDaySunny:
            cfg.wetness = 0.0f;
            cfg.sun_dir = Vec3f{0.45f, 0.30f, 0.84f}.Normalized();
            cfg.sun_color = {1.0f, 0.96f, 0.90f};
            cfg.sun_irradiance = 4.2f;
            cfg.sun_angular_radius_rad = 0.015f;
            cfg.exposure = 0.85f;
            cfg.hdri_exposure = 1.0f;
            cfg.fog_density = 0.0007f;
            cfg.haze_color = {0.68f, 0.78f, 0.92f};
            cfg.emissive_boost = 0.95f;
            cfg.hdri_path = join_hdr("hdri/sky_sunny_partly_cloudy/r1/sky_sunny_partly_cloudy.hdr");
            break;
        case PhotorealEnvPreset::kPostRainWet:
            cfg.wetness = 0.88f;
            cfg.sun_dir = Vec3f{0.55f, -0.35f, 0.75f}.Normalized();
            cfg.sun_color = {0.95f, 0.97f, 1.0f};
            cfg.sun_irradiance = 2.8f;
            cfg.sun_angular_radius_rad = 0.028f;
            cfg.sun_disk_scale = 0.65f;
            cfg.exposure = 0.92f;
            cfg.hdri_exposure = 0.98f;
            cfg.fog_density = 0.0014f;
            cfg.haze_color = {0.62f, 0.68f, 0.76f};
            cfg.emissive_boost = 1.20f;
            cfg.hdri_path = join_hdr("hdri/sky_overcast_wet/r1/sky_overcast_wet.hdr");
            break;
        case PhotorealEnvPreset::kSunsetGolden:
            cfg.wetness = 0.18f;
            // Low warm golden sun aligned with sky_sunset_golden.hdr horizon glow (azimuth ~36 deg, elevation ~12 deg).
            cfg.sun_dir = Vec3f{0.791f, 0.575f, 0.208f}.Normalized();
            cfg.sun_color = {1.0f, 0.58f, 0.24f};
            cfg.sun_irradiance = 4.6f;
            cfg.sun_angular_radius_rad = 0.022f;
            cfg.sun_disk_scale = 0.90f;
            cfg.exposure = 0.92f;
            cfg.hdri_exposure = 0.82f;
            cfg.fog_density = 0.0016f;
            cfg.haze_color = {0.94f, 0.62f, 0.38f};
            cfg.emissive_boost = 1.35f;
            cfg.hdri_path = join_hdr("hdri/sky_sunset_golden/r1/sky_sunset_golden.hdr");
            break;
        case PhotorealEnvPreset::kNightRain:
            cfg.wetness = 0.95f;
            cfg.sun_dir = Vec3f{0.45f, 0.33f, 0.83f}.Normalized();
            cfg.sun_color = {0.48f, 0.62f, 0.95f};
            cfg.sun_irradiance = 0.16f;
            cfg.sun_angular_radius_rad = 0.030f;
            cfg.sun_disk_scale = 0.0f;
            cfg.exposure = 1.25f;
            cfg.hdri_exposure = 0.42f;
            cfg.fog_density = 0.0022f;
            cfg.haze_color = {0.04f, 0.06f, 0.11f};
            cfg.emissive_boost = 1.85f;
            cfg.bloom_threshold = 1.10f;
            cfg.bloom_strength = 0.30f;
            cfg.hdri_path = join_hdr("hdri/sky_night_clear/r1/sky_night_clear.hdr");
            break;
    }
    return cfg;
}

bool PhotorealVulkanRenderer::FreeListArena::Allocate(uint32_t count, uint32_t& out_offset) {
    if (count == 0) {
        out_offset = 0;
        return true;
    }
    // Best-fit search across coalesced free ranges to minimize fragmentation.
    size_t best_idx = free_ranges.size();
    uint32_t best_waste = UINT32_MAX;
    for (size_t i = 0; i < free_ranges.size(); ++i) {
        if (free_ranges[i].count >= count) {
            uint32_t waste = free_ranges[i].count - count;
            if (waste < best_waste) {
                best_waste = waste;
                best_idx = i;
                if (waste == 0) break;
            }
        }
    }
    if (best_idx < free_ranges.size()) {
        out_offset = free_ranges[best_idx].offset;
        if (free_ranges[best_idx].count == count) {
            free_ranges.erase(free_ranges.begin() + static_cast<std::ptrdiff_t>(best_idx));
        } else {
            free_ranges[best_idx].offset += count;
            free_ranges[best_idx].count -= count;
        }
        return true;
    }
    if (high_water <= capacity && (capacity - high_water) >= count) {
        out_offset = high_water;
        high_water += count;
        return true;
    }
    return false;
}

void PhotorealVulkanRenderer::FreeListArena::Free(uint32_t offset, uint32_t count) {
    if (count == 0) return;
    auto it = std::lower_bound(free_ranges.begin(), free_ranges.end(), offset,
                               [](const Range& r, uint32_t off) { return r.offset < off; });
    it = free_ranges.insert(it, Range{offset, count});
    // Coalesce with next range.
    if (it + 1 != free_ranges.end() && it->offset + it->count == (it + 1)->offset) {
        it->count += (it + 1)->count;
        free_ranges.erase(it + 1);
    }
    // Coalesce with previous range.
    if (it != free_ranges.begin()) {
        auto prev = it - 1;
        if (prev->offset + prev->count == it->offset) {
            prev->count += it->count;
            free_ranges.erase(it);
            it = prev;
        }
    }
    // Reclaim tail back into high_water when freed range reaches the end.
    if (!free_ranges.empty()) {
        const auto& back = free_ranges.back();
        if (back.offset + back.count == high_water) {
            high_water = back.offset;
            free_ranges.pop_back();
        }
    }
}

struct PhotorealVulkanRenderer::HostColorBufferPool
    : public std::enable_shared_from_this<PhotorealVulkanRenderer::HostColorBufferPool> {
    static constexpr size_t kMaxCachedBytes = 256u * 1024u * 1024u;  // 256 MiB cap (~40x 1080p RGB24)
    static constexpr size_t kMaxCachedBuffersPerSize = 32u;

    std::mutex mu;
    std::unordered_map<size_t, std::vector<std::vector<uint8_t>*>> buckets;
    size_t cached_bytes = 0;
    std::atomic<uint64_t> hits{0};
    std::atomic<uint64_t> misses{0};

    ~HostColorBufferPool() { Clear(); }

    void Clear() {
        std::lock_guard<std::mutex> lk(mu);
        for (auto& kv : buckets) {
            for (auto* ptr : kv.second) {
                delete ptr;
            }
        }
        buckets.clear();
        cached_bytes = 0;
    }

    std::shared_ptr<std::vector<uint8_t>> Acquire(size_t exact_bytes) {
        std::vector<uint8_t>* raw = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu);
            auto it = buckets.find(exact_bytes);
            if (it != buckets.end() && !it->second.empty()) {
                raw = it->second.back();
                it->second.pop_back();
                cached_bytes -= std::min(cached_bytes, exact_bytes);
                hits.fetch_add(1u, std::memory_order_relaxed);
            }
        }
        if (!raw) {
            misses.fetch_add(1u, std::memory_order_relaxed);
            raw = new std::vector<uint8_t>(exact_bytes);
        }
        std::weak_ptr<HostColorBufferPool> weak_self = shared_from_this();
        return std::shared_ptr<std::vector<uint8_t>>(
            raw, [weak_self, exact_bytes](std::vector<uint8_t>* p) {
                if (!p) return;
                if (auto pool = weak_self.lock()) {
                    if (p->size() == exact_bytes && exact_bytes > 0u) {
                        std::lock_guard<std::mutex> lk(pool->mu);
                        auto& vec = pool->buckets[exact_bytes];
                        if (vec.size() < kMaxCachedBuffersPerSize &&
                            pool->cached_bytes + exact_bytes <= kMaxCachedBytes) {
                            vec.push_back(p);
                            pool->cached_bytes += exact_bytes;
                            return;
                        }
                    }
                }
                delete p;
            });
    }
};

struct PhotorealVulkanRenderer::ReadbackWorkerPool {
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<std::thread> workers;
    bool stop = false;
    uint64_t generation = 0;
    uint32_t task_count = 0;
    std::atomic<uint32_t> next_index{0};
    uint32_t active_workers = 0;
    const std::function<void(uint32_t)>* current_fn = nullptr;

    explicit ReadbackWorkerPool(uint32_t num_threads) {
        const uint32_t n = std::clamp(num_threads, 1u, 4u);
        if (n <= 1u) return;  // Single-thread caller only.
        workers.reserve(n - 1u);
        for (uint32_t i = 0; i < n - 1u; ++i) {
            workers.emplace_back([this]() { WorkerLoop(); });
        }
    }

    ~ReadbackWorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            generation++;
        }
        cv_work.notify_all();
        for (auto& t : workers) {
            if (t.joinable()) t.join();
        }
    }

    void WorkerLoop() {
        uint64_t seen_gen = 0;
        for (;;) {
            const std::function<void(uint32_t)>* fn = nullptr;
            uint32_t count = 0;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_work.wait(lk, [&]() { return stop || generation != seen_gen; });
                if (stop) return;
                seen_gen = generation;
                fn = current_fn;
                count = task_count;
            }
            if (fn) {
                for (;;) {
                    uint32_t idx = next_index.fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= count) break;
                    (*fn)(idx);
                }
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                if (active_workers > 0u) {
                    active_workers--;
                }
                if (active_workers == 0u) {
                    cv_done.notify_one();
                }
            }
        }
    }

    void ParallelFor(uint32_t count, const std::function<void(uint32_t)>& fn) {
        if (count == 0u) return;
        if (workers.empty() || count <= 1u) {
            for (uint32_t i = 0; i < count; ++i) fn(i);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            current_fn = &fn;
            task_count = count;
            next_index.store(0u, std::memory_order_relaxed);
            active_workers = static_cast<uint32_t>(workers.size());
            generation++;
        }
        cv_work.notify_all();
        for (;;) {
            uint32_t idx = next_index.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= count) break;
            fn(idx);
        }
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return active_workers == 0u; });
        current_fn = nullptr;
    }
};

uint64_t PhotorealVulkanRenderer::HostColorPoolHits() const {
    return host_color_pool_ ? host_color_pool_->hits.load(std::memory_order_relaxed) : 0u;
}

uint64_t PhotorealVulkanRenderer::HostColorPoolMisses() const {
    return host_color_pool_ ? host_color_pool_->misses.load(std::memory_order_relaxed) : 0u;
}

PhotorealVulkanRenderer::PhotorealVulkanRenderer() = default;

PhotorealVulkanRenderer::~PhotorealVulkanRenderer() {
    Shutdown();
}

uint32_t PhotorealVulkanRenderer::AcquireFrameSlot() {
    uint32_t slot = current_frame_slot_ % kMaxFramesInFlight;
    WaitFrameSlot(slot);
    current_frame_slot_ = (slot + 1u) % kMaxFramesInFlight;
    return slot;
}

void PhotorealVulkanRenderer::WaitFrameSlot(uint32_t frame_idx) {
    if (!vk_ || !vk_->IsInitialized() || frame_idx >= kMaxFramesInFlight) return;
    if (render_fences_[frame_idx] != VK_NULL_HANDLE) {
        vk_->WaitForFence(render_fences_[frame_idx]);
        if (frame_submit_serials_[frame_idx] > completed_serial_) {
            completed_serial_ = frame_submit_serials_[frame_idx];
        }
        FlushDeferredDestroys(false);
    }
}

void PhotorealVulkanRenderer::WaitAllFramesInFlight() {
    for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
        WaitFrameSlot(f);
    }
}

bool PhotorealVulkanRenderer::SubmitAndWaitSlot(uint32_t frame_idx, std::string* error_out) {
    if (!vk_ || frame_idx >= kMaxFramesInFlight) {
        if (error_out) *error_out = "Invalid frame slot for GPU submission";
        return false;
    }
    if (!vk_->SubmitCommandBuffer(render_cmds_[frame_idx], render_fences_[frame_idx])) {
        if (error_out) *error_out = "vkQueueSubmit failed";
        return false;
    }
    submit_serial_++;
    frame_submit_serials_[frame_idx] = submit_serial_;
    if (!vk_->WaitForFence(render_fences_[frame_idx])) {
        if (error_out) *error_out = "vkWaitForFences failed";
        return false;
    }
    if (frame_submit_serials_[frame_idx] > completed_serial_) {
        completed_serial_ = frame_submit_serials_[frame_idx];
    }
    FlushDeferredDestroys(false);
    return true;
}

bool PhotorealVulkanRenderer::Initialize(VulkanContext* ctx,
                                         const std::string& asset_library_dir,
                                         const std::string& spv_dir,
                                         std::string* error_out) {
    Shutdown();
    if (!ctx || !ctx->IsInitialized()) {
        if (error_out) *error_out = "PhotorealVulkanRenderer requires an initialized VulkanContext";
        return false;
    }
    if (!ctx->IsAccelerationStructureEnabled() || !ctx->IsRayQueryEnabled()) {
        if (error_out) {
            *error_out = "PhotorealVulkanRenderer requires VK_KHR_acceleration_structure + VK_KHR_ray_query";
        }
        return false;
    }

    vk_ = ctx;
    asset_library_dir_ = asset_library_dir;
    env_ = PhotorealEnvConfig::FromPreset(PhotorealEnvPreset::kDaySunny, asset_library_dir_);
    host_color_pool_ = std::make_shared<HostColorBufferPool>();
    const uint32_t hw_threads = std::max(1u, std::thread::hardware_concurrency());
    readback_pool_ = std::make_unique<ReadbackWorkerPool>(std::min(4u, hw_threads));
    pending_tlas_build_ = {};

    for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
        render_cmds_[f] = vk_->AllocateCommandBuffer();
        render_fences_[f] = vk_->CreateFence(/*signaled=*/true);
        frame_submit_serials_[f] = 0;
        if (render_cmds_[f] == VK_NULL_HANDLE || render_fences_[f] == VK_NULL_HANDLE) {
            if (error_out) *error_out = "Failed to allocate 2-frame pipelined command buffer/fence";
            Shutdown();
            return false;
        }
    }
    current_frame_slot_ = 0;
    submit_serial_ = 0;
    completed_serial_ = 0;

    if (!CreateSamplers(error_out)) {
        Shutdown();
        return false;
    }
    if (!LoadPbrTextureLibrary(error_out)) {
        Shutdown();
        return false;
    }
    if (!LoadHdriTexture(env_.hdri_path, error_out)) {
        Shutdown();
        return false;
    }
    if (!CreatePipelines(spv_dir, error_out)) {
        Shutdown();
        return false;
    }

    // Create initial UBOs, DEVICE_LOCAL DDGI probe buffer, SHaRC buffers, Analytic Light & Motion SSBOs,
    // and Free-List geometry arenas.
    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags dev_mem = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const VkDeviceSize ddgi_bytes = kDdgiTotalProbes * sizeof(DdgiProbeData);

    const VkDeviceSize ubo_align =
        std::max<VkDeviceSize>(vk_->Capabilities().min_uniform_buffer_offset_alignment, 64u);
    const VkDeviceSize ssbo_align =
        std::max<VkDeviceSize>(vk_->Capabilities().min_storage_buffer_offset_alignment, 32u);
    auto align_up = [](VkDeviceSize v, VkDeviceSize a) -> VkDeviceSize {
        return ((v + a - 1u) / a) * a;
    };
    pt_ubo_stride_ = align_up(sizeof(GpuPhotorealCameraUbo), ubo_align);
    isp_ubo_stride_ = align_up(sizeof(GpuIspSim2RealUbo), ubo_align);
    ae_stats_stride_ = align_up(sizeof(GpuAeStats), ssbo_align);
    sharc_stats_stride_ = align_up(sizeof(GpuSharcStats), ssbo_align);

    constexpr uint32_t kInitVertCap = 65536u;
    constexpr uint32_t kInitIdxCap = 262144u;
    constexpr uint32_t kInitTriCap = 98304u;
    combined_vert_cap_ = kInitVertCap;
    combined_idx_cap_ = kInitIdxCap;
    combined_tri_cap_ = kInitTriCap;
    vert_arena_.Reset(kInitVertCap);
    idx_arena_.Reset(kInitIdxCap);
    tri_arena_.Reset(kInitTriCap);

    const VkBufferUsageFlags arena_usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

    if (!vk_->CreateBuffer(sizeof(GpuDdgiParamsUbo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                           host_mem, VramCategory::kLightingDenoise, ddgi_ubo_buf_, error_out) ||
        !vk_->CreateBuffer(ddgi_bytes,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                               VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                           dev_mem, VramCategory::kLightingDenoise, ddgi_probe_buf_, error_out) ||
        !vk_->CreateBuffer(ddgi_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           host_mem | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                           VramCategory::kLightingDenoise, ddgi_readback_stg_, error_out) ||
        !vk_->CreateBuffer(static_cast<VkDeviceSize>(kInitVertCap) * sizeof(PackedVertex), arena_usage,
                           dev_mem, VramCategory::kMeshes, combined_vert_buf_, error_out) ||
        !vk_->CreateBuffer(static_cast<VkDeviceSize>(kInitIdxCap) * sizeof(uint32_t), arena_usage,
                           dev_mem, VramCategory::kMeshes, combined_idx_buf_, error_out) ||
        !vk_->CreateBuffer(static_cast<VkDeviceSize>(kInitTriCap) * sizeof(PackedTriMeta), arena_usage,
                           dev_mem, VramCategory::kMeshes, combined_tri_buf_, error_out) ||
        !vk_->CreateBuffer(sizeof(GpuInstanceDesc), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                           VramCategory::kRtAs, inst_desc_buf_, error_out) ||
        !vk_->CreateBuffer(64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           dev_mem, VramCategory::kRtAs, dummy_ray_lut_buf_, error_out) ||
        !vk_->CreateBuffer(static_cast<VkDeviceSize>(kSharcCapacity) * sizeof(GpuSharcAccumCell),
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                           dev_mem, VramCategory::kLightingDenoise, sharc_accum_buf_, error_out) ||
        !vk_->CreateBuffer(static_cast<VkDeviceSize>(kSharcCapacity) * sizeof(GpuSharcResolvedCell),
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dev_mem,
                           VramCategory::kLightingDenoise, sharc_resolved_buf_, error_out) ||
        !vk_->CreateBuffer(static_cast<VkDeviceSize>(kMaxDynamicMaterials) * sizeof(GpuPbrMaterialEntry),
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                           VramCategory::kOther, pbr_material_buf_, error_out) ||
        !vk_->CreateBuffer(static_cast<VkDeviceSize>(kMaxBindlessTextures) * sizeof(uint32_t),
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                           VramCategory::kOther, tex_flags_buf_, error_out) ||
        !vk_->CreateBuffer(sizeof(GpuAnalyticLight) * 64u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           host_mem, VramCategory::kLightingDenoise, analytic_light_buf_, error_out) ||
        !vk_->CreateBuffer(sizeof(GpuInstanceMotion) * 64u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           host_mem, VramCategory::kRtAs, inst_motion_buf_, error_out) ||
        !vk_->CreateImage2D(1, 1, VK_FORMAT_R32G32_UINT, VK_IMAGE_USAGE_STORAGE_BIT,
                            dev_mem, VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kLightingDenoise,
                            dummy_restir_img_, error_out)) {
        Shutdown();
        return false;
    }

    std::memset(analytic_light_buf_.mapped, 0, static_cast<size_t>(analytic_light_buf_.size));
    std::memset(inst_motion_buf_.mapped, 0, static_cast<size_t>(inst_motion_buf_.size));

    Mat4f ident = Mat4f::Identity();
    for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
        if (!vk_->CreateBuffer(pt_ubo_stride_ * kMaxBatchedSuiteCameras, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                               host_mem, VramCategory::kRtAs, pt_ubo_buf_[f], error_out) ||
            !vk_->CreateBuffer(isp_ubo_stride_ * kMaxBatchedSuiteCameras, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                               host_mem, VramCategory::kLightingDenoise, isp_ubo_buf_[f], error_out) ||
            !vk_->CreateBuffer(ae_stats_stride_ * kMaxBatchedSuiteCameras,
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               host_mem | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                               VramCategory::kLightingDenoise, ae_stats_buf_[f], error_out) ||
            !vk_->CreateBuffer(sharc_stats_stride_ * kMaxBatchedSuiteCameras,
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               host_mem | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                               VramCategory::kLightingDenoise, sharc_stats_buf_[f], error_out)) {
            Shutdown();
            return false;
        }
        std::memset(ae_stats_buf_[f].mapped, 0, static_cast<size_t>(ae_stats_stride_ * kMaxBatchedSuiteCameras));
        std::memset(sharc_stats_buf_[f].mapped, 0, static_cast<size_t>(sharc_stats_stride_ * kMaxBatchedSuiteCameras));
        for (uint32_t s = 0; s < kMaxBatchedSuiteCameras; ++s) {
            if (!vk_->CreateBuffer(sizeof(Mat4f), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                                   VramCategory::kRtAs, prev_inst_mat_slots_[f][s], error_out)) {
                Shutdown();
                return false;
            }
            std::memcpy(prev_inst_mat_slots_[f][s].mapped, ident.m.data(), sizeof(ident.m));
        }
    }

    // Zero-initialize DEVICE_LOCAL DDGI probe buffer, placeholder SSBOs, and dummy ReSTIR image.
    {
        const uint32_t fslot = AcquireFrameSlot();
        VkCommandBuffer cmd = render_cmds_[fslot];
        if (!vk_->BeginCommandBuffer(cmd)) {
            if (error_out) *error_out = "Failed beginning init command buffer";
            Shutdown();
            return false;
        }
        vkCmdFillBuffer(cmd, ddgi_probe_buf_.buffer, 0, ddgi_bytes, 0u);
        vkCmdFillBuffer(cmd, combined_vert_buf_.buffer, 0, 64, 0u);
        vkCmdFillBuffer(cmd, combined_idx_buf_.buffer, 0, 64, 0u);
        vkCmdFillBuffer(cmd, combined_tri_buf_.buffer, 0, 64, 0u);
        vkCmdFillBuffer(cmd, dummy_ray_lut_buf_.buffer, 0, 64, 0u);
        TransitionImageLayout(cmd, dummy_restir_img_.image, 1,
                              VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                              0, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                              VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
        if (!SubmitAndWaitSlot(fslot, error_out)) {
            Shutdown();
            return false;
        }
    }

    scene_desc_epoch_ = 1u;
    ddgi_ds_scene_epoch_ = 0u;
    pbr_materials_host_.assign(kDynamicMaterialBase, GpuPbrMaterialEntry{});
    mat_ref_counts_.fill(0u);
    mat_dedup_keys_.fill(0u);
    mat_dedup_cache_.clear();
    free_mat_slots_.clear();
    active_dyn_material_count_ = 0u;
    pbr_materials_dirty_ = true;
    std::memset(pbr_material_buf_.mapped, 0,
                static_cast<size_t>(kMaxDynamicMaterials) * sizeof(GpuPbrMaterialEntry));
    std::memcpy(tex_flags_buf_.mapped, tex_flags_host_.data(),
                tex_flags_host_.size() * sizeof(uint32_t));

    initialized_ = true;
    sharc_dirty_reset_ = true;
    // Bind sharc_resolve descriptor set ONCE at init (buffers never change).
    UpdateSharcResolveDescriptorSet();
    if (!DispatchSharcResolve(0u, nullptr, error_out)) {
        Shutdown();
        return false;
    }
    sharc_dirty_reset_ = false;
    return true;
}

void PhotorealVulkanRenderer::Shutdown() {
    if (vk_ && vk_->IsInitialized()) {
        VkDevice dev = vk_->Device();
        vkDeviceWaitIdle(dev);

        FlushDeferredDestroys(true);
        DestroyCameraTemporalStates();
        DestroyRenderTargets();
        DestroyReadbackSlots();
        DestroyTlas();

        for (auto& kv : blas_map_) {
            if (kv.second.handle != VK_NULL_HANDLE &&
                vk_->ExtFunctions().vkDestroyAccelerationStructureKHR) {
                vk_->ExtFunctions().vkDestroyAccelerationStructureKHR(dev, kv.second.handle, nullptr);
            }
            vk_->DestroyBuffer(kv.second.as_buffer);
        }
        blas_map_.clear();
        vert_arena_.Reset(0);
        idx_arena_.Reset(0);
        tri_arena_.Reset(0);
        combined_vert_cap_ = 0;
        combined_idx_cap_ = 0;
        combined_tri_cap_ = 0;
        last_instance_model_mats_.clear();
        current_instance_ids_.clear();
        current_instance_model_mats_.clear();
        explicit_prev_instance_mats_.clear();
        has_explicit_prev_mat_.clear();
        camera_prev_instance_mats_.clear();

        for (auto& kv : ray_lut_cache_) {
            vk_->DestroyBuffer(kv.second.buf);
        }
        ray_lut_cache_.clear();

        vk_->DestroyBuffer(combined_vert_buf_);
        vk_->DestroyBuffer(combined_idx_buf_);
        vk_->DestroyBuffer(combined_tri_buf_);
        vk_->DestroyBuffer(inst_desc_buf_);
        vk_->DestroyBuffer(analytic_light_buf_);
        vk_->DestroyBuffer(inst_motion_buf_);
        vk_->DestroyImage(dummy_restir_img_);
        for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
            for (auto& buf : prev_inst_mat_slots_[f]) {
                vk_->DestroyBuffer(buf);
            }
            vk_->DestroyBuffer(pt_ubo_buf_[f]);
            vk_->DestroyBuffer(isp_ubo_buf_[f]);
            vk_->DestroyBuffer(ae_stats_buf_[f]);
            vk_->DestroyBuffer(sharc_stats_buf_[f]);
            vk_->DestroyFence(render_fences_[f]);
            vk_->FreeCommandBuffer(render_cmds_[f]);
            frame_submit_serials_[f] = 0;
        }
        vk_->DestroyBuffer(dummy_ray_lut_buf_);
        vk_->DestroyBuffer(ddgi_ubo_buf_);
        vk_->DestroyBuffer(ddgi_probe_buf_);
        vk_->DestroyBuffer(ddgi_readback_stg_);
        vk_->DestroyBuffer(sharc_accum_buf_);
        vk_->DestroyBuffer(sharc_resolved_buf_);
        vk_->DestroyBuffer(pbr_material_buf_);
        vk_->DestroyBuffer(tex_flags_buf_);

        for (uint32_t i = 0; i < kPbrTextureSlots; ++i) {
            vk_->DestroyImage(tex_base_[i]);
            vk_->DestroyImage(tex_normal_[i]);
            vk_->DestroyImage(tex_rough_[i]);
        }
        for (auto& s : extra_bindless_slots_) {
            vk_->DestroyImage(s.image);
            s = {};
        }
        free_bindless_slots_.clear();
        extra_bindless_high_water_ = 0;
        active_extra_bindless_count_ = 0;
        bindless_tex_cache_.clear();
        pbr_materials_host_.clear();
        mat_ref_counts_.fill(0u);
        mat_dedup_keys_.fill(0u);
        mat_dedup_cache_.clear();
        free_mat_slots_.clear();
        active_dyn_material_count_ = 0;
        tex_flags_host_.fill(0u);
        pbr_materials_dirty_ = true;
        vk_->DestroyImage(tex_hdri_);

        if (pbr_sampler_ != VK_NULL_HANDLE) {
            vkDestroySampler(dev, pbr_sampler_, nullptr);
            pbr_sampler_ = VK_NULL_HANDLE;
        }
        if (hdri_sampler_ != VK_NULL_HANDLE) {
            vkDestroySampler(dev, hdri_sampler_, nullptr);
            hdri_sampler_ = VK_NULL_HANDLE;
        }
        if (ddgi_pipe_ != VK_NULL_HANDLE) {
            vkDestroyPipeline(dev, ddgi_pipe_, nullptr);
            ddgi_pipe_ = VK_NULL_HANDLE;
        }
        if (ddgi_pipe_layout_ != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(dev, ddgi_pipe_layout_, nullptr);
            ddgi_pipe_layout_ = VK_NULL_HANDLE;
        }
        if (ddgi_dsl_ != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(dev, ddgi_dsl_, nullptr);
            ddgi_dsl_ = VK_NULL_HANDLE;
        }
        if (pt_pipe_ != VK_NULL_HANDLE) {
            vkDestroyPipeline(dev, pt_pipe_, nullptr);
            pt_pipe_ = VK_NULL_HANDLE;
        }
        if (pt_pipe_layout_ != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(dev, pt_pipe_layout_, nullptr);
            pt_pipe_layout_ = VK_NULL_HANDLE;
        }
        if (pt_dsl_ != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(dev, pt_dsl_, nullptr);
            pt_dsl_ = VK_NULL_HANDLE;
        }
        if (sharc_resolve_pipe_ != VK_NULL_HANDLE) {
            vkDestroyPipeline(dev, sharc_resolve_pipe_, nullptr);
            sharc_resolve_pipe_ = VK_NULL_HANDLE;
        }
        if (sharc_resolve_pipe_layout_ != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(dev, sharc_resolve_pipe_layout_, nullptr);
            sharc_resolve_pipe_layout_ = VK_NULL_HANDLE;
        }
        if (sharc_resolve_dsl_ != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(dev, sharc_resolve_dsl_, nullptr);
            sharc_resolve_dsl_ = VK_NULL_HANDLE;
        }
        if (svgf_pipe_ != VK_NULL_HANDLE) {
            vkDestroyPipeline(dev, svgf_pipe_, nullptr);
            svgf_pipe_ = VK_NULL_HANDLE;
        }
        if (svgf_pipe_layout_ != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(dev, svgf_pipe_layout_, nullptr);
            svgf_pipe_layout_ = VK_NULL_HANDLE;
        }
        if (svgf_dsl_ != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(dev, svgf_dsl_, nullptr);
            svgf_dsl_ = VK_NULL_HANDLE;
        }
        if (denoise_pipe_ != VK_NULL_HANDLE) {
            vkDestroyPipeline(dev, denoise_pipe_, nullptr);
            denoise_pipe_ = VK_NULL_HANDLE;
        }
        if (denoise_pipe_layout_ != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(dev, denoise_pipe_layout_, nullptr);
            denoise_pipe_layout_ = VK_NULL_HANDLE;
        }
        if (denoise_dsl_ != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(dev, denoise_dsl_, nullptr);
            denoise_dsl_ = VK_NULL_HANDLE;
        }
        if (desc_pool_ != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(dev, desc_pool_, nullptr);
            desc_pool_ = VK_NULL_HANDLE;
            ddgi_ds_ = VK_NULL_HANDLE;
            ddgi_ds_scene_epoch_ = 0;
            sharc_resolve_ds_ = VK_NULL_HANDLE;
            for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
                for (uint32_t s = 0; s < kMaxBatchedSuiteCameras; ++s) {
                    pt_ds_slots_[f][s].fill(VK_NULL_HANDLE);
                    pt_ds_cache_[f][s] = {};
                    for (uint32_t p = 0; p < 2; ++p) {
                        denoise_ds_slots_[f][s][p].fill(VK_NULL_HANDLE);
                    }
                    denoise_ds_cache_[f][s] = {};
                }
            }
            for (uint32_t s = 0; s < kMaxBatchedSuiteCameras; ++s) {
                svgf_ds_slots_[s].fill(VK_NULL_HANDLE);
                svgf_ds_cache_[s] = {};
            }
        }
    }
    readback_pool_.reset();
    if (host_color_pool_) {
        host_color_pool_->Clear();
        host_color_pool_.reset();
    }
    pending_tlas_build_ = {};
    vk_ = nullptr;
    initialized_ = false;
    combined_geom_dirty_ = true;
    ddgi_valid_ = false;
    ddgi_scroll_offset_ = {};
    ddgi_last_updated_scene_epoch_ = UINT64_MAX;
    sharc_dirty_reset_ = true;
    base_srgb_mask_ = 0;
    normal_bc5_mask_ = 0;
    rough_orm_mask_ = 0;
    user_analytic_lights_.clear();
    auto_analytic_lights_.clear();
    analytic_lights_dirty_ = true;
    active_analytic_light_count_ = 0;
    active_moving_instance_count_ = 0;
    camera_ae_exposure_.clear();
    ray_lut_lru_tick_ = 0;
    targets_pool_lru_tick_ = 0;
    temporal_lru_tick_ = 0;
    scene_epoch_ = 0;
    scene_desc_epoch_ = 1;
    current_frame_slot_ = 0;
    submit_serial_ = 0;
    completed_serial_ = 0;
    sharc_last_aged_sim_time_ns_ = -2;
    sharc_last_aged_scene_epoch_ = UINT64_MAX;
    sharc_last_aged_frame_index_ = UINT32_MAX;
    sharc_last_aged_cam_id_.clear();
    blas_build_count_ = 0;
    tlas_build_count_ = 0;
    tlas_update_count_ = 0;
    ddgi_update_count_ = 0;
    sharc_age_dispatch_count_ = 0;
    batch_submit_count_ = 0;
    staging_alloc_count_ = 0;
    scene_desc_update_count_ = 0;
    descriptor_update_count_ = 0;
    geometry_full_rebuild_count_ = 0;
    arena_incremental_upload_count_ = 0;
    last_tlas_gpu_ns_ = 0;
    tex_stats_ = {};
}

bool PhotorealVulkanRenderer::CreateSamplers(std::string* error_out) {
    VkDevice dev = vk_->Device();

    VkSamplerCreateInfo pbr_ci{};
    pbr_ci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    pbr_ci.magFilter = VK_FILTER_LINEAR;
    pbr_ci.minFilter = VK_FILTER_LINEAR;
    pbr_ci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    pbr_ci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    pbr_ci.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    pbr_ci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    pbr_ci.minLod = 0.0f;
    pbr_ci.maxLod = 12.0f;
    if (vkCreateSampler(dev, &pbr_ci, nullptr, &pbr_sampler_) != VK_SUCCESS) {
        if (error_out) *error_out = "Failed to create PBR sampler";
        return false;
    }

    VkSamplerCreateInfo hdri_ci{};
    hdri_ci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    hdri_ci.magFilter = VK_FILTER_LINEAR;
    hdri_ci.minFilter = VK_FILTER_LINEAR;
    hdri_ci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    hdri_ci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    hdri_ci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    hdri_ci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    hdri_ci.minLod = 0.0f;
    hdri_ci.maxLod = 0.0f;
    if (vkCreateSampler(dev, &hdri_ci, nullptr, &hdri_sampler_) != VK_SUCCESS) {
        if (error_out) *error_out = "Failed to create HDRI sampler";
        return false;
    }
    return true;
}

bool PhotorealVulkanRenderer::UploadImageRgba8Mipped(const uint8_t* rgba,
                                                     uint32_t width,
                                                     uint32_t height,
                                                     VulkanImage& out_img,
                                                     std::string* error_out,
                                                     int channel_kind) {
    uint32_t mip_levels = 1;
    uint32_t mw = width, mh = height;
    while (mw > 1 || mh > 1) {
        mw = std::max(1u, mw / 2);
        mh = std::max(1u, mh / 2);
        mip_levels++;
    }

    auto srgb_to_lin = [](uint8_t u) -> float {
        float c = static_cast<float>(u) / 255.0f;
        return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
    };
    auto lin_to_srgb = [](float c) -> uint8_t {
        c = std::clamp(c, 0.0f, 1.0f);
        float s = (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
        return static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(s * 255.0f)), 0, 255));
    };

    // Build CPU 2x2 mip chain: linear-space box filter for sRGB albedo (channel_kind==0),
    // renormalized tangent-space averaging for normal maps (channel_kind==1),
    // and linear box filter for roughness/ORM (channel_kind==2).
    std::vector<std::vector<uint8_t>> mips(mip_levels);
    std::vector<uint32_t> mip_w(mip_levels), mip_h(mip_levels);
    std::vector<VkDeviceSize> mip_offsets(mip_levels);

    mip_w[0] = width;
    mip_h[0] = height;
    mips[0].assign(rgba, rgba + static_cast<size_t>(width) * height * 4);
    VkDeviceSize total_bytes = mips[0].size();
    mip_offsets[0] = 0;

    for (uint32_t lvl = 1; lvl < mip_levels; ++lvl) {
        uint32_t pw = mip_w[lvl - 1];
        uint32_t ph = mip_h[lvl - 1];
        uint32_t cw = std::max(1u, pw / 2);
        uint32_t ch = std::max(1u, ph / 2);
        mip_w[lvl] = cw;
        mip_h[lvl] = ch;
        mips[lvl].resize(static_cast<size_t>(cw) * ch * 4);
        const auto& prev = mips[lvl - 1];
        auto& cur = mips[lvl];
        for (uint32_t y = 0; y < ch; ++y) {
            uint32_t y0 = std::min(y * 2, ph - 1);
            uint32_t y1 = std::min(y * 2 + 1, ph - 1);
            for (uint32_t x = 0; x < cw; ++x) {
                uint32_t x0 = std::min(x * 2, pw - 1);
                uint32_t x1 = std::min(x * 2 + 1, pw - 1);
                size_t i00 = (static_cast<size_t>(y0) * pw + x0) * 4;
                size_t i10 = (static_cast<size_t>(y0) * pw + x1) * 4;
                size_t i01 = (static_cast<size_t>(y1) * pw + x0) * 4;
                size_t i11 = (static_cast<size_t>(y1) * pw + x1) * 4;
                size_t dst = (static_cast<size_t>(y) * cw + x) * 4;
                if (channel_kind == 0) {
                    // Linear-space box filter for sRGB base color (alpha averaged linearly).
                    for (uint32_t c = 0; c < 3; ++c) {
                        float lin = 0.25f * (srgb_to_lin(prev[i00 + c]) + srgb_to_lin(prev[i10 + c]) +
                                             srgb_to_lin(prev[i01 + c]) + srgb_to_lin(prev[i11 + c]));
                        cur[dst + c] = lin_to_srgb(lin);
                    }
                    uint32_t a_sum = prev[i00 + 3] + prev[i10 + 3] + prev[i01 + 3] + prev[i11 + 3];
                    cur[dst + 3] = static_cast<uint8_t>((a_sum + 2u) >> 2u);
                } else if (channel_kind == 1) {
                    // Tangent-space normal averaging with renormalization.
                    auto dec_n = [&](size_t idx) -> Vec3f {
                        float nx = (static_cast<float>(prev[idx + 0]) / 255.0f) * 2.0f - 1.0f;
                        float ny = (static_cast<float>(prev[idx + 1]) / 255.0f) * 2.0f - 1.0f;
                        float nz = (static_cast<float>(prev[idx + 2]) / 255.0f) * 2.0f - 1.0f;
                        return {nx, ny, nz};
                    };
                    Vec3f n = dec_n(i00) + dec_n(i10) + dec_n(i01) + dec_n(i11);
                    float len = n.Length();
                    if (len > 1e-6f) {
                        n = n / len;
                    } else {
                        n = {0.0f, 0.0f, 1.0f};
                    }
                    cur[dst + 0] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround((n.x * 0.5f + 0.5f) * 255.0f)), 0, 255));
                    cur[dst + 1] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround((n.y * 0.5f + 0.5f) * 255.0f)), 0, 255));
                    cur[dst + 2] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround((n.z * 0.5f + 0.5f) * 255.0f)), 0, 255));
                    cur[dst + 3] = 255u;
                } else {
                    for (uint32_t c = 0; c < 4; ++c) {
                        uint32_t sum = prev[i00 + c] + prev[i10 + c] + prev[i01 + c] + prev[i11 + c];
                        cur[dst + c] = static_cast<uint8_t>((sum + 2u) >> 2u);
                    }
                }
            }
        }
        mip_offsets[lvl] = total_bytes;
        total_bytes += cur.size();
    }

    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VulkanBuffer staging{};
    if (!vk_->CreateBuffer(total_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_mem,
                           VramCategory::kTextures, staging, error_out)) {
        return false;
    }
    auto* dst_ptr = static_cast<uint8_t*>(staging.mapped);
    for (uint32_t lvl = 0; lvl < mip_levels; ++lvl) {
        std::memcpy(dst_ptr + mip_offsets[lvl], mips[lvl].data(), mips[lvl].size());
    }

    if (!vk_->CreateImage2DMipped(
            width, height, mip_levels, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
            VramCategory::kTextures, out_img, error_out)) {
        vk_->DestroyBuffer(staging);
        return false;
    }

    std::vector<VkBufferImageCopy> copies(mip_levels);
    for (uint32_t lvl = 0; lvl < mip_levels; ++lvl) {
        copies[lvl].bufferOffset = mip_offsets[lvl];
        copies[lvl].imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        copies[lvl].imageSubresource.mipLevel = lvl;
        copies[lvl].imageSubresource.baseArrayLayer = 0;
        copies[lvl].imageSubresource.layerCount = 1;
        copies[lvl].imageExtent = {mip_w[lvl], mip_h[lvl], 1};
    }

    VkCommandBuffer cmd = vk_->BeginSingleTimeCommands();
    TransitionImageLayout(cmd, out_img.image, mip_levels,
                          VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          0, VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    vkCmdCopyBufferToImage(cmd, staging.buffer, out_img.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           static_cast<uint32_t>(copies.size()), copies.data());
    TransitionImageLayout(cmd, out_img.image, mip_levels,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                          VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    bool ok = vk_->EndSingleTimeCommands(cmd);
    vk_->DestroyBuffer(staging);
    if (!ok && error_out) *error_out = "Failed uploading mipped RGBA8 texture";
    return ok;
}

bool PhotorealVulkanRenderer::UploadImageRgba32f(const float* rgba,
                                                 uint32_t width,
                                                 uint32_t height,
                                                 VulkanImage& out_img,
                                                 std::string* error_out) {
    VkDeviceSize total_bytes = static_cast<VkDeviceSize>(width) * height * 4 * sizeof(float);
    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VulkanBuffer staging{};
    if (!vk_->CreateBuffer(total_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_mem,
                           VramCategory::kTextures, staging, error_out)) {
        return false;
    }
    std::memcpy(staging.mapped, rgba, static_cast<size_t>(total_bytes));

    if (!vk_->CreateImage2D(width, height, VK_FORMAT_R32G32B32A32_SFLOAT,
                            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
                            VramCategory::kTextures, out_img, error_out)) {
        vk_->DestroyBuffer(staging);
        return false;
    }

    VkBufferImageCopy copy{};
    copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    copy.imageSubresource.mipLevel = 0;
    copy.imageSubresource.baseArrayLayer = 0;
    copy.imageSubresource.layerCount = 1;
    copy.imageExtent = {width, height, 1};

    VkCommandBuffer cmd = vk_->BeginSingleTimeCommands();
    TransitionImageLayout(cmd, out_img.image, 1,
                          VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          0, VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    vkCmdCopyBufferToImage(cmd, staging.buffer, out_img.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    TransitionImageLayout(cmd, out_img.image, 1,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                          VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    bool ok = vk_->EndSingleTimeCommands(cmd);
    vk_->DestroyBuffer(staging);
    if (!ok && error_out) *error_out = "Failed uploading RGBA32F HDRI image";
    return ok;
}

bool PhotorealVulkanRenderer::UploadBufferDeviceLocal(const void* data,
                                                      VkDeviceSize bytes,
                                                      VkBufferUsageFlags usage,
                                                      VramCategory category,
                                                      VulkanBuffer& dst,
                                                      std::string* error_out) {
    if (!vk_ || !vk_->IsInitialized()) {
        if (error_out) *error_out = "VulkanContext not initialized for DEVICE_LOCAL upload";
        return false;
    }
    const VkDeviceSize alloc_bytes = std::max<VkDeviceSize>(bytes, 16);
    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    VulkanBuffer staging{};
    if (!vk_->CreateBuffer(alloc_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_mem,
                           category, staging, error_out)) {
        return false;
    }
    if (data && bytes > 0) {
        std::memcpy(staging.mapped, data, static_cast<size_t>(bytes));
    } else {
        std::memset(staging.mapped, 0, static_cast<size_t>(alloc_bytes));
    }

    VulkanBuffer new_buf{};
    if (!vk_->CreateBuffer(alloc_bytes, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, category, new_buf, error_out)) {
        vk_->DestroyBuffer(staging);
        return false;
    }

    VkCommandBuffer cmd = vk_->BeginSingleTimeCommands();
    VkBufferCopy region{};
    region.srcOffset = 0;
    region.dstOffset = 0;
    region.size = alloc_bytes;
    vkCmdCopyBuffer(cmd, staging.buffer, new_buf.buffer, 1, &region);
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
    bool ok = vk_->EndSingleTimeCommands(cmd);
    vk_->DestroyBuffer(staging);
    if (!ok) {
        vk_->DestroyBuffer(new_buf);
        if (error_out) *error_out = "DEVICE_LOCAL buffer upload command failed";
        return false;
    }

    vk_->DestroyBuffer(dst);
    dst = new_buf;
    return true;
}

bool PhotorealVulkanRenderer::EnsureCachedRayLutBuffer(
    const std::string& cam_id,
    const std::shared_ptr<const RayDirectionLut>& lut,
    VkBuffer& out_vk_buf,
    std::string* error_out) {
    if (!lut || lut->rays.empty()) {
        out_vk_buf = dummy_ray_lut_buf_.buffer;
        if (error_out) *error_out = "Invalid null or empty RayDirectionLut";
        return false;
    }

    auto it = ray_lut_cache_.find(cam_id);
    if (it != ray_lut_cache_.end() &&
        it->second.buf.IsValid() &&
        it->second.lut_owner.lock() == lut &&
        it->second.lut_key == lut->key &&
        it->second.ray_count == lut->rays.size()) {
        it->second.lru_tick = ++ray_lut_lru_tick_;
        out_vk_buf = it->second.buf.buffer;
        return true;
    }

    // Evict least-recently-used cached ray LUT when over capacity.
    if (it == ray_lut_cache_.end() && ray_lut_cache_.size() >= kMaxCachedRayLuts) {
        auto victim = ray_lut_cache_.begin();
        for (auto cur = ray_lut_cache_.begin(); cur != ray_lut_cache_.end(); ++cur) {
            if (cur->second.lru_tick < victim->second.lru_tick) {
                victim = cur;
            }
        }
        DeferredDestroyItem item{};
        item.retire_serial = submit_serial_ + 1u;
        item.buffers.push_back(victim->second.buf);
        deferred_destroys_.push_back(std::move(item));
        victim->second.buf = {};
        ray_lut_cache_.erase(victim);
    }

    CachedRayLutBuffer& entry = ray_lut_cache_[cam_id];
    if (entry.buf.IsValid()) {
        DeferredDestroyItem item{};
        item.retire_serial = submit_serial_ + 1u;
        item.buffers.push_back(entry.buf);
        deferred_destroys_.push_back(std::move(item));
        entry.buf = {};
    }
    const VkDeviceSize lut_bytes = lut->rays.size() * sizeof(Vec4f);
    if (!UploadBufferDeviceLocal(lut->rays.data(), lut_bytes,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                 VramCategory::kRtAs, entry.buf, error_out)) {
        vk_->DestroyBuffer(entry.buf);
        ray_lut_cache_.erase(cam_id);
        out_vk_buf = dummy_ray_lut_buf_.buffer;
        return false;
    }
    entry.lut_owner = lut;
    entry.lut_key = lut->key;
    entry.ray_count = lut->rays.size();
    entry.lru_tick = ++ray_lut_lru_tick_;
    out_vk_buf = entry.buf.buffer;
    return true;
}

bool PhotorealVulkanRenderer::EnsureArenaBufferCapacity(VulkanBuffer& buf,
                                                        uint32_t& capacity_elems,
                                                        uint32_t elem_bytes,
                                                        uint32_t required_elems,
                                                        uint32_t active_high_water,
                                                        std::string* error_out) {
    if (buf.IsValid() && capacity_elems >= required_elems) {
        return true;
    }
    uint32_t new_cap = std::max<uint32_t>(capacity_elems == 0 ? 1024u : capacity_elems * 2u,
                                          required_elems);
    const VkBufferUsageFlags usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    VulkanBuffer new_buf{};
    if (!vk_->CreateBuffer(static_cast<VkDeviceSize>(new_cap) * elem_bytes, usage,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VramCategory::kMeshes,
                           new_buf, error_out)) {
        return false;
    }

    if (buf.IsValid() && active_high_water > 0) {
        const VkDeviceSize copy_bytes = static_cast<VkDeviceSize>(active_high_water) * elem_bytes;
        const uint32_t fslot = AcquireFrameSlot();
        VkCommandBuffer cmd = render_cmds_[fslot];
        if (!vk_->BeginCommandBuffer(cmd)) {
            vk_->DestroyBuffer(new_buf);
            if (error_out) *error_out = "Failed beginning arena grow command buffer";
            return false;
        }
        VkBufferCopy region{};
        region.size = copy_bytes;
        vkCmdCopyBuffer(cmd, buf.buffer, new_buf.buffer, 1, &region);
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
        if (!SubmitAndWaitSlot(fslot, error_out)) {
            vk_->DestroyBuffer(new_buf);
            return false;
        }
        DeferredDestroyItem item{};
        item.retire_serial = submit_serial_ + 1u;
        item.buffers.push_back(buf);
        deferred_destroys_.push_back(std::move(item));
    } else if (buf.IsValid()) {
        DeferredDestroyItem item{};
        item.retire_serial = submit_serial_ + 1u;
        item.buffers.push_back(buf);
        deferred_destroys_.push_back(std::move(item));
    }

    buf = new_buf;
    capacity_elems = new_cap;
    scene_desc_epoch_++;
    geometry_full_rebuild_count_++;
    return true;
}

bool PhotorealVulkanRenderer::EnsureHostCachedStaging(VulkanBuffer& buf,
                                                      VkDeviceSize required_bytes,
                                                      std::string* error_out) {
    required_bytes = std::max<VkDeviceSize>(required_bytes, 64u);
    if (buf.IsValid() && buf.size >= required_bytes) {
        return true;
    }
    if (buf.IsValid()) {
        DeferredDestroyItem item{};
        item.retire_serial = submit_serial_ + 1u;
        item.buffers.push_back(buf);
        deferred_destroys_.push_back(std::move(item));
        buf = {};
    }
    const VkMemoryPropertyFlags mem_flags =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
        VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    if (!vk_->CreateBuffer(required_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, mem_flags,
                           VramCategory::kOutputBuffers, buf, error_out)) {
        return false;
    }
    staging_alloc_count_++;
    return true;
}

void PhotorealVulkanRenderer::FlushDeferredDestroys(bool force_all) {
    if (!vk_ || !vk_->IsInitialized() || deferred_destroys_.empty()) return;
    VkDevice dev = vk_->Device();
    const auto& fn = vk_->ExtFunctions();
    auto it = deferred_destroys_.begin();
    while (it != deferred_destroys_.end()) {
        if (force_all || completed_serial_ >= it->retire_serial) {
            if (it->accel != VK_NULL_HANDLE && fn.vkDestroyAccelerationStructureKHR) {
                fn.vkDestroyAccelerationStructureKHR(dev, it->accel, nullptr);
            }
            for (auto& b : it->buffers) {
                vk_->DestroyBuffer(b);
            }
            for (auto& img : it->images) {
                vk_->DestroyImage(img);
            }
            for (auto& eb : it->exported_buffers) {
                VulkanExternalInterop::DestroyExportableBuffer(*vk_, eb);
            }
            if (!force_all) {
                if (it->vert_count > 0) vert_arena_.Free(it->vert_offset, it->vert_count);
                if (it->idx_count > 0) idx_arena_.Free(it->idx_offset, it->idx_count);
                if (it->tri_count > 0) tri_arena_.Free(it->tri_offset, it->tri_count);
            }
            it = deferred_destroys_.erase(it);
        } else {
            ++it;
        }
    }
}

void PhotorealVulkanRenderer::RetireRenderTargetsDeferred(RenderTargets& rt) {
    DeferredDestroyItem item{};
    item.retire_serial = submit_serial_ + 1u;
    auto push_img = [&](VulkanImage& img) {
        if (img.IsValid()) {
            item.images.push_back(img);
            img = {};
        }
    };
    push_img(rt.hdr_raw);
    push_img(rt.hdr_spec_raw);
    push_img(rt.hdr_ping);
    push_img(rt.hdr_pong);
    push_img(rt.bloom_h);
    push_img(rt.bloom_v);
    push_img(rt.svgf_variance_hist);
    push_img(rt.albedo);
    push_img(rt.normal_depth);
    push_img(rt.ids);
    push_img(rt.motion_vec);
    push_img(rt.spec_motion_vec);
    if (rt.out_packed_buf.IsValid()) {
        item.buffers.push_back(rt.out_packed_buf);
        rt.out_packed_buf = {};
    }
    if (rt.out_packed_export.IsValid()) {
        item.exported_buffers.push_back(rt.out_packed_export);
        rt.out_packed_export = {};
    }
    rt.width = 0;
    rt.height = 0;
    rt.lru_tick = 0;
    if (!item.images.empty() || !item.buffers.empty() || !item.exported_buffers.empty()) {
        deferred_destroys_.push_back(std::move(item));
    }
}

void PhotorealVulkanRenderer::RetireTemporalStateDeferred(CameraTemporalState& st) {
    DeferredDestroyItem item{};
    item.retire_serial = submit_serial_ + 1u;
    auto push_img = [&](VulkanImage& img) {
        if (img.IsValid()) {
            item.images.push_back(img);
            img = {};
        }
    };
    for (int i = 0; i < 2; ++i) {
        push_img(st.hdr[i]);
        push_img(st.spec_hdr[i]);
        push_img(st.moments[i]);
        push_img(st.normal_depth[i]);
        push_img(st.ids[i]);
        push_img(st.restir_reservoirs[i]);
    }
    if (!item.images.empty()) {
        deferred_destroys_.push_back(std::move(item));
    }
}

bool PhotorealVulkanRenderer::LoadPbrTextureLibrary(std::string* error_out) {
    tex_stats_ = {};
    tex_stats_.pbr_slots_total = kPbrTextureSlots;

    static const std::array<const char*, kPbrTextureSlots> kSlotDirs = {
        "materials/asphalt/Asphalt020L/r1",
        "materials/asphalt/ph_asphalt_02/r1",
        "materials/concrete/Concrete040/r1",
        "materials/concrete/ph_concrete_pavement/r1",
        "materials/concrete/Bricks075A/r1",
        "materials/concrete/ph_plastered_wall/r1",
        "materials/asphalt/Asphalt033/r1",
        "",  // Slot 7: procedural detail/fallback
    };

    auto supports_bc = [&](VkFormat fmt) -> bool {
        VkFormatProperties props{};
        vkGetPhysicalDeviceFormatProperties(vk_->PhysicalDevice(), fmt, &props);
        return (props.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0;
    };
    const bool use_bc = supports_bc(VK_FORMAT_BC7_SRGB_BLOCK) &&
                        supports_bc(VK_FORMAT_BC7_UNORM_BLOCK) &&
                        supports_bc(VK_FORMAT_BC5_UNORM_BLOCK);

    const std::filesystem::path cache_dir = std::filesystem::temp_directory_path() / "gs_sim_gstex_cache";
    if (use_bc) {
        std::error_code ec;
        std::filesystem::create_directories(cache_dir, ec);
    }

    static std::atomic<uint64_t> s_tmp_counter{0};

    auto fnv1a_64 = [](const std::string& s) -> uint64_t {
        uint64_t h = 14695981039346656037ull;
        for (unsigned char c : s) {
            h ^= static_cast<uint64_t>(c);
            h *= 1099511628211ull;
        }
        return h;
    };

    auto upload_gstex = [&](uint32_t slot, int channel_kind, const GsTexImage& img) -> bool {
        VkFormat vk_fmt = VK_FORMAT_BC7_UNORM_BLOCK;
        if (img.header.format == BcFormat::kBC7_SRGB) vk_fmt = VK_FORMAT_BC7_SRGB_BLOCK;
        else if (img.header.format == BcFormat::kBC5_UNORM) vk_fmt = VK_FORMAT_BC5_UNORM_BLOCK;

        std::vector<size_t> mip_offsets;
        mip_offsets.reserve(img.mips.size());
        for (const auto& m : img.mips) {
            mip_offsets.push_back(static_cast<size_t>(m.offset));
        }
        return UploadCompressedPbrSlot(slot, vk_fmt, img.header.width, img.header.height,
                                       img.header.mip_levels, img.payload, mip_offsets,
                                       channel_kind, error_out);
    };

    auto load_map = [&](uint32_t slot, const char* map_name, VulkanImage& dst_img,
                        uint32_t& loaded_counter, int channel_kind) -> bool {
        const BcFormat bc_fmt = (channel_kind == 0) ? BcFormat::kBC7_SRGB
                              : (channel_kind == 1) ? BcFormat::kBC5_UNORM
                                                    : BcFormat::kBC7_UNORM;

        std::string resolved;
        if (kSlotDirs[slot][0] != '\0') {
            resolved = ResolveTextureStem(asset_library_dir_,
                                          std::string(kSlotDirs[slot]) + "/" + map_name);
        }
        if (!resolved.empty()) {
            if (use_bc) {
                std::error_code ec;
                const std::string canon_path = std::filesystem::weakly_canonical(resolved, ec).string();
                const auto fsize = std::filesystem::file_size(resolved, ec);
                const auto ftime = std::filesystem::last_write_time(resolved, ec).time_since_epoch().count();
                std::ostringstream key_ss;
                key_ss << (canon_path.empty() ? resolved : canon_path)
                       << "|" << fsize << "|" << ftime << "|" << static_cast<uint32_t>(bc_fmt);
                std::ostringstream name_ss;
                name_ss << "s" << slot << "_" << map_name << "_" << std::hex << fnv1a_64(key_ss.str()) << ".gstex";
                const std::filesystem::path cache_file = cache_dir / name_ss.str();

                GsTexImage gstex;
                if (std::filesystem::is_regular_file(cache_file, ec) &&
                    LoadGsTex(cache_file.string(), gstex, nullptr) &&
                    gstex.header.format == bc_fmt) {
                    if (!upload_gstex(slot, channel_kind, gstex)) return false;
                    loaded_counter++;
                    return true;
                }

                int w = 0, h = 0, ch = 0;
                unsigned char* pixels = stbi_load(resolved.c_str(), &w, &h, &ch, 4);
                if (pixels && w > 0 && h > 0) {
                    bool encoded = EncodeRgbaToGsTex(pixels, static_cast<uint32_t>(w),
                                                     static_cast<uint32_t>(h), bc_fmt, gstex, true);
                    stbi_image_free(pixels);
                    if (encoded) {
                        const uint64_t seq = s_tmp_counter.fetch_add(1u, std::memory_order_relaxed);
                        std::ostringstream tmp_ss;
                        tmp_ss << cache_file.string() << ".tmp." << static_cast<long>(getpid()) << "." << seq;
                        const std::filesystem::path tmp_cache(tmp_ss.str());
                        if (SaveGsTex(tmp_cache.string(), gstex, nullptr)) {
                            std::filesystem::rename(tmp_cache, cache_file, ec);
                            if (ec) {
                                std::error_code rm_ec;
                                std::filesystem::remove(tmp_cache, rm_ec);
                            }
                        }
                        if (!upload_gstex(slot, channel_kind, gstex)) return false;
                        loaded_counter++;
                        return true;
                    }
                } else if (pixels) {
                    stbi_image_free(pixels);
                }
            } else {
                int w = 0, h = 0, ch = 0;
                unsigned char* pixels = stbi_load(resolved.c_str(), &w, &h, &ch, 4);
                if (pixels && w > 0 && h > 0) {
                    bool ok = UploadImageRgba8Mipped(pixels, static_cast<uint32_t>(w),
                                                     static_cast<uint32_t>(h), dst_img, error_out,
                                                     channel_kind);
                    stbi_image_free(pixels);
                    if (!ok) return false;
                    loaded_counter++;
                    tex_stats_.max_pbr_texture_width = std::max(tex_stats_.max_pbr_texture_width,
                                                                static_cast<uint32_t>(w));
                    tex_stats_.max_pbr_texture_height = std::max(tex_stats_.max_pbr_texture_height,
                                                                 static_cast<uint32_t>(h));
                    return true;
                }
                if (pixels) stbi_image_free(pixels);
            }
        }

        // Graceful procedural fallback when CC0 asset file is absent.
        constexpr uint32_t kFb = 64;
        std::vector<uint8_t> fb;
        if (channel_kind == 0) GenerateFallbackBaseColor(slot, kFb, kFb, fb);
        else if (channel_kind == 1) GenerateFallbackNormal(kFb, kFb, fb);
        else GenerateFallbackRoughness(slot, kFb, kFb, fb);

        if (use_bc) {
            GsTexImage gstex;
            if (EncodeRgbaToGsTex(fb.data(), kFb, kFb, bc_fmt, gstex, true)) {
                return upload_gstex(slot, channel_kind, gstex);
            }
        }
        return UploadImageRgba8Mipped(fb.data(), kFb, kFb, dst_img, error_out, channel_kind);
    };

    for (uint32_t s = 0; s < kPbrTextureSlots; ++s) {
        if (!load_map(s, "BaseColor", tex_base_[s], tex_stats_.pbr_base_loaded_from_disk, 0) ||
            !load_map(s, "Normal", tex_normal_[s], tex_stats_.pbr_normal_loaded_from_disk, 1) ||
            !load_map(s, "Roughness", tex_rough_[s], tex_stats_.pbr_rough_loaded_from_disk, 2)) {
            return false;
        }
    }
    return true;
}

bool PhotorealVulkanRenderer::LoadHdriTexture(const std::string& hdr_path, std::string* error_out) {
    std::string candidate = hdr_path;
    std::error_code ec;
    if ((candidate.empty() || !std::filesystem::is_regular_file(candidate, ec)) &&
        !asset_library_dir_.empty()) {
        candidate = (std::filesystem::path(asset_library_dir_) /
                     "hdri/sky_sunny_partly_cloudy/r1/sky_sunny_partly_cloudy.hdr").string();
    }

    if (!candidate.empty() && std::filesystem::is_regular_file(candidate, ec)) {
        int w = 0, h = 0, ch = 0;
        float* pixels = stbi_loadf(candidate.c_str(), &w, &h, &ch, 4);
        if (pixels && w > 0 && h > 0) {
            size_t count = static_cast<size_t>(w) * h;
            for (size_t i = 0; i < count; ++i) {
                for (int c = 0; c < 3; ++c) {
                    float v = pixels[i * 4 + c];
                    if (!std::isfinite(v) || v < 0.0f) v = 0.0f;
                    pixels[i * 4 + c] = std::min(v, 60.0f);
                }
                pixels[i * 4 + 3] = 1.0f;
            }

            // Compute average upper-horizon color just above z=0 (v in [0.44, 0.49]) so lower
            // hemisphere (z < 0) fades smoothly to a mood-matched dark urban ground bounce
            // for both photoreal_pt.comp and ddgi_update.comp with zero horizon artifacts.
            const int y_h0 = std::clamp(static_cast<int>(h * 0.44f), 0, h - 1);
            const int y_h1 = std::clamp(static_cast<int>(h * 0.49f), y_h0, h - 1);
            const int y_ring = std::clamp(static_cast<int>(h * 0.485f), 0, h - 1);
            std::array<double, 3> hor_sum{0.0, 0.0, 0.0};
            uint64_t hor_cnt = 0;
            for (int y = y_h0; y <= y_h1; ++y) {
                for (int x = 0; x < w; ++x) {
                    size_t idx = (static_cast<size_t>(y) * w + x) * 4;
                    hor_sum[0] += std::min(pixels[idx + 0], 6.0f);
                    hor_sum[1] += std::min(pixels[idx + 1], 6.0f);
                    hor_sum[2] += std::min(pixels[idx + 2], 6.0f);
                    hor_cnt++;
                }
            }
            const float inv_hor = (hor_cnt > 0) ? static_cast<float>(1.0 / static_cast<double>(hor_cnt)) : 0.0f;
            const std::array<float, 3> hor_avg{
                static_cast<float>(hor_sum[0]) * inv_hor,
                static_cast<float>(hor_sum[1]) * inv_hor,
                static_cast<float>(hor_sum[2]) * inv_hor,
            };

            for (int y = 0; y < h; ++y) {
                float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
                float cos_z = std::cos(v * kPiF);
                if (cos_z >= 0.02f) continue;
                float t = std::clamp((0.02f - cos_z) / 0.16f, 0.0f, 1.0f);
                t = t * t * (3.0f - 2.0f * t);
                for (int x = 0; x < w; ++x) {
                    size_t idx = (static_cast<size_t>(y) * w + x) * 4;
                    size_t ridx = (static_cast<size_t>(y_ring) * w + x) * 4;
                    for (int c = 0; c < 3; ++c) {
                        float ring_c = std::min(pixels[ridx + c], 4.0f);
                        float tint = 0.5f * ring_c + 0.5f * hor_avg[c];
                        float scale = (c == 2) ? 0.11f : 0.10f;
                        float ground_c = tint * scale;
                        pixels[idx + c] = pixels[idx + c] * (1.0f - t) + ground_c * t;
                    }
                }
            }

            bool ok = UploadImageRgba32f(pixels, static_cast<uint32_t>(w),
                                         static_cast<uint32_t>(h), tex_hdri_, error_out);
            stbi_image_free(pixels);
            if (!ok) return false;
            tex_stats_.hdri_loaded_from_disk = true;
            tex_stats_.hdri_width = static_cast<uint32_t>(w);
            tex_stats_.hdri_height = static_cast<uint32_t>(h);
            tex_stats_.active_hdri_path = candidate;
            return true;
        }
        if (pixels) stbi_image_free(pixels);
    }

    // Procedural HDR sky fallback.
    constexpr uint32_t kW = 256, kH = 128;
    std::vector<float> fb;
    GenerateFallbackHdriSky(kW, kH, fb);
    if (!UploadImageRgba32f(fb.data(), kW, kH, tex_hdri_, error_out)) {
        return false;
    }
    tex_stats_.hdri_loaded_from_disk = false;
    tex_stats_.hdri_width = kW;
    tex_stats_.hdri_height = kH;
    tex_stats_.active_hdri_path = "";
    return true;
}

bool PhotorealVulkanRenderer::CreatePipelines(const std::string& spv_dir, std::string* error_out) {
    VkDevice dev = vk_->Device();
    std::string dir = spv_dir.empty() ? DefaultSpvDir() : spv_dir;

    auto create_compute_pipe = [&](const std::string& filename, VkPipelineLayout layout,
                                   VkPipeline& out_pipe) -> bool {
        VkShaderModule mod = vk_->LoadShaderModule(dir + "/" + filename, error_out);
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
            if (error_out) *error_out = "vkCreateComputePipelines failed for " + filename;
            return false;
        }
        return true;
    };

    // 1. DDGI descriptor set layout & pipeline (bindings 0..10: +PbrMaterialBuffer, +bindless_tex[256], +AnalyticLightBuffer).
    std::array<VkDescriptorSetLayoutBinding, 11> ddgi_b{};
    ddgi_b[0] = {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    ddgi_b[1] = {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    ddgi_b[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    ddgi_b[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    ddgi_b[4] = {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    ddgi_b[5] = {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    ddgi_b[6] = {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    ddgi_b[7] = {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    ddgi_b[8] = {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    ddgi_b[9] = {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxBindlessTextures, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    ddgi_b[10] = {10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};

    std::array<VkDescriptorBindingFlags, 11> ddgi_flags{};
    VkDescriptorSetLayoutBindingFlagsCreateInfo ddgi_flags_ci{};
    ddgi_flags_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
    ddgi_flags_ci.bindingCount = static_cast<uint32_t>(ddgi_flags.size());
    ddgi_flags_ci.pBindingFlags = ddgi_flags.data();

    VkDescriptorSetLayoutCreateInfo dsl_ci{};
    dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl_ci.bindingCount = static_cast<uint32_t>(ddgi_b.size());
    dsl_ci.pBindings = ddgi_b.data();
    if (vk_->Capabilities().descriptor_indexing) {
        ddgi_flags[9] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
        dsl_ci.pNext = &ddgi_flags_ci;
    }
    if (vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &ddgi_dsl_) != VK_SUCCESS) {
        if (error_out) *error_out = "Failed to create DDGI descriptor set layout";
        return false;
    }
    dsl_ci.pNext = nullptr;
    VkPipelineLayoutCreateInfo pl_ci{};
    pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount = 1;
    pl_ci.pSetLayouts = &ddgi_dsl_;
    if (vkCreatePipelineLayout(dev, &pl_ci, nullptr, &ddgi_pipe_layout_) != VK_SUCCESS) {
        if (error_out) *error_out = "Failed to create DDGI pipeline layout";
        return false;
    }
    if (!create_compute_pipe("ddgi_update.comp.spv", ddgi_pipe_layout_, ddgi_pipe_)) {
        return false;
    }

    // 2. Photoreal Path Tracer descriptor set layout & pipeline (bindings 0..26).
    std::array<VkDescriptorSetLayoutBinding, 27> pt_b{};
    pt_b[0] = {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    pt_b[1] = {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    for (uint32_t b = 2; b <= 7; ++b) {
        pt_b[b] = {b, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    pt_b[8] = {8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxBindlessTextures, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    pt_b[9] = {9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    pt_b[10] = {10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    pt_b[11] = {11, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    for (uint32_t b = 12; b <= 16; ++b) {
        pt_b[b] = {b, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    for (uint32_t b = 17; b <= 22; ++b) {
        pt_b[b] = {b, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    for (uint32_t b = 23; b <= 26; ++b) {
        pt_b[b] = {b, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }

    std::array<VkDescriptorBindingFlags, 27> pt_flags{};
    VkDescriptorSetLayoutBindingFlagsCreateInfo pt_flags_ci{};
    pt_flags_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
    pt_flags_ci.bindingCount = static_cast<uint32_t>(pt_flags.size());
    pt_flags_ci.pBindingFlags = pt_flags.data();
    if (vk_->Capabilities().descriptor_indexing) {
        pt_flags[8] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
        dsl_ci.pNext = &pt_flags_ci;
    }

    dsl_ci.bindingCount = static_cast<uint32_t>(pt_b.size());
    dsl_ci.pBindings = pt_b.data();
    if (vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &pt_dsl_) != VK_SUCCESS) {
        if (error_out) *error_out = "Failed to create photoreal_pt descriptor set layout";
        return false;
    }
    dsl_ci.pNext = nullptr;
    pl_ci.pSetLayouts = &pt_dsl_;
    pl_ci.pushConstantRangeCount = 0;
    pl_ci.pPushConstantRanges = nullptr;
    if (vkCreatePipelineLayout(dev, &pl_ci, nullptr, &pt_pipe_layout_) != VK_SUCCESS) {
        if (error_out) *error_out = "Failed to create photoreal_pt pipeline layout";
        return false;
    }
    if (!create_compute_pipe("photoreal_pt.comp.spv", pt_pipe_layout_, pt_pipe_)) {
        return false;
    }

    // 3. SHaRC Resolve & Aging descriptor set layout & pipeline (bindings 0..1 + push constants).
    std::array<VkDescriptorSetLayoutBinding, 2> sharc_b{};
    sharc_b[0] = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    sharc_b[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    dsl_ci.bindingCount = static_cast<uint32_t>(sharc_b.size());
    dsl_ci.pBindings = sharc_b.data();
    if (vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &sharc_resolve_dsl_) != VK_SUCCESS) {
        if (error_out) *error_out = "Failed to create sharc_resolve descriptor set layout";
        return false;
    }
    VkPushConstantRange sharc_pc_range{};
    sharc_pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    sharc_pc_range.offset = 0;
    sharc_pc_range.size = sizeof(GpuSharcResolvePush);
    pl_ci.pSetLayouts = &sharc_resolve_dsl_;
    pl_ci.pushConstantRangeCount = 1;
    pl_ci.pPushConstantRanges = &sharc_pc_range;
    if (vkCreatePipelineLayout(dev, &pl_ci, nullptr, &sharc_resolve_pipe_layout_) != VK_SUCCESS) {
        if (error_out) *error_out = "Failed to create sharc_resolve pipeline layout";
        return false;
    }
    if (!create_compute_pipe("sharc_resolve.comp.spv", sharc_resolve_pipe_layout_, sharc_resolve_pipe_)) {
        return false;
    }

    // 4. SVGF Temporal Accumulation descriptor set layout & pipeline (bindings 0..16 + push constants).
    std::array<VkDescriptorSetLayoutBinding, 17> svgf_b{};
    for (uint32_t b = 0; b < 17; ++b) {
        svgf_b[b] = {b, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    dsl_ci.bindingCount = static_cast<uint32_t>(svgf_b.size());
    dsl_ci.pBindings = svgf_b.data();
    if (vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &svgf_dsl_) != VK_SUCCESS) {
        if (error_out) *error_out = "Failed to create svgf_temporal descriptor set layout";
        return false;
    }
    VkPushConstantRange svgf_pc_range{};
    svgf_pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    svgf_pc_range.offset = 0;
    svgf_pc_range.size = sizeof(GpuSvgfPush);
    pl_ci.pSetLayouts = &svgf_dsl_;
    pl_ci.pushConstantRangeCount = 1;
    pl_ci.pPushConstantRanges = &svgf_pc_range;
    if (vkCreatePipelineLayout(dev, &pl_ci, nullptr, &svgf_pipe_layout_) != VK_SUCCESS) {
        if (error_out) *error_out = "Failed to create svgf_temporal pipeline layout";
        return false;
    }
    if (!create_compute_pipe("svgf_temporal.comp.spv", svgf_pipe_layout_, svgf_pipe_)) {
        return false;
    }

    // 5. Denoiser + Bloom + ACES Sim2Real ISP descriptor set layout & pipeline (bindings 0..10 + push constants).
    //    Binding 6 = packed output SSBO, binding 8 = split spec HDR image, binding 9 = GPU AE stats SSBO,
    //    binding 10 = Sim2Real ISP UBO.
    std::array<VkDescriptorSetLayoutBinding, 11> dn_b{};
    for (uint32_t b = 0; b < 11; ++b) {
        VkDescriptorType dtype = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        if (b == 6u || b == 9u) dtype = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        else if (b == 10u) dtype = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        dn_b[b] = {b, dtype, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    dsl_ci.bindingCount = static_cast<uint32_t>(dn_b.size());
    dsl_ci.pBindings = dn_b.data();
    if (vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &denoise_dsl_) != VK_SUCCESS) {
        if (error_out) *error_out = "Failed to create denoise_isp descriptor set layout";
        return false;
    }
    VkPushConstantRange pc_range{};
    pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pc_range.offset = 0;
    pc_range.size = sizeof(GpuDenoisePush);
    pl_ci.pSetLayouts = &denoise_dsl_;
    pl_ci.pushConstantRangeCount = 1;
    pl_ci.pPushConstantRanges = &pc_range;
    if (vkCreatePipelineLayout(dev, &pl_ci, nullptr, &denoise_pipe_layout_) != VK_SUCCESS) {
        if (error_out) *error_out = "Failed to create denoise_isp pipeline layout";
        return false;
    }
    if (!create_compute_pipe("denoise_isp.comp.spv", denoise_pipe_layout_, denoise_pipe_)) {
        return false;
    }

    // 6. Shared Descriptor Pool & Cached Per-[Frame][Slot][Parity] Sets (0 steady-state updates).
    constexpr uint32_t kPtSets = kMaxFramesInFlight * kMaxBatchedSuiteCameras * 2u;
    constexpr uint32_t kSvgfSets = kMaxBatchedSuiteCameras * 2u;
    constexpr uint32_t kDenoiseSets = kMaxFramesInFlight * kMaxBatchedSuiteCameras * 2u * 6u;

    std::array<VkDescriptorPoolSize, 5> pool_sizes{};
    pool_sizes[0] = {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, kPtSets + 4u};
    pool_sizes[1] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kPtSets + kDenoiseSets + 4u};
    pool_sizes[2] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kPtSets * 14u + kDenoiseSets * 2u + 32u};
    pool_sizes[3] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                     (kPtSets + 1u) * (kMaxBindlessTextures + 2u) + 16u};
    pool_sizes[4] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                     kPtSets * 9u + kSvgfSets * 17u + kDenoiseSets * 8u + 64u};

    VkDescriptorPoolCreateInfo dp_ci{};
    dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_ci.maxSets = kPtSets + kSvgfSets + kDenoiseSets + 8u;
    dp_ci.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
    dp_ci.pPoolSizes = pool_sizes.data();
    if (vkCreateDescriptorPool(dev, &dp_ci, nullptr, &desc_pool_) != VK_SUCCESS) {
        if (error_out) *error_out = "Failed to create photoreal descriptor pool";
        return false;
    }

    auto alloc_ds = [&](VkDescriptorSetLayout layout, VkDescriptorSet& out_ds) -> bool {
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = desc_pool_;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &layout;
        return vkAllocateDescriptorSets(dev, &ai, &out_ds) == VK_SUCCESS;
    };

    if (!alloc_ds(ddgi_dsl_, ddgi_ds_) || !alloc_ds(sharc_resolve_dsl_, sharc_resolve_ds_)) {
        if (error_out) *error_out = "Failed to allocate DDGI/SHaRC descriptor sets";
        return false;
    }
    for (uint32_t s = 0; s < kMaxBatchedSuiteCameras; ++s) {
        for (uint32_t p = 0; p < 2u; ++p) {
            if (!alloc_ds(svgf_dsl_, svgf_ds_slots_[s][p])) {
                if (error_out) *error_out = "Failed to allocate cached SVGF descriptor sets";
                return false;
            }
            svgf_ds_cache_[s][p] = {};
        }
    }
    for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
        for (uint32_t s = 0; s < kMaxBatchedSuiteCameras; ++s) {
            for (uint32_t p = 0; p < 2u; ++p) {
                if (!alloc_ds(pt_dsl_, pt_ds_slots_[f][s][p])) {
                    if (error_out) *error_out = "Failed to allocate cached PT descriptor sets";
                    return false;
                }
                pt_ds_cache_[f][s][p] = {};
                for (auto& ds : denoise_ds_slots_[f][s][p]) {
                    if (!alloc_ds(denoise_dsl_, ds)) {
                        if (error_out) *error_out = "Failed to allocate cached denoise_isp descriptor sets";
                        return false;
                    }
                }
                denoise_ds_cache_[f][s][p] = {};
            }
        }
    }
    ddgi_ds_scene_epoch_ = 0u;
    return true;
}

bool PhotorealVulkanRenderer::SetEnvironment(const PhotorealEnvConfig& env, std::string* error_out) {
    std::string prev_hdri = tex_stats_.active_hdri_path;
    env_ = env;
    analytic_lights_dirty_ = true;
    if (env_.sun_dir.LengthSq() > 1e-8f) {
        env_.sun_dir = env_.sun_dir.Normalized();
    } else {
        env_.sun_dir = Vec3f{0.42f, 0.28f, 0.86f}.Normalized();
    }

    std::string desired_hdri = env_.hdri_path;
    if (desired_hdri.empty() && !asset_library_dir_.empty()) {
        desired_hdri = (std::filesystem::path(asset_library_dir_) /
                        "hdri/sky_sunny_partly_cloudy/r1/sky_sunny_partly_cloudy.hdr").string();
    }
    if (initialized_ && !desired_hdri.empty() && desired_hdri != prev_hdri) {
        // Zero-stall HDRI swap: retire old HDRI image via deferred destruction queue.
        VulkanImage old_hdri = tex_hdri_;
        tex_hdri_ = {};
        if (!LoadHdriTexture(desired_hdri, error_out)) {
            tex_hdri_ = old_hdri;
            return false;
        }
        if (old_hdri.IsValid()) {
            DeferredDestroyItem item{};
            item.retire_serial = submit_serial_ + 1u;
            item.images.push_back(old_hdri);
            deferred_destroys_.push_back(std::move(item));
        }
        scene_desc_epoch_++;
    }
    analytic_lights_dirty_ = true;
    // Environment lighting / weather changed -> invalidate DDGI, SHaRC, and per-camera SVGF/ReSTIR history.
    ddgi_valid_ = false;
    ddgi_scroll_offset_ = {};
    ddgi_last_updated_scene_epoch_ = UINT64_MAX;
    sharc_dirty_reset_ = true;
    sharc_last_aged_sim_time_ns_ = -2;
    sharc_last_aged_scene_epoch_ = UINT64_MAX;
    sharc_last_aged_frame_index_ = UINT32_MAX;
    sharc_last_aged_cam_id_.clear();
    TemporalResetRequest req{};
    req.event = TemporalResetEvent::kAbruptWeatherChange;
    temporal_mgr_.HandleEvent(req);
    for (auto& kv : camera_temporal_states_) {
        kv.second.has_valid_history = false;
        kv.second.has_valid_restir = false;
        kv.second.frame_count = 0;
        kv.second.ae_initialized = false;
        kv.second.adapted_exposure = env_.exposure;
    }
    camera_ae_exposure_.clear();
    return true;
}

void PhotorealVulkanRenderer::SetPbrSlotOrmPacked(uint32_t slot, bool is_orm) {
    if (slot >= kPbrTextureSlots) return;
    if (is_orm) rough_orm_mask_ |= (1u << slot);
    else rough_orm_mask_ &= ~(1u << slot);
}

void PhotorealVulkanRenderer::SetAnalyticLights(const std::vector<PhotorealAnalyticLight>& lights) {
    user_analytic_lights_ = lights;
    analytic_lights_dirty_ = true;
    if (initialized_) {
        SyncAnalyticLightsBuffer(nullptr);
    }
}

void PhotorealVulkanRenderer::ClearAnalyticLights() {
    user_analytic_lights_.clear();
    analytic_lights_dirty_ = true;
    if (initialized_) {
        SyncAnalyticLightsBuffer(nullptr);
    }
}

void PhotorealVulkanRenderer::SetAutoGenerateVehicleLights(bool enable) {
    if (auto_generate_lights_ != enable) {
        auto_generate_lights_ = enable;
        analytic_lights_dirty_ = true;
        if (initialized_) {
            SyncAnalyticLightsBuffer(nullptr);
        }
    }
}

bool PhotorealVulkanRenderer::SyncAnalyticLightsBuffer(std::string* error_out) {
    if (!analytic_lights_dirty_) {
        return true;
    }
    std::vector<GpuAnalyticLight> gpu_lights;
    const size_t auto_n = auto_generate_lights_ ? auto_analytic_lights_.size() : 0u;
    gpu_lights.reserve(user_analytic_lights_.size() + auto_n);

    for (const auto& l : user_analytic_lights_) {
        if (l.intensity > 1e-4f && l.range_m > 0.1f) {
            gpu_lights.push_back(PackAnalyticLight(l));
        }
    }
    const bool low_light_env =
        (env_.preset == PhotorealEnvPreset::kNightRain ||
         env_.preset == PhotorealEnvPreset::kSunsetGolden ||
         env_.sun_irradiance < 1.5f);
    if (auto_generate_lights_ && low_light_env) {
        const float boost = std::max(env_.emissive_boost, 0.25f);
        for (const auto& l : auto_analytic_lights_) {
            PhotorealAnalyticLight scaled = l;
            scaled.intensity *= boost;
            if (scaled.intensity > 1e-4f && scaled.range_m > 0.1f) {
                gpu_lights.push_back(PackAnalyticLight(scaled));
            }
        }
    }

    active_analytic_light_count_ = static_cast<uint32_t>(gpu_lights.size());
    const VkDeviceSize needed_bytes = std::max<VkDeviceSize>(
        static_cast<VkDeviceSize>(gpu_lights.size()) * sizeof(GpuAnalyticLight),
        sizeof(GpuAnalyticLight));
    if (analytic_light_buf_.size < needed_bytes) {
        if (analytic_light_buf_.IsValid()) {
            DeferredDestroyItem item{};
            item.retire_serial = submit_serial_ + 1u;
            item.buffers.push_back(analytic_light_buf_);
            deferred_destroys_.push_back(std::move(item));
            analytic_light_buf_ = {};
        }
        const VkMemoryPropertyFlags host_mem =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const VkDeviceSize alloc_bytes = std::max<VkDeviceSize>(needed_bytes * 2u, sizeof(GpuAnalyticLight) * 64u);
        if (!vk_->CreateBuffer(alloc_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                               VramCategory::kLightingDenoise, analytic_light_buf_, error_out)) {
            return false;
        }
        scene_desc_epoch_++;
    }
    if (!gpu_lights.empty()) {
        std::memcpy(analytic_light_buf_.mapped, gpu_lights.data(),
                    gpu_lights.size() * sizeof(GpuAnalyticLight));
    }
    analytic_lights_dirty_ = false;
    return true;
}

bool PhotorealVulkanRenderer::BuildBlasEntry(const PhotorealMeshInput& mesh,
                                             BlasEntry& out_entry,
                                             std::string* error_out) {
    const auto& g = mesh.geometry;
    if (g.vertices.empty() || g.indices.size() < 3 || (g.indices.size() % 3) != 0) {
        if (error_out) *error_out = "Invalid mesh geometry for photoreal BLAS";
        return false;
    }

    const size_t vcount = g.vertices.size();
    const size_t tcount = g.indices.size() / 3;

    // Compute per-vertex smooth tangents from triangle UVs + positions.
    std::vector<Vec3f> tan1(vcount, Vec3f{0.0f, 0.0f, 0.0f});
    std::vector<Vec3f> tan2(vcount, Vec3f{0.0f, 0.0f, 0.0f});
    for (size_t t = 0; t < tcount; ++t) {
        uint32_t i0 = g.indices[t * 3 + 0];
        uint32_t i1 = g.indices[t * 3 + 1];
        uint32_t i2 = g.indices[t * 3 + 2];
        if (i0 >= vcount || i1 >= vcount || i2 >= vcount) {
            if (error_out) *error_out = "Mesh index out of vertex bounds";
            return false;
        }
        const Vec3f& p0 = g.vertices[i0].position;
        const Vec3f& p1 = g.vertices[i1].position;
        const Vec3f& p2 = g.vertices[i2].position;
        const Vec2f& w0 = g.vertices[i0].uv;
        const Vec2f& w1 = g.vertices[i1].uv;
        const Vec2f& w2 = g.vertices[i2].uv;

        Vec3f e1 = p1 - p0;
        Vec3f e2 = p2 - p0;
        float x1 = w1.x - w0.x, x2 = w2.x - w0.x;
        float y1 = w1.y - w0.y, y2 = w2.y - w0.y;
        float det = x1 * y2 - x2 * y1;
        if (std::abs(det) > 1e-8f) {
            float r = 1.0f / det;
            Vec3f sdir{(y2 * e1.x - y1 * e2.x) * r,
                       (y2 * e1.y - y1 * e2.y) * r,
                       (y2 * e1.z - y1 * e2.z) * r};
            Vec3f tdir{(x1 * e2.x - x2 * e1.x) * r,
                       (x1 * e2.y - x2 * e1.y) * r,
                       (x1 * e2.z - x2 * e1.z) * r};
            tan1[i0] += sdir; tan1[i1] += sdir; tan1[i2] += sdir;
            tan2[i0] += tdir; tan2[i1] += tdir; tan2[i2] += tdir;
        }
    }

    out_entry.mesh_id = mesh.mesh_id;
    out_entry.geom_hash = HashMeshGeometry(g) ^
                          (static_cast<uint64_t>(mesh.materials.size()) * 0x9e3779b97f4a7c15ULL) ^
                          (g.has_vertex_color ? 0x517cc1b727220a95ULL : 0ULL);
    out_entry.host_verts.resize(vcount);
    std::vector<Vec4f> blas_pos(vcount);
    Vec3f bmin{std::numeric_limits<float>::max(),
               std::numeric_limits<float>::max(),
               std::numeric_limits<float>::max()};
    Vec3f bmax{std::numeric_limits<float>::lowest(),
               std::numeric_limits<float>::lowest(),
               std::numeric_limits<float>::lowest()};
    for (size_t i = 0; i < vcount; ++i) {
        const auto& v = g.vertices[i];
        bmin.x = std::min(bmin.x, v.position.x);
        bmin.y = std::min(bmin.y, v.position.y);
        bmin.z = std::min(bmin.z, v.position.z);
        bmax.x = std::max(bmax.x, v.position.x);
        bmax.y = std::max(bmax.y, v.position.y);
        bmax.z = std::max(bmax.z, v.position.z);

        Vec3f n = (v.normal.LengthSq() > 1e-8f) ? v.normal.Normalized() : Vec3f{0.0f, 0.0f, 1.0f};
        Vec3f t = tan1[i] - n * n.Dot(tan1[i]);
        float hand = 1.0f;
        if (t.LengthSq() > 1e-8f) {
            t = t.Normalized();
            hand = (n.Cross(t).Dot(tan2[i]) < 0.0f) ? -1.0f : 1.0f;
        } else {
            Vec3f up = (std::abs(n.z) < 0.99f) ? Vec3f{0.0f, 0.0f, 1.0f} : Vec3f{1.0f, 0.0f, 0.0f};
            t = up.Cross(n).Normalized();
        }
        out_entry.host_verts[i].pos_u = {v.position.x, v.position.y, v.position.z, v.uv.x};
        out_entry.host_verts[i].norm_v = {n.x, n.y, n.z, v.uv.y};
        out_entry.host_verts[i].tangent_w = {t.x, t.y, t.z, hand};
        out_entry.host_verts[i].color = {v.color.x, v.color.y, v.color.z, v.color.w};
        blas_pos[i] = {v.position.x, v.position.y, v.position.z, 0.0f};
    }
    out_entry.local_aabb_min = bmin;
    out_entry.local_aabb_max = bmax;

    // Register per-asset glTF 2.0 PBR materials into the dynamic bindless material table,
    // tracking ownership so UnloadUnusedMeshes recycles material & texture slots cleanly.
    std::vector<uint32_t> gltf_mat_ids;
    out_entry.owned_dyn_material_ids.clear();
    bool has_alpha_mask = false;
    if (!mesh.materials.empty()) {
        gltf_mat_ids.reserve(mesh.materials.size());
        for (const auto& mat : mesh.materials) {
            const bool has_pbr_tex = mat.base_color_tex.IsValid() || mat.normal_tex.IsValid() ||
                                     mat.orm_tex.IsValid() || mat.emissive_tex.IsValid();
            const float em_sum = mat.emissive_factor[0] + mat.emissive_factor[1] + mat.emissive_factor[2];
            const bool has_optical = (mat.alpha_mode != AlphaMode::kOpaque) ||
                                     (mat.transmission_factor > 0.05f) ||
                                     (mat.subsurface_factor > 0.01f) ||
                                     (em_sum > 0.01f);
            if (has_pbr_tex || has_optical) {
                uint32_t dyn_id = RegisterPbrMaterial(mat);
                gltf_mat_ids.push_back(dyn_id);
                if (dyn_id >= kDynamicMaterialBase) {
                    out_entry.owned_dyn_material_ids.push_back(dyn_id);
                    if (mat.alpha_mode == AlphaMode::kMask) {
                        has_alpha_mask = true;
                    }
                }
            } else if (mat.name == "mat_asphalt_patch") {
                gltf_mat_ids.push_back(24u);
            } else if (mat.name == "mat_crack_tar") {
                gltf_mat_ids.push_back(25u);
            } else if (mat.name == "mat_manhole_iron") {
                gltf_mat_ids.push_back(26u);
            } else if (mat.name == "mat_storm_drain") {
                gltf_mat_ids.push_back(27u);
            } else if (mat.name == "mat_asphalt_road") {
                gltf_mat_ids.push_back(1u);
            } else if (mat.name == "mat_sidewalk_concrete" || mat.name == "mat_curb_stone") {
                gltf_mat_ids.push_back(2u);
            } else {
                gltf_mat_ids.push_back(0u);
            }
        }
    }
    out_entry.has_alpha_mask = has_alpha_mask;

    out_entry.host_indices = g.indices;
    out_entry.host_tris.resize(tcount);

    // Automatically extract compact emissive luminaire anchors (headlights=9, taillights=10,
    // traffic signals=19/20, warm streetlights=21) per (mat_id, left/right side) for ReSTIR DI.
    struct LightClusterAccum {
        Vec3f pos_sum{0.0f, 0.0f, 0.0f};
        Vec3f dir_sum{0.0f, 0.0f, 0.0f};
        uint32_t mat_id = 0;
        uint32_t count = 0;
    };
    std::unordered_map<uint64_t, LightClusterAccum> light_clusters;

    for (size_t t = 0; t < tcount; ++t) {
        uint32_t resolved_mat_id = 1u;
        if (t < g.primitive_mappings.size()) {
            const auto& pm = g.primitive_mappings[t];
            resolved_mat_id = pm.material_id;
            if (pm.gltf_material_index >= 0 &&
                static_cast<size_t>(pm.gltf_material_index) < gltf_mat_ids.size() &&
                gltf_mat_ids[static_cast<size_t>(pm.gltf_material_index)] != 0u) {
                resolved_mat_id = gltf_mat_ids[static_cast<size_t>(pm.gltf_material_index)];
            }
            out_entry.host_tris[t] = {resolved_mat_id, pm.part_id, pm.semantic_class_id, 0u};
        } else {
            out_entry.host_tris[t] = {1u, 0u, 0u, 0u};
        }

        if (resolved_mat_id == 9u || resolved_mat_id == 10u ||
            resolved_mat_id == 19u || resolved_mat_id == 20u || resolved_mat_id == 21u) {
            const Vec3f& p0 = g.vertices[g.indices[t * 3 + 0]].position;
            const Vec3f& p1 = g.vertices[g.indices[t * 3 + 1]].position;
            const Vec3f& p2 = g.vertices[g.indices[t * 3 + 2]].position;
            Vec3f centroid = (p0 + p1 + p2) * (1.0f / 3.0f);
            Vec3f n = (p1 - p0).Cross(p2 - p0);
            if (n.LengthSq() > 1e-10f) n = n.Normalized();
            uint32_t side_bucket = (resolved_mat_id == 9u || resolved_mat_id == 10u)
                                       ? (centroid.y >= 0.0f ? 1u : 0u)
                                       : 0u;
            uint64_t ckey = (static_cast<uint64_t>(resolved_mat_id) << 8) | side_bucket;
            auto& cl = light_clusters[ckey];
            cl.mat_id = resolved_mat_id;
            cl.pos_sum += centroid;
            cl.dir_sum += n;
            cl.count++;
        }
    }
    out_entry.auto_light_anchors.clear();
    for (const auto& kv : light_clusters) {
        if (kv.second.count == 0) continue;
        AutoLightAnchor a{};
        a.mat_id = kv.second.mat_id;
        a.local_pos = kv.second.pos_sum / static_cast<float>(kv.second.count);
        if (a.mat_id == 9u) {
            a.local_dir = {1.0f, 0.0f, -0.06f};
        } else if (a.mat_id == 10u) {
            a.local_dir = {-1.0f, 0.0f, 0.0f};
        } else if (a.mat_id == 21u) {
            a.local_dir = {0.0f, 0.0f, -1.0f};
        } else if (kv.second.dir_sum.LengthSq() > 1e-6f) {
            a.local_dir = kv.second.dir_sum.Normalized();
        } else {
            a.local_dir = {0.0f, 0.0f, -1.0f};
        }
        out_entry.auto_light_anchors.push_back(a);
    }

    VkDevice dev = vk_->Device();
    const auto& fn = vk_->ExtFunctions();
    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkBufferUsageFlags geom_usage =
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    // Temporary build-input buffers are destroyed immediately after BLAS build finishes (zero VRAM leak).
    VulkanBuffer blas_vert_buf{};
    VulkanBuffer blas_idx_buf{};
    VkDeviceSize vbytes = blas_pos.size() * sizeof(Vec4f);
    VkDeviceSize ibytes = out_entry.host_indices.size() * sizeof(uint32_t);
    if (!vk_->CreateBuffer(vbytes, geom_usage, host_mem, VramCategory::kMeshes, blas_vert_buf, error_out) ||
        !vk_->CreateBuffer(ibytes, geom_usage, host_mem, VramCategory::kMeshes, blas_idx_buf, error_out)) {
        vk_->DestroyBuffer(blas_vert_buf);
        vk_->DestroyBuffer(blas_idx_buf);
        ReleaseDynamicMaterials(out_entry.owned_dyn_material_ids);
        return false;
    }
    std::memcpy(blas_vert_buf.mapped, blas_pos.data(), static_cast<size_t>(vbytes));
    std::memcpy(blas_idx_buf.mapped, out_entry.host_indices.data(), static_cast<size_t>(ibytes));

    VkAccelerationStructureGeometryTrianglesDataKHR tri_data{};
    tri_data.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    tri_data.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    tri_data.vertexData.deviceAddress = vk_->GetBufferDeviceAddress(blas_vert_buf.buffer);
    tri_data.vertexStride = sizeof(Vec4f);
    tri_data.maxVertex = static_cast<uint32_t>(vcount - 1);
    tri_data.indexType = VK_INDEX_TYPE_UINT32;
    tri_data.indexData.deviceAddress = vk_->GetBufferDeviceAddress(blas_idx_buf.buffer);

    VkAccelerationStructureGeometryKHR as_geom{};
    as_geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    as_geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    as_geom.flags = has_alpha_mask ? static_cast<VkGeometryFlagsKHR>(0)
                                   : static_cast<VkGeometryFlagsKHR>(VK_GEOMETRY_OPAQUE_BIT_KHR);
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

    const VkBufferUsageFlags as_usage =
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (!vk_->CreateBuffer(std::max<VkDeviceSize>(size_info.accelerationStructureSize, 256),
                           as_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                           VramCategory::kRtAs, out_entry.as_buffer, error_out)) {
        vk_->DestroyBuffer(blas_vert_buf);
        vk_->DestroyBuffer(blas_idx_buf);
        ReleaseDynamicMaterials(out_entry.owned_dyn_material_ids);
        return false;
    }

    VkAccelerationStructureCreateInfoKHR as_ci{};
    as_ci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    as_ci.buffer = out_entry.as_buffer.buffer;
    as_ci.size = size_info.accelerationStructureSize;
    as_ci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    if (fn.vkCreateAccelerationStructureKHR(dev, &as_ci, nullptr, &out_entry.handle) != VK_SUCCESS) {
        vk_->DestroyBuffer(out_entry.as_buffer);
        vk_->DestroyBuffer(blas_vert_buf);
        vk_->DestroyBuffer(blas_idx_buf);
        ReleaseDynamicMaterials(out_entry.owned_dyn_material_ids);
        if (error_out) *error_out = "vkCreateAccelerationStructureKHR (BLAS) failed";
        return false;
    }

    const VkDeviceSize align = std::max<VkDeviceSize>(vk_->Capabilities().min_as_scratch_offset_alignment, 16);
    VulkanBuffer scratch{};
    if (!vk_->CreateBuffer(size_info.buildScratchSize + align,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VramCategory::kRtAs,
                           scratch, error_out)) {
        fn.vkDestroyAccelerationStructureKHR(dev, out_entry.handle, nullptr);
        vk_->DestroyBuffer(out_entry.as_buffer);
        vk_->DestroyBuffer(blas_vert_buf);
        vk_->DestroyBuffer(blas_idx_buf);
        ReleaseDynamicMaterials(out_entry.owned_dyn_material_ids);
        return false;
    }

    build_info.dstAccelerationStructure = out_entry.handle;
    build_info.scratchData.deviceAddress = AlignUpAddr(vk_->GetBufferDeviceAddress(scratch.buffer), align);

    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = prim_count;
    const VkAccelerationStructureBuildRangeInfoKHR* p_range = &range;

    VkCommandBuffer cmd = vk_->BeginSingleTimeCommands();
    fn.vkCmdBuildAccelerationStructuresKHR(cmd, 1, &build_info, &p_range);
    bool ok = vk_->EndSingleTimeCommands(cmd);
    // Destroy scratch + temporary BLAS build-input buffers immediately (static BLAS does not ref them post-build).
    vk_->DestroyBuffer(scratch);
    vk_->DestroyBuffer(blas_vert_buf);
    vk_->DestroyBuffer(blas_idx_buf);
    if (!ok) {
        fn.vkDestroyAccelerationStructureKHR(dev, out_entry.handle, nullptr);
        vk_->DestroyBuffer(out_entry.as_buffer);
        ReleaseDynamicMaterials(out_entry.owned_dyn_material_ids);
        if (error_out) *error_out = "BLAS build command submission failed";
        return false;
    }

    VkAccelerationStructureDeviceAddressInfoKHR addr_ci{};
    addr_ci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    addr_ci.accelerationStructure = out_entry.handle;
    out_entry.device_address = fn.vkGetAccelerationStructureDeviceAddressKHR(dev, &addr_ci);
    blas_build_count_++;
    return out_entry.device_address != 0;
}

bool PhotorealVulkanRenderer::UploadCombinedSceneBuffers(std::string* error_out) {
    // Reclaim any retired meshes whose GPU work has completed so their arena ranges can be reused.
    FlushDeferredDestroys(false);
    if (!combined_geom_dirty_) return true;

    std::vector<BlasEntry*> pending;
    for (auto& kv : blas_map_) {
        if (!kv.second.arena_uploaded) {
            pending.push_back(&kv.second);
        }
    }
    if (pending.empty()) {
        combined_geom_dirty_ = false;
        return true;
    }

    // 1. Sub-allocate Free-List Arena slots for each newly added mesh (growing GPU arenas on demand).
    VkDeviceSize total_stage_bytes = 0;
    for (BlasEntry* entry : pending) {
        const uint32_t vc = static_cast<uint32_t>(entry->host_verts.size());
        const uint32_t ic = static_cast<uint32_t>(entry->host_indices.size());
        const uint32_t tc = static_cast<uint32_t>(entry->host_tris.size());
        if (!entry->arena_allocated) {
            uint32_t vo = 0, io = 0, to = 0;
            if (!vert_arena_.Allocate(vc, vo)) {
                uint32_t req = vert_arena_.high_water + vc;
                if (!EnsureArenaBufferCapacity(combined_vert_buf_, combined_vert_cap_,
                                               sizeof(PackedVertex), req, vert_arena_.high_water, error_out)) {
                    return false;
                }
                vert_arena_.capacity = combined_vert_cap_;
                if (!vert_arena_.Allocate(vc, vo)) {
                    if (error_out) *error_out = "Vertex FreeListArena allocation failed after grow";
                    return false;
                }
            }
            if (!idx_arena_.Allocate(ic, io)) {
                uint32_t req = idx_arena_.high_water + ic;
                if (!EnsureArenaBufferCapacity(combined_idx_buf_, combined_idx_cap_,
                                               sizeof(uint32_t), req, idx_arena_.high_water, error_out)) {
                    return false;
                }
                idx_arena_.capacity = combined_idx_cap_;
                if (!idx_arena_.Allocate(ic, io)) {
                    if (error_out) *error_out = "Index FreeListArena allocation failed after grow";
                    return false;
                }
            }
            if (!tri_arena_.Allocate(tc, to)) {
                uint32_t req = tri_arena_.high_water + tc;
                if (!EnsureArenaBufferCapacity(combined_tri_buf_, combined_tri_cap_,
                                               sizeof(PackedTriMeta), req, tri_arena_.high_water, error_out)) {
                    return false;
                }
                tri_arena_.capacity = combined_tri_cap_;
                if (!tri_arena_.Allocate(tc, to)) {
                    if (error_out) *error_out = "TriMeta FreeListArena allocation failed after grow";
                    return false;
                }
            }
            entry->combined_vert_offset = vo;
            entry->combined_vert_count = vc;
            entry->combined_idx_offset = io;
            entry->combined_idx_count = ic;
            entry->combined_tri_offset = to;
            entry->combined_tri_count = tc;
            entry->arena_allocated = true;
        }
        total_stage_bytes += static_cast<VkDeviceSize>(vc) * sizeof(PackedVertex) +
                             static_cast<VkDeviceSize>(ic) * sizeof(uint32_t) +
                             static_cast<VkDeviceSize>(tc) * sizeof(PackedTriMeta);
    }

    if (total_stage_bytes == 0) {
        for (BlasEntry* e : pending) {
            e->arena_uploaded = true;
            std::vector<PackedVertex>().swap(e->host_verts);
            std::vector<uint32_t>().swap(e->host_indices);
            std::vector<PackedTriMeta>().swap(e->host_tris);
        }
        combined_geom_dirty_ = false;
        return true;
    }

    // 2. Pack ONLY the newly added meshes into one staging upload and scatter-copy into GPU arenas.
    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VulkanBuffer staging{};
    if (!vk_->CreateBuffer(total_stage_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_mem,
                           VramCategory::kMeshes, staging, error_out)) {
        return false;
    }

    std::vector<VkBufferCopy> v_copies, i_copies, t_copies;
    v_copies.reserve(pending.size());
    i_copies.reserve(pending.size());
    t_copies.reserve(pending.size());
    VkDeviceSize cursor = 0;
    auto* stg_bytes = static_cast<uint8_t*>(staging.mapped);
    for (BlasEntry* entry : pending) {
        const VkDeviceSize vb = static_cast<VkDeviceSize>(entry->host_verts.size()) * sizeof(PackedVertex);
        const VkDeviceSize ib = static_cast<VkDeviceSize>(entry->host_indices.size()) * sizeof(uint32_t);
        const VkDeviceSize tb = static_cast<VkDeviceSize>(entry->host_tris.size()) * sizeof(PackedTriMeta);
        if (vb > 0) {
            std::memcpy(stg_bytes + cursor, entry->host_verts.data(), static_cast<size_t>(vb));
            v_copies.push_back({cursor,
                                static_cast<VkDeviceSize>(entry->combined_vert_offset) * sizeof(PackedVertex),
                                vb});
            cursor += vb;
        }
        if (ib > 0) {
            std::memcpy(stg_bytes + cursor, entry->host_indices.data(), static_cast<size_t>(ib));
            i_copies.push_back({cursor,
                                static_cast<VkDeviceSize>(entry->combined_idx_offset) * sizeof(uint32_t),
                                ib});
            cursor += ib;
        }
        if (tb > 0) {
            std::memcpy(stg_bytes + cursor, entry->host_tris.data(), static_cast<size_t>(tb));
            t_copies.push_back({cursor,
                                static_cast<VkDeviceSize>(entry->combined_tri_offset) * sizeof(PackedTriMeta),
                                tb});
            cursor += tb;
        }
    }

    const uint32_t fslot = AcquireFrameSlot();
    VkCommandBuffer cmd = render_cmds_[fslot];
    if (!vk_->BeginCommandBuffer(cmd)) {
        vk_->DestroyBuffer(staging);
        if (error_out) *error_out = "Failed beginning incremental geometry upload command buffer";
        return false;
    }
    if (!v_copies.empty()) {
        vkCmdCopyBuffer(cmd, staging.buffer, combined_vert_buf_.buffer,
                        static_cast<uint32_t>(v_copies.size()), v_copies.data());
    }
    if (!i_copies.empty()) {
        vkCmdCopyBuffer(cmd, staging.buffer, combined_idx_buf_.buffer,
                        static_cast<uint32_t>(i_copies.size()), i_copies.data());
    }
    if (!t_copies.empty()) {
        vkCmdCopyBuffer(cmd, staging.buffer, combined_tri_buf_.buffer,
                        static_cast<uint32_t>(t_copies.size()), t_copies.data());
    }
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
    const bool ok = SubmitAndWaitSlot(fslot, error_out);
    vk_->DestroyBuffer(staging);
    if (!ok) {
        return false;
    }
    arena_incremental_upload_count_ += pending.size();
    // Release host vertex/index/tri copies immediately now that GPU arena owns the data!
    for (BlasEntry* entry : pending) {
        entry->arena_uploaded = true;
        std::vector<PackedVertex>().swap(entry->host_verts);
        std::vector<uint32_t>().swap(entry->host_indices);
        std::vector<PackedTriMeta>().swap(entry->host_tris);
    }
    combined_geom_dirty_ = false;
    return true;
}

void PhotorealVulkanRenderer::DestroyTlas() {
    pending_tlas_build_ = {};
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
    vk_->DestroyBuffer(tlas_buf_);
    vk_->DestroyBuffer(tlas_insts_buf_);
    vk_->DestroyBuffer(tlas_scratch_buf_);
    tlas_instance_count_ = 0;
    tlas_update_scratch_size_ = 0;
}

void PhotorealVulkanRenderer::ClearInstances() {
    pending_tlas_build_ = {};
    // Zero-stall TLAS retirement: defer destruction instead of calling vkDeviceWaitIdle.
    if (tlas_ != VK_NULL_HANDLE || tlas_buf_.IsValid() ||
        tlas_insts_buf_.IsValid() || tlas_scratch_buf_.IsValid()) {
        DeferredDestroyItem item{};
        item.retire_serial = submit_serial_ + 1u;
        item.accel = tlas_;
        if (tlas_buf_.IsValid()) item.buffers.push_back(tlas_buf_);
        if (tlas_insts_buf_.IsValid()) item.buffers.push_back(tlas_insts_buf_);
        if (tlas_scratch_buf_.IsValid()) item.buffers.push_back(tlas_scratch_buf_);
        deferred_destroys_.push_back(std::move(item));
        tlas_ = VK_NULL_HANDLE;
        tlas_buf_ = {};
        tlas_insts_buf_ = {};
        tlas_scratch_buf_ = {};
    }
    tlas_instance_count_ = 0;
    tlas_update_scratch_size_ = 0;
    active_moving_instance_count_ = 0;
    auto_analytic_lights_.clear();
    analytic_lights_dirty_ = true;
    current_instance_ids_.clear();
    current_instance_model_mats_.clear();
    explicit_prev_instance_mats_.clear();
    has_explicit_prev_mat_.clear();
    last_instance_model_mats_.clear();
    scene_epoch_++;
    scene_desc_epoch_++;
}

bool PhotorealVulkanRenderer::UploadSceneMeshesAndInstances(
    const std::vector<PhotorealMeshInput>& meshes,
    const std::vector<PhotorealInstanceInput>& instances,
    std::string* error_out) {
    if (!initialized_) {
        if (error_out) *error_out = "PhotorealVulkanRenderer is not initialized";
        return false;
    }

    for (const auto& mesh : meshes) {
        uint64_t h = HashMeshGeometry(mesh.geometry) ^
                     (static_cast<uint64_t>(mesh.materials.size()) * 0x9e3779b97f4a7c15ULL) ^
                     (mesh.geometry.has_vertex_color ? 0x517cc1b727220a95ULL : 0ULL);
        auto it = blas_map_.find(mesh.mesh_id);
        if (it != blas_map_.end() && it->second.geom_hash == h) {
            continue;  // Static BLAS already cached!
        }
        if (it != blas_map_.end()) {
            // Retire replaced mesh via deferred destruction queue (zero vkDeviceWaitIdle stall).
            DeferredDestroyItem item{};
            item.retire_serial = submit_serial_ + 1u;
            item.accel = it->second.handle;
            if (it->second.as_buffer.IsValid()) {
                item.buffers.push_back(it->second.as_buffer);
            }
            if (it->second.arena_allocated) {
                item.vert_offset = it->second.combined_vert_offset;
                item.vert_count = it->second.combined_vert_count;
                item.idx_offset = it->second.combined_idx_offset;
                item.idx_count = it->second.combined_idx_count;
                item.tri_offset = it->second.combined_tri_offset;
                item.tri_count = it->second.combined_tri_count;
            }
            deferred_destroys_.push_back(std::move(item));
            ReleaseDynamicMaterials(it->second.owned_dyn_material_ids);
            blas_map_.erase(it);
        }
        BlasEntry entry{};
        if (!BuildBlasEntry(mesh, entry, error_out)) {
            return false;
        }
        blas_map_.emplace(mesh.mesh_id, std::move(entry));
        combined_geom_dirty_ = true;
    }

    return UpdateInstances(instances, error_out);
}

bool PhotorealVulkanRenderer::UnloadUnusedMeshes(const std::vector<uint32_t>& keep_mesh_ids) {
    if (!initialized_ || !vk_ || !vk_->IsInitialized()) {
        return false;
    }
    std::unordered_set<uint32_t> keep_set(keep_mesh_ids.begin(), keep_mesh_ids.end());
    bool any_removed = false;
    for (auto it = blas_map_.begin(); it != blas_map_.end(); ) {
        if (keep_set.find(it->first) == keep_set.end()) {
            // Zero-stall deferred retirement: BLAS, arena ranges, and dynamic materials/textures reclaimed cleanly.
            DeferredDestroyItem item{};
            item.retire_serial = submit_serial_ + 1u;
            item.accel = it->second.handle;
            if (it->second.as_buffer.IsValid()) {
                item.buffers.push_back(it->second.as_buffer);
            }
            if (it->second.arena_allocated) {
                item.vert_offset = it->second.combined_vert_offset;
                item.vert_count = it->second.combined_vert_count;
                item.idx_offset = it->second.combined_idx_offset;
                item.idx_count = it->second.combined_idx_count;
                item.tri_offset = it->second.combined_tri_offset;
                item.tri_count = it->second.combined_tri_count;
            }
            deferred_destroys_.push_back(std::move(item));
            ReleaseDynamicMaterials(it->second.owned_dyn_material_ids);
            it = blas_map_.erase(it);
            any_removed = true;
        } else {
            ++it;
        }
    }
    if (any_removed) {
        FlushDeferredDestroys(false);
    }
    return true;
}

bool PhotorealVulkanRenderer::UploadCompressedPbrSlotsBatch(
    const std::vector<CompressedPbrUploadDesc>& uploads,
    size_t* out_uploaded_count,
    std::string* error_out) {
    if (out_uploaded_count) *out_uploaded_count = 0;
    if (!vk_ || !vk_->IsInitialized()) {
        if (error_out) *error_out = "PhotorealVulkanRenderer VulkanContext is not initialized";
        return false;
    }
    if (uploads.empty()) {
        return true;
    }

    struct ValidUpload {
        const CompressedPbrUploadDesc* desc = nullptr;
        VkDeviceSize stage_offset = 0;
        std::vector<VkBufferImageCopy> copies;
        VulkanImage new_img{};
    };
    std::vector<ValidUpload> items;
    items.reserve(uploads.size());
    VkDeviceSize total_stage_bytes = 0;

    for (const auto& u : uploads) {
        if (u.slot >= kPbrTextureSlots || u.channel_kind < 0 || u.channel_kind > 2 ||
            u.width == 0 || u.height == 0 || u.mip_levels == 0 ||
            !u.compressed_data || u.compressed_data->empty() || u.mip_offsets.size() < u.mip_levels) {
            if (uploads.size() == 1u && error_out) {
                *error_out = "Invalid compressed PBR upload descriptor";
            }
            if (uploads.size() == 1u) return false;
            continue;
        }
        const size_t block_bytes = CompressedBlockBytes(u.format);
        if (block_bytes == 0) {
            if (uploads.size() == 1u && error_out) {
                *error_out = "Unsupported compressed VkFormat (expected BC7/BC5/BC3/BC1/BC4)";
            }
            if (uploads.size() == 1u) return false;
            continue;
        }
        VkFormatProperties fmt_props{};
        vkGetPhysicalDeviceFormatProperties(vk_->PhysicalDevice(), u.format, &fmt_props);
        if ((fmt_props.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) == 0) {
            if (uploads.size() == 1u && error_out) {
                *error_out = "Physical device does not support optimal sampling for requested BC format";
            }
            if (uploads.size() == 1u) return false;
            continue;
        }

        // Align staging offset to 16 bytes for block-compressed copies.
        total_stage_bytes = (total_stage_bytes + 15u) & ~VkDeviceSize{15u};
        ValidUpload vu{};
        vu.desc = &u;
        vu.stage_offset = total_stage_bytes;
        vu.copies.resize(u.mip_levels);
        uint32_t mw = u.width;
        uint32_t mh = u.height;
        bool valid_mips = true;
        for (uint32_t lvl = 0; lvl < u.mip_levels; ++lvl) {
            size_t bx = (static_cast<size_t>(mw) + 3u) / 4u;
            size_t by = (static_cast<size_t>(mh) + 3u) / 4u;
            size_t mip_bytes = bx * by * block_bytes;
            if (u.mip_offsets[lvl] > u.compressed_data->size() ||
                mip_bytes > u.compressed_data->size() - u.mip_offsets[lvl]) {
                valid_mips = false;
                break;
            }
            vu.copies[lvl].bufferOffset = vu.stage_offset + static_cast<VkDeviceSize>(u.mip_offsets[lvl]);
            vu.copies[lvl].bufferRowLength = 0;
            vu.copies[lvl].bufferImageHeight = 0;
            vu.copies[lvl].imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            vu.copies[lvl].imageSubresource.mipLevel = lvl;
            vu.copies[lvl].imageSubresource.baseArrayLayer = 0;
            vu.copies[lvl].imageSubresource.layerCount = 1;
            vu.copies[lvl].imageExtent = {mw, mh, 1};
            mw = std::max(1u, mw / 2u);
            mh = std::max(1u, mh / 2u);
        }
        if (!valid_mips) {
            if (uploads.size() == 1u) {
                if (error_out) *error_out = "Compressed mip level extends beyond compressed_data buffer";
                return false;
            }
            continue;
        }
        total_stage_bytes += static_cast<VkDeviceSize>(u.compressed_data->size());
        items.push_back(std::move(vu));
    }

    if (items.empty()) {
        return true;
    }

    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VulkanBuffer staging{};
    if (!vk_->CreateBuffer(total_stage_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_mem,
                           VramCategory::kTextures, staging, error_out)) {
        return false;
    }

    auto destroy_new_images = [&]() {
        for (auto& it : items) {
            vk_->DestroyImage(it.new_img);
        }
    };

    auto* stg_ptr = static_cast<uint8_t*>(staging.mapped);
    for (auto& it : items) {
        std::memcpy(stg_ptr + it.stage_offset,
                    it.desc->compressed_data->data(),
                    it.desc->compressed_data->size());
        if (!vk_->CreateImage2DMipped(it.desc->width, it.desc->height, it.desc->mip_levels, it.desc->format,
                                      VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
                                      VramCategory::kTextures, it.new_img, error_out)) {
            destroy_new_images();
            vk_->DestroyBuffer(staging);
            return false;
        }
    }

    // Record ALL compressed PBR uploads into ONE single GPU submission.
    VkCommandBuffer cmd = vk_->BeginSingleTimeCommands();
    std::vector<VkImageMemoryBarrier> pre_b(items.size());
    std::vector<VkImageMemoryBarrier> post_b(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
        pre_b[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        pre_b[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        pre_b[i].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        pre_b[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre_b[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre_b[i].image = items[i].new_img.image;
        pre_b[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, items[i].desc->mip_levels, 0, 1};
        pre_b[i].srcAccessMask = 0;
        pre_b[i].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;

        post_b[i] = pre_b[i];
        post_b[i].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        post_b[i].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        post_b[i].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        post_b[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    }
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 0, nullptr, static_cast<uint32_t>(pre_b.size()), pre_b.data());
    for (const auto& it : items) {
        vkCmdCopyBufferToImage(cmd, staging.buffer, it.new_img.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               static_cast<uint32_t>(it.copies.size()), it.copies.data());
    }
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 0, nullptr, 0, nullptr, static_cast<uint32_t>(post_b.size()), post_b.data());
    bool ok = vk_->EndSingleTimeCommands(cmd);
    vk_->DestroyBuffer(staging);
    if (!ok) {
        destroy_new_images();
        if (error_out) *error_out = "Failed batched compressed PBR texture upload";
        return false;
    }

    // Zero-stall slot swap: retire replaced PBR slot images via DeferredDestroyItem.
    DeferredDestroyItem retire{};
    retire.retire_serial = submit_serial_ + 1u;
    for (auto& it : items) {
        const auto& u = *it.desc;
        VulkanImage* dst_slot = nullptr;
        uint32_t bindless_idx = u.slot;
        uint32_t tf = 0u;
        if (u.channel_kind == 0) {
            dst_slot = &tex_base_[u.slot];
            bindless_idx = u.slot;
            if (IsSrgbFormat(u.format)) {
                base_srgb_mask_ |= (1u << u.slot);
                tf |= 1u;
            } else {
                base_srgb_mask_ &= ~(1u << u.slot);
            }
        } else if (u.channel_kind == 1) {
            dst_slot = &tex_normal_[u.slot];
            bindless_idx = kPbrTextureSlots + u.slot;
            if (u.format == VK_FORMAT_BC5_UNORM_BLOCK || u.format == VK_FORMAT_BC5_SNORM_BLOCK) {
                normal_bc5_mask_ |= (1u << u.slot);
                tf |= 2u;
            } else {
                normal_bc5_mask_ &= ~(1u << u.slot);
            }
        } else {
            dst_slot = &tex_rough_[u.slot];
            if (u.is_orm_packed) rough_orm_mask_ |= (1u << u.slot);
            else rough_orm_mask_ &= ~(1u << u.slot);
            bindless_idx = kPbrTextureSlots * 2u + u.slot;
        }
        if (bindless_idx < kMaxBindlessTextures) {
            tex_flags_host_[bindless_idx] = tf;
            pbr_materials_dirty_ = true;
        }
        if (dst_slot->IsValid()) {
            if (initialized_) {
                retire.images.push_back(*dst_slot);
            } else {
                vk_->DestroyImage(*dst_slot);
            }
        }
        *dst_slot = it.new_img;
        tex_stats_.max_pbr_texture_width = std::max(tex_stats_.max_pbr_texture_width, u.width);
        tex_stats_.max_pbr_texture_height = std::max(tex_stats_.max_pbr_texture_height, u.height);
    }
    if (!retire.images.empty()) {
        deferred_destroys_.push_back(std::move(retire));
    }
    scene_desc_epoch_++;
    if (out_uploaded_count) *out_uploaded_count = items.size();
    return true;
}

bool PhotorealVulkanRenderer::UploadCompressedPbrSlot(uint32_t slot,
                                                      VkFormat format,
                                                      uint32_t width,
                                                      uint32_t height,
                                                      uint32_t mip_levels,
                                                      const std::vector<uint8_t>& compressed_data,
                                                      const std::vector<size_t>& mip_offsets,
                                                      int channel_kind,
                                                      std::string* error_out) {
    CompressedPbrUploadDesc d{};
    d.slot = slot;
    d.format = format;
    d.width = width;
    d.height = height;
    d.mip_levels = mip_levels;
    d.compressed_data = &compressed_data;
    d.mip_offsets = mip_offsets;
    d.channel_kind = channel_kind;
    d.is_orm_packed = false;
    return UploadCompressedPbrSlotsBatch({d}, nullptr, error_out);
}

uint32_t PhotorealVulkanRenderer::EnsureBindlessTexture(const MeshTextureRef& ref, int channel_kind) {
    constexpr uint32_t kInvalidSlot = 0xFFFFFFFFu;
    if (!vk_ || !vk_->IsInitialized() || !ref.IsValid()) {
        return kInvalidSlot;
    }
    const uint32_t kDynamicBase = kPbrTextureSlots * 3u;

    const BcFormat bc_fmt = (channel_kind == 0 || channel_kind == 3) ? BcFormat::kBC7_SRGB
                          : (channel_kind == 1)                      ? BcFormat::kBC5_UNORM
                                                                     : BcFormat::kBC7_UNORM;

    auto fnv1a_bytes = [](const uint8_t* p, size_t n) -> uint64_t {
        uint64_t h = 14695981039346656037ull;
        for (size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ull;
        }
        return h;
    };

    std::string cache_key;
    std::string canon_path;
    uint64_t file_size = 0;
    int64_t file_mtime = 0;
    const bool from_file = !ref.resolved_path.empty();
    if (from_file) {
        std::error_code ec;
        canon_path = std::filesystem::weakly_canonical(ref.resolved_path, ec).string();
        if (canon_path.empty()) canon_path = ref.resolved_path;
        file_size = std::filesystem::file_size(ref.resolved_path, ec);
        file_mtime = std::filesystem::last_write_time(ref.resolved_path, ec).time_since_epoch().count();
        std::ostringstream ks;
        ks << "file|" << canon_path << "|" << file_size << "|" << file_mtime << "|" << static_cast<uint32_t>(bc_fmt);
        cache_key = ks.str();
    } else {
        uint64_t bh = fnv1a_bytes(ref.embedded_bytes.data(), ref.embedded_bytes.size());
        std::ostringstream ks;
        ks << "mem|" << ref.embedded_bytes.size() << "|" << std::hex << bh << "|" << static_cast<uint32_t>(bc_fmt);
        cache_key = ks.str();
    }

    auto cit = bindless_tex_cache_.find(cache_key);
    if (cit != bindless_tex_cache_.end()) {
        return cit->second;
    }

    // Check available slot capacity (either recycled free slot or fresh high-water slot).
    if (free_bindless_slots_.empty() && extra_bindless_high_water_ >= kMaxExtraBindlessTextures) {
        return kInvalidSlot;
    }

    VkFormatProperties fmt_props{};
    VkFormat vk_fmt = (bc_fmt == BcFormat::kBC7_SRGB)  ? VK_FORMAT_BC7_SRGB_BLOCK
                    : (bc_fmt == BcFormat::kBC5_UNORM) ? VK_FORMAT_BC5_UNORM_BLOCK
                                                       : VK_FORMAT_BC7_UNORM_BLOCK;
    vkGetPhysicalDeviceFormatProperties(vk_->PhysicalDevice(), vk_fmt, &fmt_props);
    if ((fmt_props.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) == 0) {
        return kInvalidSlot;
    }

    // Single-path BC5/BC7 .gstex encoding with atomic /tmp cache for disk textures.
    GsTexImage gstex{};
    bool have_gstex = false;
    std::filesystem::path disk_cache_file;
    if (from_file) {
        std::error_code ec;
        const std::filesystem::path cache_dir = std::filesystem::temp_directory_path() / "gs_sim_gstex_cache";
        std::filesystem::create_directories(cache_dir, ec);
        uint64_t kh = fnv1a_bytes(reinterpret_cast<const uint8_t*>(cache_key.data()), cache_key.size());
        std::ostringstream fn_ss;
        fn_ss << "gltf_" << std::hex << kh << ".gstex";
        disk_cache_file = cache_dir / fn_ss.str();
        if (std::filesystem::is_regular_file(disk_cache_file, ec) &&
            LoadGsTex(disk_cache_file.string(), gstex, nullptr) &&
            gstex.header.format == bc_fmt) {
            have_gstex = true;
        }
    }

    if (!have_gstex) {
        int w = 0, h = 0, comp = 0;
        stbi_uc* pixels = nullptr;
        if (from_file) {
            pixels = stbi_load(ref.resolved_path.c_str(), &w, &h, &comp, 4);
        } else if (!ref.embedded_bytes.empty()) {
            pixels = stbi_load_from_memory(
                ref.embedded_bytes.data(), static_cast<int>(ref.embedded_bytes.size()), &w, &h, &comp, 4);
        }
        if (!pixels || w <= 0 || h <= 0) {
            if (pixels) stbi_image_free(pixels);
            return kInvalidSlot;
        }
        have_gstex = EncodeRgbaToGsTex(pixels, static_cast<uint32_t>(w), static_cast<uint32_t>(h),
                                       bc_fmt, gstex, /*generate_mips=*/true);
        stbi_image_free(pixels);
        if (!have_gstex) {
            return kInvalidSlot;
        }
        if (from_file && !disk_cache_file.empty()) {
            std::filesystem::path tmp_file = disk_cache_file;
            tmp_file += ".tmp." + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id()));
            if (SaveGsTex(tmp_file.string(), gstex, nullptr)) {
                std::error_code ec;
                std::filesystem::rename(tmp_file, disk_cache_file, ec);
            }
        }
    }

    const size_t block_bytes = CompressedBlockBytes(vk_fmt);
    if (block_bytes == 0 || gstex.payload.empty() || gstex.mips.empty()) {
        return kInvalidSlot;
    }

    const uint32_t mip_levels = gstex.header.mip_levels;
    std::vector<VkBufferImageCopy> copies(mip_levels);
    uint32_t mw = gstex.header.width;
    uint32_t mh = gstex.header.height;
    for (uint32_t lvl = 0; lvl < mip_levels; ++lvl) {
        copies[lvl].bufferOffset = static_cast<VkDeviceSize>(gstex.mips[lvl].offset);
        copies[lvl].imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        copies[lvl].imageSubresource.mipLevel = lvl;
        copies[lvl].imageSubresource.baseArrayLayer = 0;
        copies[lvl].imageSubresource.layerCount = 1;
        copies[lvl].imageExtent = {mw, mh, 1};
        mw = std::max(1u, mw / 2u);
        mh = std::max(1u, mh / 2u);
    }

    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VulkanBuffer staging{};
    if (!vk_->CreateBuffer(gstex.payload.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_mem,
                           VramCategory::kTextures, staging, nullptr)) {
        return kInvalidSlot;
    }
    std::memcpy(staging.mapped, gstex.payload.data(), gstex.payload.size());

    VulkanImage new_img{};
    if (!vk_->CreateImage2DMipped(gstex.header.width, gstex.header.height, mip_levels, vk_fmt,
                                  VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
                                  VramCategory::kTextures, new_img, nullptr)) {
        vk_->DestroyBuffer(staging);
        return kInvalidSlot;
    }

    VkCommandBuffer cmd = vk_->BeginSingleTimeCommands();
    TransitionImageLayout(cmd, new_img.image, mip_levels,
                          VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          0, VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    vkCmdCopyBufferToImage(cmd, staging.buffer, new_img.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           static_cast<uint32_t>(copies.size()), copies.data());
    TransitionImageLayout(cmd, new_img.image, mip_levels,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                          VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    bool ok = vk_->EndSingleTimeCommands(cmd);
    vk_->DestroyBuffer(staging);
    if (!ok) {
        vk_->DestroyImage(new_img);
        return kInvalidSlot;
    }

    uint32_t extra_idx = 0;
    if (!free_bindless_slots_.empty()) {
        extra_idx = free_bindless_slots_.back();
        free_bindless_slots_.pop_back();
    } else {
        extra_idx = extra_bindless_high_water_++;
    }
    const uint32_t slot = kDynamicBase + extra_idx;
    auto& bslot = extra_bindless_slots_[extra_idx];
    bslot.image = new_img;
    bslot.ref_count = 0u;
    bslot.cache_key = cache_key;
    bslot.in_use = true;
    active_extra_bindless_count_++;

    uint32_t tf = 0u;
    if (IsSrgbFormat(vk_fmt)) tf |= 1u;
    if (vk_fmt == VK_FORMAT_BC5_UNORM_BLOCK || vk_fmt == VK_FORMAT_BC5_SNORM_BLOCK) tf |= 2u;
    tex_flags_host_[slot] = tf;
    bindless_tex_cache_[cache_key] = slot;
    pbr_materials_dirty_ = true;
    scene_desc_epoch_++;

    tex_stats_.max_pbr_texture_width = std::max(tex_stats_.max_pbr_texture_width, gstex.header.width);
    tex_stats_.max_pbr_texture_height = std::max(tex_stats_.max_pbr_texture_height, gstex.header.height);
    return slot;
}

void PhotorealVulkanRenderer::ReleaseBindlessTextureRef(uint32_t slot) {
    const uint32_t kDynamicBase = kPbrTextureSlots * 3u;
    if (slot < kDynamicBase || slot >= kMaxBindlessTextures) return;
    const uint32_t extra_idx = slot - kDynamicBase;
    auto& bslot = extra_bindless_slots_[extra_idx];
    if (!bslot.in_use || bslot.ref_count == 0u) return;
    bslot.ref_count--;
    if (bslot.ref_count == 0u) {
        if (!bslot.cache_key.empty()) {
            bindless_tex_cache_.erase(bslot.cache_key);
        }
        if (bslot.image.IsValid()) {
            DeferredDestroyItem item{};
            item.retire_serial = submit_serial_ + 1u;
            item.images.push_back(bslot.image);
            deferred_destroys_.push_back(std::move(item));
            bslot.image = {};
        }
        bslot.cache_key.clear();
        bslot.in_use = false;
        tex_flags_host_[slot] = 0u;
        free_bindless_slots_.push_back(extra_idx);
        if (active_extra_bindless_count_ > 0u) {
            active_extra_bindless_count_--;
        }
        pbr_materials_dirty_ = true;
        scene_desc_epoch_++;
    }
}

void PhotorealVulkanRenderer::ReleaseDynamicMaterials(const std::vector<uint32_t>& mat_ids) {
    for (uint32_t mat_id : mat_ids) {
        if (mat_id < kDynamicMaterialBase || mat_id >= pbr_materials_host_.size() ||
            mat_id >= kMaxDynamicMaterials) {
            continue;
        }
        if (mat_ref_counts_[mat_id] == 0u) continue;
        mat_ref_counts_[mat_id]--;
        if (mat_ref_counts_[mat_id] == 0u) {
            const auto tex_ids = pbr_materials_host_[mat_id].tex_indices;
            mat_dedup_cache_.erase(mat_dedup_keys_[mat_id]);
            mat_dedup_keys_[mat_id] = 0u;
            pbr_materials_host_[mat_id] = GpuPbrMaterialEntry{};
            free_mat_slots_.push_back(mat_id);
            if (active_dyn_material_count_ > 0u) {
                active_dyn_material_count_--;
            }
            pbr_materials_dirty_ = true;
            for (uint32_t ts : tex_ids) {
                ReleaseBindlessTextureRef(ts);
            }
        }
    }
}

uint32_t PhotorealVulkanRenderer::RegisterPbrMaterial(const MeshMaterialPbr& mat, std::string* error_out) {
    if (!vk_ || !vk_->IsInitialized()) {
        if (error_out) *error_out = "PhotorealVulkanRenderer is not initialized";
        return 0u;
    }
    if (pbr_materials_host_.size() < kDynamicMaterialBase) {
        pbr_materials_host_.resize(kDynamicMaterialBase);
    }

    GpuPbrMaterialEntry e{};
    e.base_color_factor = mat.base_color_factor;
    e.emissive_alpha_cutoff = {
        mat.emissive_factor[0], mat.emissive_factor[1], mat.emissive_factor[2],
        std::clamp(mat.alpha_cutoff, 0.0f, 1.0f)
    };
    e.pbr_params = {
        std::clamp(mat.roughness_factor, 0.03f, 1.0f),
        std::clamp(mat.metallic_factor, 0.0f, 1.0f),
        std::max(mat.ior, 1.05f),
        std::clamp(mat.transmission_factor, 0.0f, 1.0f)
    };
    e.tex_indices = {
        EnsureBindlessTexture(mat.base_color_tex, 0),
        EnsureBindlessTexture(mat.normal_tex, 1),
        EnsureBindlessTexture(mat.orm_tex, 2),
        EnsureBindlessTexture(mat.emissive_tex, 3)
    };

    uint32_t fl = 1u;  // bit0 = active dynamic glTF PBR material
    if (mat.alpha_mode == AlphaMode::kMask) fl |= 2u;
    if (mat.alpha_mode == AlphaMode::kBlend) fl |= 4u;
    if (mat.double_sided) fl |= 8u;
    if (e.tex_indices[2] != 0xFFFFFFFFu) fl |= 16u;  // glTF standard ORM/ARM packing (R=AO, G=rough, B=metal)

    uint32_t sss_bits = 0u;
    float sss_val = std::clamp(mat.subsurface_factor, 0.0f, 1.0f);
    std::memcpy(&sss_bits, &sss_val, sizeof(sss_bits));
    uint32_t uvs_bits = 0u;
    float uvs_val = 1.0f;
    std::memcpy(&uvs_bits, &uvs_val, sizeof(uvs_bits));
    e.flags = {fl, sss_bits, uvs_bits, 0u};

    // Deduplicate identical dynamic PBR materials across streamed chunks!
    uint64_t mat_key = 14695981039346656037ULL;
    const auto* raw = reinterpret_cast<const uint8_t*>(&e);
    for (size_t i = 0; i < sizeof(e); ++i) {
        mat_key ^= static_cast<uint64_t>(raw[i]);
        mat_key *= 1099511628211ULL;
    }
    auto dit = mat_dedup_cache_.find(mat_key);
    if (dit != mat_dedup_cache_.end()) {
        const uint32_t existing_id = dit->second;
        if (existing_id >= kDynamicMaterialBase && existing_id < pbr_materials_host_.size() &&
            std::memcmp(&pbr_materials_host_[existing_id], &e, sizeof(e)) == 0) {
            mat_ref_counts_[existing_id]++;
            return existing_id;
        }
    }

    uint32_t mat_id = 0u;
    if (!free_mat_slots_.empty()) {
        mat_id = free_mat_slots_.back();
        free_mat_slots_.pop_back();
        pbr_materials_host_[mat_id] = e;
    } else {
        if (pbr_materials_host_.size() >= kMaxDynamicMaterials) {
            if (error_out) *error_out = "Exceeded kMaxDynamicMaterials bindless material table capacity";
            return 0u;
        }
        mat_id = static_cast<uint32_t>(pbr_materials_host_.size());
        pbr_materials_host_.push_back(e);
    }

    const uint32_t kDynamicBase = kPbrTextureSlots * 3u;
    for (uint32_t ts : e.tex_indices) {
        if (ts >= kDynamicBase && ts < kMaxBindlessTextures) {
            extra_bindless_slots_[ts - kDynamicBase].ref_count++;
        }
    }
    mat_ref_counts_[mat_id] = 1u;
    mat_dedup_keys_[mat_id] = mat_key;
    mat_dedup_cache_[mat_key] = mat_id;
    active_dyn_material_count_++;
    pbr_materials_dirty_ = true;
    return mat_id;
}

bool PhotorealVulkanRenderer::SyncBindlessBuffers(std::string* error_out) {
    if (!pbr_materials_dirty_) {
        return true;
    }
    if (!pbr_material_buf_.IsValid() || !tex_flags_buf_.IsValid()) {
        if (error_out) *error_out = "Bindless material/flags buffers are not initialized";
        return false;
    }
    const size_t mat_count = std::min(pbr_materials_host_.size(), static_cast<size_t>(kMaxDynamicMaterials));
    if (mat_count > 0) {
        std::memcpy(pbr_material_buf_.mapped, pbr_materials_host_.data(),
                    mat_count * sizeof(GpuPbrMaterialEntry));
    }
    std::memcpy(tex_flags_buf_.mapped, tex_flags_host_.data(),
                tex_flags_host_.size() * sizeof(uint32_t));
    pbr_materials_dirty_ = false;
    return true;
}

void PhotorealVulkanRenderer::ResetTemporalHistory(const std::string& camera_id) {
    TemporalResetRequest req{};
    if (camera_id.empty()) {
        req.event = TemporalResetEvent::kSceneReset;
    } else {
        req.event = TemporalResetEvent::kCalibrationOrResolutionChange;
        req.projection_params_changed = false;
    }
    req.target_camera_id = camera_id;
    temporal_mgr_.HandleEvent(req);

    for (auto& kv : camera_temporal_states_) {
        if (camera_id.empty() || kv.first.camera_id == camera_id) {
            kv.second.has_valid_history = false;
            kv.second.has_valid_restir = false;
            kv.second.frame_count = 0;
            kv.second.has_last_pose = false;
            kv.second.last_has_rs = false;
            kv.second.last_rs_weight = 0.0f;
            kv.second.ae_initialized = false;
            kv.second.adapted_exposure = env_.exposure;
        }
    }
    if (camera_id.empty()) {
        camera_ae_exposure_.clear();
        camera_prev_instance_mats_.clear();
        sharc_dirty_reset_ = true;
        sharc_last_aged_sim_time_ns_ = -2;
        sharc_last_aged_scene_epoch_ = UINT64_MAX;
        sharc_last_aged_frame_index_ = UINT32_MAX;
        sharc_last_aged_cam_id_.clear();
    } else {
        camera_ae_exposure_.erase(camera_id);
        camera_prev_instance_mats_.erase(camera_id);
    }
}

void PhotorealVulkanRenderer::ReleaseCameraTemporalState(const std::string& camera_id) {
    if (camera_id.empty()) return;
    for (auto it = camera_temporal_states_.begin(); it != camera_temporal_states_.end(); ) {
        if (it->first.camera_id == camera_id) {
            const CameraTemporalState* victim_ptr = &it->second;
            for (uint32_t s = 0; s < kMaxBatchedSuiteCameras; ++s) {
                for (uint32_t p = 0; p < 2u; ++p) {
                    if (svgf_ds_cache_[s][p].st == victim_ptr) {
                        svgf_ds_cache_[s][p] = {};
                    }
                }
            }
            for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
                for (uint32_t s = 0; s < kMaxBatchedSuiteCameras; ++s) {
                    for (uint32_t p = 0; p < 2u; ++p) {
                        if (pt_ds_cache_[f][s][p].prev_restir_view == victim_ptr->restir_reservoirs[0].view ||
                            pt_ds_cache_[f][s][p].prev_restir_view == victim_ptr->restir_reservoirs[1].view ||
                            pt_ds_cache_[f][s][p].curr_restir_view == victim_ptr->restir_reservoirs[0].view ||
                            pt_ds_cache_[f][s][p].curr_restir_view == victim_ptr->restir_reservoirs[1].view) {
                            pt_ds_cache_[f][s][p].rt = nullptr;
                        }
                        if (denoise_ds_cache_[f][s][p].pre_atrous_view == victim_ptr->hdr[0].view ||
                            denoise_ds_cache_[f][s][p].pre_atrous_view == victim_ptr->hdr[1].view ||
                            denoise_ds_cache_[f][s][p].spec_hdr_view == victim_ptr->spec_hdr[0].view ||
                            denoise_ds_cache_[f][s][p].spec_hdr_view == victim_ptr->spec_hdr[1].view) {
                            denoise_ds_cache_[f][s][p] = {};
                        }
                    }
                }
            }
            RetireTemporalStateDeferred(it->second);
            it = camera_temporal_states_.erase(it);
        } else {
            ++it;
        }
    }
    camera_ae_exposure_.erase(camera_id);
    camera_prev_instance_mats_.erase(camera_id);
}

void PhotorealVulkanRenderer::ResetSharcCache() {
    sharc_dirty_reset_ = true;
}

bool PhotorealVulkanRenderer::UpdateInstances(const std::vector<PhotorealInstanceInput>& instances,
                                              std::string* error_out,
                                              bool defer_gpu_build) {
    if (!initialized_) {
        if (error_out) *error_out = "PhotorealVulkanRenderer is not initialized";
        return false;
    }
    if (instances.empty()) {
        if (error_out) *error_out = "Photoreal scene requires at least one instance";
        return false;
    }
    if (!UploadCombinedSceneBuffers(error_out)) {
        return false;
    }

    std::vector<VkAccelerationStructureInstanceKHR> vk_insts;
    std::vector<GpuInstanceDesc> descs;
    std::vector<std::array<float, 16>> prev_mats;
    std::vector<GpuInstanceMotion> inst_motions;
    std::vector<GpuInstanceMotion> moving_compact;
    std::unordered_map<uint32_t, Mat4f> next_model_mats;
    std::vector<uint32_t> next_inst_ids;
    std::vector<Mat4f> next_inst_models;
    std::vector<Mat4f> next_explicit_prevs;
    std::vector<bool> next_has_explicit;
    std::vector<PhotorealAnalyticLight> next_auto_lights;

    vk_insts.reserve(instances.size());
    descs.reserve(instances.size());
    prev_mats.reserve(instances.size());
    inst_motions.reserve(instances.size());
    next_inst_ids.reserve(instances.size());
    next_inst_models.reserve(instances.size());
    next_explicit_prevs.reserve(instances.size());
    next_has_explicit.reserve(instances.size());

    constexpr size_t kMaxAutoLights = 256u;

    for (size_t inst_idx = 0; inst_idx < instances.size(); ++inst_idx) {
        const auto& inst = instances[inst_idx];
        auto it = blas_map_.find(inst.mesh_id);
        if (it == blas_map_.end()) {
            if (error_out) {
                *error_out = "Instance references unknown mesh_id " + std::to_string(inst.mesh_id);
            }
            return false;
        }
        const BlasEntry& blas = it->second;
        Mat4f model = MakeModelMatrix(inst.transform, inst.scale);
        Mat4f normal_m = MakeNormalMatrix(inst.transform, inst.scale);
        Mat4f prev_model = model;
        if (inst.has_prev_transform) {
            prev_model = MakeModelMatrix(inst.prev_transform, inst.scale);
        } else {
            auto prev_it = last_instance_model_mats_.find(inst.instance_id);
            if (prev_it != last_instance_model_mats_.end()) {
                prev_model = prev_it->second;
            }
        }
        next_model_mats[inst.instance_id] = model;
        next_inst_ids.push_back(inst.instance_id);
        next_inst_models.push_back(model);
        next_explicit_prevs.push_back(prev_model);
        next_has_explicit.push_back(inst.has_prev_transform);

        const bool is_moving =
            (inst.linear_velocity_mps.LengthSq() > 1e-6f) ||
            (inst.angular_velocity_rps.LengthSq() > 1e-6f);

        VkAccelerationStructureInstanceKHR vi{};
        vi.transform = MakeVkTransform3x4(model);
        vi.instanceCustomIndex = inst.instance_id & 0x00FFFFFFu;
        // Hardware TLAS bitmask split for zero-overhead rolling shutter without FORCE_NO_OPAQUE:
        // Bit 6 (0x40) marks static visible instances; bit 7 (0x80) marks moving visible instances;
        // lower bits 0..5 (Visual/Shadow/Ranging/Reflection) stay intact for LiDAR/Radar/Shadow rays.
        const bool visible_bit = (inst.mask & 0x01u) != 0u;
        if (is_moving) {
            vi.mask = static_cast<uint8_t>((inst.mask & 0x3Fu) | (visible_bit ? 0x80u : 0u));
        } else {
            vi.mask = static_cast<uint8_t>((inst.mask & 0x7Fu) | (visible_bit ? 0x40u : 0u));
        }
        vi.instanceShaderBindingTableRecordOffset = 0;
        vi.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        vi.accelerationStructureReference = blas.device_address;
        vk_insts.push_back(vi);

        GpuInstanceDesc d{};
        d.model_mat = model.m;
        d.normal_mat = normal_m.m;
        d.offsets_ids = {blas.combined_vert_offset, blas.combined_idx_offset,
                         blas.combined_tri_offset, inst.instance_id};
        d.mat_info = {inst.material_override, inst.semantic_override, 0u, 0u};
        d.paint_tint_rgba = {inst.paint_tint_rgba.x, inst.paint_tint_rgba.y,
                             inst.paint_tint_rgba.z, inst.paint_tint_rgba.w};
        descs.push_back(d);
        prev_mats.push_back(prev_model.m);

        // Compute world AABB & motion entry for dynamic rolling shutter / motion blur.
        GpuInstanceMotion mot{};
        mot.lin_vel_has = {inst.linear_velocity_mps.x, inst.linear_velocity_mps.y,
                           inst.linear_velocity_mps.z, is_moving ? 1.0f : 0.0f};
        mot.ang_vel_inst = {inst.angular_velocity_rps.x, inst.angular_velocity_rps.y,
                            inst.angular_velocity_rps.z,
                            UintToFloatBits(static_cast<uint32_t>(inst_idx))};
        if (is_moving) {
            Vec3f wmin{std::numeric_limits<float>::max(),
                       std::numeric_limits<float>::max(),
                       std::numeric_limits<float>::max()};
            Vec3f wmax{std::numeric_limits<float>::lowest(),
                       std::numeric_limits<float>::lowest(),
                       std::numeric_limits<float>::lowest()};
            for (int cx = 0; cx < 2; ++cx) {
                for (int cy = 0; cy < 2; ++cy) {
                    for (int cz = 0; cz < 2; ++cz) {
                        Vec3f lc{
                            (cx == 0) ? blas.local_aabb_min.x : blas.local_aabb_max.x,
                            (cy == 0) ? blas.local_aabb_min.y : blas.local_aabb_max.y,
                            (cz == 0) ? blas.local_aabb_min.z : blas.local_aabb_max.z,
                        };
                        Vec3f wc{
                            model.At(0, 0) * lc.x + model.At(0, 1) * lc.y + model.At(0, 2) * lc.z + model.At(0, 3),
                            model.At(1, 0) * lc.x + model.At(1, 1) * lc.y + model.At(1, 2) * lc.z + model.At(1, 3),
                            model.At(2, 0) * lc.x + model.At(2, 1) * lc.y + model.At(2, 2) * lc.z + model.At(2, 3),
                        };
                        wmin.x = std::min(wmin.x, wc.x);
                        wmin.y = std::min(wmin.y, wc.y);
                        wmin.z = std::min(wmin.z, wc.z);
                        wmax.x = std::max(wmax.x, wc.x);
                        wmax.y = std::max(wmax.y, wc.y);
                        wmax.z = std::max(wmax.z, wc.z);
                    }
                }
            }
            mot.aabb_min_pad = {wmin.x, wmin.y, wmin.z, 0.0f};
            mot.aabb_max_pad = {wmax.x, wmax.y, wmax.z, 0.0f};
            moving_compact.push_back(mot);
        }
        inst_motions.push_back(mot);

        // Auto-extract world-space analytic lights from vehicle headlights/taillights/streetlights.
        if (auto_generate_lights_ && next_auto_lights.size() < kMaxAutoLights &&
            !blas.auto_light_anchors.empty() && inst.material_override == 0u) {
            for (const auto& anchor : blas.auto_light_anchors) {
                if (next_auto_lights.size() >= kMaxAutoLights) break;
                Vec3f wp{
                    model.At(0, 0) * anchor.local_pos.x + model.At(0, 1) * anchor.local_pos.y +
                        model.At(0, 2) * anchor.local_pos.z + model.At(0, 3),
                    model.At(1, 0) * anchor.local_pos.x + model.At(1, 1) * anchor.local_pos.y +
                        model.At(1, 2) * anchor.local_pos.z + model.At(1, 3),
                    model.At(2, 0) * anchor.local_pos.x + model.At(2, 1) * anchor.local_pos.y +
                        model.At(2, 2) * anchor.local_pos.z + model.At(2, 3),
                };
                Vec3f wd = inst.transform.TransformDirection(anchor.local_dir);
                if (wd.LengthSq() > 1e-6f) wd = wd.Normalized();
                PhotorealAnalyticLight al{};
                al.position = wp + wd * 0.08f;
                al.direction = wd;
                if (anchor.mat_id == 9u) {
                    al.type = AnalyticLightType::kHeadlight;
                    al.color = {1.0f, 0.96f, 0.88f};
                    al.intensity = 28.0f;
                    al.range_m = 65.0f;
                    al.inner_cone_rad = 0.28f;
                    al.outer_cone_rad = 0.58f;
                    al.source_radius_m = 0.14f;
                } else if (anchor.mat_id == 10u) {
                    al.type = AnalyticLightType::kTaillight;
                    al.color = {1.0f, 0.08f, 0.05f};
                    al.intensity = 1.6f;
                    al.range_m = 14.0f;
                    al.inner_cone_rad = 0.55f;
                    al.outer_cone_rad = 1.05f;
                    al.source_radius_m = 0.22f;
                } else if (anchor.mat_id == 21u) {
                    al.type = AnalyticLightType::kStreetlight;
                    al.color = {1.0f, 0.72f, 0.36f};
                    al.intensity = 22.0f;
                    al.range_m = 28.0f;
                    al.inner_cone_rad = 0.65f;
                    al.outer_cone_rad = 1.18f;
                    al.source_radius_m = 0.24f;
                } else if (anchor.mat_id == 19u) {
                    al.type = AnalyticLightType::kTrafficSignal;
                    al.color = {0.15f, 1.0f, 0.30f};
                    al.intensity = 1.2f;
                    al.range_m = 12.0f;
                    al.inner_cone_rad = 0.55f;
                    al.outer_cone_rad = 1.05f;
                    al.source_radius_m = 0.20f;
                } else {
                    al.type = AnalyticLightType::kTrafficSignal;
                    al.color = {1.0f, 0.10f, 0.06f};
                    al.intensity = 1.2f;
                    al.range_m = 12.0f;
                    al.inner_cone_rad = 0.55f;
                    al.outer_cone_rad = 1.05f;
                    al.source_radius_m = 0.20f;
                }
                next_auto_lights.push_back(al);
            }
        }
    }

    last_instance_model_mats_ = std::move(next_model_mats);
    current_instance_ids_ = std::move(next_inst_ids);
    current_instance_model_mats_ = std::move(next_inst_models);
    explicit_prev_instance_mats_ = std::move(next_explicit_prevs);
    has_explicit_prev_mat_ = std::move(next_has_explicit);
    auto_analytic_lights_ = std::move(next_auto_lights);
    analytic_lights_dirty_ = true;
    active_moving_instance_count_ = static_cast<uint32_t>(moving_compact.size());
    scene_epoch_++;

    // Append compact moving instances after [0 .. inst_count - 1].
    inst_motions.insert(inst_motions.end(), moving_compact.begin(), moving_compact.end());

    VkDevice dev = vk_->Device();
    const auto& fn = vk_->ExtFunctions();
    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    bool scene_desc_changed = false;
    VkDeviceSize desc_bytes = descs.size() * sizeof(GpuInstanceDesc);
    if (inst_desc_buf_.size < desc_bytes) {
        if (inst_desc_buf_.IsValid()) {
            DeferredDestroyItem item{};
            item.retire_serial = submit_serial_ + 1u;
            item.buffers.push_back(inst_desc_buf_);
            deferred_destroys_.push_back(std::move(item));
            inst_desc_buf_ = {};
        }
        const VkDeviceSize alloc_bytes = std::max<VkDeviceSize>(desc_bytes, 4096);
        if (!vk_->CreateBuffer(alloc_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                               VramCategory::kRtAs, inst_desc_buf_, error_out)) {
            return false;
        }
        scene_desc_changed = true;
    }
    std::memcpy(inst_desc_buf_.mapped, descs.data(), static_cast<size_t>(desc_bytes));

    VkDeviceSize motion_bytes = std::max<VkDeviceSize>(
        inst_motions.size() * sizeof(GpuInstanceMotion), sizeof(GpuInstanceMotion));
    if (inst_motion_buf_.size < motion_bytes) {
        if (inst_motion_buf_.IsValid()) {
            DeferredDestroyItem item{};
            item.retire_serial = submit_serial_ + 1u;
            item.buffers.push_back(inst_motion_buf_);
            deferred_destroys_.push_back(std::move(item));
            inst_motion_buf_ = {};
        }
        const VkDeviceSize alloc_motion = std::max<VkDeviceSize>(motion_bytes * 2u, 4096);
        if (!vk_->CreateBuffer(alloc_motion, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                               VramCategory::kRtAs, inst_motion_buf_, error_out)) {
            return false;
        }
        scene_desc_changed = true;
    }
    if (!inst_motions.empty()) {
        std::memcpy(inst_motion_buf_.mapped, inst_motions.data(),
                    inst_motions.size() * sizeof(GpuInstanceMotion));
    }

    if (!SyncAnalyticLightsBuffer(error_out)) {
        return false;
    }

    VkDeviceSize prev_bytes = prev_mats.size() * sizeof(std::array<float, 16>);
    const VkDeviceSize prev_alloc_bytes = std::max<VkDeviceSize>(prev_bytes, 4096);
    for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
        for (uint32_t s = 0; s < kMaxBatchedSuiteCameras; ++s) {
            if (prev_inst_mat_slots_[f][s].size < prev_bytes) {
                if (prev_inst_mat_slots_[f][s].IsValid()) {
                    DeferredDestroyItem item{};
                    item.retire_serial = submit_serial_ + 1u;
                    item.buffers.push_back(prev_inst_mat_slots_[f][s]);
                    deferred_destroys_.push_back(std::move(item));
                    prev_inst_mat_slots_[f][s] = {};
                }
                if (!vk_->CreateBuffer(prev_alloc_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                                       VramCategory::kRtAs, prev_inst_mat_slots_[f][s], error_out)) {
                    return false;
                }
            }
        }
    }
    if (prev_inst_mat_slots_[0][0].mapped && prev_bytes > 0) {
        std::memcpy(prev_inst_mat_slots_[0][0].mapped, prev_mats.data(), static_cast<size_t>(prev_bytes));
    }

    VkDeviceSize inst_bytes = vk_insts.size() * sizeof(VkAccelerationStructureInstanceKHR);
    const VkBufferUsageFlags inst_usage =
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (tlas_insts_buf_.size < inst_bytes) {
        if (tlas_insts_buf_.IsValid()) {
            DeferredDestroyItem item{};
            item.retire_serial = submit_serial_ + 1u;
            item.buffers.push_back(tlas_insts_buf_);
            deferred_destroys_.push_back(std::move(item));
            tlas_insts_buf_ = {};
        }
        const VkDeviceSize alloc_inst = std::max<VkDeviceSize>(inst_bytes, 4096);
        if (!vk_->CreateBuffer(alloc_inst, inst_usage, host_mem,
                               VramCategory::kRtAs, tlas_insts_buf_, error_out)) {
            return false;
        }
    }
    std::memcpy(tlas_insts_buf_.mapped, vk_insts.data(), static_cast<size_t>(inst_bytes));

    VkAccelerationStructureGeometryInstancesDataKHR inst_data{};
    inst_data.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    inst_data.arrayOfPointers = VK_FALSE;
    inst_data.data.deviceAddress = vk_->GetBufferDeviceAddress(tlas_insts_buf_.buffer);

    VkAccelerationStructureGeometryKHR as_geom{};
    as_geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    as_geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    as_geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    as_geom.geometry.instances = inst_data;

    const uint32_t inst_count = static_cast<uint32_t>(vk_insts.size());
    const bool tlas_never_built = (pending_tlas_build_.pending && !pending_tlas_build_.do_update);
    const bool do_update = (tlas_ != VK_NULL_HANDLE && tlas_instance_count_ == inst_count && !tlas_never_built);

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
        dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build_info, &inst_count, &size_info);

    const VkDeviceSize align = std::max<VkDeviceSize>(vk_->Capabilities().min_as_scratch_offset_alignment, 16);
    if (!do_update) {
        if (tlas_ != VK_NULL_HANDLE || tlas_buf_.IsValid()) {
            DeferredDestroyItem item{};
            item.retire_serial = submit_serial_ + 1u;
            item.accel = tlas_;
            if (tlas_buf_.IsValid()) {
                item.buffers.push_back(tlas_buf_);
            }
            deferred_destroys_.push_back(std::move(item));
            tlas_ = VK_NULL_HANDLE;
            tlas_buf_ = {};
        }
        const VkBufferUsageFlags as_usage =
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        if (!vk_->CreateBuffer(std::max<VkDeviceSize>(size_info.accelerationStructureSize, 256),
                               as_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                               VramCategory::kRtAs, tlas_buf_, error_out)) {
            return false;
        }
        VkAccelerationStructureCreateInfoKHR as_ci{};
        as_ci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
        as_ci.buffer = tlas_buf_.buffer;
        as_ci.size = size_info.accelerationStructureSize;
        as_ci.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        if (fn.vkCreateAccelerationStructureKHR(dev, &as_ci, nullptr, &tlas_) != VK_SUCCESS) {
            if (error_out) *error_out = "vkCreateAccelerationStructureKHR (TLAS) failed";
            return false;
        }
        tlas_instance_count_ = inst_count;
        tlas_update_scratch_size_ = size_info.updateScratchSize;
        scene_desc_changed = true;
    }

    VkDeviceSize needed_scratch =
        (do_update ? std::max(size_info.updateScratchSize, tlas_update_scratch_size_)
                   : size_info.buildScratchSize) + align;
    if (tlas_scratch_buf_.size < needed_scratch) {
        if (tlas_scratch_buf_.IsValid()) {
            DeferredDestroyItem item{};
            item.retire_serial = submit_serial_ + 1u;
            item.buffers.push_back(tlas_scratch_buf_);
            deferred_destroys_.push_back(std::move(item));
            tlas_scratch_buf_ = {};
        }
        if (!vk_->CreateBuffer(std::max<VkDeviceSize>(needed_scratch, 256),
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                               VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VramCategory::kRtAs,
                               tlas_scratch_buf_, error_out)) {
            return false;
        }
    }

    if (scene_desc_changed) {
        scene_desc_epoch_++;
    }
    UpdateDdgiDescriptorSet();

    pending_tlas_build_.pending = true;
    pending_tlas_build_.do_update = do_update;
    pending_tlas_build_.inst_count = inst_count;
    pending_tlas_build_.insts_addr = inst_data.data.deviceAddress;
    pending_tlas_build_.scratch_addr =
        AlignUpAddr(vk_->GetBufferDeviceAddress(tlas_scratch_buf_.buffer), align);

    if (defer_gpu_build) {
        return true;
    }
    return FlushPendingTlasBuild(error_out);
}

void PhotorealVulkanRenderer::RecordPendingTlasBuild(VkCommandBuffer cmd, uint32_t ts_base) {
    if (!pending_tlas_build_.pending || tlas_ == VK_NULL_HANDLE) return;
    const auto& fn = vk_->ExtFunctions();
    const bool use_ts = (ts_base != UINT32_MAX && vk_->TimestampQueryPool() != VK_NULL_HANDLE &&
                         ts_base + 2u <= vk_->TimestampQueryCapacity());

    VkAccelerationStructureGeometryInstancesDataKHR inst_data{};
    inst_data.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    inst_data.arrayOfPointers = VK_FALSE;
    inst_data.data.deviceAddress = pending_tlas_build_.insts_addr;

    VkAccelerationStructureGeometryKHR as_geom{};
    as_geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    as_geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    as_geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    as_geom.geometry.instances = inst_data;

    VkAccelerationStructureBuildGeometryInfoKHR build_info{};
    build_info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    build_info.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    build_info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                       VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    build_info.mode = pending_tlas_build_.do_update
                          ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
                          : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    build_info.geometryCount = 1;
    build_info.pGeometries = &as_geom;
    if (pending_tlas_build_.do_update) {
        build_info.srcAccelerationStructure = tlas_;
    }
    build_info.dstAccelerationStructure = tlas_;
    build_info.scratchData.deviceAddress = pending_tlas_build_.scratch_addr;

    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = pending_tlas_build_.inst_count;
    const VkAccelerationStructureBuildRangeInfoKHR* p_range = &range;

    if (use_ts) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk_->TimestampQueryPool(), ts_base);
    }
    fn.vkCmdBuildAccelerationStructuresKHR(cmd, 1, &build_info, &p_range);
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    mb.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
    if (use_ts) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                            vk_->TimestampQueryPool(), ts_base + 1u);
    }
}

void PhotorealVulkanRenderer::CompletePendingTlasBuild(const std::vector<double>* all_ts_ns,
                                                       uint32_t ts_base) {
    if (!pending_tlas_build_.pending) return;
    last_tlas_gpu_ns_ = 0;
    if (all_ts_ns && ts_base != UINT32_MAX && ts_base + 2u <= all_ts_ns->size()) {
        if ((*all_ts_ns)[ts_base + 1u] >= (*all_ts_ns)[ts_base]) {
            last_tlas_gpu_ns_ =
                static_cast<uint64_t>((*all_ts_ns)[ts_base + 1u] - (*all_ts_ns)[ts_base]);
        }
    }
    if (pending_tlas_build_.do_update) {
        tlas_update_count_++;
    } else {
        tlas_build_count_++;
    }
    pending_tlas_build_ = {};
}

bool PhotorealVulkanRenderer::FlushPendingTlasBuild(std::string* error_out) {
    if (!pending_tlas_build_.pending) {
        return true;
    }
    if (!initialized_ || tlas_ == VK_NULL_HANDLE) {
        pending_tlas_build_ = {};
        return true;
    }
    const bool use_ts = (vk_->TimestampQueryPool() != VK_NULL_HANDLE &&
                         vk_->TimestampQueryCapacity() >= 2u);
    const uint32_t fslot = AcquireFrameSlot();
    VkCommandBuffer cmd = render_cmds_[fslot];
    if (!vk_->BeginCommandBuffer(cmd)) {
        if (error_out) *error_out = "Failed beginning TLAS build/update command buffer";
        return false;
    }
    if (use_ts) {
        vkCmdResetQueryPool(cmd, vk_->TimestampQueryPool(), 0, 2);
    }
    RecordPendingTlasBuild(cmd, use_ts ? 0u : UINT32_MAX);
    if (!SubmitAndWaitSlot(fslot, error_out)) {
        return false;
    }
    std::vector<double> ts;
    const std::vector<double>* ts_ptr = nullptr;
    if (use_ts && vk_->ReadTimestampsNs(0, 2, ts) && ts.size() == 2u) {
        ts_ptr = &ts;
    }
    CompletePendingTlasBuild(ts_ptr, use_ts ? 0u : UINT32_MAX);
    return true;
}

void PhotorealVulkanRenderer::UpdateDdgiDescriptorSet() {
    if (!initialized_ || tlas_ == VK_NULL_HANDLE) return;
    if (ddgi_ds_scene_epoch_ == scene_desc_epoch_) return;
    SyncBindlessBuffers(nullptr);
    SyncAnalyticLightsBuffer(nullptr);

    VkWriteDescriptorSetAccelerationStructureKHR as_w{};
    as_w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
    as_w.accelerationStructureCount = 1;
    as_w.pAccelerationStructures = &tlas_;

    VkDescriptorBufferInfo ubo_i{ddgi_ubo_buf_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo v_i{combined_vert_buf_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo idx_i{combined_idx_buf_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo tri_i{combined_tri_buf_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo inst_i{inst_desc_buf_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorImageInfo hdri_i{hdri_sampler_, tex_hdri_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorBufferInfo probe_i{ddgi_probe_buf_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo mat_i{pbr_material_buf_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo light_i{analytic_light_buf_.buffer, 0, VK_WHOLE_SIZE};

    VkImageView fallback_view = tex_base_[0].view;
    std::array<VkDescriptorImageInfo, kMaxBindlessTextures> bindless_i{};
    for (uint32_t s = 0; s < kMaxBindlessTextures; ++s) {
        bindless_i[s] = {pbr_sampler_, fallback_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    }
    for (uint32_t s = 0; s < kPbrTextureSlots; ++s) {
        bindless_i[s] = {pbr_sampler_, tex_base_[s].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        bindless_i[kPbrTextureSlots + s] = {pbr_sampler_, tex_normal_[s].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        bindless_i[kPbrTextureSlots * 2u + s] = {pbr_sampler_, tex_rough_[s].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    }
    const uint32_t dyn_base = kPbrTextureSlots * 3u;
    for (uint32_t i = 0; i < extra_bindless_high_water_ && dyn_base + i < kMaxBindlessTextures; ++i) {
        if (extra_bindless_slots_[i].in_use && extra_bindless_slots_[i].image.IsValid()) {
            bindless_i[dyn_base + i] = {pbr_sampler_, extra_bindless_slots_[i].image.view,
                                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        }
    }

    std::array<VkWriteDescriptorSet, 11> w{};
    for (uint32_t i = 0; i < 11; ++i) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = ddgi_ds_;
        w[i].dstBinding = i;
        w[i].descriptorCount = 1;
    }
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR; w[0].pNext = &as_w;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; w[1].pBufferInfo = &ubo_i;
    w[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[2].pBufferInfo = &v_i;
    w[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[3].pBufferInfo = &idx_i;
    w[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[4].pBufferInfo = &tri_i;
    w[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[5].pBufferInfo = &inst_i;
    w[6].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; w[6].pImageInfo = &hdri_i;
    w[7].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[7].pBufferInfo = &probe_i;
    w[8].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[8].pBufferInfo = &mat_i;
    w[9].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w[9].descriptorCount = kMaxBindlessTextures; w[9].pImageInfo = bindless_i.data();
    w[10].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[10].pBufferInfo = &light_i;

    vkUpdateDescriptorSets(vk_->Device(), static_cast<uint32_t>(w.size()), w.data(), 0, nullptr);
    ddgi_ds_scene_epoch_ = scene_desc_epoch_;
    descriptor_update_count_++;
}

void PhotorealVulkanRenderer::EnsurePtDescriptorSetsCached(uint32_t slot,
                                                           const RenderTargets& rt,
                                                           const CameraTemporalState* st,
                                                           VkBuffer ray_lut_buf) {
    if (!initialized_ || tlas_ == VK_NULL_HANDLE || slot >= kMaxBatchedSuiteCameras) return;
    SyncBindlessBuffers(nullptr);
    SyncAnalyticLightsBuffer(nullptr);

    VkBuffer lut_vk_buf = (ray_lut_buf != VK_NULL_HANDLE) ? ray_lut_buf : dummy_ray_lut_buf_.buffer;

    // Fast check: if all [frame_idx][parity] descriptor sets for this slot already match, perform 0 updates!
    bool any_scene_dirty = false;
    bool any_view_dirty = false;
    for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
        for (uint32_t p = 0; p < 2u; ++p) {
            const uint32_t prev_i = 1u - p;
            VkImageView prev_rv = (st && st->restir_reservoirs[prev_i].IsValid())
                                      ? st->restir_reservoirs[prev_i].view
                                      : dummy_restir_img_.view;
            VkImageView curr_rv = (st && st->restir_reservoirs[p].IsValid())
                                      ? st->restir_reservoirs[p].view
                                      : dummy_restir_img_.view;
            const PtDsCacheKey& c = pt_ds_cache_[f][slot][p];
            if (c.scene_epoch != scene_desc_epoch_) any_scene_dirty = true;
            if (c.rt != &rt || c.ray_lut_buf != lut_vk_buf ||
                c.prev_inst_buf != prev_inst_mat_slots_[f][slot].buffer ||
                c.prev_restir_view != prev_rv || c.curr_restir_view != curr_rv) {
                any_view_dirty = true;
            }
        }
    }
    if (!any_scene_dirty && !any_view_dirty) {
        return;
    }

    // Build shared bindless array once when scene bindings need updating.
    std::array<VkDescriptorImageInfo, kMaxBindlessTextures> bindless_i{};
    if (any_scene_dirty) {
        VkImageView fallback_view = tex_base_[0].view;
        for (uint32_t s = 0; s < kMaxBindlessTextures; ++s) {
            bindless_i[s] = {pbr_sampler_, fallback_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        }
        for (uint32_t s = 0; s < kPbrTextureSlots; ++s) {
            bindless_i[s] = {pbr_sampler_, tex_base_[s].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            bindless_i[kPbrTextureSlots + s] = {pbr_sampler_, tex_normal_[s].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            bindless_i[kPbrTextureSlots * 2u + s] = {pbr_sampler_, tex_rough_[s].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        }
        const uint32_t dyn_base = kPbrTextureSlots * 3u;
        for (uint32_t i = 0; i < extra_bindless_high_water_ && dyn_base + i < kMaxBindlessTextures; ++i) {
            if (extra_bindless_slots_[i].in_use && extra_bindless_slots_[i].image.IsValid()) {
                bindless_i[dyn_base + i] = {pbr_sampler_, extra_bindless_slots_[i].image.view,
                                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            }
        }
    }

    bool counted_scene_update = false;
    for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
        for (uint32_t p = 0; p < 2u; ++p) {
            VkDescriptorSet dst_set = pt_ds_slots_[f][slot][p];
            PtDsCacheKey& cache = pt_ds_cache_[f][slot][p];
            const uint32_t prev_i = 1u - p;
            VkImageView prev_rv = (st && st->restir_reservoirs[prev_i].IsValid())
                                      ? st->restir_reservoirs[prev_i].view
                                      : dummy_restir_img_.view;
            VkImageView curr_rv = (st && st->restir_reservoirs[p].IsValid())
                                      ? st->restir_reservoirs[p].view
                                      : dummy_restir_img_.view;

            if (cache.scene_epoch != scene_desc_epoch_) {
                VkWriteDescriptorSetAccelerationStructureKHR as_w{};
                as_w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
                as_w.accelerationStructureCount = 1;
                as_w.pAccelerationStructures = &tlas_;

                VkDescriptorBufferInfo ubo_i{pt_ubo_buf_[f].buffer,
                                             static_cast<VkDeviceSize>(slot) * pt_ubo_stride_,
                                             sizeof(GpuPhotorealCameraUbo)};
                VkDescriptorBufferInfo v_i{combined_vert_buf_.buffer, 0, VK_WHOLE_SIZE};
                VkDescriptorBufferInfo idx_i{combined_idx_buf_.buffer, 0, VK_WHOLE_SIZE};
                VkDescriptorBufferInfo tri_i{combined_tri_buf_.buffer, 0, VK_WHOLE_SIZE};
                VkDescriptorBufferInfo inst_i{inst_desc_buf_.buffer, 0, VK_WHOLE_SIZE};
                VkDescriptorBufferInfo probe_i{ddgi_probe_buf_.buffer, 0, VK_WHOLE_SIZE};
                VkDescriptorBufferInfo mat_i{pbr_material_buf_.buffer, 0, VK_WHOLE_SIZE};
                VkDescriptorBufferInfo tflags_i{tex_flags_buf_.buffer, 0, VK_WHOLE_SIZE};
                VkDescriptorImageInfo hdri_i{hdri_sampler_, tex_hdri_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                VkDescriptorBufferInfo sharc_acc_i{sharc_accum_buf_.buffer, 0, VK_WHOLE_SIZE};
                VkDescriptorBufferInfo sharc_res_i{sharc_resolved_buf_.buffer, 0, VK_WHOLE_SIZE};
                VkDescriptorBufferInfo sharc_st_i{sharc_stats_buf_[f].buffer,
                                                  static_cast<VkDeviceSize>(slot) * sharc_stats_stride_,
                                                  sizeof(GpuSharcStats)};
                VkDescriptorBufferInfo light_i{analytic_light_buf_.buffer, 0, VK_WHOLE_SIZE};
                VkDescriptorBufferInfo motion_i{inst_motion_buf_.buffer, 0, VK_WHOLE_SIZE};

                std::array<VkWriteDescriptorSet, 16> sw{};
                for (auto& w : sw) {
                    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    w.dstSet = dst_set;
                    w.descriptorCount = 1;
                }
                sw[0].dstBinding = 0;  sw[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR; sw[0].pNext = &as_w;
                sw[1].dstBinding = 1;  sw[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; sw[1].pBufferInfo = &ubo_i;
                sw[2].dstBinding = 2;  sw[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; sw[2].pBufferInfo = &v_i;
                sw[3].dstBinding = 3;  sw[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; sw[3].pBufferInfo = &idx_i;
                sw[4].dstBinding = 4;  sw[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; sw[4].pBufferInfo = &tri_i;
                sw[5].dstBinding = 5;  sw[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; sw[5].pBufferInfo = &inst_i;
                sw[6].dstBinding = 7;  sw[6].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; sw[6].pBufferInfo = &probe_i;
                sw[7].dstBinding = 8;  sw[7].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                sw[7].descriptorCount = kMaxBindlessTextures; sw[7].pImageInfo = bindless_i.data();
                sw[8].dstBinding = 9;  sw[8].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; sw[8].pBufferInfo = &mat_i;
                sw[9].dstBinding = 10; sw[9].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; sw[9].pBufferInfo = &tflags_i;
                sw[10].dstBinding = 11; sw[10].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; sw[10].pImageInfo = &hdri_i;
                sw[11].dstBinding = 17; sw[11].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; sw[11].pBufferInfo = &sharc_acc_i;
                sw[12].dstBinding = 18; sw[12].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; sw[12].pBufferInfo = &sharc_res_i;
                sw[13].dstBinding = 19; sw[13].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; sw[13].pBufferInfo = &sharc_st_i;
                sw[14].dstBinding = 21; sw[14].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; sw[14].pBufferInfo = &light_i;
                sw[15].dstBinding = 22; sw[15].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; sw[15].pBufferInfo = &motion_i;

                vkUpdateDescriptorSets(vk_->Device(), static_cast<uint32_t>(sw.size()), sw.data(), 0, nullptr);
                cache.scene_epoch = scene_desc_epoch_;
                descriptor_update_count_++;
                if (!counted_scene_update) {
                    scene_desc_update_count_++;
                    counted_scene_update = true;
                }
            }

            if (cache.rt != &rt || cache.ray_lut_buf != lut_vk_buf ||
                cache.prev_inst_buf != prev_inst_mat_slots_[f][slot].buffer ||
                cache.prev_restir_view != prev_rv || cache.curr_restir_view != curr_rv) {
                VkDescriptorBufferInfo lut_i{lut_vk_buf, 0, VK_WHOLE_SIZE};
                VkDescriptorImageInfo out_hdr_i{VK_NULL_HANDLE, rt.hdr_raw.view, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorImageInfo out_alb_i{VK_NULL_HANDLE, rt.albedo.view, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorImageInfo out_nd_i{VK_NULL_HANDLE, rt.normal_depth.view, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorImageInfo out_ids_i{VK_NULL_HANDLE, rt.ids.view, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorImageInfo out_mv_i{VK_NULL_HANDLE, rt.motion_vec.view, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorBufferInfo prev_inst_i{prev_inst_mat_slots_[f][slot].buffer, 0, VK_WHOLE_SIZE};
                VkDescriptorImageInfo out_spec_i{VK_NULL_HANDLE, rt.hdr_spec_raw.view, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorImageInfo out_smv_i{VK_NULL_HANDLE, rt.spec_motion_vec.view, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorImageInfo prev_r_i{VK_NULL_HANDLE, prev_rv, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorImageInfo curr_r_i{VK_NULL_HANDLE, curr_rv, VK_IMAGE_LAYOUT_GENERAL};

                std::array<VkWriteDescriptorSet, 11> vw{};
                for (auto& w : vw) {
                    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    w.dstSet = dst_set;
                    w.descriptorCount = 1;
                }
                vw[0].dstBinding = 6;  vw[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; vw[0].pBufferInfo = &lut_i;
                vw[1].dstBinding = 12; vw[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;  vw[1].pImageInfo = &out_hdr_i;
                vw[2].dstBinding = 13; vw[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;  vw[2].pImageInfo = &out_alb_i;
                vw[3].dstBinding = 14; vw[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;  vw[3].pImageInfo = &out_nd_i;
                vw[4].dstBinding = 15; vw[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;  vw[4].pImageInfo = &out_ids_i;
                vw[5].dstBinding = 16; vw[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;  vw[5].pImageInfo = &out_mv_i;
                vw[6].dstBinding = 20; vw[6].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; vw[6].pBufferInfo = &prev_inst_i;
                vw[7].dstBinding = 23; vw[7].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;  vw[7].pImageInfo = &out_spec_i;
                vw[8].dstBinding = 24; vw[8].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;  vw[8].pImageInfo = &out_smv_i;
                vw[9].dstBinding = 25; vw[9].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;  vw[9].pImageInfo = &prev_r_i;
                vw[10].dstBinding = 26; vw[10].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; vw[10].pImageInfo = &curr_r_i;

                vkUpdateDescriptorSets(vk_->Device(), static_cast<uint32_t>(vw.size()), vw.data(), 0, nullptr);
                cache.rt = &rt;
                cache.ray_lut_buf = lut_vk_buf;
                cache.prev_inst_buf = prev_inst_mat_slots_[f][slot].buffer;
                cache.prev_restir_view = prev_rv;
                cache.curr_restir_view = curr_rv;
                descriptor_update_count_++;
            }
        }
    }
}

void PhotorealVulkanRenderer::UpdateSharcResolveDescriptorSet() {
    if (!initialized_ || !sharc_accum_buf_.IsValid() || !sharc_resolved_buf_.IsValid()) return;
    VkDescriptorBufferInfo acc_i{sharc_accum_buf_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo res_i{sharc_resolved_buf_.buffer, 0, VK_WHOLE_SIZE};
    std::array<VkWriteDescriptorSet, 2> w{};
    for (uint32_t i = 0; i < 2; ++i) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = sharc_resolve_ds_;
        w[i].dstBinding = i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    }
    w[0].pBufferInfo = &acc_i;
    w[1].pBufferInfo = &res_i;
    vkUpdateDescriptorSets(vk_->Device(), static_cast<uint32_t>(w.size()), w.data(), 0, nullptr);
    descriptor_update_count_++;
}

void PhotorealVulkanRenderer::EnsureSvgfDescriptorSetsCached(uint32_t slot,
                                                             const RenderTargets& rt,
                                                             const CameraTemporalState& st) {
    if (slot >= kMaxBatchedSuiteCameras) return;
    for (uint32_t curr_idx = 0; curr_idx < 2u; ++curr_idx) {
        const uint32_t prev_idx = 1u - curr_idx;
        SvgfDsCacheKey& cache = svgf_ds_cache_[slot][curr_idx];
        if (cache.rt == &rt && cache.st == &st &&
            cache.prev_idx == prev_idx && cache.curr_idx == curr_idx) {
            continue;
        }
        std::array<VkDescriptorImageInfo, 17> infos{};
        infos[0] = {VK_NULL_HANDLE, rt.hdr_raw.view, VK_IMAGE_LAYOUT_GENERAL};
        infos[1] = {VK_NULL_HANDLE, rt.normal_depth.view, VK_IMAGE_LAYOUT_GENERAL};
        infos[2] = {VK_NULL_HANDLE, rt.ids.view, VK_IMAGE_LAYOUT_GENERAL};
        infos[3] = {VK_NULL_HANDLE, rt.motion_vec.view, VK_IMAGE_LAYOUT_GENERAL};

        infos[4] = {VK_NULL_HANDLE, st.hdr[prev_idx].view, VK_IMAGE_LAYOUT_GENERAL};
        infos[5] = {VK_NULL_HANDLE, st.moments[prev_idx].view, VK_IMAGE_LAYOUT_GENERAL};
        infos[6] = {VK_NULL_HANDLE, st.normal_depth[prev_idx].view, VK_IMAGE_LAYOUT_GENERAL};
        infos[7] = {VK_NULL_HANDLE, st.ids[prev_idx].view, VK_IMAGE_LAYOUT_GENERAL};

        infos[8] = {VK_NULL_HANDLE, st.hdr[curr_idx].view, VK_IMAGE_LAYOUT_GENERAL};
        infos[9] = {VK_NULL_HANDLE, st.moments[curr_idx].view, VK_IMAGE_LAYOUT_GENERAL};
        infos[10] = {VK_NULL_HANDLE, rt.svgf_variance_hist.view, VK_IMAGE_LAYOUT_GENERAL};
        infos[11] = {VK_NULL_HANDLE, st.normal_depth[curr_idx].view, VK_IMAGE_LAYOUT_GENERAL};
        infos[12] = {VK_NULL_HANDLE, st.ids[curr_idx].view, VK_IMAGE_LAYOUT_GENERAL};

        infos[13] = {VK_NULL_HANDLE, rt.hdr_spec_raw.view, VK_IMAGE_LAYOUT_GENERAL};
        infos[14] = {VK_NULL_HANDLE, rt.spec_motion_vec.view, VK_IMAGE_LAYOUT_GENERAL};
        infos[15] = {VK_NULL_HANDLE, st.spec_hdr[prev_idx].view, VK_IMAGE_LAYOUT_GENERAL};
        infos[16] = {VK_NULL_HANDLE, st.spec_hdr[curr_idx].view, VK_IMAGE_LAYOUT_GENERAL};

        std::array<VkWriteDescriptorSet, 17> w{};
        for (uint32_t i = 0; i < 17; ++i) {
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet = svgf_ds_slots_[slot][curr_idx];
            w[i].dstBinding = i;
            w[i].descriptorCount = 1;
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            w[i].pImageInfo = &infos[i];
        }
        vkUpdateDescriptorSets(vk_->Device(), static_cast<uint32_t>(w.size()), w.data(), 0, nullptr);
        cache = {&rt, &st, prev_idx, curr_idx};
        descriptor_update_count_++;
    }
}

void PhotorealVulkanRenderer::EnsureDenoiseDescriptorSetsCached(uint32_t slot,
                                                                const RenderTargets& rt,
                                                                const CameraTemporalState* st,
                                                                bool enable_svgf,
                                                                bool enable_denoiser,
                                                                VkBuffer out_packed_buf) {
    if (slot >= kMaxBatchedSuiteCameras) return;
    auto write_one = [&](uint32_t f, VkImageView in_hdr, VkImageView bloom_in,
                         VkImageView out_hdr, VkImageView spec_hdr, VkDescriptorSet target_set) {
        std::array<VkDescriptorImageInfo, 9> infos{};
        infos[0] = {VK_NULL_HANDLE, in_hdr, VK_IMAGE_LAYOUT_GENERAL};
        infos[1] = {VK_NULL_HANDLE, rt.albedo.view, VK_IMAGE_LAYOUT_GENERAL};
        infos[2] = {VK_NULL_HANDLE, rt.normal_depth.view, VK_IMAGE_LAYOUT_GENERAL};
        infos[3] = {VK_NULL_HANDLE, rt.ids.view, VK_IMAGE_LAYOUT_GENERAL};
        infos[4] = {VK_NULL_HANDLE, bloom_in, VK_IMAGE_LAYOUT_GENERAL};
        infos[5] = {VK_NULL_HANDLE, out_hdr, VK_IMAGE_LAYOUT_GENERAL};
        infos[7] = {VK_NULL_HANDLE, rt.svgf_variance_hist.view, VK_IMAGE_LAYOUT_GENERAL};
        infos[8] = {VK_NULL_HANDLE, spec_hdr, VK_IMAGE_LAYOUT_GENERAL};

        VkDescriptorBufferInfo packed_bi{out_packed_buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo ae_bi{ae_stats_buf_[f].buffer,
                                     static_cast<VkDeviceSize>(slot) * ae_stats_stride_,
                                     sizeof(GpuAeStats)};
        VkDescriptorBufferInfo isp_bi{isp_ubo_buf_[f].buffer,
                                      static_cast<VkDeviceSize>(slot) * isp_ubo_stride_,
                                      sizeof(GpuIspSim2RealUbo)};

        std::array<VkWriteDescriptorSet, 11> w{};
        for (uint32_t i = 0; i < 11; ++i) {
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet = target_set;
            w[i].dstBinding = i;
            w[i].descriptorCount = 1;
            if (i == 6u) {
                w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                w[i].pBufferInfo = &packed_bi;
            } else if (i == 9u) {
                w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                w[i].pBufferInfo = &ae_bi;
            } else if (i == 10u) {
                w[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
                w[i].pBufferInfo = &isp_bi;
            } else {
                w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                w[i].pImageInfo = &infos[i];
            }
        }
        vkUpdateDescriptorSets(vk_->Device(), static_cast<uint32_t>(w.size()), w.data(), 0, nullptr);
        descriptor_update_count_++;
    };

    for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
        for (uint32_t p = 0; p < 2u; ++p) {
            VkImageView pre_atrous_v = (enable_svgf && st) ? st->hdr[p].view : rt.hdr_raw.view;
            VkImageView final_hdr_v = enable_denoiser ? rt.hdr_ping.view : pre_atrous_v;
            VkImageView spec_v = (enable_svgf && st) ? st->spec_hdr[p].view : rt.hdr_spec_raw.view;
            DenoiseDsCacheKey& cache = denoise_ds_cache_[f][slot][p];
            if (cache.rt == &rt && cache.pre_atrous_view == pre_atrous_v &&
                cache.final_hdr_view == final_hdr_v && cache.spec_hdr_view == spec_v &&
                cache.out_packed_buf == out_packed_buf) {
                continue;
            }
            auto& dsets = denoise_ds_slots_[f][slot][p];
            write_one(f, pre_atrous_v, rt.bloom_v.view, rt.hdr_ping.view, spec_v, dsets[0]);
            write_one(f, rt.hdr_ping.view, rt.bloom_v.view, rt.hdr_pong.view, spec_v, dsets[1]);
            write_one(f, rt.hdr_pong.view, rt.bloom_v.view, rt.hdr_ping.view, spec_v, dsets[2]);
            write_one(f, final_hdr_v, rt.bloom_v.view, rt.bloom_h.view, spec_v, dsets[3]);
            write_one(f, rt.bloom_h.view, rt.hdr_raw.view, rt.bloom_v.view, spec_v, dsets[4]);
            write_one(f, final_hdr_v, rt.bloom_v.view, rt.hdr_pong.view, spec_v, dsets[5]);
            cache = {&rt, pre_atrous_v, final_hdr_v, spec_v, out_packed_buf};
        }
    }
}

void PhotorealVulkanRenderer::RecordSharcResolve(VkCommandBuffer cmd, uint32_t mode) {
    GpuSharcResolvePush pc{};
    pc.capacity = kSharcCapacity;
    pc.mode = mode;
    pc.max_age = 16;
    pc.decay_factor = 0.85f;
    pc.min_samples = 2.0f;
    pc.max_accum_cnt = 512;

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sharc_resolve_pipe_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sharc_resolve_pipe_layout_,
                            0, 1, &sharc_resolve_ds_, 0, nullptr);
    vkCmdPushConstants(cmd, sharc_resolve_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, (kSharcCapacity + 63u) / 64u, 1, 1);

    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
}

bool PhotorealVulkanRenderer::DispatchSharcResolve(uint32_t mode,
                                                   double* out_gpu_ms,
                                                   std::string* error_out) {
    if (!initialized_ || sharc_resolve_pipe_ == VK_NULL_HANDLE) {
        if (error_out) *error_out = "SHaRC resolve pipeline not initialized";
        return false;
    }

    const bool use_ts = (vk_->TimestampQueryPool() != VK_NULL_HANDLE &&
                         vk_->TimestampQueryCapacity() >= 2);
    auto wall_t0 = std::chrono::steady_clock::now();

    const uint32_t fslot = AcquireFrameSlot();
    VkCommandBuffer cmd = render_cmds_[fslot];
    if (!vk_->BeginCommandBuffer(cmd)) {
        if (error_out) *error_out = "Failed beginning SHaRC resolve command buffer";
        return false;
    }
    if (use_ts) {
        vkCmdResetQueryPool(cmd, vk_->TimestampQueryPool(), 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk_->TimestampQueryPool(), 0);
    }
    RecordSharcResolve(cmd, mode);
    if (use_ts) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk_->TimestampQueryPool(), 1);
    }
    if (!SubmitAndWaitSlot(fslot, error_out)) {
        return false;
    }
    if (mode == 2u) {
        sharc_age_dispatch_count_++;
    }

    double gpu_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - wall_t0).count();
    if (use_ts) {
        std::vector<double> ts;
        if (vk_->ReadTimestampsNs(0, 2, ts) && ts.size() == 2 && ts[1] >= ts[0]) {
            gpu_ms = (ts[1] - ts[0]) * 1e-6;
        }
    }
    if (out_gpu_ms) *out_gpu_ms = gpu_ms;
    return true;
}

PhotorealVulkanRenderer::RenderTargets* PhotorealVulkanRenderer::AcquireRenderTargets(
    uint32_t slot, uint32_t width, uint32_t height, bool enable_external_export,
    std::string* error_out) {
    // Cameras within a single RenderCameraSuite execute sequentially on the same queue with
    // inter-camera barriers and read back into per-slot staging buffers; share transient render
    // targets per (width, height) unless per-camera OPAQUE_FD external buffer isolation is requested.
    const uint32_t pool_slot = enable_external_export ? slot : 0u;
    const RenderTargetsKey want_key{pool_slot, width, height, enable_external_export};
    auto pit = targets_pool_.find(want_key);
    if (pit != targets_pool_.end() && pit->second && pit->second->hdr_raw.IsValid()) {
        pit->second->lru_tick = ++targets_pool_lru_tick_;
        return pit->second.get();
    }

    auto destroy_immediate = [&](RenderTargets& rt) {
        if (!vk_ || !vk_->IsInitialized()) {
            rt = {};
            return;
        }
        vk_->DestroyImage(rt.hdr_raw);
        vk_->DestroyImage(rt.hdr_spec_raw);
        vk_->DestroyImage(rt.hdr_ping);
        vk_->DestroyImage(rt.hdr_pong);
        vk_->DestroyImage(rt.bloom_h);
        vk_->DestroyImage(rt.bloom_v);
        vk_->DestroyImage(rt.svgf_variance_hist);
        vk_->DestroyImage(rt.albedo);
        vk_->DestroyImage(rt.normal_depth);
        vk_->DestroyImage(rt.ids);
        vk_->DestroyImage(rt.motion_vec);
        vk_->DestroyImage(rt.spec_motion_vec);
        vk_->DestroyBuffer(rt.out_packed_buf);
        VulkanExternalInterop::DestroyExportableBuffer(*vk_, rt.out_packed_export);
        rt.width = 0;
        rt.height = 0;
        rt.lru_tick = 0;
    };

    // Zero-stall LRU eviction via DeferredDestroyItem (NEVER calls vkDeviceWaitIdle!).
    while (targets_pool_.size() >= kMaxPooledRenderTargets) {
        auto victim = targets_pool_.begin();
        for (auto cur = targets_pool_.begin(); cur != targets_pool_.end(); ++cur) {
            if (cur->second->lru_tick < victim->second->lru_tick) {
                victim = cur;
            }
        }
        const RenderTargets* victim_ptr = victim->second.get();
        for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
            for (uint32_t s = 0; s < kMaxBatchedSuiteCameras; ++s) {
                for (uint32_t p = 0; p < 2u; ++p) {
                    if (pt_ds_cache_[f][s][p].rt == victim_ptr) pt_ds_cache_[f][s][p].rt = nullptr;
                    if (denoise_ds_cache_[f][s][p].rt == victim_ptr) denoise_ds_cache_[f][s][p] = {};
                }
            }
        }
        for (uint32_t s = 0; s < kMaxBatchedSuiteCameras; ++s) {
            for (uint32_t p = 0; p < 2u; ++p) {
                if (svgf_ds_cache_[s][p].rt == victim_ptr) svgf_ds_cache_[s][p] = {};
            }
        }
        RetireRenderTargetsDeferred(*victim->second);
        targets_pool_.erase(victim);
    }

    auto rt = std::make_unique<RenderTargets>();
    const VkImageUsageFlags img_usage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    const VkMemoryPropertyFlags dev_mem = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const VkDeviceSize packed_bytes = (std::max<VkDeviceSize>(
        static_cast<VkDeviceSize>(width) * height * 4u, 64u) + 3u) & ~VkDeviceSize{3u};
    const VkBufferUsageFlags packed_usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    if (!vk_->CreateImage2D(width, height, VK_FORMAT_R16G16B16A16_SFLOAT, img_usage, dev_mem,
                            VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kRenderTargets, rt->hdr_raw, error_out) ||
        !vk_->CreateImage2D(width, height, VK_FORMAT_R16G16B16A16_SFLOAT, img_usage, dev_mem,
                            VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kRenderTargets, rt->hdr_spec_raw, error_out) ||
        !vk_->CreateImage2D(width, height, VK_FORMAT_R16G16B16A16_SFLOAT, img_usage, dev_mem,
                            VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kLightingDenoise, rt->hdr_ping, error_out) ||
        !vk_->CreateImage2D(width, height, VK_FORMAT_R16G16B16A16_SFLOAT, img_usage, dev_mem,
                            VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kLightingDenoise, rt->hdr_pong, error_out) ||
        !vk_->CreateImage2D(width, height, VK_FORMAT_R16G16B16A16_SFLOAT, img_usage, dev_mem,
                            VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kLightingDenoise, rt->bloom_h, error_out) ||
        !vk_->CreateImage2D(width, height, VK_FORMAT_R16G16B16A16_SFLOAT, img_usage, dev_mem,
                            VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kLightingDenoise, rt->bloom_v, error_out) ||
        !vk_->CreateImage2D(width, height, VK_FORMAT_R16G16_SFLOAT, img_usage, dev_mem,
                            VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kLightingDenoise, rt->svgf_variance_hist, error_out) ||
        !vk_->CreateImage2D(width, height, VK_FORMAT_R16G16B16A16_SFLOAT, img_usage, dev_mem,
                            VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kRenderTargets, rt->albedo, error_out) ||
        !vk_->CreateImage2D(width, height, VK_FORMAT_R32G32B32A32_SFLOAT, img_usage, dev_mem,
                            VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kRenderTargets, rt->normal_depth, error_out) ||
        !vk_->CreateImage2D(width, height, VK_FORMAT_R32G32_UINT, img_usage, dev_mem,
                            VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kRenderTargets, rt->ids, error_out) ||
        !vk_->CreateImage2D(width, height, VK_FORMAT_R16G16B16A16_SFLOAT, img_usage, dev_mem,
                            VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kRenderTargets, rt->motion_vec, error_out) ||
        !vk_->CreateImage2D(width, height, VK_FORMAT_R16G16_SFLOAT, img_usage, dev_mem,
                            VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kRenderTargets, rt->spec_motion_vec, error_out) ||
        !vk_->CreateBuffer(packed_bytes, packed_usage, dev_mem, VramCategory::kOutputBuffers,
                           rt->out_packed_buf, error_out)) {
        destroy_immediate(*rt);
        return nullptr;
    }

    if (enable_external_export) {
        // Optional OPAQUE_FD exportable output buffer (gracefully falls back if external memory unsupported).
        std::string export_err;
        VulkanExternalInterop::CreateExportableBuffer(
            *vk_, packed_bytes, packed_usage, dev_mem, VramCategory::kOutputBuffers,
            rt->out_packed_export, nullptr, &export_err);
    }

    rt->width = width;
    rt->height = height;
    rt->lru_tick = ++targets_pool_lru_tick_;
    RenderTargets* raw_ptr = rt.get();
    targets_pool_[want_key] = std::move(rt);
    return raw_ptr;
}

void PhotorealVulkanRenderer::DestroyRenderTargets() {
    auto destroy_one = [&](RenderTargets& rt) {
        if (!vk_ || !vk_->IsInitialized()) {
            rt = {};
            return;
        }
        vk_->DestroyImage(rt.hdr_raw);
        vk_->DestroyImage(rt.hdr_spec_raw);
        vk_->DestroyImage(rt.hdr_ping);
        vk_->DestroyImage(rt.hdr_pong);
        vk_->DestroyImage(rt.bloom_h);
        vk_->DestroyImage(rt.bloom_v);
        vk_->DestroyImage(rt.svgf_variance_hist);
        vk_->DestroyImage(rt.albedo);
        vk_->DestroyImage(rt.normal_depth);
        vk_->DestroyImage(rt.ids);
        vk_->DestroyImage(rt.motion_vec);
        vk_->DestroyImage(rt.spec_motion_vec);
        vk_->DestroyBuffer(rt.out_packed_buf);
        VulkanExternalInterop::DestroyExportableBuffer(*vk_, rt.out_packed_export);
        rt.width = 0;
        rt.height = 0;
        rt.lru_tick = 0;
    };

    for (auto& kv : targets_pool_) {
        if (kv.second) destroy_one(*kv.second);
    }
    targets_pool_.clear();
}

void PhotorealVulkanRenderer::DestroyReadbackSlots() {
    if (!vk_ || !vk_->IsInitialized()) {
        for (auto& f : readback_slots_) {
            for (auto& s : f) s = {};
        }
        return;
    }
    for (auto& f : readback_slots_) {
        for (auto& s : f) {
            vk_->DestroyBuffer(s.stg_packed);
            vk_->DestroyBuffer(s.stg_hdr);
            vk_->DestroyBuffer(s.stg_raw_hdr);
            vk_->DestroyBuffer(s.stg_nd);
            vk_->DestroyBuffer(s.stg_ids);
            vk_->DestroyBuffer(s.stg_mv);
            vk_->DestroyBuffer(s.stg_vh);
        }
    }
}

PhotorealVulkanRenderer::CameraTemporalState* PhotorealVulkanRenderer::EnsureCameraTemporalState(
    const CameraTemporalKey& key,
    std::string* error_out) {
    auto it = camera_temporal_states_.find(key);
    if (it != camera_temporal_states_.end()) {
        it->second.lru_tick = ++temporal_lru_tick_;
        return &it->second;
    }

    // Enforce bounded VRAM via zero-stall LRU eviction (cap = kMaxCameraTemporalStates).
    while (camera_temporal_states_.size() >= kMaxCameraTemporalStates) {
        auto victim = camera_temporal_states_.begin();
        for (auto cur = camera_temporal_states_.begin(); cur != camera_temporal_states_.end(); ++cur) {
            if (cur->second.lru_tick < victim->second.lru_tick) {
                victim = cur;
            }
        }
        const CameraTemporalState* victim_ptr = &victim->second;
        for (uint32_t s = 0; s < kMaxBatchedSuiteCameras; ++s) {
            for (uint32_t p = 0; p < 2u; ++p) {
                if (svgf_ds_cache_[s][p].st == victim_ptr) svgf_ds_cache_[s][p] = {};
            }
        }
        for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
            for (uint32_t s = 0; s < kMaxBatchedSuiteCameras; ++s) {
                for (uint32_t p = 0; p < 2u; ++p) {
                    if (pt_ds_cache_[f][s][p].prev_restir_view == victim_ptr->restir_reservoirs[0].view ||
                        pt_ds_cache_[f][s][p].prev_restir_view == victim_ptr->restir_reservoirs[1].view ||
                        pt_ds_cache_[f][s][p].curr_restir_view == victim_ptr->restir_reservoirs[0].view ||
                        pt_ds_cache_[f][s][p].curr_restir_view == victim_ptr->restir_reservoirs[1].view) {
                        pt_ds_cache_[f][s][p].rt = nullptr;
                    }
                    if (denoise_ds_cache_[f][s][p].pre_atrous_view == victim_ptr->hdr[0].view ||
                        denoise_ds_cache_[f][s][p].pre_atrous_view == victim_ptr->hdr[1].view ||
                        denoise_ds_cache_[f][s][p].spec_hdr_view == victim_ptr->spec_hdr[0].view ||
                        denoise_ds_cache_[f][s][p].spec_hdr_view == victim_ptr->spec_hdr[1].view) {
                        denoise_ds_cache_[f][s][p] = {};
                    }
                }
            }
        }
        RetireTemporalStateDeferred(victim->second);
        camera_temporal_states_.erase(victim);
    }

    CameraTemporalState st{};
    const VkImageUsageFlags hdr_usage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    const VkImageUsageFlags hist_usage = VK_IMAGE_USAGE_STORAGE_BIT;
    const VkMemoryPropertyFlags dev_mem = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    auto destroy_partial = [&]() {
        for (int i = 0; i < 2; ++i) {
            vk_->DestroyImage(st.hdr[i]);
            vk_->DestroyImage(st.spec_hdr[i]);
            vk_->DestroyImage(st.moments[i]);
            vk_->DestroyImage(st.normal_depth[i]);
            vk_->DestroyImage(st.ids[i]);
            vk_->DestroyImage(st.restir_reservoirs[i]);
        }
    };

    for (int i = 0; i < 2; ++i) {
        if (!vk_->CreateImage2D(key.width, key.height, VK_FORMAT_R16G16B16A16_SFLOAT, hdr_usage, dev_mem,
                                VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kLightingDenoise, st.hdr[i], error_out) ||
            !vk_->CreateImage2D(key.width, key.height, VK_FORMAT_R16G16B16A16_SFLOAT, hist_usage, dev_mem,
                                VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kLightingDenoise, st.spec_hdr[i], error_out) ||
            !vk_->CreateImage2D(key.width, key.height, VK_FORMAT_R16G16_SFLOAT, hist_usage, dev_mem,
                                VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kLightingDenoise, st.moments[i], error_out) ||
            !vk_->CreateImage2D(key.width, key.height, VK_FORMAT_R16G16B16A16_SFLOAT, hist_usage, dev_mem,
                                VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kLightingDenoise, st.normal_depth[i], error_out) ||
            !vk_->CreateImage2D(key.width, key.height, VK_FORMAT_R32_UINT, hist_usage, dev_mem,
                                VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kLightingDenoise, st.ids[i], error_out)) {
            destroy_partial();
            return nullptr;
        }
    }

    // Batch-transition all 10 persistent SVGF temporal history images into VK_IMAGE_LAYOUT_GENERAL in ONE barrier.
    // ReSTIR reservoirs (rg32ui) are allocated lazily on demand via EnsureTemporalRestirBuffers() only when
    // analytic lights are active (zero ReSTIR VRAM footprint in daytime renders).
    VkCommandBuffer cmd = vk_->BeginSingleTimeCommands();
    std::array<VkImage, 10> init_imgs = {
        st.hdr[0].image, st.spec_hdr[0].image, st.moments[0].image,
        st.normal_depth[0].image, st.ids[0].image,
        st.hdr[1].image, st.spec_hdr[1].image, st.moments[1].image,
        st.normal_depth[1].image, st.ids[1].image,
    };
    BatchTransitionImages(cmd, init_imgs.data(), static_cast<uint32_t>(init_imgs.size()),
                          VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                          0, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                          VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    if (!vk_->EndSingleTimeCommands(cmd)) {
        destroy_partial();
        if (error_out) *error_out = "Failed transitioning SVGF temporal history images";
        return nullptr;
    }

    st.adapted_exposure = env_.exposure;
    st.lru_tick = ++temporal_lru_tick_;
    auto res = camera_temporal_states_.emplace(key, std::move(st));
    return &res.first->second;
}

bool PhotorealVulkanRenderer::EnsureTemporalRestirBuffers(CameraTemporalState& st,
                                                          uint32_t width,
                                                          uint32_t height,
                                                          std::string* error_out) {
    if (st.restir_reservoirs[0].IsValid() && st.restir_reservoirs[1].IsValid()) {
        return true;
    }
    const VkImageUsageFlags hist_usage = VK_IMAGE_USAGE_STORAGE_BIT;
    const VkMemoryPropertyFlags dev_mem = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    for (int i = 0; i < 2; ++i) {
        if (!vk_->CreateImage2D(width, height, VK_FORMAT_R32G32_UINT, hist_usage, dev_mem,
                                VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kLightingDenoise,
                                st.restir_reservoirs[i], error_out)) {
            for (int j = 0; j < 2; ++j) {
                vk_->DestroyImage(st.restir_reservoirs[j]);
            }
            return false;
        }
    }
    VkCommandBuffer cmd = vk_->BeginSingleTimeCommands();
    std::array<VkImage, 2> imgs = {st.restir_reservoirs[0].image, st.restir_reservoirs[1].image};
    BatchTransitionImages(cmd, imgs.data(), static_cast<uint32_t>(imgs.size()),
                          VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                          0, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                          VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    if (!vk_->EndSingleTimeCommands(cmd)) {
        for (int j = 0; j < 2; ++j) {
            vk_->DestroyImage(st.restir_reservoirs[j]);
        }
        if (error_out) *error_out = "Failed transitioning ReSTIR temporal reservoir images";
        return false;
    }
    st.has_valid_restir = false;
    return true;
}

void PhotorealVulkanRenderer::DestroyCameraTemporalStates() {
    if (vk_ && vk_->IsInitialized()) {
        for (auto& kv : camera_temporal_states_) {
            for (int i = 0; i < 2; ++i) {
                vk_->DestroyImage(kv.second.hdr[i]);
                vk_->DestroyImage(kv.second.spec_hdr[i]);
                vk_->DestroyImage(kv.second.moments[i]);
                vk_->DestroyImage(kv.second.normal_depth[i]);
                vk_->DestroyImage(kv.second.ids[i]);
                vk_->DestroyImage(kv.second.restir_reservoirs[i]);
            }
        }
    }
    camera_temporal_states_.clear();
}

bool PhotorealVulkanRenderer::PrepareDdgiUpdate(const Vec3f& ego_pos_world,
                                                bool force_reset,
                                                PreparedDdgiUpdate& out_prep,
                                                std::string* error_out) {
    out_prep = {};
    if (!initialized_ || tlas_ == VK_NULL_HANDLE) {
        if (error_out) *error_out = "DDGI update requires initialized renderer and uploaded TLAS";
        return false;
    }
    SyncBindlessBuffers(nullptr);
    SyncAnalyticLightsBuffer(nullptr);

    // 3-tier ego-centered toroidal cascade: 15m / 50m / 150m radii with Z elevation tracking.
    const std::array<float, 3> radii = {15.0f, 50.0f, 150.0f};
    const std::array<float, 3> z_base = {0.6f, 1.0f, 2.0f};
    const std::array<float, 3> z_span = {6.0f, 12.0f, 24.0f};
    const bool full_reset = force_reset || !ddgi_valid_;

    GpuDdgiParamsUbo ubo{};
    std::array<std::array<int32_t, 3>, 3> next_scroll{};
    for (int t = 0; t < 3; ++t) {
        float sx = (2.0f * radii[t]) / static_cast<float>(kDdgiGridX - 1);
        float sy = (2.0f * radii[t]) / static_cast<float>(kDdgiGridY - 1);
        float sz = z_span[t] / static_cast<float>(kDdgiGridZ - 1);
        int32_t scroll_x = static_cast<int32_t>(std::floor(ego_pos_world.x / sx));
        int32_t scroll_y = static_cast<int32_t>(std::floor(ego_pos_world.y / sy));
        int32_t scroll_z = static_cast<int32_t>(std::floor(ego_pos_world.z / sz));
        float snap_x = static_cast<float>(scroll_x) * sx - radii[t];
        float snap_y = static_cast<float>(scroll_y) * sy - radii[t];
        float snap_z = z_base[t] + static_cast<float>(scroll_z) * sz;

        next_scroll[t] = {scroll_x, scroll_y, scroll_z};
        int32_t dx = full_reset ? 0 : (scroll_x - ddgi_scroll_offset_[t][0]);
        int32_t dy = full_reset ? 0 : (scroll_y - ddgi_scroll_offset_[t][1]);
        int32_t dz = full_reset ? 0 : (scroll_z - ddgi_scroll_offset_[t][2]);

        ddgi_tier_origin_[t] = {snap_x, snap_y, snap_z, radii[t]};
        ddgi_tier_spacing_[t] = {sx, sy, sz, 1.0f};
        ubo.tier_origin_radius[t] = {snap_x, snap_y, snap_z, radii[t]};
        ubo.tier_spacing_pad[t] = {sx, sy, sz, 1.0f};
        ubo.tier_scroll[t] = {scroll_x, scroll_y, scroll_z, 0};
        ubo.tier_scroll_delta[t] = {dx, dy, dz, 0};
    }

    Vec3f sdir = env_.sun_dir.Normalized();
    ubo.sun_dir_intensity = {sdir.x, sdir.y, sdir.z, env_.sun_irradiance};
    ubo.sun_color_emissive = {env_.sun_color.x, env_.sun_color.y, env_.sun_color.z, env_.emissive_boost};
    ubo.hdri_params = {env_.hdri_exposure, env_.hdri_rotation_rad, env_.ddgi_hysteresis, env_.wetness};
    ubo.config = {std::clamp(env_.ddgi_rays_per_probe, 8u, 64u),
                  static_cast<uint32_t>(ddgi_update_count_),
                  0xFFu,
                  full_reset ? 1u : 0u};
    const uint32_t dyn_mat_count = static_cast<uint32_t>(
        std::min(pbr_materials_host_.size(), static_cast<size_t>(kMaxDynamicMaterials)));
    ubo.extra_config = {dyn_mat_count, active_analytic_light_count_, 0u, 0u};

    std::memcpy(ddgi_ubo_buf_.mapped, &ubo, sizeof(ubo));
    UpdateDdgiDescriptorSet();

    // Mark DDGI valid immediately so subsequent PrepareBatchCamera calls in the same fused
    // command buffer emit ubo.cam_flags.z = 1 and sample the newly updated probe grid.
    ddgi_valid_ = true;
    out_prep.active = true;
    out_prep.ego_pos_world = ego_pos_world;
    out_prep.next_scroll = next_scroll;
    return true;
}

void PhotorealVulkanRenderer::RecordDdgiUpdate(VkCommandBuffer cmd, uint32_t ts_base) {
    const bool use_ts = (ts_base != UINT32_MAX && vk_->TimestampQueryPool() != VK_NULL_HANDLE &&
                         ts_base + 2u <= vk_->TimestampQueryCapacity());
    if (use_ts) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            vk_->TimestampQueryPool(), ts_base);
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ddgi_pipe_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ddgi_pipe_layout_,
                            0, 1, &ddgi_ds_, 0, nullptr);
    vkCmdDispatch(cmd, (kDdgiTotalProbes + 63u) / 64u, 1, 1);

    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
    if (use_ts) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            vk_->TimestampQueryPool(), ts_base + 1u);
    }
}

void PhotorealVulkanRenderer::CompleteDdgiUpdate(const PreparedDdgiUpdate& prep) {
    if (!prep.active) return;
    ddgi_scroll_offset_ = prep.next_scroll;
    ddgi_valid_ = true;
    ddgi_last_ego_ = prep.ego_pos_world;
    ddgi_last_updated_scene_epoch_ = scene_epoch_;
    ddgi_update_count_++;
    temporal_mgr_.RecordValidSharedLightingFrame();
}

bool PhotorealVulkanRenderer::UpdateDdgiProbes(const Vec3f& ego_pos_world,
                                               bool force_reset,
                                               double* out_gpu_ms,
                                               std::string* error_out) {
    const bool prev_ddgi_valid = ddgi_valid_;
    PreparedDdgiUpdate prep{};
    if (!PrepareDdgiUpdate(ego_pos_world, force_reset, prep, error_out)) {
        return false;
    }

    const bool do_tlas = pending_tlas_build_.pending;
    const uint32_t ts_cap = (vk_->TimestampQueryPool() != VK_NULL_HANDLE)
                                ? vk_->TimestampQueryCapacity()
                                : 0u;
    uint32_t next_ts = 0u;
    uint32_t tlas_ts_base = UINT32_MAX;
    uint32_t ddgi_ts_base = UINT32_MAX;
    if (do_tlas && next_ts + 2u <= ts_cap) {
        tlas_ts_base = next_ts;
        next_ts += 2u;
    }
    if (next_ts + 2u <= ts_cap) {
        ddgi_ts_base = next_ts;
        next_ts += 2u;
    }
    auto wall_t0 = std::chrono::steady_clock::now();

    const uint32_t fslot = AcquireFrameSlot();
    VkCommandBuffer cmd = render_cmds_[fslot];
    if (!vk_->BeginCommandBuffer(cmd)) {
        ddgi_valid_ = prev_ddgi_valid;
        if (error_out) *error_out = "Failed beginning DDGI command buffer";
        return false;
    }
    if (next_ts > 0u) {
        vkCmdResetQueryPool(cmd, vk_->TimestampQueryPool(), 0, next_ts);
    }
    if (do_tlas) {
        RecordPendingTlasBuild(cmd, tlas_ts_base);
    }
    RecordDdgiUpdate(cmd, ddgi_ts_base);

    if (!SubmitAndWaitSlot(fslot, error_out)) {
        ddgi_valid_ = prev_ddgi_valid;
        return false;
    }

    double gpu_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - wall_t0).count();
    std::vector<double> ts;
    const std::vector<double>* ts_ptr = nullptr;
    if (next_ts > 0u && vk_->ReadTimestampsNs(0, next_ts, ts) && ts.size() == next_ts) {
        ts_ptr = &ts;
        if (ddgi_ts_base != UINT32_MAX && ts[ddgi_ts_base + 1u] >= ts[ddgi_ts_base]) {
            gpu_ms = (ts[ddgi_ts_base + 1u] - ts[ddgi_ts_base]) * 1e-6;
        }
    }
    if (do_tlas) {
        CompletePendingTlasBuild(ts_ptr, tlas_ts_base);
    }
    if (out_gpu_ms) *out_gpu_ms = gpu_ms;
    CompleteDdgiUpdate(prep);
    return true;
}

bool PhotorealVulkanRenderer::ReadbackDdgiProbes(std::vector<DdgiProbeData>& out_probes) const {
    if (!initialized_ || !ddgi_probe_buf_.IsValid() || !ddgi_readback_stg_.mapped) return false;
    const VkDeviceSize ddgi_bytes = kDdgiTotalProbes * sizeof(DdgiProbeData);
    VkCommandBuffer cmd = vk_->BeginSingleTimeCommands();
    VkBufferCopy cp{0, 0, ddgi_bytes};
    vkCmdCopyBuffer(cmd, ddgi_probe_buf_.buffer, ddgi_readback_stg_.buffer, 1, &cp);
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
    if (!vk_->EndSingleTimeCommands(cmd)) {
        return false;
    }
    vk_->InvalidateBuffer(ddgi_readback_stg_);
    out_probes.resize(kDdgiTotalProbes);
    std::memcpy(out_probes.data(), ddgi_readback_stg_.mapped, static_cast<size_t>(ddgi_bytes));
    return true;
}

bool PhotorealVulkanRenderer::ReadbackSharcDebugStats(uint32_t& out_occupied,
                                                      uint32_t& out_tombstones) const {
    out_occupied = 0;
    out_tombstones = 0;
    if (!initialized_ || !sharc_accum_buf_.IsValid()) return false;

    const VkDeviceSize bytes = static_cast<VkDeviceSize>(kSharcCapacity) * sizeof(GpuSharcAccumCell);
    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
        VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    VulkanBuffer stg{};
    if (!vk_->CreateBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_mem,
                           VramCategory::kLightingDenoise, stg, nullptr)) {
        return false;
    }
    VkCommandBuffer cmd = vk_->BeginSingleTimeCommands();
    VkBufferCopy cp{0, 0, bytes};
    vkCmdCopyBuffer(cmd, sharc_accum_buf_.buffer, stg.buffer, 1, &cp);
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
    bool ok = vk_->EndSingleTimeCommands(cmd);
    if (ok) {
        vk_->InvalidateBuffer(stg);
        const auto* cells = static_cast<const GpuSharcAccumCell*>(stg.mapped);
        for (uint32_t i = 0; i < kSharcCapacity; ++i) {
            if (cells[i].key_lo == 0xFFFFFFFFu) {
                out_tombstones++;
            } else if (cells[i].key_lo != 0u) {
                out_occupied++;
            }
        }
    }
    vk_->DestroyBuffer(stg);
    return ok;
}

bool PhotorealVulkanRenderer::EvaluateCameraDiscontinuity(const PhotorealCameraView& view,
                                                          const CameraTemporalState* st,
                                                          const ViewHistoryKey& vhk,
                                                          bool& out_reset_ddgi) {
    out_reset_ddgi = false;
    if (view.reset_temporal_history) {
        return true;
    }
    const ViewTemporalHistory* vh = temporal_mgr_.FindViewHistory(vhk);
    if (vh != nullptr && !vh->denoise_valid) {
        return true;
    }
    if (st && st->has_last_pose) {
        const Transform3f& ref_pose = view.has_prev_pose ? view.prev_t_world_cam : st->last_t_world_cam;
        float pos_jump = (view.t_world_cam.translation - ref_pose.translation).Length();
        Quatf q0 = ref_pose.rotation.Normalized();
        Quatf q1 = view.t_world_cam.rotation.Normalized();
        float dot_q = std::clamp(std::abs(q0.x * q1.x + q0.y * q1.y + q0.z * q1.z + q0.w * q1.w), 0.0f, 1.0f);
        float rot_jump_rad = 2.0f * std::acos(dot_q);
        if (pos_jump > 15.0f || rot_jump_rad > 0.785f) {
            TemporalResetRequest req{};
            req.event = TemporalResetEvent::kEgoTeleport;
            req.target_camera_id = vhk.camera_id;
            temporal_mgr_.HandleEvent(req);
            out_reset_ddgi = (pos_jump > 25.0f);
            return true;
        }
    }
    return false;
}

bool PhotorealVulkanRenderer::RenderCamera(const PhotorealCameraView& view,
                                           PhotorealRenderOutput& out,
                                           std::string* error_out) {
    return RenderCameraInternal(view, out, nullptr, false, nullptr, nullptr, nullptr, error_out);
}

bool PhotorealVulkanRenderer::PrepareBatchCamera(const PhotorealCameraView& view,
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
                                                 std::string* error_out) {
    prep = {};
    out = {};
    if (!initialized_ || tlas_ == VK_NULL_HANDLE) {
        out.message = "PhotorealVulkanRenderer not initialized or TLAS not uploaded";
        if (error_out) *error_out = out.message;
        return false;
    }
    if (slot >= kMaxBatchedSuiteCameras || frame_idx >= kMaxFramesInFlight) {
        out.message = "Batch camera slot or frame_idx exceeds limits";
        if (error_out) *error_out = out.message;
        return false;
    }

    uint32_t width = view.width;
    uint32_t height = view.height;
    const bool is_fisheye = (view.projection_kind == CameraProjectionKind::kFisheye);
    if (is_fisheye) {
        if (!view.ray_lut || view.ray_lut->rays.empty()) {
            out.message = "Fisheye PhotorealCameraView requires a valid RayDirectionLut";
            if (error_out) *error_out = out.message;
            return false;
        }
        width = view.ray_lut->width;
        height = view.ray_lut->height;
    }
    if (width == 0 || height == 0) {
        out.message = "Invalid camera resolution";
        if (error_out) *error_out = out.message;
        return false;
    }

    auto layout_opt = MakePackedPixelLayout(view.output_format, width, height, 1,
                                            view.color_matrix, view.color_range, error_out);
    if (!layout_opt.has_value()) {
        out.message = error_out ? *error_out : "Invalid output pixel format layout";
        return false;
    }

    const std::string cam_id = view.camera_id.empty() ? "default_camera" : view.camera_id;
    const ViewHistoryKey vhk{1u, cam_id, static_cast<uint32_t>(view.projection_kind) + 1u, width, height};

    RenderTargets* rt = AcquireRenderTargets(slot, width, height,
                                             view.enable_external_memory_export, error_out);
    if (!rt) {
        out.message = error_out ? *error_out : "AcquireRenderTargets failed";
        return false;
    }

    SyncAnalyticLightsBuffer(nullptr);

    CameraTemporalState* temp_state = nullptr;
    if (view.enable_svgf) {
        CameraTemporalKey tkey{cam_id, width, height, view.projection_kind};
        temp_state = EnsureCameraTemporalState(tkey, error_out);
        if (!temp_state) {
            out.message = error_out ? *error_out : "EnsureCameraTemporalState failed";
            return false;
        }
        if (active_analytic_light_count_ > 0u &&
            !EnsureTemporalRestirBuffers(*temp_state, width, height, error_out)) {
            out.message = error_out ? *error_out : "EnsureTemporalRestirBuffers failed";
            return false;
        }
    }

    bool reset_ddgi_on_teleport = false;
    const bool effective_reset = EvaluateCameraDiscontinuity(view, temp_state, vhk, reset_ddgi_on_teleport);
    if (effective_reset) {
        if (temp_state) {
            temp_state->has_valid_history = false;
            temp_state->has_valid_restir = false;
            temp_state->frame_count = 0;
            temp_state->has_last_pose = false;
            temp_state->last_has_rs = false;
            temp_state->last_rs_weight = 0.0f;
        }
        camera_prev_instance_mats_.erase(cam_id);
        if (reset_ddgi_on_teleport) {
            Vec3f ddgi_anchor = shared_sharc_ego
                                    ? *shared_sharc_ego
                                    : (view.has_ego_pos ? view.ego_pos_world : view.t_world_cam.translation);
            // Only invalidate DDGI if it wasn't already refreshed to the post-teleport anchor.
            if ((ddgi_anchor - ddgi_last_ego_).Length() > 15.0f) {
                ddgi_valid_ = false;
            }
        }
    }

    // Resolve per-camera (or synchronized AE group) auto-exposure state.
    const std::string ae_key = view.shutter.ae_group_lock
                                   ? (view.shutter.ae_group_id.empty() ? std::string("__ae_group__")
                                                                       : view.shutter.ae_group_id)
                                   : cam_id;
    float active_exposure = env_.exposure;
    if (view.shutter.enable_auto_exposure) {
        if (effective_reset || camera_ae_exposure_.find(ae_key) == camera_ae_exposure_.end()) {
            camera_ae_exposure_[ae_key] = std::max(env_.exposure, 0.01f);
        }
        active_exposure = camera_ae_exposure_[ae_key];
    }

    // Bind cached DEVICE_LOCAL fisheye LUT (zero per-frame host memcpy).
    VkBuffer ray_lut_vk_buf = dummy_ray_lut_buf_.buffer;
    if (is_fisheye) {
        if (!EnsureCachedRayLutBuffer(cam_id, view.ray_lut, ray_lut_vk_buf, error_out)) {
            out.message = error_out ? *error_out : "Failed caching DEVICE_LOCAL fisheye LUT buffer";
            return false;
        }
    }

    // Populate this (frame_idx, slot)'s per-camera previous instance model matrices.
    if (!current_instance_ids_.empty() && prev_inst_mat_slots_[frame_idx][slot].mapped) {
        const size_t n_inst = current_instance_ids_.size();
        const auto cam_prev_it = camera_prev_instance_mats_.find(cam_id);
        const bool have_cam_prev = (!effective_reset && cam_prev_it != camera_prev_instance_mats_.end());
        auto* dst_mats = static_cast<std::array<float, 16>*>(prev_inst_mat_slots_[frame_idx][slot].mapped);
        for (size_t i = 0; i < n_inst; ++i) {
            if (i < has_explicit_prev_mat_.size() && has_explicit_prev_mat_[i]) {
                dst_mats[i] = explicit_prev_instance_mats_[i].m;
            } else if (have_cam_prev) {
                auto pit = cam_prev_it->second.find(current_instance_ids_[i]);
                dst_mats[i] = (pit != cam_prev_it->second.end())
                                  ? pit->second.m
                                  : current_instance_model_mats_[i].m;
            } else {
                dst_mats[i] = current_instance_model_mats_[i].m;
            }
        }
    }

    // Populate this (frame_idx, slot)'s PhotorealCameraUbo.
    GpuPhotorealCameraUbo ubo{};
    ubo.cam_to_world = view.t_world_cam.ToMatrix().m;
    float fx = view.intrinsics.fx;
    float fy = view.intrinsics.fy;
    float cx = view.intrinsics.cx;
    float cy = view.intrinsics.cy;
    if (fx <= 0.0f || fy <= 0.0f) {
        fx = static_cast<float>(width) * 0.866f;  // ~60 deg HFOV default
        fy = fx;
        cx = static_cast<float>(width) * 0.5f - 0.5f;
        cy = static_cast<float>(height) * 0.5f - 0.5f;
    }
    ubo.intrinsics = {fx, fy, cx, cy};
    ubo.distortion_k = {view.brown_conrady_k.x, view.brown_conrady_k.y,
                        view.brown_conrady_k.z, view.brown_conrady_k.w};

    Vec3f sdir = env_.sun_dir.Normalized();
    ubo.sun_dir_intensity = {sdir.x, sdir.y, sdir.z, env_.sun_irradiance};
    ubo.sun_color_radius = {env_.sun_color.x, env_.sun_color.y, env_.sun_color.z,
                            env_.sun_angular_radius_rad};
    ubo.env_params = {env_.wetness, env_.hdri_exposure, env_.hdri_rotation_rad, env_.fog_density};
    ubo.haze_color_emissive = {env_.haze_color.x, env_.haze_color.y, env_.haze_color.z,
                               env_.emissive_boost};
    ubo.dims_spp = {width, height, std::clamp(env_.spp, 1u, 64u), std::clamp(env_.max_bounces, 1u, 5u)};
    ubo.cam_flags = {is_fisheye ? 1u : 0u, view.frame_index,
                     (env_.enable_ddgi && ddgi_valid_) ? 1u : 0u, 0xFFu};
    ubo.clip_planes = {0.03f, 600.0f, env_.sun_disk_scale, env_.ddgi_intensity};
    for (int t = 0; t < 3; ++t) {
        ubo.ddgi_tier_origin[t] = {ddgi_tier_origin_[t].x, ddgi_tier_origin_[t].y,
                                   ddgi_tier_origin_[t].z, ddgi_tier_origin_[t].w};
        ubo.ddgi_tier_spacing[t] = {ddgi_tier_spacing_[t].x, ddgi_tier_spacing_[t].y,
                                    ddgi_tier_spacing_[t].z, ddgi_tier_spacing_[t].w};
        ubo.ddgi_tier_scroll[t] = {ddgi_scroll_offset_[t][0], ddgi_scroll_offset_[t][1],
                                   ddgi_scroll_offset_[t][2], 0};
    }

    Transform3f prev_cam = view.t_world_cam;
    bool has_prev_pose = false;
    if (view.has_prev_pose && !effective_reset) {
        prev_cam = view.prev_t_world_cam;
        has_prev_pose = true;
    } else if (temp_state && temp_state->has_last_pose && !effective_reset) {
        prev_cam = temp_state->last_t_world_cam;
        has_prev_pose = true;
    }
    ubo.prev_world_to_cam = prev_cam.Inverse().ToMatrix().m;

    // Rolling shutter & motion blur unit contract fix:
    // Prefer explicit frame_readout_time_s; otherwise treat row_readout_time_s < 5 ms as per-row
    // time (multiply by height) and >= 5 ms as total frame readout time for backward compatibility.
    const bool en_rs = view.shutter.enable_rolling_shutter;
    const bool en_mb = view.shutter.enable_motion_blur;
    uint32_t shutter_flags = (en_rs ? 1u : 0u) | (en_mb ? 2u : 0u);
    float total_readout_s = 0.0f;
    if (view.shutter.frame_readout_time_s > 0.0f) {
        total_readout_s = view.shutter.frame_readout_time_s;
    } else if (view.shutter.row_readout_time_s > 0.0f) {
        total_readout_s = (view.shutter.row_readout_time_s >= 5e-3f)
                              ? view.shutter.row_readout_time_s
                              : (view.shutter.row_readout_time_s * static_cast<float>(height));
    }
    total_readout_s = std::clamp(total_readout_s, 0.0f, 1.0f);
    const float exposure_time_s = std::clamp(view.shutter.exposure_time_s, 0.0f, 1.0f);
    const float frame_dur_s = (view.shutter.frame_duration_s > 1e-6f)
                                  ? view.shutter.frame_duration_s
                                  : (1.0f / 30.0f);

    float rs_weight = 0.0f;
    float mb_weight = 0.0f;
    if (en_rs && !en_mb) {
        rs_weight = (view.shutter.frame_duration_s > 1e-6f)
                        ? std::clamp(total_readout_s / view.shutter.frame_duration_s, 0.0f, 1.0f)
                        : ((total_readout_s > 0.0f) ? 1.0f : 0.0f);
    } else if (!en_rs && en_mb) {
        mb_weight = 1.0f;
    } else if (en_rs && en_mb) {
        if (total_readout_s + exposure_time_s > 1e-7f) {
            rs_weight = total_readout_s / (total_readout_s + exposure_time_s);
            mb_weight = exposure_time_s / (total_readout_s + exposure_time_s);
        } else {
            rs_weight = 0.70f;
            mb_weight = 0.30f;
        }
    }
    Quatf q_start = view.t_world_cam.rotation.Normalized();
    Transform3f tf_end = (shutter_flags != 0u) ? view.shutter.t_world_cam_end : view.t_world_cam;
    Quatf q_end = tf_end.rotation.Normalized();
    if (q_start.x * q_end.x + q_start.y * q_end.y + q_start.z * q_end.z + q_start.w * q_end.w < 0.0f) {
        q_end = {-q_end.x, -q_end.y, -q_end.z, -q_end.w};
    }
    ubo.cam_quat_start = {q_start.x, q_start.y, q_start.z, q_start.w};
    ubo.cam_quat_end = {q_end.x, q_end.y, q_end.z, q_end.w};
    ubo.cam_pos_start_rs = {view.t_world_cam.translation.x, view.t_world_cam.translation.y,
                            view.t_world_cam.translation.z, rs_weight};
    ubo.cam_pos_end_mb = {tf_end.translation.x, tf_end.translation.y,
                          tf_end.translation.z, mb_weight};

    // Previous frame rolling-shutter pose (eliminates current-vs-previous shutter delta mismatch).
    Transform3f prev_tf_end = prev_cam;
    float prev_rs_weight = 0.0f;
    bool prev_has_rs = false;
    if (has_prev_pose && temp_state && temp_state->has_last_pose && !effective_reset) {
        prev_tf_end = temp_state->last_t_world_cam_end;
        prev_rs_weight = temp_state->last_rs_weight;
        prev_has_rs = temp_state->last_has_rs;
    }
    Quatf pq_start = prev_cam.rotation.Normalized();
    Quatf pq_end = prev_tf_end.rotation.Normalized();
    if (pq_start.x * pq_end.x + pq_start.y * pq_end.y + pq_start.z * pq_end.z + pq_start.w * pq_end.w < 0.0f) {
        pq_end = {-pq_end.x, -pq_end.y, -pq_end.z, -pq_end.w};
    }
    ubo.prev_cam_quat_start = {pq_start.x, pq_start.y, pq_start.z, pq_start.w};
    ubo.prev_cam_quat_end = {pq_end.x, pq_end.y, pq_end.z, pq_end.w};
    ubo.prev_cam_pos_start_rs = {prev_cam.translation.x, prev_cam.translation.y,
                                 prev_cam.translation.z, prev_rs_weight};
    ubo.prev_cam_pos_end_flags = {prev_tf_end.translation.x, prev_tf_end.translation.y,
                                  prev_tf_end.translation.z, prev_has_rs ? 1.0f : 0.0f};
    ubo.shutter_time_params = {total_readout_s, exposure_time_s, frame_dur_s,
                               UintToFloatBits(tlas_instance_count_)};
    const bool has_restir_out = (temp_state != nullptr && temp_state->restir_reservoirs[0].IsValid() &&
                                 active_analytic_light_count_ > 0u);
    const bool has_prev_restir = (has_restir_out && temp_state->has_valid_restir && !effective_reset);
    ubo.light_motion_counts = {active_analytic_light_count_, active_moving_instance_count_,
                               has_prev_restir ? 1u : 0u, has_restir_out ? 1u : 0u};

    Vec3f sharc_ego = shared_sharc_ego
                          ? *shared_sharc_ego
                          : (view.has_ego_pos ? view.ego_pos_world
                                              : (ddgi_valid_ ? ddgi_last_ego_ : view.t_world_cam.translation));
    ubo.sharc_ego_params = {sharc_ego.x, sharc_ego.y, sharc_ego.z, 2.0f};

    uint32_t fisheye_kind = 0u;
    if (is_fisheye && view.ray_lut) {
        const RayLutKey& lk = view.ray_lut->key;
        float sx = (lk.scale_x > 1e-6f) ? lk.scale_x : 1.0f;
        float sy = (lk.scale_y > 1e-6f) ? lk.scale_y : 1.0f;
        float f_fx = (lk.fx > 1e-3f) ? lk.fx : (static_cast<float>(width) / std::max(lk.max_fov_rad, 1.0f));
        float f_fy = (lk.fy > 1e-3f) ? lk.fy : f_fx;
        float f_cx = (lk.fx > 1e-3f) ? lk.cx : (static_cast<float>(width) * 0.5f - 0.5f);
        float f_cy = (lk.fy > 1e-3f) ? lk.cy : (static_cast<float>(height) * 0.5f - 0.5f);
        ubo.fisheye_intrinsics = {f_fx, f_fy, f_cx, f_cy};
        if (lk.model_type == CameraModelType::kKannalaBrandt) {
            fisheye_kind = 1u;
            ubo.fisheye_k0_center_scale = {lk.coeffs[0], lk.pixel_center, sx, sy};
            ubo.fisheye_k1_k4 = {lk.coeffs[1], lk.coeffs[2], lk.coeffs[3], lk.coeffs[4]};
        } else if (lk.model_type == CameraModelType::kOpenCvFisheye) {
            fisheye_kind = 1u;
            ubo.fisheye_k0_center_scale = {1.0f, lk.pixel_center, sx, sy};
            ubo.fisheye_k1_k4 = {lk.coeffs[0], lk.coeffs[1], lk.coeffs[2], lk.coeffs[3]};
        } else {
            fisheye_kind = 2u;
            ubo.fisheye_k0_center_scale = {1.0f, lk.pixel_center, sx, sy};
            ubo.fisheye_k1_k4 = {0.0f, 0.0f, 0.0f, 0.0f};
        }
        ubo.fisheye_crop_fov = {static_cast<float>(lk.crop_x), static_cast<float>(lk.crop_y),
                                lk.max_fov_rad, 0.0f};
    }

    ubo.extra_flags = {view.enable_sharc ? 1u : 0u,
                       has_prev_pose ? 1u : 0u,
                       shutter_flags,
                       fisheye_kind};
    const uint32_t dyn_mat_count = static_cast<uint32_t>(
        std::min(pbr_materials_host_.size(), static_cast<size_t>(kMaxDynamicMaterials)));
    const uint32_t flags_w = (rough_orm_mask_ & 0xFFu) |
                             (env_.enable_procedural_road_markings ? (1u << 8u) : 0u) |
                             (env_.enable_denoiser ? (1u << 9u) : 0u) |
                             ((dyn_mat_count & 0xFFFFu) << 16u);
    ubo.tex_format_flags = {base_srgb_mask_, normal_bc5_mask_, kSharcCapacity, flags_w};

    std::memcpy(static_cast<uint8_t*>(pt_ubo_buf_[frame_idx].mapped) + static_cast<size_t>(slot) * pt_ubo_stride_,
                &ubo, sizeof(ubo));
    std::memset(static_cast<uint8_t*>(sharc_stats_buf_[frame_idx].mapped) + static_cast<size_t>(slot) * sharc_stats_stride_,
                0, sizeof(GpuSharcStats));
    std::memset(static_cast<uint8_t*>(ae_stats_buf_[frame_idx].mapped) + static_cast<size_t>(slot) * ae_stats_stride_,
                0, sizeof(GpuAeStats));

    // Populate Sim2Real ISP + GPU Auto-Exposure UBO.
    GpuIspSim2RealUbo isp_ubo{};
    const auto& isp_cfg = view.isp_sim2real;
    isp_ubo.wb_gains_enable = {isp_cfg.white_balance_gains.x, isp_cfg.white_balance_gains.y,
                               isp_cfg.white_balance_gains.z, isp_cfg.enable ? 1.0f : 0.0f};
    isp_ubo.ccm_row0 = {isp_cfg.ccm[0], isp_cfg.ccm[1], isp_cfg.ccm[2], isp_cfg.shot_noise_scale};
    isp_ubo.ccm_row1 = {isp_cfg.ccm[3], isp_cfg.ccm[4], isp_cfg.ccm[5], isp_cfg.read_noise_std};
    isp_ubo.ccm_row2 = {isp_cfg.ccm[6], isp_cfg.ccm[7], isp_cfg.ccm[8], isp_cfg.chromatic_aberration_px};
    float droplet_str = isp_cfg.lens_droplet_strength;
    if (isp_cfg.enable && droplet_str <= 0.0f && env_.wetness > 0.35f) {
        droplet_str = std::clamp((env_.wetness - 0.35f) * 0.65f, 0.0f, 0.5f);
    }
    isp_ubo.lens_fx = {isp_cfg.starburst_strength, droplet_str, env_.wetness,
                       UintToFloatBits(view.frame_index)};
    isp_ubo.ae_flags = {view.shutter.enable_auto_exposure ? 1u : 0u,
                        env_.enable_denoiser ? 1u : 0u, 0u, 0u};
    std::memcpy(static_cast<uint8_t*>(isp_ubo_buf_[frame_idx].mapped) + static_cast<size_t>(slot) * isp_ubo_stride_,
                &isp_ubo, sizeof(isp_ubo));

    // Determine active packed output buffer (exportable OPAQUE_FD if requested & available).
    const bool use_export = (view.enable_external_memory_export && rt->out_packed_export.IsValid());
    VkBuffer active_packed_buf = use_export ? rt->out_packed_export.buffer : rt->out_packed_buf.buffer;
    const int active_exported_fd = use_export ? rt->out_packed_export.memory_fd : -1;

    // Prime cached descriptor sets across [frame_idx][slot][parity] (0 steady-state vkUpdateDescriptorSets).
    EnsurePtDescriptorSetsCached(slot, *rt, temp_state, ray_lut_vk_buf);

    uint32_t prev_idx = 0;
    uint32_t curr_idx = 0;
    if (view.enable_svgf && temp_state) {
        curr_idx = temp_state->write_idx & 1u;
        prev_idx = 1u - curr_idx;
        EnsureSvgfDescriptorSetsCached(slot, *rt, *temp_state);
    }

    VulkanImage& pre_atrous_img =
        (view.enable_svgf && temp_state) ? temp_state->hdr[curr_idx] : rt->hdr_raw;
    VulkanImage& final_hdr_img = env_.enable_denoiser ? rt->hdr_ping : pre_atrous_img;
    const bool final_hdr_is_temporal =
        (view.enable_svgf && temp_state && &final_hdr_img == &temp_state->hdr[curr_idx]);

    EnsureDenoiseDescriptorSetsCached(slot, *rt, temp_state, view.enable_svgf,
                                      env_.enable_denoiser, active_packed_buf);

    // Select GPU-direct packed ISP output format (handles all widths cleanly including non-mod-4/8!).
    const uint32_t color_flags =
        ((view.color_matrix == ColorMatrix::kBT709) ? 1u : 0u) |
        ((view.color_range == ColorRange::kFull) ? 2u : 0u);
    uint32_t gpu_pack_format = 0u;
    bool gpu_direct_packed = false;
    bool need_zero_packed_buf = false;
    VkDeviceSize packed_copy_bytes = static_cast<VkDeviceSize>(width) * height * 4u;
    if (view.output_format == PixelFormat::kRGBA32) {
        gpu_pack_format = 0u;
        gpu_direct_packed = true;
        packed_copy_bytes = static_cast<VkDeviceSize>(width) * height * 4u;
    } else if (view.output_format == PixelFormat::kRGB24) {
        gpu_pack_format = 1u;
        gpu_direct_packed = true;
        need_zero_packed_buf = ((width % 4u) != 0u);
        packed_copy_bytes = static_cast<VkDeviceSize>(width) * height * 3u;
    } else if (view.output_format == PixelFormat::kNV12 && (width % 2u) == 0u && (height % 2u) == 0u) {
        gpu_pack_format = 2u;
        gpu_direct_packed = true;
        need_zero_packed_buf = ((width % 4u) != 0u);
        packed_copy_bytes = (static_cast<VkDeviceSize>(width) * height * 3u) / 2u;
    } else if (view.output_format == PixelFormat::kYUV420 && (width % 2u) == 0u && (height % 2u) == 0u) {
        gpu_pack_format = 3u;
        gpu_direct_packed = true;
        need_zero_packed_buf = ((width % 8u) != 0u);
        packed_copy_bytes = (static_cast<VkDeviceSize>(width) * height * 3u) / 2u;
    }

    // Ensure persistent host-cached staging buffers for BOTH in-flight frames on this slot so
    // steady-state frame 1+ never triggers a fresh staging allocation when rotating frame slots.
    const size_t px_count = static_cast<size_t>(width) * height;
    const bool skip_packed_readback =
        (view.skip_host_readback && use_export && active_exported_fd >= 0);
    const bool need_full_hdr_readback = view.readback_hdr;
    const bool need_vh_readback = view.readback_svgf_history_len && view.enable_svgf && temp_state != nullptr;

    for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
        ReadbackSlot& rs = readback_slots_[f][slot];
        if (!skip_packed_readback && !EnsureHostCachedStaging(rs.stg_packed, packed_copy_bytes, error_out)) {
            out.message = error_out ? *error_out : "Failed ensuring packed output staging buffer";
            return false;
        }
        if (need_full_hdr_readback && !EnsureHostCachedStaging(rs.stg_hdr, px_count * 8u, error_out)) {
            out.message = error_out ? *error_out : "Failed ensuring HDR staging buffer";
            return false;
        }
        if (view.readback_raw_hdr && !EnsureHostCachedStaging(rs.stg_raw_hdr, px_count * 8u, error_out)) {
            out.message = error_out ? *error_out : "Failed ensuring raw HDR staging buffer";
            return false;
        }
        if ((view.readback_depth || view.readback_normals) &&
            !EnsureHostCachedStaging(rs.stg_nd, px_count * 16u, error_out)) {
            out.message = error_out ? *error_out : "Failed ensuring normal/depth staging buffer";
            return false;
        }
        if (view.readback_ids && !EnsureHostCachedStaging(rs.stg_ids, px_count * 8u, error_out)) {
            out.message = error_out ? *error_out : "Failed ensuring IDs staging buffer";
            return false;
        }
        if (view.readback_motion_vectors && !EnsureHostCachedStaging(rs.stg_mv, px_count * 8u, error_out)) {
            out.message = error_out ? *error_out : "Failed ensuring motion vector staging buffer";
            return false;
        }
        if (need_vh_readback && !EnsureHostCachedStaging(rs.stg_vh, px_count * 4u, error_out)) {
            out.message = error_out ? *error_out : "Failed ensuring SVGF history staging buffer";
            return false;
        }
    }

    bool standalone_sharc_age = false;
    if (!in_suite && view.enable_sharc) {
        if (view.sim_timestamp_ns >= 0) {
            standalone_sharc_age = (view.sim_timestamp_ns != sharc_last_aged_sim_time_ns_);
        } else {
            standalone_sharc_age = (sharc_last_aged_scene_epoch_ == UINT64_MAX) ||
                                   (scene_epoch_ != sharc_last_aged_scene_epoch_) ||
                                   (cam_id == sharc_last_aged_cam_id_ &&
                                    view.frame_index != sharc_last_aged_frame_index_);
        }
    }

    prep.view = &view;
    prep.out = &out;
    prep.frame_idx = frame_idx;
    prep.slot = slot;
    prep.width = width;
    prep.height = height;
    prep.rt = rt;
    prep.temp_state = temp_state;
    prep.cam_id = cam_id;
    prep.ae_key = ae_key;
    prep.vhk = vhk;
    prep.layout = *layout_opt;
    prep.gpu_pack_format = gpu_pack_format;
    prep.color_flags = color_flags;
    prep.gpu_direct_packed = gpu_direct_packed;
    prep.need_zero_packed_buf = need_zero_packed_buf;
    prep.skip_packed_readback = skip_packed_readback;
    prep.use_pooled_color = view.use_pooled_color_buffer && (host_color_pool_ != nullptr);
    prep.active_packed_buf = active_packed_buf;
    prep.active_exported_fd = active_exported_fd;
    prep.packed_copy_bytes = packed_copy_bytes;
    prep.is_fisheye = is_fisheye;
    prep.reset_hist = effective_reset;
    prep.prev_idx = prev_idx;
    prep.curr_idx = curr_idx;
    prep.active_exposure = active_exposure;
    prep.current_rs_weight = rs_weight;
    prep.current_has_rs = en_rs;
    prep.current_t_world_cam_end = tf_end;
    prep.need_full_hdr_readback = need_full_hdr_readback;
    prep.need_vh_readback = need_vh_readback;
    prep.final_hdr_is_temporal = final_hdr_is_temporal;
    prep.standalone_sharc_age = standalone_sharc_age;
    // Skip redundant trailing SHaRC resolve after the last camera in a batched suite.
    prep.do_sharc_resolve_after = view.enable_sharc && (!in_suite || !is_last_in_suite);
    prep.ts_base = UINT32_MAX;
    prep.out_primary_rays = out_primary_rays;
    prep.out_sharc_hits = out_sharc_hits;
    prep.out_sharc_misses = out_sharc_misses;
    return true;
}

void PhotorealVulkanRenderer::RecordBatchCamera(VkCommandBuffer cmd,
                                                const PreparedBatchCamera& prep) {
    const PhotorealCameraView& view = *prep.view;
    RenderTargets& rt = *prep.rt;
    ReadbackSlot& rs = readback_slots_[prep.frame_idx][prep.slot];
    const uint32_t width = prep.width;
    const uint32_t height = prep.height;
    const uint32_t gx = (width + 7u) / 8u;
    const uint32_t gy = (height + 7u) / 8u;
    const bool use_ts = (prep.ts_base != UINT32_MAX && vk_->TimestampQueryPool() != VK_NULL_HANDLE);

    // Pure compute-to-compute barrier (NO VK_PIPELINE_STAGE_HOST_BIT / VK_ACCESS_HOST_READ_BIT!).
    auto compute_barrier = [&]() {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    };

    if (use_ts) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            vk_->TimestampQueryPool(), prep.ts_base + 0u);
    }

    // Batch ALL 12 per-frame storage target image layout transitions into ONE vkCmdPipelineBarrier!
    const std::array<VkImage, 12> all_imgs = {
        rt.hdr_raw.image, rt.hdr_spec_raw.image, rt.hdr_ping.image, rt.hdr_pong.image,
        rt.bloom_h.image, rt.bloom_v.image, rt.svgf_variance_hist.image,
        rt.albedo.image, rt.normal_depth.image, rt.ids.image,
        rt.motion_vec.image, rt.spec_motion_vec.image
    };
    BatchTransitionImages(cmd, all_imgs.data(), static_cast<uint32_t>(all_imgs.size()),
                          VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                          VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                          VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

    // Pass A: Photorealistic Multi-Bounce Path Tracer + ReSTIR DI + SHaRC + Split Diffuse/Specular + Motion Vectors.
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pt_pipe_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pt_pipe_layout_,
                            0, 1, &pt_ds_slots_[prep.frame_idx][prep.slot][prep.curr_idx], 0, nullptr);
    vkCmdDispatch(cmd, gx, gy, 1);
    compute_barrier();
    if (use_ts) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            vk_->TimestampQueryPool(), prep.ts_base + 1u);
    }

    // Pass A2: Inline SHaRC resolve (skipped after the last camera in a suite).
    if (prep.do_sharc_resolve_after) {
        RecordSharcResolve(cmd, prep.standalone_sharc_age ? 2u : 1u);
    }
    if (use_ts) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            vk_->TimestampQueryPool(), prep.ts_base + 2u);
    }

    // Pass B0: Per-Camera Isolated SVGF Temporal Reprojection (Diffuse + Virtual-Depth Specular + YCoCg Clamping).
    if (view.enable_svgf && prep.temp_state) {
        GpuSvgfPush svgf_pc{};
        svgf_pc.width = width;
        svgf_pc.height = height;
        svgf_pc.has_prev_history = (prep.temp_state->has_valid_history && !prep.reset_hist) ? 1u : 0u;
        svgf_pc.reset_history = prep.reset_hist ? 1u : 0u;
        svgf_pc.alpha_min = 0.12f;
        svgf_pc.moments_alpha_min = 0.20f;
        svgf_pc.max_rel_depth = 0.05f;
        svgf_pc.min_normal_dot = 0.90f;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, svgf_pipe_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, svgf_pipe_layout_,
                                0, 1, &svgf_ds_slots_[prep.slot][prep.curr_idx], 0, nullptr);
        vkCmdPushConstants(cmd, svgf_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(svgf_pc), &svgf_pc);
        vkCmdDispatch(cmd, gx, gy, 1);
        compute_barrier();
    }
    if (use_ts) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            vk_->TimestampQueryPool(), prep.ts_base + 3u);
    }

    // Pass B: 3-Pass Variance-Guided Edge-Avoiding A-Trous Bilateral Wavelet Denoiser (steps 1 [LDS], 2, 4).
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, denoise_pipe_);
    GpuDenoisePush pc{};
    pc.width = width;
    pc.height = height;
    pc.exposure = prep.active_exposure;
    pc.bloom_threshold = env_.bloom_threshold;
    pc.bloom_strength = env_.enable_bloom ? env_.bloom_strength : 0.0f;
    pc.vignette_strength = env_.vignette_strength;
    pc.use_svgf_variance = (view.enable_svgf && prep.temp_state) ? 1u : 0u;
    pc.out_format = prep.gpu_pack_format;
    pc.color_flags = prep.color_flags;

    const auto& dsets = denoise_ds_slots_[prep.frame_idx][prep.slot][prep.curr_idx];
    if (env_.enable_denoiser) {
        const std::array<int32_t, 3> steps = {1, 2, 4};
        for (int pass = 0; pass < 3; ++pass) {
            pc.mode = 0u;
            pc.step_size = steps[pass];
            pc.remodulate_out = (pass == 2) ? 1u : 0u;
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, denoise_pipe_layout_,
                                    0, 1, &dsets[pass], 0, nullptr);
            vkCmdPushConstants(cmd, denoise_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, gx, gy, 1);
            compute_barrier();
        }
        pc.remodulate_out = 0u;
    }
    if (use_ts) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            vk_->TimestampQueryPool(), prep.ts_base + 4u);
    }

    // Pass C: Separable HDR Bloom (LDS-tiled Bright-Pass + H, then LDS-tiled V).
    if (env_.enable_bloom && env_.bloom_strength > 1e-4f) {
        int32_t bloom_step = std::max(1, static_cast<int32_t>(width / 320));
        pc.mode = 1u;
        pc.step_size = bloom_step;
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, denoise_pipe_layout_,
                                0, 1, &dsets[3], 0, nullptr);
        vkCmdPushConstants(cmd, denoise_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, gx, gy, 1);
        compute_barrier();

        pc.mode = 2u;
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, denoise_pipe_layout_,
                                0, 1, &dsets[4], 0, nullptr);
        vkCmdPushConstants(cmd, denoise_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, gx, gy, 1);
        compute_barrier();
    }
    if (use_ts) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            vk_->TimestampQueryPool(), prep.ts_base + 5u);
    }

    // Pass D: Sim2Real ISP + ACES Filmic + Vignette + GPU Auto-Exposure Reduction + Direct Packed Encode.
    if (prep.need_zero_packed_buf) {
        // Unaligned RGB24/NV12/YUV420 widths pack bytes via atomicOr, so clear the buffer first.
        const VkDeviceSize aligned_fill = (prep.packed_copy_bytes + 3u) & ~VkDeviceSize{3u};
        vkCmdFillBuffer(cmd, prep.active_packed_buf, 0, aligned_fill, 0u);
        VkBufferMemoryBarrier bb{};
        bb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        bb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        bb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bb.buffer = prep.active_packed_buf;
        bb.offset = 0;
        bb.size = aligned_fill;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 1, &bb, 0, nullptr);
    } else {
        VkBufferMemoryBarrier bb{};
        bb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        bb.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        bb.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bb.buffer = prep.active_packed_buf;
        bb.offset = 0;
        bb.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 1, &bb, 0, nullptr);
    }
    pc.mode = 3u;
    pc.step_size = 1;
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, denoise_pipe_layout_,
                            0, 1, &dsets[5], 0, nullptr);
    vkCmdPushConstants(cmd, denoise_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, gx, gy, 1);
    if (use_ts) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            vk_->TimestampQueryPool(), prep.ts_base + 6u);
    }

    // Pass E: Copy GPU-encoded packed buffer + optional readbacks into persistent host-cached staging.
    {
        VkBufferMemoryBarrier bb{};
        bb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        bb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        bb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_MEMORY_READ_BIT;
        bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bb.buffer = prep.active_packed_buf;
        bb.offset = 0;
        bb.size = prep.packed_copy_bytes;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             0, 0, nullptr, 1, &bb, 0, nullptr);
    }
    if (!prep.skip_packed_readback) {
        VkBufferCopy packed_cp{0, 0, prep.packed_copy_bytes};
        vkCmdCopyBuffer(cmd, prep.active_packed_buf, rs.stg_packed.buffer, 1, &packed_cp);
    }

    auto copy_img_to_buf = [&](VulkanImage& img, VulkanBuffer& dst, bool restore_general = false) {
        TransitionImageLayout(cmd, img.image, 1,
                              VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                              VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy cp{};
        cp.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        cp.imageSubresource.layerCount = 1;
        cp.imageExtent = {width, height, 1};
        vkCmdCopyImageToBuffer(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               dst.buffer, 1, &cp);
        if (restore_general) {
            TransitionImageLayout(cmd, img.image, 1,
                                  VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                                  VK_ACCESS_TRANSFER_READ_BIT,
                                  VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                  VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }
    };

    VulkanImage& pre_atrous_img =
        (view.enable_svgf && prep.temp_state) ? prep.temp_state->hdr[prep.curr_idx] : rt.hdr_raw;
    VulkanImage& final_hdr_img = env_.enable_denoiser ? rt.hdr_ping : pre_atrous_img;

    bool final_hdr_transitioned_to_src = false;
    if (prep.need_full_hdr_readback) {
        copy_img_to_buf(final_hdr_img, rs.stg_hdr, prep.final_hdr_is_temporal);
        final_hdr_transitioned_to_src = !prep.final_hdr_is_temporal;
    }
    if (view.readback_raw_hdr) {
        if (&final_hdr_img == &rt.hdr_raw && final_hdr_transitioned_to_src) {
            VkBufferImageCopy cp{};
            cp.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            cp.imageSubresource.layerCount = 1;
            cp.imageExtent = {width, height, 1};
            vkCmdCopyImageToBuffer(cmd, rt.hdr_raw.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   rs.stg_raw_hdr.buffer, 1, &cp);
        } else {
            copy_img_to_buf(rt.hdr_raw, rs.stg_raw_hdr);
        }
    }
    if (view.readback_depth || view.readback_normals) {
        copy_img_to_buf(rt.normal_depth, rs.stg_nd);
    }
    if (view.readback_ids) {
        copy_img_to_buf(rt.ids, rs.stg_ids);
    }
    if (view.readback_motion_vectors) {
        copy_img_to_buf(rt.motion_vec, rs.stg_mv);
    }
    if (prep.need_vh_readback) {
        copy_img_to_buf(rt.svgf_variance_hist, rs.stg_vh);
    }
    {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    if (use_ts) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            vk_->TimestampQueryPool(), prep.ts_base + 7u);
    }
}

void PhotorealVulkanRenderer::InvalidateBatchCameraStaging(const PreparedBatchCamera& prep) {
    const PhotorealCameraView& view = *prep.view;
    ReadbackSlot& rs = readback_slots_[prep.frame_idx][prep.slot];
    if (!prep.skip_packed_readback) vk_->InvalidateBuffer(rs.stg_packed);
    if (prep.need_full_hdr_readback) vk_->InvalidateBuffer(rs.stg_hdr);
    if (view.readback_raw_hdr) vk_->InvalidateBuffer(rs.stg_raw_hdr);
    if (view.readback_depth || view.readback_normals) vk_->InvalidateBuffer(rs.stg_nd);
    if (view.readback_ids) vk_->InvalidateBuffer(rs.stg_ids);
    if (view.readback_motion_vectors) vk_->InvalidateBuffer(rs.stg_mv);
    if (prep.need_vh_readback) vk_->InvalidateBuffer(rs.stg_vh);
}

bool PhotorealVulkanRenderer::CopyBatchCameraReadback(const PreparedBatchCamera& prep,
                                                      std::string* error_out) {
    const PhotorealCameraView& view = *prep.view;
    PhotorealRenderOutput& out = *prep.out;
    ReadbackSlot& rs = readback_slots_[prep.frame_idx][prep.slot];
    const uint32_t width = prep.width;
    const uint32_t height = prep.height;
    const size_t px_count = static_cast<size_t>(width) * height;

    out.width = width;
    out.height = height;
    out.color_layout = prep.layout;
    out.adapted_exposure = prep.active_exposure;
    out.exported_packed_fd = prep.active_exported_fd;

    if (!prep.skip_packed_readback) {
        if (prep.gpu_direct_packed) {
            const size_t copy_bytes = static_cast<size_t>(prep.packed_copy_bytes);
            if (prep.use_pooled_color && host_color_pool_) {
                auto pooled = host_color_pool_->Acquire(copy_bytes);
                std::memcpy(pooled->data(), rs.stg_packed.mapped, copy_bytes);
                out.pooled_encoded_color = std::move(pooled);
                out.encoded_color.clear();
            } else {
                out.encoded_color.resize(copy_bytes);
                std::memcpy(out.encoded_color.data(), rs.stg_packed.mapped, copy_bytes);
                out.pooled_encoded_color.reset();
            }
        } else {
            const auto* ldr_bytes = static_cast<const uint8_t*>(rs.stg_packed.mapped);
            if (prep.use_pooled_color && host_color_pool_) {
                auto pooled = host_color_pool_->Acquire(prep.layout.total_bytes);
                if (!EncodeSrgbRgba8ToPixelFormat(ldr_bytes, width, height, out.color_layout,
                                                  *pooled, error_out)) {
                    out.message = error_out ? *error_out : "Failed encoding pixel output";
                    return false;
                }
                out.pooled_encoded_color = std::move(pooled);
                out.encoded_color.clear();
            } else {
                if (!EncodeSrgbRgba8ToPixelFormat(ldr_bytes, width, height, out.color_layout,
                                                  out.encoded_color, error_out)) {
                    out.message = error_out ? *error_out : "Failed encoding pixel output";
                    return false;
                }
                out.pooled_encoded_color.reset();
            }
        }
    } else {
        out.encoded_color.clear();
        out.pooled_encoded_color.reset();
    }

    if (view.readback_hdr) {
        out.hdr_color.resize(px_count);
        const auto* hdr_fp16 = static_cast<const uint16_t*>(rs.stg_hdr.mapped);
        const bool alpha_is_aux = prep.final_hdr_is_temporal || env_.enable_denoiser;
        for (size_t i = 0; i < px_count; ++i) {
            out.hdr_color[i] = {
                HalfToFloat(hdr_fp16[i * 4 + 0]),
                HalfToFloat(hdr_fp16[i * 4 + 1]),
                HalfToFloat(hdr_fp16[i * 4 + 2]),
                alpha_is_aux ? 1.0f : HalfToFloat(hdr_fp16[i * 4 + 3]),
            };
        }
    }
    if (view.readback_raw_hdr) {
        out.raw_hdr_color.resize(px_count);
        const auto* raw_fp16 = static_cast<const uint16_t*>(rs.stg_raw_hdr.mapped);
        for (size_t i = 0; i < px_count; ++i) {
            out.raw_hdr_color[i] = {
                HalfToFloat(raw_fp16[i * 4 + 0]),
                HalfToFloat(raw_fp16[i * 4 + 1]),
                HalfToFloat(raw_fp16[i * 4 + 2]),
                HalfToFloat(raw_fp16[i * 4 + 3]),
            };
        }
    }
    if (view.readback_depth || view.readback_normals) {
        const auto* nd = static_cast<const Vec4f*>(rs.stg_nd.mapped);
        if (view.readback_depth) out.depth_m.resize(px_count);
        if (view.readback_normals) out.world_normals.resize(px_count);
        for (size_t i = 0; i < px_count; ++i) {
            if (view.readback_depth) out.depth_m[i] = nd[i].w;
            if (view.readback_normals) out.world_normals[i] = {nd[i].x, nd[i].y, nd[i].z};
        }
    }
    if (view.readback_ids) {
        const auto* ids = static_cast<const uint32_t*>(rs.stg_ids.mapped);
        out.instance_ids.resize(px_count);
        out.material_ids.resize(px_count);
        out.semantic_ids.resize(px_count);
        for (size_t i = 0; i < px_count; ++i) {
            out.instance_ids[i] = ids[i * 2 + 0];
            uint32_t packed = ids[i * 2 + 1];
            out.material_ids[i] = packed & 0xFFFFu;
            out.semantic_ids[i] = (packed >> 16u) & 0xFFFFu;
        }
    }
    if (view.readback_motion_vectors) {
        const auto* mv_fp16 = static_cast<const uint16_t*>(rs.stg_mv.mapped);
        out.motion_vectors.resize(px_count);
        for (size_t i = 0; i < px_count; ++i) {
            out.motion_vectors[i] = {HalfToFloat(mv_fp16[i * 4 + 0]),
                                     HalfToFloat(mv_fp16[i * 4 + 1])};
        }
    }
    if (prep.need_vh_readback) {
        const auto* vh_fp16 = static_cast<const uint16_t*>(rs.stg_vh.mapped);
        out.svgf_history_len.resize(px_count);
        for (size_t i = 0; i < px_count; ++i) {
            out.svgf_history_len[i] = HalfToFloat(vh_fp16[i * 2 + 1]);
        }
    }
    return true;
}

bool PhotorealVulkanRenderer::FinalizeBatchCamera(const PreparedBatchCamera& prep,
                                                  const std::vector<double>* all_ts_ns,
                                                  double fallback_wall_ms,
                                                  double ddgi_ms,
                                                  bool in_suite,
                                                  bool already_copied,
                                                  std::string* error_out) {
    const PhotorealCameraView& view = *prep.view;
    PhotorealRenderOutput& out = *prep.out;
    const uint32_t width = prep.width;
    const uint32_t height = prep.height;

    if (!in_suite && prep.standalone_sharc_age) {
        sharc_age_dispatch_count_++;
        if (view.sim_timestamp_ns >= 0) {
            sharc_last_aged_sim_time_ns_ = view.sim_timestamp_ns;
        }
        sharc_last_aged_scene_epoch_ = scene_epoch_;
        sharc_last_aged_frame_index_ = view.frame_index;
        sharc_last_aged_cam_id_ = prep.cam_id;
    }

    // Read back this (frame_idx, slot)'s GPU SHaRC ray statistics.
    GpuSharcStats gpu_stats{};
    std::memcpy(&gpu_stats,
                static_cast<const uint8_t*>(sharc_stats_buf_[prep.frame_idx].mapped) +
                    static_cast<size_t>(prep.slot) * sharc_stats_stride_,
                sizeof(gpu_stats));
    if (prep.out_primary_rays) *prep.out_primary_rays = gpu_stats.primary_rays;
    if (prep.out_sharc_hits) *prep.out_sharc_hits = gpu_stats.sharc_hits;
    if (prep.out_sharc_misses) *prep.out_sharc_misses = gpu_stats.sharc_misses;

    // Advance per-camera temporal state (including ReSTIR & previous rolling-shutter delta).
    if (view.enable_svgf && prep.temp_state) {
        prep.temp_state->write_idx = 1u - prep.curr_idx;
        prep.temp_state->has_valid_history = true;
        prep.temp_state->has_valid_restir =
            (prep.temp_state->restir_reservoirs[0].IsValid() && active_analytic_light_count_ > 0u);
        prep.temp_state->frame_count++;
        prep.temp_state->last_t_world_cam = view.t_world_cam;
        prep.temp_state->last_t_world_cam_end = prep.current_t_world_cam_end;
        prep.temp_state->last_rs_weight = prep.current_rs_weight;
        prep.temp_state->last_has_rs = prep.current_has_rs;
        prep.temp_state->has_last_pose = true;
    }
    if (!current_instance_ids_.empty()) {
        auto& cam_map = camera_prev_instance_mats_[prep.cam_id];
        cam_map.clear();
        cam_map.reserve(current_instance_ids_.size());
        for (size_t i = 0; i < current_instance_ids_.size(); ++i) {
            cam_map[current_instance_ids_[i]] = current_instance_model_mats_[i];
        }
    }
    temporal_mgr_.RecordValidFrame(prep.vhk, view.t_world_cam);

    if (!already_copied) {
        InvalidateBatchCameraStaging(prep);
        if (!CopyBatchCameraReadback(prep, error_out)) {
            return false;
        }
    }

    // Invoke optional Wave 2A ExternalExportHook when an OPAQUE_FD buffer was populated.
    if (external_export_hook_ && prep.active_exported_fd >= 0 && prep.rt &&
        prep.rt->out_packed_export.IsValid()) {
        ExternalExportBufferInfo info{};
        info.camera_id = prep.cam_id;
        info.width = width;
        info.height = height;
        info.format = view.output_format;
        info.buffer = prep.rt->out_packed_export.buffer;
        info.size_bytes = prep.packed_copy_bytes;
        info.opaque_fd = prep.active_exported_fd;
        info.frame_index = view.frame_index;
        external_export_hook_(info);
    }

    // GPU-computed Auto-Exposure update (reads tiny 16-byte GPU reduction instead of CPU HalfToFloat loop!).
    if (view.shutter.enable_auto_exposure && ae_stats_buf_[prep.frame_idx].mapped) {
        GpuAeStats ae{};
        std::memcpy(&ae,
                    static_cast<const uint8_t*>(ae_stats_buf_[prep.frame_idx].mapped) +
                        static_cast<size_t>(prep.slot) * ae_stats_stride_,
                    sizeof(ae));
        if (ae.valid_wg_cnt > 0u) {
            float mean_log_lum = (static_cast<float>(ae.log_lum_fixed) /
                                  (1024.0f * static_cast<float>(ae.valid_wg_cnt))) - 8.0f;
            float log_avg_lum = std::exp(mean_log_lum);
            float target_luma = std::clamp(view.shutter.ae_target_luma, 0.02f, 2.0f);
            float target_exp = std::clamp(target_luma / std::max(log_avg_lum, 1e-4f), 0.02f, 20.0f);
            float speed = std::clamp(view.shutter.ae_adapt_speed, 0.01f, 1.0f);
            float log_curr = std::log(std::max(prep.active_exposure, 1e-4f));
            float log_tgt = std::log(target_exp);
            float next_exp = std::clamp(std::exp(log_curr + speed * (log_tgt - log_curr)), 0.02f, 20.0f);
            camera_ae_exposure_[prep.ae_key] = next_exp;
            if (prep.temp_state) {
                prep.temp_state->adapted_exposure = next_exp;
                prep.temp_state->ae_initialized = true;
            }
        }
    }

    // Populate GPU timings strictly from real Vulkan hardware timestamp queries.
    out.stage_gpu_ms.fill(0.0);
    double tlas_ms = 0.0;
    if (!in_suite && last_tlas_gpu_ns_ > 0) {
        tlas_ms = static_cast<double>(last_tlas_gpu_ns_) * 1e-6;
        last_tlas_gpu_ns_ = 0;
    }
    out.stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k02_BlasTlas)] = tlas_ms;

    double pt_ms = fallback_wall_ms;
    double sharc_ms = 0.0;
    double svgf_ms = 0.0;
    double atrous_ms = 0.0;
    double bloom_ms = 0.0;
    double isp_ms = 0.0;
    double copy_ms = 0.0;
    if (all_ts_ns && prep.ts_base != UINT32_MAX && prep.ts_base + 8u <= all_ts_ns->size()) {
        const double* ts = all_ts_ns->data() + prep.ts_base;
        if (ts[7] >= ts[0]) {
            pt_ms = std::max(0.0, (ts[1] - ts[0]) * 1e-6);
            sharc_ms = std::max(0.0, (ts[2] - ts[1]) * 1e-6);
            svgf_ms = std::max(0.0, (ts[3] - ts[2]) * 1e-6);
            atrous_ms = std::max(0.0, (ts[4] - ts[3]) * 1e-6);
            bloom_ms = std::max(0.0, (ts[5] - ts[4]) * 1e-6);
            isp_ms = std::max(0.0, (ts[6] - ts[5]) * 1e-6);
            copy_ms = std::max(0.0, (ts[7] - ts[6]) * 1e-6);
        }
    }
    if (prep.is_fisheye) {
        out.stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k05_FisheyePrimaryRay)] = pt_ms;
    } else {
        out.stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k04_PerspectiveGeometry)] = pt_ms;
    }
    out.stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k07_DdgiIndirect)] = ddgi_ms + sharc_ms;
    out.stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k09_Denoise)] = svgf_ms + atrous_ms;
    out.stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k10_DistortionAndIsp)] = bloom_ms + isp_ms;
    out.stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k11_OutputAndConvert)] = copy_ms;

    double sum = 0.0;
    for (double s : out.stage_gpu_ms) sum += s;
    out.total_gpu_ms = sum;
    out.ok = true;
    out.message = "ok";
    return true;
}

bool PhotorealVulkanRenderer::RenderCameraInternal(const PhotorealCameraView& view,
                                                   PhotorealRenderOutput& out,
                                                   const Vec3f* shared_sharc_ego,
                                                   bool in_suite,
                                                   uint64_t* out_primary_rays,
                                                   uint64_t* out_sharc_hits,
                                                   uint64_t* out_sharc_misses,
                                                   std::string* error_out) {
    out = {};
    if (!initialized_ || tlas_ == VK_NULL_HANDLE) {
        out.message = "PhotorealVulkanRenderer not initialized or TLAS not uploaded";
        if (error_out) *error_out = out.message;
        return false;
    }

    if (analytic_lights_dirty_) {
        if (!SyncAnalyticLightsBuffer(error_out)) {
            out.message = error_out ? *error_out : "Failed syncing analytic lights buffer";
            return false;
        }
    }

    // Prepare fused DDGI update BEFORE PrepareBatchCamera so ubo.cam_flags.z = 1 and both
    // TLAS + DDGI + SHaRC + Camera execute in ONE single VkCommandBuffer and vkQueueSubmit!
    const bool prev_ddgi_valid = ddgi_valid_;
    PreparedDdgiUpdate ddgi_prep{};
    if (!in_suite && env_.enable_ddgi) {
        Vec3f ddgi_anchor = view.has_ego_pos ? view.ego_pos_world : view.t_world_cam.translation;
        const std::string cam_id = view.camera_id.empty() ? "default_camera" : view.camera_id;
        const uint32_t w = (view.projection_kind == CameraProjectionKind::kFisheye && view.ray_lut)
                               ? view.ray_lut->width
                               : view.width;
        const uint32_t h = (view.projection_kind == CameraProjectionKind::kFisheye && view.ray_lut)
                               ? view.ray_lut->height
                               : view.height;
        auto tit = camera_temporal_states_.find(CameraTemporalKey{cam_id, w, h, view.projection_kind});
        if (tit != camera_temporal_states_.end() && tit->second.has_last_pose) {
            const Transform3f& ref_pose = view.has_prev_pose ? view.prev_t_world_cam : tit->second.last_t_world_cam;
            if ((view.t_world_cam.translation - ref_pose.translation).Length() > 25.0f) {
                ddgi_valid_ = false;
            }
        }
        float move_dist = (ddgi_anchor - ddgi_last_ego_).Length();
        if (move_dist > 25.0f) {
            ddgi_valid_ = false;
        }
        const float move_thresh = view.has_ego_pos ? 2.5f : 4.5f;
        const bool need_ddgi = !ddgi_valid_ ||
                               (move_dist > move_thresh &&
                                (ddgi_last_updated_scene_epoch_ != scene_epoch_ || view.has_ego_pos));
        if (need_ddgi) {
            if (!PrepareDdgiUpdate(ddgi_anchor, !ddgi_valid_, ddgi_prep, error_out)) {
                out.message = error_out ? *error_out : "DDGI probe prepare failed";
                return false;
            }
        }
    }

    const uint32_t frame_idx = AcquireFrameSlot();
    VkCommandBuffer cmd = render_cmds_[frame_idx];

    PreparedBatchCamera prep{};
    if (!PrepareBatchCamera(view, out, frame_idx, 0u, shared_sharc_ego, in_suite, true,
                            out_primary_rays, out_sharc_hits, out_sharc_misses, prep, error_out)) {
        if (ddgi_prep.active) ddgi_valid_ = prev_ddgi_valid;
        return false;
    }

    const bool do_tlas = pending_tlas_build_.pending;
    const uint32_t ts_cap = (vk_->TimestampQueryPool() != VK_NULL_HANDLE)
                                ? vk_->TimestampQueryCapacity()
                                : 0u;
    uint32_t next_ts = 0u;
    uint32_t tlas_ts_base = UINT32_MAX;
    uint32_t ddgi_ts_base = UINT32_MAX;
    if (do_tlas && next_ts + 2u <= ts_cap) {
        tlas_ts_base = next_ts;
        next_ts += 2u;
    }
    if (ddgi_prep.active && next_ts + 2u <= ts_cap) {
        ddgi_ts_base = next_ts;
        next_ts += 2u;
    }
    if (next_ts + 8u <= ts_cap) {
        prep.ts_base = next_ts;
        next_ts += 8u;
    }
    const uint32_t total_ts = next_ts;

    if (!vk_->BeginCommandBuffer(cmd)) {
        if (ddgi_prep.active) ddgi_valid_ = prev_ddgi_valid;
        out.message = "Failed beginning photoreal camera command buffer";
        if (error_out) *error_out = out.message;
        return false;
    }
    if (total_ts > 0u) {
        vkCmdResetQueryPool(cmd, vk_->TimestampQueryPool(), 0, total_ts);
    }
    if (do_tlas) {
        RecordPendingTlasBuild(cmd, tlas_ts_base);
    }
    if (ddgi_prep.active) {
        RecordDdgiUpdate(cmd, ddgi_ts_base);
    }
    if (!in_suite && sharc_dirty_reset_) {
        RecordSharcResolve(cmd, 0u);
        sharc_dirty_reset_ = false;
    }

    RecordBatchCamera(cmd, prep);

    auto wall_t0 = std::chrono::steady_clock::now();
    bool ok = SubmitAndWaitSlot(frame_idx, error_out);
    double wall_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - wall_t0).count();
    if (!ok) {
        if (ddgi_prep.active) ddgi_valid_ = prev_ddgi_valid;
        out.message = error_out ? *error_out : "PhotorealVulkanRenderer command buffer submission failed";
        return false;
    }
    batch_submit_count_++;

    vk_->InvalidateBuffer(sharc_stats_buf_[frame_idx]);
    vk_->InvalidateBuffer(ae_stats_buf_[frame_idx]);
    std::vector<double> ts;
    const std::vector<double>* ts_ptr = nullptr;
    if (total_ts > 0u && vk_->ReadTimestampsNs(0, total_ts, ts) && ts.size() == total_ts) {
        ts_ptr = &ts;
    }
    if (do_tlas) {
        CompletePendingTlasBuild(ts_ptr, tlas_ts_base);
    }
    double ddgi_ms = 0.0;
    if (ddgi_prep.active) {
        if (ts_ptr && ddgi_ts_base != UINT32_MAX &&
            (*ts_ptr)[ddgi_ts_base + 1u] >= (*ts_ptr)[ddgi_ts_base]) {
            ddgi_ms = ((*ts_ptr)[ddgi_ts_base + 1u] - (*ts_ptr)[ddgi_ts_base]) * 1e-6;
        }
        CompleteDdgiUpdate(ddgi_prep);
    }

    return FinalizeBatchCamera(prep, ts_ptr, wall_ms, ddgi_ms, in_suite, false, error_out);
}

bool PhotorealVulkanRenderer::RenderCameraSuite(const std::vector<PhotorealCameraView>& views,
                                                std::vector<PhotorealRenderOutput>& outputs,
                                                MultiCamOverlapStats* stats_out,
                                                std::string* error_out) {
    outputs.clear();
    if (stats_out) *stats_out = {};
    if (!initialized_ || tlas_ == VK_NULL_HANDLE) {
        if (error_out) *error_out = "PhotorealVulkanRenderer not initialized or TLAS not uploaded";
        return false;
    }
    if (views.empty()) {
        return true;
    }
    if (analytic_lights_dirty_) {
        if (!SyncAnalyticLightsBuffer(error_out)) {
            return false;
        }
    }

    const size_t n = views.size();
    outputs.resize(n);

    // 1. Compute per-view FOV / angular density & pairwise camera frustum overlap.
    std::vector<float> half_fovs(n, 0.5f);
    std::vector<float> densities(n, 1.0f);
    Vec3f ego_centroid{0.0f, 0.0f, 0.0f};
    bool any_sharc_enabled = false;
    bool has_explicit_ego = false;
    Vec3f explicit_ego{0.0f, 0.0f, 0.0f};
    for (size_t i = 0; i < n; ++i) {
        ComputeViewFovAndDensity(views[i], half_fovs[i], densities[i]);
        ego_centroid += views[i].t_world_cam.translation;
        if (views[i].enable_sharc) any_sharc_enabled = true;
        if (views[i].has_ego_pos && !has_explicit_ego) {
            has_explicit_ego = true;
            explicit_ego = views[i].ego_pos_world;
        }
    }
    ego_centroid = has_explicit_ego ? explicit_ego : (ego_centroid / static_cast<float>(n));

    uint32_t overlap_pairs = 0;
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            if (ViewsHaveFrustumOverlap(views[i], half_fovs[i], views[j], half_fovs[j])) {
                overlap_pairs++;
            }
        }
    }

    // 2. Order views narrow-FOV-first (highest angular density first) so narrow primary cameras
    //    populate the world-space SHaRC cache before wide/fisheye cameras trace overlapping geometry.
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (std::abs(half_fovs[a] - half_fovs[b]) > 1e-3f) {
            return half_fovs[a] < half_fovs[b];
        }
        if (std::abs(densities[a] - densities[b]) > 1e-3f) {
            return densities[a] > densities[b];
        }
        return a < b;
    });

    MultiCamOverlapStats stats{};
    stats.overlap_camera_pairs = overlap_pairs;
    // Attribute any previously completed standalone TLAS time once per frame group.
    if (!pending_tlas_build_.pending && last_tlas_gpu_ns_ > 0) {
        stats.total_suite_gpu_ms += static_cast<double>(last_tlas_gpu_ns_) * 1e-6;
        last_tlas_gpu_ns_ = 0;
    }

    // 3. Detect teleport discontinuity and prepare fused DDGI update (recorded inside chunk 0's
    //    single VkCommandBuffer alongside any pending TLAS update — zero extra vkQueueSubmit!).
    const bool prev_ddgi_valid = ddgi_valid_;
    PreparedDdgiUpdate ddgi_prep{};
    if (env_.enable_ddgi) {
        float move_dist = (ego_centroid - ddgi_last_ego_).Length();
        if (move_dist > 25.0f) {
            ddgi_valid_ = false;
        } else {
            for (size_t i = 0; i < n; ++i) {
                const auto& v = views[i];
                const std::string cid = v.camera_id.empty() ? "default_camera" : v.camera_id;
                const uint32_t w = (v.projection_kind == CameraProjectionKind::kFisheye && v.ray_lut)
                                       ? v.ray_lut->width
                                       : v.width;
                const uint32_t h = (v.projection_kind == CameraProjectionKind::kFisheye && v.ray_lut)
                                       ? v.ray_lut->height
                                       : v.height;
                auto tit = camera_temporal_states_.find(CameraTemporalKey{cid, w, h, v.projection_kind});
                if (tit != camera_temporal_states_.end() && tit->second.has_last_pose) {
                    const Transform3f& ref_pose = v.has_prev_pose ? v.prev_t_world_cam : tit->second.last_t_world_cam;
                    if ((v.t_world_cam.translation - ref_pose.translation).Length() > 25.0f) {
                        ddgi_valid_ = false;
                        break;
                    }
                }
            }
        }
        if (!ddgi_valid_ || move_dist > 2.5f) {
            if (!PrepareDdgiUpdate(ego_centroid, !ddgi_valid_, ddgi_prep, error_out)) {
                return false;
            }
        }
    }

    // 4. Execute [Pending TLAS] -> [Fused DDGI] -> [SHaRC] -> [<= 16 Cameras] in ONE vkQueueSubmit.
    std::vector<uint64_t> cam_primary(n, 0);
    std::vector<uint64_t> cam_hits(n, 0);
    std::vector<uint64_t> cam_misses(n, 0);

    for (size_t chunk_base = 0; chunk_base < n; chunk_base += kMaxBatchedSuiteCameras) {
        const uint32_t chunk_count = static_cast<uint32_t>(
            std::min<size_t>(kMaxBatchedSuiteCameras, n - chunk_base));
        const uint32_t frame_idx = AcquireFrameSlot();
        VkCommandBuffer cmd = render_cmds_[frame_idx];
        std::vector<PreparedBatchCamera> preps(chunk_count);

        for (uint32_t s = 0; s < chunk_count; ++s) {
            const size_t idx = order[chunk_base + s];
            const bool is_last = (chunk_base + s + 1u == n);
            if (!PrepareBatchCamera(views[idx], outputs[idx], frame_idx, s, &ego_centroid,
                                    true, is_last,
                                    &cam_primary[idx], &cam_hits[idx], &cam_misses[idx],
                                    preps[s], error_out)) {
                if (chunk_base == 0 && ddgi_prep.active) ddgi_valid_ = prev_ddgi_valid;
                return false;
            }
        }

        const bool do_tlas = (chunk_base == 0 && pending_tlas_build_.pending);
        const bool do_ddgi = (chunk_base == 0 && ddgi_prep.active);
        const bool do_pre_reset = (chunk_base == 0 && sharc_dirty_reset_);
        const bool do_pre_age = (chunk_base == 0 && !do_pre_reset && any_sharc_enabled);
        const uint32_t ts_cap = (vk_->TimestampQueryPool() != VK_NULL_HANDLE)
                                    ? vk_->TimestampQueryCapacity()
                                    : 0u;
        uint32_t next_ts = 0u;
        uint32_t tlas_ts_base = UINT32_MAX;
        uint32_t ddgi_ts_base = UINT32_MAX;
        uint32_t pre_ts_base = UINT32_MAX;
        if (do_tlas && next_ts + 2u <= ts_cap) {
            tlas_ts_base = next_ts;
            next_ts += 2u;
        }
        if (do_ddgi && next_ts + 2u <= ts_cap) {
            ddgi_ts_base = next_ts;
            next_ts += 2u;
        }
        if ((do_pre_reset || do_pre_age) && next_ts + 2u <= ts_cap) {
            pre_ts_base = next_ts;
            next_ts += 2u;
        }
        for (uint32_t s = 0; s < chunk_count; ++s) {
            if (next_ts + 8u <= ts_cap) {
                preps[s].ts_base = next_ts;
                next_ts += 8u;
            } else {
                preps[s].ts_base = UINT32_MAX;
            }
        }
        const uint32_t total_ts = next_ts;

        if (!vk_->BeginCommandBuffer(cmd)) {
            if (do_ddgi) ddgi_valid_ = prev_ddgi_valid;
            if (error_out) *error_out = "Failed beginning batched RenderCameraSuite command buffer";
            return false;
        }
        if (total_ts > 0u) {
            vkCmdResetQueryPool(cmd, vk_->TimestampQueryPool(), 0, total_ts);
        }
        if (do_tlas) {
            RecordPendingTlasBuild(cmd, tlas_ts_base);
        }
        if (do_ddgi) {
            RecordDdgiUpdate(cmd, ddgi_ts_base);
        }
        if (do_pre_reset || do_pre_age) {
            if (pre_ts_base != UINT32_MAX) {
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                    vk_->TimestampQueryPool(), pre_ts_base);
            }
            RecordSharcResolve(cmd, do_pre_reset ? 0u : 2u);
            if (pre_ts_base != UINT32_MAX) {
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                    vk_->TimestampQueryPool(), pre_ts_base + 1u);
            }
        }

        for (uint32_t s = 0; s < chunk_count; ++s) {
            RecordBatchCamera(cmd, preps[s]);
        }

        auto wall_t0 = std::chrono::steady_clock::now();
        if (!SubmitAndWaitSlot(frame_idx, error_out)) {
            if (do_ddgi) ddgi_valid_ = prev_ddgi_valid;
            return false;
        }
        const double batch_wall_ms = std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() - wall_t0).count();
        batch_submit_count_++;

        if (do_pre_reset) {
            sharc_dirty_reset_ = false;
        } else if (do_pre_age) {
            sharc_age_dispatch_count_++;
        }

        vk_->InvalidateBuffer(sharc_stats_buf_[frame_idx]);
        vk_->InvalidateBuffer(ae_stats_buf_[frame_idx]);
        std::vector<double> all_ts_ns;
        const std::vector<double>* ts_ptr = nullptr;
        if (total_ts > 0u && vk_->ReadTimestampsNs(0, total_ts, all_ts_ns) &&
            all_ts_ns.size() == total_ts) {
            ts_ptr = &all_ts_ns;
            if (pre_ts_base != UINT32_MAX && all_ts_ns[pre_ts_base + 1u] >= all_ts_ns[pre_ts_base]) {
                stats.total_suite_gpu_ms +=
                    std::max(0.0, (all_ts_ns[pre_ts_base + 1u] - all_ts_ns[pre_ts_base]) * 1e-6);
            }
        }

        double fused_tlas_ms = 0.0;
        if (do_tlas) {
            CompletePendingTlasBuild(ts_ptr, tlas_ts_base);
            if (last_tlas_gpu_ns_ > 0) {
                fused_tlas_ms = static_cast<double>(last_tlas_gpu_ns_) * 1e-6;
                stats.total_suite_gpu_ms += fused_tlas_ms;
                last_tlas_gpu_ns_ = 0;
            }
        }
        double fused_ddgi_ms = 0.0;
        if (do_ddgi) {
            if (ts_ptr && ddgi_ts_base != UINT32_MAX &&
                (*ts_ptr)[ddgi_ts_base + 1u] >= (*ts_ptr)[ddgi_ts_base]) {
                fused_ddgi_ms = ((*ts_ptr)[ddgi_ts_base + 1u] - (*ts_ptr)[ddgi_ts_base]) * 1e-6;
                stats.total_suite_gpu_ms += fused_ddgi_ms;
            }
            CompleteDdgiUpdate(ddgi_prep);
        }

        // Main-thread Vulkan staging invalidation (strictly compliant with VMA shared VkDeviceMemory),
        // followed by multi-threaded parallel host staging memcpy/unpack across worker pool.
        VkDeviceSize total_copy_bytes = 0;
        for (uint32_t s = 0; s < chunk_count; ++s) {
            InvalidateBatchCameraStaging(preps[s]);
            if (!preps[s].skip_packed_readback) {
                total_copy_bytes += preps[s].packed_copy_bytes;
            }
        }

        std::vector<uint8_t> copy_ok(chunk_count, 1u);
        std::vector<std::string> copy_errs(chunk_count);
        const bool use_parallel =
            (readback_pool_ != nullptr && chunk_count >= 2u &&
             (chunk_count >= 4u || total_copy_bytes >= 2u * 1024u * 1024u));
        if (use_parallel) {
            readback_pool_->ParallelFor(chunk_count, [&](uint32_t s) {
                std::string local_err;
                if (!CopyBatchCameraReadback(preps[s], &local_err)) {
                    copy_ok[s] = 0u;
                    copy_errs[s] = std::move(local_err);
                }
            });
        } else {
            for (uint32_t s = 0; s < chunk_count; ++s) {
                std::string local_err;
                if (!CopyBatchCameraReadback(preps[s], &local_err)) {
                    copy_ok[s] = 0u;
                    copy_errs[s] = std::move(local_err);
                }
            }
        }
        for (uint32_t s = 0; s < chunk_count; ++s) {
            if (!copy_ok[s]) {
                if (error_out) *error_out = copy_errs[s];
                return false;
            }
        }

        const double per_cam_fallback_ms = batch_wall_ms / static_cast<double>(chunk_count);
        for (uint32_t s = 0; s < chunk_count; ++s) {
            const size_t idx = order[chunk_base + s];
            const double cam_ddgi_ms = (chunk_base == 0 && s == 0) ? fused_ddgi_ms : 0.0;
            if (!FinalizeBatchCamera(preps[s], ts_ptr, per_cam_fallback_ms, cam_ddgi_ms,
                                     true, true, error_out)) {
                return false;
            }
            if (chunk_base == 0 && s == 0 && fused_tlas_ms > 0.0) {
                outputs[idx].stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k02_BlasTlas)] =
                    fused_tlas_ms;
                outputs[idx].total_gpu_ms += fused_tlas_ms;
            }
            stats.total_primary_rays += cam_primary[idx];
            stats.sharc_cache_hits += cam_hits[idx];
            stats.sharc_cache_misses += cam_misses[idx];
            stats.total_suite_gpu_ms += outputs[idx].total_gpu_ms;
        }
    }

    const uint64_t total_queries = stats.sharc_cache_hits + stats.sharc_cache_misses;
    stats.secondary_rays_saved_ratio =
        (total_queries > 0)
            ? (static_cast<double>(stats.sharc_cache_hits) / static_cast<double>(total_queries))
            : 0.0;

    if (stats_out) {
        *stats_out = stats;
    }
    return true;
}

bool PhotorealVulkanRenderer::SaveRgb24AsPpm(const std::string& path,
                                             uint32_t width,
                                             uint32_t height,
                                             const std::vector<uint8_t>& rgb24,
                                             std::string* error_out) {
    return VulkanRenderer::SaveRgb24AsPpm(path, width, height, rgb24, error_out);
}

}  // namespace gs
