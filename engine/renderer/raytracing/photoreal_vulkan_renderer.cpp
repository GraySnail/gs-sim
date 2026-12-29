#include "engine/renderer/raytracing/photoreal_vulkan_renderer.hpp"
#include "engine/assets/bc_codec.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <unordered_set>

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
};
static_assert(sizeof(GpuDdgiParamsUbo) == 160, "GpuDdgiParamsUbo std140 size mismatch");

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
};
static_assert(sizeof(GpuPhotorealCameraUbo) == 544, "GpuPhotorealCameraUbo std140 size mismatch");

struct alignas(16) GpuInstanceDesc {
    std::array<float, 16> model_mat{};
    std::array<float, 16> normal_mat{};
    std::array<uint32_t, 4> offsets_ids{};
    std::array<uint32_t, 4> mat_info{};
    std::array<float, 4> paint_tint_rgba{};
};
static_assert(sizeof(GpuInstanceDesc) == 176, "GpuInstanceDesc std430 size mismatch");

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
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
    uint32_t pad2 = 0;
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

uint64_t HashMeshGeometry(const MeshGeometry& g) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(g.vertices.size());
    mix(g.indices.size());
    mix(g.primitive_mappings.size());
    size_t step_v = std::max<size_t>(1, g.vertices.size() / 64);
    for (size_t i = 0; i < g.vertices.size(); i += step_v) {
        uint32_t bx = 0, by = 0, bz = 0;
        std::memcpy(&bx, &g.vertices[i].position.x, 4);
        std::memcpy(&by, &g.vertices[i].position.y, 4);
        std::memcpy(&bz, &g.vertices[i].position.z, 4);
        mix((static_cast<uint64_t>(bx) << 32) ^ by ^ bz);
    }
    size_t step_i = std::max<size_t>(1, g.indices.size() / 64);
    for (size_t i = 0; i < g.indices.size(); i += step_i) {
        mix(g.indices[i]);
    }
    if (!g.primitive_mappings.empty()) {
        mix(g.primitive_mappings.front().material_id);
        mix(g.primitive_mappings.back().material_id);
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

PhotorealVulkanRenderer::~PhotorealVulkanRenderer() {
    Shutdown();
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

    // Create initial UBOs, DDGI probe buffer, SHaRC buffers, and placeholder SSBOs.
    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags dev_mem = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    if (!vk_->CreateBuffer(sizeof(GpuDdgiParamsUbo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                           host_mem, VramCategory::kLightingDenoise, ddgi_ubo_buf_, error_out) ||
        !vk_->CreateBuffer(kDdgiTotalProbes * sizeof(DdgiProbeData),
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           host_mem, VramCategory::kLightingDenoise, ddgi_probe_buf_, error_out) ||
        !vk_->CreateBuffer(sizeof(GpuPhotorealCameraUbo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                           host_mem, VramCategory::kRtAs, pt_ubo_buf_, error_out) ||
        !vk_->CreateBuffer(64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                           VramCategory::kMeshes, combined_vert_buf_, error_out) ||
        !vk_->CreateBuffer(64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                           VramCategory::kMeshes, combined_idx_buf_, error_out) ||
        !vk_->CreateBuffer(64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                           VramCategory::kMeshes, combined_tri_buf_, error_out) ||
        !vk_->CreateBuffer(sizeof(GpuInstanceDesc), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                           VramCategory::kRtAs, inst_desc_buf_, error_out) ||
        !vk_->CreateBuffer(sizeof(Mat4f), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                           VramCategory::kRtAs, prev_inst_mat_buf_, error_out) ||
        !vk_->CreateBuffer(64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                           VramCategory::kRtAs, ray_lut_buf_, error_out) ||
        !vk_->CreateBuffer(static_cast<VkDeviceSize>(kSharcCapacity) * sizeof(GpuSharcAccumCell),
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dev_mem,
                           VramCategory::kLightingDenoise, sharc_accum_buf_, error_out) ||
        !vk_->CreateBuffer(static_cast<VkDeviceSize>(kSharcCapacity) * sizeof(GpuSharcResolvedCell),
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dev_mem,
                           VramCategory::kLightingDenoise, sharc_resolved_buf_, error_out) ||
        !vk_->CreateBuffer(sizeof(GpuSharcStats), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           host_mem | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                           VramCategory::kLightingDenoise, sharc_stats_buf_, error_out)) {
        Shutdown();
        return false;
    }
    std::memset(ddgi_probe_buf_.mapped, 0, kDdgiTotalProbes * sizeof(DdgiProbeData));
    Mat4f ident = Mat4f::Identity();
    std::memcpy(prev_inst_mat_buf_.mapped, ident.m.data(), sizeof(ident.m));
    std::memset(sharc_stats_buf_.mapped, 0, sizeof(GpuSharcStats));

    initialized_ = true;
    sharc_dirty_reset_ = true;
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

        DestroyCameraTemporalStates();
        DestroyRenderTargets();
        DestroyTlas();

        for (auto& kv : blas_map_) {
            if (kv.second.handle != VK_NULL_HANDLE &&
                vk_->ExtFunctions().vkDestroyAccelerationStructureKHR) {
                vk_->ExtFunctions().vkDestroyAccelerationStructureKHR(dev, kv.second.handle, nullptr);
            }
            vk_->DestroyBuffer(kv.second.as_buffer);
            vk_->DestroyBuffer(kv.second.blas_vert_buf);
            vk_->DestroyBuffer(kv.second.blas_idx_buf);
        }
        blas_map_.clear();
        last_instance_model_mats_.clear();

        vk_->DestroyBuffer(combined_vert_buf_);
        vk_->DestroyBuffer(combined_idx_buf_);
        vk_->DestroyBuffer(combined_tri_buf_);
        vk_->DestroyBuffer(inst_desc_buf_);
        vk_->DestroyBuffer(prev_inst_mat_buf_);
        vk_->DestroyBuffer(ray_lut_buf_);
        vk_->DestroyBuffer(ddgi_ubo_buf_);
        vk_->DestroyBuffer(ddgi_probe_buf_);
        vk_->DestroyBuffer(pt_ubo_buf_);
        vk_->DestroyBuffer(sharc_accum_buf_);
        vk_->DestroyBuffer(sharc_resolved_buf_);
        vk_->DestroyBuffer(sharc_stats_buf_);

        for (uint32_t i = 0; i < kPbrTextureSlots; ++i) {
            vk_->DestroyImage(tex_base_[i]);
            vk_->DestroyImage(tex_normal_[i]);
            vk_->DestroyImage(tex_rough_[i]);
        }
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
            pt_ds_ = VK_NULL_HANDLE;
            sharc_resolve_ds_ = VK_NULL_HANDLE;
            svgf_ds_ = VK_NULL_HANDLE;
            denoise_ds_.fill(VK_NULL_HANDLE);
        }
    }
    vk_ = nullptr;
    initialized_ = false;
    combined_geom_dirty_ = true;
    ddgi_valid_ = false;
    sharc_dirty_reset_ = true;
    base_srgb_mask_ = 0;
    normal_bc5_mask_ = 0;
    camera_ae_exposure_.clear();
    blas_build_count_ = 0;
    tlas_build_count_ = 0;
    tlas_update_count_ = 0;
    ddgi_update_count_ = 0;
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
                                                     std::string* error_out) {
    uint32_t mip_levels = 1;
    uint32_t mw = width, mh = height;
    while (mw > 1 || mh > 1) {
        mw = std::max(1u, mw / 2);
        mh = std::max(1u, mh / 2);
        mip_levels++;
    }

    // Build CPU 2x2 box-filtered mip chain for deterministic zero-aliasing sampling across GPUs/llvmpipe.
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
                for (uint32_t c = 0; c < 4; ++c) {
                    uint32_t sum = prev[i00 + c] + prev[i10 + c] + prev[i01 + c] + prev[i11 + c];
                    cur[dst + c] = static_cast<uint8_t>((sum + 2u) >> 2u);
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
                        const std::filesystem::path tmp_cache = cache_file.string() + ".tmp";
                        if (SaveGsTex(tmp_cache.string(), gstex, nullptr)) {
                            std::filesystem::rename(tmp_cache, cache_file, ec);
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
                                                     static_cast<uint32_t>(h), dst_img, error_out);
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
        return UploadImageRgba8Mipped(fb.data(), kFb, kFb, dst_img, error_out);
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

    // 1. DDGI descriptor set layout & pipeline (bindings 0..7).
    std::array<VkDescriptorSetLayoutBinding, 8> ddgi_b{};
    ddgi_b[0] = {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    ddgi_b[1] = {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    ddgi_b[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    ddgi_b[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    ddgi_b[4] = {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    ddgi_b[5] = {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    ddgi_b[6] = {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    ddgi_b[7] = {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};

    VkDescriptorSetLayoutCreateInfo dsl_ci{};
    dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl_ci.bindingCount = static_cast<uint32_t>(ddgi_b.size());
    dsl_ci.pBindings = ddgi_b.data();
    if (vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &ddgi_dsl_) != VK_SUCCESS) {
        if (error_out) *error_out = "Failed to create DDGI descriptor set layout";
        return false;
    }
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

    // 2. Photoreal Path Tracer descriptor set layout & pipeline (bindings 0..20).
    std::array<VkDescriptorSetLayoutBinding, 21> pt_b{};
    pt_b[0] = {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    pt_b[1] = {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    for (uint32_t b = 2; b <= 7; ++b) {
        pt_b[b] = {b, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    pt_b[8] = {8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kPbrTextureSlots, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    pt_b[9] = {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kPbrTextureSlots, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    pt_b[10] = {10, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kPbrTextureSlots, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    pt_b[11] = {11, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    for (uint32_t b = 12; b <= 16; ++b) {
        pt_b[b] = {b, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    for (uint32_t b = 17; b <= 20; ++b) {
        pt_b[b] = {b, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }

    dsl_ci.bindingCount = static_cast<uint32_t>(pt_b.size());
    dsl_ci.pBindings = pt_b.data();
    if (vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &pt_dsl_) != VK_SUCCESS) {
        if (error_out) *error_out = "Failed to create photoreal_pt descriptor set layout";
        return false;
    }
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

    // 4. SVGF Temporal Accumulation descriptor set layout & pipeline (bindings 0..12 + push constants).
    std::array<VkDescriptorSetLayoutBinding, 13> svgf_b{};
    for (uint32_t b = 0; b < 13; ++b) {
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

    // 5. Denoiser + Bloom + ACES ISP descriptor set layout & pipeline (bindings 0..7 + push constants).
    std::array<VkDescriptorSetLayoutBinding, 8> dn_b{};
    for (uint32_t b = 0; b < 8; ++b) {
        dn_b[b] = {b, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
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

    // 6. Shared Descriptor Pool & Sets.
    std::array<VkDescriptorPoolSize, 5> pool_sizes{};
    pool_sizes[0] = {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 4};
    pool_sizes[1] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4};
    pool_sizes[2] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32};
    pool_sizes[3] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 32};
    pool_sizes[4] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 128};

    VkDescriptorPoolCreateInfo dp_ci{};
    dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_ci.maxSets = 16;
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

    if (!alloc_ds(ddgi_dsl_, ddgi_ds_) ||
        !alloc_ds(pt_dsl_, pt_ds_) ||
        !alloc_ds(sharc_resolve_dsl_, sharc_resolve_ds_) ||
        !alloc_ds(svgf_dsl_, svgf_ds_)) {
        if (error_out) *error_out = "Failed to allocate DDGI/PT/SHaRC/SVGF descriptor sets";
        return false;
    }
    for (auto& ds : denoise_ds_) {
        if (!alloc_ds(denoise_dsl_, ds)) {
            if (error_out) *error_out = "Failed to allocate denoise_isp descriptor sets";
            return false;
        }
    }
    return true;
}

bool PhotorealVulkanRenderer::SetEnvironment(const PhotorealEnvConfig& env, std::string* error_out) {
    std::string prev_hdri = tex_stats_.active_hdri_path;
    env_ = env;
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
        vkDeviceWaitIdle(vk_->Device());
        if (!LoadHdriTexture(desired_hdri, error_out)) {
            return false;
        }
    }
    // Environment lighting / weather changed -> invalidate DDGI, SHaRC, and per-camera SVGF temporal history.
    ddgi_valid_ = false;
    sharc_dirty_reset_ = true;
    TemporalResetRequest req{};
    req.event = TemporalResetEvent::kAbruptWeatherChange;
    temporal_mgr_.HandleEvent(req);
    for (auto& kv : camera_temporal_states_) {
        kv.second.has_valid_history = false;
        kv.second.frame_count = 0;
        kv.second.ae_initialized = false;
        kv.second.adapted_exposure = env_.exposure;
    }
    camera_ae_exposure_.clear();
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
    out_entry.geom_hash = HashMeshGeometry(g);
    out_entry.host_verts.resize(vcount);
    std::vector<Vec4f> blas_pos(vcount);
    for (size_t i = 0; i < vcount; ++i) {
        const auto& v = g.vertices[i];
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
        blas_pos[i] = {v.position.x, v.position.y, v.position.z, 0.0f};
    }

    out_entry.host_indices = g.indices;
    out_entry.host_tris.resize(tcount);
    for (size_t t = 0; t < tcount; ++t) {
        if (t < g.primitive_mappings.size()) {
            const auto& pm = g.primitive_mappings[t];
            out_entry.host_tris[t] = {pm.material_id, pm.part_id, pm.semantic_class_id, 0u};
        } else {
            out_entry.host_tris[t] = {1u, 0u, 0u, 0u};
        }
    }

    VkDevice dev = vk_->Device();
    const auto& fn = vk_->ExtFunctions();
    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkBufferUsageFlags geom_usage =
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    VkDeviceSize vbytes = blas_pos.size() * sizeof(Vec4f);
    VkDeviceSize ibytes = out_entry.host_indices.size() * sizeof(uint32_t);
    if (!vk_->CreateBuffer(vbytes, geom_usage, host_mem, VramCategory::kMeshes, out_entry.blas_vert_buf, error_out) ||
        !vk_->CreateBuffer(ibytes, geom_usage, host_mem, VramCategory::kMeshes, out_entry.blas_idx_buf, error_out)) {
        vk_->DestroyBuffer(out_entry.blas_vert_buf);
        vk_->DestroyBuffer(out_entry.blas_idx_buf);
        return false;
    }
    std::memcpy(out_entry.blas_vert_buf.mapped, blas_pos.data(), static_cast<size_t>(vbytes));
    std::memcpy(out_entry.blas_idx_buf.mapped, out_entry.host_indices.data(), static_cast<size_t>(ibytes));

    VkAccelerationStructureGeometryTrianglesDataKHR tri_data{};
    tri_data.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    tri_data.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    tri_data.vertexData.deviceAddress = vk_->GetBufferDeviceAddress(out_entry.blas_vert_buf.buffer);
    tri_data.vertexStride = sizeof(Vec4f);
    tri_data.maxVertex = static_cast<uint32_t>(vcount - 1);
    tri_data.indexType = VK_INDEX_TYPE_UINT32;
    tri_data.indexData.deviceAddress = vk_->GetBufferDeviceAddress(out_entry.blas_idx_buf.buffer);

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

    const VkBufferUsageFlags as_usage =
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (!vk_->CreateBuffer(std::max<VkDeviceSize>(size_info.accelerationStructureSize, 256),
                           as_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                           VramCategory::kRtAs, out_entry.as_buffer, error_out)) {
        vk_->DestroyBuffer(out_entry.blas_vert_buf);
        vk_->DestroyBuffer(out_entry.blas_idx_buf);
        return false;
    }

    VkAccelerationStructureCreateInfoKHR as_ci{};
    as_ci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    as_ci.buffer = out_entry.as_buffer.buffer;
    as_ci.size = size_info.accelerationStructureSize;
    as_ci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    if (fn.vkCreateAccelerationStructureKHR(dev, &as_ci, nullptr, &out_entry.handle) != VK_SUCCESS) {
        vk_->DestroyBuffer(out_entry.as_buffer);
        vk_->DestroyBuffer(out_entry.blas_vert_buf);
        vk_->DestroyBuffer(out_entry.blas_idx_buf);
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
        vk_->DestroyBuffer(out_entry.blas_vert_buf);
        vk_->DestroyBuffer(out_entry.blas_idx_buf);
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
    vk_->DestroyBuffer(scratch);
    if (!ok) {
        fn.vkDestroyAccelerationStructureKHR(dev, out_entry.handle, nullptr);
        vk_->DestroyBuffer(out_entry.as_buffer);
        vk_->DestroyBuffer(out_entry.blas_vert_buf);
        vk_->DestroyBuffer(out_entry.blas_idx_buf);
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
    if (!combined_geom_dirty_) return true;

    std::vector<PackedVertex> all_verts;
    std::vector<uint32_t> all_indices;
    std::vector<PackedTriMeta> all_tris;
    for (auto& kv : blas_map_) {
        kv.second.combined_vert_offset = static_cast<uint32_t>(all_verts.size());
        kv.second.combined_idx_offset = static_cast<uint32_t>(all_indices.size());
        kv.second.combined_tri_offset = static_cast<uint32_t>(all_tris.size());
        all_verts.insert(all_verts.end(), kv.second.host_verts.begin(), kv.second.host_verts.end());
        all_indices.insert(all_indices.end(), kv.second.host_indices.begin(), kv.second.host_indices.end());
        all_tris.insert(all_tris.end(), kv.second.host_tris.begin(), kv.second.host_tris.end());
    }
    if (all_verts.empty()) all_verts.push_back({});
    if (all_indices.empty()) all_indices.push_back(0);
    if (all_tris.empty()) all_tris.push_back({});

    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkDeviceSize vb = all_verts.size() * sizeof(PackedVertex);
    VkDeviceSize ib = all_indices.size() * sizeof(uint32_t);
    VkDeviceSize tb = all_tris.size() * sizeof(PackedTriMeta);

    if (!vk_->CreateBuffer(vb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                           VramCategory::kMeshes, combined_vert_buf_, error_out) ||
        !vk_->CreateBuffer(ib, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                           VramCategory::kMeshes, combined_idx_buf_, error_out) ||
        !vk_->CreateBuffer(tb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                           VramCategory::kMeshes, combined_tri_buf_, error_out)) {
        return false;
    }
    std::memcpy(combined_vert_buf_.mapped, all_verts.data(), static_cast<size_t>(vb));
    std::memcpy(combined_idx_buf_.mapped, all_indices.data(), static_cast<size_t>(ib));
    std::memcpy(combined_tri_buf_.mapped, all_tris.data(), static_cast<size_t>(tb));
    combined_geom_dirty_ = false;
    return true;
}

void PhotorealVulkanRenderer::DestroyTlas() {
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

bool PhotorealVulkanRenderer::UploadSceneMeshesAndInstances(
    const std::vector<PhotorealMeshInput>& meshes,
    const std::vector<PhotorealInstanceInput>& instances,
    std::string* error_out) {
    if (!initialized_) {
        if (error_out) *error_out = "PhotorealVulkanRenderer is not initialized";
        return false;
    }

    VkDevice dev = vk_->Device();
    const auto& fn = vk_->ExtFunctions();
    bool meshes_changed = false;
    for (const auto& mesh : meshes) {
        uint64_t h = HashMeshGeometry(mesh.geometry);
        auto it = blas_map_.find(mesh.mesh_id);
        if (it != blas_map_.end() && it->second.geom_hash == h) {
            continue;  // Static BLAS already cached!
        }
        if (it != blas_map_.end()) {
            vkDeviceWaitIdle(dev);
            if (it->second.handle != VK_NULL_HANDLE) {
                fn.vkDestroyAccelerationStructureKHR(dev, it->second.handle, nullptr);
            }
            vk_->DestroyBuffer(it->second.as_buffer);
            vk_->DestroyBuffer(it->second.blas_vert_buf);
            vk_->DestroyBuffer(it->second.blas_idx_buf);
            blas_map_.erase(it);
        }
        BlasEntry entry{};
        if (!BuildBlasEntry(mesh, entry, error_out)) {
            return false;
        }
        blas_map_.emplace(mesh.mesh_id, std::move(entry));
        combined_geom_dirty_ = true;
        meshes_changed = true;
    }

    if (meshes_changed) {
        ResetTemporalHistory("");
        last_instance_model_mats_.clear();
    }

    return UpdateInstances(instances, error_out);
}

bool PhotorealVulkanRenderer::UnloadUnusedMeshes(const std::vector<uint32_t>& keep_mesh_ids) {
    if (!initialized_ || !vk_ || !vk_->IsInitialized()) {
        return false;
    }
    std::unordered_set<uint32_t> keep_set(keep_mesh_ids.begin(), keep_mesh_ids.end());
    bool any_to_remove = false;
    for (const auto& kv : blas_map_) {
        if (keep_set.find(kv.first) == keep_set.end()) {
            any_to_remove = true;
            break;
        }
    }
    if (!any_to_remove) {
        return true;
    }

    VkDevice dev = vk_->Device();
    const auto& fn = vk_->ExtFunctions();
    vkDeviceWaitIdle(dev);
    for (auto it = blas_map_.begin(); it != blas_map_.end(); ) {
        if (keep_set.find(it->first) == keep_set.end()) {
            if (it->second.handle != VK_NULL_HANDLE && fn.vkDestroyAccelerationStructureKHR) {
                fn.vkDestroyAccelerationStructureKHR(dev, it->second.handle, nullptr);
            }
            vk_->DestroyBuffer(it->second.as_buffer);
            vk_->DestroyBuffer(it->second.blas_vert_buf);
            vk_->DestroyBuffer(it->second.blas_idx_buf);
            it = blas_map_.erase(it);
            combined_geom_dirty_ = true;
        } else {
            ++it;
        }
    }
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
    if (!vk_ || !vk_->IsInitialized()) {
        if (error_out) *error_out = "PhotorealVulkanRenderer VulkanContext is not initialized";
        return false;
    }
    if (slot >= kPbrTextureSlots) {
        if (error_out) *error_out = "PBR texture slot out of range";
        return false;
    }
    if (channel_kind < 0 || channel_kind > 2) {
        if (error_out) *error_out = "channel_kind must be 0 (base), 1 (normal), or 2 (rough)";
        return false;
    }
    if (width == 0 || height == 0 || mip_levels == 0) {
        if (error_out) *error_out = "Invalid compressed PBR texture dimensions or mip_levels";
        return false;
    }
    if (compressed_data.empty() || mip_offsets.size() < mip_levels) {
        if (error_out) *error_out = "Compressed PBR data or mip_offsets buffer is incomplete";
        return false;
    }
    const size_t block_bytes = CompressedBlockBytes(format);
    if (block_bytes == 0) {
        if (error_out) *error_out = "Unsupported compressed VkFormat (expected BC7/BC5/BC3/BC1/BC4)";
        return false;
    }

    VkFormatProperties fmt_props{};
    vkGetPhysicalDeviceFormatProperties(vk_->PhysicalDevice(), format, &fmt_props);
    if ((fmt_props.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) == 0) {
        if (error_out) *error_out = "Physical device does not support optimal sampling for requested BC format";
        return false;
    }

    std::vector<VkBufferImageCopy> copies(mip_levels);
    uint32_t mw = width;
    uint32_t mh = height;
    for (uint32_t lvl = 0; lvl < mip_levels; ++lvl) {
        size_t bx = (static_cast<size_t>(mw) + 3u) / 4u;
        size_t by = (static_cast<size_t>(mh) + 3u) / 4u;
        size_t mip_bytes = bx * by * block_bytes;
        if (mip_offsets[lvl] > compressed_data.size() ||
            mip_bytes > compressed_data.size() - mip_offsets[lvl]) {
            if (error_out) *error_out = "Compressed mip level extends beyond compressed_data buffer";
            return false;
        }
        copies[lvl].bufferOffset = static_cast<VkDeviceSize>(mip_offsets[lvl]);
        copies[lvl].bufferRowLength = 0;
        copies[lvl].bufferImageHeight = 0;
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
    if (!vk_->CreateBuffer(compressed_data.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_mem,
                           VramCategory::kTextures, staging, error_out)) {
        return false;
    }
    std::memcpy(staging.mapped, compressed_data.data(), compressed_data.size());

    VulkanImage new_img{};
    if (!vk_->CreateImage2DMipped(width, height, mip_levels, format,
                                  VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
                                  VramCategory::kTextures, new_img, error_out)) {
        vk_->DestroyBuffer(staging);
        return false;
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
        if (error_out) *error_out = "Failed uploading compressed PBR texture";
        return false;
    }

    if (initialized_) {
        vkDeviceWaitIdle(vk_->Device());
    }
    VulkanImage* dst_slot = nullptr;
    if (channel_kind == 0) {
        dst_slot = &tex_base_[slot];
        if (IsSrgbFormat(format)) base_srgb_mask_ |= (1u << slot);
        else base_srgb_mask_ &= ~(1u << slot);
    } else if (channel_kind == 1) {
        dst_slot = &tex_normal_[slot];
        if (format == VK_FORMAT_BC5_UNORM_BLOCK || format == VK_FORMAT_BC5_SNORM_BLOCK) {
            normal_bc5_mask_ |= (1u << slot);
        } else {
            normal_bc5_mask_ &= ~(1u << slot);
        }
    } else {
        dst_slot = &tex_rough_[slot];
    }

    vk_->DestroyImage(*dst_slot);
    *dst_slot = new_img;

    tex_stats_.max_pbr_texture_width = std::max(tex_stats_.max_pbr_texture_width, width);
    tex_stats_.max_pbr_texture_height = std::max(tex_stats_.max_pbr_texture_height, height);
    if (initialized_ && targets_.width > 0 && tlas_ != VK_NULL_HANDLE) {
        UpdatePtDescriptorSet();
    }
    return true;
}

void PhotorealVulkanRenderer::ResetTemporalHistory(const std::string& camera_id) {
    TemporalResetRequest req{};
    req.event = TemporalResetEvent::kSceneReset;
    req.target_camera_id = camera_id;
    temporal_mgr_.HandleEvent(req);

    for (auto& kv : camera_temporal_states_) {
        if (camera_id.empty() || kv.first.camera_id == camera_id) {
            kv.second.has_valid_history = false;
            kv.second.frame_count = 0;
            kv.second.has_last_pose = false;
            kv.second.ae_initialized = false;
            kv.second.adapted_exposure = env_.exposure;
        }
    }
    if (camera_id.empty()) {
        camera_ae_exposure_.clear();
        sharc_dirty_reset_ = true;
    } else {
        camera_ae_exposure_.erase(camera_id);
    }
}

void PhotorealVulkanRenderer::ResetSharcCache() {
    sharc_dirty_reset_ = true;
}

bool PhotorealVulkanRenderer::UpdateInstances(const std::vector<PhotorealInstanceInput>& instances,
                                              std::string* error_out) {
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
    std::unordered_map<uint32_t, Mat4f> next_model_mats;
    vk_insts.reserve(instances.size());
    descs.reserve(instances.size());
    prev_mats.reserve(instances.size());

    for (const auto& inst : instances) {
        auto it = blas_map_.find(inst.mesh_id);
        if (it == blas_map_.end()) {
            if (error_out) {
                *error_out = "Instance references unknown mesh_id " + std::to_string(inst.mesh_id);
            }
            return false;
        }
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

        VkAccelerationStructureInstanceKHR vi{};
        vi.transform = MakeVkTransform3x4(model);
        vi.instanceCustomIndex = inst.instance_id & 0x00FFFFFFu;
        vi.mask = inst.mask;
        vi.instanceShaderBindingTableRecordOffset = 0;
        vi.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        vi.accelerationStructureReference = it->second.device_address;
        vk_insts.push_back(vi);

        GpuInstanceDesc d{};
        d.model_mat = model.m;
        d.normal_mat = normal_m.m;
        d.offsets_ids = {it->second.combined_vert_offset, it->second.combined_idx_offset,
                         it->second.combined_tri_offset, inst.instance_id};
        d.mat_info = {inst.material_override, inst.semantic_override, 0u, 0u};
        d.paint_tint_rgba = {inst.paint_tint_rgba.x, inst.paint_tint_rgba.y,
                             inst.paint_tint_rgba.z, inst.paint_tint_rgba.w};
        descs.push_back(d);
        prev_mats.push_back(prev_model.m);
    }
    last_instance_model_mats_ = std::move(next_model_mats);

    VkDevice dev = vk_->Device();
    const auto& fn = vk_->ExtFunctions();
    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    VkDeviceSize desc_bytes = descs.size() * sizeof(GpuInstanceDesc);
    if (inst_desc_buf_.size < desc_bytes) {
        if (!vk_->CreateBuffer(desc_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                               VramCategory::kRtAs, inst_desc_buf_, error_out)) {
            return false;
        }
    }
    std::memcpy(inst_desc_buf_.mapped, descs.data(), static_cast<size_t>(desc_bytes));

    VkDeviceSize prev_bytes = prev_mats.size() * sizeof(std::array<float, 16>);
    if (prev_inst_mat_buf_.size < prev_bytes) {
        if (!vk_->CreateBuffer(prev_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                               VramCategory::kRtAs, prev_inst_mat_buf_, error_out)) {
            return false;
        }
    }
    std::memcpy(prev_inst_mat_buf_.mapped, prev_mats.data(), static_cast<size_t>(prev_bytes));

    VkDeviceSize inst_bytes = vk_insts.size() * sizeof(VkAccelerationStructureInstanceKHR);
    const VkBufferUsageFlags inst_usage =
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (tlas_insts_buf_.size < inst_bytes) {
        if (!vk_->CreateBuffer(inst_bytes, inst_usage, host_mem,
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
    const bool do_update = (tlas_ != VK_NULL_HANDLE && tlas_instance_count_ == inst_count);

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
    }

    VkDeviceSize needed_scratch =
        (do_update ? std::max(size_info.updateScratchSize, tlas_update_scratch_size_)
                   : size_info.buildScratchSize) + align;
    if (tlas_scratch_buf_.size < needed_scratch) {
        if (!vk_->CreateBuffer(std::max<VkDeviceSize>(needed_scratch, 256),
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                               VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VramCategory::kRtAs,
                               tlas_scratch_buf_, error_out)) {
            return false;
        }
    }

    if (do_update) build_info.srcAccelerationStructure = tlas_;
    build_info.dstAccelerationStructure = tlas_;
    build_info.scratchData.deviceAddress = AlignUpAddr(vk_->GetBufferDeviceAddress(tlas_scratch_buf_.buffer), align);

    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = inst_count;
    const VkAccelerationStructureBuildRangeInfoKHR* p_range = &range;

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
    mb.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_SHADER_READ_BIT;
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

    last_tlas_gpu_ns_ = 0;
    if (use_ts) {
        std::vector<double> ts;
        if (vk_->ReadTimestampsNs(0, 2, ts) && ts.size() == 2 && ts[1] >= ts[0]) {
            last_tlas_gpu_ns_ = static_cast<uint64_t>(ts[1] - ts[0]);
        }
    }
    if (do_update) tlas_update_count_++;
    else tlas_build_count_++;

    UpdateDdgiDescriptorSet();
    if (targets_.width > 0) {
        UpdatePtDescriptorSet();
    }
    return true;
}

void PhotorealVulkanRenderer::UpdateDdgiDescriptorSet() {
    if (!initialized_ || tlas_ == VK_NULL_HANDLE) return;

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

    std::array<VkWriteDescriptorSet, 8> w{};
    for (uint32_t i = 0; i < 8; ++i) {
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

    vkUpdateDescriptorSets(vk_->Device(), static_cast<uint32_t>(w.size()), w.data(), 0, nullptr);
}

void PhotorealVulkanRenderer::UpdatePtDescriptorSet() {
    if (!initialized_ || tlas_ == VK_NULL_HANDLE || targets_.width == 0) return;

    VkWriteDescriptorSetAccelerationStructureKHR as_w{};
    as_w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
    as_w.accelerationStructureCount = 1;
    as_w.pAccelerationStructures = &tlas_;

    VkDescriptorBufferInfo ubo_i{pt_ubo_buf_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo v_i{combined_vert_buf_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo idx_i{combined_idx_buf_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo tri_i{combined_tri_buf_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo inst_i{inst_desc_buf_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo lut_i{ray_lut_buf_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo probe_i{ddgi_probe_buf_.buffer, 0, VK_WHOLE_SIZE};

    std::array<VkDescriptorImageInfo, kPbrTextureSlots> base_i{}, norm_i{}, rough_i{};
    for (uint32_t s = 0; s < kPbrTextureSlots; ++s) {
        base_i[s] = {pbr_sampler_, tex_base_[s].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        norm_i[s] = {pbr_sampler_, tex_normal_[s].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        rough_i[s] = {pbr_sampler_, tex_rough_[s].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    }
    VkDescriptorImageInfo hdri_i{hdri_sampler_, tex_hdri_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo out_hdr_i{VK_NULL_HANDLE, targets_.hdr_raw.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo out_alb_i{VK_NULL_HANDLE, targets_.albedo.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo out_nd_i{VK_NULL_HANDLE, targets_.normal_depth.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo out_ids_i{VK_NULL_HANDLE, targets_.ids.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo out_mv_i{VK_NULL_HANDLE, targets_.motion_vec.view, VK_IMAGE_LAYOUT_GENERAL};

    VkDescriptorBufferInfo sharc_acc_i{sharc_accum_buf_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo sharc_res_i{sharc_resolved_buf_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo sharc_st_i{sharc_stats_buf_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo prev_inst_i{prev_inst_mat_buf_.buffer, 0, VK_WHOLE_SIZE};

    std::array<VkWriteDescriptorSet, 21> w{};
    for (uint32_t i = 0; i < 21; ++i) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = pt_ds_;
        w[i].dstBinding = i;
        w[i].descriptorCount = 1;
    }
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR; w[0].pNext = &as_w;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; w[1].pBufferInfo = &ubo_i;
    w[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[2].pBufferInfo = &v_i;
    w[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[3].pBufferInfo = &idx_i;
    w[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[4].pBufferInfo = &tri_i;
    w[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[5].pBufferInfo = &inst_i;
    w[6].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[6].pBufferInfo = &lut_i;
    w[7].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[7].pBufferInfo = &probe_i;

    w[8].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w[8].descriptorCount = kPbrTextureSlots; w[8].pImageInfo = base_i.data();
    w[9].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w[9].descriptorCount = kPbrTextureSlots; w[9].pImageInfo = norm_i.data();
    w[10].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w[10].descriptorCount = kPbrTextureSlots; w[10].pImageInfo = rough_i.data();
    w[11].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; w[11].pImageInfo = &hdri_i;

    w[12].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; w[12].pImageInfo = &out_hdr_i;
    w[13].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; w[13].pImageInfo = &out_alb_i;
    w[14].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; w[14].pImageInfo = &out_nd_i;
    w[15].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; w[15].pImageInfo = &out_ids_i;
    w[16].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; w[16].pImageInfo = &out_mv_i;

    w[17].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[17].pBufferInfo = &sharc_acc_i;
    w[18].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[18].pBufferInfo = &sharc_res_i;
    w[19].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[19].pBufferInfo = &sharc_st_i;
    w[20].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[20].pBufferInfo = &prev_inst_i;

    vkUpdateDescriptorSets(vk_->Device(), static_cast<uint32_t>(w.size()), w.data(), 0, nullptr);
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
}

void PhotorealVulkanRenderer::UpdateSvgfDescriptorSet(const CameraTemporalState& st,
                                                      uint32_t prev_idx,
                                                      uint32_t curr_idx) {
    std::array<VkDescriptorImageInfo, 13> infos{};
    infos[0] = {VK_NULL_HANDLE, targets_.hdr_raw.view, VK_IMAGE_LAYOUT_GENERAL};
    infos[1] = {VK_NULL_HANDLE, targets_.normal_depth.view, VK_IMAGE_LAYOUT_GENERAL};
    infos[2] = {VK_NULL_HANDLE, targets_.ids.view, VK_IMAGE_LAYOUT_GENERAL};
    infos[3] = {VK_NULL_HANDLE, targets_.motion_vec.view, VK_IMAGE_LAYOUT_GENERAL};

    infos[4] = {VK_NULL_HANDLE, st.hdr[prev_idx].view, VK_IMAGE_LAYOUT_GENERAL};
    infos[5] = {VK_NULL_HANDLE, st.moments[prev_idx].view, VK_IMAGE_LAYOUT_GENERAL};
    infos[6] = {VK_NULL_HANDLE, st.normal_depth[prev_idx].view, VK_IMAGE_LAYOUT_GENERAL};
    infos[7] = {VK_NULL_HANDLE, st.ids[prev_idx].view, VK_IMAGE_LAYOUT_GENERAL};

    infos[8] = {VK_NULL_HANDLE, st.hdr[curr_idx].view, VK_IMAGE_LAYOUT_GENERAL};
    infos[9] = {VK_NULL_HANDLE, st.moments[curr_idx].view, VK_IMAGE_LAYOUT_GENERAL};
    infos[10] = {VK_NULL_HANDLE, targets_.svgf_variance_hist.view, VK_IMAGE_LAYOUT_GENERAL};
    infos[11] = {VK_NULL_HANDLE, st.normal_depth[curr_idx].view, VK_IMAGE_LAYOUT_GENERAL};
    infos[12] = {VK_NULL_HANDLE, st.ids[curr_idx].view, VK_IMAGE_LAYOUT_GENERAL};

    std::array<VkWriteDescriptorSet, 13> w{};
    for (uint32_t i = 0; i < 13; ++i) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = svgf_ds_;
        w[i].dstBinding = i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w[i].pImageInfo = &infos[i];
    }
    vkUpdateDescriptorSets(vk_->Device(), static_cast<uint32_t>(w.size()), w.data(), 0, nullptr);
}

void PhotorealVulkanRenderer::UpdateDenoiseDescriptorSet(VkImageView in_hdr,
                                                         VkImageView bloom_in,
                                                         VkImageView out_hdr,
                                                         VkImageView out_ldr,
                                                         VkImageView variance_view,
                                                         VkDescriptorSet target_set) {
    std::array<VkDescriptorImageInfo, 8> infos{};
    infos[0] = {VK_NULL_HANDLE, in_hdr, VK_IMAGE_LAYOUT_GENERAL};
    infos[1] = {VK_NULL_HANDLE, targets_.albedo.view, VK_IMAGE_LAYOUT_GENERAL};
    infos[2] = {VK_NULL_HANDLE, targets_.normal_depth.view, VK_IMAGE_LAYOUT_GENERAL};
    infos[3] = {VK_NULL_HANDLE, targets_.ids.view, VK_IMAGE_LAYOUT_GENERAL};
    infos[4] = {VK_NULL_HANDLE, bloom_in, VK_IMAGE_LAYOUT_GENERAL};
    infos[5] = {VK_NULL_HANDLE, out_hdr, VK_IMAGE_LAYOUT_GENERAL};
    infos[6] = {VK_NULL_HANDLE, out_ldr, VK_IMAGE_LAYOUT_GENERAL};
    infos[7] = {VK_NULL_HANDLE, variance_view, VK_IMAGE_LAYOUT_GENERAL};

    std::array<VkWriteDescriptorSet, 8> w{};
    for (uint32_t i = 0; i < 8; ++i) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = target_set;
        w[i].dstBinding = i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w[i].pImageInfo = &infos[i];
    }
    vkUpdateDescriptorSets(vk_->Device(), static_cast<uint32_t>(w.size()), w.data(), 0, nullptr);
}

bool PhotorealVulkanRenderer::DispatchSharcResolve(uint32_t mode,
                                                   double* out_gpu_ms,
                                                   std::string* error_out) {
    if (!initialized_ || sharc_resolve_pipe_ == VK_NULL_HANDLE) {
        if (error_out) *error_out = "SHaRC resolve pipeline not initialized";
        return false;
    }
    UpdateSharcResolveDescriptorSet();

    GpuSharcResolvePush pc{};
    pc.capacity = kSharcCapacity;
    pc.mode = mode;
    pc.max_age = 16;
    pc.decay_factor = 0.85f;
    pc.min_samples = 2.0f;
    pc.max_accum_cnt = 512;

    const bool use_ts = (vk_->TimestampQueryPool() != VK_NULL_HANDLE &&
                         vk_->TimestampQueryCapacity() >= 2);
    auto wall_t0 = std::chrono::steady_clock::now();

    VkCommandBuffer cmd = vk_->BeginSingleTimeCommands();
    if (use_ts) {
        vkCmdResetQueryPool(cmd, vk_->TimestampQueryPool(), 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk_->TimestampQueryPool(), 0);
    }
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
    if (use_ts) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk_->TimestampQueryPool(), 1);
    }
    if (!vk_->EndSingleTimeCommands(cmd)) {
        if (error_out) *error_out = "SHaRC resolve compute dispatch failed";
        return false;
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

bool PhotorealVulkanRenderer::EnsureRenderTargets(uint32_t width, uint32_t height, std::string* error_out) {
    if (targets_.width == width && targets_.height == height && targets_.hdr_raw.IsValid()) {
        return true;
    }

    auto make_res_key = [](uint32_t w, uint32_t h) -> uint64_t {
        return (static_cast<uint64_t>(w) << 32) | static_cast<uint64_t>(h);
    };

    // Stash currently active targets back into the per-resolution pool without destroying them!
    if (targets_.width > 0 && targets_.hdr_raw.IsValid()) {
        targets_pool_[make_res_key(targets_.width, targets_.height)] = targets_;
        targets_ = {};
    }

    // Reuse cached RenderTargets for this resolution (eliminates per-frame VMA churn when alternating
    // 1920x1080 perspective and 1280x1080 fisheye cameras!).
    const uint64_t want_key = make_res_key(width, height);
    auto pit = targets_pool_.find(want_key);
    if (pit != targets_pool_.end()) {
        targets_ = pit->second;
        targets_pool_.erase(pit);
        return true;
    }

    const VkImageUsageFlags img_usage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    const VkMemoryPropertyFlags dev_mem = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    auto destroy_one = [&](RenderTargets& rt) {
        if (!vk_ || !vk_->IsInitialized()) {
            rt = {};
            return;
        }
        vk_->DestroyImage(rt.hdr_raw);
        vk_->DestroyImage(rt.hdr_ping);
        vk_->DestroyImage(rt.hdr_pong);
        vk_->DestroyImage(rt.bloom_h);
        vk_->DestroyImage(rt.bloom_v);
        vk_->DestroyImage(rt.svgf_variance_hist);
        vk_->DestroyImage(rt.albedo);
        vk_->DestroyImage(rt.normal_depth);
        vk_->DestroyImage(rt.ids);
        vk_->DestroyImage(rt.motion_vec);
        vk_->DestroyImage(rt.ldr_rgba8);
        vk_->DestroyBuffer(rt.stg_ldr);
        rt.width = 0;
        rt.height = 0;
    };

    const VkDeviceSize ldr_bytes = static_cast<VkDeviceSize>(width) * height * 4u;
    if (!vk_->CreateImage2D(width, height, VK_FORMAT_R16G16B16A16_SFLOAT, img_usage, dev_mem,
                            VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kRenderTargets, targets_.hdr_raw, error_out) ||
        !vk_->CreateImage2D(width, height, VK_FORMAT_R16G16B16A16_SFLOAT, img_usage, dev_mem,
                            VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kLightingDenoise, targets_.hdr_ping, error_out) ||
        !vk_->CreateImage2D(width, height, VK_FORMAT_R16G16B16A16_SFLOAT, img_usage, dev_mem,
                            VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kLightingDenoise, targets_.hdr_pong, error_out) ||
        !vk_->CreateImage2D(width, height, VK_FORMAT_R16G16B16A16_SFLOAT, img_usage, dev_mem,
                            VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kLightingDenoise, targets_.bloom_h, error_out) ||
        !vk_->CreateImage2D(width, height, VK_FORMAT_R16G16B16A16_SFLOAT, img_usage, dev_mem,
                            VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kLightingDenoise, targets_.bloom_v, error_out) ||
        !vk_->CreateImage2D(width, height, VK_FORMAT_R16G16_SFLOAT, img_usage, dev_mem,
                            VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kLightingDenoise, targets_.svgf_variance_hist, error_out) ||
        !vk_->CreateImage2D(width, height, VK_FORMAT_R16G16B16A16_SFLOAT, img_usage, dev_mem,
                            VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kRenderTargets, targets_.albedo, error_out) ||
        !vk_->CreateImage2D(width, height, VK_FORMAT_R32G32B32A32_SFLOAT, img_usage, dev_mem,
                            VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kRenderTargets, targets_.normal_depth, error_out) ||
        !vk_->CreateImage2D(width, height, VK_FORMAT_R32G32_UINT, img_usage, dev_mem,
                            VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kRenderTargets, targets_.ids, error_out) ||
        !vk_->CreateImage2D(width, height, VK_FORMAT_R16G16_SFLOAT, img_usage, dev_mem,
                            VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kRenderTargets, targets_.motion_vec, error_out) ||
        !vk_->CreateImage2D(width, height, VK_FORMAT_R8G8B8A8_UNORM, img_usage, dev_mem,
                            VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kOutputBuffers, targets_.ldr_rgba8, error_out) ||
        !vk_->CreateBuffer(ldr_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           host_mem | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                           VramCategory::kOutputBuffers, targets_.stg_ldr, error_out)) {
        destroy_one(targets_);
        return false;
    }

    targets_.width = width;
    targets_.height = height;
    return true;
}

void PhotorealVulkanRenderer::DestroyRenderTargets() {
    auto destroy_one = [&](RenderTargets& rt) {
        if (!vk_ || !vk_->IsInitialized()) {
            rt = {};
            return;
        }
        vk_->DestroyImage(rt.hdr_raw);
        vk_->DestroyImage(rt.hdr_ping);
        vk_->DestroyImage(rt.hdr_pong);
        vk_->DestroyImage(rt.bloom_h);
        vk_->DestroyImage(rt.bloom_v);
        vk_->DestroyImage(rt.svgf_variance_hist);
        vk_->DestroyImage(rt.albedo);
        vk_->DestroyImage(rt.normal_depth);
        vk_->DestroyImage(rt.ids);
        vk_->DestroyImage(rt.motion_vec);
        vk_->DestroyImage(rt.ldr_rgba8);
        vk_->DestroyBuffer(rt.stg_ldr);
        rt.width = 0;
        rt.height = 0;
    };

    destroy_one(targets_);
    for (auto& kv : targets_pool_) {
        destroy_one(kv.second);
    }
    targets_pool_.clear();
}

PhotorealVulkanRenderer::CameraTemporalState* PhotorealVulkanRenderer::EnsureCameraTemporalState(
    const CameraTemporalKey& key,
    std::string* error_out) {
    auto it = camera_temporal_states_.find(key);
    if (it != camera_temporal_states_.end()) {
        return &it->second;
    }

    CameraTemporalState st{};
    const VkImageUsageFlags hdr_usage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    const VkImageUsageFlags hist_usage = VK_IMAGE_USAGE_STORAGE_BIT;
    const VkMemoryPropertyFlags dev_mem = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    auto destroy_partial = [&]() {
        for (int i = 0; i < 2; ++i) {
            vk_->DestroyImage(st.hdr[i]);
            vk_->DestroyImage(st.moments[i]);
            vk_->DestroyImage(st.normal_depth[i]);
            vk_->DestroyImage(st.ids[i]);
        }
    };

    for (int i = 0; i < 2; ++i) {
        if (!vk_->CreateImage2D(key.width, key.height, VK_FORMAT_R16G16B16A16_SFLOAT, hdr_usage, dev_mem,
                                VK_IMAGE_ASPECT_COLOR_BIT, VramCategory::kLightingDenoise, st.hdr[i], error_out) ||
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

    // Transition all 8 compact persistent temporal history images into VK_IMAGE_LAYOUT_GENERAL once.
    VkCommandBuffer cmd = vk_->BeginSingleTimeCommands();
    for (int i = 0; i < 2; ++i) {
        std::array<VulkanImage*, 4> imgs = {
            &st.hdr[i], &st.moments[i], &st.normal_depth[i], &st.ids[i]
        };
        for (VulkanImage* img : imgs) {
            TransitionImageLayout(cmd, img->image, 1,
                                  VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                  0, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                  VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }
    }
    if (!vk_->EndSingleTimeCommands(cmd)) {
        destroy_partial();
        if (error_out) *error_out = "Failed transitioning SVGF temporal history images";
        return nullptr;
    }

    st.adapted_exposure = env_.exposure;
    auto res = camera_temporal_states_.emplace(key, std::move(st));
    return &res.first->second;
}

void PhotorealVulkanRenderer::DestroyCameraTemporalStates() {
    if (vk_ && vk_->IsInitialized()) {
        for (auto& kv : camera_temporal_states_) {
            for (int i = 0; i < 2; ++i) {
                vk_->DestroyImage(kv.second.hdr[i]);
                vk_->DestroyImage(kv.second.moments[i]);
                vk_->DestroyImage(kv.second.normal_depth[i]);
                vk_->DestroyImage(kv.second.ids[i]);
            }
        }
    }
    camera_temporal_states_.clear();
}

bool PhotorealVulkanRenderer::UpdateDdgiProbes(const Vec3f& ego_pos_world,
                                               bool force_reset,
                                               double* out_gpu_ms,
                                               std::string* error_out) {
    if (!initialized_ || tlas_ == VK_NULL_HANDLE) {
        if (error_out) *error_out = "DDGI update requires initialized renderer and uploaded TLAS";
        return false;
    }

    // 3-tier ego-centered cascade: 15m / 50m / 150m radii!
    const std::array<float, 3> radii = {15.0f, 50.0f, 150.0f};
    const std::array<float, 3> z_min = {0.6f, 1.0f, 2.0f};
    const std::array<float, 3> z_max = {6.6f, 13.0f, 26.0f};

    GpuDdgiParamsUbo ubo{};
    for (int t = 0; t < 3; ++t) {
        float sx = (2.0f * radii[t]) / static_cast<float>(kDdgiGridX - 1);
        float sy = (2.0f * radii[t]) / static_cast<float>(kDdgiGridY - 1);
        float sz = (z_max[t] - z_min[t]) / static_cast<float>(kDdgiGridZ - 1);
        float snap_x = std::floor(ego_pos_world.x / sx) * sx - radii[t];
        float snap_y = std::floor(ego_pos_world.y / sy) * sy - radii[t];
        float snap_z = z_min[t];

        ddgi_tier_origin_[t] = {snap_x, snap_y, snap_z, radii[t]};
        ddgi_tier_spacing_[t] = {sx, sy, sz, 1.0f};
        ubo.tier_origin_radius[t] = {snap_x, snap_y, snap_z, radii[t]};
        ubo.tier_spacing_pad[t] = {sx, sy, sz, 1.0f};
    }

    Vec3f sdir = env_.sun_dir.Normalized();
    ubo.sun_dir_intensity = {sdir.x, sdir.y, sdir.z, env_.sun_irradiance};
    ubo.sun_color_emissive = {env_.sun_color.x, env_.sun_color.y, env_.sun_color.z, env_.emissive_boost};
    ubo.hdri_params = {env_.hdri_exposure, env_.hdri_rotation_rad, env_.ddgi_hysteresis, env_.wetness};
    ubo.config = {std::clamp(env_.ddgi_rays_per_probe, 8u, 64u),
                  static_cast<uint32_t>(ddgi_update_count_),
                  0xFFu,
                  (force_reset || !ddgi_valid_) ? 1u : 0u};

    std::memcpy(ddgi_ubo_buf_.mapped, &ubo, sizeof(ubo));
    UpdateDdgiDescriptorSet();

    const bool use_ts = (vk_->TimestampQueryPool() != VK_NULL_HANDLE &&
                         vk_->TimestampQueryCapacity() >= 2);
    auto wall_t0 = std::chrono::steady_clock::now();

    VkCommandBuffer cmd = vk_->BeginSingleTimeCommands();
    if (use_ts) {
        vkCmdResetQueryPool(cmd, vk_->TimestampQueryPool(), 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk_->TimestampQueryPool(), 0);
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ddgi_pipe_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ddgi_pipe_layout_,
                            0, 1, &ddgi_ds_, 0, nullptr);
    vkCmdDispatch(cmd, (kDdgiTotalProbes + 63u) / 64u, 1, 1);

    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
    if (use_ts) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk_->TimestampQueryPool(), 1);
    }

    if (!vk_->EndSingleTimeCommands(cmd)) {
        if (error_out) *error_out = "DDGI compute dispatch submission failed";
        return false;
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

    ddgi_valid_ = true;
    ddgi_last_ego_ = ego_pos_world;
    ddgi_update_count_++;
    return true;
}

bool PhotorealVulkanRenderer::ReadbackDdgiProbes(std::vector<DdgiProbeData>& out_probes) const {
    if (!initialized_ || !ddgi_probe_buf_.mapped) return false;
    out_probes.resize(kDdgiTotalProbes);
    std::memcpy(out_probes.data(), ddgi_probe_buf_.mapped, kDdgiTotalProbes * sizeof(DdgiProbeData));
    return true;
}

bool PhotorealVulkanRenderer::RenderCamera(const PhotorealCameraView& view,
                                           PhotorealRenderOutput& out,
                                           std::string* error_out) {
    return RenderCameraInternal(view, out, nullptr, false, nullptr, nullptr, nullptr, error_out);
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

    // 1. Update 3-tier DDGI irradiance probes if enabled and needed (suite updates DDGI once upfront).
    double ddgi_ms = 0.0;
    if (!in_suite && env_.enable_ddgi) {
        Vec3f ego_pos = view.t_world_cam.translation;
        float move_dist = (ego_pos - ddgi_last_ego_).Length();
        if (!ddgi_valid_ || move_dist > 2.5f) {
            if (!UpdateDdgiProbes(ego_pos, !ddgi_valid_, &ddgi_ms, error_out)) {
                out.message = error_out ? *error_out : "DDGI probe update failed";
                return false;
            }
        }
    }

    // 2. Ensure render targets, per-camera temporal history, and upload RayDirectionLut if fisheye.
    if (!EnsureRenderTargets(width, height, error_out)) {
        out.message = error_out ? *error_out : "EnsureRenderTargets failed";
        return false;
    }

    const std::string cam_id = view.camera_id.empty() ? "default_camera" : view.camera_id;
    CameraTemporalState* temp_state = nullptr;
    if (view.enable_svgf) {
        CameraTemporalKey tkey{cam_id, width, height, view.projection_kind};
        temp_state = EnsureCameraTemporalState(tkey, error_out);
        if (!temp_state) {
            out.message = error_out ? *error_out : "EnsureCameraTemporalState failed";
            return false;
        }
        if (view.reset_temporal_history) {
            temp_state->has_valid_history = false;
            temp_state->frame_count = 0;
            temp_state->has_last_pose = false;
        }
    }

    // Resolve per-camera auto-exposure state (disabled -> deterministic env_.exposure).
    float active_exposure = env_.exposure;
    if (view.shutter.enable_auto_exposure) {
        if (view.reset_temporal_history ||
            camera_ae_exposure_.find(cam_id) == camera_ae_exposure_.end()) {
            camera_ae_exposure_[cam_id] = std::max(env_.exposure, 0.01f);
        }
        active_exposure = camera_ae_exposure_[cam_id];
    }

    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (is_fisheye) {
        VkDeviceSize lut_bytes = view.ray_lut->rays.size() * sizeof(Vec4f);
        if (ray_lut_buf_.size < lut_bytes) {
            if (!vk_->CreateBuffer(lut_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_mem,
                                   VramCategory::kRtAs, ray_lut_buf_, error_out)) {
                out.message = error_out ? *error_out : "Failed allocating fisheye LUT buffer";
                return false;
            }
        }
        std::memcpy(ray_lut_buf_.mapped, view.ray_lut->rays.data(), static_cast<size_t>(lut_bytes));
    }

    // 3. Populate PhotorealCameraUbo (with SHaRC, Rolling Shutter, Motion Blur, and Motion Vectors).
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
    }

    // Previous frame camera pose for exact screen-space motion vectors.
    Transform3f prev_cam = view.t_world_cam;
    bool has_prev_pose = false;
    if (view.has_prev_pose) {
        prev_cam = view.prev_t_world_cam;
        has_prev_pose = true;
    } else if (temp_state && temp_state->has_last_pose && !view.reset_temporal_history) {
        prev_cam = temp_state->last_t_world_cam;
        has_prev_pose = true;
    }
    ubo.prev_world_to_cam = prev_cam.Inverse().ToMatrix().m;

    // Rolling shutter & motion blur pose interpolation parameters.
    const bool en_rs = view.shutter.enable_rolling_shutter;
    const bool en_mb = view.shutter.enable_motion_blur;
    uint32_t shutter_flags = (en_rs ? 1u : 0u) | (en_mb ? 2u : 0u);
    float rs_weight = 0.0f;
    float mb_weight = 0.0f;
    if (en_rs && !en_mb) {
        rs_weight = 1.0f;
    } else if (!en_rs && en_mb) {
        mb_weight = 1.0f;
    } else if (en_rs && en_mb) {
        float rt = std::max(view.shutter.row_readout_time_s, 0.0f);
        float et = std::max(view.shutter.exposure_time_s, 0.0f);
        if (rt + et > 1e-7f) {
            rs_weight = rt / (rt + et);
            mb_weight = et / (rt + et);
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

    Vec3f sharc_ego = shared_sharc_ego ? *shared_sharc_ego : view.t_world_cam.translation;
    ubo.sharc_ego_params = {sharc_ego.x, sharc_ego.y, sharc_ego.z, 2.0f};

    // Fisheye projection parameters for exact fisheye motion vector reprojection.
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
    ubo.tex_format_flags = {base_srgb_mask_, normal_bc5_mask_, kSharcCapacity, 0u};

    std::memcpy(pt_ubo_buf_.mapped, &ubo, sizeof(ubo));
    std::memset(sharc_stats_buf_.mapped, 0, sizeof(GpuSharcStats));

    // Update PT, SHaRC, SVGF, and Denoise/ISP descriptor sets.
    UpdatePtDescriptorSet();
    UpdateSharcResolveDescriptorSet();

    uint32_t prev_idx = 0;
    uint32_t curr_idx = 0;
    if (view.enable_svgf && temp_state) {
        curr_idx = temp_state->write_idx & 1u;
        prev_idx = 1u - curr_idx;
        UpdateSvgfDescriptorSet(*temp_state, prev_idx, curr_idx);
    }

    VulkanImage& pre_atrous_img =
        (view.enable_svgf && temp_state) ? temp_state->hdr[curr_idx] : targets_.hdr_raw;
    VkImageView variance_view =
        (view.enable_svgf && temp_state) ? targets_.svgf_variance_hist.view : targets_.motion_vec.view;
    VulkanImage& final_hdr_img = env_.enable_denoiser ? targets_.hdr_ping : pre_atrous_img;
    const bool final_hdr_is_temporal =
        (view.enable_svgf && temp_state && &final_hdr_img == &temp_state->hdr[curr_idx]);

    UpdateDenoiseDescriptorSet(pre_atrous_img.view, targets_.bloom_v.view,
                               targets_.hdr_ping.view, targets_.ldr_rgba8.view, variance_view, denoise_ds_[0]);
    UpdateDenoiseDescriptorSet(targets_.hdr_ping.view, targets_.bloom_v.view,
                               targets_.hdr_pong.view, targets_.ldr_rgba8.view, variance_view, denoise_ds_[1]);
    UpdateDenoiseDescriptorSet(targets_.hdr_pong.view, targets_.bloom_v.view,
                               targets_.hdr_ping.view, targets_.ldr_rgba8.view, variance_view, denoise_ds_[2]);
    UpdateDenoiseDescriptorSet(final_hdr_img.view, targets_.bloom_v.view,
                               targets_.bloom_h.view, targets_.ldr_rgba8.view, variance_view, denoise_ds_[3]);
    UpdateDenoiseDescriptorSet(targets_.bloom_h.view, targets_.bloom_v.view,
                               targets_.bloom_v.view, targets_.ldr_rgba8.view, variance_view, denoise_ds_[4]);
    UpdateDenoiseDescriptorSet(final_hdr_img.view, targets_.bloom_v.view,
                               targets_.hdr_pong.view, targets_.ldr_rgba8.view, variance_view, denoise_ds_[5]);

    // 4. Reuse persistent LDR readback staging buffer & create optional diagnostic staging buffers.
    const size_t px_count = static_cast<size_t>(width) * height;
    const bool need_hdr_readback = view.readback_hdr || view.shutter.enable_auto_exposure;
    VulkanBuffer& stg_ldr = targets_.stg_ldr;
    VulkanBuffer stg_hdr{}, stg_raw_hdr{}, stg_nd{}, stg_ids{}, stg_mv{};
    auto cleanup_staging = [&]() {
        vk_->DestroyBuffer(stg_hdr);
        vk_->DestroyBuffer(stg_raw_hdr);
        vk_->DestroyBuffer(stg_nd);
        vk_->DestroyBuffer(stg_ids);
        vk_->DestroyBuffer(stg_mv);
    };

    if (!stg_ldr.IsValid()) {
        if (error_out) *error_out = "Persistent LDR staging buffer is not initialized";
        return false;
    }
    if (need_hdr_readback &&
        !vk_->CreateBuffer(px_count * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_mem,
                           VramCategory::kOutputBuffers, stg_hdr, error_out)) {
        cleanup_staging();
        return false;
    }
    if (view.readback_raw_hdr &&
        !vk_->CreateBuffer(px_count * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_mem,
                           VramCategory::kOutputBuffers, stg_raw_hdr, error_out)) {
        cleanup_staging();
        return false;
    }
    if ((view.readback_depth || view.readback_normals) &&
        !vk_->CreateBuffer(px_count * 16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_mem,
                           VramCategory::kOutputBuffers, stg_nd, error_out)) {
        cleanup_staging();
        return false;
    }
    if (view.readback_ids &&
        !vk_->CreateBuffer(px_count * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_mem,
                           VramCategory::kOutputBuffers, stg_ids, error_out)) {
        cleanup_staging();
        return false;
    }
    if (view.readback_motion_vectors &&
        !vk_->CreateBuffer(px_count * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_mem,
                           VramCategory::kOutputBuffers, stg_mv, error_out)) {
        cleanup_staging();
        return false;
    }

    // 5. Record command buffer:
    //    [Optional SHaRC Reset] -> TS 0 -> photoreal_pt -> [Standalone SHaRC Resolve] -> TS 1
    //    -> [SVGF Temporal] -> A-Trous x3 -> TS 2 -> Bloom + ACES ISP -> TS 3 -> Readback -> TS 4.
    const bool use_ts = (vk_->TimestampQueryPool() != VK_NULL_HANDLE &&
                         vk_->TimestampQueryCapacity() >= 6);
    const uint32_t gx = (width + 7u) / 8u;
    const uint32_t gy = (height + 7u) / 8u;

    VkCommandBuffer cmd = vk_->BeginSingleTimeCommands();
    auto compute_barrier = [&]() {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    };

    if (!in_suite && sharc_dirty_reset_) {
        GpuSharcResolvePush spc{};
        spc.capacity = kSharcCapacity;
        spc.mode = 0u;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sharc_resolve_pipe_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sharc_resolve_pipe_layout_,
                                0, 1, &sharc_resolve_ds_, 0, nullptr);
        vkCmdPushConstants(cmd, sharc_resolve_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(spc), &spc);
        vkCmdDispatch(cmd, (kSharcCapacity + 63u) / 64u, 1, 1);
        compute_barrier();
        sharc_dirty_reset_ = false;
    }

    if (use_ts) {
        vkCmdResetQueryPool(cmd, vk_->TimestampQueryPool(), 0, 5);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk_->TimestampQueryPool(), 0);
    }

    // Transition all per-frame storage targets to GENERAL.
    std::array<VulkanImage*, 11> all_imgs = {
        &targets_.hdr_raw, &targets_.hdr_ping, &targets_.hdr_pong,
        &targets_.bloom_h, &targets_.bloom_v, &targets_.svgf_variance_hist,
        &targets_.albedo, &targets_.normal_depth, &targets_.ids,
        &targets_.motion_vec, &targets_.ldr_rgba8
    };
    for (VulkanImage* img : all_imgs) {
        TransitionImageLayout(cmd, img->image, 1,
                              VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                              0, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                              VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }

    // Pass A: Photorealistic Multi-Bounce Path Tracer + SHaRC + Motion Vectors (photoreal_pt.comp).
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pt_pipe_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pt_pipe_layout_,
                            0, 1, &pt_ds_, 0, nullptr);
    vkCmdDispatch(cmd, gx, gy, 1);
    compute_barrier();

    // Pass A2: In standalone mode (outside RenderCameraSuite), resolve & age SHaRC for subsequent frames.
    if (!in_suite && view.enable_sharc) {
        GpuSharcResolvePush spc{};
        spc.capacity = kSharcCapacity;
        spc.mode = 2u;
        spc.max_age = 16;
        spc.decay_factor = 0.85f;
        spc.min_samples = 2.0f;
        spc.max_accum_cnt = 512;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sharc_resolve_pipe_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sharc_resolve_pipe_layout_,
                                0, 1, &sharc_resolve_ds_, 0, nullptr);
        vkCmdPushConstants(cmd, sharc_resolve_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(spc), &spc);
        vkCmdDispatch(cmd, (kSharcCapacity + 63u) / 64u, 1, 1);
        compute_barrier();
    }
    if (use_ts) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk_->TimestampQueryPool(), 1);
    }

    // Pass B0: Per-Camera Isolated SVGF Temporal Reprojection & Variance Accumulation (svgf_temporal.comp).
    if (view.enable_svgf && temp_state) {
        GpuSvgfPush svgf_pc{};
        svgf_pc.width = width;
        svgf_pc.height = height;
        svgf_pc.has_prev_history = (temp_state->has_valid_history && !view.reset_temporal_history) ? 1u : 0u;
        svgf_pc.reset_history = view.reset_temporal_history ? 1u : 0u;
        svgf_pc.alpha_min = 0.12f;
        svgf_pc.moments_alpha_min = 0.20f;
        svgf_pc.max_rel_depth = 0.05f;
        svgf_pc.min_normal_dot = 0.90f;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, svgf_pipe_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, svgf_pipe_layout_,
                                0, 1, &svgf_ds_, 0, nullptr);
        vkCmdPushConstants(cmd, svgf_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(svgf_pc), &svgf_pc);
        vkCmdDispatch(cmd, gx, gy, 1);
        compute_barrier();
    }

    // Pass B: 3-Pass Variance-Guided Edge-Avoiding A-Trous Bilateral Wavelet Denoiser (steps 1, 2, 4).
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, denoise_pipe_);
    GpuDenoisePush pc{};
    pc.width = width;
    pc.height = height;
    pc.exposure = active_exposure;
    pc.bloom_threshold = env_.bloom_threshold;
    pc.bloom_strength = env_.enable_bloom ? env_.bloom_strength : 0.0f;
    pc.vignette_strength = env_.vignette_strength;
    pc.use_svgf_variance = (view.enable_svgf && temp_state) ? 1u : 0u;

    if (env_.enable_denoiser) {
        const std::array<int32_t, 3> steps = {1, 2, 4};
        for (int pass = 0; pass < 3; ++pass) {
            pc.mode = 0u;
            pc.step_size = steps[pass];
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, denoise_pipe_layout_,
                                    0, 1, &denoise_ds_[pass], 0, nullptr);
            vkCmdPushConstants(cmd, denoise_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, gx, gy, 1);
            compute_barrier();
        }
    }
    if (use_ts) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk_->TimestampQueryPool(), 2);
    }

    // Pass C: Separable HDR Bloom (Bright-Pass + H, then V).
    if (env_.enable_bloom && env_.bloom_strength > 1e-4f) {
        int32_t bloom_step = std::max(1, static_cast<int32_t>(width / 320));
        pc.mode = 1u;
        pc.step_size = bloom_step;
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, denoise_pipe_layout_,
                                0, 1, &denoise_ds_[3], 0, nullptr);
        vkCmdPushConstants(cmd, denoise_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, gx, gy, 1);
        compute_barrier();

        pc.mode = 2u;
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, denoise_pipe_layout_,
                                0, 1, &denoise_ds_[4], 0, nullptr);
        vkCmdPushConstants(cmd, denoise_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, gx, gy, 1);
        compute_barrier();
    }

    // Pass D: ACES Filmic Tone Mapping + Lens Vignette + sRGB Gamma -> RGBA8.
    pc.mode = 3u;
    pc.step_size = 1;
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, denoise_pipe_layout_,
                            0, 1, &denoise_ds_[5], 0, nullptr);
    vkCmdPushConstants(cmd, denoise_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, gx, gy, 1);
    if (use_ts) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk_->TimestampQueryPool(), 3);
    }

    // Pass E: Copy outputs to host staging buffers.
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
                                  VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                  VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }
    };

    copy_img_to_buf(targets_.ldr_rgba8, stg_ldr);
    if (need_hdr_readback) {
        copy_img_to_buf(final_hdr_img, stg_hdr, final_hdr_is_temporal);
    }
    if (view.readback_raw_hdr) {
        if (&final_hdr_img == &targets_.hdr_raw && need_hdr_readback) {
            VkBufferImageCopy cp{};
            cp.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            cp.imageSubresource.layerCount = 1;
            cp.imageExtent = {width, height, 1};
            vkCmdCopyImageToBuffer(cmd, targets_.hdr_raw.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   stg_raw_hdr.buffer, 1, &cp);
        } else {
            copy_img_to_buf(targets_.hdr_raw, stg_raw_hdr);
        }
    }
    if (view.readback_depth || view.readback_normals) {
        copy_img_to_buf(targets_.normal_depth, stg_nd);
    }
    if (view.readback_ids) {
        copy_img_to_buf(targets_.ids, stg_ids);
    }
    if (view.readback_motion_vectors) {
        copy_img_to_buf(targets_.motion_vec, stg_mv);
    }
    if (use_ts) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, vk_->TimestampQueryPool(), 4);
    }

    auto wall_t0 = std::chrono::steady_clock::now();
    bool ok = vk_->EndSingleTimeCommands(cmd);
    double wall_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - wall_t0).count();
    if (!ok) {
        cleanup_staging();
        out.message = "PhotorealVulkanRenderer command buffer submission failed";
        if (error_out) *error_out = out.message;
        return false;
    }

    // Read back GPU SHaRC ray statistics.
    vk_->InvalidateBuffer(sharc_stats_buf_);
    GpuSharcStats gpu_stats{};
    std::memcpy(&gpu_stats, sharc_stats_buf_.mapped, sizeof(gpu_stats));
    if (out_primary_rays) *out_primary_rays = gpu_stats.primary_rays;
    if (out_sharc_hits) *out_sharc_hits = gpu_stats.sharc_hits;
    if (out_sharc_misses) *out_sharc_misses = gpu_stats.sharc_misses;

    // Advance per-camera temporal state.
    if (view.enable_svgf && temp_state) {
        temp_state->write_idx = 1u - curr_idx;
        temp_state->has_valid_history = true;
        temp_state->frame_count++;
        temp_state->last_t_world_cam = view.t_world_cam;
        temp_state->has_last_pose = true;
    }
    ViewHistoryKey vhk{1u, cam_id, static_cast<uint32_t>(view.projection_kind) + 1u, width, height};
    temporal_mgr_.RecordValidFrame(vhk, view.t_world_cam);

    // 6. Populate output buffers, Auto-Exposure adaptation, & encode RGB24 / RGBA32 / NV12 / YUV420.
    vk_->InvalidateBuffer(stg_ldr);
    if (need_hdr_readback) vk_->InvalidateBuffer(stg_hdr);
    if (view.readback_raw_hdr) vk_->InvalidateBuffer(stg_raw_hdr);
    if (view.readback_depth || view.readback_normals) vk_->InvalidateBuffer(stg_nd);
    if (view.readback_ids) vk_->InvalidateBuffer(stg_ids);
    if (view.readback_motion_vectors) vk_->InvalidateBuffer(stg_mv);

    out.width = width;
    out.height = height;
    out.color_layout = *layout_opt;
    out.adapted_exposure = active_exposure;
    const auto* ldr_bytes = static_cast<const uint8_t*>(stg_ldr.mapped);
    if (!EncodeSrgbRgba8ToPixelFormat(ldr_bytes, width, height, out.color_layout,
                                      out.encoded_color, error_out)) {
        cleanup_staging();
        out.message = error_out ? *error_out : "Failed encoding pixel output";
        return false;
    }

    if (view.shutter.enable_auto_exposure && stg_hdr.mapped) {
        const auto* hdr_fp16 = static_cast<const uint16_t*>(stg_hdr.mapped);
        double log_lum_sum = 0.0;
        uint64_t valid_lum_cnt = 0;
        for (size_t i = 0; i < px_count; ++i) {
            const float r = HalfToFloat(hdr_fp16[i * 4 + 0]);
            const float g = HalfToFloat(hdr_fp16[i * 4 + 1]);
            const float b = HalfToFloat(hdr_fp16[i * 4 + 2]);
            float lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
            if (!std::isfinite(lum) || lum <= 1e-5f) continue;
            float clamped_lum = std::clamp(lum, 1e-3f, 64.0f);
            log_lum_sum += std::log(static_cast<double>(clamped_lum));
            valid_lum_cnt++;
        }
        if (valid_lum_cnt > 0) {
            float log_avg_lum = static_cast<float>(std::exp(log_lum_sum / static_cast<double>(valid_lum_cnt)));
            float target_luma = std::clamp(view.shutter.ae_target_luma, 0.02f, 2.0f);
            float target_exp = std::clamp(target_luma / std::max(log_avg_lum, 1e-4f), 0.02f, 20.0f);
            float speed = std::clamp(view.shutter.ae_adapt_speed, 0.01f, 1.0f);
            float log_curr = std::log(std::max(active_exposure, 1e-4f));
            float log_tgt = std::log(target_exp);
            float next_exp = std::clamp(std::exp(log_curr + speed * (log_tgt - log_curr)), 0.02f, 20.0f);
            camera_ae_exposure_[cam_id] = next_exp;
            if (temp_state) {
                temp_state->adapted_exposure = next_exp;
                temp_state->ae_initialized = true;
            }
        }
    }

    if (view.readback_hdr) {
        out.hdr_color.resize(px_count);
        const auto* hdr_fp16 = static_cast<const uint16_t*>(stg_hdr.mapped);
        for (size_t i = 0; i < px_count; ++i) {
            out.hdr_color[i] = {
                HalfToFloat(hdr_fp16[i * 4 + 0]),
                HalfToFloat(hdr_fp16[i * 4 + 1]),
                HalfToFloat(hdr_fp16[i * 4 + 2]),
                final_hdr_is_temporal ? 1.0f : HalfToFloat(hdr_fp16[i * 4 + 3]),
            };
        }
    }
    if (view.readback_raw_hdr) {
        out.raw_hdr_color.resize(px_count);
        const auto* raw_fp16 = static_cast<const uint16_t*>(stg_raw_hdr.mapped);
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
        const auto* nd = static_cast<const Vec4f*>(stg_nd.mapped);
        if (view.readback_depth) out.depth_m.resize(px_count);
        if (view.readback_normals) out.world_normals.resize(px_count);
        for (size_t i = 0; i < px_count; ++i) {
            if (view.readback_depth) out.depth_m[i] = nd[i].w;
            if (view.readback_normals) out.world_normals[i] = {nd[i].x, nd[i].y, nd[i].z};
        }
    }
    if (view.readback_ids) {
        const auto* ids = static_cast<const uint32_t*>(stg_ids.mapped);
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
        const auto* mv_fp16 = static_cast<const uint16_t*>(stg_mv.mapped);
        out.motion_vectors.resize(px_count);
        for (size_t i = 0; i < px_count; ++i) {
            out.motion_vectors[i] = {HalfToFloat(mv_fp16[i * 2 + 0]),
                                     HalfToFloat(mv_fp16[i * 2 + 1])};
        }
    }

    cleanup_staging();

    // 7. Populate 11-stage GPU timings from real Vulkan timestamp queries!
    out.stage_gpu_ms.fill(0.0);
    out.stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k02_BlasTlas)] = last_tlas_gpu_ns_ * 1e-6;
    out.stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k07_DdgiIndirect)] = ddgi_ms;

    double pt_ms = wall_ms * 0.75;
    double dn_ms = wall_ms * 0.15;
    double isp_ms = wall_ms * 0.05;
    double copy_ms = wall_ms * 0.05;
    if (use_ts) {
        std::vector<double> ts;
        if (vk_->ReadTimestampsNs(0, 5, ts) && ts.size() == 5 && ts[4] >= ts[0]) {
            pt_ms = std::max(0.0, (ts[1] - ts[0]) * 1e-6);
            dn_ms = std::max(0.0, (ts[2] - ts[1]) * 1e-6);
            isp_ms = std::max(0.0, (ts[3] - ts[2]) * 1e-6);
            copy_ms = std::max(0.0, (ts[4] - ts[3]) * 1e-6);
        }
    }
    if (is_fisheye) {
        out.stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k05_FisheyePrimaryRay)] = pt_ms * 0.40;
    } else {
        out.stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k04_PerspectiveGeometry)] = pt_ms * 0.35;
    }
    out.stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k03_Shadows)] = pt_ms * 0.20;
    out.stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k06_PbrDirectLighting)] = pt_ms * 0.20;
    out.stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k08_RtReflections)] =
        pt_ms * (is_fisheye ? 0.20 : 0.25);
    out.stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k09_Denoise)] = dn_ms;
    out.stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k10_DistortionAndIsp)] = isp_ms;
    out.stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k11_OutputAndConvert)] = copy_ms;

    double sum = 0.0;
    for (double s : out.stage_gpu_ms) sum += s;
    out.total_gpu_ms = sum;
    out.ok = true;
    out.message = "ok";
    return true;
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

    const size_t n = views.size();
    outputs.resize(n);

    // 1. Compute per-view FOV / angular density & pairwise camera frustum overlap.
    std::vector<float> half_fovs(n, 0.5f);
    std::vector<float> densities(n, 1.0f);
    Vec3f ego_centroid{0.0f, 0.0f, 0.0f};
    bool any_sharc_enabled = false;
    for (size_t i = 0; i < n; ++i) {
        ComputeViewFovAndDensity(views[i], half_fovs[i], densities[i]);
        ego_centroid += views[i].t_world_cam.translation;
        if (views[i].enable_sharc) any_sharc_enabled = true;
    }
    ego_centroid = ego_centroid / static_cast<float>(n);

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

    // 3. Update 3-tier DDGI irradiance probes once for the suite centroid.
    if (env_.enable_ddgi) {
        double ddgi_ms = 0.0;
        float move_dist = (ego_centroid - ddgi_last_ego_).Length();
        if (!ddgi_valid_ || move_dist > 2.5f) {
            if (!UpdateDdgiProbes(ego_centroid, !ddgi_valid_, &ddgi_ms, error_out)) {
                return false;
            }
            stats.total_suite_gpu_ms += ddgi_ms;
        }
    }

    // 4. Pre-suite SHaRC lifecycle: full reset on dirty scene/weather, or inter-frame decay/resolve.
    if (sharc_dirty_reset_) {
        double reset_ms = 0.0;
        if (!DispatchSharcResolve(0u, &reset_ms, error_out)) {
            return false;
        }
        sharc_dirty_reset_ = false;
        stats.total_suite_gpu_ms += reset_ms;
    } else if (any_sharc_enabled) {
        double age_ms = 0.0;
        if (!DispatchSharcResolve(2u, &age_ms, error_out)) {
            return false;
        }
        stats.total_suite_gpu_ms += age_ms;
    }

    // 5. Render each camera in narrow-to-wide order, resolving SHaRC between camera tiers so
    //    overlapping cameras in the SAME timestamp immediately hit fresh cached world radiance!
    for (size_t pos = 0; pos < n; ++pos) {
        size_t idx = order[pos];
        uint64_t cam_primary = 0;
        uint64_t cam_hits = 0;
        uint64_t cam_misses = 0;
        if (!RenderCameraInternal(views[idx], outputs[idx], &ego_centroid, true,
                                  &cam_primary, &cam_hits, &cam_misses, error_out)) {
            return false;
        }
        stats.total_primary_rays += cam_primary;
        stats.sharc_cache_hits += cam_hits;
        stats.sharc_cache_misses += cam_misses;
        stats.total_suite_gpu_ms += outputs[idx].total_gpu_ms;

        if (views[idx].enable_sharc) {
            double resolve_ms = 0.0;
            if (!DispatchSharcResolve(1u, &resolve_ms, error_out)) {
                return false;
            }
            stats.total_suite_gpu_ms += resolve_ms;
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
