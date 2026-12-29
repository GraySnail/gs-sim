#include "engine/assets/texture_loader.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>

#include <nlohmann/json.hpp>

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include <stb/stb_image.h>

namespace gs {

namespace fs = std::filesystem;

namespace {

const std::array<float, 256>& SrgbToLinearLut() {
    static const std::array<float, 256> kLut = []() {
        std::array<float, 256> lut{};
        for (int i = 0; i < 256; ++i) {
            float s = static_cast<float>(i) / 255.0f;
            if (s <= 0.04045f) {
                lut[static_cast<size_t>(i)] = s / 12.92f;
            } else {
                lut[static_cast<size_t>(i)] = std::pow((s + 0.055f) / 1.055f, 2.4f);
            }
        }
        return lut;
    }();
    return kLut;
}

uint8_t LinearToSrgbByte(float lin) {
    float c = std::clamp(lin, 0.0f, 1.0f);
    float s = (c <= 0.0031308f) ? (12.92f * c)
                                : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
    int v = static_cast<int>(std::lround(std::clamp(s, 0.0f, 1.0f) * 255.0f));
    return static_cast<uint8_t>(std::clamp(v, 0, 255));
}

uint8_t FloatToUnormByte(float v) {
    int iv = static_cast<int>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f));
    return static_cast<uint8_t>(std::clamp(iv, 0, 255));
}

// Area-weighted box-filter downsample of an RGBA8 image from (src_w, src_h) to (dst_w, dst_h).
std::vector<uint8_t> BoxDownsampleRgba8(const uint8_t* src,
                                        uint32_t src_w,
                                        uint32_t src_h,
                                        uint32_t dst_w,
                                        uint32_t dst_h,
                                        bool is_srgb,
                                        bool is_normal_map) {
    std::vector<uint8_t> dst(static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) * 4u, 0u);
    const auto& lut = SrgbToLinearLut();
    const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
    const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);

    for (uint32_t dy = 0; dy < dst_h; ++dy) {
        const float fy0 = static_cast<float>(dy) * scale_y;
        const float fy1 = static_cast<float>(dy + 1u) * scale_y;
        const uint32_t sy0 = std::min(src_h - 1u, static_cast<uint32_t>(std::floor(fy0)));
        const uint32_t sy1 = std::min(src_h, std::max(sy0 + 1u, static_cast<uint32_t>(std::ceil(fy1))));

        for (uint32_t dx = 0; dx < dst_w; ++dx) {
            const float fx0 = static_cast<float>(dx) * scale_x;
            const float fx1 = static_cast<float>(dx + 1u) * scale_x;
            const uint32_t sx0 = std::min(src_w - 1u, static_cast<uint32_t>(std::floor(fx0)));
            const uint32_t sx1 = std::min(src_w, std::max(sx0 + 1u, static_cast<uint32_t>(std::ceil(fx1))));

            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float weight_sum = 0.0f;

            for (uint32_t sy = sy0; sy < sy1; ++sy) {
                float wy = std::min(fy1, static_cast<float>(sy + 1u)) -
                           std::max(fy0, static_cast<float>(sy));
                wy = std::max(wy, 0.0f);
                const size_t row_off = static_cast<size_t>(sy) * static_cast<size_t>(src_w) * 4u;

                for (uint32_t sx = sx0; sx < sx1; ++sx) {
                    float wx = std::min(fx1, static_cast<float>(sx + 1u)) -
                               std::max(fx0, static_cast<float>(sx));
                    wx = std::max(wx, 0.0f);
                    const float w = wx * wy;
                    if (w <= 0.0f) continue;

                    const uint8_t* px = src + row_off + static_cast<size_t>(sx) * 4u;
                    if (is_normal_map) {
                        acc[0] += w * ((static_cast<float>(px[0]) / 255.0f) * 2.0f - 1.0f);
                        acc[1] += w * ((static_cast<float>(px[1]) / 255.0f) * 2.0f - 1.0f);
                        acc[2] += w * ((static_cast<float>(px[2]) / 255.0f) * 2.0f - 1.0f);
                        acc[3] += w * (static_cast<float>(px[3]) / 255.0f);
                    } else if (is_srgb) {
                        acc[0] += w * lut[px[0]];
                        acc[1] += w * lut[px[1]];
                        acc[2] += w * lut[px[2]];
                        acc[3] += w * (static_cast<float>(px[3]) / 255.0f);
                    } else {
                        acc[0] += w * (static_cast<float>(px[0]) / 255.0f);
                        acc[1] += w * (static_cast<float>(px[1]) / 255.0f);
                        acc[2] += w * (static_cast<float>(px[2]) / 255.0f);
                        acc[3] += w * (static_cast<float>(px[3]) / 255.0f);
                    }
                    weight_sum += w;
                }
            }

            const float inv_w = weight_sum > 1e-8f ? (1.0f / weight_sum) : 0.0f;
            uint8_t* out_px = dst.data() +
                              (static_cast<size_t>(dy) * static_cast<size_t>(dst_w) + dx) * 4u;
            if (is_normal_map) {
                Vec3f n{acc[0] * inv_w, acc[1] * inv_w, acc[2] * inv_w};
                float len = n.Length();
                if (len > 1e-6f) {
                    n = n / len;
                } else {
                    n = {0.0f, 0.0f, 1.0f};
                }
                out_px[0] = FloatToUnormByte(n.x * 0.5f + 0.5f);
                out_px[1] = FloatToUnormByte(n.y * 0.5f + 0.5f);
                out_px[2] = FloatToUnormByte(n.z * 0.5f + 0.5f);
                out_px[3] = FloatToUnormByte(acc[3] * inv_w);
            } else if (is_srgb) {
                out_px[0] = LinearToSrgbByte(acc[0] * inv_w);
                out_px[1] = LinearToSrgbByte(acc[1] * inv_w);
                out_px[2] = LinearToSrgbByte(acc[2] * inv_w);
                out_px[3] = FloatToUnormByte(acc[3] * inv_w);
            } else {
                out_px[0] = FloatToUnormByte(acc[0] * inv_w);
                out_px[1] = FloatToUnormByte(acc[1] * inv_w);
                out_px[2] = FloatToUnormByte(acc[2] * inv_w);
                out_px[3] = FloatToUnormByte(acc[3] * inv_w);
            }
        }
    }
    return dst;
}

std::vector<float> BoxDownsampleRgba32f(const float* src,
                                        uint32_t src_w,
                                        uint32_t src_h,
                                        uint32_t dst_w,
                                        uint32_t dst_h) {
    std::vector<float> dst(static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) * 4u, 0.0f);
    const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
    const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);

    for (uint32_t dy = 0; dy < dst_h; ++dy) {
        const float fy0 = static_cast<float>(dy) * scale_y;
        const float fy1 = static_cast<float>(dy + 1u) * scale_y;
        const uint32_t sy0 = std::min(src_h - 1u, static_cast<uint32_t>(std::floor(fy0)));
        const uint32_t sy1 = std::min(src_h, std::max(sy0 + 1u, static_cast<uint32_t>(std::ceil(fy1))));

        for (uint32_t dx = 0; dx < dst_w; ++dx) {
            const float fx0 = static_cast<float>(dx) * scale_x;
            const float fx1 = static_cast<float>(dx + 1u) * scale_x;
            const uint32_t sx0 = std::min(src_w - 1u, static_cast<uint32_t>(std::floor(fx0)));
            const uint32_t sx1 = std::min(src_w, std::max(sx0 + 1u, static_cast<uint32_t>(std::ceil(fx1))));

            double acc[4] = {0.0, 0.0, 0.0, 0.0};
            double weight_sum = 0.0;

            for (uint32_t sy = sy0; sy < sy1; ++sy) {
                const double wy = std::max(0.0, std::min<double>(fy1, sy + 1u) - std::max<double>(fy0, sy));
                const size_t row_off = static_cast<size_t>(sy) * static_cast<size_t>(src_w) * 4u;
                for (uint32_t sx = sx0; sx < sx1; ++sx) {
                    const double wx = std::max(0.0, std::min<double>(fx1, sx + 1u) - std::max<double>(fx0, sx));
                    const double w = wx * wy;
                    if (w <= 0.0) continue;

                    const float* px = src + row_off + static_cast<size_t>(sx) * 4u;
                    acc[0] += w * static_cast<double>(px[0]);
                    acc[1] += w * static_cast<double>(px[1]);
                    acc[2] += w * static_cast<double>(px[2]);
                    acc[3] += w * static_cast<double>(px[3]);
                    weight_sum += w;
                }
            }

            const double inv_w = weight_sum > 1e-12 ? (1.0 / weight_sum) : 0.0;
            float* out_px = dst.data() +
                            (static_cast<size_t>(dy) * static_cast<size_t>(dst_w) + dx) * 4u;
            out_px[0] = static_cast<float>(acc[0] * inv_w);
            out_px[1] = static_cast<float>(acc[1] * inv_w);
            out_px[2] = static_cast<float>(acc[2] * inv_w);
            out_px[3] = static_cast<float>(acc[3] * inv_w);
        }
    }
    return dst;
}

std::string ToLowerAscii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

std::optional<fs::path> FindTextureByStem(const fs::path& dir, const std::string& target_stem_lower) {
    static const std::array<const char*, 5> kExts = {".png", ".jpg", ".jpeg", ".tga", ".bmp"};
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return std::nullopt;

    // Prefer exact stem matches in a deterministic order.
    std::vector<fs::path> matches;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const fs::path p = entry.path();
        if (ToLowerAscii(p.stem().string()) != target_stem_lower) continue;
        const std::string ext = ToLowerAscii(p.extension().string());
        for (const char* allowed : kExts) {
            if (ext == allowed) {
                matches.push_back(p);
                break;
            }
        }
    }
    if (matches.empty()) return std::nullopt;
    std::sort(matches.begin(), matches.end());
    return matches.front();
}

uint64_t ComputeBc4x4Block16ByteSize(uint32_t width, uint32_t height, uint32_t mip_count) {
    if (width == 0 || height == 0 || mip_count == 0) return 0;
    const uint32_t max_mips = ComputeMipLevelCount(width, height);
    const uint32_t count = std::min(mip_count, max_mips);
    uint64_t total = 0;
    uint32_t w = width;
    uint32_t h = height;
    for (uint32_t m = 0; m < count; ++m) {
        const uint64_t bx = (static_cast<uint64_t>(w) + 3ull) / 4ull;
        const uint64_t by = (static_cast<uint64_t>(h) + 3ull) / 4ull;
        total += bx * by * 16ull;
        w = std::max(1u, w >> 1u);
        h = std::max(1u, h >> 1u);
    }
    return total;
}

}  // namespace

// ---------------------------------------------------------------------------
// TextureImage
// ---------------------------------------------------------------------------

void TextureImage::GenerateMipmaps(bool is_normal_map) {
    mipmaps.clear();
    if (!IsValid()) return;

    const uint32_t total_mips = ComputeMipLevelCount(width, height);
    mipmaps.reserve(total_mips);

    TextureMipLevel mip0;
    mip0.width = width;
    mip0.height = height;
    mip0.rgba8 = rgba8;
    mipmaps.push_back(std::move(mip0));

    uint32_t cur_w = width;
    uint32_t cur_h = height;
    while (cur_w > 1u || cur_h > 1u) {
        const uint32_t next_w = std::max(1u, cur_w >> 1u);
        const uint32_t next_h = std::max(1u, cur_h >> 1u);
        const TextureMipLevel& prev = mipmaps.back();

        TextureMipLevel next;
        next.width = next_w;
        next.height = next_h;
        next.rgba8 = BoxDownsampleRgba8(prev.rgba8.data(), prev.width, prev.height,
                                        next_w, next_h, is_srgb && !is_normal_map, is_normal_map);
        mipmaps.push_back(std::move(next));
        cur_w = next_w;
        cur_h = next_h;
    }
}

// ---------------------------------------------------------------------------
// HdrImage
// ---------------------------------------------------------------------------

Vec3f HdrImage::SampleEquirectangular(const Vec3f& dir_enu) const {
    if (!IsValid()) return {0.0f, 0.0f, 0.0f};
    Vec3f d = dir_enu.Normalized();
    if (d.LengthSq() < 1e-8f) d = {0.0f, 0.0f, 1.0f};

    // ENU (+X East, +Y North, +Z Up): azimuth around +Z, elevation from +Z zenith.
    const float phi = std::atan2(d.y, d.x);                       // [-pi, pi]
    const float theta = std::acos(std::clamp(d.z, -1.0f, 1.0f));  // [0, pi], 0 = zenith
    float u = phi / (2.0f * kPiF) + 0.5f;
    u = u - std::floor(u);
    const float v = std::clamp(theta / kPiF, 0.0f, 1.0f);

    const float fx = u * static_cast<float>(width) - 0.5f;
    const float fy = v * static_cast<float>(height) - 0.5f;
    const int x0 = static_cast<int>(std::floor(fx));
    const int y0 = static_cast<int>(std::floor(fy));
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);

    auto wrap_x = [&](int x) -> uint32_t {
        int m = x % static_cast<int>(width);
        if (m < 0) m += static_cast<int>(width);
        return static_cast<uint32_t>(m);
    };
    auto clamp_y = [&](int y) -> uint32_t {
        return static_cast<uint32_t>(std::clamp(y, 0, static_cast<int>(height) - 1));
    };

    auto fetch = [&](int x, int y) -> Vec3f {
        const size_t idx = (static_cast<size_t>(clamp_y(y)) * static_cast<size_t>(width) +
                            static_cast<size_t>(wrap_x(x))) * 4u;
        return {rgba32f[idx + 0], rgba32f[idx + 1], rgba32f[idx + 2]};
    };

    const Vec3f c00 = fetch(x0, y0);
    const Vec3f c10 = fetch(x0 + 1, y0);
    const Vec3f c01 = fetch(x0, y0 + 1);
    const Vec3f c11 = fetch(x0 + 1, y0 + 1);
    const Vec3f c0 = c00 * (1.0f - tx) + c10 * tx;
    const Vec3f c1 = c01 * (1.0f - tx) + c11 * tx;
    return c0 * (1.0f - ty) + c1 * ty;
}

// ---------------------------------------------------------------------------
// Block-Compressed Container Helpers (BC5 / BC7)
// ---------------------------------------------------------------------------

uint32_t ComputeMipLevelCount(uint32_t width, uint32_t height) {
    uint32_t max_dim = std::max(width, height);
    if (max_dim == 0) return 0;
    uint32_t levels = 1;
    while (max_dim > 1u) {
        max_dim >>= 1u;
        ++levels;
    }
    return levels;
}

uint64_t ComputeBc7ByteSize(uint32_t width, uint32_t height, uint32_t mip_count) {
    return ComputeBc4x4Block16ByteSize(width, height, mip_count);
}

uint64_t ComputeBc5ByteSize(uint32_t width, uint32_t height, uint32_t mip_count) {
    return ComputeBc4x4Block16ByteSize(width, height, mip_count);
}

TextureBlockHeader TextureBlockHeader::Make(TextureBlockFormat format,
                                            uint32_t width,
                                            uint32_t height,
                                            uint32_t mip_count) {
    TextureBlockHeader hdr;
    hdr.format = format;
    hdr.width = width;
    hdr.height = height;
    hdr.mip_count = std::min(std::max(1u, mip_count), std::max(1u, ComputeMipLevelCount(width, height)));
    hdr.is_srgb = (format == TextureBlockFormat::kRgba8Srgb ||
                   format == TextureBlockFormat::kBc7Srgb) ? 1u : 0u;

    switch (format) {
        case TextureBlockFormat::kBc7Unorm:
        case TextureBlockFormat::kBc7Srgb:
            hdr.payload_bytes = ComputeBc7ByteSize(width, height, hdr.mip_count);
            break;
        case TextureBlockFormat::kBc5Unorm:
            hdr.payload_bytes = ComputeBc5ByteSize(width, height, hdr.mip_count);
            break;
        case TextureBlockFormat::kRgba8Unorm:
        case TextureBlockFormat::kRgba8Srgb: {
            uint64_t total = 0;
            uint32_t w = width;
            uint32_t h = height;
            for (uint32_t m = 0; m < hdr.mip_count; ++m) {
                total += static_cast<uint64_t>(w) * static_cast<uint64_t>(h) * 4ull;
                w = std::max(1u, w >> 1u);
                h = std::max(1u, h >> 1u);
            }
            hdr.payload_bytes = total;
            break;
        }
    }
    return hdr;
}

// ---------------------------------------------------------------------------
// LDR & HDR Texture Loaders (stb_image)
// ---------------------------------------------------------------------------

std::optional<TextureImage> LoadLdrTexture(const std::string& path,
                                           bool is_srgb,
                                           uint32_t desired_max_dim,
                                           std::string* error_out) {
    if (path.empty()) {
        if (error_out) *error_out = "Texture path is empty";
        return std::nullopt;
    }

    int w = 0, h = 0, src_channels = 0;
    stbi_uc* pixels = stbi_load(path.c_str(), &w, &h, &src_channels, STBI_rgb_alpha);
    if (!pixels || w <= 0 || h <= 0) {
        const char* reason = stbi_failure_reason();
        if (error_out) {
            *error_out = "Failed to load LDR texture '" + path + "': " +
                         (reason ? std::string(reason) : std::string("unknown stb_image error"));
        }
        if (pixels) stbi_image_free(pixels);
        return std::nullopt;
    }

    TextureImage img;
    img.width = static_cast<uint32_t>(w);
    img.height = static_cast<uint32_t>(h);
    img.channels = 4;
    img.is_srgb = is_srgb;
    img.source_path = path;

    const uint32_t max_dim = std::max(img.width, img.height);
    if (desired_max_dim > 0u && max_dim > desired_max_dim) {
        uint32_t dst_w = img.width;
        uint32_t dst_h = img.height;
        if (img.width >= img.height) {
            dst_w = desired_max_dim;
            dst_h = std::max(1u, static_cast<uint32_t>(std::lround(
                static_cast<double>(img.height) * static_cast<double>(desired_max_dim) /
                static_cast<double>(img.width))));
        } else {
            dst_h = desired_max_dim;
            dst_w = std::max(1u, static_cast<uint32_t>(std::lround(
                static_cast<double>(img.width) * static_cast<double>(desired_max_dim) /
                static_cast<double>(img.height))));
        }
        img.rgba8 = BoxDownsampleRgba8(pixels, img.width, img.height, dst_w, dst_h, is_srgb, false);
        img.width = dst_w;
        img.height = dst_h;
    } else {
        const size_t byte_count = static_cast<size_t>(img.width) * static_cast<size_t>(img.height) * 4u;
        img.rgba8.assign(pixels, pixels + byte_count);
    }

    stbi_image_free(pixels);
    return img;
}

std::optional<HdrImage> LoadHdrTexture(const std::string& path,
                                       uint32_t desired_max_width,
                                       std::string* error_out) {
    if (path.empty()) {
        if (error_out) *error_out = "HDR texture path is empty";
        return std::nullopt;
    }

    int w = 0, h = 0, src_channels = 0;
    float* pixels = stbi_loadf(path.c_str(), &w, &h, &src_channels, STBI_rgb_alpha);
    if (!pixels || w <= 0 || h <= 0) {
        const char* reason = stbi_failure_reason();
        if (error_out) {
            *error_out = "Failed to load HDR texture '" + path + "': " +
                         (reason ? std::string(reason) : std::string("unknown stb_image error"));
        }
        if (pixels) stbi_image_free(pixels);
        return std::nullopt;
    }

    const uint32_t src_w = static_cast<uint32_t>(w);
    const uint32_t src_h = static_cast<uint32_t>(h);
    const size_t src_px_count = static_cast<size_t>(src_w) * static_cast<size_t>(src_h);

    // Sanitize any non-finite or negative values before downsampling/statistics.
    for (size_t i = 0; i < src_px_count; ++i) {
        float* px = pixels + i * 4u;
        for (int c = 0; c < 3; ++c) {
            if (!std::isfinite(px[c]) || px[c] < 0.0f) px[c] = 0.0f;
        }
        px[3] = 1.0f;
    }

    HdrImage img;
    img.source_path = path;
    img.channels = 4;

    if (desired_max_width > 0u && src_w > desired_max_width) {
        const uint32_t dst_w = desired_max_width;
        const uint32_t dst_h = std::max(1u, static_cast<uint32_t>(std::lround(
            static_cast<double>(src_h) * static_cast<double>(dst_w) / static_cast<double>(src_w))));
        img.rgba32f = BoxDownsampleRgba32f(pixels, src_w, src_h, dst_w, dst_h);
        img.width = dst_w;
        img.height = dst_h;
    } else {
        img.width = src_w;
        img.height = src_h;
        img.rgba32f.assign(pixels, pixels + src_px_count * 4u);
    }

    stbi_image_free(pixels);

    // Compute radiance statistics.
    const size_t px_count = static_cast<size_t>(img.width) * static_cast<size_t>(img.height);
    double sum_lum = 0.0;
    float peak_lum = 0.0f;
    float max_ch = 0.0f;
    for (size_t i = 0; i < px_count; ++i) {
        const float r = img.rgba32f[i * 4u + 0];
        const float g = img.rgba32f[i * 4u + 1];
        const float b = img.rgba32f[i * 4u + 2];
        const float lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        peak_lum = std::max(peak_lum, lum);
        max_ch = std::max(max_ch, std::max(r, std::max(g, b)));
        sum_lum += static_cast<double>(lum);
    }
    img.peak_luminance = peak_lum;
    img.max_channel_radiance = max_ch;
    img.mean_luminance = px_count > 0 ? static_cast<float>(sum_lum / static_cast<double>(px_count)) : 0.0f;
    return img;
}

// ---------------------------------------------------------------------------
// PBR Material Revision Directory Scanner
// ---------------------------------------------------------------------------

std::optional<PbrTextureSet> LoadPbrTextureSet(const std::string& revision_dir,
                                               uint32_t desired_max_dim,
                                               bool generate_mipmaps,
                                               std::string* error_out) {
    std::error_code ec;
    fs::path dir(revision_dir);
    if (!fs::is_directory(dir, ec)) {
        if (error_out) *error_out = "PBR texture revision directory not found: " + revision_dir;
        return std::nullopt;
    }

    PbrTextureSet set;
    set.revision_dir = dir.string();
    set.asset_id = dir.parent_path().filename().string();
    if (set.asset_id.empty()) {
        set.asset_id = dir.filename().string();
    }

    // Parse optional asset.json for physical coverage & canonical asset_id.
    const fs::path meta_path = dir / "asset.json";
    if (fs::is_regular_file(meta_path, ec)) {
        try {
            std::ifstream ifs(meta_path);
            nlohmann::json j;
            ifs >> j;
            if (j.contains("identity") && j["identity"].contains("asset_id") &&
                j["identity"]["asset_id"].is_string()) {
                set.asset_id = j["identity"]["asset_id"].get<std::string>();
            }
            if (j.contains("scale_placement") && j["scale_placement"].contains("physical_coverage_m")) {
                const auto& cov = j["scale_placement"]["physical_coverage_m"];
                if (cov.is_array() && cov.size() >= 2) {
                    float cx = cov[0].get<float>();
                    float cy = cov[1].get<float>();
                    if (std::isfinite(cx) && cx > 0.0f && std::isfinite(cy) && cy > 0.0f) {
                        set.physical_coverage_m = {cx, cy};
                    }
                }
            }
        } catch (...) {
            // Optional metadata parse error is non-fatal; keep defaults.
        }
    }

    auto load_slot = [&](const std::string& stem_lower, bool is_srgb, bool is_normal,
                         std::optional<TextureImage>& slot) -> bool {
        auto found = FindTextureByStem(dir, stem_lower);
        if (!found) return true;  // Channel optional
        std::string err;
        auto tex = LoadLdrTexture(found->string(), is_srgb, desired_max_dim, &err);
        if (!tex) {
            if (error_out) *error_out = err;
            return false;
        }
        if (generate_mipmaps) {
            tex->GenerateMipmaps(is_normal);
        }
        slot = std::move(tex);
        return true;
    };

    if (!load_slot("basecolor", true, false, set.base_color)) return std::nullopt;
    if (!load_slot("normal", false, true, set.normal)) return std::nullopt;
    if (!load_slot("roughness", false, false, set.roughness)) return std::nullopt;
    if (!load_slot("ao", false, false, set.ao)) return std::nullopt;
    if (!load_slot("arm", false, false, set.arm)) return std::nullopt;

    if (!set.HasBaseColor() && !set.HasNormal() && !set.HasRoughness() &&
        !set.HasAo() && !set.HasArm()) {
        if (error_out) {
            *error_out = "No PBR textures (BaseColor/Normal/Roughness/AO/ARM) found in: " + revision_dir;
        }
        return std::nullopt;
    }

    return set;
}

}  // namespace gs
