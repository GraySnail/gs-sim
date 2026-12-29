#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "engine/core/math/math_types.hpp"

namespace gs {

// Single RGBA8 mipmap level for an LDR texture.
struct TextureMipLevel {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgba8;  // Tightly packed RGBA8 (width * height * 4 bytes)

    bool IsValid() const {
        return width > 0 && height > 0 &&
               rgba8.size() == static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
    }
};

// CPU-resident RGBA8 LDR texture (sRGB albedo or linear normal/roughness/AO/ARM) with mipmaps.
struct TextureImage {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t channels = 4;
    bool is_srgb = true;
    std::string source_path;
    std::vector<uint8_t> rgba8;          // Level 0 tightly packed RGBA8
    std::vector<TextureMipLevel> mipmaps;  // Full mip chain [0..N-1], mip 0 == level 0

    bool IsValid() const {
        return width > 0 && height > 0 && channels == 4 &&
               rgba8.size() == static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
    }

    uint32_t MipCount() const {
        return mipmaps.empty() ? (IsValid() ? 1u : 0u)
                               : static_cast<uint32_t>(mipmaps.size());
    }

    // Generate full 2x2 box-filtered mipmap chain down to 1x1.
    // Performs sRGB<->linear filtering when is_srgb && !is_normal_map,
    // and tangent-space normal renormalization when is_normal_map is true.
    void GenerateMipmaps(bool is_normal_map = false);
};

// CPU-resident RGBA32F linear HDR equirectangular environment image (.hdr).
struct HdrImage {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t channels = 4;
    std::string source_path;
    std::vector<float> rgba32f;  // Tightly packed RGBA32F (width * height * 4 floats)
    float peak_luminance = 0.0f;
    float max_channel_radiance = 0.0f;
    float mean_luminance = 0.0f;

    bool IsValid() const {
        return width > 0 && height > 0 && channels == 4 &&
               rgba32f.size() == static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
    }

    // Sample equirectangular HDR environment given an ENU world direction (+X East, +Y North, +Z Up).
    Vec3f SampleEquirectangular(const Vec3f& dir_enu) const;
};

// Offline / runtime block-compressed container format identifiers (zero Vulkan dependency).
enum class TextureBlockFormat : uint32_t {
    kRgba8Unorm = 0,
    kRgba8Srgb = 1,
    kBc5Unorm = 2,  // Two-channel RG normal map (16 bytes per 4x4 block)
    kBc7Unorm = 3,  // High-quality linear RGBA (16 bytes per 4x4 block)
    kBc7Srgb = 4,   // High-quality sRGB albedo (16 bytes per 4x4 block)
};

// Lightweight offline texture container header for BC5/BC7 or raw RGBA8 payloads.
struct TextureBlockHeader {
    static constexpr uint32_t kMagic = 0x58545347u;  // "GSTX" little-endian
    static constexpr uint32_t kVersion = 1u;

    uint32_t magic = kMagic;
    uint32_t version = kVersion;
    TextureBlockFormat format = TextureBlockFormat::kBc7Srgb;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mip_count = 1;
    uint32_t is_srgb = 1;
    uint64_t payload_bytes = 0;

    bool IsValid() const {
        return magic == kMagic && version == kVersion && width > 0 && height > 0 &&
               mip_count >= 1 && payload_bytes > 0;
    }

    static TextureBlockHeader Make(TextureBlockFormat format,
                                   uint32_t width,
                                   uint32_t height,
                                   uint32_t mip_count = 1);
};

// Loaded PBR material texture revision bundle (scanned from an asset_library revision directory).
struct PbrTextureSet {
    std::string revision_dir;
    std::string asset_id;
    Vec2f physical_coverage_m{4.0f, 4.0f};  // World-meter tile size from asset.json (default 4 m)

    std::optional<TextureImage> base_color;  // BaseColor.* (sRGB)
    std::optional<TextureImage> normal;      // Normal.* (linear tangent-space OpenGL Y-up)
    std::optional<TextureImage> roughness;   // Roughness.* (linear)
    std::optional<TextureImage> ao;          // AO.* (linear)
    std::optional<TextureImage> arm;         // ARM.* (optional packed AO/Roughness/Metallic)

    bool HasBaseColor() const { return base_color.has_value() && base_color->IsValid(); }
    bool HasNormal() const { return normal.has_value() && normal->IsValid(); }
    bool HasRoughness() const { return roughness.has_value() && roughness->IsValid(); }
    bool HasAo() const { return ao.has_value() && ao->IsValid(); }
    bool HasArm() const { return arm.has_value() && arm->IsValid(); }
};

// Mip level count for a 2D image: floor(log2(max(width, height))) + 1.
uint32_t ComputeMipLevelCount(uint32_t width, uint32_t height);

// Compute total byte size for a BC7 (RGBA, 16 B / 4x4 block) texture across mip_count levels.
uint64_t ComputeBc7ByteSize(uint32_t width, uint32_t height, uint32_t mip_count = 1);

// Compute total byte size for a BC5 (RG normal, 16 B / 4x4 block) texture across mip_count levels.
uint64_t ComputeBc5ByteSize(uint32_t width, uint32_t height, uint32_t mip_count = 1);

// Load an LDR image (.jpg, .png, .tga, .bmp) into RGBA8, optionally box-filter downsampling
// so max(width, height) <= desired_max_dim (0 = keep full resolution).
std::optional<TextureImage> LoadLdrTexture(const std::string& path,
                                           bool is_srgb = true,
                                           uint32_t desired_max_dim = 0,
                                           std::string* error_out = nullptr);

// Load a Radiance .hdr equirectangular sky panorama into RGBA32F floats via stbi_loadf,
// optionally box-filter downsampling so width <= desired_max_width (0 = keep full resolution).
std::optional<HdrImage> LoadHdrTexture(const std::string& path,
                                       uint32_t desired_max_width = 0,
                                       std::string* error_out = nullptr);

// Scan an asset revision directory for PBR textures (BaseColor.*, Normal.*, Roughness.*, AO.*, ARM.*)
// and optional asset.json physical coverage metadata.
std::optional<PbrTextureSet> LoadPbrTextureSet(const std::string& revision_dir,
                                               uint32_t desired_max_dim = 0,
                                               bool generate_mipmaps = true,
                                               std::string* error_out = nullptr);

// Convenience class facade grouping all texture & HDRI loading utilities.
class TextureLoader {
public:
    static std::optional<TextureImage> LoadLdrTexture(const std::string& path,
                                                      bool is_srgb = true,
                                                      uint32_t desired_max_dim = 0,
                                                      std::string* error_out = nullptr) {
        return gs::LoadLdrTexture(path, is_srgb, desired_max_dim, error_out);
    }

    static std::optional<HdrImage> LoadHdrTexture(const std::string& path,
                                                  uint32_t desired_max_width = 0,
                                                  std::string* error_out = nullptr) {
        return gs::LoadHdrTexture(path, desired_max_width, error_out);
    }

    static std::optional<PbrTextureSet> LoadPbrTextureSet(const std::string& revision_dir,
                                                          uint32_t desired_max_dim = 0,
                                                          bool generate_mipmaps = true,
                                                          std::string* error_out = nullptr) {
        return gs::LoadPbrTextureSet(revision_dir, desired_max_dim, generate_mipmaps, error_out);
    }

    static uint32_t ComputeMipLevelCount(uint32_t width, uint32_t height) {
        return gs::ComputeMipLevelCount(width, height);
    }

    static uint64_t ComputeBc7ByteSize(uint32_t width, uint32_t height, uint32_t mip_count = 1) {
        return gs::ComputeBc7ByteSize(width, height, mip_count);
    }

    static uint64_t ComputeBc5ByteSize(uint32_t width, uint32_t height, uint32_t mip_count = 1) {
        return gs::ComputeBc5ByteSize(width, height, mip_count);
    }
};

}  // namespace gs
