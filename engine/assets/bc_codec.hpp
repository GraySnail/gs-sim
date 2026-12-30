#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace gs {

// Standard GPU block-compressed formats supported by the pure-CPU GS-Sim codec
// and Vulkan 1.3 (VK_FORMAT_BC7_SRGB_BLOCK / VK_FORMAT_BC7_UNORM_BLOCK / VK_FORMAT_BC5_UNORM_BLOCK).
enum class BcFormat : uint32_t {
    kBC7_SRGB = 0,
    kBC7_UNORM = 1,
    kBC5_UNORM = 2,
};

// Mip level entry stored in the .gstex container table.
struct GsTexMipEntry {
    uint64_t offset = 0;   // Byte offset into GsTexImage::payload
    uint64_t size = 0;     // Byte size of this mip level (multiple of 16)
    uint32_t mip_w = 0;    // Width in texels (>= 1)
    uint32_t mip_h = 0;    // Height in texels (>= 1)
};

// Fixed binary header for the .gstex block-compressed texture container.
// The SHA-256 hex digest covers the canonical header prefix (magic, version, format,
// width, height, mip_levels, payload_bytes), the entire mip table, and the entire
// BC5/BC7 block payload so any single-byte tamper anywhere in the file is rejected.
struct GsTexHeader {
    static constexpr char kMagic[4] = {'G', 'S', 'T', 'X'};
    static constexpr uint32_t kVersion = 1u;

    char magic[4] = {'G', 'S', 'T', 'X'};
    uint32_t version = kVersion;
    BcFormat format = BcFormat::kBC7_SRGB;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mip_levels = 0;
    uint64_t payload_bytes = 0;
    std::array<char, 64> sha256_hex{};
};

// In-memory representation of a BC5/BC7 block-compressed texture with full mipmap chain.
struct GsTexImage {
    GsTexHeader header{};
    std::vector<GsTexMipEntry> mips;
    std::vector<uint8_t> payload;

    bool IsValid() const;
    uint64_t UncompressedRgba8Bytes() const;
    double CompressionRatio() const;
    std::string Sha256Hex() const;
};

// Human-readable format helpers.
const char* BcFormatToString(BcFormat fmt);
bool ParseBcFormat(const std::string& name, BcFormat& out_fmt);

// Mipmap sizing helpers (all BC5/BC7 formats use 16 bytes per 4x4 block).
uint32_t ComputeBcMipLevels(uint32_t width, uint32_t height);
uint64_t ComputeBcMipSizeBytes(uint32_t mip_width, uint32_t mip_height);

// ---------------------------------------------------------------------------
// Standard-Compliant 16-byte 4x4 Block Codecs (Khronos DFS 1.3 / DirectX BCn)
// ---------------------------------------------------------------------------

// BC5_UNORM: two 8-byte BC4_UNORM blocks (R channel then G channel).
// Input/output rg_block layout: 16 texels in row-major 4x4 order (2 bytes/texel: R, G).
void EncodeBlockBC5(const uint8_t rg_block[16 * 2], uint8_t out_block[16]);
void DecodeBlockBC5(const uint8_t in_block[16], uint8_t out_rg_block[16 * 2]);

// Convenience BC5 decoder outputting RGBA8 with reconstructed tangent-space Z in B and 255 in A.
void DecodeBlockBC5ToRgba(const uint8_t in_block[16], uint8_t out_rgba_block[16 * 4]);

// Multi-mode BC7 encoder (selects lowest-SSE standard mode among Mode 6 for smooth/alpha blocks,
// Mode 1 & Mode 3 2-subset RGB partitions for opaque bimodal high-contrast edges, and Mode 5 / Mode 7
// for alpha-varying edges) and full Khronos/BPTC Modes 0..7 decoder.
// Compatible with Vulkan VK_FORMAT_BC7_SRGB_BLOCK and VK_FORMAT_BC7_UNORM_BLOCK.
// Input/output rgba_block layout: 16 texels in row-major 4x4 order (4 bytes/texel: R, G, B, A).
void EncodeBlockBC7(const uint8_t rgba_block[16 * 4], uint8_t out_block[16]);
void EncodeBlockBC7Mode6(const uint8_t rgba_block[16 * 4], uint8_t out_block[16]);
void DecodeBlockBC7(const uint8_t in_block[16], uint8_t out_rgba_block[16 * 4]);

// Returns the BC7 mode index [0..7] encoded in the block header, or -1 if reserved/invalid.
int GetBc7BlockMode(const uint8_t in_block[16]);

// ---------------------------------------------------------------------------
// Full Image Mipmap Encoding, Decoding, .gstex Persistence & Quality Metrics
// ---------------------------------------------------------------------------

// Encodes tightly-packed RGBA8 pixels (w * h * 4 bytes) into a BC5/BC7 GsTexImage,
// optionally generating a full mipmap chain down to 1x1 (sRGB-linear box filter for
// BC7_SRGB, tangent-normal renormalizing filter for BC5_UNORM, linear filter for BC7_UNORM).
bool EncodeRgbaToGsTex(const uint8_t* rgba,
                       uint32_t w,
                       uint32_t h,
                       BcFormat fmt,
                       GsTexImage& out,
                       bool generate_mips = true);

// Decodes a single mip level of a GsTexImage back to tightly-packed RGBA8 pixels
// (for BC5_UNORM, R & G are exact decoded channels, B is reconstructed normal Z, A = 255).
bool DecodeGsTexMipToRgba(const GsTexImage& img,
                          uint32_t mip_level,
                          std::vector<uint8_t>& out_rgba);

// Persists / loads a tamper-evident .gstex binary container with SHA-256 verification.
bool SaveGsTex(const std::string& path,
               const GsTexImage& img,
               std::string* err = nullptr);

bool LoadGsTex(const std::string& path,
               GsTexImage& out,
               std::string* err = nullptr);

// Peak Signal-to-Noise Ratio (dB) between two RGBA8 images of dimensions (w, h).
// When rg_only is true, evaluates MSE over R and G channels only (e.g. BC5 normal maps).
// Returns 100.0 dB (capped) when MSE == 0 (bit-exact match).
double ComputePsnrDb(const uint8_t* orig_rgba,
                     const uint8_t* decoded_rgba,
                     uint32_t w,
                     uint32_t h,
                     bool rg_only = false);

}  // namespace gs
