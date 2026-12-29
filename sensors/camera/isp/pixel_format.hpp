#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "engine/core/math/math_types.hpp"
#include "engine/core/types/common_types.hpp"

namespace gs {

enum class ColorMatrix : uint8_t {
    kBT709 = 0,
    kBT601 = 1,
};

enum class ColorRange : uint8_t {
    kFull = 0,
    kLimited = 1,
};

const char* PixelFormatToString(PixelFormat format);
std::optional<PixelFormat> ParsePixelFormat(const std::string& name);
bool IsSupportedPixelFormat(PixelFormat format);
uint32_t PixelFormatPlaneCount(PixelFormat format);

struct PixelLayoutDescriptor {
    PixelFormat format = PixelFormat::kRGB24;
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint64_t> plane_offsets;
    std::vector<uint32_t> row_strides;
    std::vector<uint64_t> plane_sizes;
    uint64_t total_bytes = 0;
    ColorMatrix color_matrix = ColorMatrix::kBT709;
    ColorRange color_range = ColorRange::kFull;
};

struct PixelLayoutValidationResult {
    bool valid = false;
    SimErrorCode error_code = SimErrorCode::kOk;
    std::string error;
};

// Strictly validates RGB24 / RGBA32 / NV12 / YUV420 memory layout:
// - Supported format check
// - Positive dimensions and even width & height for 4:2:0 (NV12, YUV420)
// - Exact plane count, row stride >= min row bytes, bounds within buffer_bytes,
//   and pairwise non-overlapping plane intervals.
PixelLayoutValidationResult ValidatePixelLayout(PixelFormat format,
                                                uint32_t width,
                                                uint32_t height,
                                                const std::vector<uint64_t>& plane_offsets,
                                                const std::vector<uint32_t>& row_strides,
                                                uint64_t buffer_bytes);

PixelLayoutValidationResult ValidatePixelLayout(const PixelLayoutDescriptor& layout);

// Constructs a packed (or stride-aligned) layout descriptor. Returns nullopt if invalid (e.g. odd 4:2:0 dims).
std::optional<PixelLayoutDescriptor> MakePackedPixelLayout(
    PixelFormat format,
    uint32_t width,
    uint32_t height,
    uint32_t stride_alignment = 1,
    ColorMatrix color_matrix = ColorMatrix::kBT709,
    ColorRange color_range = ColorRange::kFull,
    std::string* error_out = nullptr);

struct IspParams {
    float exposure_ev = 0.0f;
    Vec3f white_balance_gains{1.0f, 1.0f, 1.0f};
    bool enable_tonemap = true;
    bool enable_gamma = true;
    float noise_stddev = 0.0f;  // Linear domain sensor noise (realistic mode).
    ColorMatrix color_matrix = ColorMatrix::kBT709;
    ColorRange color_range = ColorRange::kFull;
};

// Converts linear HDR float RGBA buffer (width * height) directly into RGB24 / RGBA32 / NV12 / YUV420.
// RGBA32 always sets A = 255 for standard camera images.
bool ConvertHdrRgbaToPixelBuffer(const std::vector<Vec4f>& hdr_rgba,
                                 uint32_t width,
                                 uint32_t height,
                                 const PixelLayoutDescriptor& layout,
                                 const IspParams& isp,
                                 std::vector<uint8_t>& out_buffer,
                                 DeterministicRng* rng = nullptr,
                                 std::string* error_out = nullptr);

// Deterministic test-pattern payload generator for sensor_backend: mock.
bool GenerateMockCameraPayload(const PixelLayoutDescriptor& layout,
                               uint64_t frame_seq,
                               uint64_t seed,
                               std::vector<uint8_t>& out_buffer,
                               std::string* error_out = nullptr);

// Reference camera suite load specifications (sensor-system.md).
enum class CameraSuitePreset : uint8_t {
    kConfigA_3Persp4Fish = 0,  // 3x 1920x1080 + 4x 1280x1080 = 11,750,400 px
    kConfigB_7Persp0Fish = 1,  // 7x 1920x1080 + 0x 1280x1080 = 14,515,200 px
    kConfigC_7Persp4Fish = 2,  // 7x 1920x1080 + 4x 1280x1080 = 20,044,800 px
};

struct CameraSuiteSpec {
    CameraSuitePreset preset = CameraSuitePreset::kConfigA_3Persp4Fish;
    std::string name;
    uint32_t perspective_count = 0;
    uint32_t perspective_width = 1920;
    uint32_t perspective_height = 1080;
    uint32_t fisheye_count = 0;
    uint32_t fisheye_width = 1280;
    uint32_t fisheye_height = 1080;

    uint64_t TotalPixelsPerSample() const;
    double MegapixelsPerSecond(double hz) const;
    uint64_t PackedBytesPerSample(PixelFormat format) const;
};

CameraSuiteSpec GetCameraSuiteSpec(CameraSuitePreset preset);

}  // namespace gs
