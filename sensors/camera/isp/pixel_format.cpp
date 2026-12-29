#include "sensors/camera/isp/pixel_format.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace gs {

namespace {

inline uint32_t AlignUp(uint32_t value, uint32_t alignment) {
    if (alignment <= 1) return value;
    uint32_t rem = value % alignment;
    return rem == 0 ? value : (value + (alignment - rem));
}

inline uint8_t ClampU8(double v) {
    if (v <= 0.0) return 0;
    if (v >= 255.0) return 255;
    return static_cast<uint8_t>(std::lround(v));
}

inline float AcesFilmic(float x) {
    x = std::max(0.0f, x);
    constexpr float a = 2.51f;
    constexpr float b = 0.03f;
    constexpr float c = 2.43f;
    constexpr float d = 0.59f;
    constexpr float e = 0.14f;
    return std::clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
}

inline float LinearToSrgb(float x) {
    x = std::clamp(x, 0.0f, 1.0f);
    if (x <= 0.0031308f) return 12.92f * x;
    return 1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f;
}

inline void RgbToYuv(double r_norm, double g_norm, double b_norm,
                     ColorMatrix matrix, ColorRange range,
                     uint8_t& out_y, uint8_t& out_u, uint8_t& out_v) {
    double kr = (matrix == ColorMatrix::kBT709) ? 0.2126 : 0.299;
    double kb = (matrix == ColorMatrix::kBT709) ? 0.0722 : 0.114;
    double kg = 1.0 - kr - kb;

    double y = kr * r_norm + kg * g_norm + kb * b_norm;
    double cb = 0.5 * (b_norm - y) / (1.0 - kb);
    double cr = 0.5 * (r_norm - y) / (1.0 - kr);

    if (range == ColorRange::kFull) {
        out_y = ClampU8(y * 255.0);
        out_u = ClampU8(cb * 255.0 + 128.0);
        out_v = ClampU8(cr * 255.0 + 128.0);
    } else {
        out_y = static_cast<uint8_t>(std::clamp(std::lround(16.0 + y * 219.0), 16L, 235L));
        out_u = static_cast<uint8_t>(std::clamp(std::lround(128.0 + cb * 224.0), 16L, 240L));
        out_v = static_cast<uint8_t>(std::clamp(std::lround(128.0 + cr * 224.0), 16L, 240L));
    }
}

bool ExpectedPlaneDims(PixelFormat format, uint32_t width, uint32_t height,
                       std::vector<uint32_t>& min_row_bytes,
                       std::vector<uint32_t>& plane_heights,
                       std::string* error_out) {
    min_row_bytes.clear();
    plane_heights.clear();
    switch (format) {
        case PixelFormat::kRGB24:
            min_row_bytes = {width * 3u};
            plane_heights = {height};
            return true;
        case PixelFormat::kRGBA32:
            min_row_bytes = {width * 4u};
            plane_heights = {height};
            return true;
        case PixelFormat::kNV12:
            if ((width % 2u) != 0 || (height % 2u) != 0) {
                if (error_out) {
                    *error_out = "NV12 requires even width and height, got " +
                                 std::to_string(width) + "x" + std::to_string(height);
                }
                return false;
            }
            min_row_bytes = {width, width};
            plane_heights = {height, height / 2u};
            return true;
        case PixelFormat::kYUV420:
            if ((width % 2u) != 0 || (height % 2u) != 0) {
                if (error_out) {
                    *error_out = "YUV420 requires even width and height, got " +
                                 std::to_string(width) + "x" + std::to_string(height);
                }
                return false;
            }
            min_row_bytes = {width, width / 2u, width / 2u};
            plane_heights = {height, height / 2u, height / 2u};
            return true;
    }
    if (error_out) *error_out = "Unsupported pixel format";
    return false;
}

void EncodeRgb8ToLayout(const std::vector<uint8_t>& rgb8,
                        uint32_t width,
                        uint32_t height,
                        const PixelLayoutDescriptor& layout,
                        ColorMatrix matrix,
                        ColorRange range,
                        std::vector<uint8_t>& out_buffer) {
    out_buffer.assign(static_cast<size_t>(layout.total_bytes), 0u);

    if (layout.format == PixelFormat::kRGB24) {
        uint64_t base = layout.plane_offsets[0];
        uint32_t stride = layout.row_strides[0];
        for (uint32_t y = 0; y < height; ++y) {
            uint8_t* dst = out_buffer.data() + base + static_cast<uint64_t>(y) * stride;
            const uint8_t* src = rgb8.data() + static_cast<size_t>(y) * width * 3u;
            std::copy(src, src + static_cast<size_t>(width) * 3u, dst);
        }
        return;
    }

    if (layout.format == PixelFormat::kRGBA32) {
        uint64_t base = layout.plane_offsets[0];
        uint32_t stride = layout.row_strides[0];
        for (uint32_t y = 0; y < height; ++y) {
            uint8_t* dst = out_buffer.data() + base + static_cast<uint64_t>(y) * stride;
            const uint8_t* src = rgb8.data() + static_cast<size_t>(y) * width * 3u;
            for (uint32_t x = 0; x < width; ++x) {
                dst[x * 4u + 0u] = src[x * 3u + 0u];
                dst[x * 4u + 1u] = src[x * 3u + 1u];
                dst[x * 4u + 2u] = src[x * 3u + 2u];
                dst[x * 4u + 3u] = 255u;  // Spec: ordinary camera RGBA32 fixes A = 255.
            }
        }
        return;
    }

    // 4:2:0 Y plane (shared by NV12 and YUV420).
    uint64_t y_base = layout.plane_offsets[0];
    uint32_t y_stride = layout.row_strides[0];
    for (uint32_t y = 0; y < height; ++y) {
        uint8_t* dst_y = out_buffer.data() + y_base + static_cast<uint64_t>(y) * y_stride;
        const uint8_t* src = rgb8.data() + static_cast<size_t>(y) * width * 3u;
        for (uint32_t x = 0; x < width; ++x) {
            uint8_t yv = 0, uv = 0, vv = 0;
            RgbToYuv(src[x * 3u + 0u] / 255.0,
                     src[x * 3u + 1u] / 255.0,
                     src[x * 3u + 2u] / 255.0,
                     matrix, range, yv, uv, vv);
            dst_y[x] = yv;
        }
    }

    // 4:2:0 chroma subsampling (2x2 box average).
    uint32_t half_w = width / 2u;
    uint32_t half_h = height / 2u;

    if (layout.format == PixelFormat::kNV12) {
        uint64_t uv_base = layout.plane_offsets[1];
        uint32_t uv_stride = layout.row_strides[1];
        for (uint32_t cy = 0; cy < half_h; ++cy) {
            uint8_t* dst_uv = out_buffer.data() + uv_base + static_cast<uint64_t>(cy) * uv_stride;
            for (uint32_t cx = 0; cx < half_w; ++cx) {
                double r_sum = 0.0, g_sum = 0.0, b_sum = 0.0;
                for (uint32_t dy = 0; dy < 2u; ++dy) {
                    const uint8_t* row = rgb8.data() + static_cast<size_t>(cy * 2u + dy) * width * 3u;
                    for (uint32_t dx = 0; dx < 2u; ++dx) {
                        size_t idx = static_cast<size_t>(cx * 2u + dx) * 3u;
                        r_sum += row[idx + 0u];
                        g_sum += row[idx + 1u];
                        b_sum += row[idx + 2u];
                    }
                }
                uint8_t yv = 0, u_val = 0, v_val = 0;
                RgbToYuv(r_sum / (4.0 * 255.0),
                         g_sum / (4.0 * 255.0),
                         b_sum / (4.0 * 255.0),
                         matrix, range, yv, u_val, v_val);
                dst_uv[cx * 2u + 0u] = u_val;  // Cb
                dst_uv[cx * 2u + 1u] = v_val;  // Cr
            }
        }
        return;
    }

    // YUV420: three planes (Y, U, V).
    uint64_t u_base = layout.plane_offsets[1];
    uint32_t u_stride = layout.row_strides[1];
    uint64_t v_base = layout.plane_offsets[2];
    uint32_t v_stride = layout.row_strides[2];
    for (uint32_t cy = 0; cy < half_h; ++cy) {
        uint8_t* dst_u = out_buffer.data() + u_base + static_cast<uint64_t>(cy) * u_stride;
        uint8_t* dst_v = out_buffer.data() + v_base + static_cast<uint64_t>(cy) * v_stride;
        for (uint32_t cx = 0; cx < half_w; ++cx) {
            double r_sum = 0.0, g_sum = 0.0, b_sum = 0.0;
            for (uint32_t dy = 0; dy < 2u; ++dy) {
                const uint8_t* row = rgb8.data() + static_cast<size_t>(cy * 2u + dy) * width * 3u;
                for (uint32_t dx = 0; dx < 2u; ++dx) {
                    size_t idx = static_cast<size_t>(cx * 2u + dx) * 3u;
                    r_sum += row[idx + 0u];
                    g_sum += row[idx + 1u];
                    b_sum += row[idx + 2u];
                }
            }
            uint8_t yv = 0, u_val = 0, v_val = 0;
            RgbToYuv(r_sum / (4.0 * 255.0),
                     g_sum / (4.0 * 255.0),
                     b_sum / (4.0 * 255.0),
                     matrix, range, yv, u_val, v_val);
            dst_u[cx] = u_val;  // Cb
            dst_v[cx] = v_val;  // Cr
        }
    }
}

}  // namespace

const char* PixelFormatToString(PixelFormat format) {
    switch (format) {
        case PixelFormat::kRGB24: return "RGB24";
        case PixelFormat::kRGBA32: return "RGBA32";
        case PixelFormat::kNV12: return "NV12";
        case PixelFormat::kYUV420: return "YUV420";
    }
    return "UNSUPPORTED";
}

std::optional<PixelFormat> ParsePixelFormat(const std::string& name) {
    if (name == "RGB24") return PixelFormat::kRGB24;
    if (name == "RGBA32") return PixelFormat::kRGBA32;
    if (name == "NV12") return PixelFormat::kNV12;
    if (name == "YUV420") return PixelFormat::kYUV420;
    return std::nullopt;
}

bool IsSupportedPixelFormat(PixelFormat format) {
    switch (format) {
        case PixelFormat::kRGB24:
        case PixelFormat::kRGBA32:
        case PixelFormat::kNV12:
        case PixelFormat::kYUV420:
            return true;
    }
    return false;
}

uint32_t PixelFormatPlaneCount(PixelFormat format) {
    switch (format) {
        case PixelFormat::kRGB24:
        case PixelFormat::kRGBA32:
            return 1;
        case PixelFormat::kNV12:
            return 2;
        case PixelFormat::kYUV420:
            return 3;
    }
    return 0;
}

PixelLayoutValidationResult ValidatePixelLayout(PixelFormat format,
                                                uint32_t width,
                                                uint32_t height,
                                                const std::vector<uint64_t>& plane_offsets,
                                                const std::vector<uint32_t>& row_strides,
                                                uint64_t buffer_bytes) {
    PixelLayoutValidationResult res;
    if (!IsSupportedPixelFormat(format)) {
        res.error_code = SimErrorCode::kInvalidPixelLayout;
        res.error = "Unsupported pixel format (only RGB24, RGBA32, NV12, YUV420 are supported)";
        return res;
    }
    if (width == 0 || height == 0) {
        res.error_code = SimErrorCode::kInvalidPixelLayout;
        res.error = "Image width and height must be positive";
        return res;
    }

    std::vector<uint32_t> min_row_bytes;
    std::vector<uint32_t> plane_heights;
    std::string dim_err;
    if (!ExpectedPlaneDims(format, width, height, min_row_bytes, plane_heights, &dim_err)) {
        res.error_code = SimErrorCode::kInvalidPixelLayout;
        res.error = dim_err;
        return res;
    }

    size_t expected_planes = min_row_bytes.size();
    if (plane_offsets.size() != expected_planes || row_strides.size() != expected_planes) {
        res.error_code = SimErrorCode::kInvalidPixelLayout;
        res.error = "Plane count mismatch for " + std::string(PixelFormatToString(format)) +
                    ": expected " + std::to_string(expected_planes);
        return res;
    }

    struct Interval {
        uint64_t start;
        uint64_t end;
    };
    std::vector<Interval> intervals;
    intervals.reserve(expected_planes);

    for (size_t i = 0; i < expected_planes; ++i) {
        if (row_strides[i] < min_row_bytes[i]) {
            res.error_code = SimErrorCode::kInvalidPixelLayout;
            res.error = "Plane " + std::to_string(i) + " row stride (" +
                        std::to_string(row_strides[i]) + ") < min row bytes (" +
                        std::to_string(min_row_bytes[i]) + ")";
            return res;
        }
        uint64_t plane_bytes = static_cast<uint64_t>(row_strides[i]) *
                               static_cast<uint64_t>(plane_heights[i]);
        if (plane_offsets[i] > buffer_bytes || plane_bytes > buffer_bytes - plane_offsets[i]) {
            res.error_code = SimErrorCode::kInvalidPixelLayout;
            res.error = "Plane " + std::to_string(i) + " exceeds buffer size (" +
                        std::to_string(buffer_bytes) + " bytes)";
            return res;
        }
        intervals.push_back({plane_offsets[i], plane_offsets[i] + plane_bytes});
    }

    // Verify pairwise non-overlapping memory intervals.
    for (size_t i = 0; i < intervals.size(); ++i) {
        for (size_t j = i + 1; j < intervals.size(); ++j) {
            if (intervals[i].start < intervals[j].end && intervals[j].start < intervals[i].end) {
                res.error_code = SimErrorCode::kInvalidPixelLayout;
                res.error = "Planes " + std::to_string(i) + " and " + std::to_string(j) +
                            " overlap in memory";
                return res;
            }
        }
    }

    res.valid = true;
    res.error_code = SimErrorCode::kOk;
    return res;
}

PixelLayoutValidationResult ValidatePixelLayout(const PixelLayoutDescriptor& layout) {
    return ValidatePixelLayout(layout.format, layout.width, layout.height,
                               layout.plane_offsets, layout.row_strides, layout.total_bytes);
}

std::optional<PixelLayoutDescriptor> MakePackedPixelLayout(PixelFormat format,
                                                           uint32_t width,
                                                           uint32_t height,
                                                           uint32_t stride_alignment,
                                                           ColorMatrix color_matrix,
                                                           ColorRange color_range,
                                                           std::string* error_out) {
    if (!IsSupportedPixelFormat(format) || width == 0 || height == 0) {
        if (error_out) *error_out = "Invalid format or zero image dimensions";
        return std::nullopt;
    }
    std::vector<uint32_t> min_row_bytes;
    std::vector<uint32_t> plane_heights;
    if (!ExpectedPlaneDims(format, width, height, min_row_bytes, plane_heights, error_out)) {
        return std::nullopt;
    }

    PixelLayoutDescriptor desc;
    desc.format = format;
    desc.width = width;
    desc.height = height;
    desc.color_matrix = color_matrix;
    desc.color_range = color_range;

    uint64_t offset = 0;
    for (size_t i = 0; i < min_row_bytes.size(); ++i) {
        uint32_t stride = AlignUp(min_row_bytes[i], stride_alignment);
        uint64_t psize = static_cast<uint64_t>(stride) * static_cast<uint64_t>(plane_heights[i]);
        desc.plane_offsets.push_back(offset);
        desc.row_strides.push_back(stride);
        desc.plane_sizes.push_back(psize);
        offset += psize;
    }
    desc.total_bytes = offset;
    return desc;
}

bool ConvertHdrRgbaToPixelBuffer(const std::vector<Vec4f>& hdr_rgba,
                                 uint32_t width,
                                 uint32_t height,
                                 const PixelLayoutDescriptor& layout,
                                 const IspParams& isp,
                                 std::vector<uint8_t>& out_buffer,
                                 DeterministicRng* rng,
                                 std::string* error_out) {
    if (width != layout.width || height != layout.height) {
        if (error_out) *error_out = "HDR input dimensions do not match PixelLayoutDescriptor";
        return false;
    }
    if (hdr_rgba.size() != static_cast<size_t>(width) * height) {
        if (error_out) *error_out = "HDR input pixel count does not match width * height";
        return false;
    }
    auto val = ValidatePixelLayout(layout);
    if (!val.valid) {
        if (error_out) *error_out = val.error;
        return false;
    }

    float exposure_scale = std::exp2(isp.exposure_ev);
    std::vector<uint8_t> rgb8(static_cast<size_t>(width) * height * 3u);

    for (size_t i = 0; i < hdr_rgba.size(); ++i) {
        float r = hdr_rgba[i].x * exposure_scale * isp.white_balance_gains.x;
        float g = hdr_rgba[i].y * exposure_scale * isp.white_balance_gains.y;
        float b = hdr_rgba[i].z * exposure_scale * isp.white_balance_gains.z;

        if (isp.noise_stddev > 0.0f && rng != nullptr) {
            r += static_cast<float>(rng->NextGaussian(0.0, isp.noise_stddev));
            g += static_cast<float>(rng->NextGaussian(0.0, isp.noise_stddev));
            b += static_cast<float>(rng->NextGaussian(0.0, isp.noise_stddev));
        }

        if (isp.enable_tonemap) {
            r = AcesFilmic(r);
            g = AcesFilmic(g);
            b = AcesFilmic(b);
        } else {
            r = std::clamp(r, 0.0f, 1.0f);
            g = std::clamp(g, 0.0f, 1.0f);
            b = std::clamp(b, 0.0f, 1.0f);
        }

        if (isp.enable_gamma) {
            r = LinearToSrgb(r);
            g = LinearToSrgb(g);
            b = LinearToSrgb(b);
        }

        rgb8[i * 3u + 0u] = ClampU8(static_cast<double>(r) * 255.0);
        rgb8[i * 3u + 1u] = ClampU8(static_cast<double>(g) * 255.0);
        rgb8[i * 3u + 2u] = ClampU8(static_cast<double>(b) * 255.0);
    }

    EncodeRgb8ToLayout(rgb8, width, height, layout, isp.color_matrix, isp.color_range, out_buffer);
    return true;
}

bool GenerateMockCameraPayload(const PixelLayoutDescriptor& layout,
                               uint64_t frame_seq,
                               uint64_t seed,
                               std::vector<uint8_t>& out_buffer,
                               std::string* error_out) {
    auto val = ValidatePixelLayout(layout);
    if (!val.valid) {
        if (error_out) *error_out = val.error;
        return false;
    }

    uint32_t w = layout.width;
    uint32_t h = layout.height;
    std::vector<uint8_t> rgb8(static_cast<size_t>(w) * h * 3u);

    // Deterministic SMPTE-style color bars (top half) + grayscale ramp (bottom half)
    // modulated by frame_seq and seed.
    uint32_t shift = static_cast<uint32_t>((frame_seq * 7ULL + seed) % std::max(1u, w));
    constexpr uint8_t kBars[8][3] = {
        {255, 255, 255}, {255, 255, 0}, {0, 255, 255}, {0, 255, 0},
        {255, 0, 255},   {255, 0, 0},   {0, 0, 255},   {0, 0, 0},
    };

    for (uint32_t y = 0; y < h; ++y) {
        uint8_t* row = rgb8.data() + static_cast<size_t>(y) * w * 3u;
        bool top_half = y < (h / 2u);
        for (uint32_t x = 0; x < w; ++x) {
            uint32_t sx = (x + shift) % w;
            if (top_half) {
                uint32_t bar = (sx * 8u) / w;
                if (bar > 7u) bar = 7u;
                row[x * 3u + 0u] = kBars[bar][0];
                row[x * 3u + 1u] = kBars[bar][1];
                row[x * 3u + 2u] = kBars[bar][2];
            } else {
                uint8_t gray = static_cast<uint8_t>((sx * 255u) / std::max(1u, w - 1u));
                row[x * 3u + 0u] = gray;
                row[x * 3u + 1u] = gray;
                row[x * 3u + 2u] = gray;
            }
        }
    }

    EncodeRgb8ToLayout(rgb8, w, h, layout, layout.color_matrix, layout.color_range, out_buffer);
    return true;
}

uint64_t CameraSuiteSpec::TotalPixelsPerSample() const {
    return static_cast<uint64_t>(perspective_count) * perspective_width * perspective_height +
           static_cast<uint64_t>(fisheye_count) * fisheye_width * fisheye_height;
}

double CameraSuiteSpec::MegapixelsPerSecond(double hz) const {
    return static_cast<double>(TotalPixelsPerSample()) * hz / 1e6;
}

uint64_t CameraSuiteSpec::PackedBytesPerSample(PixelFormat format) const {
    auto p_layout = MakePackedPixelLayout(format, perspective_width, perspective_height);
    auto f_layout = MakePackedPixelLayout(format, fisheye_width, fisheye_height);
    uint64_t p_bytes = p_layout ? p_layout->total_bytes : 0;
    uint64_t f_bytes = f_layout ? f_layout->total_bytes : 0;
    return static_cast<uint64_t>(perspective_count) * p_bytes +
           static_cast<uint64_t>(fisheye_count) * f_bytes;
}

CameraSuiteSpec GetCameraSuiteSpec(CameraSuitePreset preset) {
    CameraSuiteSpec s;
    s.preset = preset;
    s.perspective_width = 1920;
    s.perspective_height = 1080;
    s.fisheye_width = 1280;
    s.fisheye_height = 1080;
    switch (preset) {
        case CameraSuitePreset::kConfigA_3Persp4Fish:
            s.name = "ConfigA_DrivingParking_3P4F";
            s.perspective_count = 3;
            s.fisheye_count = 4;
            break;
        case CameraSuitePreset::kConfigB_7Persp0Fish:
            s.name = "ConfigB_SurroundPerspective_7P0F";
            s.perspective_count = 7;
            s.fisheye_count = 0;
            break;
        case CameraSuitePreset::kConfigC_7Persp4Fish:
            s.name = "ConfigC_FullSuite_7P4F";
            s.perspective_count = 7;
            s.fisheye_count = 4;
            break;
    }
    return s;
}

}  // namespace gs
