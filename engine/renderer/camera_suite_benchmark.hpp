#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "engine/renderer/vulkan_renderer.hpp"
#include "engine/rhi/vulkan/vulkan_context.hpp"
#include "sensors/camera/isp/pixel_format.hpp"

namespace gs {

struct CameraSuiteBenchmarkConfig {
    CameraSuitePreset preset = CameraSuitePreset::kConfigC_7Persp4Fish;
    float resolution_scale = 0.1f;  // e.g. 0.1f for fast CI, 1.0f for native 1080p
    uint32_t warmup_frames = 1;
    uint32_t measured_frames = 3;
    PixelFormat primary_output_format = PixelFormat::kRGB24;
    VramBudgetProfile vram_profile = VramBudgetProfile::kRtx5070_10GB;
};

struct FormatByteStats {
    PixelFormat format = PixelFormat::kRGB24;
    uint64_t native_theoretical_bytes = 0;
    uint64_t scaled_theoretical_bytes = 0;
    uint64_t scaled_actual_bytes = 0;
};

struct ViewBenchmarkSummary {
    uint32_t view_index = 0;
    std::string camera_id;
    CameraProjectionKind projection_kind = CameraProjectionKind::kPerspective;
    uint32_t width = 0;
    uint32_t height = 0;
    uint64_t non_black_pixels = 0;
    uint64_t geometry_hit_pixels = 0;
    uint64_t encoded_bytes = 0;
    bool is_non_blank = false;
};

struct CameraSuiteBenchmarkReport {
    bool ok = false;
    std::string message;
    CameraSuiteSpec native_spec{};
    float resolution_scale = 0.1f;

    uint32_t scaled_persp_width = 0;
    uint32_t scaled_persp_height = 0;
    uint32_t scaled_fish_width = 0;
    uint32_t scaled_fish_height = 0;
    uint32_t total_views = 0;
    uint32_t non_blank_views = 0;
    uint32_t measured_frames = 0;

    // Per-stage GPU timestamps (mean and max across measured frames).
    std::array<double, static_cast<size_t>(GpuTimingStage::kCount)> mean_stage_gpu_ms{};
    std::array<double, static_cast<size_t>(GpuTimingStage::kCount)> max_stage_gpu_ms{};

    // Critical-path span and whole-group latency percentiles (ms).
    double critical_path_gpu_ms = 0.0;
    double gpu_mean_ms = 0.0;
    double gpu_p95_ms = 0.0;
    double gpu_p99_ms = 0.0;
    double gpu_max_ms = 0.0;

    double wall_mean_ms = 0.0;
    double wall_p95_ms = 0.0;
    double wall_p99_ms = 0.0;
    double wall_max_ms = 0.0;

    VramStats vram_stats{};
    std::array<FormatByteStats, 4> format_bytes{};  // RGB24, RGBA32, NV12, YUV420
    std::vector<ViewBenchmarkSummary> per_view_summaries;
};

// Multi-camera headless Vulkan benchmark runner for Config A (3+4), Config B (7+0), and Config C (7+4).
class CameraSuiteBenchmark {
public:
    static CameraSuiteBenchmarkReport Run(const CameraSuiteBenchmarkConfig& config);

    static std::vector<CameraSuiteBenchmarkReport> RunAllPresets(
        float resolution_scale = 0.1f,
        uint32_t measured_frames = 3,
        VramBudgetProfile vram_profile = VramBudgetProfile::kRtx5070_10GB);

    // Helper: computes exact percentile (p in [0, 1]) from a sample vector.
    static double ComputePercentile(std::vector<double> values, double p);
};

}  // namespace gs
