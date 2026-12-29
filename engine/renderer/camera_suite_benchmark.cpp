#include "engine/renderer/camera_suite_benchmark.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>

#include "engine/assets/mesh_asset.hpp"
#include "engine/materials/material_database.hpp"
#include "sensors/camera/distortion/ray_lut.hpp"
#include "sensors/camera/models/camera_models.hpp"

namespace gs {

namespace {

class BenchmarkWorldSnapshot final : public IWorldSnapshotView {
public:
    RunBatchId run_batch = 1;
    uint64_t snapshot_id = 1;
    RationalTime sample_time = RationalTime::FromNanoseconds(0);
    uint64_t state_version = 1;
    uint32_t material_version = 1;
    EnuOrigin origin{};
    DynamicSurfaceState env_state{};
    std::vector<ActorSnapshot> actors;

    RunBatchId RunBatch() const override { return run_batch; }
    uint64_t SnapshotId() const override { return snapshot_id; }
    RationalTime SampleTime() const override { return sample_time; }
    uint64_t StateVersion() const override { return state_version; }
    uint32_t MaterialVersion() const override { return material_version; }
    const EnuOrigin& Origin() const override { return origin; }
    const DynamicSurfaceState& EnvironmentState() const override { return env_state; }
    const std::vector<ActorSnapshot>& Actors() const override { return actors; }
    std::optional<ActorSnapshot> FindActor(EntityId id) const override {
        for (const auto& a : actors) {
            if (a.entity == id) return a;
        }
        return std::nullopt;
    }
};

uint32_t ScaleEvenDim(uint32_t native_dim, float scale) {
    float s = std::clamp(scale, 0.02f, 2.0f);
    uint32_t raw = static_cast<uint32_t>(std::lround(static_cast<double>(native_dim) * s));
    raw = std::max(raw, 16u);
    if ((raw & 1u) != 0u) raw++;
    return raw;
}

Transform3f MakeYawedCameraExtrinsics(const Vec3f& mount_pos, float yaw_deg, float pitch_deg = 0.0f) {
    float yaw_rad = yaw_deg * kPiF / 180.0f;
    float pitch_rad = pitch_deg * kPiF / 180.0f;
    Transform3f base = MakeForwardCameraExtrinsics({0.0f, 0.0f, 0.0f});
    Transform3f mount{mount_pos, Quatf::FromEulerZYX(0.0f, pitch_rad, yaw_rad)};
    return mount * base;
}

BenchmarkWorldSnapshot BuildSurroundSceneSnapshot() {
    BenchmarkWorldSnapshot snap{};
    snap.run_batch = 1;
    snap.snapshot_id = 1;

    uint32_t next_id = 1;
    auto add_actor = [&](uint32_t mesh_id, Vec3f pos, float yaw_deg, uint32_t mat_id, uint32_t sem_id) {
        ActorSnapshot a{};
        a.entity = {next_id++, 1};
        a.mesh_id = mesh_id;
        a.pose = Transform3f{pos, Quatf::FromEulerZYX(0.0f, 0.0f, yaw_deg * kPiF / 180.0f)};
        a.material = {mat_id, 1};
        a.semantic_class_id = sem_id;
        snap.actors.push_back(a);
    };

    // Road extending ahead and behind ego vehicle.
    add_actor(BuiltinMeshId::kRoadSegment, {-50.0f, 0.0f, 0.0f}, 0.0f,
              BuiltinMaterialId::kAsphalt, SemanticClassId::kRoad);

    // Surrounding vehicles in front, rear, left-front, right-front, left-rear, right-rear.
    add_actor(BuiltinMeshId::kSedanVehicle, {14.0f, 0.0f, 0.0f}, 0.0f,
              BuiltinMaterialId::kCarPaint, SemanticClassId::kVehicle);
    add_actor(BuiltinMeshId::kSedanVehicle, {-14.0f, 0.5f, 0.0f}, 0.0f,
              BuiltinMaterialId::kCarPaint, SemanticClassId::kVehicle);
    add_actor(BuiltinMeshId::kSedanVehicle, {10.0f, 8.0f, 0.0f}, 15.0f,
              BuiltinMaterialId::kCarPaint, SemanticClassId::kVehicle);
    add_actor(BuiltinMeshId::kSedanVehicle, {10.0f, -8.0f, 0.0f}, -15.0f,
              BuiltinMaterialId::kCarPaint, SemanticClassId::kVehicle);
    add_actor(BuiltinMeshId::kSedanVehicle, {-10.0f, 8.0f, 0.0f}, -10.0f,
              BuiltinMaterialId::kCarPaint, SemanticClassId::kVehicle);
    add_actor(BuiltinMeshId::kSedanVehicle, {-10.0f, -8.0f, 0.0f}, 10.0f,
              BuiltinMaterialId::kCarPaint, SemanticClassId::kVehicle);

    // Buildings flanking left, right, front, and rear so every surround camera sees solid geometry.
    add_actor(BuiltinMeshId::kBuilding, {18.0f, 18.0f, 0.0f}, 0.0f,
              BuiltinMaterialId::kConcrete, SemanticClassId::kBuilding);
    add_actor(BuiltinMeshId::kBuilding, {18.0f, -18.0f, 0.0f}, 0.0f,
              BuiltinMaterialId::kConcrete, SemanticClassId::kBuilding);
    add_actor(BuiltinMeshId::kBuilding, {-18.0f, 18.0f, 0.0f}, 0.0f,
              BuiltinMaterialId::kConcrete, SemanticClassId::kBuilding);
    add_actor(BuiltinMeshId::kBuilding, {-18.0f, -18.0f, 0.0f}, 0.0f,
              BuiltinMaterialId::kConcrete, SemanticClassId::kBuilding);

    return snap;
}

std::vector<ViewDescriptor> BuildSuiteViews(const CameraSuiteSpec& spec,
                                            uint32_t persp_w,
                                            uint32_t persp_h,
                                            uint32_t fish_w,
                                            uint32_t fish_h,
                                            PixelFormat fmt,
                                            RayLutCache& lut_cache) {
    struct PerspMount {
        const char* id;
        Vec3f pos;
        float yaw_deg;
        float fov_scale;  // focal length multiplier
    };
    const std::array<PerspMount, 7> persp_mounts = {{
        {"front_main", {1.2f, 0.0f, 1.55f}, 0.0f, 0.85f},
        {"front_wide", {1.2f, 0.0f, 1.55f}, 0.0f, 0.55f},
        {"front_tele", {1.2f, 0.0f, 1.60f}, 0.0f, 1.40f},
        {"front_left", {0.4f, 0.85f, 1.45f}, 50.0f, 0.70f},
        {"front_right", {0.4f, -0.85f, 1.45f}, -50.0f, 0.70f},
        {"rear_left", {-0.6f, 0.85f, 1.45f}, 135.0f, 0.70f},
        {"rear_right", {-0.6f, -0.85f, 1.45f}, -135.0f, 0.70f},
    }};

    struct FishMount {
        const char* id;
        Vec3f pos;
        float yaw_deg;
    };
    const std::array<FishMount, 4> fish_mounts = {{
        {"fisheye_front", {2.1f, 0.0f, 0.9f}, 0.0f},
        {"fisheye_rear", {-2.1f, 0.0f, 0.9f}, 180.0f},
        {"fisheye_left", {0.0f, 1.0f, 1.1f}, 90.0f},
        {"fisheye_right", {0.0f, -1.0f, 1.1f}, -90.0f},
    }};

    std::vector<ViewDescriptor> views;
    views.reserve(spec.perspective_count + spec.fisheye_count);

    uint32_t view_idx = 0;
    for (uint32_t i = 0; i < spec.perspective_count && i < persp_mounts.size(); ++i) {
        const auto& m = persp_mounts[i];
        ViewDescriptor vd{};
        vd.view_index = view_idx++;
        vd.camera_id = m.id;
        vd.projection_kind = CameraProjectionKind::kPerspective;
        vd.t_world_cam = MakeYawedCameraExtrinsics(m.pos, m.yaw_deg, 2.0f);
        float f = static_cast<float>(persp_w) * m.fov_scale;
        vd.intrinsics = {persp_w, persp_h, f, f,
                         static_cast<float>(persp_w) * 0.5f - 0.5f,
                         static_cast<float>(persp_h) * 0.5f - 0.5f, 0.0f};
        vd.output_format = fmt;
        views.push_back(vd);
    }

    if (spec.fisheye_count > 0) {
        OpenCvFisheyeParams fp{};
        float f_fish = static_cast<float>(fish_w) * 0.28f;
        fp.intrinsics = {fish_w, fish_h, f_fish, f_fish,
                         static_cast<float>(fish_w) * 0.5f - 0.5f,
                         static_cast<float>(fish_h) * 0.5f - 0.5f, 0.0f};
        fp.k1 = -0.02f;
        fp.k2 = 0.004f;
        fp.max_fov_rad = 190.0f * kPiF / 180.0f;
        OpenCvFisheyeCameraModel model(fp);
        auto lut = lut_cache.GetOrBuild(RayLutKey::FromOpenCvFisheye(model), model);

        for (uint32_t i = 0; i < spec.fisheye_count && i < fish_mounts.size(); ++i) {
            const auto& m = fish_mounts[i];
            ViewDescriptor vd{};
            vd.view_index = view_idx++;
            vd.camera_id = m.id;
            vd.projection_kind = CameraProjectionKind::kFisheye;
            vd.t_world_cam = MakeYawedCameraExtrinsics(m.pos, m.yaw_deg, 5.0f);
            vd.intrinsics = fp.intrinsics;
            vd.max_fov_rad = fp.max_fov_rad;
            vd.ray_lut = lut;
            vd.output_format = fmt;
            views.push_back(vd);
        }
    }

    return views;
}

}  // namespace

double CameraSuiteBenchmark::ComputePercentile(std::vector<double> values, double p) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    double clamped = std::clamp(p, 0.0, 1.0);
    double idx = clamped * static_cast<double>(values.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = static_cast<size_t>(std::ceil(idx));
    double frac = idx - static_cast<double>(lo);
    return values[lo] * (1.0 - frac) + values[hi] * frac;
}

CameraSuiteBenchmarkReport CameraSuiteBenchmark::Run(const CameraSuiteBenchmarkConfig& config) {
    CameraSuiteBenchmarkReport report{};
    report.native_spec = GetCameraSuiteSpec(config.preset);
    report.resolution_scale = config.resolution_scale;
    report.scaled_persp_width = ScaleEvenDim(report.native_spec.perspective_width, config.resolution_scale);
    report.scaled_persp_height = ScaleEvenDim(report.native_spec.perspective_height, config.resolution_scale);
    report.scaled_fish_width = ScaleEvenDim(report.native_spec.fisheye_width, config.resolution_scale);
    report.scaled_fish_height = ScaleEvenDim(report.native_spec.fisheye_height, config.resolution_scale);
    report.total_views = report.native_spec.perspective_count + report.native_spec.fisheye_count;
    report.measured_frames = std::max(1u, config.measured_frames);

    VulkanRenderer renderer;
    VulkanContextConfig vk_cfg{};
    vk_cfg.app_name = "gs_camera_suite_benchmark";
    vk_cfg.vram_profile = config.vram_profile;
    VulkanInitResult init = renderer.Initialize(vk_cfg);
    if (!init.ok) {
        report.message = "VulkanRenderer Initialize failed: " + init.message;
        return report;
    }

    WarmupManifest wm{};
    wm.default_width = report.scaled_persp_width;
    wm.default_height = report.scaled_persp_height;
    WarmupResult warm = renderer.Warmup(wm);
    if (!warm.ok) {
        report.message = "VulkanRenderer Warmup failed: " + warm.message;
        return report;
    }

    MeshAssetLibrary mesh_lib(true);
    renderer.RegisterMesh(*mesh_lib.FindById(BuiltinMeshId::kRoadSegment));
    renderer.RegisterMesh(*mesh_lib.FindById(BuiltinMeshId::kSedanVehicle));
    renderer.RegisterMesh(*mesh_lib.FindById(BuiltinMeshId::kBuilding));

    BenchmarkWorldSnapshot snap = BuildSurroundSceneSnapshot();
    MaterialDatabase mat_db(true);
    renderer.SyncMaterialsFromDatabase(
        mat_db,
        {{BuiltinMaterialId::kAsphalt, 1},
         {BuiltinMaterialId::kCarPaint, 1},
         {BuiltinMaterialId::kConcrete, 1}},
        snap.env_state, 1);

    RayLutCache lut_cache;
    std::vector<ViewDescriptor> views = BuildSuiteViews(
        report.native_spec,
        report.scaled_persp_width, report.scaled_persp_height,
        report.scaled_fish_width, report.scaled_fish_height,
        config.primary_output_format, lut_cache);

    SubscribedChannels ch{};
    ch.perspective_color = (report.native_spec.perspective_count > 0);
    ch.perspective_depth = (report.native_spec.perspective_count > 0);
    ch.perspective_instance = (report.native_spec.perspective_count > 0);
    ch.fisheye_color = (report.native_spec.fisheye_count > 0);
    ch.fisheye_depth = (report.native_spec.fisheye_count > 0);
    ch.fisheye_instance = (report.native_spec.fisheye_count > 0);

    // Warmup frames (excluded from latency statistics).
    for (uint32_t w = 0; w < config.warmup_frames; ++w) {
        snap.snapshot_id++;
        auto wr = renderer.RenderFrameGroup(snap, views, ch);
        if (!wr.ok) {
            report.message = "Warmup RenderFrameGroup failed: " + wr.message;
            return report;
        }
    }

    std::vector<double> gpu_samples;
    std::vector<double> wall_samples;
    gpu_samples.reserve(report.measured_frames);
    wall_samples.reserve(report.measured_frames);

    std::array<double, static_cast<size_t>(GpuTimingStage::kCount)> stage_sums{};
    std::array<double, static_cast<size_t>(GpuTimingStage::kCount)> stage_maxs{};
    FrameGroupRenderResult last_res{};

    for (uint32_t f = 0; f < report.measured_frames; ++f) {
        snap.snapshot_id++;
        // Slight vehicle motion per frame to exercise realistic dynamic scene updates.
        snap.actors[1].pose.translation.x = 14.0f + static_cast<float>(f) * 0.25f;

        auto t0 = std::chrono::steady_clock::now();
        last_res = renderer.RenderFrameGroup(snap, views, ch);
        auto t1 = std::chrono::steady_clock::now();
        if (!last_res.ok) {
            report.message = "Measured RenderFrameGroup failed: " + last_res.message;
            return report;
        }

        double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        wall_samples.push_back(wall_ms);
        gpu_samples.push_back(last_res.total_gpu_ms);
        for (size_t s = 0; s < stage_sums.size(); ++s) {
            stage_sums[s] += last_res.stage_gpu_ms[s];
            stage_maxs[s] = std::max(stage_maxs[s], last_res.stage_gpu_ms[s]);
        }
    }

    for (size_t s = 0; s < stage_sums.size(); ++s) {
        report.mean_stage_gpu_ms[s] = stage_sums[s] / static_cast<double>(report.measured_frames);
        report.max_stage_gpu_ms[s] = stage_maxs[s];
    }

    // Critical path span: sequential front-end + max(perspective, fisheye) + shading/output stages.
    double front_end = report.mean_stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k01_SceneUpdateAndCull)] +
                       report.mean_stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k02_BlasTlas)] +
                       report.mean_stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k03_Shadows)];
    double primary_parallel = std::max(
        report.mean_stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k04_PerspectiveGeometry)],
        report.mean_stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k05_FisheyePrimaryRay)]);
    double back_end = report.mean_stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k06_PbrDirectLighting)] +
                      report.mean_stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k07_DdgiIndirect)] +
                      report.mean_stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k08_RtReflections)] +
                      report.mean_stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k09_Denoise)] +
                      report.mean_stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k10_DistortionAndIsp)] +
                      report.mean_stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k11_OutputAndConvert)];
    report.critical_path_gpu_ms = front_end + primary_parallel + back_end;

    report.gpu_mean_ms =
        std::accumulate(gpu_samples.begin(), gpu_samples.end(), 0.0) / static_cast<double>(gpu_samples.size());
    report.gpu_p95_ms = ComputePercentile(gpu_samples, 0.95);
    report.gpu_p99_ms = ComputePercentile(gpu_samples, 0.99);
    report.gpu_max_ms = *std::max_element(gpu_samples.begin(), gpu_samples.end());

    report.wall_mean_ms =
        std::accumulate(wall_samples.begin(), wall_samples.end(), 0.0) / static_cast<double>(wall_samples.size());
    report.wall_p95_ms = ComputePercentile(wall_samples, 0.95);
    report.wall_p99_ms = ComputePercentile(wall_samples, 0.99);
    report.wall_max_ms = *std::max_element(wall_samples.begin(), wall_samples.end());

    report.vram_stats = last_res.vram_stats;

    // Inspect every rendered view for non-blank content.
    report.per_view_summaries.reserve(last_res.views.size());
    for (const auto& v : last_res.views) {
        ViewBenchmarkSummary vs{};
        vs.view_index = v.view_index;
        vs.camera_id = v.camera_id;
        vs.projection_kind = v.projection_kind;
        vs.width = v.width;
        vs.height = v.height;
        vs.encoded_bytes = v.encoded_color.size();

        for (size_t i = 0; i < v.hdr_color.size(); ++i) {
            if (v.hdr_color[i].x + v.hdr_color[i].y + v.hdr_color[i].z > 0.02f) {
                vs.non_black_pixels++;
            }
        }
        for (uint32_t id : v.instance_ids) {
            if (id != 0u) vs.geometry_hit_pixels++;
        }
        vs.is_non_blank = (vs.non_black_pixels > 0 && vs.geometry_hit_pixels > 0);
        if (vs.is_non_blank) {
            report.non_blank_views++;
        }
        report.per_view_summaries.push_back(std::move(vs));
    }

    // Compute theoretical & actual byte counts across RGB24, RGBA32, NV12, YUV420.
    const std::array<PixelFormat, 4> kFormats = {
        PixelFormat::kRGB24, PixelFormat::kRGBA32, PixelFormat::kNV12, PixelFormat::kYUV420};

    CameraSuiteSpec scaled_spec = report.native_spec;
    scaled_spec.perspective_width = report.scaled_persp_width;
    scaled_spec.perspective_height = report.scaled_persp_height;
    scaled_spec.fisheye_width = report.scaled_fish_width;
    scaled_spec.fisheye_height = report.scaled_fish_height;

    for (size_t fi = 0; fi < kFormats.size(); ++fi) {
        PixelFormat fmt = kFormats[fi];
        FormatByteStats fbs{};
        fbs.format = fmt;
        fbs.native_theoretical_bytes = report.native_spec.PackedBytesPerSample(fmt);
        fbs.scaled_theoretical_bytes = scaled_spec.PackedBytesPerSample(fmt);

        uint64_t actual_sum = 0;
        for (const auto& v : last_res.views) {
            auto layout_opt = MakePackedPixelLayout(fmt, v.width, v.height);
            if (!layout_opt.has_value()) {
                report.message = "MakePackedPixelLayout failed for format";
                return report;
            }
            std::vector<uint8_t> encoded;
            IspParams isp{};
            if (!ConvertHdrRgbaToPixelBuffer(v.hdr_color, v.width, v.height, *layout_opt, isp, encoded)) {
                report.message = "ConvertHdrRgbaToPixelBuffer failed for format";
                return report;
            }
            actual_sum += encoded.size();
        }
        fbs.scaled_actual_bytes = actual_sum;
        report.format_bytes[fi] = fbs;
    }

    report.ok = true;
    report.message = "Completed " + report.native_spec.name + " benchmark (" +
                     std::to_string(report.non_blank_views) + "/" +
                     std::to_string(report.total_views) + " views non-blank)";
    return report;
}

std::vector<CameraSuiteBenchmarkReport> CameraSuiteBenchmark::RunAllPresets(
    float resolution_scale,
    uint32_t measured_frames,
    VramBudgetProfile vram_profile) {
    std::vector<CameraSuiteBenchmarkReport> results;
    for (CameraSuitePreset preset : {CameraSuitePreset::kConfigA_3Persp4Fish,
                                     CameraSuitePreset::kConfigB_7Persp0Fish,
                                     CameraSuitePreset::kConfigC_7Persp4Fish}) {
        CameraSuiteBenchmarkConfig cfg{};
        cfg.preset = preset;
        cfg.resolution_scale = resolution_scale;
        cfg.warmup_frames = 1;
        cfg.measured_frames = measured_frames;
        cfg.vram_profile = vram_profile;
        results.push_back(Run(cfg));
    }
    return results;
}

}  // namespace gs
