#include <gtest/gtest.h>

#include <sys/resource.h>
#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "engine/assets/mesh_asset.hpp"
#include "engine/core/math/geo_coord.hpp"
#include "engine/core/math/math_types.hpp"
#include "engine/renderer/raytracing/photoreal_vulkan_renderer.hpp"
#include "engine/rhi/vulkan/vulkan_context.hpp"
#include "sensors/camera/distortion/ray_lut.hpp"
#include "sensors/camera/models/camera_models.hpp"

namespace gs {
namespace {

std::string AssetLibraryPath() {
#ifdef GS_SOURCE_DIR
    return (std::filesystem::path(GS_SOURCE_DIR) / "asset_library").string();
#else
    return "asset_library";
#endif
}

MeshGeometry MakeBoxMesh(const Vec3f& mn, const Vec3f& mx,
                         uint32_t material_id, uint32_t semantic_id, uint32_t part_id = 0) {
    MeshGeometry g;
    auto add_quad = [&](Vec3f p0, Vec3f p1, Vec3f p2, Vec3f p3, Vec3f n) {
        uint32_t base = static_cast<uint32_t>(g.vertices.size());
        g.vertices.push_back({p0, n, {0.0f, 0.0f}});
        g.vertices.push_back({p1, n, {1.0f, 0.0f}});
        g.vertices.push_back({p2, n, {1.0f, 1.0f}});
        g.vertices.push_back({p3, n, {0.0f, 1.0f}});
        g.indices.insert(g.indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
        PrimitiveMapping pm{};
        pm.part_id = part_id;
        pm.material_id = material_id;
        pm.semantic_class_id = semantic_id;
        g.primitive_mappings.push_back(pm);
        g.primitive_mappings.push_back(pm);
    };

    add_quad({mn.x, mn.y, mx.z}, {mx.x, mn.y, mx.z}, {mx.x, mx.y, mx.z}, {mn.x, mx.y, mx.z}, {0, 0, 1});
    add_quad({mn.x, mx.y, mn.z}, {mx.x, mx.y, mn.z}, {mx.x, mn.y, mn.z}, {mn.x, mn.y, mn.z}, {0, 0, -1});
    add_quad({mx.x, mn.y, mn.z}, {mx.x, mx.y, mn.z}, {mx.x, mx.y, mx.z}, {mx.x, mn.y, mx.z}, {1, 0, 0});
    add_quad({mn.x, mx.y, mn.z}, {mn.x, mn.y, mn.z}, {mn.x, mn.y, mx.z}, {mn.x, mx.y, mx.z}, {-1, 0, 0});
    add_quad({mx.x, mx.y, mn.z}, {mn.x, mx.y, mn.z}, {mn.x, mx.y, mx.z}, {mx.x, mx.y, mx.z}, {0, 1, 0});
    add_quad({mn.x, mn.y, mn.z}, {mx.x, mn.y, mn.z}, {mx.x, mn.y, mx.z}, {mn.x, mn.y, mx.z}, {0, -1, 0});

    g.RecomputeBounds();
    return g;
}

void BuildUrbanAvScene(std::vector<PhotorealMeshInput>& meshes,
                       std::vector<PhotorealInstanceInput>& instances) {
    meshes.clear();
    instances.clear();

    // Mesh 1: Asphalt road (mat=1)
    meshes.push_back({1u, MakeBoxMesh({-20.0f, -8.0f, -0.15f}, {90.0f, 8.0f, 0.0f}, 1u, SemanticClassId::kRoad)});
    // Mesh 2: Concrete sidewalk slab (mat=2)
    meshes.push_back({2u, MakeBoxMesh({-20.0f, -3.0f, 0.0f}, {90.0f, 3.0f, 0.18f}, 2u, SemanticClassId::kCurb)});
    // Mesh 3: Sedan body block (mat=4 clearcoat crimson)
    meshes.push_back({3u, MakeBoxMesh({-2.2f, -0.95f, 0.25f}, {2.2f, 0.95f, 1.45f}, 4u, SemanticClassId::kVehicle)});
    // Mesh 4: Architectural building block (mat=11)
    meshes.push_back({4u, MakeBoxMesh({-6.0f, -5.0f, 0.0f}, {6.0f, 5.0f, 14.0f}, 11u, SemanticClassId::kBuilding)});
    // Mesh 5: Tall vertical street pole / sign mast (mat=18 satin aluminum)
    meshes.push_back({5u, MakeBoxMesh({-0.18f, -0.18f, 0.0f}, {0.18f, 0.18f, 7.0f}, 18u, SemanticClassId::kTrafficSign)});

    // Road + Sidewalks
    instances.push_back({1u, 10u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu});
    instances.push_back({2u, 11u, Transform3f{{0.0f, 11.0f, 0.0f}, Quatf::Identity()}, {1, 1, 1}, 0u, 0u, {}, 0xFFu});
    instances.push_back({2u, 12u, Transform3f{{0.0f, -11.0f, 0.0f}, Quatf::Identity()}, {1, 1, 1}, 0u, 0u, {}, 0xFFu});
    // Lead sedan directly ahead
    instances.push_back({3u, 20u, Transform3f{{14.0f, -1.0f, 0.0f}, Quatf::Identity()}, {1, 1, 1},
                         0u, 0u, {0.68f, 0.08f, 0.06f, 1.0f}, 0xFFu});
    // Roadside buildings flanking the corridor
    instances.push_back({4u, 30u, Transform3f{{24.0f, 18.0f, 0.0f}, Quatf::Identity()}, {1, 1, 1}, 0u, 0u, {}, 0xFFu});
    instances.push_back({4u, 31u, Transform3f{{26.0f, -18.0f, 0.0f}, Quatf::Identity()}, {1, 1, 1}, 0u, 0u, {}, 0xFFu});
    // Vertical pole ahead-left for rolling shutter skew testing
    instances.push_back({5u, 40u, Transform3f{{11.0f, 0.4f, 0.0f}, Quatf::Identity()}, {1, 1, 1}, 0u, 0u, {}, 0xFFu});
}

double Luminance(const Vec4f& c) {
    return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
}

double MeanInstanceLuminance(const PhotorealRenderOutput& out, uint32_t inst_id, uint32_t* count_out = nullptr) {
    double sum = 0.0;
    uint32_t cnt = 0;
    for (size_t i = 0; i < out.hdr_color.size() && i < out.instance_ids.size(); ++i) {
        if (out.instance_ids[i] == inst_id) {
            sum += Luminance(out.hdr_color[i]);
            cnt++;
        }
    }
    if (count_out) *count_out = cnt;
    return (cnt > 0) ? (sum / static_cast<double>(cnt)) : 0.0;
}

double MeanRgbLuminance(const std::vector<uint8_t>& rgb24) {
    const size_t n = rgb24.size() / 3;
    if (n == 0) return 0.0;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double r = static_cast<double>(rgb24[i * 3 + 0]) / 255.0;
        double g = static_cast<double>(rgb24[i * 3 + 1]) / 255.0;
        double b = static_cast<double>(rgb24[i * 3 + 2]) / 255.0;
        sum += 0.2126 * r + 0.7152 * g + 0.0722 * b;
    }
    return sum / static_cast<double>(n);
}

double ComputeLocalSpatialVariance(const std::vector<Vec4f>& img,
                                   const std::vector<uint32_t>& inst_ids,
                                   uint32_t width,
                                   uint32_t height,
                                   uint32_t target_inst_id) {
    double sum_sq = 0.0;
    uint64_t count = 0;
    for (uint32_t y = 1; y + 1 < height; ++y) {
        for (uint32_t x = 1; x + 1 < width; ++x) {
            size_t i = static_cast<size_t>(y) * width + x;
            if (inst_ids[i] != target_inst_id) continue;
            if (inst_ids[i - 1] != target_inst_id || inst_ids[i + 1] != target_inst_id ||
                inst_ids[i - width] != target_inst_id || inst_ids[i + width] != target_inst_id) {
                continue;
            }
            double lc = Luminance(img[i]);
            double mean = 0.25 * (Luminance(img[i - 1]) + Luminance(img[i + 1]) +
                                  Luminance(img[i - width]) + Luminance(img[i + width]));
            double diff = lc - mean;
            sum_sq += diff * diff;
            count++;
        }
    }
    return (count > 0) ? (sum_sq / static_cast<double>(count)) : 0.0;
}

bool InitRendererWithScene(VulkanContext& ctx,
                           PhotorealVulkanRenderer& renderer,
                           std::vector<PhotorealMeshInput>& meshes,
                           std::vector<PhotorealInstanceInput>& instances,
                           std::string* err_out) {
    VulkanContextConfig cfg{};
    cfg.app_name = "gs_multicam_svgf_test";
    cfg.require_hardware_rt = true;
    VulkanInitResult init = ctx.Initialize(cfg);
    if (!init.ok) {
        if (err_out) *err_out = init.message;
        return false;
    }
    if (!renderer.Initialize(&ctx, AssetLibraryPath(), "", err_out)) {
        return false;
    }
    BuildUrbanAvScene(meshes, instances);
    if (!renderer.UploadSceneMeshesAndInstances(meshes, instances, err_out)) {
        return false;
    }
    PhotorealEnvConfig env = PhotorealEnvConfig::FromPreset(
        PhotorealEnvPreset::kDaySunny, AssetLibraryPath());
    env.spp = 2;
    env.max_bounces = 3;
    env.enable_ddgi = true;
    env.enable_denoiser = true;
    env.enable_bloom = false;
    return renderer.SetEnvironment(env, err_out);
}

// ============================================================================
// 1. Overlapping 3-Camera AV Suite (Front 60 deg + Front-Left 100 deg + Fisheye 190 deg)
//    Verifies narrow-FOV-first SHaRC population, hit ratio > 15%, brightness consistency,
//    and public Vulkan resource accessors / UnloadUnusedMeshes.
// ============================================================================

TEST(MultiCamOverlapSvgfTest, ThreeOverlappingAvCamerasShareSharcAndStayConsistent) {
    VulkanContext ctx;
    PhotorealVulkanRenderer renderer;
    std::vector<PhotorealMeshInput> meshes;
    std::vector<PhotorealInstanceInput> instances;
    std::string err;
    ASSERT_TRUE(InitRendererWithScene(ctx, renderer, meshes, instances, &err)) << err;

    // Verify public Vulkan resource accessors exposed for downstream streaming/ranging modules.
    EXPECT_EQ(renderer.Context(), &ctx);
    EXPECT_NE(renderer.TlasHandle(), VK_NULL_HANDLE);
    EXPECT_NE(renderer.VertexBuffer(), VK_NULL_HANDLE);
    EXPECT_NE(renderer.IndexBuffer(), VK_NULL_HANDLE);
    EXPECT_NE(renderer.TriMetaBuffer(), VK_NULL_HANDLE);
    EXPECT_NE(renderer.InstanceDescBuffer(), VK_NULL_HANDLE);
    EXPECT_EQ(renderer.ActiveInstanceCount(), static_cast<uint32_t>(instances.size()));

    // Build 190-deg OpenCV Fisheye LUT.
    OpenCvFisheyeParams fp{};
    fp.intrinsics = {224, 168, 60.0f, 60.0f, 111.5f, 83.5f, 0.0f};
    fp.k1 = -0.02f;
    fp.k2 = 0.004f;
    fp.max_fov_rad = 190.0f * kPiF / 180.0f;
    OpenCvFisheyeCameraModel fisheye_model(fp);
    RayLutCache lut_cache;
    auto fish_lut = lut_cache.GetOrBuild(RayLutKey::FromOpenCvFisheye(fisheye_model), fisheye_model);
    ASSERT_NE(fish_lut, nullptr);

    // Intentionally pass cameras in WIDE-FIRST order to verify RenderCameraSuite sorts narrow-FOV-first!
    std::vector<PhotorealCameraView> views(3);

    // View 0: Front 190-deg Fisheye
    views[0].camera_id = "surround_front_190";
    views[0].projection_kind = CameraProjectionKind::kFisheye;
    views[0].width = 224;
    views[0].height = 168;
    views[0].ray_lut = fish_lut;
    views[0].t_world_cam = MakeForwardCameraExtrinsics({0.4f, 0.0f, 1.35f}, 0.0f);
    views[0].enable_sharc = true;
    views[0].enable_svgf = true;
    views[0].frame_index = 1;

    // View 1: Front-Left 100-deg HFOV (yawed +18 deg left, overlaps strongly with Front 60 deg)
    views[1].camera_id = "front_left_100";
    views[1].projection_kind = CameraProjectionKind::kPerspective;
    views[1].width = 240;
    views[1].height = 135;
    float fx100 = 0.5f * 240.0f / std::tan(50.0f * kPiF / 180.0f);  // 100 deg HFOV
    views[1].intrinsics = {240, 135, fx100, fx100, 119.5f, 67.0f, 0.0f};
    views[1].t_world_cam = MakeForwardCameraExtrinsics({0.1f, 0.35f, 1.45f}, 18.0f * kPiF / 180.0f);
    views[1].enable_sharc = true;
    views[1].enable_svgf = true;
    views[1].frame_index = 1;

    // View 2: Front Narrow 60-deg HFOV (highest angular density -> rendered first internally!)
    views[2].camera_id = "front_narrow_60";
    views[2].projection_kind = CameraProjectionKind::kPerspective;
    views[2].width = 240;
    views[2].height = 135;
    float fx60 = 0.5f * 240.0f / std::tan(30.0f * kPiF / 180.0f);   // 60 deg HFOV
    views[2].intrinsics = {240, 135, fx60, fx60, 119.5f, 67.0f, 0.0f};
    views[2].t_world_cam = MakeForwardCameraExtrinsics({0.0f, 0.0f, 1.50f}, 0.0f);
    views[2].enable_sharc = true;
    views[2].enable_svgf = true;
    views[2].frame_index = 1;

    std::vector<PhotorealRenderOutput> outputs;
    MultiCamOverlapStats stats{};
    ASSERT_TRUE(renderer.RenderCameraSuite(views, outputs, &stats, &err)) << err;
    ASSERT_EQ(outputs.size(), 3u);
    for (size_t i = 0; i < 3; ++i) {
        EXPECT_TRUE(outputs[i].ok) << "Camera " << i << ": " << outputs[i].message;
    }

    EXPECT_EQ(stats.overlap_camera_pairs, 3u) << "All 3 front-hemisphere AV cameras overlap pairwise";
    EXPECT_GT(stats.total_primary_rays, 50000u);
    EXPECT_GT(stats.sharc_cache_hits, 0u) << "Overlapping wide/fisheye cameras must hit SHaRC cells populated by Front 60 deg";
    EXPECT_GT(stats.secondary_rays_saved_ratio, 0.15)
        << "Expected > 15% secondary bounce rays saved via SHaRC! hits="
        << stats.sharc_cache_hits << " misses=" << stats.sharc_cache_misses
        << " ratio=" << stats.secondary_rays_saved_ratio;
    EXPECT_GT(stats.total_suite_gpu_ms, 0.0);

    // Cross-camera brightness consistency on shared road surface (instance_id == 10).
    uint32_t cnt_fish = 0, cnt_fl = 0, cnt_front = 0;
    double lum_fish = MeanInstanceLuminance(outputs[0], 10u, &cnt_fish);
    double lum_fl = MeanInstanceLuminance(outputs[1], 10u, &cnt_fl);
    double lum_front = MeanInstanceLuminance(outputs[2], 10u, &cnt_front);
    ASSERT_GT(cnt_fish, 2000u);
    ASSERT_GT(cnt_fl, 2000u);
    ASSERT_GT(cnt_front, 2000u);
    EXPECT_GT(lum_front, 0.05);
    EXPECT_GT(lum_fl, 0.05);
    EXPECT_GT(lum_fish, 0.05);

    double rel_diff_fl = std::abs(lum_fl - lum_front) / std::max(lum_front, 1e-4);
    double rel_diff_fish = std::abs(lum_fish - lum_front) / std::max(lum_front, 1e-4);
    EXPECT_LT(rel_diff_fl, 0.35)
        << "Front-Left 100 deg vs Front 60 deg road brightness should stay consistent! front="
        << lum_front << " fl=" << lum_fl;
    EXPECT_LT(rel_diff_fish, 0.45)
        << "Front-Fisheye 190 deg vs Front 60 deg road brightness should stay consistent! front="
        << lum_front << " fish=" << lum_fish;

    // Verify UnloadUnusedMeshes cleanly frees an unused BLAS without disrupting active meshes.
    meshes.push_back({99u, MakeBoxMesh({-1, -1, 0}, {1, 1, 2}, 2u, SemanticClassId::kBuilding)});
    ASSERT_TRUE(renderer.UploadSceneMeshesAndInstances(meshes, instances, &err)) << err;
    EXPECT_TRUE(renderer.UnloadUnusedMeshes({1u, 2u, 3u, 4u, 5u}));
}

// ============================================================================
// 2. SVGF Multi-Frame Temporal Accumulation, Motion Vectors & Clean Reset
// ============================================================================

TEST(MultiCamOverlapSvgfTest, SvgfTemporalReducesNoiseAndResetsCleanly) {
    VulkanContext ctx;
    PhotorealVulkanRenderer renderer;
    std::vector<PhotorealMeshInput> meshes;
    std::vector<PhotorealInstanceInput> instances;
    std::string err;
    ASSERT_TRUE(InitRendererWithScene(ctx, renderer, meshes, instances, &err)) << err;

    // Disable spatial A-Trous and use 1 SPP so we measure pure SVGF temporal noise reduction directly!
    PhotorealEnvConfig env = renderer.Environment();
    env.spp = 1;
    env.max_bounces = 3;
    env.enable_denoiser = false;
    env.enable_bloom = false;
    ASSERT_TRUE(renderer.SetEnvironment(env, &err)) << err;

    PhotorealCameraView view{};
    view.camera_id = "front_svgf";
    view.projection_kind = CameraProjectionKind::kPerspective;
    view.width = 240;
    view.height = 135;
    view.intrinsics = {240, 135, 200.0f, 200.0f, 119.5f, 67.0f, 0.0f};
    view.t_world_cam = MakeForwardCameraExtrinsics({0.0f, -0.5f, 1.45f});
    view.enable_svgf = true;
    view.enable_sharc = false;  // Isolate pure Monte Carlo path noise -> SVGF temporal convergence
    view.readback_hdr = true;
    view.readback_ids = true;
    view.readback_motion_vectors = true;

    std::vector<double> road_variances;
    PhotorealRenderOutput out{};
    for (uint32_t f = 0; f < 4; ++f) {
        view.frame_index = f;
        view.has_prev_pose = (f > 0);
        view.prev_t_world_cam = view.t_world_cam;
        ASSERT_TRUE(renderer.RenderCamera(view, out, &err)) << err;
        ASSERT_TRUE(out.ok);
        double var = ComputeLocalSpatialVariance(out.hdr_color, out.instance_ids, view.width, view.height, 10u);
        road_variances.push_back(var);
    }

    ASSERT_GT(road_variances[0], 0.0);
    EXPECT_LT(road_variances[3], road_variances[0] * 0.72)
        << "SVGF multi-frame temporal accumulation must reduce noise variance vs frame 1! f0="
        << road_variances[0] << " f3=" << road_variances[3];

    // Verify non-zero screen-space motion vectors when ego moves forward smoothly.
    PhotorealCameraView moving_view = view;
    moving_view.frame_index = 4;
    moving_view.prev_t_world_cam = view.t_world_cam;
    moving_view.t_world_cam = MakeForwardCameraExtrinsics({0.35f, -0.5f, 1.45f});
    moving_view.has_prev_pose = true;
    PhotorealRenderOutput moving_out{};
    ASSERT_TRUE(renderer.RenderCamera(moving_view, moving_out, &err)) << err;
    ASSERT_EQ(moving_out.motion_vectors.size(), static_cast<size_t>(view.width) * view.height);

    double mv_mag_sum = 0.0;
    uint32_t mv_road_cnt = 0;
    for (size_t i = 0; i < moving_out.motion_vectors.size(); ++i) {
        if (moving_out.instance_ids[i] == 10u) {
            const auto& mv = moving_out.motion_vectors[i];
            ASSERT_TRUE(std::isfinite(mv.x) && std::isfinite(mv.y));
            mv_mag_sum += std::hypot(mv.x, mv.y);
            mv_road_cnt++;
        }
    }
    ASSERT_GT(mv_road_cnt, 2000u);
    EXPECT_GT(mv_mag_sum / static_cast<double>(mv_road_cnt), 0.25)
        << "Forward ego motion must generate non-zero road screen-space motion vectors";

    // Warm up a second isolated camera ("cam_1") to verify ResetTemporalHistory("front_svgf")
    // resets ONLY "front_svgf" while keeping "cam_1"'s SVGF temporal history intact!
    PhotorealCameraView cam1 = view;
    cam1.camera_id = "cam_1";
    cam1.readback_svgf_history_len = true;
    for (uint32_t f = 0; f < 3; ++f) {
        cam1.frame_index = f;
        cam1.has_prev_pose = (f > 0);
        cam1.prev_t_world_cam = cam1.t_world_cam;
        PhotorealRenderOutput cam1_out{};
        ASSERT_TRUE(renderer.RenderCamera(cam1, cam1_out, &err)) << err;
    }

    const ViewHistoryKey front_key{1u, "front_svgf", static_cast<uint32_t>(view.projection_kind) + 1u,
                                   view.width, view.height};
    const ViewHistoryKey cam1_key{1u, "cam_1", static_cast<uint32_t>(cam1.projection_kind) + 1u,
                                  cam1.width, cam1.height};
    ASSERT_NE(renderer.TemporalHistory().FindViewHistory(front_key), nullptr);
    ASSERT_NE(renderer.TemporalHistory().FindViewHistory(cam1_key), nullptr);
    EXPECT_TRUE(renderer.TemporalHistory().FindViewHistory(front_key)->denoise_valid);
    EXPECT_TRUE(renderer.TemporalHistory().FindViewHistory(cam1_key)->denoise_valid);

    // Per-camera reset: invalidates ONLY "front_svgf"; "cam_1" stays completely untouched!
    uint64_t gen_before = renderer.TemporalHistory().WorldGeneration();
    renderer.ResetTemporalHistory("front_svgf");
    EXPECT_EQ(renderer.TemporalHistory().WorldGeneration(), gen_before)
        << "Per-camera ResetTemporalHistory must not bump global WorldGeneration";
    EXPECT_FALSE(renderer.TemporalHistory().FindViewHistory(front_key)->denoise_valid);
    EXPECT_TRUE(renderer.TemporalHistory().FindViewHistory(cam1_key)->denoise_valid)
        << "Per-camera ResetTemporalHistory('front_svgf') must NOT invalidate 'cam_1' SVGF history!";

    // Render one more frame on "cam_1" -> its road history_len must continue accumulating (> 2.5)!
    cam1.frame_index = 3;
    cam1.has_prev_pose = true;
    cam1.prev_t_world_cam = cam1.t_world_cam;
    PhotorealRenderOutput cam1_after{};
    ASSERT_TRUE(renderer.RenderCamera(cam1, cam1_after, &err)) << err;
    double cam1_hist_sum = 0.0;
    uint32_t cam1_road_cnt = 0;
    for (size_t i = 0; i < cam1_after.svgf_history_len.size(); ++i) {
        if (cam1_after.instance_ids[i] == 10u) {
            cam1_hist_sum += cam1_after.svgf_history_len[i];
            cam1_road_cnt++;
        }
    }
    ASSERT_GT(cam1_road_cnt, 2000u);
    EXPECT_GT(cam1_hist_sum / static_cast<double>(cam1_road_cnt), 2.5)
        << "Other camera ('cam_1') must keep accumulated SVGF history across ResetTemporalHistory('front_svgf')";

    // Move lead car far off to the side so its previous pixels now show open asphalt road.
    instances[3].transform.translation.y = 40.0f;
    ASSERT_TRUE(renderer.UpdateInstances(instances, &err)) << err;

    PhotorealCameraView post_reset_view = view;
    post_reset_view.frame_index = 10;
    post_reset_view.has_prev_pose = false;
    post_reset_view.readback_raw_hdr = true;
    PhotorealRenderOutput post_reset_out{};
    ASSERT_TRUE(renderer.RenderCamera(post_reset_view, post_reset_out, &err)) << err;
    ASSERT_EQ(post_reset_out.hdr_color.size(), post_reset_out.raw_hdr_color.size());

    // After ResetTemporalHistory with spatial denoiser off, SVGF output must equal fresh raw HDR (zero ghosting!).
    double max_ghost_diff = 0.0;
    for (size_t i = 0; i < post_reset_out.hdr_color.size(); ++i) {
        double d = std::abs(Luminance(post_reset_out.hdr_color[i]) - Luminance(post_reset_out.raw_hdr_color[i]));
        max_ghost_diff = std::max(max_ghost_diff, d);
    }
    EXPECT_LT(max_ghost_diff, 1e-3)
        << "After ResetTemporalHistory(), frame 1 must show zero residual ghosting from prior frames";

    // Global reset (empty camera_id): bumps WorldGeneration and invalidates ALL cameras.
    renderer.ResetTemporalHistory("");
    EXPECT_GT(renderer.TemporalHistory().WorldGeneration(), gen_before);
    EXPECT_FALSE(renderer.TemporalHistory().FindViewHistory(front_key)->denoise_valid);
    EXPECT_FALSE(renderer.TemporalHistory().FindViewHistory(cam1_key)->denoise_valid);
}

// ============================================================================
// 3. Rolling Shutter Horizontal Skew & Motion Blur Verification
// ============================================================================

TEST(MultiCamOverlapSvgfTest, RollingShutterProducesMeasurableHorizontalSkewOnVerticalPole) {
    VulkanContext ctx;
    PhotorealVulkanRenderer renderer;
    std::vector<PhotorealMeshInput> meshes;
    std::vector<PhotorealInstanceInput> instances;
    std::string err;
    ASSERT_TRUE(InitRendererWithScene(ctx, renderer, meshes, instances, &err)) << err;

    PhotorealEnvConfig env = renderer.Environment();
    env.spp = 2;
    env.enable_denoiser = false;
    ASSERT_TRUE(renderer.SetEnvironment(env, &err)) << err;

    Transform3f pose_start = MakeForwardCameraExtrinsics({0.0f, 0.0f, 1.5f}, 0.0f);
    // Lateral camera motion (+2.2m left) + mild yaw during 30ms row readout.
    Transform3f pose_end = MakeForwardCameraExtrinsics({0.0f, 2.2f, 1.5f}, -6.0f * kPiF / 180.0f);

    auto measure_pole_skew = [&](const PhotorealRenderOutput& out,
                                 double& x_top_out, double& x_bot_out,
                                 uint32_t& top_cnt_out, uint32_t& bot_cnt_out) {
        std::vector<uint32_t> pole_rows;
        for (uint32_t y = 0; y < out.height; ++y) {
            for (uint32_t x = 0; x < out.width; ++x) {
                if (out.instance_ids[static_cast<size_t>(y) * out.width + x] == 40u) {
                    pole_rows.push_back(y);
                    break;
                }
            }
        }
        if (pole_rows.size() < 10) {
            top_cnt_out = 0;
            bot_cnt_out = 0;
            return;
        }
        uint32_t y_min = pole_rows.front();
        uint32_t y_max = pole_rows.back();
        uint32_t band = std::max(3u, (y_max - y_min) / 5u);

        double top_x_sum = 0.0, bot_x_sum = 0.0;
        uint32_t tc = 0, bc = 0;
        for (uint32_t y = y_min; y <= y_min + band && y < out.height; ++y) {
            for (uint32_t x = 0; x < out.width; ++x) {
                if (out.instance_ids[static_cast<size_t>(y) * out.width + x] == 40u) {
                    top_x_sum += static_cast<double>(x);
                    tc++;
                }
            }
        }
        for (uint32_t y = (y_max > band ? y_max - band : 0); y <= y_max && y < out.height; ++y) {
            for (uint32_t x = 0; x < out.width; ++x) {
                if (out.instance_ids[static_cast<size_t>(y) * out.width + x] == 40u) {
                    bot_x_sum += static_cast<double>(x);
                    bc++;
                }
            }
        }
        top_cnt_out = tc;
        bot_cnt_out = bc;
        x_top_out = (tc > 0) ? (top_x_sum / static_cast<double>(tc)) : 0.0;
        x_bot_out = (bc > 0) ? (bot_x_sum / static_cast<double>(bc)) : 0.0;
    };

    PhotorealCameraView view{};
    view.camera_id = "front_shutter";
    view.projection_kind = CameraProjectionKind::kPerspective;
    view.width = 240;
    view.height = 180;
    view.intrinsics = {240, 180, 210.0f, 210.0f, 119.5f, 89.5f, 0.0f};
    view.t_world_cam = pose_start;
    view.enable_svgf = false;
    view.enable_sharc = false;
    view.shutter.t_world_cam_end = pose_end;
    view.shutter.row_readout_time_s = 0.030f;

    // 3A. Global shutter baseline: vertical pole must remain vertical.
    view.shutter.enable_rolling_shutter = false;
    PhotorealRenderOutput out_global{};
    ASSERT_TRUE(renderer.RenderCamera(view, out_global, &err)) << err;
    double gx_top = 0.0, gx_bot = 0.0;
    uint32_t gtc = 0, gbc = 0;
    measure_pole_skew(out_global, gx_top, gx_bot, gtc, gbc);
    ASSERT_GT(gtc, 5u);
    ASSERT_GT(gbc, 5u);
    double global_skew = std::abs(gx_bot - gx_top);
    EXPECT_LT(global_skew, 2.0) << "Global shutter pole must stay vertical! top=" << gx_top << " bot=" << gx_bot;

    // 3B. Rolling shutter enabled: bottom rows read out later -> measurable horizontal skew!
    view.shutter.enable_rolling_shutter = true;
    PhotorealRenderOutput out_rs{};
    ASSERT_TRUE(renderer.RenderCamera(view, out_rs, &err)) << err;
    double rx_top = 0.0, rx_bot = 0.0;
    uint32_t rtc = 0, rbc = 0;
    measure_pole_skew(out_rs, rx_top, rx_bot, rtc, rbc);
    ASSERT_GT(rtc, 5u);
    ASSERT_GT(rbc, 5u);
    double rolling_skew = std::abs(rx_bot - rx_top);
    EXPECT_GT(rolling_skew, 5.0)
        << "Rolling shutter must produce measurable horizontal skew on vertical pole! top="
        << rx_top << " bot=" << rx_bot;
    EXPECT_GT(rolling_skew, global_skew + 4.0);

    // 3C. Motion blur enabled: jittered exposure across SPP samples produces clean finite HDR output.
    env.spp = 4;
    ASSERT_TRUE(renderer.SetEnvironment(env, &err)) << err;
    view.shutter.enable_rolling_shutter = false;
    view.shutter.enable_motion_blur = true;
    view.shutter.exposure_time_s = 0.020f;
    PhotorealRenderOutput out_mb{};
    ASSERT_TRUE(renderer.RenderCamera(view, out_mb, &err)) << err;
    ASSERT_TRUE(out_mb.ok);
    for (const auto& px : out_mb.hdr_color) {
        ASSERT_TRUE(std::isfinite(px.x) && std::isfinite(px.y) && std::isfinite(px.z));
    }
}

// ============================================================================
// 4. Auto-Exposure Convergence from Under-Exposed & Over-Exposed Initial States
// ============================================================================

TEST(MultiCamOverlapSvgfTest, AutoExposureConvergesFromUnderAndOverExposedStarts) {
    VulkanContext ctx;
    PhotorealVulkanRenderer renderer;
    std::vector<PhotorealMeshInput> meshes;
    std::vector<PhotorealInstanceInput> instances;
    std::string err;
    ASSERT_TRUE(InitRendererWithScene(ctx, renderer, meshes, instances, &err)) << err;

    PhotorealCameraView view{};
    view.camera_id = "front_ae";
    view.projection_kind = CameraProjectionKind::kPerspective;
    view.width = 160;
    view.height = 90;
    view.intrinsics = {160, 90, 140.0f, 140.0f, 79.5f, 44.5f, 0.0f};
    view.t_world_cam = MakeForwardCameraExtrinsics({0.0f, -0.5f, 1.45f});
    view.enable_svgf = false;
    view.enable_sharc = false;
    view.shutter.enable_auto_exposure = true;
    view.shutter.ae_target_luma = 0.22f;
    view.shutter.ae_adapt_speed = 0.40f;

    // 4A. Severely under-exposed start (exposure = 0.04) -> converges upward smoothly.
    PhotorealEnvConfig under_env = renderer.Environment();
    under_env.spp = 1;
    under_env.enable_denoiser = false;
    under_env.exposure = 0.04f;
    ASSERT_TRUE(renderer.SetEnvironment(under_env, &err)) << err;

    std::vector<float> under_exps;
    double under_rgb_first = 0.0, under_rgb_last = 0.0;
    for (uint32_t f = 0; f < 7; ++f) {
        view.frame_index = f;
        PhotorealRenderOutput out{};
        ASSERT_TRUE(renderer.RenderCamera(view, out, &err)) << err;
        under_exps.push_back(out.adapted_exposure);
        if (f == 0) under_rgb_first = MeanRgbLuminance(out.encoded_color);
        if (f == 6) under_rgb_last = MeanRgbLuminance(out.encoded_color);
    }
    EXPECT_FLOAT_EQ(under_exps.front(), 0.04f);
    EXPECT_GT(under_exps.back(), under_exps.front() * 3.0f)
        << "AE must ramp up exposure from under-exposed start! first="
        << under_exps.front() << " last=" << under_exps.back();
    EXPECT_GT(under_rgb_last, under_rgb_first + 0.15)
        << "Rendered sRGB brightness must brighten measurably as AE adapts";
    for (size_t i = 1; i < under_exps.size(); ++i) {
        EXPECT_GE(under_exps[i], under_exps[i - 1] - 1e-4f)
            << "AE adaptation from under-exposed should increase monotonically";
    }

    // 4B. Severely over-exposed start (exposure = 8.0) -> converges downward toward same equilibrium!
    PhotorealEnvConfig over_env = under_env;
    over_env.exposure = 8.0f;
    ASSERT_TRUE(renderer.SetEnvironment(over_env, &err)) << err;

    std::vector<float> over_exps;
    double over_rgb_first = 0.0, over_rgb_last = 0.0;
    for (uint32_t f = 0; f < 7; ++f) {
        view.frame_index = f;
        PhotorealRenderOutput out{};
        ASSERT_TRUE(renderer.RenderCamera(view, out, &err)) << err;
        over_exps.push_back(out.adapted_exposure);
        if (f == 0) over_rgb_first = MeanRgbLuminance(out.encoded_color);
        if (f == 6) over_rgb_last = MeanRgbLuminance(out.encoded_color);
    }
    EXPECT_FLOAT_EQ(over_exps.front(), 8.0f);
    EXPECT_LT(over_exps.back(), over_exps.front() * 0.35f)
        << "AE must ramp down exposure from over-exposed start! first="
        << over_exps.front() << " last=" << over_exps.back();
    EXPECT_LT(over_rgb_last, over_rgb_first - 0.15);
    for (size_t i = 1; i < over_exps.size(); ++i) {
        EXPECT_LE(over_exps[i], over_exps[i - 1] + 1e-4f)
            << "AE adaptation from over-exposed should decrease monotonically";
    }

    // Both under-exposed and over-exposed runs should converge near the same equilibrium exposure!
    double eq_ratio = static_cast<double>(over_exps.back()) / std::max<double>(under_exps.back(), 1e-4);
    EXPECT_GT(eq_ratio, 0.55) << "under=" << under_exps.back() << " over=" << over_exps.back();
    EXPECT_LT(eq_ratio, 1.85) << "under=" << under_exps.back() << " over=" << over_exps.back();

    // 4C. Ideal mode (enable_auto_exposure = false): exposure stays pinned strictly to env_.exposure.
    view.shutter.enable_auto_exposure = false;
    PhotorealRenderOutput ideal_out{};
    ASSERT_TRUE(renderer.RenderCamera(view, ideal_out, &err)) << err;
    EXPECT_FLOAT_EQ(ideal_out.adapted_exposure, over_env.exposure);
}

// ============================================================================
// 5. SVGF Moving-Ego Highway Speed (20 m/s @ 30 Hz) Foreground Temporal Accumulation
//    Verifies expected_prev_depth reprojection fixes moving-camera foreground rejection!
// ============================================================================

TEST(MultiCamOverlapSvgfTest, SvgfMovingEgoHighwaySpeedAccumulatesForegroundHistory) {
    VulkanContext ctx;
    PhotorealVulkanRenderer renderer;
    std::vector<PhotorealMeshInput> meshes;
    std::vector<PhotorealInstanceInput> instances;
    std::string err;
    ASSERT_TRUE(InitRendererWithScene(ctx, renderer, meshes, instances, &err)) << err;

    PhotorealEnvConfig env = renderer.Environment();
    env.spp = 1;
    env.max_bounces = 2;
    env.enable_denoiser = false;
    env.enable_bloom = false;
    env.enable_ddgi = false;
    ASSERT_TRUE(renderer.SetEnvironment(env, &err)) << err;

    PhotorealCameraView view{};
    view.camera_id = "highway_front";
    view.projection_kind = CameraProjectionKind::kPerspective;
    view.width = 240;
    view.height = 135;
    view.intrinsics = {240, 135, 200.0f, 200.0f, 119.5f, 67.0f, 0.0f};
    view.enable_svgf = true;
    view.enable_sharc = false;
    view.readback_hdr = true;
    view.readback_depth = true;
    view.readback_ids = true;
    view.readback_svgf_history_len = true;

    // Ego driving forward at 20 m/s @ 30 Hz = 0.6667 m/frame along +X.
    // Foreground road at 6..12 m shifts depth by ~6-11% per frame, which previously failed
    // the 5% relative depth test when comparing prev_depth against curr_depth!
    constexpr float kDxPerFrame = 20.0f / 30.0f;
    Transform3f prev_pose = MakeForwardCameraExtrinsics({0.0f, -0.5f, 1.45f});
    PhotorealRenderOutput last_out{};

    for (uint32_t f = 0; f < 5; ++f) {
        Transform3f curr_pose = MakeForwardCameraExtrinsics({static_cast<float>(f) * kDxPerFrame, -0.5f, 1.45f});
        view.frame_index = f;
        view.t_world_cam = curr_pose;
        view.prev_t_world_cam = prev_pose;
        view.has_prev_pose = (f > 0);
        ASSERT_TRUE(renderer.RenderCamera(view, last_out, &err)) << err;
        ASSERT_TRUE(last_out.ok);
        ASSERT_EQ(last_out.svgf_history_len.size(), static_cast<size_t>(view.width) * view.height);
        prev_pose = curr_pose;
    }

    // Measure foreground road pixels (depth in [5m, 15m], instance_id == 10).
    double hist_sum = 0.0;
    uint32_t fg_road_cnt = 0;
    uint32_t fg_accum_cnt = 0;
    for (size_t i = 0; i < last_out.svgf_history_len.size(); ++i) {
        if (last_out.instance_ids[i] == 10u &&
            last_out.depth_m[i] >= 5.0f && last_out.depth_m[i] <= 15.0f) {
            float hl = last_out.svgf_history_len[i];
            hist_sum += static_cast<double>(hl);
            fg_road_cnt++;
            if (hl > 1.5f) fg_accum_cnt++;
        }
    }
    ASSERT_GT(fg_road_cnt, 1000u);
    double mean_hist = hist_sum / static_cast<double>(fg_road_cnt);
    EXPECT_GT(mean_hist, 2.0)
        << "Moving-ego foreground road must accumulate SVGF history instead of disocclusion-rejecting! mean_hist="
        << mean_hist;
    EXPECT_GT(static_cast<double>(fg_accum_cnt) / static_cast<double>(fg_road_cnt), 0.70)
        << "Expected >70% of foreground road pixels to accumulate temporal history at 20 m/s";
}

// ============================================================================
// 6. SHaRC Tombstone Linear Probing & Zero 11x Over-Aging on Same Timestamp
// ============================================================================

TEST(MultiCamOverlapSvgfTest, SharcTombstoneProbingAndNoElevenXOverAging) {
    VulkanContext ctx;
    PhotorealVulkanRenderer renderer;
    std::vector<PhotorealMeshInput> meshes;
    std::vector<PhotorealInstanceInput> instances;
    std::string err;
    ASSERT_TRUE(InitRendererWithScene(ctx, renderer, meshes, instances, &err)) << err;

    PhotorealEnvConfig env = renderer.Environment();
    env.spp = 2;
    env.max_bounces = 3;
    env.enable_denoiser = false;
    env.enable_bloom = false;
    env.enable_ddgi = false;
    ASSERT_TRUE(renderer.SetEnvironment(env, &err)) << err;

    // 6A. Render 11 cameras individually at the SAME sim_timestamp_ns -> SHaRC Mode 2 aging must run ONCE!
    const uint64_t age_before = renderer.SharcAgeDispatchCount();
    constexpr int64_t kSharedTsNs = 1000000000LL;
    for (int c = 0; c < 11; ++c) {
        PhotorealCameraView v{};
        v.camera_id = "cam_" + std::to_string(c);
        v.width = 96;
        v.height = 54;
        v.intrinsics = {96, 54, 80.0f, 80.0f, 47.5f, 26.5f, 0.0f};
        float yaw = (static_cast<float>(c) - 5.0f) * (10.0f * kPiF / 180.0f);
        v.t_world_cam = MakeForwardCameraExtrinsics({0.0f, 0.0f, 1.5f}, yaw);
        v.enable_svgf = false;
        v.enable_sharc = true;
        v.readback_hdr = false;
        v.readback_depth = false;
        v.readback_normals = false;
        v.readback_ids = false;
        v.sim_timestamp_ns = kSharedTsNs;
        v.has_ego_pos = true;
        v.ego_pos_world = {0.0f, 0.0f, 1.5f};

        PhotorealRenderOutput out{};
        ASSERT_TRUE(renderer.RenderCamera(v, out, &err)) << err;
    }
    EXPECT_EQ(renderer.SharcAgeDispatchCount() - age_before, 1u)
        << "Standalone RenderCamera() across 11 cameras at one timestamp must age SHaRC at most ONCE (not 11x)!";

    // 6B. Tombstone linear probing: after >16 aging frames at a different view pose B,
    //     stale pose A entries must transition to tombstones while pose B entries stay hit-able!
    PhotorealCameraView pose_b_narrow{};
    pose_b_narrow.camera_id = "pose_b_narrow";
    pose_b_narrow.width = 128;
    pose_b_narrow.height = 72;
    pose_b_narrow.intrinsics = {128, 72, 110.0f, 110.0f, 63.5f, 35.5f, 0.0f};
    pose_b_narrow.t_world_cam = MakeForwardCameraExtrinsics({35.0f, 0.0f, 1.5f}, 0.0f);
    pose_b_narrow.enable_svgf = false;
    pose_b_narrow.enable_sharc = true;
    pose_b_narrow.readback_hdr = false;
    pose_b_narrow.readback_depth = false;
    pose_b_narrow.readback_normals = false;
    pose_b_narrow.readback_ids = false;
    pose_b_narrow.has_ego_pos = true;
    pose_b_narrow.ego_pos_world = {35.0f, 0.0f, 1.5f};

    for (int step = 1; step <= 19; ++step) {
        pose_b_narrow.frame_index = static_cast<uint32_t>(step);
        pose_b_narrow.sim_timestamp_ns = kSharedTsNs + static_cast<int64_t>(step) * 33333333LL;
        PhotorealRenderOutput out{};
        ASSERT_TRUE(renderer.RenderCamera(pose_b_narrow, out, &err)) << err;
    }

    uint32_t sharc_occupied = 0, sharc_tombstones = 0;
    ASSERT_TRUE(renderer.ReadbackSharcDebugStats(sharc_occupied, sharc_tombstones));
    EXPECT_GT(sharc_occupied, 0u) << "Active pose B cells must remain resident in SHaRC";
    EXPECT_GT(sharc_tombstones, 0u)
        << "Evicted pose A cells (age > 16) must become tombstones rather than zeroing probe chains";

    // Overlapping wide camera at pose B must still get strong SHaRC cache hits across tombstones!
    PhotorealCameraView pose_b_wide = pose_b_narrow;
    pose_b_wide.camera_id = "pose_b_wide";
    pose_b_wide.intrinsics = {128, 72, 70.0f, 70.0f, 63.5f, 35.5f, 0.0f};
    pose_b_wide.t_world_cam = MakeForwardCameraExtrinsics({35.2f, 0.2f, 1.5f}, 6.0f * kPiF / 180.0f);

    std::vector<PhotorealRenderOutput> suite_outs;
    MultiCamOverlapStats suite_stats{};
    ASSERT_TRUE(renderer.RenderCameraSuite({pose_b_narrow, pose_b_wide}, suite_outs, &suite_stats, &err)) << err;
    EXPECT_GT(suite_stats.sharc_cache_hits, 0u)
        << "SHaRC linear probing must traverse tombstones cleanly and hit live cells";
}

// ============================================================================
// 7. Single-Submission Batched RenderCameraSuite, Zero Steady-State Allocs & Dirty Desc Skip
// ============================================================================

TEST(MultiCamOverlapSvgfTest, BatchedSuiteSingleSubmitZeroSteadyStateAllocsAndDescSkip) {
    VulkanContext ctx;
    PhotorealVulkanRenderer renderer;
    std::vector<PhotorealMeshInput> meshes;
    std::vector<PhotorealInstanceInput> instances;
    std::string err;
    ASSERT_TRUE(InitRendererWithScene(ctx, renderer, meshes, instances, &err)) << err;

    PhotorealEnvConfig env = renderer.Environment();
    env.spp = 1;
    env.max_bounces = 2;
    env.enable_denoiser = true;
    env.enable_bloom = true;
    env.enable_ddgi = true;
    ASSERT_TRUE(renderer.SetEnvironment(env, &err)) << err;

    auto make_cam = [](const std::string& id, float fx, float yaw_deg, PixelFormat fmt) {
        PhotorealCameraView v{};
        v.camera_id = id;
        v.projection_kind = CameraProjectionKind::kPerspective;
        v.width = 128;
        v.height = 72;
        v.intrinsics = {128, 72, fx, fx, 63.5f, 35.5f, 0.0f};
        v.t_world_cam = MakeForwardCameraExtrinsics({0.0f, 0.0f, 1.5f}, yaw_deg * kPiF / 180.0f);
        v.output_format = fmt;
        v.enable_svgf = true;
        v.enable_sharc = true;
        v.has_ego_pos = true;
        v.ego_pos_world = {0.0f, 0.0f, 1.5f};
        v.readback_hdr = false;
        v.readback_depth = false;
        v.readback_normals = false;
        v.readback_ids = false;
        return v;
    };

    std::vector<PhotorealCameraView> views = {
        make_cam("batch_narrow", 180.0f, 0.0f, PixelFormat::kNV12),
        make_cam("batch_wide", 90.0f, 5.0f, PixelFormat::kRGB24),
        make_cam("batch_left", 95.0f, 40.0f, PixelFormat::kNV12),
        make_cam("batch_right", 95.0f, -40.0f, PixelFormat::kYUV420),
    };

    // Frame 0: cold warm-up populates targets pool, temporal states, staging buffers & static descriptors.
    std::vector<PhotorealRenderOutput> outs;
    MultiCamOverlapStats stats{};
    ASSERT_TRUE(renderer.RenderCameraSuite(views, outs, &stats, &err)) << err;
    ASSERT_EQ(outs.size(), 4u);

    // Frame 1: steady-state batched suite MUST execute in 1 single vkQueueSubmit,
    //          with 0 new staging allocations and 0 bindless/static scene descriptor rewrites!
    for (auto& v : views) {
        v.frame_index = 1;
        v.has_prev_pose = true;
        v.prev_t_world_cam = v.t_world_cam;
    }
    const uint64_t submits_before = renderer.BatchSubmitCount();
    const uint64_t allocs_before = renderer.StagingAllocCount();
    const uint64_t scene_desc_before = renderer.SceneDescUpdateCount();
    const uint64_t total_desc_before = renderer.DescriptorUpdateCount();

    ASSERT_TRUE(renderer.RenderCameraSuite(views, outs, &stats, &err)) << err;

    EXPECT_EQ(renderer.BatchSubmitCount() - submits_before, 1u)
        << "4-camera RenderCameraSuite must submit in ONE single vkQueueSubmit!";
    EXPECT_EQ(renderer.StagingAllocCount() - allocs_before, 0u)
        << "Steady-state RenderCameraSuite must perform ZERO staging buffer allocations!";
    EXPECT_EQ(renderer.SceneDescUpdateCount() - scene_desc_before, 0u)
        << "Steady-state RenderCameraSuite must perform ZERO static/bindless scene descriptor writes!";
    EXPECT_EQ(renderer.DescriptorUpdateCount() - total_desc_before, 0u)
        << "Steady-state RenderCameraSuite must perform ZERO vkUpdateDescriptorSets calls!";

    ASSERT_EQ(outs.size(), 4u);
    EXPECT_EQ(outs[0].encoded_color.size(), 128u * 72u * 3u / 2u);
    EXPECT_EQ(outs[1].encoded_color.size(), 128u * 72u * 3u);
    EXPECT_EQ(outs[2].encoded_color.size(), 128u * 72u * 3u / 2u);
    EXPECT_EQ(outs[3].encoded_color.size(), 128u * 72u * 3u / 2u);
    for (const auto& o : outs) {
        EXPECT_TRUE(o.ok);
        EXPECT_GT(o.total_gpu_ms, 0.0)
            << "Every camera in a batched suite must receive valid per-camera GPU hardware timestamps";
    }
}

// ============================================================================
// 8. Wet Asphalt Split Diffuse/Specular SVGF (No 16x Amplification) & YCoCg Anti-Ghosting
// ============================================================================

TEST(MultiCamOverlapSvgfTest, WetAsphaltSplitSpecularNoAmplificationAndYCoCgAntiGhosting) {
    VulkanContext ctx;
    PhotorealVulkanRenderer renderer;
    std::vector<PhotorealMeshInput> meshes;
    std::vector<PhotorealInstanceInput> instances;
    std::string err;
    ASSERT_TRUE(InitRendererWithScene(ctx, renderer, meshes, instances, &err)) << err;

    // 8A. Wet dark asphalt at dusk with bright headlight reflection: split diffuse/specular SVGF
    //     must NOT amplify specular noise 16x by dividing clearcoat by dark asphalt albedo (~0.06).
    PhotorealEnvConfig env = renderer.Environment();
    env.wetness = 0.92f;
    env.sun_irradiance = 0.3f;
    env.hdri_exposure = 0.12f;
    env.spp = 1;
    env.max_bounces = 2;
    env.enable_denoiser = true;
    env.enable_bloom = false;
    env.enable_ddgi = false;
    ASSERT_TRUE(renderer.SetEnvironment(env, &err)) << err;

    renderer.SetAutoGenerateVehicleLights(false);
    PhotorealAnalyticLight spot{};
    spot.position = {14.0f, 0.0f, 2.2f};
    spot.direction = {-0.8f, 0.0f, -0.6f};
    spot.type = AnalyticLightType::kHeadlight;
    spot.color = {1.0f, 0.95f, 0.85f};
    spot.intensity = 120.0f;
    spot.range_m = 45.0f;
    spot.inner_cone_rad = 0.35f;
    spot.outer_cone_rad = 0.70f;
    renderer.SetAnalyticLights({spot});

    PhotorealCameraView view{};
    view.camera_id = "wet_asphalt_cam";
    view.projection_kind = CameraProjectionKind::kPerspective;
    view.width = 160;
    view.height = 96;
    view.intrinsics = {160, 96, 140.0f, 140.0f, 79.5f, 47.5f, 0.0f};
    view.t_world_cam = MakeForwardCameraExtrinsics({0.0f, 0.0f, 1.45f});
    view.output_format = PixelFormat::kRGB24;
    view.enable_svgf = true;
    view.enable_sharc = false;
    view.readback_hdr = true;
    view.readback_ids = true;

    auto road_stats = [](const PhotorealRenderOutput& o, double& out_mean, double& out_max) {
        double sum = 0.0;
        double mx = 0.0;
        size_t cnt = 0;
        for (size_t i = 0; i < o.material_ids.size(); ++i) {
            if (o.material_ids[i] == 1u) {  // Asphalt road
                const Vec4f& c = o.hdr_color[i];
                ASSERT_TRUE(std::isfinite(c.x) && std::isfinite(c.y) && std::isfinite(c.z));
                double lum = 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
                sum += lum;
                mx = std::max(mx, lum);
                cnt++;
            }
        }
        out_mean = (cnt > 0) ? (sum / static_cast<double>(cnt)) : 0.0;
        out_max = mx;
    };

    // Accumulate 4 steady frames with bright light ON.
    PhotorealRenderOutput out_lit{};
    for (uint32_t f = 0; f < 4u; ++f) {
        view.frame_index = f;
        view.has_prev_pose = (f > 0u);
        view.prev_t_world_cam = view.t_world_cam;
        ASSERT_TRUE(renderer.RenderCamera(view, out_lit, &err)) << err;
    }
    double lit_mean = 0.0, lit_max = 0.0;
    road_stats(out_lit, lit_mean, lit_max);
    EXPECT_GT(lit_mean, 0.01) << "Wet asphalt should reflect the spotlight";
    EXPECT_LT(lit_max, 80.0) << "Split specular SVGF must prevent 16x dark-albedo amplification spikes";

    // 8B. Dynamic light turns OFF abruptly: YCoCg 3x3 neighborhood variance clamping must suppress
    //     stale bright history rapidly (no multi-frame ghosting!).
    renderer.ClearAnalyticLights();
    env.sun_irradiance = 0.0f;
    env.hdri_exposure = 0.01f;
    ASSERT_TRUE(renderer.SetEnvironment(env, &err)) << err;

    PhotorealRenderOutput out_off1{}, out_off2{};
    view.frame_index = 4u;
    view.has_prev_pose = true;
    view.prev_t_world_cam = view.t_world_cam;
    ASSERT_TRUE(renderer.RenderCamera(view, out_off1, &err)) << err;

    view.frame_index = 5u;
    ASSERT_TRUE(renderer.RenderCamera(view, out_off2, &err)) << err;

    double off1_mean = 0.0, off1_max = 0.0;
    double off2_mean = 0.0, off2_max = 0.0;
    road_stats(out_off1, off1_mean, off1_max);
    road_stats(out_off2, off2_mean, off2_max);
    EXPECT_LT(off2_mean, lit_mean * 0.25 + 0.01)
        << "YCoCg variance clamping must clear stale dynamic-light ghosting within 2 frames! "
        << "lit=" << lit_mean << " off1=" << off1_mean << " off2=" << off2_mean;
}

// ============================================================================
// 9. Dynamic Moving Object Rolling Shutter Skew & Per-Row Unit Contract Fix
// ============================================================================

TEST(MultiCamOverlapSvgfTest, DynamicMovingObjectRollingShutterSkewAndUnitContract) {
    VulkanContext ctx;
    PhotorealVulkanRenderer renderer;
    std::vector<PhotorealMeshInput> meshes;
    std::vector<PhotorealInstanceInput> instances;
    std::string err;
    ASSERT_TRUE(InitRendererWithScene(ctx, renderer, meshes, instances, &err)) << err;

    // Add a tall vertical pole directly ahead of a STATIONARY camera, moving laterally at 45 m/s!
    meshes.push_back({60u, MakeBoxMesh({-0.20f, -0.20f, 0.0f}, {0.20f, 0.20f, 6.0f},
                                       11u, SemanticClassId::kBuilding)});
    PhotorealInstanceInput moving_pole{};
    moving_pole.mesh_id = 60u;
    moving_pole.instance_id = 60u;
    moving_pole.transform = Transform3f{{12.0f, 0.0f, 0.0f}, Quatf::Identity()};
    moving_pole.linear_velocity_mps = {0.0f, 45.0f, 0.0f};  // High lateral speed across sensor
    instances.push_back(moving_pole);
    ASSERT_TRUE(renderer.UploadSceneMeshesAndInstances(meshes, instances, &err)) << err;

    PhotorealEnvConfig env = renderer.Environment();
    env.spp = 1;
    env.max_bounces = 1;
    env.enable_denoiser = false;
    env.enable_ddgi = false;
    ASSERT_TRUE(renderer.SetEnvironment(env, &err)) << err;

    auto measure_pole_skew = [](const PhotorealRenderOutput& out,
                                double& x_top_out, double& x_bot_out,
                                uint32_t& top_cnt_out, uint32_t& bot_cnt_out) {
        std::vector<uint32_t> pole_rows;
        for (uint32_t y = 0; y < out.height; ++y) {
            for (uint32_t x = 0; x < out.width; ++x) {
                if (out.instance_ids[static_cast<size_t>(y) * out.width + x] == 60u) {
                    pole_rows.push_back(y);
                    break;
                }
            }
        }
        if (pole_rows.size() < 20) {
            top_cnt_out = bot_cnt_out = 0;
            return;
        }
        uint32_t y_min = pole_rows.front();
        uint32_t y_max = pole_rows.back();
        uint32_t band = std::max(3u, (y_max - y_min) / 5u);
        double top_sum = 0.0, bot_sum = 0.0;
        uint32_t tc = 0, bc = 0;
        for (uint32_t y = y_min; y <= y_min + band && y < out.height; ++y) {
            for (uint32_t x = 0; x < out.width; ++x) {
                if (out.instance_ids[static_cast<size_t>(y) * out.width + x] == 60u) {
                    top_sum += static_cast<double>(x);
                    tc++;
                }
            }
        }
        for (uint32_t y = (y_max > band ? y_max - band : 0); y <= y_max && y < out.height; ++y) {
            for (uint32_t x = 0; x < out.width; ++x) {
                if (out.instance_ids[static_cast<size_t>(y) * out.width + x] == 60u) {
                    bot_sum += static_cast<double>(x);
                    bc++;
                }
            }
        }
        top_cnt_out = tc;
        bot_cnt_out = bc;
        x_top_out = (tc > 0) ? (top_sum / static_cast<double>(tc)) : 0.0;
        x_bot_out = (bc > 0) ? (bot_sum / static_cast<double>(bc)) : 0.0;
    };

    PhotorealCameraView view{};
    view.camera_id = "dyn_rs_cam";
    view.projection_kind = CameraProjectionKind::kPerspective;
    view.width = 240;
    view.height = 180;
    view.intrinsics = {240, 180, 210.0f, 210.0f, 119.5f, 89.5f, 0.0f};
    // Camera is completely STATIONARY (t_world_cam == t_world_cam_end); ONLY the object moves!
    view.t_world_cam = MakeForwardCameraExtrinsics({0.0f, 0.0f, 1.8f});
    view.shutter.t_world_cam_end = view.t_world_cam;
    // Realistic per-row readout time: 160 us/row * 180 rows = 28.8 ms total readout!
    // Before the unit contract fix, 160e-6 / (1/30) = 0.0048 attenuated skew by ~200x!
    view.shutter.row_readout_time_s = 160e-6f;
    view.shutter.frame_duration_s = 1.0f / 30.0f;
    view.enable_svgf = false;
    view.enable_sharc = false;
    view.readback_ids = true;

    // 9A. Global shutter: stationary camera + moving object at t=0 remains vertical.
    view.shutter.enable_rolling_shutter = false;
    PhotorealRenderOutput out_gs{};
    ASSERT_TRUE(renderer.RenderCamera(view, out_gs, &err)) << err;
    double gx_top = 0.0, gx_bot = 0.0;
    uint32_t gtc = 0, gbc = 0;
    measure_pole_skew(out_gs, gx_top, gx_bot, gtc, gbc);
    ASSERT_GT(gtc, 5u);
    ASSERT_GT(gbc, 5u);
    const double gs_skew = std::abs(gx_bot - gx_top);
    EXPECT_LT(gs_skew, 2.0) << "Global shutter pole must stay vertical";

    // 9B. Rolling shutter with per-row 160 us readout time: moving object MUST skew visibly!
    view.shutter.enable_rolling_shutter = true;
    PhotorealRenderOutput out_rs{};
    ASSERT_TRUE(renderer.RenderCamera(view, out_rs, &err)) << err;
    double rx_top = 0.0, rx_bot = 0.0;
    uint32_t rtc = 0, rbc = 0;
    measure_pole_skew(out_rs, rx_top, rx_bot, rtc, rbc);
    ASSERT_GT(rtc, 5u);
    ASSERT_GT(rbc, 5u);
    const double rs_skew = std::abs(rx_bot - rx_top);
    EXPECT_GT(rs_skew, 3.5)
        << "Dynamic moving object under rolling shutter (per-row 160 us) must produce visible skew "
        << "without 1000x unit attenuation! top=" << rx_top << " bot=" << rx_bot;
    EXPECT_GT(rs_skew, gs_skew + 2.5);
}

// ============================================================================
// 10. Fused Single-Submit (TLAS + DDGI + Multi-Camera Suite) & Pooled Readback
// ============================================================================

TEST(MultiCamOverlapSvgfTest, FusedSingleSubmitTlasDdgiSuiteAndPooledReadback) {
    VulkanContext ctx;
    PhotorealVulkanRenderer renderer;
    std::vector<PhotorealMeshInput> meshes;
    std::vector<PhotorealInstanceInput> instances;
    std::string err;
    ASSERT_TRUE(InitRendererWithScene(ctx, renderer, meshes, instances, &err)) << err;

    PhotorealEnvConfig env = renderer.Environment();
    env.spp = 1;
    env.max_bounces = 1;
    env.enable_denoiser = true;
    env.enable_ddgi = true;
    env.ddgi_rays_per_probe = 8;
    ASSERT_TRUE(renderer.SetEnvironment(env, &err)) << err;

    auto make_views = [](float ego_x, uint32_t frame_idx, bool pooled) {
        std::vector<PhotorealCameraView> views(6);
        const std::array<float, 6> yaws = {0.0f, 0.35f, -0.35f, 1.0f, -1.0f, 3.14f};
        for (size_t i = 0; i < views.size(); ++i) {
            auto& v = views[i];
            v.camera_id = "fused_cam_" + std::to_string(i);
            v.projection_kind = CameraProjectionKind::kPerspective;
            v.width = 160;
            v.height = 96;
            v.intrinsics = {160, 96, 140.0f, 140.0f, 79.5f, 47.5f, 0.0f};
            Quatf yaw_q = Quatf::FromAxisAngle({0.0f, 0.0f, 1.0f}, yaws[i]);
            v.t_world_cam = Transform3f{{ego_x, 0.0f, 1.6f}, yaw_q * MakeForwardCameraExtrinsics({}).rotation};
            v.output_format = PixelFormat::kRGB24;
            v.frame_index = frame_idx;
            v.readback_hdr = false;
            v.readback_depth = false;
            v.readback_normals = false;
            v.readback_ids = false;
            v.enable_svgf = true;
            v.enable_sharc = true;
            v.has_ego_pos = true;
            v.ego_pos_world = {ego_x, 0.0f, 0.0f};
            v.use_pooled_color_buffer = pooled;
        }
        return views;
    };

    // Warmup frame 0: deferred TLAS + initial DDGI + 6 cameras must execute in ONE vkQueueSubmit!
    {
        instances.back().transform.translation.x += 0.5f;
        instances.back().linear_velocity_mps = {12.0f, 0.0f, 0.0f};
        const uint64_t submits_before = renderer.TotalQueueSubmitCount();
        const uint64_t tlas_upd_before = renderer.TlasUpdateCount();
        const uint64_t ddgi_before = renderer.DdgiUpdateCount();

        ASSERT_TRUE(renderer.UpdateInstances(instances, &err, /*defer_gpu_build=*/true)) << err;
        EXPECT_TRUE(renderer.HasPendingTlasBuild());
        EXPECT_EQ(renderer.TotalQueueSubmitCount(), submits_before)
            << "Deferred UpdateInstances must NOT submit a standalone command buffer";

        auto views0 = make_views(0.0f, 0u, /*pooled=*/true);
        std::vector<PhotorealRenderOutput> outs0;
        MultiCamOverlapStats stats0{};
        ASSERT_TRUE(renderer.RenderCameraSuite(views0, outs0, &stats0, &err)) << err;

        EXPECT_FALSE(renderer.HasPendingTlasBuild());
        EXPECT_EQ(renderer.TotalQueueSubmitCount(), submits_before + 1u)
            << "Fused [TLAS + DDGI + SHaRC + 6-Camera Suite] must execute in EXACTLY ONE vkQueueSubmit!";
        EXPECT_EQ(renderer.TlasUpdateCount(), tlas_upd_before + 1u);
        EXPECT_EQ(renderer.DdgiUpdateCount(), ddgi_before + 1u);
        ASSERT_EQ(outs0.size(), 6u);
        for (const auto& o : outs0) {
            EXPECT_TRUE(o.ok);
            EXPECT_NE(o.pooled_encoded_color, nullptr);
            EXPECT_EQ(o.ColorSize(), 160u * 96u * 3u);
            EXPECT_TRUE(o.encoded_color.empty());
        }
        // outs0 goes out of scope here -> returns all 6 pre-faulted buffers back to HostColorBufferPool!
    }

    // Steady-state frame 1: move ego by 3.5 m (triggers BOTH TLAS update AND DDGI scroll update!)
    // and verify 100% pool reuse (6 pool hits, 0 new misses) + 1 single vkQueueSubmit!
    {
        instances.back().transform.translation.x += 0.5f;
        const uint64_t submits_before = renderer.TotalQueueSubmitCount();
        const uint64_t tlas_upd_before = renderer.TlasUpdateCount();
        const uint64_t ddgi_before = renderer.DdgiUpdateCount();
        const uint64_t pool_hits_before = renderer.HostColorPoolHits();
        const uint64_t pool_misses_before = renderer.HostColorPoolMisses();

        ASSERT_TRUE(renderer.UpdateInstances(instances, &err, /*defer_gpu_build=*/true)) << err;
        auto views1 = make_views(3.5f, 1u, /*pooled=*/true);
        std::vector<PhotorealRenderOutput> outs1;
        MultiCamOverlapStats stats1{};
        ASSERT_TRUE(renderer.RenderCameraSuite(views1, outs1, &stats1, &err)) << err;

        EXPECT_EQ(renderer.TotalQueueSubmitCount(), submits_before + 1u)
            << "Steady-state fused [TLAS update + DDGI update + 6-cam suite] must be 1 submit!";
        EXPECT_EQ(renderer.TlasUpdateCount(), tlas_upd_before + 1u);
        EXPECT_EQ(renderer.DdgiUpdateCount(), ddgi_before + 1u);
        EXPECT_EQ(renderer.HostColorPoolHits() - pool_hits_before, 6u)
            << "All 6 cameras in steady state must hit HostColorBufferPool (0 fresh page faults)";
        EXPECT_EQ(renderer.HostColorPoolMisses(), pool_misses_before);
        for (const auto& o : outs1) {
            EXPECT_TRUE(o.ok);
            EXPECT_EQ(o.ColorSize(), 160u * 96u * 3u);
        }
    }
}

// ============================================================================
// 11. Zero-Readback OPAQUE_FD Export & Shared RenderTargets VRAM Boundedness
// ============================================================================

TEST(MultiCamOverlapSvgfTest, SkipHostReadbackOpaqueFdExportAndSharedRenderTargetsVram) {
    VulkanContext ctx;
    PhotorealVulkanRenderer renderer;
    std::vector<PhotorealMeshInput> meshes;
    std::vector<PhotorealInstanceInput> instances;
    std::string err;
    ASSERT_TRUE(InitRendererWithScene(ctx, renderer, meshes, instances, &err)) << err;

    PhotorealEnvConfig env = renderer.Environment();
    env.spp = 1;
    env.max_bounces = 1;
    env.enable_denoiser = false;
    env.enable_ddgi = false;
    ASSERT_TRUE(renderer.SetEnvironment(env, &err)) << err;

    // 11A. 11-camera Config C topology shares transient RenderTargets by (width, height),
    // keeping kRenderTargets strictly bounded instead of multiplying 11x.
    std::vector<PhotorealCameraView> cfgc_views(11);
    for (size_t i = 0; i < 11u; ++i) {
        auto& v = cfgc_views[i];
        v.camera_id = "cfgc_cam_" + std::to_string(i);
        v.projection_kind = CameraProjectionKind::kPerspective;
        v.width = 160;
        v.height = 96;
        v.intrinsics = {160, 96, 140.0f, 140.0f, 79.5f, 47.5f, 0.0f};
        v.t_world_cam = MakeForwardCameraExtrinsics({0.0f, 0.0f, 1.6f});
        v.output_format = PixelFormat::kNV12;
        v.readback_hdr = false;
        v.readback_depth = false;
        v.readback_normals = false;
        v.readback_ids = false;
        v.enable_svgf = true;
        v.enable_sharc = true;
        v.use_pooled_color_buffer = true;
    }
    std::vector<PhotorealRenderOutput> cfgc_outs;
    ASSERT_TRUE(renderer.RenderCameraSuite(cfgc_views, cfgc_outs, nullptr, &err)) << err;
    const VramStats vram = ctx.VramTracker().Snapshot();
    const uint64_t rt_bytes = vram.categories[static_cast<size_t>(VramCategory::kRenderTargets)].current_bytes;
    // Single 160x96 RenderTargets slot is < 4 MiB; 11 unshared slots would be > 15 MiB.
    EXPECT_LT(rt_bytes, 6u * 1024u * 1024u)
        << "11 same-resolution cameras must share transient RenderTargets (got " << rt_bytes << " B)";

    // 11B. Pure-GPU OPAQUE_FD export with skip_host_readback == true skips PCIe staging copy.
    if (ctx.IsExternalMemoryFdEnabled()) {
        int hook_fd = -1;
        VkDeviceSize hook_bytes = 0;
        renderer.SetExternalExportHook([&](const ExternalExportBufferInfo& info) {
            hook_fd = info.opaque_fd;
            hook_bytes = info.size_bytes;
        });

        PhotorealCameraView exp_v = cfgc_views[0];
        exp_v.camera_id = "zero_readback_cam";
        exp_v.output_format = PixelFormat::kRGB24;
        exp_v.enable_external_memory_export = true;
        exp_v.skip_host_readback = true;

        PhotorealRenderOutput exp_out{};
        ASSERT_TRUE(renderer.RenderCamera(exp_v, exp_out, &err)) << err;
        EXPECT_TRUE(exp_out.ok);
        EXPECT_GE(exp_out.exported_packed_fd, 0);
        EXPECT_EQ(hook_fd, exp_out.exported_packed_fd);
        EXPECT_EQ(hook_bytes, 160u * 96u * 3u);
        EXPECT_EQ(exp_out.ColorSize(), 0u)
            << "skip_host_readback=true with active OPAQUE_FD export must skip host color readback";

        struct stat st{};
        EXPECT_EQ(::fstat(exp_out.exported_packed_fd, &st), 0);
        renderer.SetExternalExportHook({});
    }
}

}  // namespace
}  // namespace gs
