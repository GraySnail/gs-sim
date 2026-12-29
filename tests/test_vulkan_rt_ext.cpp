#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "engine/assets/mesh_asset.hpp"
#include "engine/core/math/math_types.hpp"
#include "engine/renderer/camera_suite_benchmark.hpp"
#include "engine/renderer/raster/multiview_pass.hpp"
#include "engine/renderer/raytracing/vulkan_rt_pipeline.hpp"
#include "engine/rhi/vulkan/vulkan_context.hpp"
#include "engine/rhi/vulkan/vulkan_external_interop.hpp"
#include "sensors/camera/distortion/ray_lut.hpp"
#include "sensors/camera/models/camera_models.hpp"

namespace gs {
namespace {

MeshGeometry MakeAxisAlignedBox(const Vec3f& mn, const Vec3f& mx) {
    MeshGeometry g;
    auto add_quad = [&](Vec3f p0, Vec3f p1, Vec3f p2, Vec3f p3, Vec3f n) {
        uint32_t base = static_cast<uint32_t>(g.vertices.size());
        g.vertices.push_back({p0, n, {0.0f, 0.0f}});
        g.vertices.push_back({p1, n, {1.0f, 0.0f}});
        g.vertices.push_back({p2, n, {1.0f, 1.0f}});
        g.vertices.push_back({p3, n, {0.0f, 1.0f}});
        g.indices.insert(g.indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
        PrimitiveMapping pm{};
        pm.material_id = 1;
        pm.semantic_class_id = SemanticClassId::kVehicle;
        g.primitive_mappings.push_back(pm);
        g.primitive_mappings.push_back(pm);
    };

    // +Z top, -Z bottom
    add_quad({mn.x, mn.y, mx.z}, {mx.x, mn.y, mx.z}, {mx.x, mx.y, mx.z}, {mn.x, mx.y, mx.z}, {0, 0, 1});
    add_quad({mn.x, mx.y, mn.z}, {mx.x, mx.y, mn.z}, {mx.x, mn.y, mn.z}, {mn.x, mn.y, mn.z}, {0, 0, -1});
    // +X front, -X back
    add_quad({mx.x, mn.y, mn.z}, {mx.x, mx.y, mn.z}, {mx.x, mx.y, mx.z}, {mx.x, mn.y, mx.z}, {1, 0, 0});
    add_quad({mn.x, mx.y, mn.z}, {mn.x, mn.y, mn.z}, {mn.x, mn.y, mx.z}, {mn.x, mx.y, mx.z}, {-1, 0, 0});
    // +Y left, -Y right
    add_quad({mx.x, mx.y, mn.z}, {mn.x, mx.y, mn.z}, {mn.x, mx.y, mx.z}, {mx.x, mx.y, mx.z}, {0, 1, 0});
    add_quad({mn.x, mn.y, mn.z}, {mx.x, mn.y, mn.z}, {mx.x, mn.y, mx.z}, {mn.x, mn.y, mx.z}, {0, -1, 0});

    g.RecomputeBounds();
    return g;
}

// ============================================================================
// 1. REAL Vulkan 1.3 BLAS/TLAS + GL_EXT_ray_query (Fisheye + Reflection + Shadow + Dynamic TLAS)
// ============================================================================

TEST(VulkanRtExtTest, RealHardwareRtBlasTlasFisheyeReflectionShadowAndDynamicUpdate) {
    VulkanContext ctx;
    VulkanContextConfig cfg{};
    cfg.app_name = "gs_rt_ext_test";
    cfg.require_hardware_rt = true;
    cfg.require_timeline_semaphore = true;
    cfg.require_multiview = true;
    cfg.require_external_memory_fd = true;

    VulkanInitResult init = ctx.Initialize(cfg);
    ASSERT_TRUE(init.ok) << init.message;
    ASSERT_TRUE(ctx.IsAccelerationStructureEnabled());
    ASSERT_TRUE(ctx.IsRayQueryEnabled());
    ASSERT_NE(ctx.ExtFunctions().vkCreateAccelerationStructureKHR, nullptr);
    ASSERT_NE(ctx.ExtFunctions().vkCmdBuildAccelerationStructuresKHR, nullptr);
    ASSERT_NE(ctx.ExtFunctions().vkGetAccelerationStructureDeviceAddressKHR, nullptr);
    ASSERT_NE(ctx.ExtFunctions().vkGetBufferDeviceAddress, nullptr);
    ASSERT_NE(ctx.ExtFunctions().vkGetMemoryFdKHR, nullptr);

    VulkanRtPipeline rt;
    std::string err;
    ASSERT_TRUE(rt.Initialize(ctx, "", &err)) << err;

    // Build 3 static BLASes with compaction size query: ground slab, target box, overhead occluder.
    MeshGeometry ground_geom = MakeAxisAlignedBox({-20.0f, -20.0f, -0.2f}, {30.0f, 20.0f, 0.0f});
    MeshGeometry target_geom = MakeAxisAlignedBox({-1.0f, -1.5f, 0.0f}, {1.0f, 1.5f, 2.2f});
    MeshGeometry occluder_geom = MakeAxisAlignedBox({-2.0f, -2.5f, 0.0f}, {2.0f, 2.5f, 0.4f});

    RtBlasInfo blas_ground{}, blas_target{}, blas_occ{};
    ASSERT_TRUE(rt.BuildBlas(1, ground_geom, true, &blas_ground, &err)) << err;
    ASSERT_TRUE(rt.BuildBlas(2, target_geom, true, &blas_target, &err)) << err;
    ASSERT_TRUE(rt.BuildBlas(3, occluder_geom, true, &blas_occ, &err)) << err;
    EXPECT_EQ(rt.BlasBuildCount(), 3u);
    EXPECT_NE(blas_ground.device_address, 0u);
    EXPECT_NE(blas_target.device_address, 0u);
    EXPECT_GT(blas_ground.uncompacted_bytes, 0u);
    EXPECT_GT(blas_ground.compacted_bytes, 0u);

    // Build TLAS with:
    // - Reflective ground (custom_id = 10)
    // - Bright red target box at x=8m (custom_id = 20)
    // - Overhead sun occluder canopy at x=4.5m, y=0m, z=4.0m (custom_id = 30) casting shadow on ground!
    std::vector<RtInstanceDesc> instances(3);
    instances[0].mesh_id = 1;
    instances[0].custom_id = 10;
    instances[0].mask = RtProxyMask::kAll;
    instances[0].transform = Transform3f::Identity();
    instances[0].base_color = {0.35f, 0.35f, 0.38f};
    instances[0].roughness = 0.25f;
    instances[0].reflectivity = 0.55f;
    instances[0].material_id = 1;

    instances[1].mesh_id = 2;
    instances[1].custom_id = 20;
    instances[1].mask = RtProxyMask::kAll;
    instances[1].transform = Transform3f{{8.0f, 0.0f, 0.0f}, Quatf::Identity()};
    instances[1].base_color = {0.95f, 0.15f, 0.10f};
    instances[1].roughness = 0.2f;
    instances[1].reflectivity = 0.15f;
    instances[1].material_id = 2;

    instances[2].mesh_id = 3;
    instances[2].custom_id = 30;
    instances[2].mask = RtProxyMask::kAll;
    instances[2].transform = Transform3f{{4.5f, 0.0f, 3.5f}, Quatf::Identity()};
    instances[2].base_color = {0.2f, 0.4f, 0.85f};
    instances[2].roughness = 0.6f;
    instances[2].reflectivity = 0.0f;
    instances[2].material_id = 3;

    double tlas_build_ms = 0.0;
    ASSERT_TRUE(rt.BuildOrUpdateTlas(instances, false, &tlas_build_ms, &err)) << err;
    EXPECT_EQ(rt.TlasBuildCount(), 1u);
    EXPECT_EQ(rt.TlasUpdateCount(), 0u);
    EXPECT_EQ(rt.BlasBuildCount(), 3u);

    // Build 190-deg OpenCV Fisheye RayDirectionLut.
    OpenCvFisheyeParams fp{};
    fp.intrinsics = {160, 120, 44.0f, 44.0f, 79.5f, 59.5f, 0.0f};
    fp.k1 = -0.02f;
    fp.k2 = 0.004f;
    fp.max_fov_rad = 190.0f * kPiF / 180.0f;
    OpenCvFisheyeCameraModel fisheye(fp);

    RayLutCache lut_cache;
    auto lut = lut_cache.GetOrBuild(RayLutKey::FromOpenCvFisheye(fisheye), fisheye);
    ASSERT_NE(lut, nullptr);

    RtFisheyeRequest req{};
    req.ray_lut = lut;
    req.t_world_cam = MakeForwardCameraExtrinsics({0.0f, 0.0f, 1.4f});
    req.sun_dir = Vec3f{0.0f, 0.0f, 1.0f};  // Directly overhead sun so canopy at (4.5,0,3.5) casts crisp shadow below!
    req.sun_irradiance = 4.0f;
    req.enable_shadows = true;
    req.enable_reflections = true;

    RtFisheyeResult res1{};
    ASSERT_TRUE(rt.TraceFisheye(req, res1, &err)) << err;
    ASSERT_EQ(res1.pixels.size(), 160u * 120u);

    uint32_t non_black = 0;
    uint32_t ground_lit = 0, ground_shadowed = 0;
    double ground_lit_lum = 0.0, ground_shadow_lum = 0.0;
    uint32_t refl_hits_on_ground = 0;
    uint32_t target_hits_1 = 0;
    double target_dist_sum_1 = 0.0;

    for (const auto& px : res1.pixels) {
        double lum = 0.2126 * px.hdr_color.x + 0.7152 * px.hdr_color.y + 0.0722 * px.hdr_color.z;
        if (lum > 0.03) non_black++;
        if (px.instance_custom_id == 10u) {
            if (px.reflection_hit && px.reflection_custom_id != 0u) {
                refl_hits_on_ground++;
            }
            // Compare shadow darkening on pixels without reflection hit for pure shadow contrast.
            if (!px.reflection_hit) {
                if (px.shadow_visibility > 0.5f) {
                    ground_lit++;
                    ground_lit_lum += lum;
                } else {
                    ground_shadowed++;
                    ground_shadow_lum += lum;
                }
            }
        } else if (px.instance_custom_id == 20u) {
            target_hits_1++;
            target_dist_sum_1 += px.hit_distance;
        }
    }

    EXPECT_GT(non_black, 3000u);
    EXPECT_GT(ground_lit, 200u);
    EXPECT_GT(ground_shadowed, 50u);
    EXPECT_GT(refl_hits_on_ground, 20u);
    ASSERT_GT(target_hits_1, 30u);

    // Shadowed ground pixels MUST be measurably darker than sun-lit ground pixels!
    double mean_lit = ground_lit_lum / static_cast<double>(ground_lit);
    double mean_sh = ground_shadow_lum / static_cast<double>(ground_shadowed);
    EXPECT_LT(mean_sh, mean_lit * 0.70);

    // Verify 1-bounce reflections measurably change reflected ground pixels vs reflections disabled.
    RtFisheyeRequest req_no_refl = req;
    req_no_refl.enable_reflections = false;
    RtFisheyeResult res_no_refl{};
    ASSERT_TRUE(rt.TraceFisheye(req_no_refl, res_no_refl, &err)) << err;
    uint32_t refl_changed_px = 0;
    for (size_t i = 0; i < res1.pixels.size(); ++i) {
        if (res1.pixels[i].instance_custom_id == 10u && res1.pixels[i].reflection_hit) {
            float diff = std::abs(res1.pixels[i].hdr_color.x - res_no_refl.pixels[i].hdr_color.x) +
                         std::abs(res1.pixels[i].hdr_color.y - res_no_refl.pixels[i].hdr_color.y) +
                         std::abs(res1.pixels[i].hdr_color.z - res_no_refl.pixels[i].hdr_color.z);
            if (diff > 0.02f) refl_changed_px++;
        }
    }
    EXPECT_GT(refl_changed_px, 15u);

    // Dynamic TLAS transform update WITHOUT rebuilding any static BLAS!
    // Move target box from x=8.0m -> x=12.0m (+4.0m farther away).
    instances[1].transform.translation.x = 12.0f;
    double tlas_update_ms = 0.0;
    ASSERT_TRUE(rt.BuildOrUpdateTlas(instances, /*prefer_in_place_update=*/true, &tlas_update_ms, &err)) << err;
    EXPECT_EQ(rt.BlasBuildCount(), 3u) << "Static BLAS must NOT be rebuilt on dynamic TLAS update!";
    EXPECT_EQ(rt.TlasBuildCount(), 1u);
    EXPECT_EQ(rt.TlasUpdateCount(), 1u);

    RtFisheyeResult res2{};
    ASSERT_TRUE(rt.TraceFisheye(req, res2, &err)) << err;
    uint32_t target_hits_2 = 0;
    double target_dist_sum_2 = 0.0;
    for (const auto& px : res2.pixels) {
        if (px.instance_custom_id == 20u) {
            target_hits_2++;
            target_dist_sum_2 += px.hit_distance;
        }
    }
    ASSERT_GT(target_hits_2, 15u);
    double mean_dist_1 = target_dist_sum_1 / static_cast<double>(target_hits_1);
    double mean_dist_2 = target_dist_sum_2 / static_cast<double>(target_hits_2);
    EXPECT_NEAR(mean_dist_2 - mean_dist_1, 4.0, 0.5);
}

// ============================================================================
// 2. REAL Vulkan GL_EXT_ray_query Batch LiDAR Ranging + Proxy Mask Filtering
// ============================================================================

TEST(VulkanRtExtTest, RealHardwareRtBatchLidarRangingAndProxyMaskFiltering) {
    VulkanContext ctx;
    VulkanContextConfig cfg{};
    cfg.require_hardware_rt = true;
    ASSERT_TRUE(ctx.Initialize(cfg).ok);

    VulkanRtPipeline rt;
    std::string err;
    ASSERT_TRUE(rt.Initialize(ctx, "", &err)) << err;

    MeshGeometry unit_box = MakeAxisAlignedBox({0.0f, -1.0f, 0.0f}, {1.0f, 1.0f, 2.0f});
    ASSERT_TRUE(rt.BuildBlas(10, unit_box, true, nullptr, &err)) << err;
    ASSERT_EQ(rt.BlasBuildCount(), 1u);

    // Three instances along +X with distinct hardware TLAS masks & custom IDs:
    // - Visual-only proxy at x in [5, 6], custom_id = 101, mask = kVisual
    // - Shadow-only proxy at x in [7, 8], custom_id = 303, mask = kShadow
    // - Ranging proxy at x in [10, 11], custom_id = 202, mask = kRanging
    std::vector<RtInstanceDesc> instances(3);
    instances[0].mesh_id = 10;
    instances[0].custom_id = 101;
    instances[0].mask = RtProxyMask::kVisual;
    instances[0].transform = Transform3f{{5.0f, 0.0f, 0.0f}, Quatf::Identity()};

    instances[1].mesh_id = 10;
    instances[1].custom_id = 303;
    instances[1].mask = RtProxyMask::kShadow;
    instances[1].transform = Transform3f{{7.0f, 0.0f, 0.0f}, Quatf::Identity()};

    instances[2].mesh_id = 10;
    instances[2].custom_id = 202;
    instances[2].mask = RtProxyMask::kRanging;
    instances[2].transform = Transform3f{{10.0f, 0.0f, 0.0f}, Quatf::Identity()};

    ASSERT_TRUE(rt.BuildOrUpdateTlas(instances, false, nullptr, &err)) << err;

    // 4 rays from (0,0,1) along +X with different proxy masks + 1 miss ray along -X.
    std::vector<RtBatchRayQuery> queries(5);
    for (auto& q : queries) {
        q.origin = {0.0f, 0.0f, 1.0f};
        q.direction = {1.0f, 0.0f, 0.0f};
        q.t_min = 0.01f;
        q.t_max = 100.0f;
    }
    queries[0].cull_mask = RtProxyMask::kVisual;
    queries[1].cull_mask = RtProxyMask::kShadow;
    queries[2].cull_mask = RtProxyMask::kRanging;
    queries[3].cull_mask = RtProxyMask::kReflection;  // No reflection proxy present -> must miss!
    queries[4].direction = {-1.0f, 0.0f, 0.0f};       // Pointing away -> must miss!
    queries[4].cull_mask = RtProxyMask::kAll;

    std::vector<RtBatchRayHit> hits;
    double gpu_ms = 0.0;
    ASSERT_TRUE(rt.TraceBatchRays(queries, RtProxyMask::kAll, hits, &gpu_ms, &err)) << err;
    ASSERT_EQ(hits.size(), 5u);

    // Visual ray -> custom_id 101 at distance 5.0m, normal (-1, 0, 0).
    EXPECT_TRUE(hits[0].hit);
    EXPECT_EQ(hits[0].instance_custom_id, 101u);
    EXPECT_NEAR(hits[0].distance, 5.0f, 1e-3f);
    EXPECT_NEAR(hits[0].world_normal.x, -1.0f, 1e-3f);

    // Shadow ray -> custom_id 303 at distance 7.0m.
    EXPECT_TRUE(hits[1].hit);
    EXPECT_EQ(hits[1].instance_custom_id, 303u);
    EXPECT_NEAR(hits[1].distance, 7.0f, 1e-3f);

    // Ranging ray -> ignores closer visual & shadow boxes, hits custom_id 202 at exact distance 10.0m!
    EXPECT_TRUE(hits[2].hit);
    EXPECT_EQ(hits[2].instance_custom_id, 202u);
    EXPECT_NEAR(hits[2].distance, 10.0f, 1e-3f);
    EXPECT_NEAR(hits[2].world_normal.x, -1.0f, 1e-3f);

    // Reflection mask & backward ray -> miss.
    EXPECT_FALSE(hits[3].hit);
    EXPECT_FALSE(hits[4].hit);

    // Move ranging proxy to x=14.0m via in-place TLAS update (ZERO BLAS rebuilds!).
    instances[2].transform.translation.x = 14.0f;
    ASSERT_TRUE(rt.BuildOrUpdateTlas(instances, true, nullptr, &err)) << err;
    EXPECT_EQ(rt.BlasBuildCount(), 1u);
    EXPECT_EQ(rt.TlasUpdateCount(), 1u);

    ASSERT_TRUE(rt.TraceBatchRays(queries, RtProxyMask::kAll, hits, &gpu_ms, &err)) << err;
    EXPECT_TRUE(hits[2].hit);
    EXPECT_EQ(hits[2].instance_custom_id, 202u);
    EXPECT_NEAR(hits[2].distance, 14.0f, 1e-3f);
}

// ============================================================================
// 3. REAL VK_KHR_external_memory_fd & VK_KHR_external_semaphore_fd POSIX FD Export
// ============================================================================

TEST(VulkanRtExtTest, RealExternalMemoryFdAndExternalSemaphoreFdExport) {
    VulkanContext ctx;
    VulkanContextConfig cfg{};
    cfg.require_external_memory_fd = true;
    VulkanInitResult init = ctx.Initialize(cfg);
    ASSERT_TRUE(init.ok) << init.message;
    ASSERT_TRUE(ctx.IsExternalMemoryFdEnabled());

    // 3a. Export real VkBuffer with VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT.
    ExportedExternalBuffer ext_buf{};
    SimErrorCode err_code = SimErrorCode::kOk;
    std::string err;
    ASSERT_TRUE(VulkanExternalInterop::CreateExportableBuffer(
        ctx, 65536,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VramCategory::kOutputBuffers, ext_buf, &err_code, &err))
        << err;

    ASSERT_TRUE(ext_buf.IsValid());
    ASSERT_GE(ext_buf.memory_fd, 0);

    int saved_buf_fd = ext_buf.memory_fd;
    PosixFdInfo buf_fd_info = VulkanExternalInterop::VerifyPosixFd(ext_buf.memory_fd);
    EXPECT_TRUE(buf_fd_info.is_valid) << "errno=" << buf_fd_info.errno_code;

    // Verify VRAM tracker accounted for the exported buffer, then destroy and verify clean close(fd).
    EXPECT_GE(ctx.VramTracker().Snapshot().total_current_bytes, 65536u);
    VulkanExternalInterop::DestroyExportableBuffer(ctx, ext_buf);
    EXPECT_EQ(ext_buf.memory_fd, -1);
    EXPECT_FALSE(VulkanExternalInterop::VerifyPosixFd(saved_buf_fd).is_valid);

    // 3b. Export real VkImage2D with VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT.
    ExportedExternalImage ext_img{};
    ASSERT_TRUE(VulkanExternalInterop::CreateExportableImage2D(
        ctx, 128, 128, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
        VramCategory::kOutputBuffers, ext_img, &err_code, &err))
        << err;
    ASSERT_TRUE(ext_img.IsValid());
    ASSERT_GE(ext_img.memory_fd, 0);

    int saved_img_fd = ext_img.memory_fd;
    PosixFdInfo img_fd_info = VulkanExternalInterop::VerifyPosixFd(ext_img.memory_fd);
    EXPECT_TRUE(img_fd_info.is_valid) << "errno=" << img_fd_info.errno_code;
    VulkanExternalInterop::DestroyExportableImage(ctx, ext_img);
    EXPECT_EQ(ext_img.memory_fd, -1);
    EXPECT_FALSE(VulkanExternalInterop::VerifyPosixFd(saved_img_fd).is_valid);

    // 3c. VK_KHR_external_semaphore_fd: execute real export when supported, or verify strict gate when absent.
    ExportedExternalSemaphore ext_sem{};
    if (ctx.Capabilities().external_semaphore_fd) {
        ASSERT_TRUE(VulkanExternalInterop::CreateExportableSemaphore(ctx, ext_sem, &err_code, &err))
            << err;
        ASSERT_TRUE(ext_sem.IsValid());
        ASSERT_GE(ext_sem.semaphore_fd, 0);
        int saved_sem_fd = ext_sem.semaphore_fd;
        PosixFdInfo sem_fd_info = VulkanExternalInterop::VerifyPosixFd(ext_sem.semaphore_fd);
        EXPECT_TRUE(sem_fd_info.is_valid) << "errno=" << sem_fd_info.errno_code;
        VulkanExternalInterop::DestroyExportableSemaphore(ctx, ext_sem);
        EXPECT_EQ(ext_sem.semaphore_fd, -1);
        EXPECT_FALSE(VulkanExternalInterop::VerifyPosixFd(saved_sem_fd).is_valid);
    } else {
        // Verify clean kHardwareCapabilityMissing diagnostic on devices without VK_KHR_external_semaphore_fd.
        EXPECT_FALSE(VulkanExternalInterop::CreateExportableSemaphore(ctx, ext_sem, &err_code, &err));
        EXPECT_EQ(err_code, SimErrorCode::kHardwareCapabilityMissing);

        VulkanContext strict_ctx;
        VulkanContextConfig strict_cfg{};
        strict_cfg.require_external_semaphore_fd = true;
        VulkanInitResult strict_res = strict_ctx.Initialize(strict_cfg);
        EXPECT_FALSE(strict_res.ok);
        EXPECT_EQ(strict_res.error_code, SimErrorCode::kHardwareCapabilityMissing);
    }
}

// ============================================================================
// 4. REAL VK_KHR_multiview 4-View Layered Render Pass & Indirect-vs-Multiview Benchmark
// ============================================================================

TEST(VulkanRtExtTest, RealMultiview4ViewLayeredRenderPassAndIndirectBenchmark) {
    VulkanContext ctx;
    VulkanContextConfig cfg{};
    cfg.require_multiview = true;
    ASSERT_TRUE(ctx.Initialize(cfg).ok);
    ASSERT_TRUE(ctx.IsMultiviewEnabled());
    ASSERT_GE(ctx.Capabilities().max_multiview_view_count, 4u);

    constexpr uint32_t kWidth = 160;
    constexpr uint32_t kHeight = 120;
    constexpr uint32_t kViews = 4;

    MultiviewPass mv;
    std::string err;
    ASSERT_TRUE(mv.Initialize(ctx, kWidth, kHeight, kViews, "", &err)) << err;
    EXPECT_EQ(mv.ViewMask(), 0xFu);

    // Combine ground + box geometry into shared vertex/index buffers.
    MeshGeometry ground = MakeAxisAlignedBox({-20.0f, -20.0f, -0.2f}, {40.0f, 20.0f, 0.0f});
    MeshGeometry box = MakeAxisAlignedBox({-1.0f, -1.0f, 0.0f}, {1.0f, 1.0f, 2.0f});

    std::vector<MeshVertex> verts = ground.vertices;
    std::vector<uint32_t> indices = ground.indices;
    int32_t box_voff = static_cast<int32_t>(verts.size());
    uint32_t box_ioff = static_cast<uint32_t>(indices.size());
    verts.insert(verts.end(), box.vertices.begin(), box.vertices.end());
    indices.insert(indices.end(), box.indices.begin(), box.indices.end());

    ASSERT_TRUE(mv.UploadGeometry(verts, indices, &err)) << err;

    // 4 distinct objects at distinct positions so each of the 4 camera views sees a different layout!
    std::vector<MultiviewInstanceInput> instances(4);
    instances[0] = {1, 1, SemanticClassId::kRoad, Transform3f::Identity(),
                    {0.25f, 0.25f, 0.28f}, 0.8f, 0u, static_cast<uint32_t>(ground.indices.size()), 0};
    instances[1] = {10, 2, SemanticClassId::kVehicle, Transform3f{{10.0f, 0.0f, 0.0f}, Quatf::Identity()},
                    {0.90f, 0.15f, 0.10f}, 0.2f, box_ioff, static_cast<uint32_t>(box.indices.size()), box_voff};
    instances[2] = {20, 3, SemanticClassId::kVehicle, Transform3f{{8.0f, 5.0f, 0.0f}, Quatf::Identity()},
                    {0.10f, 0.85f, 0.20f}, 0.3f, box_ioff, static_cast<uint32_t>(box.indices.size()), box_voff};
    instances[3] = {30, 4, SemanticClassId::kVehicle, Transform3f{{8.0f, -5.0f, 0.0f}, Quatf::Identity()},
                    {0.15f, 0.30f, 0.95f}, 0.3f, box_ioff, static_cast<uint32_t>(box.indices.size()), box_voff};

    // 4 distinct cameras (front center, yawed left, yawed right, offset wide).
    std::vector<ViewDescriptor> views(kViews);
    const std::array<float, 4> yaws_deg = {0.0f, 30.0f, -30.0f, 12.0f};
    const std::array<Vec3f, 4> positions = {
        Vec3f{0.0f, 0.0f, 1.6f},
        Vec3f{0.0f, 0.5f, 1.6f},
        Vec3f{0.0f, -0.5f, 1.6f},
        Vec3f{-2.0f, 1.0f, 2.5f},
    };
    for (uint32_t v = 0; v < kViews; ++v) {
        views[v].view_index = v;
        views[v].camera_id = "mv_cam_" + std::to_string(v);
        views[v].intrinsics = {kWidth, kHeight, 130.0f, 130.0f, 79.5f, 59.5f, 0.0f};
        Transform3f base = MakeForwardCameraExtrinsics({0.0f, 0.0f, 0.0f});
        Transform3f mount{positions[v], Quatf::FromEulerZYX(0.0f, 0.0f, yaws_deg[v] * kPiF / 180.0f)};
        views[v].t_world_cam = mount * base;
    }

    auto bench = mv.BenchmarkIndirectVsMultiview(views, instances, /*iterations=*/3);
    ASSERT_TRUE(bench.ok) << bench.message;
    EXPECT_EQ(bench.multiview_render_passes_per_iter, 1u);
    EXPECT_EQ(bench.multiview_draw_calls_per_iter, 1u);
    EXPECT_EQ(bench.indirect_render_passes_per_iter, kViews);
    EXPECT_EQ(bench.indirect_draw_calls_per_iter, kViews);
    EXPECT_EQ(bench.instance_id_mismatches, 0u);
    EXPECT_LT(bench.max_color_abs_diff, 1e-4f);
    ASSERT_EQ(bench.multiview_layers.size(), kViews);

    // Verify each layer is non-blank and all pairs of layers are genuinely distinct!
    for (uint32_t v = 0; v < kViews; ++v) {
        uint32_t geom_px = 0;
        for (uint32_t id : bench.multiview_layers[v].instance_ids) {
            if (id != 0u) geom_px++;
        }
        EXPECT_GT(geom_px, 500u) << "Layer " << v << " was blank!";
    }

    // Layer 0 sees red box (id=10), layer 1 sees green box (id=20), layer 2 sees blue box (id=30).
    auto count_id = [&](uint32_t layer, uint32_t target_id) {
        uint32_t c = 0;
        for (uint32_t id : bench.multiview_layers[layer].instance_ids) {
            if (id == target_id) c++;
        }
        return c;
    };
    EXPECT_GT(count_id(0, 10u), 50u);
    EXPECT_GT(count_id(1, 20u), 50u);
    EXPECT_GT(count_id(2, 30u), 50u);

    for (uint32_t a = 0; a < kViews; ++a) {
        for (uint32_t b = a + 1; b < kViews; ++b) {
            uint32_t diffs = 0;
            for (size_t i = 0; i < bench.multiview_layers[a].instance_ids.size(); ++i) {
                if (bench.multiview_layers[a].instance_ids[i] !=
                    bench.multiview_layers[b].instance_ids[i]) {
                    diffs++;
                }
            }
            EXPECT_GT(diffs, 200u) << "Layers " << a << " and " << b << " are not distinct!";
        }
    }
}

// ============================================================================
// 5. Config A (3+4), Config B (7+0), Config C (7+4) Multi-Camera Benchmark
// ============================================================================

TEST(VulkanRtExtTest, ConfigABC_MultiCameraBenchmarkAndPixelFormatBytes) {
    auto reports = CameraSuiteBenchmark::RunAllPresets(
        /*resolution_scale=*/0.1f, /*measured_frames=*/3, VramBudgetProfile::kRtx5070_10GB);
    ASSERT_EQ(reports.size(), 3u);

    const std::array<uint32_t, 3> expected_views = {7u, 7u, 11u};
    for (size_t idx = 0; idx < reports.size(); ++idx) {
        const auto& r = reports[idx];
        ASSERT_TRUE(r.ok) << r.message;
        EXPECT_EQ(r.total_views, expected_views[idx]);
        EXPECT_EQ(r.non_blank_views, expected_views[idx])
            << "Not all views were non-blank in " << r.native_spec.name;
        EXPECT_EQ(r.per_view_summaries.size(), expected_views[idx]);

        for (const auto& vs : r.per_view_summaries) {
            EXPECT_TRUE(vs.is_non_blank) << "Blank view: " << vs.camera_id;
            EXPECT_GT(vs.non_black_pixels, 100u) << vs.camera_id;
            EXPECT_GT(vs.geometry_hit_pixels, 50u) << vs.camera_id;
        }

        // Verify timing percentiles & VRAM tracking.
        EXPECT_GT(r.wall_mean_ms, 0.0);
        EXPECT_LE(r.wall_p95_ms, r.wall_p99_ms + 1e-9);
        EXPECT_LE(r.wall_p99_ms, r.wall_max_ms + 1e-9);
        EXPECT_GE(r.critical_path_gpu_ms, 0.0);
        EXPECT_GT(r.vram_stats.total_peak_bytes, 0u);
        EXPECT_FALSE(r.vram_stats.ExceedsTotalBudget());

        // Verify RGB24, RGBA32, NV12, YUV420 theoretical & actual byte counts match 100%!
        for (const auto& fb : r.format_bytes) {
            EXPECT_GT(fb.native_theoretical_bytes, 0u);
            EXPECT_GT(fb.scaled_theoretical_bytes, 0u);
            EXPECT_EQ(fb.scaled_actual_bytes, fb.scaled_theoretical_bytes);
        }
    }

    // Verify exact Config C native theoretical payload bytes:
    // 7 * 1920*1080 + 4 * 1280*1080 = 20,044,800 pixels/sample.
    const auto& cfg_c = reports[2];
    EXPECT_EQ(cfg_c.native_spec.TotalPixelsPerSample(), 20044800u);
    EXPECT_EQ(cfg_c.format_bytes[0].native_theoretical_bytes, 20044800ULL * 3ULL);       // RGB24
    EXPECT_EQ(cfg_c.format_bytes[1].native_theoretical_bytes, 20044800ULL * 4ULL);       // RGBA32
    EXPECT_EQ(cfg_c.format_bytes[2].native_theoretical_bytes, 20044800ULL * 3ULL / 2ULL); // NV12
    EXPECT_EQ(cfg_c.format_bytes[3].native_theoretical_bytes, 20044800ULL * 3ULL / 2ULL); // YUV420
}

}  // namespace
}  // namespace gs
