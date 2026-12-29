#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "engine/assets/mesh_asset.hpp"
#include "engine/core/diagnostics/metrics.hpp"
#include "engine/core/interfaces/sim_interfaces.hpp"
#include "engine/core/math/geo_coord.hpp"
#include "engine/materials/material_database.hpp"
#include "engine/renderer/graph/render_graph.hpp"
#include "engine/renderer/lighting/lighting_system.hpp"
#include "engine/renderer/raytracing/rt_backend.hpp"
#include "engine/renderer/temporal_history.hpp"
#include "engine/renderer/visibility/multi_view_culler.hpp"
#include "engine/renderer/vulkan_renderer.hpp"
#include "engine/rhi/vulkan/vulkan_context.hpp"
#include "engine/scene/gpu_scene.hpp"
#include "sensors/camera/distortion/ray_lut.hpp"
#include "sensors/camera/models/camera_models.hpp"

namespace gs {
namespace {

namespace fs = std::filesystem;

// Simple concrete IWorldSnapshotView for rendering & GPU scene tests.
class TestWorldSnapshot final : public IWorldSnapshotView {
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

MeshGeometry MakeBoxGeometry(const Vec3f& mn, const Vec3f& mx, uint32_t mat_id, uint32_t sem_id) {
    MeshGeometry g;
    auto add_quad = [&](Vec3f p0, Vec3f p1, Vec3f p2, Vec3f p3, Vec3f n) {
        uint32_t base = static_cast<uint32_t>(g.vertices.size());
        g.vertices.push_back({p0, n, {0.0f, 0.0f}});
        g.vertices.push_back({p1, n, {1.0f, 0.0f}});
        g.vertices.push_back({p2, n, {1.0f, 1.0f}});
        g.vertices.push_back({p3, n, {0.0f, 1.0f}});
        g.indices.insert(g.indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
        PrimitiveMapping pm{};
        pm.material_id = mat_id;
        pm.semantic_class_id = sem_id;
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
// 1. Headless Vulkan 1.3 RHI, Capabilities, Pipeline Cache, Timeline Semaphore
// ============================================================================

TEST(VulkanRhiTest, HeadlessInitCapabilityProbeAndStrictMissingHardwareRt) {
    VulkanContext ctx;
    VulkanContextConfig cfg{};
    cfg.app_name = "gs_sim_test";
    cfg.vram_profile = VramBudgetProfile::kRtx5070_10GB;

    VulkanInitResult init = ctx.Initialize(cfg);
    ASSERT_TRUE(init.ok) << init.message;
    ASSERT_TRUE(ctx.IsInitialized());

    const auto& caps = ctx.Capabilities();
    EXPECT_GE(caps.api_version, VK_API_VERSION_1_3);
    EXPECT_FALSE(caps.device_name.empty());
    EXPECT_FALSE(caps.driver_name.empty());
    EXPECT_GT(caps.timestamp_period_ns, 0.0f);
    EXPECT_TRUE(caps.timeline_semaphore);
    EXPECT_GE(caps.max_color_attachments, 5u);

    // Exercise real Timeline Semaphore signal/wait on Vulkan 1.3 device.
    VkSemaphore tl_sem = ctx.CreateTimelineSemaphore(10);
    ASSERT_NE(tl_sem, VK_NULL_HANDLE);
    EXPECT_EQ(ctx.GetTimelineSemaphoreValue(tl_sem), 10u);
    EXPECT_TRUE(ctx.SignalTimelineSemaphore(tl_sem, 42));
    EXPECT_TRUE(ctx.WaitTimelineSemaphore(tl_sem, 42));
    EXPECT_EQ(ctx.GetTimelineSemaphoreValue(tl_sem), 42u);
    vkDestroySemaphore(ctx.Device(), tl_sem, nullptr);

    // Save & reload validated pipeline cache, then corrupt UUID to verify invalidation.
    std::string cache_path = "/tmp/gs_sim_test_pipeline_cache.bin";
    std::string err;
    ASSERT_TRUE(ctx.SavePipelineCache(cache_path, &err)) << err;

    {
        VulkanContext ctx_reload;
        VulkanContextConfig cfg2 = cfg;
        cfg2.pipeline_cache_path = cache_path;
        ASSERT_TRUE(ctx_reload.Initialize(cfg2).ok);
        EXPECT_TRUE(ctx_reload.PipelineCacheLoadedFromDisk());
        EXPECT_FALSE(ctx_reload.PipelineCacheWasInvalidated());
    }

    // Corrupt vendor_id in cache header -> must invalidate and rebuild cleanly.
    {
        std::fstream fs_corrupt(cache_path, std::ios::binary | std::ios::in | std::ios::out);
        ASSERT_TRUE(fs_corrupt.is_open());
        PipelineCacheFileHeader hdr{};
        fs_corrupt.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        hdr.vendor_id ^= 0xDEADBEEFu;
        fs_corrupt.seekp(0, std::ios::beg);
        fs_corrupt.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    }
    {
        VulkanContext ctx_corrupt;
        VulkanContextConfig cfg3 = cfg;
        cfg3.pipeline_cache_path = cache_path;
        ASSERT_TRUE(ctx_corrupt.Initialize(cfg3).ok);
        EXPECT_FALSE(ctx_corrupt.PipelineCacheLoadedFromDisk());
        EXPECT_TRUE(ctx_corrupt.PipelineCacheWasInvalidated());
    }
    std::remove(cache_path.c_str());

    // Strict hardware capability check: requiring hardware RT on llvmpipe MUST fail with kHardwareCapabilityMissing.
    if (!caps.HasHardwareRayTracing()) {
        VulkanContext ctx_rt;
        VulkanContextConfig rt_cfg{};
        rt_cfg.require_hardware_rt = true;
        VulkanInitResult rt_res = ctx_rt.Initialize(rt_cfg);
        EXPECT_FALSE(rt_res.ok);
        EXPECT_EQ(rt_res.error_code, SimErrorCode::kHardwareCapabilityMissing);
        EXPECT_FALSE(rt_res.missing_capabilities.empty());
        EXPECT_FALSE(ctx_rt.IsInitialized());
    }

    // Verify VRAM budget tracking for RTX 5070 (10 GB) and RTX 5080 (14 GB).
    VramStats s5070 = ctx.VramTracker().Snapshot();
    EXPECT_EQ(s5070.total_budget_bytes, 10ULL * 1024ULL * 1024ULL * 1024ULL);
    ctx.VramTracker().SetProfile(VramBudgetProfile::kRtx5080_14GB);
    VramStats s5080 = ctx.VramTracker().Snapshot();
    EXPECT_EQ(s5080.total_budget_bytes, 14ULL * 1024ULL * 1024ULL * 1024ULL);
}

// ============================================================================
// 2. Render Graph Compiler: Topo Sort, Cycle, Missing Producer, Dead Pruning
// ============================================================================

TEST(RenderGraphTest, TopologicalSortCycleMissingProducerAndDeadBranchPruning) {
    // 2a. Valid DAG with explicit prior-frame history import (must NOT trigger a cycle!).
    {
        RenderGraphBuilder gb;
        gb.ImportInputResource("snapshot");
        gb.ImportHistoryResource("prev_taa");
        gb.AddPass({"Upload", RenderQueueType::kTransfer, RenderViewScope::kGlobal,
                    {"snapshot"}, {"scene"}, {}});
        gb.AddPass({"Render", RenderQueueType::kGraphics, RenderViewScope::kPerspectiveBatch,
                    {"scene"}, {"color"}, {"prev_taa"}});
        gb.MarkSubscribedOutput("color");

        auto compiled = gb.Compile();
        ASSERT_TRUE(compiled.ok) << compiled.error.message;
        ASSERT_EQ(compiled.execution_order.size(), 2u);
        EXPECT_EQ(compiled.execution_order[0], "Upload");
        EXPECT_EQ(compiled.execution_order[1], "Render");
    }

    // 2b. Same-frame cycle detection naming conflicting resource and passes.
    {
        RenderGraphBuilder gb;
        gb.AddPass({"PassA", RenderQueueType::kCompute, RenderViewScope::kGlobal,
                    {"res_b"}, {"res_a"}, {}});
        gb.AddPass({"PassB", RenderQueueType::kCompute, RenderViewScope::kGlobal,
                    {"res_a"}, {"res_b"}, {}});
        gb.MarkSubscribedOutput("res_b");

        auto compiled = gb.Compile();
        EXPECT_FALSE(compiled.ok);
        EXPECT_EQ(compiled.error.kind, RenderGraphCompileError::Kind::kCycleDetected);
        EXPECT_FALSE(compiled.error.resource_name.empty());
        EXPECT_EQ(compiled.error.conflicting_passes.size(), 2u);
    }

    // 2c. Missing producer diagnostic naming missing resource and pass.
    {
        RenderGraphBuilder gb;
        gb.AddPass({"ConsumerPass", RenderQueueType::kGraphics, RenderViewScope::kGlobal,
                    {"ghost_buffer"}, {"out_img"}, {}});
        gb.MarkSubscribedOutput("out_img");

        auto compiled = gb.Compile();
        EXPECT_FALSE(compiled.ok);
        EXPECT_EQ(compiled.error.kind, RenderGraphCompileError::Kind::kMissingProducer);
        EXPECT_EQ(compiled.error.resource_name, "ghost_buffer");
        ASSERT_EQ(compiled.error.conflicting_passes.size(), 1u);
        EXPECT_EQ(compiled.error.conflicting_passes[0], "ConsumerPass");
    }

    // 2d. Dead-branch pruning: ONLY perspective geometry GT subscribed ->
    //     MUST prune TLAS, DDGI probes, shadows, reflections, ISP, and fisheye!
    {
        SubscribedChannels ch{};
        ch.perspective_depth = true;
        ch.perspective_instance = true;
        ch.perspective_color = false;
        ch.fisheye_color = false;
        ch.enable_ddgi = true;
        ch.enable_shadows = true;
        ch.enable_rt_reflections = true;
        ch.enable_isp = true;

        auto compiled = RenderGraphBuilder::BuildStandardPipelineGraph(ch).Compile();
        ASSERT_TRUE(compiled.ok) << compiled.error.message;
        EXPECT_TRUE(compiled.HasPass("SnapshotUpload"));
        EXPECT_TRUE(compiled.HasPass("MultiViewCull"));
        EXPECT_TRUE(compiled.HasPass("PerspectivePrimary"));
        EXPECT_TRUE(compiled.HasPass("PerspectiveGeometryGtAlign"));

        EXPECT_TRUE(compiled.WasPruned("BuildAccelerationStructures"));
        EXPECT_TRUE(compiled.WasPruned("DdgiProbeUpdate"));
        EXPECT_TRUE(compiled.WasPruned("ShadowMap"));
        EXPECT_TRUE(compiled.WasPruned("PbrAndReflection"));
        EXPECT_TRUE(compiled.WasPruned("DenoiseAndIsp"));
        EXPECT_TRUE(compiled.WasPruned("FisheyePrimaryRaycast"));
    }

    // 2e. Pure state-only subscription -> ZERO render passes launched!
    {
        SubscribedChannels state_only{};
        auto compiled = RenderGraphBuilder::BuildStandardPipelineGraph(state_only).Compile();
        ASSERT_TRUE(compiled.ok) << compiled.error.message;
        EXPECT_TRUE(compiled.execution_order.empty());
    }
}

// ============================================================================
// 3. GPU Scene Sharing, Delayed Slot Reclamation & 32-Bit Multi-Camera Culling
// ============================================================================

TEST(MultiViewCullerTest, CameraMask11ViewsAndExplicitOverflowAndSceneSharing) {
    MeshAssetLibrary lib(true);
    MeshTable meshes;
    ASSERT_TRUE(meshes.RegisterOrUpdateMesh(*lib.FindById(BuiltinMeshId::kSedanVehicle)));

    InstanceTable instances(/*reclaim_delay_frames=*/2);
    ActorSnapshot car1{};
    car1.entity = {10, 1};
    car1.mesh_id = BuiltinMeshId::kSedanVehicle;
    car1.pose = Transform3f{{20.0f, 0.0f, 0.0f}, Quatf::Identity()};
    car1.material = {BuiltinMaterialId::kCarPaint, 1};
    car1.semantic_class_id = SemanticClassId::kVehicle;

    ActorSnapshot car2 = car1;
    car2.entity = {11, 1};
    car2.pose = Transform3f{{25.0f, 3.0f, 0.0f}, Quatf::Identity()};

    uint32_t slot1 = instances.UpsertInstance(car1, meshes, 1);
    uint32_t slot2 = instances.UpsertInstance(car2, meshes, 1);
    EXPECT_NE(slot1, slot2);

    // Move car1 only -> car2 unchanged; delayed slot reclamation prevents immediate slot aliasing.
    car1.pose.translation.x = 21.0f;
    instances.UpsertInstance(car1, meshes, 1);
    EXPECT_FLOAT_EQ(instances.FindActive(car2.entity)->transform.translation.x, 25.0f);

    // Delete car2 at frame 5, verify slot is NOT reclaimed until frame 7, and historical gen 1 survives.
    ASSERT_TRUE(instances.RemoveInstance(car2.entity, 5));
    EXPECT_EQ(instances.FlushReclamations(6), 0u);
    EXPECT_EQ(instances.FlushReclamations(7), 1u);
    ActorSnapshot car2_new = car2;
    car2_new.entity = {11, 2};
    uint32_t reused_slot = instances.UpsertInstance(car2_new, meshes, 1);
    EXPECT_EQ(reused_slot, slot2);
    ASSERT_NE(instances.FindHistorical({11, 1}), nullptr);
    EXPECT_EQ(instances.FindHistorical({11, 1})->entity.generation, 1u);

    // Build 11 cameras (7 perspective + 4 fisheye) all looking toward (20, 0, 0).
    std::vector<ViewDescriptor> views(11);
    for (uint32_t i = 0; i < 11; ++i) {
        views[i].view_index = i;
        views[i].camera_id = "cam_" + std::to_string(i);
        views[i].projection_kind = (i < 7) ? CameraProjectionKind::kPerspective
                                           : CameraProjectionKind::kFisheye;
        // Mount along x=0..2 looking +X (forward camera extrinsics).
        views[i].t_world_cam = MakeForwardCameraExtrinsics(
            {0.0f, static_cast<float>(static_cast<int>(i) - 5) * 0.2f, 1.5f});
        views[i].intrinsics = {640, 360, 400.0f, 400.0f, 319.5f, 179.5f, 0.0f};
        views[i].max_fov_rad = 190.0f * kPiF / 180.0f;
    }

    MultiViewCuller culler;
    MultiViewCullOutput out = culler.Cull(instances, meshes, views);
    ASSERT_TRUE(out.ok);
    ASSERT_EQ(out.batches.size(), 1u);
    // All 11 cameras see car1 -> lower 11 bits all 1 == 0x7FF!
    EXPECT_EQ(out.GetCameraMask(0, slot1), 0x7FFu);

    // Test >32 views batching (35 views -> batch 0 has 32 bits = 0xFFFFFFFF, batch 1 has 3 bits = 0x7).
    std::vector<ViewDescriptor> views35(35, views[0]);
    for (uint32_t i = 0; i < 35; ++i) {
        views35[i].view_index = i;
        views35[i].camera_id = "cam35_" + std::to_string(i);
    }
    MultiViewCullOutput out35 = culler.Cull(instances, meshes, views35);
    ASSERT_TRUE(out35.ok);
    ASSERT_EQ(out35.batches.size(), 2u);
    EXPECT_EQ(out35.GetCameraMask(0, slot1), 0xFFFFFFFFu);
    EXPECT_EQ(out35.GetCameraMask(1, slot1), 0x7u);

    // Test explicit overflow detection (capacity = 1 while 2 instances are visible).
    MultiViewCullConfig tight_cfg{};
    tight_cfg.max_draws_per_view = 1;
    MultiViewCullOutput overflow_out = culler.Cull(instances, meshes, views, tight_cfg);
    EXPECT_FALSE(overflow_out.ok);
    ASSERT_FALSE(overflow_out.overflows.empty());
    EXPECT_EQ(overflow_out.overflows[0].view_index, 0u);
    EXPECT_EQ(overflow_out.overflows[0].required_count, 2u);
    EXPECT_EQ(overflow_out.overflows[0].capacity, 1u);
}

// ============================================================================
// 4. REAL Vulkan Headless Perspective MRT Render + 2-Layer Clearcoat + Formats
// ============================================================================

TEST(VulkanRendererTest, RealHeadlessPerspectiveMrtRenderAndClearcoatAndPixelFormats) {
    VulkanRenderer renderer;
    ASSERT_TRUE(renderer.Initialize().ok);

    // Verify mandatory warmup gate before rendering.
    TestWorldSnapshot snap;
    SubscribedChannels all_persp{};
    all_persp.perspective_color = true;
    all_persp.perspective_depth = true;
    all_persp.perspective_normal = true;
    all_persp.perspective_instance = true;
    all_persp.perspective_motion = true;

    ViewDescriptor cam{};
    cam.camera_id = "front_main";
    cam.projection_kind = CameraProjectionKind::kPerspective;
    cam.t_world_cam = MakeForwardCameraExtrinsics({0.0f, 0.0f, 1.6f});
    cam.intrinsics = {320, 180, 260.0f, 260.0f, 159.5f, 89.5f, 0.0f};
    cam.output_format = PixelFormat::kRGB24;

    auto pre_warmup = renderer.RenderFrameGroup(snap, {cam}, all_persp);
    EXPECT_FALSE(pre_warmup.ok);
    EXPECT_EQ(pre_warmup.error_code, SimErrorCode::kInvalidState);

    // Warm up graphics + compute pipelines.
    WarmupResult warm = renderer.Warmup();
    ASSERT_TRUE(warm.ok) << warm.message;
    EXPECT_TRUE(renderer.IsWarmedUp());

    // Register meshes and materials.
    MeshAssetLibrary mesh_lib(true);
    ASSERT_TRUE(renderer.RegisterMesh(*mesh_lib.FindById(BuiltinMeshId::kRoadSegment)));
    ASSERT_TRUE(renderer.RegisterMesh(*mesh_lib.FindById(BuiltinMeshId::kSedanVehicle)));
    ASSERT_TRUE(renderer.RegisterMesh(*mesh_lib.FindById(BuiltinMeshId::kBuilding)));

    MaterialDatabase mat_db(true);
    renderer.SyncMaterialsFromDatabase(
        mat_db,
        {{BuiltinMaterialId::kAsphalt, 1},
         {BuiltinMaterialId::kCarPaint, 1},
         {BuiltinMaterialId::kConcrete, 1}},
        snap.env_state, 1);

    // Configure sun behind/above camera for crisp front lighting + specular reflection on sedan.
    SceneLightingUniforms light = renderer.Lighting().BaseLighting();
    light.sun_dir = Vec3f{-0.65f, 0.0f, 0.76f}.Normalized();
    light.sun_irradiance = 4.0f;
    renderer.Lighting().SetBaseLighting(light);

    // Build scene: road spanning x in [-5, 95] (id=1), sedan at x=12m (id=2), obstacle building at x=28m, y=10m (id=3).
    ActorSnapshot road{};
    road.entity = {1, 1};
    road.mesh_id = BuiltinMeshId::kRoadSegment;
    road.pose = Transform3f{{-5.0f, 0.0f, 0.0f}, Quatf::Identity()};
    road.material = {BuiltinMaterialId::kAsphalt, 1};
    road.semantic_class_id = SemanticClassId::kRoad;

    ActorSnapshot sedan{};
    sedan.entity = {2, 1};
    sedan.mesh_id = BuiltinMeshId::kSedanVehicle;
    sedan.pose = Transform3f{{12.0f, 0.0f, 0.0f}, Quatf::Identity()};
    sedan.material = {BuiltinMaterialId::kCarPaint, 1};
    sedan.semantic_class_id = SemanticClassId::kVehicle;

    ActorSnapshot obstacle{};
    obstacle.entity = {3, 1};
    obstacle.mesh_id = BuiltinMeshId::kBuilding;
    obstacle.pose = Transform3f{{28.0f, 10.0f, 0.0f}, Quatf::Identity()};
    obstacle.material = {BuiltinMaterialId::kConcrete, 1};
    obstacle.semantic_class_id = SemanticClassId::kBuilding;

    snap.actors = {road, sedan, obstacle};

    MetricsRegistry metrics;

    // Frame 1: render RGB24 + all MRT channels.
    auto r1 = renderer.RenderFrameGroup(snap, {cam}, all_persp, &metrics);
    ASSERT_TRUE(r1.ok) << r1.message;
    ASSERT_EQ(r1.views.size(), 1u);
    const auto& v1 = r1.views[0];
    EXPECT_EQ(v1.width, 320u);
    EXPECT_EQ(v1.height, 180u);
    EXPECT_EQ(v1.encoded_color.size(), 320u * 180u * 3u);
    EXPECT_EQ(v1.depth_m.size(), 320u * 180u);
    EXPECT_EQ(v1.instance_ids.size(), 320u * 180u);
    EXPECT_EQ(v1.normal_roughness.size(), 320u * 180u);
    EXPECT_EQ(v1.motion_vectors.size(), 320u * 180u);

    // Verify exact discrete instance IDs (zero filtering!), valid depth, and valid road/sedan pixels.
    uint32_t road_px = 0, sedan_px = 0, sky_px = 0;
    double sedan_depth_sum = 0.0;
    double road_nz_sum = 0.0;
    for (size_t i = 0; i < v1.instance_ids.size(); ++i) {
        uint32_t id = v1.instance_ids[i];
        ASSERT_TRUE(id == 0u || id == 1u || id == 2u || id == 3u)
            << "Filtered/corrupted instance ID detected: " << id;
        if (id == 0u) {
            sky_px++;
        } else if (id == 1u) {
            road_px++;
            EXPECT_GT(v1.depth_m[i], 0.5f);
            Vec3f n = VulkanRenderer::DecodeOctahedralNormal(
                {v1.normal_roughness[i].x, v1.normal_roughness[i].y});
            road_nz_sum += n.z;
        } else if (id == 2u) {
            sedan_px++;
            sedan_depth_sum += v1.depth_m[i];
        }
    }
    EXPECT_GT(road_px, 2000u);
    EXPECT_GT(sedan_px, 400u);
    EXPECT_GT(sky_px, 5000u);
    double mean_sedan_depth = sedan_depth_sum / static_cast<double>(sedan_px);
    EXPECT_NEAR(mean_sedan_depth, 10.5, 2.0);
    EXPECT_GT(road_nz_sum / static_cast<double>(road_px), 0.90);

    // Save PPM and verify file is valid.
    std::string ppm_path = "/tmp/gs_sim_test_persp.ppm";
    std::string ppm_err;
    ASSERT_TRUE(VulkanRenderer::SaveRgb24AsPpm(ppm_path, v1.width, v1.height, v1.encoded_color, &ppm_err))
        << ppm_err;
    EXPECT_GT(fs::file_size(ppm_path), 320u * 180u * 3u);
    std::remove(ppm_path.c_str());

    // Frame 2: translate sedan laterally (y = 0 -> y = 1.5m) -> verify non-zero motion vector on sedan!
    snap.actors[1].pose.translation.y = 1.5f;
    snap.snapshot_id = 2;
    auto r2 = renderer.RenderFrameGroup(snap, {cam}, all_persp, &metrics);
    ASSERT_TRUE(r2.ok) << r2.message;
    const auto& v2 = r2.views[0];

    double sedan_motion_mag_sum = 0.0;
    uint32_t sedan_px2 = 0;
    double road_motion_mag_sum = 0.0;
    uint32_t road_px2 = 0;
    for (size_t i = 0; i < v2.instance_ids.size(); ++i) {
        float mag = std::hypot(v2.motion_vectors[i].x, v2.motion_vectors[i].y);
        if (v2.instance_ids[i] == 2u) {
            sedan_motion_mag_sum += mag;
            sedan_px2++;
        } else if (v2.instance_ids[i] == 1u) {
            road_motion_mag_sum += mag;
            road_px2++;
        }
    }
    ASSERT_GT(sedan_px2, 200u);
    EXPECT_GT(sedan_motion_mag_sum / static_cast<double>(sedan_px2), 5.0);
    EXPECT_LT(road_motion_mag_sum / static_cast<double>(road_px2), 0.25);

    // Verify all 4 pixel output formats: RGBA32, NV12, YUV420 (RGB24 already verified above).
    for (PixelFormat fmt : {PixelFormat::kRGBA32, PixelFormat::kNV12, PixelFormat::kYUV420}) {
        ViewDescriptor fmt_cam = cam;
        fmt_cam.output_format = fmt;
        SubscribedChannels col_only{};
        col_only.perspective_color = true;
        auto rf = renderer.RenderFrameGroup(snap, {fmt_cam}, col_only);
        ASSERT_TRUE(rf.ok) << rf.message;
        ASSERT_EQ(rf.views.size(), 1u);
        size_t expected_bytes = (fmt == PixelFormat::kRGBA32)
                                    ? (320u * 180u * 4u)
                                    : (320u * 180u * 3u / 2u);
        EXPECT_EQ(rf.views[0].encoded_color.size(), expected_bytes);
    }

    // Verify 2-layer automotive clearcoat: clearcoat=0 vs clearcoat=1 measurably changes sedan brightness!
    snap.actors[1].pose.translation.y = 0.0f;
    OpticalMaterialParams paint_no_cc{};
    paint_no_cc.base_color = {0.06f, 0.12f, 0.35f};
    paint_no_cc.metallic = 0.2f;
    paint_no_cc.roughness = 0.45f;
    paint_no_cc.clearcoat = 0.0f;
    paint_no_cc.clearcoat_roughness = 0.05f;
    paint_no_cc.clearcoat_ior = 1.5f;

    OpticalMaterialParams paint_full_cc = paint_no_cc;
    paint_full_cc.clearcoat = 1.0f;

    renderer.RegisterMaterial({BuiltinMaterialId::kCarPaint, 1}, paint_no_cc, MaterialCategory::kAutomotive);
    auto r_nocc = renderer.RenderFrameGroup(snap, {cam}, all_persp);
    ASSERT_TRUE(r_nocc.ok);

    renderer.RegisterMaterial({BuiltinMaterialId::kCarPaint, 1}, paint_full_cc, MaterialCategory::kAutomotive);
    auto r_cc = renderer.RenderFrameGroup(snap, {cam}, all_persp);
    ASSERT_TRUE(r_cc.ok);

    double lum_nocc = 0.0, lum_cc = 0.0;
    uint32_t matched_px = 0;
    for (size_t i = 0; i < r_nocc.views[0].instance_ids.size(); ++i) {
        if (r_nocc.views[0].instance_ids[i] == 2u && r_cc.views[0].instance_ids[i] == 2u) {
            const auto& c0 = r_nocc.views[0].hdr_color[i];
            const auto& c1 = r_cc.views[0].hdr_color[i];
            lum_nocc += 0.2126 * c0.x + 0.7152 * c0.y + 0.0722 * c0.z;
            lum_cc += 0.2126 * c1.x + 0.7152 * c1.y + 0.0722 * c1.z;
            matched_px++;
        }
    }
    ASSERT_GT(matched_px, 400u);
    EXPECT_GT(lum_cc / matched_px, (lum_nocc / matched_px) * 1.02);

    // Verify wet road roughness modulation in MRT normal_roughness.z.
    snap.env_state.wetness = 0.0f;
    auto r_dry = renderer.RenderFrameGroup(snap, {cam}, all_persp);
    ASSERT_TRUE(r_dry.ok);
    snap.env_state.wetness = 0.9f;
    auto r_wet = renderer.RenderFrameGroup(snap, {cam}, all_persp);
    ASSERT_TRUE(r_wet.ok);
    double dry_rough = 0.0, wet_rough = 0.0;
    uint32_t road_matched = 0;
    for (size_t i = 0; i < r_dry.views[0].instance_ids.size(); ++i) {
        if (r_dry.views[0].instance_ids[i] == 1u && r_wet.views[0].instance_ids[i] == 1u) {
            dry_rough += r_dry.views[0].normal_roughness[i].z;
            wet_rough += r_wet.views[0].normal_roughness[i].z;
            road_matched++;
        }
    }
    ASSERT_GT(road_matched, 1000u);
    EXPECT_LT(wet_rough / road_matched, (dry_rough / road_matched) * 0.5);

    // Pure state-only RenderFrameGroup launches ZERO GPU passes.
    SubscribedChannels state_only{};
    auto r_state_only = renderer.RenderFrameGroup(snap, {cam}, state_only);
    ASSERT_TRUE(r_state_only.ok);
    EXPECT_TRUE(r_state_only.compiled_graph.execution_order.empty());
    EXPECT_TRUE(r_state_only.views.empty());

    // Confirm static mesh was NOT re-uploaded across multiple frames.
    EXPECT_EQ(renderer.Scene().Meshes().UploadCount(BuiltinMeshId::kSedanVehicle), 1u);
    EXPECT_GE(metrics.GetCounter("gpu.frames_rendered"), 2u);
}

// ============================================================================
// 5. REAL Vulkan Headless Fisheye Compute Render (190° FOV Ray LUT)
// ============================================================================

TEST(VulkanRendererTest, RealHeadlessFisheye190DegComputeRaycast) {
    VulkanRenderer renderer;
    ASSERT_TRUE(renderer.Initialize().ok);
    ASSERT_TRUE(renderer.Warmup().ok);

    MeshAssetLibrary mesh_lib(true);
    ASSERT_TRUE(renderer.RegisterMesh(*mesh_lib.FindById(BuiltinMeshId::kRoadSegment)));
    ASSERT_TRUE(renderer.RegisterMesh(*mesh_lib.FindById(BuiltinMeshId::kSedanVehicle)));
    ASSERT_TRUE(renderer.RegisterMesh(*mesh_lib.FindById(BuiltinMeshId::kBuilding)));

    MaterialDatabase mat_db(true);
    TestWorldSnapshot snap;
    renderer.SyncMaterialsFromDatabase(
        mat_db,
        {{BuiltinMaterialId::kAsphalt, 1},
         {BuiltinMaterialId::kCarPaint, 1},
         {BuiltinMaterialId::kConcrete, 1}},
        snap.env_state, 1);

    // Road underneath, sedan ahead at x=10m, side wall slightly behind camera (x=-0.5m, y=4.0m)
    // to exercise >=190° FOV rays with z <= 0 in camera optical frame!
    ActorSnapshot road{};
    road.entity = {10, 1};
    road.mesh_id = BuiltinMeshId::kRoadSegment;
    road.pose = Transform3f{{-10.0f, 0.0f, 0.0f}, Quatf::Identity()};
    road.material = {BuiltinMaterialId::kAsphalt, 1};
    road.semantic_class_id = SemanticClassId::kRoad;

    ActorSnapshot sedan{};
    sedan.entity = {20, 1};
    sedan.mesh_id = BuiltinMeshId::kSedanVehicle;
    sedan.pose = Transform3f{{8.0f, 0.0f, 0.0f}, Quatf::Identity()};
    sedan.material = {BuiltinMaterialId::kCarPaint, 1};
    sedan.semantic_class_id = SemanticClassId::kVehicle;

    ActorSnapshot side_building{};
    side_building.entity = {30, 1};
    side_building.mesh_id = BuiltinMeshId::kBuilding;
    side_building.pose = Transform3f{{-0.5f, 12.0f, 0.0f}, Quatf::Identity()};
    side_building.material = {BuiltinMaterialId::kConcrete, 1};
    side_building.semantic_class_id = SemanticClassId::kBuilding;

    snap.actors = {road, sedan, side_building};

    // Build 190° OpenCV Fisheye model + FP32 Ray Direction LUT via sim_sensors!
    OpenCvFisheyeParams fparams{};
    fparams.intrinsics = {160, 120, 46.0f, 46.0f, 79.5f, 59.5f, 0.0f};
    fparams.k1 = -0.02f;
    fparams.k2 = 0.004f;
    fparams.max_fov_rad = 190.0f * kPiF / 180.0f;
    OpenCvFisheyeCameraModel fisheye_model(fparams);

    RayLutCache lut_cache;
    RayLutKey lut_key = RayLutKey::FromOpenCvFisheye(fisheye_model);
    auto lut = lut_cache.GetOrBuild(lut_key, fisheye_model);
    ASSERT_NE(lut, nullptr);

    // Verify the LUT contains valid rays with z <= 0 (FOV > 180°).
    uint32_t back_hemisphere_rays = 0;
    for (const auto& r : lut->rays) {
        if (r.w > 0.5f && r.z <= 0.0f) back_hemisphere_rays++;
    }
    EXPECT_GT(back_hemisphere_rays, 100u);

    ViewDescriptor fview{};
    fview.camera_id = "fisheye_front";
    fview.projection_kind = CameraProjectionKind::kFisheye;
    fview.t_world_cam = MakeForwardCameraExtrinsics({0.0f, 0.0f, 1.4f});
    fview.intrinsics = fparams.intrinsics;
    fview.max_fov_rad = fparams.max_fov_rad;
    fview.ray_lut = lut;
    fview.output_format = PixelFormat::kRGB24;

    SubscribedChannels ch{};
    ch.fisheye_color = true;
    ch.fisheye_depth = true;
    ch.fisheye_instance = true;

    auto res = renderer.RenderFrameGroup(snap, {fview}, ch);
    ASSERT_TRUE(res.ok) << res.message;
    ASSERT_EQ(res.views.size(), 1u);
    const auto& out = res.views[0];
    EXPECT_EQ(out.width, 160u);
    EXPECT_EQ(out.height, 120u);
    EXPECT_EQ(out.encoded_color.size(), 160u * 120u * 3u);

    uint32_t road_hits = 0, sedan_hits = 0, sky_px = 0, non_black_px = 0;
    for (size_t i = 0; i < out.instance_ids.size(); ++i) {
        if (out.hdr_color[i].x + out.hdr_color[i].y + out.hdr_color[i].z > 0.05f) {
            non_black_px++;
        }
        if (out.instance_ids[i] == 10u) {
            road_hits++;
            EXPECT_GT(out.depth_m[i], 0.5f);
        } else if (out.instance_ids[i] == 20u) {
            sedan_hits++;
            EXPECT_GT(out.depth_m[i], 4.0f);
            EXPECT_LT(out.depth_m[i], 12.0f);
        } else if (out.instance_ids[i] == 0u && lut->rays[i].w > 0.5f) {
            sky_px++;
        }
    }
    EXPECT_GT(road_hits, 500u);
    EXPECT_GT(sedan_hits, 50u);
    EXPECT_GT(sky_px, 500u);
    EXPECT_GT(non_black_px, 3000u);
}

// ============================================================================
// 6. Independent RT LOD Proxies, Transparent Glass Multi-Hit & Lighting Tiers
// ============================================================================

TEST(RaytracingAndLightingTest, IndependentLodRangingProxyAndTransparentGlassAndReflectionTiers) {
    SceneRaycastBackend rt;

    // Entity 100: Visual LODs 0..4 shift in x, while Ranging proxy stays fixed at x in [10, 11].
    RayInstanceProxySet inst{};
    inst.entity = {100, 1};
    inst.mesh_id = 100;
    inst.pose = Transform3f::Identity();
    inst.material = {BuiltinMaterialId::kCarPaint, 1};
    inst.semantic_class_id = SemanticClassId::kVehicle;
    for (uint32_t lod = 0; lod <= 4; ++lod) {
        float offset = static_cast<float>(lod) * 0.5f;
        MeshLod ml{};
        ml.lod_level = lod;
        ml.geometry = MakeBoxGeometry({10.0f + offset, -1.0f, 0.0f},
                                      {11.0f + offset, 1.0f, 2.0f},
                                      BuiltinMaterialId::kCarPaint,
                                      SemanticClassId::kVehicle);
        inst.visual_lods.push_back(std::move(ml));
    }
    inst.ranging_proxy = MakeBoxGeometry({10.0f, -1.0f, 0.0f}, {11.0f, 1.0f, 2.0f},
                                         BuiltinMaterialId::kCarPaint, SemanticClassId::kVehicle);
    inst.reflection_proxy = inst.ranging_proxy;
    inst.shadow_proxy = inst.ranging_proxy;
    rt.UpsertCustom(std::move(inst));

    RayQuery ranging_q{};
    ranging_q.origin = {0.0f, 0.0f, 1.0f};
    ranging_q.direction = {1.0f, 0.0f, 0.0f};
    ranging_q.layer = RayProxyLayer::kRanging;

    RayQuery visual_q = ranging_q;
    visual_q.layer = RayProxyLayer::kVisual;

    RayHit baseline = rt.TraceRay(ranging_q);
    ASSERT_TRUE(baseline.hit);
    EXPECT_EQ(baseline.entity.id, 100u);
    EXPECT_NEAR(baseline.distance, 10.0f, 1e-4f);

    // Continuously switch Visual LOD 0..4 -> Ranging hit ID & distance MUST remain identical!
    for (uint32_t lod = 0; lod <= 4; ++lod) {
        ASSERT_TRUE(rt.SetVisualLod({100, 1}, lod));
        RayHit r_hit = rt.TraceRay(ranging_q);
        ASSERT_TRUE(r_hit.hit);
        EXPECT_EQ(r_hit.entity, baseline.entity);
        EXPECT_NEAR(r_hit.distance, baseline.distance, 1e-6f);

        RayHit v_hit = rt.TraceRay(visual_q);
        ASSERT_TRUE(v_hit.hit);
        EXPECT_NEAR(v_hit.distance, 10.0f + static_cast<float>(lod) * 0.5f, 1e-4f);
    }

    // Transparent glass window at x=8m + pedestrian behind glass at x=12m.
    rt.Clear();
    RayInstanceProxySet window{};
    window.entity = {200, 1};
    window.pose = Transform3f::Identity();
    window.material = {BuiltinMaterialId::kAutomotiveGlass, 1};
    window.semantic_class_id = SemanticClassId::kVehicle;
    window.is_transparent = true;
    window.ranging_proxy = MakeBoxGeometry({8.0f, -1.0f, 0.0f}, {8.02f, 1.0f, 2.0f},
                                           BuiltinMaterialId::kAutomotiveGlass,
                                           SemanticClassId::kVehicle);
    rt.UpsertCustom(std::move(window));

    RayInstanceProxySet ped{};
    ped.entity = {201, 1};
    ped.pose = Transform3f::Identity();
    ped.material = {BuiltinMaterialId::kPedestrianRubber, 1};
    ped.semantic_class_id = SemanticClassId::kPedestrian;
    ped.is_transparent = false;
    ped.ranging_proxy = MakeBoxGeometry({12.0f, -0.4f, 0.0f}, {12.5f, 0.4f, 1.75f},
                                        BuiltinMaterialId::kPedestrianRubber,
                                        SemanticClassId::kPedestrian);
    rt.UpsertCustom(std::move(ped));

    RayHit first_iface = rt.TraceWithTransparentRule(ranging_q, TransparentLabelRule::kFirstInterface);
    ASSERT_TRUE(first_iface.hit);
    EXPECT_EQ(first_iface.entity.id, 200u);
    EXPECT_TRUE(first_iface.is_transparent);
    EXPECT_NEAR(first_iface.distance, 8.0f, 1e-3f);

    RayHit through_glass = rt.TraceWithTransparentRule(ranging_q, TransparentLabelRule::kThroughGlass);
    ASSERT_TRUE(through_glass.hit);
    EXPECT_EQ(through_glass.entity.id, 201u);
    EXPECT_EQ(through_glass.semantic_class_id, SemanticClassId::kPedestrian);
    EXPECT_FALSE(through_glass.is_transparent);
    EXPECT_NEAR(through_glass.distance, 12.0f, 1e-3f);

    // Lighting system: 3-tier DDGI cascades + strictly energy-conserving reflection selector.
    LightingSystem lighting;
    const auto& cascades = lighting.Cascades();
    EXPECT_FLOAT_EQ(cascades[0].radius_m, 15.0f);
    EXPECT_FLOAT_EQ(cascades[0].probe_spacing_m, 1.0f);
    EXPECT_FLOAT_EQ(cascades[1].radius_m, 50.0f);
    EXPECT_FLOAT_EQ(cascades[1].probe_spacing_m, 3.0f);
    EXPECT_FLOAT_EQ(cascades[2].radius_m, 150.0f);
    EXPECT_FLOAT_EQ(cascades[2].probe_spacing_m, 8.0f);

    lighting.UpdateDdgiCascades({12.4f, -3.2f, 0.5f}, 1);
    EXPECT_TRUE(lighting.Cascades()[0].valid);

    // Test RT priority surface: never sums SSR + RT + EnvProbe, sum == 1.0.
    ReflectionSelectionInput rt_in{};
    rt_in.roughness = 0.1f;
    rt_in.ssr_enabled = true;
    rt_in.ssr_confidence = 0.9f;
    rt_in.rt_available = true;
    rt_in.rt_budget_available = true;
    rt_in.is_priority_surface = true;
    rt_in.distance_m = 20.0f;
    auto w_rt = lighting.SelectReflectionWeights(rt_in);
    EXPECT_NEAR(w_rt.TotalWeight(), 1.0f, 1e-6f);
    EXPECT_FLOAT_EQ(w_rt.ssr_weight, 0.0f);
    EXPECT_FLOAT_EQ(w_rt.rt_weight, 1.0f);
    EXPECT_EQ(w_rt.primary_tier, ReflectionTier::kHardwareRayTraced);

    // Test SSR fallback when RT unavailable: rt_weight == 0, ssr + env == 1.0.
    rt_in.rt_available = false;
    auto w_ssr = lighting.SelectReflectionWeights(rt_in);
    EXPECT_NEAR(w_ssr.TotalWeight(), 1.0f, 1e-6f);
    EXPECT_FLOAT_EQ(w_ssr.rt_weight, 0.0f);
    EXPECT_NEAR(w_ssr.ssr_weight, 0.9f, 1e-6f);
    EXPECT_NEAR(w_ssr.env_probe_weight, 0.1f, 1e-6f);
}

// ============================================================================
// 7. Temporal History Reset Manager (6 Reset Events + ENU Chunk Origin Shift)
// ============================================================================

TEST(TemporalHistoryTest, SixResetEventsAndHistoryPreservingChunkOriginShift) {
    TemporalHistoryManager mgr;
    ViewTable view_table;
    ViewHistoryKey key{1, "front_main", 1, 1920, 1080};

    auto prime_history = [&]() {
        mgr.RecordValidFrame(key, Transform3f{{100.0f, 50.0f, 1.5f}, Quatf::Identity()});
        mgr.RecordValidFrame(key, Transform3f{{101.0f, 50.0f, 1.5f}, Quatf::Identity()});
        mgr.RecordValidSharedLightingFrame();
        const auto* h = mgr.FindViewHistory(key);
        ASSERT_NE(h, nullptr);
        ASSERT_TRUE(h->denoise_valid && h->taa_valid && h->exposure_valid &&
                    h->motion_vector_valid && h->reflection_valid);
        ASSERT_TRUE(mgr.SharedHistory().ddgi_probes_valid);
    };

    // Pure ENU chunk origin shift MUST preserve ALL histories and reproject camera pose cleanly!
    prime_history();
    TemporalResetRequest shift_req{};
    shift_req.event = TemporalResetEvent::kChunkOriginShift;
    shift_req.origin_shift_delta_m = {256.0f, 0.0f, 0.0f};
    shift_req.new_tile_x = 1;
    mgr.HandleEvent(shift_req, &view_table);
    {
        const auto* h = mgr.FindViewHistory(key);
        EXPECT_TRUE(h->denoise_valid);
        EXPECT_TRUE(h->taa_valid);
        EXPECT_TRUE(h->exposure_valid);
        EXPECT_TRUE(h->motion_vector_valid);
        EXPECT_TRUE(h->reflection_valid);
        EXPECT_TRUE(mgr.SharedHistory().ddgi_probes_valid);
        EXPECT_NEAR(h->last_camera_pose_world.translation.x, 101.0f - 256.0f, 1e-4f);
        EXPECT_EQ(h->origin_tile_x, 1);
    }

    // 1. SceneReset clears everything & bumps world_generation.
    uint64_t gen_before = mgr.WorldGeneration();
    mgr.HandleEvent({TemporalResetEvent::kSceneReset, "", false}, &view_table);
    EXPECT_GT(mgr.WorldGeneration(), gen_before);
    EXPECT_FALSE(mgr.FindViewHistory(key)->denoise_valid);
    EXPECT_FALSE(mgr.FindViewHistory(key)->motion_vector_valid);
    EXPECT_FALSE(mgr.SharedHistory().ddgi_probes_valid);

    // 2. EgoTeleport clears reprojection & marks first-frame motion vectors invalid.
    prime_history();
    mgr.HandleEvent({TemporalResetEvent::kEgoTeleport, "front_main", false}, &view_table);
    EXPECT_FALSE(mgr.FindViewHistory(key)->denoise_valid);
    EXPECT_FALSE(mgr.FindViewHistory(key)->taa_valid);
    EXPECT_FALSE(mgr.FindViewHistory(key)->motion_vector_valid);

    // 3. CalibrationOrResolutionChange resets view & requests ray LUT rebuild when projection changed.
    prime_history();
    TemporalResetRequest cal_req{};
    cal_req.event = TemporalResetEvent::kCalibrationOrResolutionChange;
    cal_req.target_camera_id = "front_main";
    cal_req.projection_params_changed = true;
    mgr.HandleEvent(cal_req, &view_table);
    EXPECT_FALSE(mgr.FindViewHistory(key)->denoise_valid);
    EXPECT_TRUE(mgr.FindViewHistory(key)->ray_lut_needs_rebuild);

    // 4. AbruptWeatherChange invalidates lighting/reflection/exposure/denoise, preserves motion vectors.
    prime_history();
    mgr.HandleEvent({TemporalResetEvent::kAbruptWeatherChange, "", false}, &view_table);
    EXPECT_FALSE(mgr.SharedHistory().ddgi_probes_valid);
    EXPECT_FALSE(mgr.FindViewHistory(key)->reflection_valid);
    EXPECT_FALSE(mgr.FindViewHistory(key)->exposure_valid);
    EXPECT_FALSE(mgr.FindViewHistory(key)->denoise_valid);
    EXPECT_TRUE(mgr.FindViewHistory(key)->motion_vector_valid);

    // 5. RollbackRestore (incompatible checkpoint invalidates & requires warmup).
    prime_history();
    TemporalResetRequest rb_req{};
    rb_req.event = TemporalResetEvent::kRollbackRestore;
    rb_req.checkpoint_compatible = false;
    mgr.HandleEvent(rb_req, &view_table);
    EXPECT_FALSE(mgr.FindViewHistory(key)->denoise_valid);
    EXPECT_TRUE(mgr.FindViewHistory(key)->needs_warmup_frame);

    // 6. SensorReenableOrGpuMigrate clears affected sensor history & shared lighting on GPU migrate.
    prime_history();
    TemporalResetRequest mig_req{};
    mig_req.event = TemporalResetEvent::kSensorReenableOrGpuMigrate;
    mig_req.target_camera_id = "front_main";
    mig_req.is_gpu_migration = true;
    mgr.HandleEvent(mig_req, &view_table);
    EXPECT_FALSE(mgr.FindViewHistory(key)->denoise_valid);
    EXPECT_FALSE(mgr.SharedHistory().ddgi_probes_valid);
}

}  // namespace
}  // namespace gs
