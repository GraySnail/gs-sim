#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "engine/assets/mesh_asset.hpp"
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

void AppendMesh(MeshGeometry& dst, const MeshGeometry& src) {
    uint32_t voff = static_cast<uint32_t>(dst.vertices.size());
    dst.vertices.insert(dst.vertices.end(), src.vertices.begin(), src.vertices.end());
    for (uint32_t idx : src.indices) {
        dst.indices.push_back(idx + voff);
    }
    dst.primitive_mappings.insert(dst.primitive_mappings.end(),
                                  src.primitive_mappings.begin(),
                                  src.primitive_mappings.end());
    dst.RecomputeBounds();
}

// Multi-material sedan vehicle: clearcoat metallic body, tinted glass cabin, dark interior,
// rubber tires, alloy hubs, warm-white headlights, and deep red taillights!
MeshGeometry BuildMultiMaterialSedan() {
    MeshGeometry g;
    // Lower body (metallic clearcoat crimson mat=4)
    AppendMesh(g, MakeBoxMesh({-2.25f, -0.92f, 0.30f}, {2.25f, 0.92f, 0.92f}, 4u, SemanticClassId::kVehicle, 1u));
    // Dark cabin interior (mat=6)
    AppendMesh(g, MakeBoxMesh({-1.15f, -0.70f, 0.92f}, {0.95f, 0.70f, 1.38f}, 6u, SemanticClassId::kVehicle, 2u));
    // Tinted glass wrap around cabin (mat=5)
    AppendMesh(g, MakeBoxMesh({-1.28f, -0.82f, 0.92f}, {1.08f, 0.82f, 1.44f}, 5u, SemanticClassId::kVehicle, 3u));
    // Roof clearcoat panel (mat=4)
    AppendMesh(g, MakeBoxMesh({-1.25f, -0.80f, 1.44f}, {1.02f, 0.80f, 1.50f}, 4u, SemanticClassId::kVehicle, 4u));
    // 4 Rubber tires (mat=7) + Alloy wheel faces (mat=8)
    const std::array<Vec2f, 4> wheel_xy = {
        Vec2f{1.35f, -0.88f}, Vec2f{1.35f, 0.88f}, Vec2f{-1.35f, -0.88f}, Vec2f{-1.35f, 0.88f}
    };
    for (const auto& w : wheel_xy) {
        AppendMesh(g, MakeBoxMesh({w.x - 0.33f, w.y - 0.14f, 0.0f}, {w.x + 0.33f, w.y + 0.14f, 0.66f},
                                  7u, SemanticClassId::kVehicle, 5u));
        AppendMesh(g, MakeBoxMesh({w.x - 0.18f, w.y - 0.16f, 0.15f}, {w.x + 0.18f, w.y + 0.16f, 0.51f},
                                  8u, SemanticClassId::kVehicle, 6u));
    }
    // Emissive taillights facing -X (toward following ego camera) (mat=10)
    AppendMesh(g, MakeBoxMesh({-2.29f, -0.80f, 0.58f}, {-2.23f, -0.45f, 0.78f}, 10u, SemanticClassId::kVehicle, 7u));
    AppendMesh(g, MakeBoxMesh({-2.29f, 0.45f, 0.58f}, {-2.23f, 0.80f, 0.78f}, 10u, SemanticClassId::kVehicle, 7u));
    // Emissive headlights facing +X (mat=9)
    AppendMesh(g, MakeBoxMesh({2.23f, -0.80f, 0.55f}, {2.29f, -0.45f, 0.76f}, 9u, SemanticClassId::kVehicle, 8u));
    AppendMesh(g, MakeBoxMesh({2.23f, 0.45f, 0.55f}, {2.29f, 0.80f, 0.76f}, 9u, SemanticClassId::kVehicle, 8u));
    return g;
}

MeshGeometry BuildArchitecturalBuilding() {
    MeshGeometry g;
    // Main brick/plaster building mass (mat=11)
    AppendMesh(g, MakeBoxMesh({-6.0f, -5.0f, 0.0f}, {6.0f, 5.0f, 14.0f}, 11u, SemanticClassId::kBuilding, 1u));
    // Glass window facade strip facing the road (-Y and +Y sides) (mat=12)
    AppendMesh(g, MakeBoxMesh({-5.2f, -5.06f, 2.0f}, {5.2f, -4.98f, 12.2f}, 12u, SemanticClassId::kBuilding, 2u));
    AppendMesh(g, MakeBoxMesh({-5.2f, 4.98f, 2.0f}, {5.2f, 5.06f, 12.2f}, 12u, SemanticClassId::kBuilding, 2u));
    return g;
}

void BuildPhotorealTestScene(std::vector<PhotorealMeshInput>& meshes,
                             std::vector<PhotorealInstanceInput>& instances) {
    meshes.clear();
    instances.clear();

    // Mesh 1: Asphalt road (x in [-20, 80], y in [-7.2, 7.2])
    meshes.push_back({1u, MakeBoxMesh({-20.0f, -7.2f, -0.15f}, {80.0f, 7.2f, 0.0f}, 1u, SemanticClassId::kRoad)});
    // Mesh 2: Concrete sidewalk slab
    meshes.push_back({2u, MakeBoxMesh({-20.0f, -2.5f, 0.0f}, {80.0f, 2.5f, 0.16f}, 2u, SemanticClassId::kCurb)});
    // Mesh 3: Multi-material sedan vehicle
    meshes.push_back({3u, BuildMultiMaterialSedan()});
    // Mesh 4: Architectural building with glass windows
    meshes.push_back({4u, BuildArchitecturalBuilding()});

    // Instance 10: Main asphalt road
    instances.push_back({1u, 10u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu});
    // Instance 11 & 12: Left & right concrete sidewalks
    instances.push_back({2u, 11u, Transform3f{{0.0f, 9.7f, 0.0f}, Quatf::Identity()}, {1, 1, 1}, 0u, 0u, {}, 0xFFu});
    instances.push_back({2u, 12u, Transform3f{{0.0f, -9.7f, 0.0f}, Quatf::Identity()}, {1, 1, 1}, 0u, 0u, {}, 0xFFu});
    // Instance 20: Lead sedan vehicle directly ahead at x = 11m, y = -1.2m
    instances.push_back({3u, 20u, Transform3f{{11.0f, -1.2f, 0.0f}, Quatf::Identity()}, {1, 1, 1},
                         0u, 0u, {0.68f, 0.06f, 0.05f, 1.0f}, 0xFFu});
    // Instance 21: Second metallic blue sedan ahead-left at x = 19m, y = 2.0m
    instances.push_back({3u, 21u, Transform3f{{19.0f, 2.0f, 0.0f}, Quatf::FromEulerZYX(0.0f, 0.0f, kPiF)}, {1, 1, 1},
                         0u, 0u, {0.06f, 0.20f, 0.58f, 1.0f}, 0xFFu});
    // Instance 30 & 31: Roadside architectural buildings flanking the road
    instances.push_back({4u, 30u, Transform3f{{22.0f, 17.5f, 0.0f}, Quatf::Identity()}, {1, 1, 1}, 0u, 0u, {}, 0xFFu});
    instances.push_back({4u, 31u, Transform3f{{26.0f, -17.5f, 0.0f}, Quatf::Identity()}, {1, 1, 1}, 0u, 0u, {}, 0xFFu});
}

double Luminance(const Vec4f& c) {
    return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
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
            // Only measure interior pixels of the same instance to avoid edge discontinuities.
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

// ============================================================================
// 1. Real VMA Allocator Active & Live Allocation Reporting in VulkanContext
// ============================================================================

TEST(VulkanPhotorealTest, RealVmaAllocatorActiveAndTracksAllocations) {
    VulkanContext ctx;
    VulkanContextConfig cfg{};
    cfg.app_name = "gs_vma_test";
    cfg.require_hardware_rt = true;
    VulkanInitResult init = ctx.Initialize(cfg);
    ASSERT_TRUE(init.ok) << init.message;

    ASSERT_NE(ctx.Allocator(), VK_NULL_HANDLE);
    VmaStats before = ctx.QueryVmaStats();
    EXPECT_TRUE(before.allocator_active);

    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VulkanBuffer buf{};
    VulkanImage img{};
    std::string err;
    ASSERT_TRUE(ctx.CreateBuffer(
        262144,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        host_mem, VramCategory::kMeshes, buf, &err)) << err;
    ASSERT_TRUE(buf.IsValid());
    ASSERT_NE(buf.allocation, VK_NULL_HANDLE);
    EXPECT_NE(buf.mapped, nullptr);
    EXPECT_NE(ctx.GetBufferDeviceAddress(buf.buffer), 0u);

    ASSERT_TRUE(ctx.CreateImage2DMipped(
        256, 256, 4, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
        VramCategory::kTextures, img, &err)) << err;
    ASSERT_TRUE(img.IsValid());
    ASSERT_NE(img.allocation, VK_NULL_HANDLE);
    EXPECT_EQ(img.mip_levels, 4u);

    VmaStats during = ctx.QueryVmaStats();
    EXPECT_TRUE(during.allocator_active);
    EXPECT_GE(during.allocation_count, before.allocation_count + 2u);
    EXPECT_GE(during.allocation_bytes, before.allocation_bytes + 262144u);
    EXPECT_GE(ctx.VramTracker().Snapshot().total_current_bytes, 262144u);

    ctx.DestroyBuffer(buf);
    ctx.DestroyImage(img);
    VmaStats after = ctx.QueryVmaStats();
    EXPECT_EQ(after.allocation_count, before.allocation_count);
    EXPECT_EQ(ctx.VramTracker().Snapshot().total_current_bytes, 0u);
}

// ============================================================================
// 2. Real CC0 2K Textures + 2K HDRI Sky + 3-Tier DDGI + Perspective & 190-deg Fisheye PT
// ============================================================================

TEST(VulkanPhotorealTest, EndToEndPhotorealPathTracerDdgiDenoiserAndFisheye) {
    VulkanContext ctx;
    VulkanContextConfig cfg{};
    cfg.app_name = "gs_photoreal_test";
    cfg.require_hardware_rt = true;
    cfg.require_timeline_semaphore = true;
    VulkanInitResult init = ctx.Initialize(cfg);
    ASSERT_TRUE(init.ok) << init.message;

    PhotorealVulkanRenderer renderer;
    std::string err;
    ASSERT_TRUE(renderer.Initialize(&ctx, AssetLibraryPath(), "", &err)) << err;

    // Verify real CC0 2K photogrammetry textures & 2K .hdr sky loaded from asset_library/!
    const PhotorealTextureStats& ts = renderer.TextureStats();
    EXPECT_GE(ts.pbr_base_loaded_from_disk, 6u);
    EXPECT_GE(ts.pbr_normal_loaded_from_disk, 6u);
    EXPECT_GE(ts.pbr_rough_loaded_from_disk, 6u);
    EXPECT_GE(ts.max_pbr_texture_width, 2048u);
    EXPECT_GE(ts.max_pbr_texture_height, 2048u);
    EXPECT_TRUE(ts.hdri_loaded_from_disk) << "Expected real 2K .hdr sky from asset_library/";
    EXPECT_GE(ts.hdri_width, 2048u);
    EXPECT_GE(ts.hdri_height, 1024u);

    // Verify VMA allocator holds real GPU allocations for the uploaded 2K textures + HDRI!
    VmaStats vma_tex = ctx.QueryVmaStats();
    EXPECT_TRUE(vma_tex.allocator_active);
    EXPECT_GT(vma_tex.allocation_count, 20u);
    EXPECT_GT(vma_tex.allocation_bytes, 32ULL * 1024ULL * 1024ULL);

    // Upload test scene (asphalt road + sidewalks + 2 multi-material sedans + 2 glass buildings).
    std::vector<PhotorealMeshInput> meshes;
    std::vector<PhotorealInstanceInput> instances;
    BuildPhotorealTestScene(meshes, instances);
    ASSERT_TRUE(renderer.UploadSceneMeshesAndInstances(meshes, instances, &err)) << err;
    EXPECT_EQ(renderer.BlasBuildCount(), 4u);
    EXPECT_EQ(renderer.TlasBuildCount(), 1u);

    // Explicitly run & verify the real 3-tier DDGI compute probe pass on the Vulkan TLAS!
    PhotorealEnvConfig wet_env = PhotorealEnvConfig::FromPreset(
        PhotorealEnvPreset::kPostRainWet, AssetLibraryPath());
    wet_env.spp = 4;
    wet_env.max_bounces = 3;
    wet_env.wetness = 0.90f;
    wet_env.sun_dir = Vec3f{0.35f, 0.20f, 0.91f}.Normalized();
    wet_env.sun_irradiance = 4.2f;
    wet_env.enable_denoiser = true;
    wet_env.enable_bloom = true;
    wet_env.enable_ddgi = true;
    ASSERT_TRUE(renderer.SetEnvironment(wet_env, &err)) << err;

    double ddgi_ms = 0.0;
    ASSERT_TRUE(renderer.UpdateDdgiProbes({0.0f, 0.0f, 1.5f}, true, &ddgi_ms, &err)) << err;
    EXPECT_EQ(renderer.DdgiUpdateCount(), 1u);

    std::vector<DdgiProbeData> probes;
    ASSERT_TRUE(renderer.ReadbackDdgiProbes(probes));
    ASSERT_EQ(probes.size(), PhotorealVulkanRenderer::kDdgiTotalProbes);
    uint32_t valid_probes = 0;
    uint32_t lit_probes = 0;
    double sh_dir_energy = 0.0;
    for (const auto& p : probes) {
        if (p.sh_dc.w > 0.5f) valid_probes++;
        if (p.sh_dc.x + p.sh_dc.y + p.sh_dc.z > 0.05f) lit_probes++;
        sh_dir_energy += std::abs(p.sh_z.x) + std::abs(p.sh_z.y) + std::abs(p.sh_z.z);
    }
    EXPECT_EQ(valid_probes, PhotorealVulkanRenderer::kDdgiTotalProbes);
    EXPECT_GT(lit_probes, 700u);
    EXPECT_GT(sh_dir_energy, 10.0) << "DDGI L1 directional SH coefficients should capture sky-vs-ground anisotropy";

    // ---- 2A. Render Perspective 320x180 @ 4 SPP (Wet Post-Rain Scene with Denoiser + Bloom + ACES) ----
    PhotorealCameraView persp_view{};
    persp_view.camera_id = "front_main";
    persp_view.projection_kind = CameraProjectionKind::kPerspective;
    persp_view.width = 320;
    persp_view.height = 180;
    persp_view.intrinsics = {320, 180, 275.0f, 275.0f, 159.5f, 89.5f, 0.0f};
    persp_view.t_world_cam = MakeForwardCameraExtrinsics({0.0f, -0.5f, 1.45f});
    persp_view.output_format = PixelFormat::kRGB24;
    persp_view.readback_hdr = true;
    persp_view.readback_raw_hdr = true;
    persp_view.readback_depth = true;
    persp_view.readback_normals = true;
    persp_view.readback_ids = true;

    PhotorealRenderOutput out_wet{};
    ASSERT_TRUE(renderer.RenderCamera(persp_view, out_wet, &err)) << err;
    ASSERT_TRUE(out_wet.ok);
    ASSERT_EQ(out_wet.encoded_color.size(), 320u * 180u * 3u);
    ASSERT_EQ(out_wet.hdr_color.size(), 320u * 180u);
    ASSERT_EQ(out_wet.raw_hdr_color.size(), 320u * 180u);
    ASSERT_EQ(out_wet.instance_ids.size(), 320u * 180u);
    EXPECT_GT(out_wet.total_gpu_ms, 0.0);

    uint32_t non_black_rgb = 0;
    uint32_t road_px = 0, car_px = 0, bldg_px = 0, sky_px = 0;
    uint32_t valid_depth_px = 0;
    double max_hdr_lum = 0.0;
    double min_road_lum = 1e9, max_road_lum = 0.0;

    // Compare asphalt directly underneath/beside lead car (shadowed contact zone) vs open sunlit asphalt!
    uint32_t under_car_road_px = 0, open_road_px = 0;
    double under_car_lum_sum = 0.0, open_road_lum_sum = 0.0;

    for (uint32_t y = 0; y < out_wet.height; ++y) {
        for (uint32_t x = 0; x < out_wet.width; ++x) {
            size_t i = static_cast<size_t>(y) * out_wet.width + x;
            const auto& h = out_wet.hdr_color[i];
            ASSERT_TRUE(std::isfinite(h.x) && std::isfinite(h.y) && std::isfinite(h.z));

            double lum = Luminance(h);
            max_hdr_lum = std::max(max_hdr_lum, lum);
            uint8_t r8 = out_wet.encoded_color[i * 3 + 0];
            uint8_t g8 = out_wet.encoded_color[i * 3 + 1];
            uint8_t b8 = out_wet.encoded_color[i * 3 + 2];
            if (r8 > 8 || g8 > 8 || b8 > 8) non_black_rgb++;

            uint32_t iid = out_wet.instance_ids[i];
            if (iid == 0u) {
                sky_px++;
                EXPECT_FLOAT_EQ(out_wet.depth_m[i], 0.0f);
            } else {
                valid_depth_px++;
                EXPECT_GT(out_wet.depth_m[i], 0.05f);
            }
            if (iid == 10u) {
                road_px++;
                min_road_lum = std::min(min_road_lum, lum);
                max_road_lum = std::max(max_road_lum, lum);
                // Check road pixel immediately below a car pixel (under-car shadow zone!)
                bool below_car = (y >= 3 && out_wet.instance_ids[(y - 3) * out_wet.width + x] == 20u);
                if (below_car) {
                    under_car_road_px++;
                    under_car_lum_sum += lum;
                } else if (x < 70 && y > 125) {
                    open_road_px++;
                    open_road_lum_sum += lum;
                }
            } else if (iid == 20u || iid == 21u) {
                car_px++;
                EXPECT_EQ(out_wet.semantic_ids[i], SemanticClassId::kVehicle);
            } else if (iid == 30u || iid == 31u) {
                bldg_px++;
                EXPECT_EQ(out_wet.semantic_ids[i], SemanticClassId::kBuilding);
            }
        }
    }

    EXPECT_GT(non_black_rgb, 45000u) << "Perspective photoreal frame should be richly lit and non-blank";
    EXPECT_GT(road_px, 12000u);
    EXPECT_GT(car_px, 800u);
    EXPECT_GT(bldg_px, 1500u);
    EXPECT_GT(sky_px, 8000u);
    EXPECT_GT(max_hdr_lum, 1.5) << "Expected realistic HDR dynamic range (sky / specular / LED lights)";
    EXPECT_GT(max_road_lum - min_road_lum, 0.25) << "Wet road should exhibit strong puddle/marking dynamic range";

    ASSERT_GT(under_car_road_px, 25u);
    ASSERT_GT(open_road_px, 500u);
    double mean_under_car = under_car_lum_sum / static_cast<double>(under_car_road_px);
    double mean_open_road = open_road_lum_sum / static_cast<double>(open_road_px);
    EXPECT_LT(mean_under_car, mean_open_road * 0.80)
        << "Expected measurable under-car contact shadow darkening! under_car="
        << mean_under_car << " open_road=" << mean_open_road;

    // Verify Edge-Avoiding A-Trous Bilateral Denoiser reduces Monte Carlo spatial noise variance!
    double raw_var = ComputeLocalSpatialVariance(out_wet.raw_hdr_color, out_wet.instance_ids, 320, 180, 10u);
    double den_var = ComputeLocalSpatialVariance(out_wet.hdr_color, out_wet.instance_ids, 320, 180, 10u);
    EXPECT_GT(raw_var, 0.0);
    EXPECT_LT(den_var, raw_var * 0.70)
        << "A-Trous denoiser must reduce spatial variance on road! raw=" << raw_var << " den=" << den_var;

    // ---- 2B. Compare Wet Puddles (wetness=0.90) vs Dry Asphalt (wetness=0.0) ----
    PhotorealEnvConfig dry_env = wet_env;
    dry_env.wetness = 0.0f;
    ASSERT_TRUE(renderer.SetEnvironment(dry_env, &err)) << err;
    PhotorealRenderOutput out_dry{};
    ASSERT_TRUE(renderer.RenderCamera(persp_view, out_dry, &err)) << err;

    double road_wet_dry_diff = 0.0;
    uint32_t road_compared = 0;
    for (size_t i = 0; i < out_wet.hdr_color.size(); ++i) {
        if (out_wet.instance_ids[i] == 10u) {
            road_wet_dry_diff += std::abs(Luminance(out_wet.hdr_color[i]) - Luminance(out_dry.hdr_color[i]));
            road_compared++;
        }
    }
    ASSERT_GT(road_compared, 10000u);
    EXPECT_GT(road_wet_dry_diff / static_cast<double>(road_compared), 0.025)
        << "Wet puddles + mirror reflections must measurably alter asphalt radiance vs dry road";

    // Restore wet preset for Fisheye + NV12/YUV420 checks.
    ASSERT_TRUE(renderer.SetEnvironment(wet_env, &err)) << err;

    // ---- 2C. Dynamic TLAS Update WITHOUT rebuilding static BLASes ----
    instances[3].transform.translation.x = 13.5f;  // Move lead car +2.5m forward
    ASSERT_TRUE(renderer.UpdateInstances(instances, &err)) << err;
    EXPECT_EQ(renderer.BlasBuildCount(), 4u) << "Static BLASes must NOT rebuild on dynamic TLAS update!";
    EXPECT_EQ(renderer.TlasBuildCount(), 1u);
    EXPECT_EQ(renderer.TlasUpdateCount(), 1u);

    // ---- 2D. Render 190-deg OpenCV Fisheye (256x216 @ 4 SPP) on the EXACT SAME TLAS! ----
    OpenCvFisheyeParams fp{};
    fp.intrinsics = {256, 216, 72.0f, 72.0f, 127.5f, 107.5f, 0.0f};
    fp.k1 = -0.02f;
    fp.k2 = 0.004f;
    fp.max_fov_rad = 190.0f * kPiF / 180.0f;
    OpenCvFisheyeCameraModel fisheye_model(fp);

    RayLutCache lut_cache;
    auto ray_lut = lut_cache.GetOrBuild(RayLutKey::FromOpenCvFisheye(fisheye_model), fisheye_model);
    ASSERT_NE(ray_lut, nullptr);

    PhotorealCameraView fish_view{};
    fish_view.camera_id = "surround_front_190";
    fish_view.projection_kind = CameraProjectionKind::kFisheye;
    fish_view.width = 256;
    fish_view.height = 216;
    fish_view.ray_lut = ray_lut;
    fish_view.t_world_cam = MakeForwardCameraExtrinsics({0.0f, -0.5f, 1.45f});
    fish_view.output_format = PixelFormat::kNV12;
    fish_view.readback_hdr = true;
    fish_view.readback_depth = true;
    fish_view.readback_ids = true;

    PhotorealRenderOutput out_fish{};
    ASSERT_TRUE(renderer.RenderCamera(fish_view, out_fish, &err)) << err;
    ASSERT_TRUE(out_fish.ok);
    EXPECT_EQ(out_fish.width, 256u);
    EXPECT_EQ(out_fish.height, 216u);
    EXPECT_EQ(out_fish.encoded_color.size(), 256u * 216u * 3u / 2u);  // Exact NV12 bytes!

    uint32_t fish_road_px = 0, fish_car_px = 0, fish_bldg_px = 0, fish_lit_px = 0;
    double fish_car20_depth_sum = 0.0;
    uint32_t fish_car20_px = 0;
    for (size_t i = 0; i < out_fish.hdr_color.size(); ++i) {
        if (Luminance(out_fish.hdr_color[i]) > 0.03) fish_lit_px++;
        uint32_t iid = out_fish.instance_ids[i];
        if (iid == 10u) {
            fish_road_px++;
        } else if (iid == 20u || iid == 21u) {
            fish_car_px++;
            if (iid == 20u) {
                fish_car20_depth_sum += out_fish.depth_m[i];
                fish_car20_px++;
            }
        } else if (iid == 30u || iid == 31u) {
            fish_bldg_px++;
        }
    }
    EXPECT_GT(fish_lit_px, 20000u);
    EXPECT_GT(fish_road_px, 8000u);
    EXPECT_GT(fish_car_px, 80u);
    EXPECT_GT(fish_bldg_px, 1000u);
    ASSERT_GT(fish_car20_px, 40u);
    double mean_car20_depth = fish_car20_depth_sum / static_cast<double>(fish_car20_px);
    EXPECT_GT(mean_car20_depth, 10.5) << "Lead car moved +2.5m forward via dynamic TLAS update";
    EXPECT_LT(mean_car20_depth, 14.5);

    // Verify YUV420 and RGBA32 output encoding exact byte counts too.
    fish_view.output_format = PixelFormat::kYUV420;
    PhotorealRenderOutput out_yuv{};
    ASSERT_TRUE(renderer.RenderCamera(fish_view, out_yuv, &err)) << err;
    EXPECT_EQ(out_yuv.encoded_color.size(), 256u * 216u * 3u / 2u);

    persp_view.output_format = PixelFormat::kRGBA32;
    persp_view.readback_raw_hdr = false;
    PhotorealRenderOutput out_rgba{};
    ASSERT_TRUE(renderer.RenderCamera(persp_view, out_rgba, &err)) << err;
    EXPECT_EQ(out_rgba.encoded_color.size(), 320u * 180u * 4u);
    EXPECT_EQ(out_rgba.encoded_color[3], 255u);

    // Verify GPU timing stages report real hardware pass durations (zero fabricated sub-splits,
    // and TLAS time is not redundantly re-billed on subsequent cameras without a TLAS rebuild).
    EXPECT_DOUBLE_EQ(out_rgba.stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k02_BlasTlas)], 0.0);
    EXPECT_DOUBLE_EQ(out_rgba.stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k03_Shadows)], 0.0);
    EXPECT_DOUBLE_EQ(out_rgba.stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k06_PbrDirectLighting)], 0.0);
    EXPECT_DOUBLE_EQ(out_rgba.stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k08_RtReflections)], 0.0);
    EXPECT_GT(out_rgba.stage_gpu_ms[static_cast<size_t>(GpuTimingStage::k04_PerspectiveGeometry)], 0.0);
}

// ============================================================================
// 3. Canonical PhotorealSlotToBuiltinMaterialId Mapping Sanity (Zero 3-Way Collision)
// ============================================================================

TEST(VulkanPhotorealTest, PhotorealSlotToBuiltinMaterialIdCoversAllSlots) {
    // 1 = Asphalt, 2 = Concrete, 3 = CarPaint/Metal, 4 = Glass/Lens,
    // 5 = RetroreflectiveSign, 6 = Rubber/Polymer, 7 = Vegetation.
    EXPECT_EQ(PhotorealSlotToBuiltinMaterialId(PhotorealMaterialSlot::kAsphalt), 1u);
    EXPECT_EQ(PhotorealSlotToBuiltinMaterialId(PhotorealMaterialSlot::kConcrete), 2u);
    EXPECT_EQ(PhotorealSlotToBuiltinMaterialId(PhotorealMaterialSlot::kBuildingWall), 2u);

    EXPECT_EQ(PhotorealSlotToBuiltinMaterialId(PhotorealMaterialSlot::kPaintRed), 3u);
    EXPECT_EQ(PhotorealSlotToBuiltinMaterialId(PhotorealMaterialSlot::kPaintSilver), 3u);
    EXPECT_EQ(PhotorealSlotToBuiltinMaterialId(PhotorealMaterialSlot::kChromeAlloy), 3u);
    EXPECT_EQ(PhotorealSlotToBuiltinMaterialId(PhotorealMaterialSlot::kPaintBlue), 3u);
    EXPECT_EQ(PhotorealSlotToBuiltinMaterialId(PhotorealMaterialSlot::kPaintWhite), 3u);
    EXPECT_EQ(PhotorealSlotToBuiltinMaterialId(PhotorealMaterialSlot::kPaintDark), 3u);
    EXPECT_EQ(PhotorealSlotToBuiltinMaterialId(PhotorealMaterialSlot::kMetalDark), 3u);

    EXPECT_EQ(PhotorealSlotToBuiltinMaterialId(PhotorealMaterialSlot::kCarGlass), 4u);
    EXPECT_EQ(PhotorealSlotToBuiltinMaterialId(PhotorealMaterialSlot::kBuildingGlass), 4u);
    EXPECT_EQ(PhotorealSlotToBuiltinMaterialId(PhotorealMaterialSlot::kEmissiveHeadlight), 4u);
    EXPECT_EQ(PhotorealSlotToBuiltinMaterialId(PhotorealMaterialSlot::kEmissiveTaillight), 4u);
    EXPECT_EQ(PhotorealSlotToBuiltinMaterialId(PhotorealMaterialSlot::kEmissiveGreen), 4u);
    EXPECT_EQ(PhotorealSlotToBuiltinMaterialId(PhotorealMaterialSlot::kEmissiveRed), 4u);
    EXPECT_EQ(PhotorealSlotToBuiltinMaterialId(PhotorealMaterialSlot::kEmissiveYellow), 4u);

    EXPECT_EQ(PhotorealSlotToBuiltinMaterialId(PhotorealMaterialSlot::kSignReflective), 5u);

    EXPECT_EQ(PhotorealSlotToBuiltinMaterialId(PhotorealMaterialSlot::kCarInterior), 6u);
    EXPECT_EQ(PhotorealSlotToBuiltinMaterialId(PhotorealMaterialSlot::kTireRubber), 6u);

    EXPECT_EQ(PhotorealSlotToBuiltinMaterialId(PhotorealMaterialSlot::kTreeBark), 7u);
    EXPECT_EQ(PhotorealSlotToBuiltinMaterialId(PhotorealMaterialSlot::kTreeFoliage), 7u);
    EXPECT_EQ(PhotorealSlotToBuiltinMaterialId(PhotorealMaterialSlot::kUrbanGround), 7u);

    // Every defined slot [1..23] must resolve to a valid BuiltinMaterialId in [1..7], and unknown falls back to 2.
    for (uint32_t s = 1u; s <= 23u; ++s) {
        uint32_t mapped = PhotorealSlotToBuiltinMaterialId(s);
        EXPECT_GE(mapped, 1u) << "slot=" << s;
        EXPECT_LE(mapped, 7u) << "slot=" << s;
    }
    EXPECT_EQ(PhotorealSlotToBuiltinMaterialId(0u), 2u);
    EXPECT_EQ(PhotorealSlotToBuiltinMaterialId(999u), 2u);
}

// ============================================================================
// 4. GPU-Direct Packed ISP Encoding Parity (RGB24 / NV12 / YUV420 vs CPU Reference)
// ============================================================================

TEST(VulkanPhotorealTest, GpuDirectPackedIspFormatsMatchCpuReference) {
    VulkanContext ctx;
    VulkanContextConfig cfg;
    cfg.app_name = "test_gpu_direct_packed_isp";
    cfg.require_hardware_rt = true;
    auto init = ctx.Initialize(cfg);
    ASSERT_TRUE(init.ok) << init.message;

    PhotorealVulkanRenderer renderer;
    std::string err;
    ASSERT_TRUE(renderer.Initialize(&ctx, "", "", &err)) << err;

    std::vector<PhotorealMeshInput> meshes;
    std::vector<PhotorealInstanceInput> instances;
    BuildPhotorealTestScene(meshes, instances);
    ASSERT_TRUE(renderer.UploadSceneMeshesAndInstances(meshes, instances, &err)) << err;

    PhotorealEnvConfig env = renderer.Environment();
    env.spp = 1;
    env.max_bounces = 2;
    env.enable_denoiser = true;
    env.enable_bloom = true;
    env.enable_ddgi = false;
    ASSERT_TRUE(renderer.SetEnvironment(env, &err)) << err;

    auto make_view = [](uint32_t w, uint32_t h, PixelFormat fmt,
                        ColorMatrix mat = ColorMatrix::kBT709,
                        ColorRange rng = ColorRange::kFull) {
        PhotorealCameraView v{};
        v.camera_id = "isp_parity_cam";
        v.projection_kind = CameraProjectionKind::kPerspective;
        v.width = w;
        v.height = h;
        v.intrinsics = {w, h, static_cast<float>(w) * 0.85f, static_cast<float>(w) * 0.85f,
                        static_cast<float>(w) * 0.5f - 0.5f, static_cast<float>(h) * 0.5f - 0.5f, 0.0f};
        v.t_world_cam = MakeForwardCameraExtrinsics({0.0f, -0.5f, 1.45f});
        v.output_format = fmt;
        v.color_matrix = mat;
        v.color_range = rng;
        v.frame_index = 0;
        v.enable_svgf = false;
        v.enable_sharc = false;
        v.readback_hdr = false;
        v.readback_depth = false;
        v.readback_normals = false;
        v.readback_ids = false;
        return v;
    };

    constexpr uint32_t kW = 160;
    constexpr uint32_t kH = 96;
    PhotorealRenderOutput out_rgba{};
    ASSERT_TRUE(renderer.RenderCamera(make_view(kW, kH, PixelFormat::kRGBA32), out_rgba, &err)) << err;
    ASSERT_EQ(out_rgba.encoded_color.size(), static_cast<size_t>(kW) * kH * 4u);

    auto rgb_to_yuv_ref = [](double r, double g, double b, ColorMatrix mat, ColorRange rng,
                             uint8_t& y_out, uint8_t& u_out, uint8_t& v_out) {
        const double kr = (mat == ColorMatrix::kBT709) ? 0.2126 : 0.299;
        const double kb = (mat == ColorMatrix::kBT709) ? 0.0722 : 0.114;
        const double kg = 1.0 - kr - kb;
        const double y = kr * r + kg * g + kb * b;
        const double cb = 0.5 * (b - y) / (1.0 - kb);
        const double cr = 0.5 * (r - y) / (1.0 - kr);
        if (rng == ColorRange::kFull) {
            y_out = static_cast<uint8_t>(std::clamp(std::lround(y * 255.0), 0l, 255l));
            u_out = static_cast<uint8_t>(std::clamp(std::lround(cb * 255.0 + 128.0), 0l, 255l));
            v_out = static_cast<uint8_t>(std::clamp(std::lround(cr * 255.0 + 128.0), 0l, 255l));
        } else {
            y_out = static_cast<uint8_t>(std::clamp(std::lround(16.0 + y * 219.0), 16l, 235l));
            u_out = static_cast<uint8_t>(std::clamp(std::lround(128.0 + cb * 224.0), 16l, 240l));
            v_out = static_cast<uint8_t>(std::clamp(std::lround(128.0 + cr * 224.0), 16l, 240l));
        }
    };

    // 1. GPU-direct RGB24 must match RGBA32 RGB channels with 0 error!
    PhotorealRenderOutput out_rgb24{};
    ASSERT_TRUE(renderer.RenderCamera(make_view(kW, kH, PixelFormat::kRGB24), out_rgb24, &err)) << err;
    ASSERT_EQ(out_rgb24.encoded_color.size(), static_cast<size_t>(kW) * kH * 3u);
    int max_rgb_err = 0;
    for (size_t i = 0; i < static_cast<size_t>(kW) * kH; ++i) {
        for (int c = 0; c < 3; ++c) {
            int d = std::abs(static_cast<int>(out_rgb24.encoded_color[i * 3u + c]) -
                             static_cast<int>(out_rgba.encoded_color[i * 4u + c]));
            max_rgb_err = std::max(max_rgb_err, d);
        }
    }
    EXPECT_EQ(max_rgb_err, 0) << "GPU-direct RGB24 must match RGBA32 RGB channels bit-exactly";

    // 2. GPU-direct NV12 & YUV420 across BT.709/BT.601 and Full/Limited ranges (<= 1 LSB vs CPU reference).
    struct YuvCase {
        PixelFormat fmt;
        ColorMatrix mat;
        ColorRange rng;
    };
    const std::vector<YuvCase> yuv_cases = {
        {PixelFormat::kNV12, ColorMatrix::kBT709, ColorRange::kFull},
        {PixelFormat::kNV12, ColorMatrix::kBT709, ColorRange::kLimited},
        {PixelFormat::kNV12, ColorMatrix::kBT601, ColorRange::kLimited},
        {PixelFormat::kYUV420, ColorMatrix::kBT709, ColorRange::kFull},
        {PixelFormat::kYUV420, ColorMatrix::kBT601, ColorRange::kLimited},
    };
    for (const auto& tc : yuv_cases) {
        PhotorealRenderOutput out_yuv{};
        ASSERT_TRUE(renderer.RenderCamera(make_view(kW, kH, tc.fmt, tc.mat, tc.rng), out_yuv, &err)) << err;
        ASSERT_EQ(out_yuv.encoded_color.size(), static_cast<size_t>(kW) * kH * 3u / 2u);

        int max_y_err = 0;
        int max_uv_err = 0;
        const size_t y_bytes = static_cast<size_t>(kW) * kH;
        for (uint32_t y = 0; y < kH; ++y) {
            for (uint32_t x = 0; x < kW; ++x) {
                const size_t idx = static_cast<size_t>(y) * kW + x;
                uint8_t ry = 0, ru = 0, rv = 0;
                rgb_to_yuv_ref(out_rgba.encoded_color[idx * 4u + 0u] / 255.0,
                               out_rgba.encoded_color[idx * 4u + 1u] / 255.0,
                               out_rgba.encoded_color[idx * 4u + 2u] / 255.0,
                               tc.mat, tc.rng, ry, ru, rv);
                max_y_err = std::max(max_y_err, std::abs(static_cast<int>(out_yuv.encoded_color[idx]) - static_cast<int>(ry)));
            }
        }
        for (uint32_t cy = 0; cy < kH / 2u; ++cy) {
            for (uint32_t cx = 0; cx < kW / 2u; ++cx) {
                double sr = 0.0, sg = 0.0, sb = 0.0;
                for (uint32_t dy = 0; dy < 2u; ++dy) {
                    for (uint32_t dx = 0; dx < 2u; ++dx) {
                        const size_t idx = static_cast<size_t>(cy * 2u + dy) * kW + (cx * 2u + dx);
                        sr += out_rgba.encoded_color[idx * 4u + 0u];
                        sg += out_rgba.encoded_color[idx * 4u + 1u];
                        sb += out_rgba.encoded_color[idx * 4u + 2u];
                    }
                }
                uint8_t ry = 0, ru = 0, rv = 0;
                rgb_to_yuv_ref(sr / (4.0 * 255.0), sg / (4.0 * 255.0), sb / (4.0 * 255.0),
                               tc.mat, tc.rng, ry, ru, rv);
                uint8_t gu = 0, gv = 0;
                if (tc.fmt == PixelFormat::kNV12) {
                    const size_t uv_off = y_bytes + static_cast<size_t>(cy) * kW + cx * 2u;
                    gu = out_yuv.encoded_color[uv_off + 0u];
                    gv = out_yuv.encoded_color[uv_off + 1u];
                } else {
                    const size_t c_plane = (kW / 2u) * (kH / 2u);
                    const size_t c_idx = static_cast<size_t>(cy) * (kW / 2u) + cx;
                    gu = out_yuv.encoded_color[y_bytes + c_idx];
                    gv = out_yuv.encoded_color[y_bytes + c_plane + c_idx];
                }
                max_uv_err = std::max(max_uv_err, std::abs(static_cast<int>(gu) - static_cast<int>(ru)));
                max_uv_err = std::max(max_uv_err, std::abs(static_cast<int>(gv) - static_cast<int>(rv)));
            }
        }
        EXPECT_LE(max_y_err, 1) << "GPU-direct Y plane mismatch";
        EXPECT_LE(max_uv_err, 1) << "GPU-direct UV plane mismatch";
    }

    // 3. Unaligned width fallback (130 % 4 != 0) must still produce exact RGB24 output cleanly.
    PhotorealRenderOutput out_unaligned{};
    ASSERT_TRUE(renderer.RenderCamera(make_view(130, 74, PixelFormat::kRGB24), out_unaligned, &err)) << err;
    EXPECT_EQ(out_unaligned.encoded_color.size(), 130u * 74u * 3u);
}

}  // namespace
}  // namespace gs
