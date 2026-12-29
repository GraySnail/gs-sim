#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "engine/assets/mesh_asset.hpp"
#include "engine/core/interfaces/sim_interfaces.hpp"
#include "engine/core/math/math_types.hpp"
#include "engine/materials/material_database.hpp"
#include "engine/renderer/raytracing/gpu_ranging_sensor.hpp"
#include "engine/rhi/vulkan/vulkan_context.hpp"
#include "sensors/lidar/lidar_sensor.hpp"
#include "sensors/radar/radar_sensor.hpp"

namespace gs {
namespace {

MeshGeometry MakeBoxMesh(const Vec3f& mn, const Vec3f& mx,
                         uint32_t material_id, uint32_t semantic_id) {
    MeshGeometry g;
    auto add_quad = [&](Vec3f p0, Vec3f p1, Vec3f p2, Vec3f p3, Vec3f n) {
        uint32_t base = static_cast<uint32_t>(g.vertices.size());
        g.vertices.push_back({p0, n, {0.0f, 0.0f}});
        g.vertices.push_back({p1, n, {1.0f, 0.0f}});
        g.vertices.push_back({p2, n, {1.0f, 1.0f}});
        g.vertices.push_back({p3, n, {0.0f, 1.0f}});
        g.indices.insert(g.indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
        PrimitiveMapping pm{};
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

SensorSampleHeader MakeIdealHeader(const std::string& sensor_id, uint64_t seq = 1) {
    SensorSampleHeader hdr{};
    hdr.run_batch = 1;
    hdr.sensor_id = sensor_id;
    hdr.sample_id = seq;
    hdr.stream_id = 1;
    hdr.sequence = seq;
    hdr.mode = MeasurementMode::kIdeal;
    hdr.sample_time_start = RationalTime(0, 10);
    hdr.sample_time_end = RationalTime(1, 10);
    return hdr;
}

class SimplePlaneRaycast final : public IRaycastBackend {
public:
    float wall_x = 25.0f;
    RayHit TraceRay(const RayQuery& q) const override {
        auto v = TraceRayMultiHit(q, 1);
        return v.empty() ? RayHit{} : v.front();
    }
    std::vector<RayHit> TraceRayMultiHit(const RayQuery& q, uint32_t max_hits) const override {
        if (max_hits == 0 || std::abs(q.direction.x) < 1e-6f) return {};
        float t = (wall_x - q.origin.x) / q.direction.x;
        if (t < q.t_min || t > q.t_max) return {};
        RayHit h;
        h.hit = true;
        h.entity = EntityId{10, 1};
        h.material = MaterialHandle{BuiltinMaterialId::kConcrete, 1};
        h.distance = t;
        h.position = q.origin + q.direction * t;
        h.normal = (q.direction.x > 0.0f) ? Vec3f{-1.0f, 0.0f, 0.0f} : Vec3f{1.0f, 0.0f, 0.0f};
        return {h};
    }
};

class GpuRangingTestFixture : public ::testing::Test {
protected:
    void SetUp() override {
        VulkanContextConfig cfg{};
        cfg.app_name = "test_gpu_lidar_radar";
        cfg.prefer_discrete_gpu = true;
        VulkanInitResult init = vk_.Initialize(cfg);
        ASSERT_TRUE(init.ok) << init.message;

        if (!vk_.IsAccelerationStructureEnabled() || !vk_.IsRayQueryEnabled()) {
            GTEST_SKIP() << "Vulkan device lacks VK_KHR_acceleration_structure / VK_KHR_ray_query";
        }

        std::string err;
        ASSERT_TRUE(pipeline_.Initialize(&vk_, "", &err)) << err;
        DynamicSurfaceState dry_env{};
        ASSERT_TRUE(pipeline_.UploadMaterialTables(&mat_db_, dry_env, &err)) << err;
    }

    void TearDown() override {
        pipeline_.Shutdown();
        vk_.Shutdown();
    }

    VulkanContext vk_;
    MaterialDatabase mat_db_{true};
    GpuRangingSensorPipeline pipeline_;
};

// ============================================================================
// 1. 128-Beam GPU LiDAR Scan + Exact Inverse-Square Energy Scaling (R vs 2R)
// ============================================================================

TEST_F(GpuRangingTestFixture, GpuLidar128BeamScanAndInverseSquareEnergy) {
    // Two identical diffuse concrete walls at R = 10 m (+X) and 2R = 20 m (-X).
    std::vector<PhotorealMeshInput> meshes{
        {1u, MakeBoxMesh({10.0f, -30.0f, -20.0f}, {10.2f, 30.0f, 20.0f},
                         BuiltinMaterialId::kConcrete, SemanticClassId::kBuilding)},
        {2u, MakeBoxMesh({-20.2f, -40.0f, -25.0f}, {-20.0f, 40.0f, 25.0f},
                         BuiltinMaterialId::kConcrete, SemanticClassId::kBuilding)},
    };
    std::vector<PhotorealInstanceInput> instances{
        {1u, 11u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
        {2u, 12u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
    };

    StandaloneRangingScene scene;
    std::string err;
    ASSERT_TRUE(GpuRangingSensorPipeline::BuildStandaloneScene(&vk_, meshes, instances, scene, &err))
        << err;

    LidarConfig cfg;
    cfg.sensor_id = "lidar_128";
    cfg.wavelength_nm = 905.0f;
    cfg.tx_energy_j = 10.0f;
    cfg.system_constant_k = 1.0f;
    cfg.min_range_m = 0.5f;
    cfg.max_range_m = 100.0f;
    cfg.detection_threshold = 1e-6f;
    cfg.saturation_energy = 100.0f;
    cfg.max_echoes_per_beam = 2;
    cfg.firing_table = MakeUniformLidarFiringTable(128, 32, -16.0f, 16.0f, 10.0f);
    // Append two exact horizontal beams at az=0 deg (+X) and az=180 deg (-X) for analytical R vs 2R check.
    cfg.firing_table.push_back({0, 0.0f, 0.0f, 0.0f});
    cfg.firing_table.push_back({1, kPiF, 0.0f, 0.0f});

    DynamicSurfaceState dry_env{};
    LidarScanOutput scan;
    double gpu_ms = -1.0;
    ASSERT_TRUE(pipeline_.TraceLidarScan(scene.Bindings(), cfg, Transform3f::Identity(),
                                         Transform3f::Identity(), dry_env,
                                         MakeIdealHeader("lidar_128"), 42, scan, &gpu_ms, &err))
        << err;

    EXPECT_TRUE(scan.complete);
    EXPECT_GE(gpu_ms, 0.0);
    EXPECT_GT(scan.points.size(), 1000u);

    std::set<uint16_t> rings_seen;
    const LidarPoint* pt_10m = nullptr;
    const LidarPoint* pt_20m = nullptr;
    for (const auto& pt : scan.points) {
        rings_seen.insert(pt.ring_id);
        if (std::abs(pt.position_sensor.y) < 1e-3f && std::abs(pt.position_sensor.z) < 1e-3f) {
            if (pt.position_sensor.x > 0.0f && std::abs(pt.range_m - 10.0f) < 0.05f) {
                pt_10m = &pt;
            }
            if (pt.position_sensor.x < 0.0f && std::abs(pt.range_m - 20.0f) < 0.05f) {
                pt_20m = &pt;
            }
        }
    }

    EXPECT_EQ(rings_seen.size(), 128u);
    ASSERT_NE(pt_10m, nullptr);
    ASSERT_NE(pt_20m, nullptr);
    EXPECT_NEAR(pt_10m->range_m, 10.0f, 1e-2f);
    EXPECT_NEAR(pt_20m->range_m, 20.0f, 1e-2f);

    // Inverse-square law: E_rx(2R) / E_rx(R) == 0.25 exactly!
    float energy_ratio = pt_20m->rx_energy / pt_10m->rx_energy;
    EXPECT_NEAR(energy_ratio, 0.25f, 2e-3f);

    scene.Destroy(&vk_);
}

// ============================================================================
// 2. Transparent Glass + Opaque Wall Behind -> 2 Distinct Echoes
// ============================================================================

TEST_F(GpuRangingTestFixture, GpuLidarMultiEchoThroughTransparentGlass) {
    // Thin glass pane at x = 8.0 m, opaque concrete wall behind at x = 16.0 m.
    std::vector<PhotorealMeshInput> meshes{
        {1u, MakeBoxMesh({8.0f, -4.0f, -4.0f}, {8.03f, 4.0f, 4.0f},
                         BuiltinMaterialId::kAutomotiveGlass, SemanticClassId::kVehicle)},
        {2u, MakeBoxMesh({16.0f, -6.0f, -6.0f}, {16.2f, 6.0f, 6.0f},
                         BuiltinMaterialId::kConcrete, SemanticClassId::kBuilding)},
    };
    std::vector<PhotorealInstanceInput> instances{
        {1u, 21u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
        {2u, 22u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
    };

    StandaloneRangingScene scene;
    std::string err;
    ASSERT_TRUE(GpuRangingSensorPipeline::BuildStandaloneScene(&vk_, meshes, instances, scene, &err))
        << err;

    LidarConfig cfg;
    cfg.sensor_id = "lidar_multi_echo";
    cfg.wavelength_nm = 905.0f;
    cfg.tx_energy_j = 10.0f;
    cfg.system_constant_k = 1.0f;
    cfg.min_range_m = 0.5f;
    cfg.max_range_m = 100.0f;
    cfg.detection_threshold = 1e-6f;
    cfg.saturation_energy = 100.0f;
    cfg.max_echoes_per_beam = 3;
    cfg.firing_table = {{0, 0.0f, 0.0f, 0.0f}};

    DynamicSurfaceState dry_env{};
    LidarScanOutput scan;
    ASSERT_TRUE(pipeline_.TraceLidarScan(scene.Bindings(), cfg, Transform3f::Identity(),
                                         Transform3f::Identity(), dry_env,
                                         MakeIdealHeader("lidar_multi_echo"), 7, scan, nullptr, &err))
        << err;

    ASSERT_EQ(scan.points.size(), 2u);
    EXPECT_EQ(scan.points[0].echo_index, 0u);
    EXPECT_NEAR(scan.points[0].range_m, 8.0f, 1e-2f);
    EXPECT_EQ(scan.points[0].material.material_id, BuiltinMaterialId::kAutomotiveGlass);
    EXPECT_EQ(scan.points[0].hit_entity.id, 21u);

    EXPECT_EQ(scan.points[1].echo_index, 1u);
    EXPECT_NEAR(scan.points[1].range_m, 16.0f, 1e-2f);
    EXPECT_EQ(scan.points[1].material.material_id, BuiltinMaterialId::kConcrete);
    EXPECT_EQ(scan.points[1].hit_entity.id, 22u);

    // Verify 2-way glass transmittance T_glass(905 nm) = 0.82 -> T^2 = 0.6724 on second echo.
    float expected_e1 = ComputeLidarDiffuseEchoEnergy(1.0f, 10.0f, 0.42f, 1.0f, 0.82f, 16.0f);
    EXPECT_NEAR(scan.points[1].rx_energy, expected_e1, expected_e1 * 0.02f);

    scene.Destroy(&vk_);
}

// ============================================================================
// 3. Per-Beam Motion Distortion & Deskewing (Exact Analytical v * time_offset_s)
// ============================================================================

TEST_F(GpuRangingTestFixture, GpuLidarMotionDistortionAndDeskew) {
    std::vector<PhotorealMeshInput> meshes{
        {1u, MakeBoxMesh({25.0f, -10.0f, -10.0f}, {25.2f, 10.0f, 10.0f},
                         BuiltinMaterialId::kConcrete, SemanticClassId::kBuilding)},
    };
    std::vector<PhotorealInstanceInput> instances{
        {1u, 31u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
    };

    StandaloneRangingScene scene;
    std::string err;
    ASSERT_TRUE(GpuRangingSensorPipeline::BuildStandaloneScene(&vk_, meshes, instances, scene, &err))
        << err;

    // Vehicle moves forward at v = 20 m/s over 0.1 s scan period (+2.0 m along +X).
    Transform3f ego_start = Transform3f::Identity();
    Transform3f ego_end = Transform3f::Identity();
    ego_end.translation = {2.0f, 0.0f, 0.0f};

    LidarConfig cfg;
    cfg.sensor_id = "lidar_motion";
    cfg.scan_period_s = 0.1f;
    cfg.enable_motion_distortion = true;
    cfg.output_deskewed_points = false;
    cfg.max_echoes_per_beam = 1;
    cfg.firing_table = {
        {0, 0.0f, 0.0f, 0.000f},
        {1, 0.0f, 0.0f, 0.025f},
        {2, 0.0f, 0.0f, 0.050f},
        {3, 0.0f, 0.0f, 0.075f},
        {4, 0.0f, 0.0f, 0.100f},
    };

    DynamicSurfaceState dry_env{};
    LidarScanOutput distorted_scan;
    ASSERT_TRUE(pipeline_.TraceLidarScan(scene.Bindings(), cfg, ego_start, ego_end, dry_env,
                                         MakeIdealHeader("lidar_motion"), 99, distorted_scan,
                                         nullptr, &err))
        << err;

    ASSERT_EQ(distorted_scan.points.size(), 5u);
    for (size_t i = 0; i < distorted_scan.points.size(); ++i) {
        float t_off = cfg.firing_table[i].time_offset_s;
        float expected_x = 25.0f - 20.0f * t_off;
        EXPECT_NEAR(distorted_scan.points[i].range_m, expected_x, 1e-3f);
        EXPECT_NEAR(distorted_scan.points[i].position_sensor.x, expected_x, 1e-3f);
    }

    // Now enable deskewing: all 5 beams should reconstruct the true wall at x = 25.0 m in scan-start frame.
    cfg.output_deskewed_points = true;
    LidarScanOutput deskewed_scan;
    ASSERT_TRUE(pipeline_.TraceLidarScan(scene.Bindings(), cfg, ego_start, ego_end, dry_env,
                                         MakeIdealHeader("lidar_motion"), 99, deskewed_scan,
                                         nullptr, &err))
        << err;

    ASSERT_EQ(deskewed_scan.points.size(), 5u);
    for (const auto& pt : deskewed_scan.points) {
        EXPECT_NEAR(pt.position_sensor.x, 25.0f, 1e-3f);
    }

    scene.Destroy(&vk_);
}

// ============================================================================
// 4. 5-SubRay Beam Divergence Detects Thin Edge / Partially-Occluded Target
// ============================================================================

TEST_F(GpuRangingTestFixture, GpuLidarFiveSubRayDivergenceDetectsThinEdge) {
    // Thin vertical edge at x = 10 m, offset laterally to y in [0.04, 0.14] m (misses center ray y = 0).
    // Background wall at x = 20 m.
    std::vector<PhotorealMeshInput> meshes{
        {1u, MakeBoxMesh({10.0f, 0.04f, -2.0f}, {10.1f, 0.14f, 2.0f},
                         BuiltinMaterialId::kRetroreflectiveSign, SemanticClassId::kTrafficSign)},
        {2u, MakeBoxMesh({20.0f, -6.0f, -6.0f}, {20.2f, 6.0f, 6.0f},
                         BuiltinMaterialId::kConcrete, SemanticClassId::kBuilding)},
    };
    std::vector<PhotorealInstanceInput> instances{
        {1u, 41u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
        {2u, 42u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
    };

    StandaloneRangingScene scene;
    std::string err;
    ASSERT_TRUE(GpuRangingSensorPipeline::BuildStandaloneScene(&vk_, meshes, instances, scene, &err))
        << err;

    // 20 mrad full divergence => half-angle 10 mrad => cone radius at 10 m is ~0.10 m (hits y in [0.04, 0.14]).
    LidarConfig cfg;
    cfg.sensor_id = "lidar_div";
    cfg.beam_divergence_rad = 0.020f;
    cfg.max_echoes_per_beam = 2;
    cfg.firing_table = {{0, 0.0f, 0.0f, 0.0f}};

    DynamicSurfaceState dry_env{};

    // With 1 center ray: misses the thin edge completely, only hits background wall at 20 m.
    cfg.sub_rays_per_beam = 1;
    LidarScanOutput scan_1ray;
    ASSERT_TRUE(pipeline_.TraceLidarScan(scene.Bindings(), cfg, Transform3f::Identity(),
                                         Transform3f::Identity(), dry_env,
                                         MakeIdealHeader("lidar_div"), 1, scan_1ray, nullptr, &err))
        << err;
    ASSERT_EQ(scan_1ray.points.size(), 1u);
    EXPECT_NEAR(scan_1ray.points[0].range_m, 20.0f, 0.05f);

    // With 5 cone sub-rays: detects BOTH the thin foreground edge (~10 m) AND the background wall (~20 m)!
    cfg.sub_rays_per_beam = 5;
    LidarScanOutput scan_5ray;
    ASSERT_TRUE(pipeline_.TraceLidarScan(scene.Bindings(), cfg, Transform3f::Identity(),
                                         Transform3f::Identity(), dry_env,
                                         MakeIdealHeader("lidar_div"), 1, scan_5ray, nullptr, &err))
        << err;
    ASSERT_EQ(scan_5ray.points.size(), 2u);
    EXPECT_NEAR(scan_5ray.points[0].range_m, 10.0f, 0.05f);
    EXPECT_EQ(scan_5ray.points[0].hit_entity.id, 41u);
    EXPECT_NEAR(scan_5ray.points[1].range_m, 20.0f, 0.05f);
    EXPECT_EQ(scan_5ray.points[1].hit_entity.id, 42u);

    scene.Destroy(&vk_);
}

// ============================================================================
// 5. Ranging Cull Mask Isolation (Visual-Only vs Ranging Proxy)
// ============================================================================

TEST_F(GpuRangingTestFixture, GpuLidarRangingCullMaskIsolatesProxies) {
    std::vector<PhotorealMeshInput> meshes{
        {1u, MakeBoxMesh({5.0f, -2.0f, -2.0f}, {5.1f, 2.0f, 2.0f},
                         BuiltinMaterialId::kConcrete, SemanticClassId::kBuilding)},
        {2u, MakeBoxMesh({15.0f, -2.0f, -2.0f}, {15.1f, 2.0f, 2.0f},
                         BuiltinMaterialId::kConcrete, SemanticClassId::kBuilding)},
    };
    // Instance 51 has mask 0x01 (visual only); Instance 52 has mask 0x02 (ranging proxy).
    std::vector<PhotorealInstanceInput> instances{
        {1u, 51u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0x01u},
        {2u, 52u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0x02u},
    };

    StandaloneRangingScene scene;
    std::string err;
    ASSERT_TRUE(GpuRangingSensorPipeline::BuildStandaloneScene(&vk_, meshes, instances, scene, &err))
        << err;

    LidarConfig cfg;
    cfg.ranging_cull_mask = 0x02u;
    cfg.firing_table = {{0, 0.0f, 0.0f, 0.0f}};

    LidarScanOutput scan;
    ASSERT_TRUE(pipeline_.TraceLidarScan(scene.Bindings(), cfg, Transform3f::Identity(),
                                         Transform3f::Identity(), DynamicSurfaceState{},
                                         MakeIdealHeader("lidar_mask"), 1, scan, nullptr, &err))
        << err;

    ASSERT_EQ(scan.points.size(), 1u);
    EXPECT_NEAR(scan.points[0].range_m, 15.0f, 1e-2f);
    EXPECT_EQ(scan.points[0].hit_entity.id, 52u);

    scene.Destroy(&vk_);
}

// ============================================================================
// 6. GPU Radar SBR 2-Bounce Multipath + Exact Doppler Radial Velocity
// ============================================================================

TEST_F(GpuRangingTestFixture, GpuRadarSbrTwoBounceMultipathAndDoppler) {
    // Instance 0 (id=100): Long metallic guardrail reflector along y = +6.0 m (normal = -Y).
    // Instance 1 (id=200): Moving metallic target vehicle at (x=16, y=0, z=0.5), half-extents (2, 1, 0.75).
    // Sensor at (0, 0, 0.5) looking +X:
    //  - Direct beam (az=0): hits vehicle front at x=14 m, Doppler v_r = -10.0 m/s.
    //  - Specular beam aimed at guardrail (8, 6, 0.5) (az = atan2(6, 8) ~ 0.6435 rad):
    //    bounces off guardrail (d1 ~ 10 m) straight into target vehicle at (16, 0, 0.5) (d2 ~ 8.75..10 m)!
    std::vector<PhotorealMeshInput> meshes{
        {1u, MakeBoxMesh({2.0f, 6.0f, -1.0f}, {24.0f, 6.2f, 3.0f},
                         BuiltinMaterialId::kCarPaint, SemanticClassId::kGuardrail)},
        {2u, MakeBoxMesh({-2.0f, -1.0f, -0.75f}, {2.0f, 1.0f, 0.75f},
                         BuiltinMaterialId::kCarPaint, SemanticClassId::kVehicle)},
    };

    Transform3f target_pose = Transform3f::Identity();
    target_pose.translation = {16.0f, 0.0f, 0.5f};

    std::vector<PhotorealInstanceInput> instances{
        {1u, 100u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
        {2u, 200u, target_pose, {1, 1, 1}, 0u, 0u, {}, 0xFFu},
    };

    StandaloneRangingScene scene;
    std::string err;
    ASSERT_TRUE(GpuRangingSensorPipeline::BuildStandaloneScene(&vk_, meshes, instances, scene, &err))
        << err;

    pipeline_.SetRadarGridResolution(128, 16);
    pipeline_.SetRadarSpecularThreshold(0.25f);

    RadarConfig rcfg;
    rcfg.sensor_id = "radar_front_sbr";
    rcfg.horizontal_fov_rad = 120.0f * kPiF / 180.0f;
    rcfg.vertical_fov_rad = 20.0f * kPiF / 180.0f;
    rcfg.min_range_m = 0.5f;
    rcfg.max_range_m = 150.0f;
    rcfg.reference_tx_gain_db = 50.0f;
    rcfg.min_intensity_db = -60.0f;

    ActorSnapshot ego{};
    ego.entity = EntityId{1, 1};
    ego.pose.translation = {0.0f, 0.0f, 0.5f};
    ego.velocity = {0.0f, 0.0f, 0.0f};

    // Per-instance velocities aligned with instances[] order: [0]=guardrail (static), [1]=vehicle (-10 m/s).
    std::vector<Vec3f> inst_vels{
        {0.0f, 0.0f, 0.0f},
        {-10.0f, 0.0f, 0.0f},
    };

    RadarFrameOutput frame;
    double gpu_ms = -1.0;
    ASSERT_TRUE(pipeline_.TraceRadarFrame(scene.Bindings(), rcfg, ego, inst_vels,
                                          DynamicSurfaceState{}, MakeIdealHeader("radar_front_sbr"),
                                          123, frame, &gpu_ms, &err))
        << err;

    EXPECT_GE(gpu_ms, 0.0);
    ASSERT_EQ(frame.detections.size(), pipeline_.LastRadarClusterMeta().size());
    ASSERT_GE(frame.detections.size(), 2u);

    const RadarDetection* direct_veh = nullptr;
    const RadarDetection* mp_veh = nullptr;
    const GpuRadarClusterMeta* mp_meta = nullptr;

    for (size_t i = 0; i < frame.detections.size(); ++i) {
        const auto& det = frame.detections[i];
        const auto& meta = pipeline_.LastRadarClusterMeta()[i];
        if (!meta.is_multipath && meta.target_instance_id == 200u) {
            direct_veh = &det;
        }
        if (meta.is_multipath && meta.target_instance_id == 200u && meta.reflector_instance_id == 100u) {
            mp_veh = &det;
            mp_meta = &meta;
        }
    }

    ASSERT_NE(direct_veh, nullptr) << "Expected direct radar detection of target vehicle (id=200)";
    EXPECT_NEAR(direct_veh->range_m, 14.0f, 0.5f);
    EXPECT_NEAR(direct_veh->azimuth_rad, 0.0f, 0.12f);
    EXPECT_NEAR(direct_veh->radial_velocity_mps, -10.0f, 0.25f);

    ASSERT_NE(mp_veh, nullptr) << "Expected 2-bounce SBR multipath ghost detection via guardrail (100 -> 200)";
    ASSERT_NE(mp_meta, nullptr);
    EXPECT_TRUE(mp_meta->is_multipath);
    EXPECT_GT(mp_veh->azimuth_rad, 0.35f);  // Appears along guardrail direction (+Y left)
    EXPECT_GT(mp_meta->bounce1_range_m, 6.0f);
    EXPECT_GT(mp_meta->bounce2_range_m, 6.0f);
    EXPECT_NEAR(mp_veh->range_m, 0.5f * (mp_meta->bounce1_range_m + mp_meta->bounce2_range_m), 0.25f);
    // Multipath return has bounce attenuation relative to direct line-of-sight return.
    EXPECT_LT(mp_veh->intensity_db, direct_veh->intensity_db);

    scene.Destroy(&vk_);
}

// ============================================================================
// 7. CPU Motion Distortion, Pose Interpolation & .pcd ASCII/Binary Export
// ============================================================================

TEST(LidarCpuAndPcdExportTest, InterpolatePoseMotionCaptureAndPcdAsciiBinary) {
    // Verify InterpolatePose translation & SLERP midpoint.
    Transform3f a;
    a.translation = {0.0f, 0.0f, 0.0f};
    a.rotation = Quatf::FromEulerZYX(0.0f, 0.0f, 0.0f);
    Transform3f b;
    b.translation = {4.0f, 2.0f, 0.0f};
    b.rotation = Quatf::FromEulerZYX(0.0f, 0.0f, kPiF * 0.5f);

    Transform3f mid = InterpolatePose(a, b, 0.5f);
    EXPECT_NEAR(mid.translation.x, 2.0f, 1e-5f);
    EXPECT_NEAR(mid.translation.y, 1.0f, 1e-5f);
    Vec3f rotated_x = mid.TransformDirection({1.0f, 0.0f, 0.0f});
    EXPECT_NEAR(rotated_x.x, std::cos(kPiF * 0.25f), 1e-4f);
    EXPECT_NEAR(rotated_x.y, std::sin(kPiF * 0.25f), 1e-4f);

    // Verify CPU CaptureFullScanWithMotion produces exact v * time_offset_s skew & deskew.
    SimplePlaneRaycast raycast;
    raycast.wall_x = 25.0f;
    MaterialDatabase db(true);

    LidarConfig cfg;
    cfg.sensor_id = "lidar_cpu_motion";
    cfg.scan_period_s = 0.1f;
    cfg.enable_motion_distortion = true;
    cfg.output_deskewed_points = false;
    cfg.firing_table = {
        {0, 0.0f, 0.0f, 0.0f},
        {1, 0.0f, 0.0f, 0.05f},
        {2, 0.0f, 0.0f, 0.10f},
    };

    Transform3f start = Transform3f::Identity();
    Transform3f end = Transform3f::Identity();
    end.translation = {2.0f, 0.0f, 0.0f};

    LidarSensor sensor(cfg);
    LidarScanOutput scan = sensor.CaptureFullScanWithMotion(
        start, end, DynamicSurfaceState{}, raycast, &db, MakeIdealHeader("lidar_cpu_motion"));
    ASSERT_EQ(scan.points.size(), 3u);
    EXPECT_NEAR(scan.points[0].position_sensor.x, 25.0f, 1e-3f);
    EXPECT_NEAR(scan.points[1].position_sensor.x, 24.0f, 1e-3f);
    EXPECT_NEAR(scan.points[2].position_sensor.x, 23.0f, 1e-3f);

    // Export both ASCII and Binary .pcd files and validate headers + payload integrity.
    const std::string ascii_path = "/tmp/gs_sim_test_scan_ascii.pcd";
    const std::string bin_path = "/tmp/gs_sim_test_scan_binary.pcd";
    std::string err;
    ASSERT_TRUE(LidarSensor::SaveScanAsPcd(ascii_path, scan, /*binary=*/false, &err)) << err;
    ASSERT_TRUE(LidarSensor::SaveScanAsPcd(bin_path, scan, /*binary=*/true, &err)) << err;

    // Validate ASCII PCD.
    {
        std::ifstream ifs(ascii_path);
        ASSERT_TRUE(ifs.is_open());
        std::string line;
        bool saw_version = false, saw_fields = false, saw_points = false, saw_data = false;
        std::vector<std::string> data_lines;
        while (std::getline(ifs, line)) {
            if (!saw_data) {
                if (line == "VERSION 0.7") saw_version = true;
                if (line == "FIELDS x y z intensity ring echo_index rel_time") saw_fields = true;
                if (line == "POINTS 3") saw_points = true;
                if (line == "DATA ascii") saw_data = true;
            } else if (!line.empty()) {
                data_lines.push_back(line);
            }
        }
        EXPECT_TRUE(saw_version);
        EXPECT_TRUE(saw_fields);
        EXPECT_TRUE(saw_points);
        EXPECT_TRUE(saw_data);
        ASSERT_EQ(data_lines.size(), 3u);

        std::istringstream iss(data_lines[1]);
        float x = 0, y = 0, z = 0, intensity = 0, rel_t = 0;
        uint32_t ring = 99, echo = 99;
        iss >> x >> y >> z >> intensity >> ring >> echo >> rel_t;
        EXPECT_NEAR(x, 24.0f, 1e-4f);
        EXPECT_EQ(ring, 1u);
        EXPECT_EQ(echo, 0u);
        EXPECT_NEAR(rel_t, 0.05f, 1e-5f);
    }

    // Validate Binary PCD.
    {
        std::ifstream ifs(bin_path, std::ios::binary);
        ASSERT_TRUE(ifs.is_open());
        std::string line;
        bool saw_binary = false;
        while (std::getline(ifs, line)) {
            if (line == "DATA binary") {
                saw_binary = true;
                break;
            }
        }
        ASSERT_TRUE(saw_binary);

        std::vector<char> payload((std::istreambuf_iterator<char>(ifs)),
                                  std::istreambuf_iterator<char>());
        // Packed PCD record: x(4)+y(4)+z(4)+intensity(4)+ring(2)+echo_index(1)+rel_time(4) = 23 bytes.
        constexpr size_t kPointBytes = 4 + 4 + 4 + 4 + 2 + 1 + 4;
        ASSERT_EQ(payload.size(), scan.points.size() * kPointBytes);

        // Unpack second point and verify exact float values.
        const char* p1 = payload.data() + kPointBytes;
        float x = 0.0f, rel_t = 0.0f;
        uint16_t ring = 0;
        uint8_t echo = 0;
        std::memcpy(&x, p1 + 0, 4);
        std::memcpy(&ring, p1 + 16, 2);
        std::memcpy(&echo, p1 + 18, 1);
        std::memcpy(&rel_t, p1 + 19, 4);
        EXPECT_NEAR(x, 24.0f, 1e-5f);
        EXPECT_EQ(ring, 1u);
        EXPECT_EQ(echo, 0u);
        EXPECT_NEAR(rel_t, 0.05f, 1e-6f);
    }

    std::error_code ec;
    std::filesystem::remove(ascii_path, ec);
    std::filesystem::remove(bin_path, ec);
}

}  // namespace
}  // namespace gs
