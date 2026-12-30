#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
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

    // Enable deskewing: default kWindowEnd aligns with TLAS build timestamp (ego_end.x = 2.0 => wall at x = 23.0 m).
    cfg.output_deskewed_points = true;
    LidarScanOutput deskewed_end_scan;
    ASSERT_TRUE(pipeline_.TraceLidarScan(scene.Bindings(), cfg, ego_start, ego_end, dry_env,
                                         MakeIdealHeader("lidar_motion"), 99, deskewed_end_scan,
                                         nullptr, &err))
        << err;

    ASSERT_EQ(deskewed_end_scan.points.size(), 5u);
    for (const auto& pt : deskewed_end_scan.points) {
        EXPECT_NEAR(pt.position_sensor.x, 23.0f, 1e-3f);
    }

    // Explicit kWindowStart target reconstructs the wall at x = 25.0 m in scan-start frame.
    pipeline_.SetLidarDeskewTarget(LidarDeskewTarget::kWindowStart);
    LidarScanOutput deskewed_start_scan;
    ASSERT_TRUE(pipeline_.TraceLidarScan(scene.Bindings(), cfg, ego_start, ego_end, dry_env,
                                         MakeIdealHeader("lidar_motion"), 99, deskewed_start_scan,
                                         nullptr, &err))
        << err;

    ASSERT_EQ(deskewed_start_scan.points.size(), 5u);
    for (const auto& pt : deskewed_start_scan.points) {
        EXPECT_NEAR(pt.position_sensor.x, 25.0f, 1e-3f);
    }
    pipeline_.SetLidarDeskewTarget(LidarDeskewTarget::kWindowEnd);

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
    const GpuRadarClusterMeta* direct_meta = nullptr;
    const RadarDetection* mp_veh = nullptr;
    const GpuRadarClusterMeta* mp_meta = nullptr;

    for (size_t i = 0; i < frame.detections.size(); ++i) {
        const auto& det = frame.detections[i];
        const auto& meta = pipeline_.LastRadarClusterMeta()[i];
        if (!meta.is_multipath && meta.target_instance_id == 200u) {
            if (direct_veh == nullptr || det.intensity_db > direct_veh->intensity_db) {
                direct_veh = &det;
                direct_meta = &meta;
            }
        }
        if (meta.is_multipath && meta.bounce_count == 2u &&
            meta.target_instance_id == 200u && meta.reflector_instance_id == 100u) {
            if (mp_veh == nullptr || det.intensity_db > mp_veh->intensity_db) {
                mp_veh = &det;
                mp_meta = &meta;
            }
        }
    }

    ASSERT_NE(direct_veh, nullptr) << "Expected direct radar detection of target vehicle (id=200)";
    ASSERT_NE(direct_meta, nullptr);
    EXPECT_NEAR(direct_veh->range_m, 14.0f, 0.5f);
    EXPECT_NEAR(direct_veh->azimuth_rad, 0.0f, 0.12f);
    EXPECT_NEAR(direct_veh->radial_velocity_mps, -10.0f, 0.25f);
    if (direct_meta->hit_count > 1u) {
        // Incoherent power sum exceeds single-ray peak intensity.
        EXPECT_GT(direct_veh->intensity_db, direct_meta->peak_intensity_db);
    }

    ASSERT_NE(mp_veh, nullptr) << "Expected 2-bounce SBR multipath ghost detection via guardrail (100 -> 200)";
    ASSERT_NE(mp_meta, nullptr);
    EXPECT_TRUE(mp_meta->is_multipath);
    EXPECT_GT(mp_veh->azimuth_rad, 0.35f);  // Appears along guardrail direction (+Y left)
    EXPECT_GT(mp_meta->bounce1_range_m, 6.0f);
    EXPECT_GT(mp_meta->bounce2_range_m, 6.0f);
    // Symmetric monostatic 2-way path 2*(d1 + d2) => apparent range is d1 + d2
    // (ghost appears behind the reflector and farther than the direct target).
    EXPECT_NEAR(mp_veh->range_m, mp_meta->bounce1_range_m + mp_meta->bounce2_range_m, 0.25f);
    EXPECT_GT(mp_veh->range_m, mp_meta->bounce1_range_m);
    EXPECT_GT(mp_veh->range_m, direct_veh->range_m);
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

// ============================================================================
// 8. GPU Radar Angular Velocity Micro-Doppler, Honest Clustering & Rain Weather
// ============================================================================

TEST_F(GpuRangingTestFixture, GpuRadarAngularVelocityMicroDopplerMeasurementClusteringAndWeather) {
    // Part A: Rotating metallic panel centered at (20, 0, 0.5) with omega_z = +2.0 rad/s.
    // Zero linear velocity, so all Doppler comes strictly from omega x r_arm micro-Doppler!
    std::vector<PhotorealMeshInput> rot_meshes{
        {1u, MakeBoxMesh({-0.5f, -3.0f, -1.0f}, {0.5f, 3.0f, 1.0f},
                         BuiltinMaterialId::kCarPaint, SemanticClassId::kVehicle)},
    };
    Transform3f panel_pose = Transform3f::Identity();
    panel_pose.translation = {20.0f, 0.0f, 0.5f};
    std::vector<PhotorealInstanceInput> rot_insts{
        {1u, 250u, panel_pose, {1, 1, 1}, 0u, 0u, {}, 0xFFu},
    };

    StandaloneRangingScene rot_scene;
    std::string err;
    ASSERT_TRUE(GpuRangingSensorPipeline::BuildStandaloneScene(&vk_, rot_meshes, rot_insts, rot_scene, &err))
        << err;

    pipeline_.SetRadarGridResolution(96, 8);
    RadarConfig rcfg;
    rcfg.sensor_id = "radar_micro_doppler";
    rcfg.horizontal_fov_rad = 60.0f * kPiF / 180.0f;
    rcfg.vertical_fov_rad = 15.0f * kPiF / 180.0f;
    rcfg.min_range_m = 0.5f;
    rcfg.max_range_m = 150.0f;
    rcfg.reference_tx_gain_db = 50.0f;
    rcfg.min_intensity_db = -60.0f;

    ActorSnapshot ego{};
    ego.entity = EntityId{1, 1};
    ego.pose.translation = {0.0f, 0.0f, 0.5f};

    std::vector<Vec3f> zero_vels{{0.0f, 0.0f, 0.0f}};
    std::vector<Vec3f> spin_ang_vels{{0.0f, 0.0f, 2.0f}};

    RadarFrameOutput spin_frame;
    ASSERT_TRUE(pipeline_.TraceRadarFrame(rot_scene.Bindings(), rcfg, ego, zero_vels, spin_ang_vels,
                                          DynamicSurfaceState{}, MakeIdealHeader("radar_micro_doppler"),
                                          11, spin_frame, nullptr, &err))
        << err;
    ASSERT_FALSE(pipeline_.LastRawRadarHits().empty());
    float min_vr = 1e9f;
    float max_vr = -1e9f;
    for (const auto& h : pipeline_.LastRawRadarHits()) {
        min_vr = std::min(min_vr, h.range_az_el_vel[3]);
        max_vr = std::max(max_vr, h.range_az_el_vel[3]);
    }
    EXPECT_LT(min_vr, -2.5f) << "Expected approaching micro-Doppler on +Y side of rotating panel";
    EXPECT_GT(max_vr, 2.5f) << "Expected receding micro-Doppler on -Y side of rotating panel";
    rot_scene.Destroy(&vk_);

    // Part B: Honest measurement-space clustering merges two distinct closely-spaced instances
    // within one resolution cell and reports incoherent power sum (10*log10(sum(10^(i_db/10)))).
    std::vector<PhotorealMeshInput> cluster_meshes{
        {1u, MakeBoxMesh({-0.2f, -0.2f, -0.5f}, {0.2f, 0.2f, 0.5f},
                         BuiltinMaterialId::kCarPaint, SemanticClassId::kVehicle)},
    };
    Transform3f p_left = Transform3f::Identity();
    p_left.translation = {15.0f, -0.25f, 0.5f};
    Transform3f p_right = Transform3f::Identity();
    p_right.translation = {15.0f, 0.25f, 0.5f};
    std::vector<PhotorealInstanceInput> cluster_insts{
        {1u, 301u, p_left, {1, 1, 1}, 0u, 0u, {}, 0xFFu},
        {1u, 302u, p_right, {1, 1, 1}, 0u, 0u, {}, 0xFFu},
    };

    StandaloneRangingScene cluster_scene;
    ASSERT_TRUE(GpuRangingSensorPipeline::BuildStandaloneScene(&vk_, cluster_meshes, cluster_insts,
                                                               cluster_scene, &err))
        << err;

    RadarFrameOutput cluster_frame;
    ASSERT_TRUE(pipeline_.TraceRadarFrame(cluster_scene.Bindings(), rcfg, ego,
                                          {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}},
                                          DynamicSurfaceState{}, MakeIdealHeader("radar_cluster"),
                                          12, cluster_frame, nullptr, &err))
        << err;
    ASSERT_EQ(cluster_frame.detections.size(), 1u)
        << "Two closely spaced instances inside one measurement cell must merge without GT ID leakage";
    ASSERT_EQ(pipeline_.LastRadarClusterMeta().size(), 1u);
    const auto& cmeta = pipeline_.LastRadarClusterMeta()[0];
    EXPECT_GT(cmeta.hit_count, 1u);
    // Verify exact solid-angle-normalized incoherent power sum across raw hits.
    double expected_lin_power = 0.0;
    for (const auto& h : pipeline_.LastRawRadarHits()) {
        const double omega_scale = GpuRangingSensorPipeline::ComputeRadarRaySolidAngleScale(
            rcfg, 96u, 8u, h.range_az_el_vel[2]);
        expected_lin_power +=
            std::pow(10.0, static_cast<double>(h.intensity_d1_d2_rcs[0]) / 10.0) * omega_scale;
    }
    float expected_db = static_cast<float>(10.0 * std::log10(expected_lin_power));
    EXPECT_NEAR(cluster_frame.detections[0].intensity_db, expected_db, 1e-3f);
    EXPECT_GT(cluster_frame.detections[0].intensity_db, cmeta.peak_intensity_db);
    cluster_scene.Destroy(&vk_);

    // Part C: 77 GHz rain attenuation via ITU-R P.838 reduces received intensity in heavy rain.
    std::vector<PhotorealMeshInput> weather_meshes{
        {1u, MakeBoxMesh({59.5f, -2.0f, -1.0f}, {60.5f, 2.0f, 2.0f},
                         BuiltinMaterialId::kCarPaint, SemanticClassId::kVehicle)},
    };
    std::vector<PhotorealInstanceInput> weather_insts{
        {1u, 401u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
    };
    StandaloneRangingScene weather_scene;
    ASSERT_TRUE(GpuRangingSensorPipeline::BuildStandaloneScene(&vk_, weather_meshes, weather_insts,
                                                               weather_scene, &err))
        << err;

    DynamicSurfaceState dry_env{};
    DynamicSurfaceState heavy_rain_env{};
    heavy_rain_env.rain_rate_mmph = 50.0f;

    RadarFrameOutput dry_frame, rain_frame;
    ASSERT_TRUE(pipeline_.TraceRadarFrame(weather_scene.Bindings(), rcfg, ego, {{0, 0, 0}},
                                          dry_env, MakeIdealHeader("radar_weather"), 13,
                                          dry_frame, nullptr, &err))
        << err;
    ASSERT_TRUE(pipeline_.TraceRadarFrame(weather_scene.Bindings(), rcfg, ego, {{0, 0, 0}},
                                          heavy_rain_env, MakeIdealHeader("radar_weather"), 13,
                                          rain_frame, nullptr, &err))
        << err;
    ASSERT_EQ(dry_frame.detections.size(), 1u);
    ASSERT_EQ(rain_frame.detections.size(), 1u);
    // At 77 GHz, 50 mm/h rain over ~120 m two-way path produces ~2.3 dB atmospheric attenuation.
    EXPECT_LT(rain_frame.detections[0].intensity_db, dry_frame.detections[0].intensity_db - 1.5f);
    weather_scene.Destroy(&vk_);

    // Part D: Azimuth wraparound at ±pi (target directly behind at -X with 360 deg FOV).
    // Hits straddling -pi and +pi must merge into ONE cluster near ±pi (never splitting or averaging to 0).
    std::vector<PhotorealMeshInput> wrap_meshes{
        {1u, MakeBoxMesh({-15.5f, -1.5f, -0.5f}, {-14.5f, 1.5f, 1.5f},
                         BuiltinMaterialId::kCarPaint, SemanticClassId::kVehicle)},
    };
    std::vector<PhotorealInstanceInput> wrap_insts{
        {1u, 501u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
    };
    StandaloneRangingScene wrap_scene;
    ASSERT_TRUE(GpuRangingSensorPipeline::BuildStandaloneScene(&vk_, wrap_meshes, wrap_insts,
                                                               wrap_scene, &err))
        << err;

    pipeline_.SetRadarGridResolution(128, 8);
    RadarConfig wrap_cfg = rcfg;
    wrap_cfg.horizontal_fov_rad = 2.0f * kPiF;
    wrap_cfg.reference_tx_gain_db = 80.0f;  // Compensate rear-lobe antenna attenuation at ±pi
    wrap_cfg.min_intensity_db = -60.0f;

    RadarFrameOutput wrap_frame;
    ASSERT_TRUE(pipeline_.TraceRadarFrame(wrap_scene.Bindings(), wrap_cfg, ego, {{0, 0, 0}},
                                          dry_env, MakeIdealHeader("radar_wrap_pi"), 14,
                                          wrap_frame, nullptr, &err))
        << err;

    bool saw_pos_pi = false;
    bool saw_neg_pi = false;
    for (const auto& h : pipeline_.LastRawRadarHits()) {
        if (h.range_az_el_vel[1] > 3.0f) saw_pos_pi = true;
        if (h.range_az_el_vel[1] < -3.0f) saw_neg_pi = true;
    }
    ASSERT_TRUE(saw_pos_pi && saw_neg_pi) << "Expected raw radar hits straddling both +pi and -pi";
    ASSERT_EQ(wrap_frame.detections.size(), 1u)
        << "Hits straddling ±pi must merge into a single cluster via circular azimuth wraparound";
    EXPECT_GT(std::abs(wrap_frame.detections[0].azimuth_rad), 3.0f)
        << "Circular centroid of ±pi hits must remain near ±pi, not collapse toward 0";
    wrap_scene.Destroy(&vk_);
}

// ============================================================================
// 9. PhotorealMaterialSlot Namespace Mapping & Multi-Leaf Foliage vs Thin Glass
// ============================================================================

TEST_F(GpuRangingTestFixture, GpuPhotorealMaterialSlotNamespaceMapping) {
    std::string err;
    DynamicSurfaceState dry_env{};
    ASSERT_TRUE(pipeline_.UploadMaterialTables(&mat_db_, dry_env,
                                               MaterialIdNamespace::kPhotorealSlot, &err))
        << err;

    // Helper for a double-leaf porous foliage mesh (two single-sided quads 0.08 m apart < 0.15 m
    // in the same instance, verifying thin-glass exit skip does NOT suppress foliage leaves).
    auto make_two_leaf_mesh = [](float y1, float y2, uint32_t mat_id) {
        MeshGeometry g;
        auto add_y_quad = [&](float y) {
            uint32_t base = static_cast<uint32_t>(g.vertices.size());
            Vec3f n{0.0f, 1.0f, 0.0f};
            g.vertices.push_back({{-2.0f, y, -2.0f}, n, {0.0f, 0.0f}});
            g.vertices.push_back({{2.0f, y, -2.0f}, n, {1.0f, 0.0f}});
            g.vertices.push_back({{2.0f, y, 2.0f}, n, {1.0f, 1.0f}});
            g.vertices.push_back({{-2.0f, y, 2.0f}, n, {0.0f, 1.0f}});
            g.indices.insert(g.indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
            PrimitiveMapping pm{};
            pm.material_id = mat_id;
            pm.semantic_class_id = SemanticClassId::kVegetation;
            g.primitive_mappings.push_back(pm);
            g.primitive_mappings.push_back(pm);
        };
        add_y_quad(y1);
        add_y_quad(y2);
        g.RecomputeBounds();
        return g;
    };

    std::vector<PhotorealMeshInput> meshes{
        // +X: Silver car paint (slot 4 -> CarPaint, opaque!) + wall behind
        {1u, MakeBoxMesh({10.0f, -2.0f, -2.0f}, {10.05f, 2.0f, 2.0f},
                         ToMaterialId(PhotorealMaterialSlot::kPaintSilver), SemanticClassId::kVehicle)},
        {2u, MakeBoxMesh({18.0f, -2.0f, -2.0f}, {18.2f, 2.0f, 2.0f},
                         ToMaterialId(PhotorealMaterialSlot::kConcrete), SemanticClassId::kBuilding)},
        // +Y: Car glass (slot 5 -> AutomotiveGlass, transparent thin glass!) + wall behind
        {3u, MakeBoxMesh({-2.0f, 10.0f, -2.0f}, {2.0f, 10.03f, 2.0f},
                         ToMaterialId(PhotorealMaterialSlot::kCarGlass), SemanticClassId::kVehicle)},
        {4u, MakeBoxMesh({-2.0f, 18.0f, -2.0f}, {2.0f, 18.2f, 2.0f},
                         ToMaterialId(PhotorealMaterialSlot::kConcrete), SemanticClassId::kBuilding)},
        // -X: Tire rubber (slot 7 -> PedestrianRubber, opaque dark!) + wall behind
        {5u, MakeBoxMesh({-10.05f, -2.0f, -2.0f}, {-10.0f, 2.0f, 2.0f},
                         ToMaterialId(PhotorealMaterialSlot::kTireRubber), SemanticClassId::kVehicle)},
        {6u, MakeBoxMesh({-18.2f, -2.0f, -2.0f}, {-18.0f, 2.0f, 2.0f},
                         ToMaterialId(PhotorealMaterialSlot::kConcrete), SemanticClassId::kBuilding)},
        // -Y: Two closely-spaced foliage leaves (slot 17 -> Vegetation, porous!) + wall behind
        {7u, make_two_leaf_mesh(-10.0f, -10.08f, ToMaterialId(PhotorealMaterialSlot::kTreeFoliage))},
        {8u, MakeBoxMesh({-2.0f, -18.2f, -2.0f}, {2.0f, -18.0f, 2.0f},
                         ToMaterialId(PhotorealMaterialSlot::kConcrete), SemanticClassId::kBuilding)},
    };
    std::vector<PhotorealInstanceInput> instances{
        {1u, 71u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
        {2u, 72u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
        {3u, 73u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
        {4u, 74u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
        {5u, 75u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
        {6u, 76u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
        {7u, 77u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
        {8u, 78u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
    };

    StandaloneRangingScene scene;
    ASSERT_TRUE(GpuRangingSensorPipeline::BuildStandaloneScene(&vk_, meshes, instances, scene, &err))
        << err;

    LidarConfig cfg;
    cfg.sensor_id = "lidar_photoreal_ns";
    cfg.wavelength_nm = 905.0f;
    cfg.tx_energy_j = 10.0f;
    cfg.system_constant_k = 1.0f;
    cfg.detection_threshold = 1e-6f;
    cfg.saturation_energy = 100.0f;
    cfg.max_echoes_per_beam = 3;
    cfg.firing_table = {
        {0, 0.0f, 0.0f, 0.0f},          // +X: Silver paint
        {1, kPiF * 0.5f, 0.0f, 0.0f},   // +Y: Car glass
        {2, kPiF, 0.0f, 0.0f},          // -X: Tire rubber
        {3, kPiF * 1.5f, 0.0f, 0.0f},   // -Y: Two-leaf tree foliage
    };

    LidarScanOutput scan;
    ASSERT_TRUE(pipeline_.TraceLidarScan(scene.Bindings(), cfg, Transform3f::Identity(),
                                         Transform3f::Identity(), dry_env,
                                         MakeIdealHeader("lidar_photoreal_ns"), 77, scan,
                                         nullptr, &err))
        << err;

    std::vector<LidarPoint> ring_pts[4];
    for (const auto& pt : scan.points) {
        ASSERT_LT(pt.ring_id, 4u);
        ring_pts[pt.ring_id].push_back(pt);
    }

    // Ring 0 (Silver car paint): MUST be opaque (1 echo at 10 m, NOT transparent glass!).
    ASSERT_EQ(ring_pts[0].size(), 1u);
    EXPECT_NEAR(ring_pts[0][0].range_m, 10.0f, 0.02f);

    // Ring 1 (Car glass): MUST be transparent with 2 echoes (10 m glass + 18 m wall, NOT opaque sign!).
    ASSERT_EQ(ring_pts[1].size(), 2u);
    EXPECT_NEAR(ring_pts[1][0].range_m, 10.0f, 0.02f);
    EXPECT_NEAR(ring_pts[1][1].range_m, 18.0f, 0.02f);
    EXPECT_LT(ring_pts[1][0].rx_energy, ring_pts[0][0].rx_energy * 0.3f);

    // Ring 2 (Tire rubber): MUST be opaque dark rubber (1 echo at 10 m, NOT translucent vegetation!).
    ASSERT_EQ(ring_pts[2].size(), 1u);
    EXPECT_NEAR(ring_pts[2][0].range_m, 10.0f, 0.02f);
    EXPECT_LT(ring_pts[2][0].rx_energy, ring_pts[0][0].rx_energy * 0.25f);

    // Ring 3 (Multi-leaf tree foliage in one instance): Both leaves at 10.0 m & 10.08 m plus wall at 18 m!
    ASSERT_EQ(ring_pts[3].size(), 3u);
    EXPECT_NEAR(ring_pts[3][0].range_m, 10.0f, 0.02f);
    EXPECT_NEAR(ring_pts[3][1].range_m, 10.08f, 0.02f);
    EXPECT_NEAR(ring_pts[3][2].range_m, 18.0f, 0.02f);

    // Restore default kBuiltin tables for subsequent tests on fixture.
    ASSERT_TRUE(pipeline_.UploadMaterialTables(&mat_db_, dry_env, MaterialIdNamespace::kBuiltin, &err))
        << err;
    scene.Destroy(&vk_);
}

// ============================================================================
// 10. GPU LiDAR rotation_hz=20 Scan Period, SNR-Scaled Far Noise & Beam Cache
// ============================================================================

TEST_F(GpuRangingTestFixture, GpuLidarRotationHzScanPeriodSnrNoiseAndBeamCache) {
    std::vector<PhotorealMeshInput> meshes{
        {1u, MakeBoxMesh({25.0f, -15.0f, -10.0f}, {25.2f, 15.0f, 10.0f},
                         BuiltinMaterialId::kConcrete, SemanticClassId::kBuilding)},
        {2u, MakeBoxMesh({-50.2f, -20.0f, -15.0f}, {-50.0f, 20.0f, 15.0f},
                         BuiltinMaterialId::kConcrete, SemanticClassId::kBuilding)},
    };
    std::vector<PhotorealInstanceInput> instances{
        {1u, 81u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
        {2u, 82u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
    };

    StandaloneRangingScene scene;
    std::string err;
    ASSERT_TRUE(GpuRangingSensorPipeline::BuildStandaloneScene(&vk_, meshes, instances, scene, &err))
        << err;

    // 1) rotation_hz = 20 Hz with default scan_period_s (0.1f) MUST resolve scan_period = 0.05 s!
    LidarConfig cfg;
    cfg.sensor_id = "lidar_20hz";
    cfg.rotation_hz = 20.0f;  // Leaving scan_period_s at default 0.1f intentionally
    cfg.enable_motion_distortion = true;
    cfg.output_deskewed_points = false;
    cfg.max_echoes_per_beam = 1;
    cfg.firing_table = {
        {0, 0.0f, 0.0f, 0.000f},
        {1, 0.0f, 0.0f, 0.025f},
        {2, 0.0f, 0.0f, 0.050f},
    };
    EXPECT_NEAR(ResolveLidarScanPeriodSeconds(cfg), 0.05f, 1e-6f);

    Transform3f ego_start = Transform3f::Identity();
    Transform3f ego_end = Transform3f::Identity();
    ego_end.translation = {2.0f, 0.0f, 0.0f};

    LidarScanOutput scan20;
    const uint64_t uploads_before = pipeline_.LidarBeamTableUploadCount();
    ASSERT_TRUE(pipeline_.TraceLidarScan(scene.Bindings(), cfg, ego_start, ego_end,
                                         DynamicSurfaceState{}, MakeIdealHeader("lidar_20hz", 1),
                                         101, scan20, nullptr, &err))
        << err;
    ASSERT_EQ(scan20.points.size(), 3u);
    EXPECT_NEAR(scan20.points[0].range_m, 25.0f, 1e-3f);
    EXPECT_NEAR(scan20.points[1].range_m, 24.0f, 1e-3f);
    EXPECT_NEAR(scan20.points[2].range_m, 23.0f, 1e-3f);
    const uint64_t uploads_after_first = pipeline_.LidarBeamTableUploadCount();
    EXPECT_EQ(uploads_after_first, uploads_before + 1u);

    // 2) Beam table upload cache: identical firing table does NOT re-upload lidar_beam_buf_.
    LidarScanOutput scan20_repeat;
    ASSERT_TRUE(pipeline_.TraceLidarScan(scene.Bindings(), cfg, ego_start, ego_end,
                                         DynamicSurfaceState{}, MakeIdealHeader("lidar_20hz", 2),
                                         102, scan20_repeat, nullptr, &err))
        << err;
    EXPECT_EQ(pipeline_.LidarBeamTableUploadCount(), uploads_after_first);

    // 3) SNR-scaled realistic intensity noise: 50 m returns (rx_energy ~ 1.68e-4) must survive
    // with default intensity_noise_stddev = 0.005 instead of dropping ~50% of points.
    LidarConfig far_cfg;
    far_cfg.sensor_id = "lidar_far_snr";
    far_cfg.tx_energy_j = 1.0f;
    far_cfg.system_constant_k = 1.0f;
    far_cfg.detection_threshold = 1e-5f;
    far_cfg.intensity_noise_stddev = 0.005f;
    far_cfg.range_noise_stddev_m = 0.02f;
    far_cfg.max_echoes_per_beam = 1;
    for (uint16_t i = 0; i < 64; ++i) {
        float az = kPiF + (static_cast<float>(i) - 31.5f) * 0.002f;
        far_cfg.firing_table.push_back({i, az, 0.0f, 0.0f});
    }

    SensorSampleHeader real_hdr = MakeIdealHeader("lidar_far_snr", 3);
    real_hdr.mode = MeasurementMode::kRealistic;
    LidarScanOutput far_scan;
    ASSERT_TRUE(pipeline_.TraceLidarScan(scene.Bindings(), far_cfg, Transform3f::Identity(),
                                         Transform3f::Identity(), DynamicSurfaceState{},
                                         real_hdr, 2026, far_scan, nullptr, &err))
        << err;
    // Different firing table triggers upload cache update.
    EXPECT_EQ(pipeline_.LidarBeamTableUploadCount(), uploads_after_first + 1u);
    EXPECT_GE(far_scan.points.size(), 62u)
        << "Far 50 m realistic returns should survive SNR-scaled intensity noise without ~50% dropout";

    scene.Destroy(&vk_);
}

TEST(LidarCpuAndPcdExportTest, PcdFiltersNonFinitePointsAndUsesClassicLocale) {
    LidarScanOutput scan;
    scan.complete = true;

    LidarPoint p_ok1{};
    p_ok1.position_sensor = {12.5f, -1.25f, 0.75f};
    p_ok1.intensity = 0.42f;
    p_ok1.ring_id = 3;
    p_ok1.echo_index = 0;
    p_ok1.relative_time_s = 0.01f;

    LidarPoint p_nan = p_ok1;
    p_nan.position_sensor.x = std::numeric_limits<float>::quiet_NaN();

    LidarPoint p_inf = p_ok1;
    p_inf.intensity = std::numeric_limits<float>::infinity();

    LidarPoint p_ok2{};
    p_ok2.position_sensor = {20.0f, 2.5f, 1.0f};
    p_ok2.intensity = 0.85f;
    p_ok2.ring_id = 7;
    p_ok2.echo_index = 1;
    p_ok2.relative_time_s = 0.02f;

    scan.points = {p_ok1, p_nan, p_inf, p_ok2};

    const std::string ascii_path = "/tmp/gs_sim_test_pcd_filter_ascii.pcd";
    const std::string bin_path = "/tmp/gs_sim_test_pcd_filter_bin.pcd";
    std::string err;
    ASSERT_TRUE(LidarSensor::SaveScanAsPcd(ascii_path, scan, /*binary=*/false, &err)) << err;
    ASSERT_TRUE(LidarSensor::SaveScanAsPcd(bin_path, scan, /*binary=*/true, &err)) << err;

    {
        std::ifstream ifs(ascii_path);
        ASSERT_TRUE(ifs.is_open());
        std::string line;
        bool saw_width_2 = false, saw_points_2 = false, saw_data = false;
        std::vector<std::string> data_lines;
        while (std::getline(ifs, line)) {
            if (!saw_data) {
                if (line == "WIDTH 2") saw_width_2 = true;
                if (line == "POINTS 2") saw_points_2 = true;
                if (line == "DATA ascii") saw_data = true;
            } else if (!line.empty()) {
                data_lines.push_back(line);
                EXPECT_EQ(line.find("nan"), std::string::npos);
                EXPECT_EQ(line.find("inf"), std::string::npos);
                EXPECT_NE(line.find('.'), std::string::npos);  // Classic locale decimal dot
            }
        }
        EXPECT_TRUE(saw_width_2);
        EXPECT_TRUE(saw_points_2);
        ASSERT_EQ(data_lines.size(), 2u);
    }

    {
        std::ifstream ifs(bin_path, std::ios::binary);
        ASSERT_TRUE(ifs.is_open());
        std::string line;
        bool saw_points_2 = false, saw_binary = false;
        while (std::getline(ifs, line)) {
            if (line == "POINTS 2") saw_points_2 = true;
            if (line == "DATA binary") {
                saw_binary = true;
                break;
            }
        }
        ASSERT_TRUE(saw_points_2);
        ASSERT_TRUE(saw_binary);
        std::vector<char> payload((std::istreambuf_iterator<char>(ifs)),
                                  std::istreambuf_iterator<char>());
        constexpr size_t kPointBytes = 4 + 4 + 4 + 4 + 2 + 1 + 4;
        EXPECT_EQ(payload.size(), 2u * kPointBytes);
    }

    std::error_code ec;
    std::filesystem::remove(ascii_path, ec);
    std::filesystem::remove(bin_path, ec);
}

// ============================================================================
// 11. [T5-1] LiDAR GPU Atomic Stream Compaction, Descriptor Cache & Dynamic NPC Distortion
// ============================================================================

TEST_F(GpuRangingTestFixture, GpuLidarStreamCompactionDescriptorCacheAndDynamicNpcDistortion) {
    // Narrow wall at x = 20.0 m covering only a small fraction of 360 deg FOV so >90% of beams miss.
    std::vector<PhotorealMeshInput> meshes{
        {1u, MakeBoxMesh({20.0f, -2.0f, -2.0f}, {20.2f, 2.0f, 2.0f},
                         BuiltinMaterialId::kConcrete, SemanticClassId::kVehicle)},
    };
    std::vector<PhotorealInstanceInput> instances{
        {1u, 601u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
    };

    StandaloneRangingScene scene;
    std::string err;
    ASSERT_TRUE(GpuRangingSensorPipeline::BuildStandaloneScene(&vk_, meshes, instances, scene, &err))
        << err;

    // Part A: Stream compaction on sparse 2048-beam scan (only small fraction hits the narrow box).
    LidarConfig cfg;
    cfg.sensor_id = "lidar_compact";
    cfg.max_echoes_per_beam = 3;
    cfg.firing_table = MakeUniformLidarFiringTable(16, 128, -10.0f, 10.0f, 10.0f);  // 2048 beams

    LidarScanOutput scan1;
    ASSERT_TRUE(pipeline_.TraceLidarScan(scene.Bindings(), cfg, Transform3f::Identity(),
                                         Transform3f::Identity(), DynamicSurfaceState{},
                                         MakeIdealHeader("lidar_compact", 1), 11, scan1,
                                         nullptr, &err))
        << err;

    ASSERT_GT(scan1.points.size(), 10u);
    ASSERT_LT(scan1.points.size(), 400u);  // Sparse hit ratio (<20% of 2048 beams)
    EXPECT_EQ(pipeline_.LastLidarCompactCount(), scan1.points.size());
    const VkDeviceSize expected_compact_bytes =
        16u + static_cast<VkDeviceSize>(scan1.points.size()) * 48u;
    EXPECT_EQ(pipeline_.LastLidarReadbackBytes(), expected_compact_bytes);
    const VkDeviceSize full_uncompacted_bytes =
        static_cast<VkDeviceSize>(cfg.firing_table.size()) * cfg.max_echoes_per_beam * 48u;
    EXPECT_LT(pipeline_.LastLidarReadbackBytes() * 10u, full_uncompacted_bytes)
        << "GPU stream compaction must eliminate empty-slot PCIe readback bloat";

    for (const auto& pt : scan1.points) {
        EXPECT_NEAR(pt.position_sensor.x, 20.0f, 0.05f);
        EXPECT_EQ(pt.hit_entity.id, 601u);
    }

    // Descriptor & beam table caches must avoid redundant Vulkan updates on identical subsequent scan.
    const uint64_t desc_updates_after_1 = pipeline_.LidarDescriptorUpdateCount();
    const uint64_t beam_uploads_after_1 = pipeline_.LidarBeamTableUploadCount();
    LidarScanOutput scan2;
    ASSERT_TRUE(pipeline_.TraceLidarScan(scene.Bindings(), cfg, Transform3f::Identity(),
                                         Transform3f::Identity(), DynamicSurfaceState{},
                                         MakeIdealHeader("lidar_compact", 2), 12, scan2,
                                         nullptr, &err))
        << err;
    EXPECT_EQ(pipeline_.LidarDescriptorUpdateCount(), desc_updates_after_1);
    EXPECT_EQ(pipeline_.LidarBeamTableUploadCount(), beam_uploads_after_1);
    EXPECT_EQ(scan2.points.size(), scan1.points.size());

    // Part B: Dynamic NPC intra-scan motion distortion evaluated at (t_beam - t_tlas).
    // Static ego, oncoming NPC at x = 20.0 m at t_tlas = 0.1 s moving at v = (-20, 0, 0) m/s.
    // At t_beam = 0.0 s (dt = -0.1 s), NPC was at x = 22.0 m; at t_beam = 0.05 s, x = 21.0 m; at 0.10 s, x = 20.0 m.
    LidarConfig dyn_cfg;
    dyn_cfg.sensor_id = "lidar_dyn_npc";
    dyn_cfg.scan_period_s = 0.1f;
    dyn_cfg.enable_motion_distortion = true;
    dyn_cfg.output_deskewed_points = false;
    dyn_cfg.max_echoes_per_beam = 1;
    dyn_cfg.firing_table = {
        {0, 0.0f, 0.0f, 0.00f},
        {1, 0.0f, 0.0f, 0.05f},
        {2, 0.0f, 0.0f, 0.10f},
    };

    std::vector<Vec3f> npc_vels{{-20.0f, 0.0f, 0.0f}};
    std::vector<Vec3f> npc_ang_vels{{0.0f, 0.0f, 0.0f}};
    LidarScanOutput dyn_scan;
    ASSERT_TRUE(pipeline_.TraceLidarScan(scene.Bindings(), dyn_cfg, Transform3f::Identity(),
                                         Transform3f::Identity(), npc_vels, npc_ang_vels,
                                         DynamicSurfaceState{}, MakeIdealHeader("lidar_dyn_npc", 3),
                                         13, dyn_scan, nullptr, &err))
        << err;
    ASSERT_EQ(dyn_scan.points.size(), 3u);
    EXPECT_NEAR(dyn_scan.points[0].range_m, 22.0f, 0.05f);
    EXPECT_NEAR(dyn_scan.points[1].range_m, 21.0f, 0.05f);
    EXPECT_NEAR(dyn_scan.points[2].range_m, 20.0f, 0.05f);

    scene.Destroy(&vk_);
}

// ============================================================================
// 12. [T5-1] LiDAR Rain Volumetric Backscatter Clutter & Wet-Road Grazing Dropout
// ============================================================================

TEST_F(GpuRangingTestFixture, GpuLidarRainBackscatterClutterAndWetRoadGrazingDropout) {
    // Part A: Rain volumetric backscatter clutter & optical attenuation against a 25 m concrete wall.
    std::vector<PhotorealMeshInput> wall_meshes{
        {1u, MakeBoxMesh({25.0f, -15.0f, -8.0f}, {25.2f, 15.0f, 8.0f},
                         BuiltinMaterialId::kConcrete, SemanticClassId::kBuilding)},
    };
    std::vector<PhotorealInstanceInput> wall_insts{
        {1u, 610u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
    };
    StandaloneRangingScene wall_scene;
    std::string err;
    ASSERT_TRUE(GpuRangingSensorPipeline::BuildStandaloneScene(&vk_, wall_meshes, wall_insts,
                                                               wall_scene, &err))
        << err;

    LidarConfig rain_cfg;
    rain_cfg.sensor_id = "lidar_rain";
    rain_cfg.wavelength_nm = 905.0f;
    rain_cfg.tx_energy_j = 10.0f;
    rain_cfg.system_constant_k = 1.0f;
    rain_cfg.detection_threshold = 1e-5f;
    rain_cfg.max_echoes_per_beam = 2;
    for (uint16_t i = 0; i < 256; ++i) {
        float az = -0.30f + 0.60f * static_cast<float>(i) / 255.0f;
        rain_cfg.firing_table.push_back({static_cast<uint16_t>(i % 16), az, 0.0f, 0.0f});
    }

    DynamicSurfaceState dry_env{};
    DynamicSurfaceState rain_env{};
    rain_env.rain_rate_mmph = 60.0f;
    rain_env.wetness = 0.85f;

    LidarScanOutput dry_scan, rain_scan;
    ASSERT_TRUE(pipeline_.TraceLidarScan(wall_scene.Bindings(), rain_cfg, Transform3f::Identity(),
                                         Transform3f::Identity(), dry_env,
                                         MakeIdealHeader("lidar_rain", 1), 101, dry_scan,
                                         nullptr, &err))
        << err;
    EXPECT_EQ(pipeline_.LastLidarRainClutterCount(), 0u);

    ASSERT_TRUE(pipeline_.TraceLidarScan(wall_scene.Bindings(), rain_cfg, Transform3f::Identity(),
                                         Transform3f::Identity(), rain_env,
                                         MakeIdealHeader("lidar_rain", 2), 101, rain_scan,
                                         nullptr, &err))
        << err;

    EXPECT_GT(pipeline_.LastLidarRainClutterCount(), 10u)
        << "Heavy 60 mm/h rain must generate stochastic volumetric Mie backscatter clutter returns";

    double dry_wall_e = 0.0, rain_wall_e = 0.0;
    size_t dry_wall_n = 0, rain_wall_n = 0, clutter_pts = 0;
    for (const auto& pt : dry_scan.points) {
        if (pt.hit_entity.id == 610u) {
            dry_wall_e += pt.rx_energy;
            ++dry_wall_n;
        }
    }
    for (const auto& pt : rain_scan.points) {
        if (pt.hit_entity.id == 610u) {
            rain_wall_e += pt.rx_energy;
            ++rain_wall_n;
        } else if (pt.hit_entity.id == 0u && pt.range_m < 24.5f) {
            ++clutter_pts;
        }
    }
    ASSERT_GT(dry_wall_n, 200u);
    ASSERT_GT(rain_wall_n, 200u);
    EXPECT_GT(clutter_pts, 10u);
    EXPECT_LT(rain_wall_e / static_cast<double>(rain_wall_n),
              (dry_wall_e / static_cast<double>(dry_wall_n)) * 0.60)
        << "Rain optical extinction must measurably attenuate 25 m wall returns";
    wall_scene.Destroy(&vk_);

    // Part B: Wet-asphalt grazing-angle Fresnel specular dropout.
    // Flat horizontal asphalt road at z = 0.0, sensor mounted at z = 1.6 m.
    std::vector<PhotorealMeshInput> road_meshes{
        {1u, MakeBoxMesh({0.0f, -15.0f, -0.2f}, {90.0f, 15.0f, 0.0f},
                         BuiltinMaterialId::kAsphalt, SemanticClassId::kRoad)},
    };
    std::vector<PhotorealInstanceInput> road_insts{
        {1u, 611u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
    };
    StandaloneRangingScene road_scene;
    ASSERT_TRUE(GpuRangingSensorPipeline::BuildStandaloneScene(&vk_, road_meshes, road_insts,
                                                               road_scene, &err))
        << err;

    LidarConfig road_cfg;
    road_cfg.sensor_id = "lidar_wet_road";
    road_cfg.wavelength_nm = 905.0f;
    road_cfg.tx_energy_j = 1.0f;
    road_cfg.system_constant_k = 1.0f;
    road_cfg.detection_threshold = 2.0e-6f;  // Calibrated so dry grazing hits pass, wet Fresnel hits drop out
    road_cfg.max_echoes_per_beam = 1;
    // Grazing downward elevation angles: -2.0 deg to -6.5 deg (incidence angle 83.5 to 88.0 deg).
    for (uint16_t i = 0; i < 64; ++i) {
        float el_deg = -2.0f - 4.5f * static_cast<float>(i) / 63.0f;
        road_cfg.firing_table.push_back({i, 0.0f, el_deg * kPiF / 180.0f, 0.0f});
    }

    Transform3f ego_road = Transform3f::Identity();
    ego_road.translation = {0.0f, 0.0f, 1.6f};

    DynamicSurfaceState wet_only_env{};
    wet_only_env.wetness = 1.0f;
    wet_only_env.rain_rate_mmph = 0.0f;

    LidarScanOutput dry_road_scan, wet_road_scan;
    ASSERT_TRUE(pipeline_.TraceLidarScan(road_scene.Bindings(), road_cfg, ego_road, ego_road,
                                         dry_env, MakeIdealHeader("lidar_wet_road", 1), 201,
                                         dry_road_scan, nullptr, &err))
        << err;
    ASSERT_TRUE(pipeline_.TraceLidarScan(road_scene.Bindings(), road_cfg, ego_road, ego_road,
                                         wet_only_env, MakeIdealHeader("lidar_wet_road", 2), 201,
                                         wet_road_scan, nullptr, &err))
        << err;

    ASSERT_GT(dry_road_scan.points.size(), 40u);
    EXPECT_LT(wet_road_scan.points.size(), dry_road_scan.points.size() / 2u)
        << "Wet-asphalt grazing Fresnel reflection must cause severe specular dropout at steep angles";

    double dry_e_sum = 0.0, wet_e_sum = 0.0;
    for (const auto& pt : dry_road_scan.points) dry_e_sum += pt.rx_energy;
    for (const auto& pt : wet_road_scan.points) wet_e_sum += pt.rx_energy;
    EXPECT_LT(wet_e_sum, dry_e_sum * 0.15)
        << "Total wet grazing return energy must drop sharply due to water-film Fresnel reflection";
    road_scene.Destroy(&vk_);
}

// ============================================================================
// 13. [T5-1] Retroreflective Blooming, Saturation Range-Walk & Dynamic glTF PBR
// ============================================================================

TEST_F(GpuRangingTestFixture, GpuLidarRetroreflectiveBloomingRangeWalkAndDynamicPbr) {
    // Narrow retroreflective sign at x = 10.0 m, y in [-0.25, +0.25] (az in [-0.025, +0.025] rad).
    // Also place an alpha-masked dynamic glTF fence (mat_id = 32) at x = -10 m in front of a wall at -18 m.
    MeshMaterialPbr alpha_fence{};
    alpha_fence.name = "chainlink_fence";
    alpha_fence.base_color_factor = {0.6f, 0.6f, 0.6f, 1.0f};
    alpha_fence.metallic_factor = 0.7f;
    alpha_fence.roughness_factor = 0.4f;
    alpha_fence.alpha_mode = AlphaMode::kMask;
    alpha_fence.alpha_cutoff = 0.5f;

    std::string err;
    ASSERT_TRUE(pipeline_.RegisterDynamicPbrMaterial(32u, alpha_fence, DynamicSurfaceState{}, &err))
        << err;

    std::vector<PhotorealMeshInput> meshes{
        {1u, MakeBoxMesh({10.0f, -0.25f, -1.0f}, {10.05f, 0.25f, 1.0f},
                         BuiltinMaterialId::kRetroreflectiveSign, SemanticClassId::kTrafficSign)},
        {2u, MakeBoxMesh({-10.05f, -3.0f, -2.0f}, {-10.0f, 3.0f, 2.0f},
                         32u, SemanticClassId::kGuardrail), {alpha_fence}},
        {3u, MakeBoxMesh({-18.2f, -4.0f, -3.0f}, {-18.0f, 4.0f, 3.0f},
                         BuiltinMaterialId::kConcrete, SemanticClassId::kBuilding)},
    };
    std::vector<PhotorealInstanceInput> instances{
        {1u, 621u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
        {2u, 622u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
        {3u, 623u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
    };

    StandaloneRangingScene scene;
    ASSERT_TRUE(GpuRangingSensorPipeline::BuildStandaloneScene(&vk_, meshes, instances, scene, &err))
        << err;

    // Horizontal sweep across the retroreflective sign: beams near center hit sign; adjacent beams miss sign edge.
    LidarConfig cfg;
    cfg.sensor_id = "lidar_retro";
    cfg.wavelength_nm = 905.0f;
    cfg.tx_energy_j = 100.0f;      // High pulse energy so retroreflective sign strongly saturates detector
    cfg.system_constant_k = 1.0f;
    cfg.saturation_energy = 1.0f;  // Overdrive ~ 6.85x => negative range-walk bias + adjacent-beam blooming
    cfg.detection_threshold = 1e-5f;
    cfg.max_echoes_per_beam = 2;
    for (uint16_t i = 0; i < 15; ++i) {
        float az = -0.105f + 0.015f * static_cast<float>(i);
        cfg.firing_table.push_back({0, az, 0.0f, 0.0f});
    }

    LidarScanOutput retro_scan;
    ASSERT_TRUE(pipeline_.TraceLidarScan(scene.Bindings(), cfg, Transform3f::Identity(),
                                         Transform3f::Identity(), DynamicSurfaceState{},
                                         MakeIdealHeader("lidar_retro", 1), 301, retro_scan,
                                         nullptr, &err))
        << err;

    size_t saturated_walked = 0;
    for (const auto& pt : retro_scan.points) {
        if (pt.hit_entity.id == 621u && pt.saturated && pt.echo_index == 0u) {
            // Leading-edge saturation range-walk shifts measured range closer than true 10.0 m.
            EXPECT_LT(pt.range_m, 9.96f) << "Saturated retroreflector must exhibit negative range-walk bias";
            EXPECT_GT(pt.range_m, 9.70f);
            ++saturated_walked;
        }
    }
    EXPECT_GE(saturated_walked, 3u) << "Expected saturated beams directly on retroreflective sign";
    EXPECT_GE(pipeline_.LastLidarBloomCount(), 2u)
        << "Expected adjacent-beam blooming crosstalk halo points outside both edges of the retroreflective sign";

    // Alpha-masked dynamic PBR fence (mat_id=32) at -X: some beams hit fence, some penetrate straight to wall at 18 m!
    LidarConfig fence_cfg;
    fence_cfg.sensor_id = "lidar_alpha_fence";
    fence_cfg.tx_energy_j = 10.0f;
    fence_cfg.saturation_energy = 100.0f;
    fence_cfg.max_echoes_per_beam = 1;  // Single-echo mode proves candidate alpha-test penetration!
    for (uint16_t i = 0; i < 64; ++i) {
        float az = kPiF - 0.12f + 0.24f * static_cast<float>(i) / 63.0f;
        fence_cfg.firing_table.push_back({i, az, 0.0f, 0.0f});
    }
    LidarScanOutput fence_scan;
    ASSERT_TRUE(pipeline_.TraceLidarScan(scene.Bindings(), fence_cfg, Transform3f::Identity(),
                                         Transform3f::Identity(), DynamicSurfaceState{},
                                         MakeIdealHeader("lidar_alpha_fence", 2), 302, fence_scan,
                                         nullptr, &err))
        << err;
    size_t fence_hits = 0, wall_penetrations = 0;
    for (const auto& pt : fence_scan.points) {
        if (pt.hit_entity.id == 622u) ++fence_hits;
        if (pt.hit_entity.id == 623u) ++wall_penetrations;
    }
    EXPECT_GT(fence_hits, 5u) << "Expected some rays to hit alpha-masked fence";
    EXPECT_GT(wall_penetrations, 5u) << "Expected some rays to penetrate alpha-masked fence via candidate traversal";

    scene.Destroy(&vk_);
}

// ============================================================================
// 14. [T5-2] Radar Resolution-Derived Clustering Separates Adjacent-Lane Vehicles at 30 m
// ============================================================================

TEST_F(GpuRangingTestFixture, GpuRadarClusteringSeparatesAdjacentLaneVehiclesAt30m) {
    // Two standard-width vehicles (width 1.8 m) at x = 30.0 m in adjacent 3.5 m lanes:
    //   Vehicle A at (30.0, 0.0, 0.75) -> az ~ 0.000 rad
    //   Vehicle B at (30.0, 3.5, 0.75) -> az ~ +0.116 rad (~6.65 deg)
    // Identical range and velocity; previously merged by hardcoded kAzimuthGateRad = 0.20 (11.5 deg)!
    std::vector<PhotorealMeshInput> meshes{
        {1u, MakeBoxMesh({-2.2f, -0.9f, -0.75f}, {2.2f, 0.9f, 0.75f},
                         BuiltinMaterialId::kCarPaint, SemanticClassId::kVehicle)},
    };
    Transform3f pose_a = Transform3f::Identity();
    pose_a.translation = {30.0f, 0.0f, 0.75f};
    Transform3f pose_b = Transform3f::Identity();
    pose_b.translation = {30.0f, 3.5f, 0.75f};

    std::vector<PhotorealInstanceInput> instances{
        {1u, 701u, pose_a, {1, 1, 1}, 0u, 0u, {}, 0xFFu},
        {1u, 702u, pose_b, {1, 1, 1}, 0u, 0u, {}, 0xFFu},
    };

    StandaloneRangingScene scene;
    std::string err;
    ASSERT_TRUE(GpuRangingSensorPipeline::BuildStandaloneScene(&vk_, meshes, instances, scene, &err))
        << err;

    pipeline_.SetRadarGridResolution(128, 16);
    RadarConfig rcfg;
    rcfg.sensor_id = "radar_adj_lane";
    rcfg.horizontal_fov_rad = 120.0f * kPiF / 180.0f;
    rcfg.vertical_fov_rad = 20.0f * kPiF / 180.0f;
    rcfg.min_range_m = 0.5f;
    rcfg.max_range_m = 150.0f;
    rcfg.reference_tx_gain_db = 50.0f;
    rcfg.min_intensity_db = -60.0f;
    rcfg.azimuth_noise_stddev_rad = 0.005f;

    ActorSnapshot ego{};
    ego.entity = EntityId{1, 1};
    ego.pose.translation = {0.0f, 0.0f, 0.5f};

    std::vector<Vec3f> vels{{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
    RadarFrameOutput frame1;
    ASSERT_TRUE(pipeline_.TraceRadarFrame(scene.Bindings(), rcfg, ego, vels,
                                          DynamicSurfaceState{}, MakeIdealHeader("radar_adj_lane", 1),
                                          401, frame1, nullptr, &err))
        << err;

    // Verify exact separation into 2 distinct clusters (one per adjacent lane) with zero Doppler help.
    EXPECT_EQ(frame1.detections.size(), 2u)
        << "Adjacent-lane vehicles at 30 m (6.65 deg apart) must NOT merge into one cluster";

    bool found_lane0 = false, found_lane1 = false;
    for (size_t i = 0; i < frame1.detections.size(); ++i) {
        const auto& d = frame1.detections[i];
        const auto& m = pipeline_.LastRadarClusterMeta()[i];
        if (m.target_instance_id == 701u && std::abs(d.azimuth_rad) < 0.03f) {
            found_lane0 = true;
        }
        if (m.target_instance_id == 702u && std::abs(d.azimuth_rad - std::atan2(3.5f, 27.8f)) < 0.03f) {
            found_lane1 = true;
        }
    }
    EXPECT_TRUE(found_lane0) << "Expected distinct detection for ego-lane vehicle (id=701)";
    EXPECT_TRUE(found_lane1) << "Expected distinct detection for adjacent-lane vehicle (id=702)";

    // Verify compact GPU readback & descriptor set caching across consecutive frames.
    EXPECT_EQ(pipeline_.LastRadarCompactCount(), pipeline_.LastRawRadarHits().size());
    EXPECT_EQ(pipeline_.LastRadarReadbackBytes(),
              16u + static_cast<VkDeviceSize>(pipeline_.LastRadarCompactCount()) * sizeof(GpuRadarHit));

    const uint64_t radar_desc_updates_1 = pipeline_.RadarDescriptorUpdateCount();
    RadarFrameOutput frame2;
    EXPECT_TRUE(pipeline_.TraceRadarFrame(scene.Bindings(), rcfg, ego, vels,
                                          DynamicSurfaceState{}, MakeIdealHeader("radar_adj_lane", 2),
                                          402, frame2, nullptr, &err))
        << err;
    EXPECT_EQ(pipeline_.RadarDescriptorUpdateCount(), radar_desc_updates_1);
    EXPECT_EQ(frame2.detections.size(), 2u);

    scene.Destroy(&vk_);
}

// ============================================================================
// 15. [T5-2] Radar Power-Scaling Invariance Under Doubled Ray Grid Density
// ============================================================================

TEST_F(GpuRangingTestFixture, GpuRadarIntensityInvariantToRayGridDensity) {
    // Extended metallic vehicle target at x = 22.0 m.
    std::vector<PhotorealMeshInput> meshes{
        {1u, MakeBoxMesh({21.0f, -1.2f, -0.5f}, {23.0f, 1.2f, 1.5f},
                         BuiltinMaterialId::kCarPaint, SemanticClassId::kVehicle)},
    };
    std::vector<PhotorealInstanceInput> instances{
        {1u, 711u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
    };
    StandaloneRangingScene scene;
    std::string err;
    ASSERT_TRUE(GpuRangingSensorPipeline::BuildStandaloneScene(&vk_, meshes, instances, scene, &err))
        << err;

    RadarConfig rcfg;
    rcfg.sensor_id = "radar_density";
    rcfg.horizontal_fov_rad = 120.0f * kPiF / 180.0f;
    rcfg.vertical_fov_rad = 20.0f * kPiF / 180.0f;
    rcfg.min_range_m = 0.5f;
    rcfg.max_range_m = 150.0f;
    rcfg.reference_tx_gain_db = 50.0f;
    rcfg.min_intensity_db = -60.0f;

    ActorSnapshot ego{};
    ego.entity = EntityId{1, 1};
    ego.pose.translation = {0.0f, 0.0f, 0.5f};

    // Grid 1: 128 x 16
    pipeline_.SetRadarGridResolution(128, 16);
    RadarFrameOutput f_128x16;
    EXPECT_TRUE(pipeline_.TraceRadarFrame(scene.Bindings(), rcfg, ego, {{0, 0, 0}},
                                          DynamicSurfaceState{}, MakeIdealHeader("radar_density", 1),
                                          501, f_128x16, nullptr, &err))
        << err;
    EXPECT_EQ(f_128x16.detections.size(), 1u);
    const size_t hits_128x16 = pipeline_.LastRawRadarHits().size();
    const float db_128x16 = f_128x16.detections.empty() ? -999.0f : f_128x16.detections[0].intensity_db;

    // Grid 2: 256 x 16 (2x azimuth ray density -> old bug inflated +3.0 dB!)
    pipeline_.SetRadarGridResolution(256, 16);
    RadarFrameOutput f_256x16;
    EXPECT_TRUE(pipeline_.TraceRadarFrame(scene.Bindings(), rcfg, ego, {{0, 0, 0}},
                                          DynamicSurfaceState{}, MakeIdealHeader("radar_density", 2),
                                          501, f_256x16, nullptr, &err))
        << err;
    EXPECT_EQ(f_256x16.detections.size(), 1u);
    const size_t hits_256x16 = pipeline_.LastRawRadarHits().size();
    const float db_256x16 = f_256x16.detections.empty() ? -999.0f : f_256x16.detections[0].intensity_db;

    // Grid 3: 256 x 32 (4x total ray density -> old bug inflated +6.0 dB!)
    pipeline_.SetRadarGridResolution(256, 32);
    RadarFrameOutput f_256x32;
    EXPECT_TRUE(pipeline_.TraceRadarFrame(scene.Bindings(), rcfg, ego, {{0, 0, 0}},
                                          DynamicSurfaceState{}, MakeIdealHeader("radar_density", 3),
                                          501, f_256x32, nullptr, &err))
        << err;
    EXPECT_EQ(f_256x32.detections.size(), 1u);
    const size_t hits_256x32 = pipeline_.LastRawRadarHits().size();
    const float db_256x32 = f_256x32.detections.empty() ? -999.0f : f_256x32.detections[0].intensity_db;

    EXPECT_GT(hits_256x16, hits_128x16);
    EXPECT_GT(hits_256x32, hits_256x16);
    EXPECT_NEAR(db_256x16, db_128x16, 1.0f)
        << "Doubling azimuth ray density must NOT inflate reported dB intensity by +3 dB";
    EXPECT_NEAR(db_256x32, db_128x16, 1.0f)
        << "Quadrupling ray grid density must NOT inflate reported dB intensity by +6 dB";
    EXPECT_NEAR(db_256x32, db_256x16, 0.5f)
        << "Doubling elevation ray density must remain tightly invariant";

    scene.Destroy(&vk_);
}

// ============================================================================
// 16. [T5-2] Dry-Road 3-Bounce Multipath, Wheel/Pedestrian Micro-Doppler & Doppler Wrapping
// ============================================================================

TEST_F(GpuRangingTestFixture, GpuRadarThreeBounceDryRoadMultipathMicroDopplerAndDynamicPbr) {
    std::string err;

    // Part A: Dry-asphalt 3-bounce ground -> underbody -> ground (and occluded rear vehicle) multipath.
    // Dry asphalt (wetness = 0.0) MUST reflect at 77 GHz (fixing old spec = 0.20 <= 0.25 cutoff!).
    // Road at z = 0.0; Lead car underbody raised at z in [0.45, 1.5], x in [10, 14];
    // Occluded second car behind lead car at x in [20, 24], z in [0.1, 1.5].
    std::vector<PhotorealMeshInput> mp3_meshes{
        {1u, MakeBoxMesh({0.0f, -10.0f, -0.2f}, {35.0f, 10.0f, 0.0f},
                         BuiltinMaterialId::kAsphalt, SemanticClassId::kRoad)},
        {2u, MakeBoxMesh({10.0f, -1.5f, 0.45f}, {14.0f, 1.5f, 1.6f},
                         BuiltinMaterialId::kCarPaint, SemanticClassId::kVehicle)},
        {3u, MakeBoxMesh({20.0f, -1.5f, 0.10f}, {24.0f, 1.5f, 1.6f},
                         BuiltinMaterialId::kCarPaint, SemanticClassId::kVehicle)},
    };
    std::vector<PhotorealInstanceInput> mp3_insts{
        {1u, 801u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
        {2u, 802u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
        {3u, 803u, Transform3f::Identity(), {1, 1, 1}, 0u, 0u, {}, 0xFFu},
    };
    StandaloneRangingScene mp3_scene;
    ASSERT_TRUE(GpuRangingSensorPipeline::BuildStandaloneScene(&vk_, mp3_meshes, mp3_insts,
                                                               mp3_scene, &err))
        << err;

    pipeline_.SetRadarGridResolution(96, 32);
    pipeline_.SetRadarSpecularThreshold(0.25f);  // Even at 0.25, calibrated dry asphalt (>0.42) bounces!

    RadarConfig rcfg;
    rcfg.sensor_id = "radar_3bounce";
    rcfg.horizontal_fov_rad = 60.0f * kPiF / 180.0f;
    rcfg.vertical_fov_rad = 24.0f * kPiF / 180.0f;
    rcfg.min_range_m = 0.5f;
    rcfg.max_range_m = 120.0f;
    rcfg.reference_tx_gain_db = 60.0f;
    rcfg.min_intensity_db = -60.0f;

    ActorSnapshot ego{};
    ego.entity = EntityId{1, 1};
    ego.pose.translation = {0.0f, 0.0f, 0.55f};

    DynamicSurfaceState dry_env{};  // wetness = 0.0 (completely dry asphalt!)
    RadarFrameOutput mp3_frame;
    ASSERT_TRUE(pipeline_.TraceRadarFrame(mp3_scene.Bindings(), rcfg, ego,
                                          {{0, 0, 0}, {-5, 0, 0}, {-8, 0, 0}},
                                          dry_env, MakeIdealHeader("radar_3bounce", 1),
                                          601, mp3_frame, nullptr, &err))
        << err;

    size_t three_bounce_hits = 0;
    for (const auto& h : pipeline_.LastRawRadarHits()) {
        if (h.meta[1] == 2u) {
            ++three_bounce_hits;
        }
    }
    EXPECT_GT(three_bounce_hits, 0u)
        << "Expected 3-bounce dry-asphalt ground-underbody-ground multipath hits";
    mp3_scene.Destroy(&vk_);

    // Part B: Wheel-rotation micro-Doppler spread on moving vehicle & limb-swing on moving pedestrian.
    std::vector<PhotorealMeshInput> md_meshes{
        {1u, MakeBoxMesh({-2.0f, -1.0f, 0.0f}, {2.0f, 1.0f, 1.5f},
                         BuiltinMaterialId::kCarPaint, SemanticClassId::kVehicle)},
        {2u, MakeBoxMesh({-0.3f, -0.35f, 0.0f}, {0.3f, 0.35f, 1.75f},
                         BuiltinMaterialId::kPedestrianRubber, SemanticClassId::kPedestrian)},
    };
    Transform3f car_tf = Transform3f::Identity();
    car_tf.translation = {14.0f, -3.5f, 0.0f};
    Transform3f ped_tf = Transform3f::Identity();
    ped_tf.translation = {14.0f, 3.5f, 0.0f};
    std::vector<PhotorealInstanceInput> md_insts{
        {1u, 811u, car_tf, {1, 1, 1}, 0u, 0u, {}, 0xFFu},
        {2u, 812u, ped_tf, {1, 1, 1}, 0u, 0u, {}, 0xFFu},
    };
    StandaloneRangingScene md_scene;
    ASSERT_TRUE(GpuRangingSensorPipeline::BuildStandaloneScene(&vk_, md_meshes, md_insts,
                                                               md_scene, &err))
        << err;

    pipeline_.SetRadarGridResolution(128, 32);
    RadarFrameOutput md_frame;
    ASSERT_TRUE(pipeline_.TraceRadarFrame(md_scene.Bindings(), rcfg, ego,
                                          {{-12.0f, 0.0f, 0.0f}, {-1.8f, 0.0f, 0.0f}},
                                          dry_env, MakeIdealHeader("radar_micro_doppler2", 2),
                                          602, md_frame, nullptr, &err))
        << err;

    float car_min_v = 1e9f, car_max_v = -1e9f;
    float ped_min_v = 1e9f, ped_max_v = -1e9f;
    for (const auto& h : pipeline_.LastRawRadarHits()) {
        if (h.meta[1] != 0u) continue;
        if (h.meta[2] == 811u) {
            car_min_v = std::min(car_min_v, h.range_az_el_vel[3]);
            car_max_v = std::max(car_max_v, h.range_az_el_vel[3]);
        } else if (h.meta[2] == 812u) {
            ped_min_v = std::min(ped_min_v, h.range_az_el_vel[3]);
            ped_max_v = std::max(ped_max_v, h.range_az_el_vel[3]);
        }
    }
    EXPECT_GT(car_max_v - car_min_v, 6.0f)
        << "Moving vehicle must exhibit wheel-rotation micro-Doppler velocity spread";
    EXPECT_GT(ped_max_v - ped_min_v, 1.5f)
        << "Moving pedestrian must exhibit limb-swing micro-Doppler velocity spread";

    // Part C: Unambiguous Doppler velocity wrapping & dynamic glTF PBR radar RCS (>= 32).
    GpuRadarSim2RealConfig wrap_s2r = pipeline_.RadarSim2RealConfig();
    wrap_s2r.v_max_unambiguous_mps = 25.0f;
    wrap_s2r.enable_micro_doppler = false;
    pipeline_.SetRadarSim2RealConfig(wrap_s2r);

    RadarFrameOutput wrap_vel_frame;
    ASSERT_TRUE(pipeline_.TraceRadarFrame(md_scene.Bindings(), rcfg, ego,
                                          {{-40.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}},
                                          dry_env, MakeIdealHeader("radar_wrap_vel", 3),
                                          603, wrap_vel_frame, nullptr, &err))
        << err;
    bool saw_wrapped_car = false;
    for (size_t i = 0; i < wrap_vel_frame.detections.size(); ++i) {
        if (pipeline_.LastRadarClusterMeta()[i].target_instance_id == 811u) {
            // -40 m/s wrapped modulo 50 m/s into [-25, +25] => +10 m/s (with cos(az) ~ 0.96 -> ~+10 m/s).
            EXPECT_GT(wrap_vel_frame.detections[i].radial_velocity_mps, 5.0f);
            EXPECT_LT(wrap_vel_frame.detections[i].radial_velocity_mps, 15.0f);
            saw_wrapped_car = true;
        }
    }
    EXPECT_TRUE(saw_wrapped_car) << "Expected Doppler-wrapped detection for -40 m/s target with v_max=25 m/s";

    // Restore default Sim2Real config and verify dynamic glTF PBR mat_id >= 32 RCS differentiation.
    pipeline_.SetRadarSim2RealConfig(GpuRadarSim2RealConfig{});
    md_scene.Destroy(&vk_);

    MeshMaterialPbr dyn_metal{};
    dyn_metal.metallic_factor = 0.95f;
    dyn_metal.roughness_factor = 0.15f;
    MeshMaterialPbr dyn_rough_dielectric{};
    dyn_rough_dielectric.metallic_factor = 0.0f;
    dyn_rough_dielectric.roughness_factor = 0.95f;
    ASSERT_TRUE(pipeline_.RegisterDynamicPbrMaterial(35u, dyn_metal, dry_env, &err)) << err;
    ASSERT_TRUE(pipeline_.RegisterDynamicPbrMaterial(36u, dyn_rough_dielectric, dry_env, &err)) << err;

    std::vector<PhotorealMeshInput> pbr_meshes{
        {1u, MakeBoxMesh({-0.5f, -0.8f, -0.8f}, {0.5f, 0.8f, 0.8f}, 35u, SemanticClassId::kVehicle)},
        {2u, MakeBoxMesh({-0.5f, -0.8f, -0.8f}, {0.5f, 0.8f, 0.8f}, 36u, SemanticClassId::kBuilding)},
    };
    Transform3f p1 = Transform3f::Identity();
    p1.translation = {20.0f, -3.5f, 0.55f};
    Transform3f p2 = Transform3f::Identity();
    p2.translation = {20.0f, 3.5f, 0.55f};
    StandaloneRangingScene pbr_scene;
    ASSERT_TRUE(GpuRangingSensorPipeline::BuildStandaloneScene(
        &vk_, pbr_meshes,
        {{1u, 821u, p1, {1, 1, 1}, 0u, 0u, {}, 0xFFu},
         {2u, 822u, p2, {1, 1, 1}, 0u, 0u, {}, 0xFFu}},
        pbr_scene, &err))
        << err;

    RadarFrameOutput pbr_frame;
    ASSERT_TRUE(pipeline_.TraceRadarFrame(pbr_scene.Bindings(), rcfg, ego, {{0, 0, 0}, {0, 0, 0}},
                                          dry_env, MakeIdealHeader("radar_dyn_pbr", 4),
                                          604, pbr_frame, nullptr, &err))
        << err;
    float metal_db = -999.0f, rough_db = -999.0f;
    for (size_t i = 0; i < pbr_frame.detections.size(); ++i) {
        if (pipeline_.LastRadarClusterMeta()[i].target_instance_id == 821u) {
            metal_db = pbr_frame.detections[i].intensity_db;
        }
        if (pipeline_.LastRadarClusterMeta()[i].target_instance_id == 822u) {
            rough_db = pbr_frame.detections[i].intensity_db;
        }
    }
    EXPECT_GT(metal_db, rough_db + 12.0f)
        << "Dynamic glTF metallic material (mat_id=35) must yield much stronger 77 GHz RCS than rough dielectric (mat_id=36)";
    pbr_scene.Destroy(&vk_);
}

}  // namespace
}  // namespace gs
