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
    const GpuRadarClusterMeta* direct_meta = nullptr;
    const RadarDetection* mp_veh = nullptr;
    const GpuRadarClusterMeta* mp_meta = nullptr;

    for (size_t i = 0; i < frame.detections.size(); ++i) {
        const auto& det = frame.detections[i];
        const auto& meta = pipeline_.LastRadarClusterMeta()[i];
        if (!meta.is_multipath && meta.target_instance_id == 200u) {
            direct_veh = &det;
            direct_meta = &meta;
        }
        if (meta.is_multipath && meta.target_instance_id == 200u && meta.reflector_instance_id == 100u) {
            mp_veh = &det;
            mp_meta = &meta;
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
    // Verify exact incoherent power sum across raw hits.
    double expected_lin_power = 0.0;
    for (const auto& h : pipeline_.LastRawRadarHits()) {
        expected_lin_power += std::pow(10.0, static_cast<double>(h.intensity_d1_d2_rcs[0]) / 10.0);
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

}  // namespace
}  // namespace gs
