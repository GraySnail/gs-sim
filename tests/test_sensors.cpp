#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <memory>
#include <unordered_map>
#include <vector>

#include "engine/core/interfaces/sim_interfaces.hpp"
#include "engine/core/math/geo_coord.hpp"
#include "engine/core/math/math_types.hpp"
#include "sensors/camera/distortion/ray_lut.hpp"
#include "sensors/camera/isp/pixel_format.hpp"
#include "sensors/camera/models/camera_models.hpp"
#include "sensors/gnss/gnss_sensor.hpp"
#include "sensors/ground_truth.hpp"
#include "sensors/imu/imu_sensor.hpp"
#include "sensors/lidar/lidar_sensor.hpp"
#include "sensors/radar/radar_sensor.hpp"
#include "sensors/stream_registry.hpp"
#include "sensors/ultrasonic/uss_sensor.hpp"

using namespace gs;

namespace {

class MockWorldSnapshot final : public IWorldSnapshotView {
public:
    RunBatchId run_batch = 1;
    uint64_t snapshot_id = 1;
    RationalTime sample_time{1, 10};
    uint64_t state_version = 1;
    uint32_t material_version = 1;
    EnuOrigin origin{};
    DynamicSurfaceState env{};
    std::vector<ActorSnapshot> actors;

    RunBatchId RunBatch() const override { return run_batch; }
    uint64_t SnapshotId() const override { return snapshot_id; }
    RationalTime SampleTime() const override { return sample_time; }
    uint64_t StateVersion() const override { return state_version; }
    uint32_t MaterialVersion() const override { return material_version; }
    const EnuOrigin& Origin() const override { return origin; }
    const DynamicSurfaceState& EnvironmentState() const override { return env; }
    const std::vector<ActorSnapshot>& Actors() const override { return actors; }
    std::optional<ActorSnapshot> FindActor(EntityId id) const override {
        for (const auto& a : actors) {
            if (a.entity == id) return a;
        }
        return std::nullopt;
    }
};

struct PlaneTarget {
    float x_pos = 10.0f;  // Plane perpendicular to x-axis at x = x_pos, normal = (-1, 0, 0)
    EntityId entity{10, 1};
    MaterialHandle material{1, 1};
    uint32_t semantic_id = 1;
    bool transparent = false;
};

class PlaneRaycastBackend final : public IRaycastBackend {
public:
    std::vector<PlaneTarget> planes;

    RayHit TraceRay(const RayQuery& query) const override {
        auto hits = TraceRayMultiHit(query, 1);
        if (hits.empty()) return {};
        return hits.front();
    }

    std::vector<RayHit> TraceRayMultiHit(const RayQuery& query, uint32_t max_hits) const override {
        std::vector<RayHit> hits;
        if (std::abs(query.direction.x) < 1e-6f) return hits;

        for (const auto& p : planes) {
            float t = (p.x_pos - query.origin.x) / query.direction.x;
            if (t >= query.t_min && t <= query.t_max) {
                RayHit h;
                h.hit = true;
                h.entity = p.entity;
                h.material = p.material;
                h.semantic_class_id = p.semantic_id;
                h.distance = t;
                h.position = query.origin + query.direction * t;
                h.normal = (query.direction.x > 0.0f) ? Vec3f{-1.0f, 0.0f, 0.0f}
                                                      : Vec3f{1.0f, 0.0f, 0.0f};
                h.is_transparent = p.transparent;
                hits.push_back(h);
            }
        }
        std::sort(hits.begin(), hits.end(),
                  [](const RayHit& a, const RayHit& b) { return a.distance < b.distance; });
        if (hits.size() > max_hits) hits.resize(max_hits);
        return hits;
    }
};

class MockMaterialDatabase final : public IMaterialDatabase {
public:
    struct Entry {
        float lidar_refl_905 = 0.5f;
        float lidar_refl_1550 = 0.5f;
        float lidar_trans = 0.0f;
        float lidar_retro = 0.0f;
        float acoustic_refl = 0.9f;
        float radar_rcs_dbm2 = 10.0f;
    };

    std::unordered_map<uint32_t, Entry> entries;

    MaterialEvalResult Evaluate(MaterialHandle handle,
                                const DynamicSurfaceState& /*surface_state*/,
                                const MaterialQuery& query) const override {
        MaterialEvalResult r;
        auto it = entries.find(handle.material_id);
        if (it == entries.end()) {
            r.valid = false;
            r.error = "material not found";
            return r;
        }
        const Entry& e = it->second;
        r.valid = true;
        if (query.domain == MaterialDomain::kLidar) {
            r.reflectance = (query.wavelength_nm > 1200.0f) ? e.lidar_refl_1550 : e.lidar_refl_905;
            r.transmittance = e.lidar_trans;
            r.retro_reflection = e.lidar_retro;
            r.absorptance = std::max(0.0f, 1.0f - r.reflectance - r.transmittance);
        } else if (query.domain == MaterialDomain::kAcoustic) {
            r.reflectance = e.acoustic_refl;
        } else if (query.domain == MaterialDomain::kRadar) {
            r.radar_rcs_dbm2 = e.radar_rcs_dbm2;
        }
        return r;
    }
};

}  // namespace

// ============================================================================
// 1. Stream Registry (P1-4), Dual-Mode RNG Isolation & Fault Injection
// ============================================================================

TEST(StreamRegistryTest, SharedSampleIdIndependentSequenceAndDualStreamIsolation) {
    StreamRegistry reg(7);

    uint32_t s_real = reg.RegisterStream(
        {0, "front/realistic/color", "front", MeasurementMode::kRealistic,
         StreamOutputKind::kColor, "RGB24:1920x1080", false, 1, 1});
    uint32_t s_ideal = reg.RegisterStream(
        {0, "front/ideal/color", "front", MeasurementMode::kIdeal,
         StreamOutputKind::kColor, "RGB24:1920x1080", true, 1, 1});
    uint32_t s_depth = reg.RegisterStream(
        {0, "front/ideal/depth", "front", MeasurementMode::kIdeal,
         StreamOutputKind::kDepth, "R32F:1920x1080", true, 1, 1});

    ASSERT_NE(s_real, 0u);
    ASSERT_NE(s_ideal, 0u);
    ASSERT_NE(s_depth, 0u);
    EXPECT_NE(s_real, s_ideal);
    EXPECT_NE(s_ideal, s_depth);

    // Duplicate stream name rejected.
    std::string err;
    EXPECT_EQ(reg.RegisterStream({0, "front/realistic/color", "front", MeasurementMode::kRealistic,
                                  StreamOutputKind::kColor, "", false, 1, 1}, &err), 0u);
    EXPECT_FALSE(err.empty());

    // Privileged ground-truth stream requires authorization.
    EXPECT_FALSE(reg.Subscribe(s_depth, "algo_client", false, &err).has_value());
    auto sub_depth = reg.Subscribe(s_depth, "eval_client", true);
    ASSERT_TRUE(sub_depth.has_value());

    // Sequence starts at 1 for periodic outputs and increments even when unsubscribed!
    auto acq1 = reg.BeginAcquisition("front", RationalTime(0, 1), RationalTime(1, 30), 100);
    auto init_hdr = reg.NextPlannedHeader(s_real, acq1, /*is_initial_state=*/true);
    ASSERT_TRUE(init_hdr.has_value());
    EXPECT_EQ(init_hdr->sequence, 0u);  // Initial state is separate from periodic sequence.

    auto h_real_1 = reg.NextPlannedHeader(s_real, acq1);
    auto h_ideal_1 = reg.NextPlannedHeader(s_ideal, acq1);
    auto h_depth_1 = reg.NextPlannedHeader(s_depth, acq1);
    ASSERT_TRUE(h_real_1 && h_ideal_1 && h_depth_1);

    // All three derived outputs share sample_id and run_batch, with distinct stream_id.
    EXPECT_EQ(h_real_1->sample_id, acq1.sample_id);
    EXPECT_EQ(h_ideal_1->sample_id, acq1.sample_id);
    EXPECT_EQ(h_depth_1->sample_id, acq1.sample_id);
    EXPECT_EQ(h_real_1->sequence, 1u);
    EXPECT_EQ(h_ideal_1->sequence, 1u);
    EXPECT_EQ(h_depth_1->sequence, 1u);

    // Unsubscribed stream still advances planned sequence on next acquisition.
    auto acq2 = reg.BeginAcquisition("front", RationalTime(1, 30), RationalTime(2, 30), 101);
    auto h_real_2 = reg.NextPlannedHeader(s_real, acq2);
    ASSERT_TRUE(h_real_2.has_value());
    EXPECT_EQ(h_real_2->sequence, 2u);
    EXPECT_EQ(reg.CurrentPlannedSequence(s_real), 2u);
    // Depth wasn't published on acq2 (e.g. decimated), so its sequence stays at 1.
    EXPECT_EQ(reg.CurrentPlannedSequence(s_depth), 1u);

    // P1-4: Subscribe to both realistic and ideal; duplicate ideal & unsubscribe ideal
    // must NOT affect realistic callback count, sequence, or RNG outputs.
    auto sub_real = reg.Subscribe(s_real, "client_a", false);
    auto sub_ideal = reg.Subscribe(s_ideal, "client_a", true);
    ASSERT_TRUE(sub_real && sub_ideal);
    EXPECT_EQ(sub_ideal->generation, 1u);

    auto acq3 = reg.BeginAcquisition("front", RationalTime(2, 30), RationalTime(3, 30), 102);
    auto h_real_3 = reg.NextPlannedHeader(s_real, acq3);
    auto h_ideal_3 = reg.NextPlannedHeader(s_ideal, acq3);
    ASSERT_TRUE(h_real_3 && h_ideal_3);

    auto d1 = reg.EvaluateDelivery(sub_real->subscription_id, sub_real->generation, *h_real_3);
    EXPECT_TRUE(d1.deliver);

    // Deliver ideal once, then duplicate ideal: duplicate must be rejected.
    auto di1 = reg.EvaluateDelivery(sub_ideal->subscription_id, sub_ideal->generation, *h_ideal_3);
    EXPECT_TRUE(di1.deliver);
    auto di_dup = reg.EvaluateDelivery(sub_ideal->subscription_id, sub_ideal->generation, *h_ideal_3);
    EXPECT_FALSE(di_dup.deliver);
    EXPECT_TRUE(di_dup.is_duplicate);

    // Unsubscribe ideal & re-subscribe: generation increments to 2, stale gen 1 rejected.
    EXPECT_TRUE(reg.Unsubscribe(sub_ideal->subscription_id));
    auto sub_ideal_gen2 = reg.Subscribe(s_ideal, "client_a", true);
    ASSERT_TRUE(sub_ideal_gen2.has_value());
    EXPECT_EQ(sub_ideal_gen2->generation, 2u);

    auto acq4 = reg.BeginAcquisition("front", RationalTime(3, 30), RationalTime(4, 30), 103);
    auto h_real_4 = reg.NextPlannedHeader(s_real, acq4);
    auto h_ideal_4 = reg.NextPlannedHeader(s_ideal, acq4);
    ASSERT_TRUE(h_real_4 && h_ideal_4);

    auto stale = reg.EvaluateDelivery(sub_ideal_gen2->subscription_id, 1u, *h_ideal_4);
    EXPECT_FALSE(stale.deliver);
    EXPECT_TRUE(stale.stale_generation);

    auto d2 = reg.EvaluateDelivery(sub_real->subscription_id, sub_real->generation, *h_real_4);
    EXPECT_TRUE(d2.deliver);
    EXPECT_EQ(reg.GetSubscription(sub_real->subscription_id)->callback_count, 2u);

    // Dual-mode RNG isolation: drawing from ideal RNG never changes realistic RNG output.
    DeterministicRng real_only = StreamRegistry::MakeSensorRng(42, "front", MeasurementMode::kRealistic, 10, 0);
    uint64_t expected_real_0 = real_only.NextU64();
    uint64_t expected_real_1 = real_only.NextU64();

    DeterministicRng ideal_rng = StreamRegistry::MakeSensorRng(42, "front", MeasurementMode::kIdeal, 10, 0);
    uint64_t ideal_val = ideal_rng.NextU64();
    EXPECT_NE(ideal_val, expected_real_0);

    DeterministicRng real_with_ideal = StreamRegistry::MakeSensorRng(42, "front", MeasurementMode::kRealistic, 10, 0);
    EXPECT_EQ(real_with_ideal.NextU64(), expected_real_0);
    EXPECT_EQ(real_with_ideal.NextU64(), expected_real_1);
}

TEST(StreamRegistryTest, FaultInjectionAccountingIsolatedFromRealSystemDrops) {
    FaultInjectionController ctrl;
    FaultSpec f;
    f.sensor_id = "lidar";
    f.stage = FaultStage::kMeasurement;
    f.type = FaultType::kBeamDrop;
    f.t_start = RationalTime(1, 1);
    f.t_end = RationalTime(2, 1);
    f.drop_probability = 1.0f;
    uint64_t fid = ctrl.AddFault(f);
    EXPECT_GT(fid, 0u);

    EXPECT_FALSE(ctrl.HasActiveFault("lidar", FaultStage::kMeasurement, FaultType::kBeamDrop,
                                     RationalTime(1, 2)));
    FaultSpec active{};
    EXPECT_TRUE(ctrl.HasActiveFault("lidar", FaultStage::kMeasurement, FaultType::kBeamDrop,
                                    RationalTime(3, 2), &active));
    EXPECT_EQ(active.fault_id, fid);

    ctrl.RecordInjection(active, RationalTime(3, 2), 99, "injected_drop");
    ctrl.RecordRealFrameDrop("lidar", RationalTime(5, 2));
    ctrl.RecordRealOverrun("front", RationalTime(5, 2));

    EXPECT_EQ(ctrl.Counters().injected_total, 1u);
    EXPECT_EQ(ctrl.Counters().injected_beam_drop, 1u);
    EXPECT_EQ(ctrl.Counters().real_frame_drops, 1u);
    EXPECT_EQ(ctrl.Counters().real_overruns, 1u);
    EXPECT_EQ(ctrl.RealDropsForSensor("lidar"), 1u);
    EXPECT_EQ(ctrl.RealOverrunsForSensor("front"), 1u);
    ASSERT_EQ(ctrl.ExecutionLog().size(), 1u);
    EXPECT_EQ(ctrl.ExecutionLog()[0].fault_id, fid);
    EXPECT_EQ(ctrl.ExecutionLog()[0].original_sample_time, RationalTime(3, 2));
}

// ============================================================================
// 2. Camera Math Models (ICameraModel)
// ============================================================================

TEST(CameraModelsTest, PinholeExactReferenceAndInvalidInputs) {
    CameraIntrinsics in{1920, 1080, 960.0f, 960.0f, 959.5f, 539.5f, 0.0f};
    PinholeCameraModel cam(in);

    // Exact doc reference: (1, 0, 2) -> (1439.5, 539.5)
    Vec2f px{};
    ASSERT_TRUE(cam.Project({1.0f, 0.0f, 2.0f}, px));
    EXPECT_NEAR(px.x, 1439.5f, 1e-5f);
    EXPECT_NEAR(px.y, 539.5f, 1e-5f);

    Vec3f ray{};
    ASSERT_TRUE(cam.Unproject(px, ray));
    Vec3f expected_dir = Vec3f{1.0f, 0.0f, 2.0f}.Normalized();
    EXPECT_NEAR(ComputeRayAngularErrorRad(expected_dir, ray), 0.0, 1e-6);

    // Behind-camera, z=0, zero vector, NaN must return false.
    EXPECT_FALSE(cam.Project({0.0f, 0.0f, 0.0f}, px));
    EXPECT_FALSE(cam.Project({1.0f, 0.0f, 0.0f}, px));
    EXPECT_FALSE(cam.Project({1.0f, 0.0f, -2.0f}, px));
    EXPECT_FALSE(cam.Project({std::numeric_limits<float>::quiet_NaN(), 0.0f, 1.0f}, px));

    // Valid imaging circle check.
    in.valid_radius_px = 500.0f;
    PinholeCameraModel masked_cam(in);
    EXPECT_TRUE(masked_cam.Unproject({959.5f, 539.5f}, ray));
    EXPECT_FALSE(masked_cam.Unproject({959.5f + 501.0f, 539.5f}, ray));
}

TEST(CameraModelsTest, BrownConradyRoundTripAndNonInvertibleRejection) {
    BrownConradyParams params;
    params.intrinsics = {1920, 1080, 960.0f, 960.0f, 959.5f, 539.5f, 0.0f};
    params.k1 = -0.18f;
    params.k2 = 0.045f;
    params.k3 = -0.004f;
    params.k4 = 0.02f;
    params.k5 = 0.005f;
    params.k6 = 0.0f;
    params.p1 = 0.0012f;
    params.p2 = -0.0008f;

    BrownConradyCameraModel cam(params);

    const std::vector<Vec2f> test_pixels = {
        {959.5f, 539.5f},   // Principal point
        {0.0f, 539.5f},     // Left edge
        {1919.0f, 539.5f},  // Right edge
        {959.5f, 0.0f},     // Top edge
        {959.5f, 1079.0f},  // Bottom edge
        {0.0f, 0.0f},       // Corner
        {1919.0f, 1079.0f}, // Corner
    };

    for (const Vec2f& p : test_pixels) {
        Vec3f ray{};
        ASSERT_TRUE(cam.Unproject(p, ray));
        EXPECT_NEAR(ray.Length(), 1.0f, 1e-5f);
        EXPECT_GT(ray.z, 0.0f);

        Vec2f reproj{};
        ASSERT_TRUE(cam.Project(ray * 5.0f, reproj));
        EXPECT_NEAR(reproj.x, p.x, 1e-3f);
        EXPECT_NEAR(reproj.y, p.y, 1e-3f);
    }

    // Behind-camera rejected.
    Vec2f px{};
    EXPECT_FALSE(cam.Project({0.0f, 0.0f, -1.0f}, px));

    // Extreme fold-back / non-convergence returns false.
    BrownConradyParams bad_params = params;
    bad_params.k1 = -1.5f;
    bad_params.k2 = 0.0f;
    bad_params.k3 = 0.0f;
    bad_params.k4 = 0.0f;
    bad_params.k5 = 0.0f;
    bad_params.k6 = 0.0f;
    bad_params.max_iterations = 10;
    BrownConradyCameraModel fold_cam(bad_params);
    Vec3f dummy_ray{};
    EXPECT_FALSE(fold_cam.Unproject({5000.0f, 5000.0f}, dummy_ray));
}

TEST(CameraModelsTest, OpenCvFisheyeWideFovOver190DegIncludingNegativeZ) {
    OpenCvFisheyeParams params;
    params.intrinsics = {1280, 1080, 300.0f, 300.0f, 639.5f, 539.5f, 540.0f};
    params.k1 = -0.02f;
    params.k2 = 0.004f;
    params.k3 = -0.0005f;
    params.k4 = 0.0001f;
    params.max_fov_rad = 210.0f * kPiF / 180.0f;  // Half-angle = 105 deg (> 90 deg!)

    OpenCvFisheyeCameraModel cam(params);
    EXPECT_GT(cam.MaxMonotonicThetaRad(), 95.0 * kPiD / 180.0);

    // Test angles from 0 deg up to 100 deg (200 deg full FOV -> z < 0!).
    const std::vector<float> test_theta_deg = {0.0f, 30.0f, 60.0f, 90.0f, 95.0f, 100.0f};
    for (float deg : test_theta_deg) {
        float th = deg * kPiF / 180.0f;
        Vec3f pt{std::sin(th), 0.0f, std::cos(th)};
        if (deg > 90.0f) {
            EXPECT_LT(pt.z, 0.0f);  // Confirm rear hemisphere ray!
        }

        Vec2f px{};
        ASSERT_TRUE(cam.Project(pt, px)) << "Failed at theta=" << deg << " deg";
        Vec3f ray{};
        ASSERT_TRUE(cam.Unproject(px, ray)) << "Unproject failed at theta=" << deg << " deg";
        EXPECT_LT(ComputeRayAngularErrorRad(pt, ray), 1e-5);
        if (deg > 90.0f) {
            EXPECT_LT(ray.z, 0.0f);
        }
    }

    // Zero vector & outside valid imaging circle return false.
    Vec2f px{};
    EXPECT_FALSE(cam.Project({0.0f, 0.0f, 0.0f}, px));
    Vec3f ray{};
    EXPECT_FALSE(cam.Unproject({639.5f + 560.0f, 539.5f}, ray));  // Outside valid_radius_px = 540
}

TEST(CameraModelsTest, KannalaBrandtWideFovOver190DegRoundTrip) {
    KannalaBrandtParams params;
    params.intrinsics = {1280, 1080, 300.0f, 300.0f, 639.5f, 539.5f, 530.0f};
    params.k0 = 1.0f;
    params.k1 = -0.015f;
    params.k2 = 0.003f;
    params.k3 = -0.0004f;
    params.k4 = 0.00005f;
    params.max_fov_rad = 200.0f * kPiF / 180.0f;

    KannalaBrandtCameraModel cam(params);

    const std::vector<float> test_theta_deg = {0.0f, 45.0f, 90.0f, 96.0f};
    for (float deg : test_theta_deg) {
        float th = deg * kPiF / 180.0f;
        float phi = 0.4f;
        Vec3f pt{std::sin(th) * std::cos(phi), std::sin(th) * std::sin(phi), std::cos(th)};
        Vec2f px{};
        ASSERT_TRUE(cam.Project(pt, px)) << "KB project failed at " << deg << " deg";
        Vec3f ray{};
        ASSERT_TRUE(cam.Unproject(px, ray)) << "KB unproject failed at " << deg << " deg";
        EXPECT_LT(ComputeRayAngularErrorRad(pt, ray), 1e-5);
        if (deg > 90.0f) {
            EXPECT_LT(ray.z, 0.0f);
        }
    }

    // Outside valid circle returns false.
    Vec3f ray{};
    EXPECT_FALSE(cam.Unproject({639.5f, 539.5f + 535.0f}, ray));
}

TEST(CameraModelsTest, FThetaNormalizedAndPixelPolynomialRoundTrip) {
    // 1. Normalized F-Theta polynomial (NVIDIA DriveWorks style) with >180 deg FOV.
    FThetaParams params;
    params.intrinsics = {1280, 1080, 310.0f, 310.0f, 639.5f, 539.5f, 530.0f};
    params.fw_poly = {0.0f, 1.0f, -0.02f, -0.03f, 0.005f, -0.0005f};
    params.poly_in_pixels = false;
    params.max_fov_rad = 200.0f * kPiF / 180.0f;

    FThetaCameraModel cam(params);
    EXPECT_EQ(cam.Type(), CameraModelType::kFTheta);
    EXPECT_GT(cam.MaxMonotonicThetaRad(), 95.0 * kPiD / 180.0);

    const std::vector<float> test_theta_deg = {0.0f, 20.0f, 55.0f, 90.0f, 96.0f};
    for (float deg : test_theta_deg) {
        float th = deg * kPiF / 180.0f;
        float phi = 0.7f;
        Vec3f pt{std::sin(th) * std::cos(phi), std::sin(th) * std::sin(phi), std::cos(th)};
        Vec2f px{};
        ASSERT_TRUE(cam.Project(pt, px)) << "FTheta project failed at " << deg << " deg";
        Vec3f ray{};
        ASSERT_TRUE(cam.Unproject(px, ray)) << "FTheta unproject failed at " << deg << " deg";
        EXPECT_LT(ComputeRayAngularErrorRad(pt, ray), 1e-5);
        if (deg > 90.0f) {
            EXPECT_LT(ray.z, 0.0f);
        }
    }

    // 2. Pixel-unit F-Theta polynomial with direct linear backward polynomial.
    FThetaParams px_params;
    px_params.intrinsics = {1280, 1080, 1.0f, 1.0f, 639.5f, 539.5f, 520.0f};
    px_params.fw_poly = {0.0f, 300.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    px_params.bw_poly = {0.0f, 1.0f / 300.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    px_params.poly_in_pixels = true;
    px_params.max_fov_rad = 190.0f * kPiF / 180.0f;
    FThetaCameraModel px_cam(px_params);
    Vec3f p_test{std::sin(1.2f), 0.0f, std::cos(1.2f)};
    Vec2f px{};
    ASSERT_TRUE(px_cam.Project(p_test, px));
    EXPECT_NEAR(px.x, 639.5f + 300.0f * 1.2f, 1e-3f);
    Vec3f ray{};
    ASSERT_TRUE(px_cam.Unproject(px, ray));
    EXPECT_LT(ComputeRayAngularErrorRad(p_test, ray), 1e-5);
    EXPECT_FALSE(px_cam.Unproject({639.5f + 530.0f, 539.5f}, ray));
}

TEST(CameraModelsTest, MeiUnifiedOmnidirectionalWideFovRoundTrip) {
    MeiUnifiedParams params;
    params.intrinsics = {1280, 1080, 520.0f, 520.0f, 639.5f, 539.5f, 535.0f};
    params.xi = 1.15f;
    params.k1 = -0.12f;
    params.k2 = 0.025f;
    params.p1 = 0.0005f;
    params.p2 = -0.0004f;
    params.max_fov_rad = 205.0f * kPiF / 180.0f;

    MeiUnifiedCameraModel cam(params);
    EXPECT_EQ(cam.Type(), CameraModelType::kMeiUnified);
    EXPECT_GT(cam.MaxValidThetaRad(), 95.0 * kPiD / 180.0);

    const std::vector<float> test_theta_deg = {0.0f, 25.0f, 60.0f, 90.0f, 98.0f};
    for (float deg : test_theta_deg) {
        float th = deg * kPiF / 180.0f;
        float phi = -0.55f;
        Vec3f pt{std::sin(th) * std::cos(phi), std::sin(th) * std::sin(phi), std::cos(th)};
        Vec2f px{};
        ASSERT_TRUE(cam.Project(pt, px)) << "MeiUnified project failed at " << deg << " deg";
        Vec3f ray{};
        ASSERT_TRUE(cam.Unproject(px, ray)) << "MeiUnified unproject failed at " << deg << " deg";
        EXPECT_LT(ComputeRayAngularErrorRad(pt, ray), 1e-5);
        if (deg > 90.0f) {
            EXPECT_LT(ray.z, 0.0f);
        }
    }

    Vec2f px{};
    EXPECT_FALSE(cam.Project({0.0f, 0.0f, 0.0f}, px));
    Vec3f ray{};
    EXPECT_FALSE(cam.Unproject({639.5f + 540.0f, 539.5f}, ray));
}

TEST(CameraModelsTest, VendorLutRadialAndDenseGridRoundTripAndFactory) {
    // 1. 1D Radial LUT mode (non-linear equidistant + cubic compression curve).
    VendorLutParams radial_params;
    radial_params.intrinsics = {1280, 1080, 320.0f, 320.0f, 639.5f, 539.5f, 530.0f};
    radial_params.radius_in_pixels = false;
    for (int i = 0; i <= 40; ++i) {
        float th = static_cast<float>(i) * (100.0f * kPiF / 180.0f) / 40.0f;
        float r = th - 0.025f * th * th * th;
        radial_params.theta_rad_samples.push_back(th);
        radial_params.radius_samples.push_back(r);
    }
    VendorLutCameraModel radial_cam(radial_params);
    ASSERT_TRUE(radial_cam.IsValid());
    EXPECT_EQ(radial_cam.Type(), CameraModelType::kVendorLut);

    for (float deg : {0.0f, 18.5f, 53.2f, 90.0f, 95.5f}) {
        float th = deg * kPiF / 180.0f;
        float phi = 1.1f;
        Vec3f pt{std::sin(th) * std::cos(phi), std::sin(th) * std::sin(phi), std::cos(th)};
        Vec2f px{};
        ASSERT_TRUE(radial_cam.Project(pt, px));
        Vec3f ray{};
        ASSERT_TRUE(radial_cam.Unproject(px, ray));
        EXPECT_LT(ComputeRayAngularErrorRad(pt, ray), 1e-4);
    }

    // 2. 2D Dense Pixel-to-Ray Grid LUT mode (synthesized from a pinhole camera).
    CameraIntrinsics dense_in{64, 48, 50.0f, 50.0f, 31.5f, 23.5f, 0.0f};
    PinholeCameraModel ref_pin(dense_in);
    VendorLutParams dense_params;
    dense_params.intrinsics = dense_in;
    dense_params.lut_width = 64;
    dense_params.lut_height = 48;
    dense_params.dense_pixel_rays.resize(64u * 48u);
    for (uint32_t y = 0; y < 48; ++y) {
        for (uint32_t x = 0; x < 64; ++x) {
            Vec3f r{};
            ASSERT_TRUE(ref_pin.Unproject({static_cast<float>(x), static_cast<float>(y)}, r));
            dense_params.dense_pixel_rays[y * 64u + x] = r;
        }
    }
    VendorLutCameraModel dense_cam(dense_params);
    ASSERT_TRUE(dense_cam.IsValid());
    const Vec2f sub_px{21.25f, 14.75f};
    Vec3f dense_ray{};
    ASSERT_TRUE(dense_cam.Unproject(sub_px, dense_ray));
    Vec2f dense_reproj{};
    ASSERT_TRUE(dense_cam.Project(dense_ray * 10.0f, dense_reproj));
    EXPECT_NEAR(dense_reproj.x, sub_px.x, 0.05f);
    EXPECT_NEAR(dense_reproj.y, sub_px.y, 0.05f);

    // 3. Factory CreateCameraModel covers every declared CameraModelType cleanly.
    std::string err;
    for (CameraModelType t : {CameraModelType::kPinhole,
                              CameraModelType::kBrownConrady,
                              CameraModelType::kOpenCvFisheye,
                              CameraModelType::kKannalaBrandt,
                              CameraModelType::kFTheta,
                              CameraModelType::kMeiUnified,
                              CameraModelType::kVendorLut}) {
        CameraModelConfig cfg{};
        cfg.type = t;
        cfg.vendor_lut = radial_params;
        auto m = CreateCameraModel(cfg, &err);
        ASSERT_NE(m, nullptr) << "Factory failed for type " << static_cast<int>(t) << ": " << err;
        EXPECT_EQ(m->Type(), t);
        Vec2f p{};
        ASSERT_TRUE(m->Project({0.0f, 0.0f, 2.0f}, p));
        Vec3f r{};
        ASSERT_TRUE(m->Unproject(p, r));
        EXPECT_LT(ComputeRayAngularErrorRad({0.0f, 0.0f, 1.0f}, r), 1e-4);
    }
}

// ============================================================================
// 3. GPU Ray Direction LUT Cache & Error Validation
// ============================================================================

TEST(RayLutTest, CachingKeySharingExtrinsicInvarianceAndAccuracy) {
    OpenCvFisheyeParams p;
    p.intrinsics = {160, 120, 40.0f, 40.0f, 79.5f, 59.5f, 65.0f};
    p.k1 = -0.02f;
    p.k2 = 0.003f;
    p.max_fov_rad = 200.0f * kPiF / 180.0f;
    OpenCvFisheyeCameraModel cam(p);

    RayLutCache cache;
    RayLutKey k1 = RayLutKey::FromOpenCvFisheye(cam, 1);
    auto lut1 = cache.GetOrBuild(k1, cam);
    ASSERT_NE(lut1, nullptr);
    EXPECT_EQ(cache.BuildCount(), 1u);
    EXPECT_EQ(cache.CacheHitCount(), 0u);

    // Second identical camera shares the exact same LUT (zero rebuild).
    auto lut2 = cache.GetOrBuild(k1, cam);
    EXPECT_EQ(lut1.get(), lut2.get());
    EXPECT_EQ(cache.BuildCount(), 1u);
    EXPECT_EQ(cache.CacheHitCount(), 1u);

    // Changing extrinsics only rotates rays and NEVER rebuilds the LUT.
    Transform3f pose_a = MakeForwardCameraExtrinsics({1.0f, 0.0f, 1.5f}, 0.0f);
    Transform3f pose_b = MakeForwardCameraExtrinsics({2.0f, 0.5f, 1.2f}, kPiF * 0.5f);
    Vec3f o_a{}, d_a{}, o_b{}, d_b{};
    ASSERT_TRUE(lut1->SampleWorldRay(80, 60, pose_a, o_a, d_a));
    ASSERT_TRUE(lut1->SampleWorldRay(80, 60, pose_b, o_b, d_b));
    EXPECT_GT((d_a - d_b).Length(), 0.5f);
    EXPECT_EQ(cache.BuildCount(), 1u);

    // Changing intrinsics / mask_version builds a new LUT.
    RayLutKey k2 = k1;
    k2.mask_version = 2;
    auto lut3 = cache.GetOrBuild(k2, cam);
    EXPECT_NE(lut1.get(), lut3.get());
    EXPECT_EQ(cache.BuildCount(), 2u);

    // Accuracy validation against CPU reference model: angular error < 1e-5 rad.
    RayLutValidationStats stats = ValidateRayLut(*lut1, cam, 1);
    EXPECT_EQ(stats.tested_pixels, 160u * 120u);
    EXPECT_GT(stats.valid_pixels, 0u);
    EXPECT_GT(stats.invalid_pixels, 0u);  // Corners outside circular mask radius 65 px.
    EXPECT_LT(stats.max_angular_error_rad, 1e-5);
    EXPECT_LT(stats.p99_angular_error_rad, 1e-5);
    EXPECT_LT(stats.max_reprojection_error_px, 1e-3);

    // Check doc memory budget math: 4 fisheyes of 1280x1080 RGBA32F = 88,473,600 bytes (~88.47 MB).
    uint64_t four_fisheye_lut_bytes = 4ULL * 1280ULL * 1080ULL * sizeof(Vec4f);
    EXPECT_EQ(four_fisheye_lut_bytes, 88473600ULL);
}

// ============================================================================
// 4. Pixel Format Converter, Layout Validator & Camera Suite Configs A/B/C
// ============================================================================

TEST(PixelFormatTest, LayoutsValidationConversionsAndSuiteSpecs) {
    // 1920x1080 packed sizes.
    auto l_rgb = MakePackedPixelLayout(PixelFormat::kRGB24, 1920, 1080);
    auto l_rgba = MakePackedPixelLayout(PixelFormat::kRGBA32, 1920, 1080);
    auto l_nv12 = MakePackedPixelLayout(PixelFormat::kNV12, 1920, 1080);
    auto l_yuv = MakePackedPixelLayout(PixelFormat::kYUV420, 1920, 1080);
    ASSERT_TRUE(l_rgb && l_rgba && l_nv12 && l_yuv);

    EXPECT_EQ(l_rgb->total_bytes, 6220800ULL);
    EXPECT_EQ(l_rgba->total_bytes, 8294400ULL);
    EXPECT_EQ(l_nv12->total_bytes, 3110400ULL);
    EXPECT_EQ(l_nv12->plane_sizes[1], 1036800ULL);
    EXPECT_EQ(l_yuv->total_bytes, 3110400ULL);
    EXPECT_EQ(l_yuv->plane_sizes[1], 518400ULL);
    EXPECT_EQ(l_yuv->plane_sizes[2], 518400ULL);

    // Odd width/height rejected for 4:2:0 formats.
    std::string err;
    EXPECT_FALSE(MakePackedPixelLayout(PixelFormat::kNV12, 1921, 1080, 1,
                                       ColorMatrix::kBT709, ColorRange::kFull, &err).has_value());
    EXPECT_FALSE(MakePackedPixelLayout(PixelFormat::kYUV420, 1920, 1081, 1,
                                       ColorMatrix::kBT709, ColorRange::kFull, &err).has_value());

    // Overlapping planes rejected.
    auto overlap = ValidatePixelLayout(PixelFormat::kNV12, 16, 16,
                                       {0, 100}, {16, 16}, 384);
    EXPECT_FALSE(overlap.valid);
    EXPECT_EQ(overlap.error_code, SimErrorCode::kInvalidPixelLayout);

    // Stride too small rejected.
    auto bad_stride = ValidatePixelLayout(PixelFormat::kRGB24, 16, 16, {0}, {32}, 1024);
    EXPECT_FALSE(bad_stride.valid);

    // Unsupported format rejected before startup.
    auto bad_fmt = ValidatePixelLayout(static_cast<PixelFormat>(99), 16, 16, {0}, {48}, 1024);
    EXPECT_FALSE(bad_fmt.valid);

    // HDR RGBA -> RGB24 / RGBA32 (A=255) / NV12 / YUV420 conversion test on 4x4 image.
    constexpr uint32_t kW = 4, kH = 4;
    std::vector<Vec4f> hdr(kW * kH, {0.5f, 0.5f, 0.5f, 0.25f});  // Neutral gray, alpha=0.25
    IspParams isp;
    isp.enable_tonemap = false;
    isp.enable_gamma = false;
    isp.color_matrix = ColorMatrix::kBT709;
    isp.color_range = ColorRange::kFull;

    std::vector<uint8_t> buf;
    auto rgba_layout = MakePackedPixelLayout(PixelFormat::kRGBA32, kW, kH, 32);
    ASSERT_TRUE(rgba_layout.has_value());
    ASSERT_TRUE(ConvertHdrRgbaToPixelBuffer(hdr, kW, kH, *rgba_layout, isp, buf));
    EXPECT_EQ(buf[0], 128u);
    EXPECT_EQ(buf[1], 128u);
    EXPECT_EQ(buf[2], 128u);
    EXPECT_EQ(buf[3], 255u);  // A must be fixed at 255!

    auto nv12_layout = MakePackedPixelLayout(PixelFormat::kNV12, kW, kH);
    ASSERT_TRUE(nv12_layout.has_value());
    ASSERT_TRUE(ConvertHdrRgbaToPixelBuffer(hdr, kW, kH, *nv12_layout, isp, buf));
    EXPECT_EQ(buf[0], 128u);                          // Y
    EXPECT_EQ(buf[nv12_layout->plane_offsets[1]], 128u);      // U (neutral)
    EXPECT_EQ(buf[nv12_layout->plane_offsets[1] + 1], 128u);  // V (neutral)

    auto yuv_layout = MakePackedPixelLayout(PixelFormat::kYUV420, kW, kH);
    ASSERT_TRUE(yuv_layout.has_value());
    ASSERT_TRUE(ConvertHdrRgbaToPixelBuffer(hdr, kW, kH, *yuv_layout, isp, buf));
    EXPECT_EQ(buf[0], 128u);
    EXPECT_EQ(buf[yuv_layout->plane_offsets[1]], 128u);
    EXPECT_EQ(buf[yuv_layout->plane_offsets[2]], 128u);

    // Deterministic mock payload generator.
    std::vector<uint8_t> mock1, mock2;
    ASSERT_TRUE(GenerateMockCameraPayload(*nv12_layout, 5, 123, mock1));
    ASSERT_TRUE(GenerateMockCameraPayload(*nv12_layout, 5, 123, mock2));
    EXPECT_EQ(mock1, mock2);

    // Config A / B / C total pixel specifications.
    auto cfg_a = GetCameraSuiteSpec(CameraSuitePreset::kConfigA_3Persp4Fish);
    auto cfg_b = GetCameraSuiteSpec(CameraSuitePreset::kConfigB_7Persp0Fish);
    auto cfg_c = GetCameraSuiteSpec(CameraSuitePreset::kConfigC_7Persp4Fish);
    EXPECT_EQ(cfg_a.TotalPixelsPerSample(), 11750400ULL);
    EXPECT_EQ(cfg_b.TotalPixelsPerSample(), 14515200ULL);
    EXPECT_EQ(cfg_c.TotalPixelsPerSample(), 20044800ULL);
    EXPECT_NEAR(cfg_a.MegapixelsPerSecond(20.0), 235.008, 1e-3);
    EXPECT_NEAR(cfg_c.MegapixelsPerSecond(30.0), 601.344, 1e-3);
}

// ============================================================================
// 5. Multi-Sensor Measurement Models (LiDAR, USS, Radar, IMU, GNSS, GT)
// ============================================================================

TEST(LidarSensorTest, InverseSquareAtmosphereMultiEchoAndCrossStepAccumulation) {
    MockMaterialDatabase mats;
    mats.entries[1] = {0.8f, 0.4f, 0.0f, 0.0f, 0.9f, 10.0f};  // Wall: rho(905)=0.8, rho(1550)=0.4
    mats.entries[2] = {0.1f, 0.1f, 0.8f, 0.0f, 0.9f, 5.0f};   // Glass: R=0.1, T=0.8

    LidarConfig cfg;
    cfg.sensor_id = "lidar_roof";
    cfg.wavelength_nm = 905.0f;
    cfg.tx_energy_j = 1.0f;
    cfg.system_constant_k = 1.0f;
    cfg.max_echoes_per_beam = 2;
    cfg.firing_table = {{0, 0.0f, 0.0f, 0.0f}};  // Single forward beam (+x)

    LidarSensor lidar(cfg);
    DynamicSurfaceState env;
    env.fog_extinction_inv_m = 0.0f;

    SensorSampleHeader hdr;
    hdr.sensor_id = "lidar_roof";
    hdr.mode = MeasurementMode::kIdeal;
    hdr.sequence = 1;

    // 1) Inverse-square law: 10 m vs 20 m -> exactly 1/4 energy.
    PlaneRaycastBackend ray10;
    ray10.planes = {{10.0f, {1, 1}, {1, 1}, 1, false}};
    auto scan10 = lidar.CaptureFullScan(Transform3f::Identity(), env, ray10, &mats, hdr);
    ASSERT_EQ(scan10.points.size(), 1u);

    PlaneRaycastBackend ray20;
    ray20.planes = {{20.0f, {1, 1}, {1, 1}, 1, false}};
    auto scan20 = lidar.CaptureFullScan(Transform3f::Identity(), env, ray20, &mats, hdr);
    ASSERT_EQ(scan20.points.size(), 1u);

    EXPECT_NEAR(scan20.points[0].rx_energy / scan10.points[0].rx_energy, 0.25f, 1e-5f);

    // 2) Atmospheric transmittance T = 0.8 => round-trip energy = 0.64x.
    LidarConfig cfg_fog = cfg;
    cfg_fog.fixed_one_way_transmittance = 0.8f;
    LidarSensor lidar_fog(cfg_fog);
    auto scan10_fog = lidar_fog.CaptureFullScan(Transform3f::Identity(), env, ray10, &mats, hdr);
    ASSERT_EQ(scan10_fog.points.size(), 1u);
    EXPECT_NEAR(scan10_fog.points[0].rx_energy / scan10.points[0].rx_energy, 0.64f, 1e-5f);

    // 3) Multi-echo: glass at 5 m (R=0.1, T=0.8) + wall behind at 10 m (R=0.8).
    PlaneRaycastBackend ray_multi;
    ray_multi.planes = {
        {5.0f, {2, 1}, {2, 1}, 2, true},
        {10.0f, {1, 1}, {1, 1}, 1, false},
    };
    auto scan_multi = lidar.CaptureFullScan(Transform3f::Identity(), env, ray_multi, &mats, hdr);
    ASSERT_EQ(scan_multi.points.size(), 2u);
    EXPECT_EQ(scan_multi.points[0].echo_index, 0u);
    EXPECT_NEAR(scan_multi.points[0].range_m, 5.0f, 1e-4f);
    EXPECT_EQ(scan_multi.points[1].echo_index, 1u);
    EXPECT_NEAR(scan_multi.points[1].range_m, 10.0f, 1e-4f);
    // Second echo behind glass must be attenuated by glass T^2 = 0.64.
    EXPECT_NEAR(scan_multi.points[1].rx_energy / scan10.points[0].rx_energy, 0.64f, 1e-5f);

    // 4) Cross-step partial scan accumulation: 3 steps of 120 deg = 360 deg.
    LidarConfig cfg_rot = cfg;
    cfg_rot.firing_table = MakeUniformLidarFiringTable(1, 36, 0.0f, 0.0f, 10.0f);
    LidarSensor lidar_rot(cfg_rot);
    auto s1 = lidar_rot.AccumulatePartialScan(0.0f, 120.0f, Transform3f::Identity(), env, ray10, &mats, hdr);
    EXPECT_FALSE(s1.complete);
    auto s2 = lidar_rot.AccumulatePartialScan(120.0f, 120.0f, Transform3f::Identity(), env, ray10, &mats, hdr);
    EXPECT_FALSE(s2.complete);
    auto s3 = lidar_rot.AccumulatePartialScan(240.0f, 120.0f, Transform3f::Identity(), env, ray10, &mats, hdr);
    EXPECT_TRUE(s3.complete);
    EXPECT_GT(s3.points.size(), 0u);
}

TEST(UssSensorTest, SpeedOfSoundTofBlindZoneRejectionAndCrosstalk) {
    UssConfig cfg;
    cfg.sensor_id = "uss_f";
    cfg.min_range_m = 0.25f;
    cfg.max_range_m = 5.0f;
    cfg.rays_horizontal = 3;
    cfg.rays_vertical = 1;
    cfg.enable_multipath = false;
    UssSensor uss(cfg);

    DynamicSurfaceState env;
    env.temperature_c = 19.3069f;  // c(T) = 331.3 + 0.606 * 19.3069 = 343.0 m/s
    EXPECT_NEAR(SpeedOfSoundMps(env.temperature_c), 343.0f, 0.05f);

    SensorSampleHeader hdr;
    hdr.sensor_id = "uss_f";
    hdr.mode = MeasurementMode::kIdeal;
    hdr.sequence = 1;

    // 1 m wall -> ~5.83 ms ToF, 2 m wall -> ~11.66 ms ToF.
    PlaneRaycastBackend wall_1m;
    wall_1m.planes = {{1.0f, {1, 1}, {1, 1}, 1, false}};
    auto m1 = uss.Measure(Transform3f::Identity(), env, wall_1m, nullptr, hdr);
    ASSERT_TRUE(m1.valid);
    EXPECT_EQ(m1.status, UssStatus::kValid);
    EXPECT_NEAR(m1.tof_s * 1000.0f, 5.8309f, 0.05f);
    EXPECT_NEAR(m1.range_m, 1.0f, 1e-3f);

    PlaneRaycastBackend wall_2m;
    wall_2m.planes = {{2.0f, {1, 1}, {1, 1}, 1, false}};
    auto m2 = uss.Measure(Transform3f::Identity(), env, wall_2m, nullptr, hdr);
    ASSERT_TRUE(m2.valid);
    EXPECT_NEAR(m2.tof_s * 1000.0f, 11.6618f, 0.05f);
    EXPECT_NEAR(m2.range_m, 2.0f, 1e-3f);

    // Ringing blind zone (0.15 m < 0.25 m): MUST reject and NEVER output min_range_m as valid!
    PlaneRaycastBackend wall_blind;
    wall_blind.planes = {{0.15f, {1, 1}, {1, 1}, 1, false}};
    auto mb = uss.Measure(Transform3f::Identity(), env, wall_blind, nullptr, hdr);
    EXPECT_FALSE(mb.valid);
    EXPECT_EQ(mb.status, UssStatus::kBlindZoneRejected);
    EXPECT_FLOAT_EQ(mb.range_m, 0.0f);
    EXPECT_NE(mb.range_m, cfg.min_range_m);

    // Adjacent-probe crosstalk in realistic mode.
    SensorSampleHeader hdr_real = hdr;
    hdr_real.mode = MeasurementMode::kRealistic;
    cfg.tof_noise_stddev_s = 0.0f;
    UssSensor uss_real(cfg);
    UssAdjacentProbe adj;
    adj.probe_id = "uss_fl";
    adj.world_position = {0.0f, 0.6f, 0.0f};  // 0.6 m away -> direct path 0.6 m (< 2.0 m round-trip of 1m wall)
    adj.transmitting = true;
    auto mc = uss_real.Measure(Transform3f::Identity(), env, wall_2m, nullptr, hdr_real, {adj}, 42);
    EXPECT_TRUE(mc.valid);
    EXPECT_TRUE(mc.crosstalk_detected);
    EXPECT_NEAR(mc.range_m, 0.3f, 0.02f);  // Apparent monostatic range = 0.6 m / 2 = 0.3 m.
}

TEST(RadarSensorTest, RadialVelocitySignAzimuthAndOcclusion) {
    MockWorldSnapshot snap;
    ActorSnapshot ego;
    ego.entity = {1, 1};
    ego.is_ego = true;
    ego.pose = Transform3f::Identity();
    ego.velocity = {20.0f, 0.0f, 0.0f};

    ActorSnapshot closing_target;
    closing_target.entity = {2, 1};
    closing_target.pose = {{50.0f, 0.0f, 0.0f}, Quatf::Identity()};
    closing_target.velocity = {10.0f, 0.0f, 0.0f};  // Slower ahead => closing at -10 m/s

    ActorSnapshot receding_target;
    receding_target.entity = {3, 1};
    receding_target.pose = {{40.0f, 10.0f, 0.0f}, Quatf::Identity()};
    receding_target.velocity = {35.0f, 0.0f, 0.0f};  // Faster ahead => receding (> 0)

    snap.actors = {ego, closing_target, receding_target};

    RadarSensor radar(RadarConfig{});
    SensorSampleHeader hdr;
    hdr.sensor_id = "radar_front";
    hdr.mode = MeasurementMode::kIdeal;
    hdr.sequence = 1;

    auto frame = radar.Detect(snap, ego, nullptr, nullptr, hdr);
    ASSERT_EQ(frame.detections.size(), 2u);

    EXPECT_EQ(frame.detections[0].entity, closing_target.entity);
    EXPECT_NEAR(frame.detections[0].range_m, 50.0f, 1e-4f);
    EXPECT_NEAR(frame.detections[0].azimuth_rad, 0.0f, 1e-4f);
    EXPECT_NEAR(frame.detections[0].radial_velocity_mps, -10.0f, 1e-4f);  // Closing is negative!

    EXPECT_EQ(frame.detections[1].entity, receding_target.entity);
    EXPECT_GT(frame.detections[1].azimuth_rad, 0.0f);           // +y left => positive azimuth
    EXPECT_GT(frame.detections[1].radial_velocity_mps, 0.0f);   // Receding is positive!
}

TEST(ImuSensorTest, GravityDirectionAndLeverArmKinematics) {
    ImuConfig cfg;
    cfg.sensor_id = "imu";
    cfg.mount_t_vehicle_sensor = {{2.0f, 0.0f, 0.0f}, Quatf::Identity()};  // 2 m forward lever arm
    ImuSensor imu(cfg);

    SensorSampleHeader hdr;
    hdr.sensor_id = "imu";
    hdr.mode = MeasurementMode::kIdeal;
    hdr.sequence = 1;

    // 1) Stationary on flat ground -> specific force = (0, 0, +9.80665).
    ImuKinematicsInput stat;
    auto m_stat = imu.Measure(stat, hdr);
    EXPECT_NEAR(m_stat.specific_force_sensor.x, 0.0f, 1e-5f);
    EXPECT_NEAR(m_stat.specific_force_sensor.y, 0.0f, 1e-5f);
    EXPECT_NEAR(m_stat.specific_force_sensor.z, 9.80665f, 1e-5f);

    // 2) Yaw rotation omega=(0,0,2) rad/s + alpha=(0,0,3) rad/s^2 with lever arm r=(2,0,0):
    //    alpha x r = (0, 6, 0), omega x (omega x r) = (-8, 0, 0)
    ImuKinematicsInput rot;
    rot.vehicle_angular_vel_world = {0.0f, 0.0f, 2.0f};
    rot.vehicle_angular_accel_world = {0.0f, 0.0f, 3.0f};
    auto m_rot = imu.Measure(rot, hdr);
    EXPECT_NEAR(m_rot.specific_force_sensor.x, -8.0f, 1e-4f);
    EXPECT_NEAR(m_rot.specific_force_sensor.y, 6.0f, 1e-4f);
    EXPECT_NEAR(m_rot.specific_force_sensor.z, 9.80665f, 1e-4f);
    EXPECT_NEAR(m_rot.angular_velocity_sensor.z, 2.0f, 1e-5f);
}

TEST(GnssSensorTest, DoubleWgs84RoundTripLeverArmVelocityAndLockLoss) {
    GnssConfig cfg;
    cfg.sensor_id = "gnss";
    cfg.antenna_lever_arm_vehicle = {1.0f, 0.0f, 1.5f};
    cfg.measurement_delay = RationalTime::FromMilliseconds(20);
    GnssSensor gnss(cfg);

    GnssInputState state;
    state.origin.has_georef = true;
    state.origin.wgs84 = {121.4737, 31.2304, 15.0};
    state.vehicle_enu_pos_m = {500.0, 300.0, 2.0};
    state.vehicle_orientation_world = Quatf::Identity();
    state.vehicle_velocity_world = {10.0f, 0.0f, 0.0f};
    state.vehicle_angular_vel_world = {0.0f, 0.0f, 0.5f};  // omega x r = (0, 0.5, 0)

    SensorSampleHeader hdr;
    hdr.sensor_id = "gnss";
    hdr.mode = MeasurementMode::kIdeal;
    hdr.sequence = 1;
    hdr.sample_time_end = RationalTime(1, 1);

    auto m_ideal = gnss.Measure(state, hdr);
    ASSERT_TRUE(m_ideal.valid);
    EXPECT_EQ(m_ideal.fix_status, GnssFixStatus::kFix3D);
    EXPECT_NEAR(m_ideal.antenna_velocity_enu_mps.x, 10.0f, 1e-5f);
    EXPECT_NEAR(m_ideal.antenna_velocity_enu_mps.y, 0.5f, 1e-5f);

    // Double-precision WGS84 round-trip back to ENU matches antenna ENU within < 1e-4 m.
    auto enu_back = Wgs84ToEnu(m_ideal.wgs84, state.origin);
    ASSERT_TRUE(enu_back.has_value());
    EXPECT_NEAR(enu_back->x, 501.0, 1e-4);
    EXPECT_NEAR(enu_back->y, 300.0, 1e-4);
    EXPECT_NEAR(enu_back->z, 3.5, 1e-4);

    // Tunnel lock loss in realistic mode.
    SensorSampleHeader hdr_real = hdr;
    hdr_real.mode = MeasurementMode::kRealistic;
    state.in_tunnel = true;
    auto m_tunnel = gnss.Measure(state, hdr_real, 7);
    EXPECT_FALSE(m_tunnel.valid);
    EXPECT_EQ(m_tunnel.fix_status, GnssFixStatus::kTunnelLockLoss);

    // Fault-injected lock loss outside tunnel.
    state.in_tunnel = false;
    FaultInjectionController faults;
    FaultSpec lock_f;
    lock_f.sensor_id = "gnss";
    lock_f.stage = FaultStage::kMeasurement;
    lock_f.type = FaultType::kLockLoss;
    lock_f.t_start = RationalTime(0, 1);
    lock_f.t_end = RationalTime(2, 1);
    faults.AddFault(lock_f);

    auto m_fault = gnss.Measure(state, hdr_real, 7, &faults);
    EXPECT_FALSE(m_fault.valid);
    EXPECT_EQ(m_fault.fix_status, GnssFixStatus::kFaultLockLoss);
    EXPECT_EQ(faults.Counters().injected_lock_loss, 1u);
}

TEST(GroundTruthTest, BoxesAndDiscreteIsolatedLabels) {
    MockWorldSnapshot snap;
    ActorSnapshot ego;
    ego.entity = {1, 1};
    ego.name = "ego";
    ego.is_ego = true;
    ego.semantic_class_id = 10;
    ego.pose = {{0.0f, 0.0f, 0.0f}, Quatf::Identity()};
    ego.half_extents = {2.0f, 1.0f, 0.75f};

    ActorSnapshot npc;
    npc.entity = {2, 1};
    npc.name = "npc_1";
    npc.semantic_class_id = 20;
    npc.pose = {{10.0f, 0.0f, 0.0f}, Quatf::Identity()};
    npc.velocity = {5.0f, 0.0f, 0.0f};
    snap.actors = {ego, npc};

    StreamRegistry reg(1);
    uint32_t gt_stream = GroundTruthExtractor::RegisterGroundTruthStream(
        reg, "world", StreamOutputKind::kGroundTruth, "bbox3d");
    ASSERT_NE(gt_stream, 0u);
    EXPECT_FALSE(reg.Subscribe(gt_stream, "unprivileged_algo", false).has_value());
    EXPECT_TRUE(reg.Subscribe(gt_stream, "privileged_eval", true).has_value());

    GroundTruthExtractor extractor;
    SensorSampleHeader hdr;
    hdr.stream_id = gt_stream;
    hdr.sensor_id = "world";
    auto frame = extractor.Extract(snap, hdr, /*include_ego=*/false);
    EXPECT_TRUE(frame.isolated_from_noisy_streams);
    ASSERT_EQ(frame.boxes.size(), 1u);
    EXPECT_EQ(frame.boxes[0].entity, npc.entity);
    EXPECT_NEAR(frame.boxes[0].velocity_world.x, 5.0f, 1e-5f);
    auto corners = frame.boxes[0].CornersWorld();
    EXPECT_EQ(corners.size(), 8u);

    // Discrete depth / semantic / instance labels via raycast.
    PinholeCameraModel cam({4, 4, 4.0f, 4.0f, 1.5f, 1.5f, 0.0f});
    PlaneRaycastBackend plane;
    plane.planes = {{10.0f, {2, 1}, {1, 1}, 20u, false}};
    Transform3f t_w_c = MakeForwardCameraExtrinsics({0.0f, 0.0f, 0.0f});
    auto labels = extractor.RenderLabels(cam, 4, 4, t_w_c, plane);
    EXPECT_EQ(labels.ray_depth_m.size(), 16u);
    EXPECT_GT(labels.ray_depth_m[5], 9.9f);
    EXPECT_EQ(labels.semantic_ids[5], 20u);
    EXPECT_EQ(labels.instance_ids[5], 2u);
}

TEST(LidarSensorTest, WavelengthSaturationThresholdAndBeamDropFault) {
    MockMaterialDatabase mats;
    mats.entries[1] = {0.8f, 0.2f, 0.0f, 0.0f, 0.9f, 10.0f};  // 905 nm=0.8 vs 1550 nm=0.2
    mats.entries[3] = {0.0f, 0.0f, 0.0f, 0.0f, 0.9f, 10.0f};  // Zero reflectance

    LidarConfig cfg905;
    cfg905.sensor_id = "lidar_test";
    cfg905.wavelength_nm = 905.0f;
    cfg905.tx_energy_j = 100.0f;
    cfg905.saturation_energy = 5.0f;
    cfg905.detection_threshold = 0.01f;
    cfg905.firing_table = {{0, 0.0f, 0.0f, 0.0f}};

    LidarConfig cfg1550 = cfg905;
    cfg1550.wavelength_nm = 1550.0f;
    cfg1550.tx_energy_j = 1.0f;

    PlaneRaycastBackend target;
    target.planes = {{10.0f, {1, 1}, {1, 1}, 1, false}};
    DynamicSurfaceState env;
    SensorSampleHeader hdr;
    hdr.sensor_id = "lidar_test";
    hdr.mode = MeasurementMode::kIdeal;
    hdr.sequence = 1;
    hdr.sample_time_end = RationalTime(1, 1);

    // High energy at 2m triggers saturation.
    PlaneRaycastBackend close_target;
    close_target.planes = {{2.0f, {1, 1}, {1, 1}, 1, false}};
    LidarSensor lidar_sat(cfg905);
    auto sat_scan = lidar_sat.CaptureFullScan(Transform3f::Identity(), env, close_target, &mats, hdr);
    ASSERT_EQ(sat_scan.points.size(), 1u);
    EXPECT_TRUE(sat_scan.points[0].saturated);
    EXPECT_FLOAT_EQ(sat_scan.points[0].intensity, 5.0f);

    // Wavelength dependence: 905 nm vs 1550 nm (0.8 vs 0.2 => 4x ratio at same E_tx).
    cfg905.tx_energy_j = 1.0f;
    cfg905.detection_threshold = 1e-6f;
    cfg1550.detection_threshold = 1e-6f;
    LidarSensor l905(cfg905), l1550(cfg1550);
    auto s905 = l905.CaptureFullScan(Transform3f::Identity(), env, target, &mats, hdr);
    auto s1550 = l1550.CaptureFullScan(Transform3f::Identity(), env, target, &mats, hdr);
    ASSERT_EQ(s905.points.size(), 1u);
    ASSERT_EQ(s1550.points.size(), 1u);
    EXPECT_NEAR(s905.points[0].rx_energy / s1550.points[0].rx_energy, 4.0f, 1e-5f);

    // Zero reflectance recorded as kZeroReflectance.
    PlaneRaycastBackend black_target;
    black_target.planes = {{10.0f, {3, 1}, {3, 1}, 1, false}};
    auto s_black = l905.CaptureFullScan(Transform3f::Identity(), env, black_target, &mats, hdr);
    EXPECT_TRUE(s_black.points.empty());
    ASSERT_EQ(s_black.invalid_beams.size(), 1u);
    EXPECT_EQ(s_black.invalid_beams[0].reason, LidarInvalidReason::kZeroReflectance);

    // Beam drop fault injection in realistic mode.
    FaultInjectionController faults;
    FaultSpec drop_f;
    drop_f.sensor_id = "lidar_test";
    drop_f.stage = FaultStage::kMeasurement;
    drop_f.type = FaultType::kBeamDrop;
    drop_f.t_start = RationalTime(0, 1);
    drop_f.t_end = RationalTime(2, 1);
    drop_f.drop_probability = 1.0f;
    faults.AddFault(drop_f);

    hdr.mode = MeasurementMode::kRealistic;
    auto s_drop = l905.CaptureFullScan(Transform3f::Identity(), env, target, &mats, hdr, 99, &faults);
    EXPECT_TRUE(s_drop.points.empty());
    ASSERT_EQ(s_drop.invalid_beams.size(), 1u);
    EXPECT_EQ(s_drop.invalid_beams[0].reason, LidarInvalidReason::kFaultBeamDrop);
    EXPECT_EQ(faults.Counters().injected_beam_drop, 1u);
    EXPECT_EQ(faults.Counters().real_frame_drops, 0u);
}

TEST(RadarSensorTest, RaycastOcclusionFiltersHiddenTarget) {
    MockWorldSnapshot snap;
    ActorSnapshot ego;
    ego.entity = {1, 1};
    ego.is_ego = true;
    ego.pose = Transform3f::Identity();

    ActorSnapshot hidden;
    hidden.entity = {2, 1};
    hidden.pose = {{60.0f, 0.0f, 0.0f}, Quatf::Identity()};
    hidden.half_extents = {2.0f, 1.0f, 0.75f};
    snap.actors = {ego, hidden};

    // Wall at x = 20 m occludes target at x = 60 m.
    PlaneRaycastBackend blocker;
    blocker.planes = {{20.0f, {99, 1}, {1, 1}, 1, false}};

    RadarSensor radar(RadarConfig{});
    SensorSampleHeader hdr;
    hdr.sensor_id = "radar_front";
    hdr.mode = MeasurementMode::kIdeal;
    hdr.sequence = 1;

    auto frame = radar.Detect(snap, ego, &blocker, nullptr, hdr);
    EXPECT_TRUE(frame.detections.empty());
}

TEST(PixelFormatTest, PrimaryColorsAndAllFourCameraModelsRayLut) {
    // Primary red pixel conversion checks channel ordering in RGB24 and BT.601 vs BT.709 NV12.
    constexpr uint32_t kW = 2, kH = 2;
    std::vector<Vec4f> red_hdr(kW * kH, {1.0f, 0.0f, 0.0f, 0.0f});
    IspParams isp;
    isp.enable_tonemap = false;
    isp.enable_gamma = false;

    auto rgb_layout = MakePackedPixelLayout(PixelFormat::kRGB24, kW, kH);
    ASSERT_TRUE(rgb_layout.has_value());
    std::vector<uint8_t> rgb_buf;
    ASSERT_TRUE(ConvertHdrRgbaToPixelBuffer(red_hdr, kW, kH, *rgb_layout, isp, rgb_buf));
    EXPECT_EQ(rgb_buf[0], 255u);
    EXPECT_EQ(rgb_buf[1], 0u);
    EXPECT_EQ(rgb_buf[2], 0u);

    auto nv12_layout = MakePackedPixelLayout(PixelFormat::kNV12, kW, kH);
    ASSERT_TRUE(nv12_layout.has_value());
    std::vector<uint8_t> buf709, buf601;
    isp.color_matrix = ColorMatrix::kBT709;
    ASSERT_TRUE(ConvertHdrRgbaToPixelBuffer(red_hdr, kW, kH, *nv12_layout, isp, buf709));
    isp.color_matrix = ColorMatrix::kBT601;
    ASSERT_TRUE(ConvertHdrRgbaToPixelBuffer(red_hdr, kW, kH, *nv12_layout, isp, buf601));
    EXPECT_NEAR(static_cast<double>(buf709[0]), 54.0, 1.0);   // BT.709 red Y
    EXPECT_NEAR(static_cast<double>(buf601[0]), 76.0, 1.0);   // BT.601 red Y

    // Ray LUT validation for Brown-Conrady and Kannala-Brandt.
    RayLutCache cache;
    BrownConradyParams bc;
    bc.intrinsics = {64, 48, 40.0f, 40.0f, 31.5f, 23.5f, 0.0f};
    bc.k1 = -0.12f;
    bc.k2 = 0.02f;
    bc.p1 = 0.001f;
    BrownConradyCameraModel bc_cam(bc);
    auto bc_lut = cache.GetOrBuild(RayLutKey::FromBrownConrady(bc_cam), bc_cam);
    auto bc_stats = ValidateRayLut(*bc_lut, bc_cam, 1);
    EXPECT_LT(bc_stats.max_angular_error_rad, 1e-5);
    EXPECT_LT(bc_stats.max_reprojection_error_px, 1e-3);

    KannalaBrandtParams kb;
    kb.intrinsics = {64, 48, 16.0f, 16.0f, 31.5f, 23.5f, 26.0f};
    kb.k1 = -0.01f;
    kb.k2 = 0.002f;
    KannalaBrandtCameraModel kb_cam(kb);
    auto kb_lut = cache.GetOrBuild(RayLutKey::FromKannalaBrandt(kb_cam), kb_cam);
    auto kb_stats = ValidateRayLut(*kb_lut, kb_cam, 1);
    EXPECT_LT(kb_stats.max_angular_error_rad, 1e-5);
    EXPECT_LT(kb_stats.max_reprojection_error_px, 1e-3);
}

TEST(GnssSensorTest, MissingGeorefAndDelayFault) {
    GnssConfig cfg;
    cfg.sensor_id = "gnss";
    cfg.measurement_delay = RationalTime::FromMilliseconds(20);
    cfg.pos_noise_horizontal_m = 0.0f;
    cfg.pos_noise_vertical_m = 0.0f;
    cfg.vel_noise_mps = 0.0f;
    GnssSensor gnss(cfg);

    GnssInputState st;
    st.origin.has_georef = false;
    SensorSampleHeader hdr;
    hdr.sensor_id = "gnss";
    hdr.mode = MeasurementMode::kIdeal;
    hdr.sample_time_end = RationalTime(1, 1);

    auto m_no_geo = gnss.Measure(st, hdr);
    EXPECT_FALSE(m_no_geo.valid);
    EXPECT_EQ(m_no_geo.fix_status, GnssFixStatus::kNoGeoref);

    // Delay fault adds on top of receiver measurement_delay while preserving original sample_time.
    st.origin.has_georef = true;
    st.origin.wgs84 = {121.0, 31.0, 10.0};
    FaultInjectionController faults;
    FaultSpec df;
    df.sensor_id = "gnss";
    df.stage = FaultStage::kOutput;
    df.type = FaultType::kDelay;
    df.t_start = RationalTime(0, 1);
    df.t_end = RationalTime(2, 1);
    df.delay_duration = RationalTime::FromMilliseconds(150);
    faults.AddFault(df);

    hdr.mode = MeasurementMode::kRealistic;
    auto m_del = gnss.Measure(st, hdr, 5, &faults);
    ASSERT_TRUE(m_del.valid);
    EXPECT_EQ(m_del.header.sample_time_end, RationalTime(1, 1));
    EXPECT_EQ(m_del.delivery_time, RationalTime(1, 1) + RationalTime::FromMilliseconds(170));
    EXPECT_EQ(faults.Counters().injected_delay, 1u);
}

TEST(LidarSensorTest, ObliqueIncidenceNoDoubleAngularFalloffAndRotationHzScanPeriod) {
    // Material database that simulates angular_falloff_vs_rad(theta) + directional retro lobe.
    class AngularMockMatDb final : public IMaterialDatabase {
    public:
        mutable std::vector<float> queried_angles_rad;
        float retro_gain = 0.0f;

        MaterialEvalResult Evaluate(MaterialHandle /*handle*/,
                                    const DynamicSurfaceState& /*surface_state*/,
                                    const MaterialQuery& query) const override {
            MaterialEvalResult r;
            r.valid = true;
            if (query.domain == MaterialDomain::kLidar) {
                queried_angles_rad.push_back(query.incidence_angle_rad);
                // Non-trivial angular curve (like MaterialDatabase::angular_falloff_vs_rad):
                float ang_mult = std::cos(query.incidence_angle_rad);
                r.reflectance = 0.5f * ang_mult;
                r.transmittance = 0.0f;
                r.absorptance = 1.0f - r.reflectance;
                if (retro_gain > 0.0f) {
                    float th = query.incidence_angle_rad;
                    r.retro_reflection = retro_gain * std::exp(-(th * th) / (2.0f * 0.30f * 0.30f));
                }
            }
            return r;
        }
    };

    class TiltedSurfaceRaycast final : public IRaycastBackend {
    public:
        Vec3f normal{-1.0f, 0.0f, 0.0f};
        float dist = 10.0f;

        RayHit TraceRay(const RayQuery& q) const override {
            RayHit h;
            h.hit = true;
            h.entity = {10, 1};
            h.material = {2, 1};
            h.distance = dist;
            h.position = q.origin + q.direction * dist;
            h.normal = normal.Normalized();
            return h;
        }
    };

    AngularMockMatDb mats;
    LidarConfig cfg;
    cfg.sensor_id = "lidar_oblique";
    cfg.tx_energy_j = 1.0f;
    cfg.system_constant_k = 1.0f;
    cfg.detection_threshold = 1e-6f;
    cfg.firing_table = {{0, 0.0f, 0.0f, 0.0f}};
    LidarSensor lidar(cfg);

    SensorSampleHeader hdr;
    hdr.sensor_id = "lidar_oblique";
    hdr.mode = MeasurementMode::kIdeal;
    hdr.sequence = 1;

    TiltedSurfaceRaycast normal_hit;
    normal_hit.normal = {-1.0f, 0.0f, 0.0f};  // theta = 0 deg, cos(theta) = 1.0
    auto scan_0 = lidar.CaptureFullScan(Transform3f::Identity(), DynamicSurfaceState{},
                                        normal_hit, &mats, hdr);
    ASSERT_EQ(scan_0.points.size(), 1u);

    TiltedSurfaceRaycast oblique_hit;
    // 60 deg incidence: normal = (-0.5, sqrt(3)/2, 0) => cos(theta) = 0.5
    oblique_hit.normal = {-0.5f, std::sqrt(3.0f) * 0.5f, 0.0f};
    auto scan_60 = lidar.CaptureFullScan(Transform3f::Identity(), DynamicSurfaceState{},
                                         oblique_hit, &mats, hdr);
    ASSERT_EQ(scan_60.points.size(), 1u);

    // Exact Lambertian cos(60 deg) = 0.5 without double-counting angular_falloff_vs_rad!
    EXPECT_NEAR(scan_60.points[0].rx_energy / scan_0.points[0].rx_energy, 0.5f, 1e-4f);

    // With retro-reflective material (retro_gain = 6.0): diffuse reflectance still must NOT
    // double-count angular_falloff_vs_rad while directional retro-reflection rolls off by
    // exp(-theta^2 / (2 * 0.30^2)).
    mats.retro_gain = 6.0f;
    auto scan_retro_0 = lidar.CaptureFullScan(Transform3f::Identity(), DynamicSurfaceState{},
                                              normal_hit, &mats, hdr);
    auto scan_retro_60 = lidar.CaptureFullScan(Transform3f::Identity(), DynamicSurfaceState{},
                                               oblique_hit, &mats, hdr);
    ASSERT_EQ(scan_retro_0.points.size(), 1u);
    ASSERT_EQ(scan_retro_60.points.size(), 1u);
    const float theta_60 = kPiF / 3.0f;
    const float expected_retro_60 = 6.0f * std::exp(-(theta_60 * theta_60) / (2.0f * 0.30f * 0.30f));
    const float expected_e0 =
        ComputeLidarDiffuseEchoEnergy(1.0f, 1.0f, 0.5f + 6.0f, 1.0f, 1.0f, 10.0f);
    const float expected_e60 =
        ComputeLidarDiffuseEchoEnergy(1.0f, 1.0f, 0.5f + expected_retro_60, 0.5f, 1.0f, 10.0f);
    EXPECT_NEAR(scan_retro_0.points[0].rx_energy, expected_e0, 1e-6f);
    EXPECT_NEAR(scan_retro_60.points[0].rx_energy, expected_e60, 1e-6f);

    // Also verify scan period resolution respects rotation_hz when scan_period_s is default (0.1 s),
    // and rejects non-finite (+Inf / NaN) values cleanly.
    LidarConfig cfg20;
    cfg20.rotation_hz = 20.0f;
    EXPECT_NEAR(ResolveLidarScanPeriodSeconds(cfg20), 0.05f, 1e-6f);
    cfg20.scan_period_s = 0.04f;  // Explicitly customized overrides 1/rotation_hz
    EXPECT_NEAR(ResolveLidarScanPeriodSeconds(cfg20), 0.04f, 1e-6f);

    LidarConfig cfg_inf;
    cfg_inf.rotation_hz = std::numeric_limits<float>::infinity();
    cfg_inf.scan_period_s = std::numeric_limits<float>::infinity();
    EXPECT_NEAR(ResolveLidarScanPeriodSeconds(cfg_inf), 0.1f, 1e-6f);
}

TEST(RadarSensorTest, OrientedSurfaceIncidenceAngleNotAzimuth) {
    class RecordingRadarMatDb final : public IMaterialDatabase {
    public:
        mutable float last_incidence_rad = -1.0f;
        MaterialEvalResult Evaluate(MaterialHandle /*handle*/,
                                    const DynamicSurfaceState& /*surface_state*/,
                                    const MaterialQuery& query) const override {
            MaterialEvalResult r;
            r.valid = true;
            if (query.domain == MaterialDomain::kRadar) {
                last_incidence_rad = query.incidence_angle_rad;
                r.radar_rcs_dbm2 = 10.0f;
            }
            return r;
        }
    };

    class TargetHitNormalRaycast final : public IRaycastBackend {
    public:
        EntityId entity{2, 1};
        Vec3f hit_normal{-1.0f, 0.0f, 0.0f};
        float hit_dist = 48.0f;

        RayHit TraceRay(const RayQuery& q) const override {
            RayHit h;
            h.hit = true;
            h.entity = entity;
            h.distance = hit_dist;
            h.position = q.origin + q.direction * hit_dist;
            h.normal = hit_normal.Normalized();
            return h;
        }
    };

    MockWorldSnapshot snap;
    ActorSnapshot ego;
    ego.entity = {1, 1};
    ego.is_ego = true;
    ego.pose = Transform3f::Identity();

    RadarSensor radar(RadarConfig{});
    RecordingRadarMatDb mats;
    SensorSampleHeader hdr;
    hdr.sensor_id = "radar_front";
    hdr.mode = MeasurementMode::kIdeal;
    hdr.sequence = 1;

    // Case A: Target directly ahead (azimuth == 0) rotated by 45 deg yaw => incidence == pi/4, NOT 0!
    ActorSnapshot rotated_ahead;
    rotated_ahead.entity = {2, 1};
    rotated_ahead.material = {3, 1};
    rotated_ahead.half_extents = {1.0f, 1.0f, 1.0f};
    rotated_ahead.pose = {{50.0f, 0.0f, 0.0f}, Quatf::FromEulerZYX(0.0f, 0.0f, kPiF * 0.25f)};
    snap.actors = {ego, rotated_ahead};

    auto frame_a = radar.Detect(snap, ego, nullptr, &mats, hdr);
    ASSERT_EQ(frame_a.detections.size(), 1u);
    EXPECT_NEAR(frame_a.detections[0].azimuth_rad, 0.0f, 1e-4f);
    EXPECT_NEAR(mats.last_incidence_rad, kPiF * 0.25f, 1e-3f);

    // Case B: Target off-axis at (40, 10, 0) (azimuth ~ 0.245 rad) yawed to align with radar ray
    // => rear face perpendicular to incoming ray => incidence == 0 rad, NOT |azimuth|!
    const float az_off = std::atan2(10.0f, 40.0f);
    ActorSnapshot aligned_off_axis;
    aligned_off_axis.entity = {3, 1};
    aligned_off_axis.material = {3, 1};
    aligned_off_axis.half_extents = {2.0f, 1.0f, 0.75f};
    aligned_off_axis.pose = {{40.0f, 10.0f, 0.0f}, Quatf::FromEulerZYX(0.0f, 0.0f, az_off)};
    snap.actors = {ego, aligned_off_axis};

    auto frame_b = radar.Detect(snap, ego, nullptr, &mats, hdr);
    ASSERT_EQ(frame_b.detections.size(), 1u);
    EXPECT_NEAR(frame_b.detections[0].azimuth_rad, az_off, 1e-4f);
    EXPECT_NEAR(mats.last_incidence_rad, 0.0f, 1e-3f);

    // Case C: Raycast hit normal takes precedence (30 deg tilted face at azimuth == 0).
    TargetHitNormalRaycast ray_hit;
    ray_hit.entity = {2, 1};
    ray_hit.hit_normal = {-std::cos(kPiF / 6.0f), std::sin(kPiF / 6.0f), 0.0f};
    snap.actors = {ego, rotated_ahead};

    auto frame_c = radar.Detect(snap, ego, &ray_hit, &mats, hdr);
    ASSERT_EQ(frame_c.detections.size(), 1u);
    EXPECT_NEAR(mats.last_incidence_rad, kPiF / 6.0f, 1e-3f);
}

TEST(UssSensorTest, MultipathRejectsOccludedReturnPathThroughWall) {
    struct AxisQuad {
        int axis = 0;  // 0 = X-plane, 1 = Y-plane
        float coord = 0.0f;
        float u_min = 0.0f, u_max = 0.0f;  // Other horizontal axis bounds
        float z_min = 0.0f, z_max = 0.0f;
        Vec3f normal{};
        EntityId entity{};
    };

    class BoundedQuadRaycast final : public IRaycastBackend {
    public:
        std::vector<AxisQuad> quads;

        RayHit TraceRay(const RayQuery& q) const override {
            RayHit best;
            float best_t = q.t_max + 1.0f;
            for (const auto& quad : quads) {
                float denom = (quad.axis == 0) ? q.direction.x : q.direction.y;
                if (std::abs(denom) < 1e-6f) continue;
                float orig_c = (quad.axis == 0) ? q.origin.x : q.origin.y;
                float t = (quad.coord - orig_c) / denom;
                if (t < q.t_min || t > q.t_max || t >= best_t) continue;
                Vec3f p = q.origin + q.direction * t;
                float u = (quad.axis == 0) ? p.y : p.x;
                if (u < quad.u_min || u > quad.u_max || p.z < quad.z_min || p.z > quad.z_max) {
                    continue;
                }
                best_t = t;
                best.hit = true;
                best.entity = quad.entity;
                best.distance = t;
                best.position = p;
                // Flip normal to face incoming ray for double-sided baffle/wall tests.
                best.normal = (quad.normal.Dot(q.direction) <= 0.0f) ? quad.normal : (quad.normal * -1.0f);
            }
            return best;
        }
    };

    UssConfig cfg;
    cfg.sensor_id = "uss_mp_los";
    cfg.min_range_m = 0.25f;
    cfg.max_range_m = 5.0f;
    cfg.horizontal_fov_rad = 60.0f * kPiF / 180.0f;
    cfg.vertical_fov_rad = 10.0f * kPiF / 180.0f;
    cfg.rays_horizontal = 3;  // -30 deg, 0 deg, +30 deg
    cfg.rays_vertical = 1;
    cfg.enable_multipath = true;
    UssSensor uss(cfg);

    Transform3f pose = Transform3f::Identity();
    pose.translation = {0.0f, 0.0f, 0.5f};

    DynamicSurfaceState env;
    env.temperature_c = 19.3069f;
    SensorSampleHeader hdr;
    hdr.sensor_id = "uss_mp_los";
    hdr.mode = MeasurementMode::kIdeal;
    hdr.sequence = 1;

    // Corner reflector: Wall 1 along y = -1.0 (x in [0.5, 2.5]), Wall 2 along x = 2.0 (y in [-1.5, -0.4]).
    // Ray at az = -30 deg hits Wall 1 at (1.732, -1.0), bounces to Wall 2 at (2.0, -0.845),
    // and has clear LOS return path back to (0, 0, 0.5).
    BoundedQuadRaycast clear_scene;
    clear_scene.quads = {
        {1, -1.0f, 0.5f, 2.5f, 0.0f, 1.5f, {0.0f, 1.0f, 0.0f}, {10, 1}},
        {0, 2.0f, -1.5f, -0.4f, 0.0f, 1.5f, {-1.0f, 0.0f, 0.0f}, {11, 1}},
    };

    auto m_clear = uss.Measure(pose, env, clear_scene, nullptr, hdr);
    bool saw_mp_clear = false;
    for (const auto& cand : m_clear.candidates) {
        if (cand.is_multipath) saw_mp_clear = true;
    }
    EXPECT_TRUE(saw_mp_clear) << "Expected valid 2-bounce corner-reflector multipath echo with clear return LOS";

    // Now insert an opaque partition baffle at x = 1.5, y in [-0.75, -0.45]:
    // Outgoing ray passes x=1.5 at y=-0.866 (unblocked), bounce-2 is x>=1.732 (unblocked),
    // but return-path LOS from (2.0, -0.845) to (0, 0) passes x=1.5 at y=-0.634 (BLOCKED!).
    BoundedQuadRaycast blocked_scene = clear_scene;
    blocked_scene.quads.push_back(
        {0, 1.5f, -0.75f, -0.45f, 0.0f, 1.5f, {-1.0f, 0.0f, 0.0f}, {12, 1}});

    auto m_blocked = uss.Measure(pose, env, blocked_scene, nullptr, hdr);
    bool saw_mp_blocked = false;
    for (const auto& cand : m_blocked.candidates) {
        if (cand.is_multipath) saw_mp_blocked = true;
    }
    EXPECT_FALSE(saw_mp_blocked)
        << "2-bounce USS multipath echo MUST be rejected when return-path LOS is blocked by a wall";
}

