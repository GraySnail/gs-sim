#include <gtest/gtest.h>
#include <cmath>

#include "engine/core/diagnostics/metrics.hpp"
#include "engine/core/math/geo_coord.hpp"
#include "engine/core/math/math_types.hpp"
#include "engine/core/platform/linux_platform.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"

using namespace gs;

TEST(CoreTimeTest, Exact30HzZeroDriftOneHour) {
    // 1 hour at 30 Hz = 108,000 frames => exactly 3,600,000,000,000 ns.
    int64_t t0 = 1000000000LL;
    int64_t t1 = RationalTime::ReleaseAtNs(t0, 30, 1, 0, 1);
    int64_t t2 = RationalTime::ReleaseAtNs(t0, 30, 1, 0, 2);
    int64_t t3 = RationalTime::ReleaseAtNs(t0, 30, 1, 0, 3);
    EXPECT_EQ(t1 - t0, 33333333LL);
    EXPECT_EQ(t2 - t1, 33333333LL);
    EXPECT_EQ(t3 - t2, 33333334LL);
    EXPECT_EQ(t3 - t0, 100000000LL);

    int64_t t_1h = RationalTime::ReleaseAtNs(t0, 30, 1, 0, 108000ULL);
    EXPECT_EQ(t_1h - t0, 3600LL * 1000000000LL);

    // 29.97 FPS exact rational 30000/1001 Hz
    RationalTime r = RationalTime::ReleaseAt(RationalTime(0, 1), 30000, 1001, 30000);
    EXPECT_EQ(r, RationalTime(1001, 1));
}

TEST(CoreCoordTest, GeoWgs84EnuRoundTripAndChunkedPrecision) {
    EnuOrigin origin;
    origin.has_georef = true;
    origin.wgs84 = {121.4737, 31.2304, 15.0};
    origin.projection = "wgs84";

    // Round-trip origin
    auto enu0 = Wgs84ToEnu(origin.wgs84, origin);
    ASSERT_TRUE(enu0.has_value());
    EXPECT_NEAR(enu0->x, 0.0, 1e-6);
    EXPECT_NEAR(enu0->y, 0.0, 1e-6);
    EXPECT_NEAR(enu0->z, 0.0, 1e-6);

    // Move East 500m, North 300m, Up 10m and invert
    Vec3d target_enu{500.0, 300.0, 10.0};
    auto wgs = EnuToWgs84(target_enu, origin);
    ASSERT_TRUE(wgs.has_value());
    auto enu_back = Wgs84ToEnu(*wgs, origin);
    ASSERT_TRUE(enu_back.has_value());
    EXPECT_NEAR(enu_back->x, 500.0, 1e-4);
    EXPECT_NEAR(enu_back->y, 300.0, 1e-4);
    EXPECT_NEAR(enu_back->z, 10.0, 1e-4);

    // Missing georef returns nullopt with error
    EnuOrigin local_origin;
    std::string err;
    EXPECT_FALSE(Wgs84ToEnu(origin.wgs84, local_origin, &err).has_value());
    EXPECT_FALSE(err.empty());

    // Negative coordinate chunking & large distance relative accuracy
    auto a = ChunkedEnuPos::FromEnuDouble({-1.25, -256.5, 2.0});
    EXPECT_EQ(a.tile_x, -1);
    EXPECT_NEAR(a.local.x, 254.75f, 1e-4f);
    EXPECT_EQ(a.tile_y, -2);
    EXPECT_NEAR(a.local.y, 255.5f, 1e-4f);

    auto far_a = ChunkedEnuPos::FromEnuDouble({1000000.125, -500000.25, 1.0});
    auto far_b = ChunkedEnuPos::FromEnuDouble({1000000.625, -499999.75, 1.5});
    Vec3f delta = far_b.RelativeTo(far_a);
    EXPECT_NEAR(delta.x, 0.5f, 1e-5f);
    EXPECT_NEAR(delta.y, 0.5f, 1e-5f);
    EXPECT_NEAR(delta.z, 0.5f, 1e-5f);
}

TEST(CoreCoordTest, EulerYawAndCameraExtrinsics) {
    // Yaw = 90 deg rotates East (+x) to North (+y).
    Quatf q90 = Quatf::FromEulerZYX(0.0f, 0.0f, kPiF * 0.5f);
    Vec3f v = q90.Rotate({1.0f, 0.0f, 0.0f});
    EXPECT_NEAR(v.x, 0.0f, 1e-5f);
    EXPECT_NEAR(v.y, 1.0f, 1e-5f);
    EXPECT_NEAR(v.z, 0.0f, 1e-5f);

    // Forward camera extrinsics: a point 10m ahead of vehicle maps to (0, 0, 10) in camera optical frame.
    Transform3f t_v_c = MakeForwardCameraExtrinsics({1.5f, 0.0f, 1.2f});
    Transform3f t_c_v = t_v_c.Inverse();
    Vec3f p_cam = t_c_v.TransformPoint({11.5f, 0.0f, 1.2f});
    EXPECT_NEAR(p_cam.x, 0.0f, 1e-5f);
    EXPECT_NEAR(p_cam.y, 0.0f, 1e-5f);
    EXPECT_NEAR(p_cam.z, 10.0f, 1e-5f);
}

TEST(CoreCoordTest, TransformGraphLookupValidation) {
    TransformGraph g;
    ASSERT_TRUE(g.AddOrUpdateFrame({"ego", "world", {{10.0f, 0.0f, 0.0f}, Quatf::Identity()}, 1, 100, 1}));
    ASSERT_TRUE(g.AddOrUpdateFrame({"cam_front", "ego", MakeForwardCameraExtrinsics({2.0f, 0.0f, 1.5f}), 1, 100, 2}));

    auto r = g.Lookup("world", "cam_front", 1);
    ASSERT_TRUE(r.valid);
    Vec3f p_world = r.transform.TransformPoint({0.0f, 0.0f, 5.0f});
    EXPECT_NEAR(p_world.x, 17.0f, 1e-5f);
    EXPECT_NEAR(p_world.y, 0.0f, 1e-5f);
    EXPECT_NEAR(p_world.z, 1.5f, 1e-5f);

    // Generation mismatch fails
    auto bad_gen = g.Lookup("world", "cam_front", 2);
    EXPECT_FALSE(bad_gen.valid);

    // Multi-parent conflict fails
    std::string err;
    EXPECT_FALSE(g.AddOrUpdateFrame({"cam_front", "world", Transform3f::Identity(), 1, 100, 2}, &err));
    EXPECT_FALSE(err.empty());
}

TEST(CoreMetricsTest, WindowStatsAndRngDeterminism) {
    MetricsRegistry m;
    for (int i = 1; i <= 100; ++i) m.RecordSample("gpu_ms", static_cast<double>(i));
    auto st = m.GetWindowStats("gpu_ms");
    EXPECT_EQ(st.count, 100u);
    EXPECT_NEAR(st.mean, 50.5, 1e-6);
    EXPECT_DOUBLE_EQ(st.p95, 95.0);
    EXPECT_DOUBLE_EQ(st.p99, 99.0);
    EXPECT_DOUBLE_EQ(st.max, 100.0);

    DeterministicRng r1(42, DeterministicRng::HashString("front"), 1, 0);
    DeterministicRng r2(42, DeterministicRng::HashString("front"), 1, 0);
    DeterministicRng r3(42, DeterministicRng::HashString("rear"), 1, 0);
    EXPECT_EQ(r1.NextU64(), r2.NextU64());
    EXPECT_NE(r1.NextU64(), r3.NextU64());
}
