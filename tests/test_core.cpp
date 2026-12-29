#include <gtest/gtest.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <thread>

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

TEST(CoreTimeTest, DenZeroInt64MinAnd128BitOverflowProtection) {
    // den == 0 must throw std::invalid_argument (never silently become den = 1).
    EXPECT_THROW((void)RationalTime(5, 0), std::invalid_argument);
    EXPECT_THROW((void)RationalTime(0, 0), std::invalid_argument);

    // INT64_MIN / 2 reduces cleanly to -(2^62) / 1 without signed-overflow UB.
    RationalTime half_min(std::numeric_limits<int64_t>::min(), 2);
    EXPECT_EQ(half_min.num, -(1LL << 62));
    EXPECT_EQ(half_min.den, 1);

    // Irreducible INT64_MIN numerator or denominator throws overflow_error rather than UB.
    EXPECT_THROW((void)RationalTime(std::numeric_limits<int64_t>::min(), 1), std::overflow_error);
    EXPECT_THROW((void)RationalTime(1, std::numeric_limits<int64_t>::min()), std::overflow_error);

    // TryFrom128 returns nullopt when reduced denominator exceeds INT64_MAX.
    __int128 huge_den = static_cast<__int128>(std::numeric_limits<int64_t>::max()) + 100;
    EXPECT_FALSE(RationalTime::TryFrom128(1, huge_den).has_value());
    EXPECT_FALSE(RationalTime::TryFrom128(1, 0).has_value());

    // Adding coprime large-denominator rationals whose LCM exceeds INT64_MAX rescales
    // safely to nanosecond resolution instead of silently wrapping to negative timestamps.
    RationalTime a(1, 1000000007LL);
    RationalTime b(1, 1000000009LL);
    RationalTime c(1, 1000000021LL);
    RationalTime sum = (a + b) + c;
    EXPECT_GT(sum.num, 0);
    EXPECT_GT(sum.den, 0);
    EXPECT_NEAR(sum.ToSecondsDouble(), 3e-9, 1e-9);

    // Unrepresentable magnitude throws std::overflow_error instead of wrapping negative.
    RationalTime huge(std::numeric_limits<int64_t>::max() / 2, 1);
    EXPECT_THROW((void)(huge * 10), std::overflow_error);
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

    // Orthometric origin datum shifts origin height once and preserves Wgs84Coord ellipsoidal contract.
    EnuOrigin ortho_origin = origin;
    ortho_origin.elevation_datum = "orthometric";
    ortho_origin.wgs84.height_m = 10.0;       // 10 m orthometric (MSL)
    ortho_origin.geoid_undulation_m = 12.5;   // => 22.5 m ellipsoidal
    auto origin_wgs = EnuToWgs84({0.0, 0.0, 0.0}, ortho_origin);
    ASSERT_TRUE(origin_wgs.has_value());
    EXPECT_NEAR(origin_wgs->height_m, 22.5, 1e-4);
    auto ortho_enu_back = Wgs84ToEnu(*origin_wgs, ortho_origin);
    ASSERT_TRUE(ortho_enu_back.has_value());
    EXPECT_NEAR(ortho_enu_back->z, 0.0, 1e-4);

    // EcefToWgs84 at Earth center (0, 0, 0) must not divide by zero or produce NaN.
    Wgs84Coord center = EcefToWgs84({0.0, 0.0, 0.0});
    EXPECT_TRUE(std::isfinite(center.lon_deg));
    EXPECT_TRUE(std::isfinite(center.lat_deg));
    EXPECT_TRUE(std::isfinite(center.height_m));
    EXPECT_DOUBLE_EQ(center.lon_deg, 0.0);
    EXPECT_DOUBLE_EQ(center.lat_deg, 0.0);
    EXPECT_DOUBLE_EQ(center.height_m, 0.0);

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

    // RelativeTo across different tile sizes converts cleanly.
    auto tile_128 = ChunkedEnuPos::FromEnuDouble({300.5, -10.25, 3.0}, 128.0f);
    auto tile_256 = ChunkedEnuPos::FromEnuDouble({300.0, -10.0, 1.0}, 256.0f);
    Vec3f cross_delta = tile_128.RelativeTo(tile_256);
    EXPECT_NEAR(cross_delta.x, 0.5f, 1e-4f);
    EXPECT_NEAR(cross_delta.y, -0.25f, 1e-4f);
    EXPECT_NEAR(cross_delta.z, 2.0f, 1e-4f);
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

    // Intermediate parent timestamp & generation validation + time/snapshot-aware Lookup.
    TransformGraph g2;
    TransformGraph::FrameNode ego_n{"ego", "world", {{10.0f, 0.0f, 0.0f}, Quatf::Identity()},
                                    2, 1000, 1, /*snapshot_id=*/7, 0, false};
    TransformGraph::FrameNode cam_n{"cam", "ego", Transform3f::Identity(),
                                    1, 1000, 1, /*snapshot_id=*/7, /*expected_parent_generation=*/2, false};
    ASSERT_TRUE(g2.AddOrUpdateFrame(ego_n));
    ASSERT_TRUE(g2.AddOrUpdateFrame(cam_n));

    EXPECT_TRUE(g2.Lookup("world", "cam", /*expected_time_ns=*/1000, /*expected_snapshot_id=*/7, 1).valid);
    EXPECT_FALSE(g2.Lookup("world", "cam", /*expected_time_ns=*/2000, /*expected_snapshot_id=*/7, 1).valid);
    EXPECT_FALSE(g2.Lookup("world", "cam", /*expected_time_ns=*/1000, /*expected_snapshot_id=*/8, 1).valid);

    // Updating parent ego generation to 3 breaks child's expected_parent_generation=2 link.
    ego_n.generation = 3;
    ASSERT_TRUE(g2.AddOrUpdateFrame(ego_n));
    EXPECT_FALSE(g2.Lookup("world", "cam", 1).valid);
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

    // O(1) circular ring wrap-around retains only the latest window_size samples.
    MetricsRegistry ring_m(/*max_window_samples=*/4);
    for (int i = 1; i <= 10; ++i) {
        ring_m.RecordSample("latency_ms", static_cast<double>(i));
    }
    // Non-finite samples (NaN / Inf) are ignored so percentile sorting never hits NaN UB.
    ring_m.RecordSample("latency_ms", std::numeric_limits<double>::quiet_NaN());
    ring_m.RecordSample("latency_ms", std::numeric_limits<double>::infinity());
    auto ring_st = ring_m.GetWindowStats("latency_ms");
    EXPECT_EQ(ring_st.count, 4u);
    EXPECT_DOUBLE_EQ(ring_st.min, 7.0);
    EXPECT_DOUBLE_EQ(ring_st.max, 10.0);
    EXPECT_NEAR(ring_st.mean, 8.5, 1e-6);

    // MetricCorrelation recording helper.
    MetricCorrelation corr;
    corr.run_id = 9;
    corr.logic_time_ns = 33333333LL;
    corr.event_seq = 5;
    corr.frame_group = 2;
    corr.sensor_id = "front_cam";
    corr.task_id = 42;
    ring_m.RecordCorrelatedSample("cam_ms", 4.5, corr);
    auto recent = ring_m.RecentCorrelatedSamples();
    ASSERT_EQ(recent.size(), 1u);
    EXPECT_EQ(recent[0].name, "cam_ms");
    EXPECT_DOUBLE_EQ(recent[0].value, 4.5);
    EXPECT_EQ(recent[0].correlation.sensor_id, "front_cam");
    EXPECT_EQ(recent[0].correlation.task_id, 42u);

    // Concurrent ExportJsonSummary does not block atomic counter/gauge updates.
    ring_m.IncrementCounter("frames", 1);
    ring_m.SetGauge("fps", 30.0);
    std::atomic<bool> stop_flag{false};
    std::thread exporter([&]() {
        while (!stop_flag.load(std::memory_order_acquire)) {
            std::string json = ring_m.ExportJsonSummary();
            EXPECT_FALSE(json.empty());
        }
    });
    for (int i = 0; i < 500; ++i) {
        ring_m.IncrementCounter("frames", 1);
        ring_m.SetGauge("fps", 30.0 + static_cast<double>(i % 5));
        ring_m.RecordSample("latency_ms", static_cast<double>(i));
    }
    stop_flag.store(true, std::memory_order_release);
    exporter.join();
    EXPECT_EQ(ring_m.GetCounter("frames"), 501u);

    DeterministicRng r1(42, DeterministicRng::HashString("front"), 1, 0);
    DeterministicRng r2(42, DeterministicRng::HashString("front"), 1, 0);
    DeterministicRng r3(42, DeterministicRng::HashString("rear"), 1, 0);
    EXPECT_EQ(r1.NextU64(), r2.NextU64());
    EXPECT_NE(r1.NextU64(), r3.NextU64());
}

TEST(CorePlatformTest, LinuxMonotonicWallClockInterruptibleSleep) {
    LinuxMonotonicWallClock clk;
    const int64_t start_ns = clk.NowNs();
    const int64_t far_target_ns = start_ns + 5000000000LL;  // +5 s

    std::atomic<bool> woke_early{false};
    std::thread sleeper([&]() {
        woke_early.store(clk.SleepUntilInterruptibleNs(far_target_ns), std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    clk.WakeUp();
    sleeper.join();

    const int64_t elapsed_ms = (clk.NowNs() - start_ns) / 1000000LL;
    EXPECT_TRUE(woke_early.load(std::memory_order_acquire));
    EXPECT_LT(elapsed_ms, 1000LL);
}
