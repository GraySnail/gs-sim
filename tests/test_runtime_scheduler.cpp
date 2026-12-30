#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "engine/assets/config_loader.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"
#include "simulation/clock/simulation_clock.hpp"
#include "simulation/replay/replay_checkpoint.hpp"
#include "simulation/runtime/lifecycle_controller.hpp"
#include "simulation/scheduler/cross_step_acquisition.hpp"
#include "simulation/scheduler/master_scheduler.hpp"

using namespace gs;

namespace {

EffectiveConfig MakeSyncConfig(RationalTime step_period = RationalTime(1, 30),
                               uint64_t seed = 42) {
    EffectiveConfig cfg;
    cfg.frozen = true;
    cfg.config_version = 1;
    cfg.config_hash = "test_sync_cfg_v1";
    cfg.run.seed = seed;
    cfg.run.has_seed = true;
    cfg.run.use_case = "sil";
    cfg.run.time.mode = SteppingMode::kSynchronous;
    cfg.run.time.step_period = step_period;
    cfg.run.time.completion = CompletionLevel::kCallbackCompleted;
    cfg.run.time.step_timeout_ms = 5000;
    return cfg;
}

EffectiveConfig MakeRealTimeConfig(bool strict,
                                   std::optional<RationalTime> tick_period = RationalTime(1, 30),
                                   uint64_t seed = 42) {
    EffectiveConfig cfg;
    cfg.frozen = true;
    cfg.config_version = 1;
    cfg.config_hash = strict ? "test_rt_strict_v1" : "test_rt_nonstrict_v1";
    cfg.run.seed = seed;
    cfg.run.has_seed = true;
    cfg.run.use_case = strict ? "hil" : "sil";
    cfg.run.time.mode = SteppingMode::kRealTime;
    cfg.run.time.strict = strict;
    if (tick_period.has_value()) {
        cfg.run.time.tick_period = tick_period;
        cfg.run.time.tick_period_auto = false;
    } else {
        cfg.run.time.tick_period_auto = true;
    }
    return cfg;
}

EffectiveConfig MakeFastConfig(std::optional<RationalTime> tick_period = std::nullopt,
                               uint64_t seed = 42) {
    EffectiveConfig cfg;
    cfg.frozen = true;
    cfg.config_version = 1;
    cfg.config_hash = "test_fast_v1";
    cfg.run.seed = seed;
    cfg.run.has_seed = true;
    cfg.run.use_case = "sil";
    cfg.run.time.mode = SteppingMode::kFast;
    if (tick_period.has_value()) {
        cfg.run.time.tick_period = tick_period;
        cfg.run.time.tick_period_auto = false;
    } else {
        cfg.run.time.tick_period_auto = true;
    }
    return cfg;
}

}  // namespace

// ============================================================================
// 1. Unified Simulation Clock: 1-hour 30 Hz zero-drift + monotonicity
// ============================================================================
TEST(SimulationClockTest, OneHour30HzZeroDriftAndMonotonicity) {
    VirtualWallClock wall(1000000000LL);  // T0 = 1.0 s
    SimulationClock clock(&wall, 1, RationalTime(0, 1));

    // Verify 30 Hz exact frame intervals: 33,333,333 / 33,333,333 / 33,333,334 ns.
    int64_t t0 = clock.WallOriginNs();
    int64_t t1 = clock.ReleaseAtNs(30, 1, RationalTime(0, 1), 1);
    int64_t t2 = clock.ReleaseAtNs(30, 1, RationalTime(0, 1), 2);
    int64_t t3 = clock.ReleaseAtNs(30, 1, RationalTime(0, 1), 3);
    EXPECT_EQ(t1 - t0, 33333333LL);
    EXPECT_EQ(t2 - t1, 33333333LL);
    EXPECT_EQ(t3 - t2, 33333334LL);
    EXPECT_EQ(t3 - t0, 100000000LL);

    // 1 hour at 30 Hz = 108,000 frames => exact 3,600,000,000,000 ns (zero drift).
    for (uint64_t frame = 1; frame <= 108000ULL; ++frame) {
        RationalTime r = clock.ReleaseAt(30, 1, RationalTime(0, 1), frame);
        ASSERT_TRUE(clock.AdvanceTo(r));
    }
    EXPECT_EQ(clock.Now(), RationalTime(3600, 1));
    int64_t t_1h = clock.ReleaseAtNs(30, 1, RationalTime(0, 1), 108000ULL);
    EXPECT_EQ(t_1h - t0, 3600LL * 1000000000LL);

    // Strictly monotonic within run_batch: backward advance must be rejected.
    EXPECT_FALSE(clock.AdvanceTo(RationalTime(3599, 1)));
    EXPECT_EQ(clock.Now(), RationalTime(3600, 1));

    // Exact 29.97 FPS (30000/1001 Hz).
    RationalTime r_ntsc = clock.ReleaseAt(30000, 1001, RationalTime(0, 1), 30000);
    EXPECT_EQ(r_ntsc, RationalTime(1001, 1));
}

// ============================================================================
// 2. Non-Strict Real-Time Overload Regression (20, 45, 45, 20 ms @ 30 Hz)
//    + Sustained 45 ms => ~22.22 FPS / RTF ~0.741
// ============================================================================
TEST(RealTimePacingTest, NonStrictOverloadProgressionAndSustained45ms) {
    VirtualWallClock wall(0);
    SimulationClock clock(&wall, 1, RationalTime(0, 1));
    MasterScheduler scheduler(&clock);

    SteppingConfig sc;
    sc.mode = SteppingMode::kRealTime;
    sc.tick_period = RationalTime(1, 30);
    sc.strict = false;
    ASSERT_EQ(scheduler.ConfigureStepping(sc), SimErrorCode::kOk);

    // Step() must return kModeMismatch in RealTime mode.
    EXPECT_EQ(scheduler.Step().code, SimErrorCode::kModeMismatch);
    EXPECT_EQ(clock.Now(), RationalTime(0, 1));

    const std::vector<int64_t> work_ms = {20, 45, 45, 20, 0};
    std::vector<uint64_t> seqs;
    std::vector<int64_t> release_wall_ns;
    size_t work_idx = 0;

    scheduler.RegisterPeriodic(
        30, 1, RationalTime(0, 1), ExecutionPhase::k10_SensorTasks, 100,
        [&](const TaskContext& ctx) {
            seqs.push_back(ctx.occurrence_seq);
            release_wall_ns.push_back(wall.NowNs());
            wall.AdvanceByNs(work_ms[work_idx++] * 1000000LL);
        },
        PeriodicTaskCategory::kPeriodicSensor, "cam_30hz");

    // Frame 1 (t=1/30s): pace BEFORE execute -> waits 33.33 ms, releases at 33.33 ms, works 20 ms -> ends 53.33 ms
    auto r1 = scheduler.RunAutoInterval();
    ASSERT_EQ(r1.code, SimErrorCode::kOk);
    ASSERT_TRUE(r1.pacing.has_value());
    EXPECT_EQ(r1.pacing->wait_ns, 33333333LL);
    EXPECT_EQ(r1.pacing->pacing_offset_ns, 0LL);
    EXPECT_EQ(r1.pacing->pacing_version, 1u);
    EXPECT_EQ(release_wall_ns[0], 33333333LL);
    EXPECT_EQ(wall.NowNs(), 53333333LL);

    // Frame 2 (t=2/30s): waits 13.33 ms -> releases at 66.67 ms, works 45 ms -> ends 111.67 ms
    auto r2 = scheduler.RunAutoInterval();
    ASSERT_EQ(r2.code, SimErrorCode::kOk);
    ASSERT_TRUE(r2.pacing.has_value());
    EXPECT_FALSE(r2.pacing->overloaded);
    EXPECT_EQ(r2.pacing->wait_ns, 13333333LL);
    EXPECT_EQ(r2.pacing->pacing_offset_ns, 0LL);
    EXPECT_EQ(r2.pacing->pacing_version, 1u);
    EXPECT_EQ(release_wall_ns[1], 66666666LL);
    EXPECT_EQ(wall.NowNs(), 111666666LL);

    // Frame 3 (t=3/30s): 111.67 ms > 100.00 ms -> wait 0, S = 11.67 ms, works 45 ms -> ends 156.67 ms
    auto r3 = scheduler.RunAutoInterval();
    ASSERT_EQ(r3.code, SimErrorCode::kOk);
    ASSERT_TRUE(r3.pacing.has_value());
    EXPECT_TRUE(r3.pacing->overloaded);
    EXPECT_EQ(r3.pacing->wait_ns, 0LL);
    EXPECT_EQ(r3.pacing->pacing_offset_ns, 11666666LL);
    EXPECT_NEAR(static_cast<double>(r3.pacing->pacing_offset_ns) / 1e6, 11.67, 0.01);
    EXPECT_EQ(r3.pacing->pacing_version, 2u);
    EXPECT_EQ(release_wall_ns[2], 111666666LL);
    EXPECT_EQ(wall.NowNs(), 156666666LL);

    // Frame 4 (t=4/30s): 156.67 ms > 145.00 ms -> wait 0, S = 23.33 ms, works 20 ms -> ends 176.67 ms
    auto r4 = scheduler.RunAutoInterval();
    ASSERT_EQ(r4.code, SimErrorCode::kOk);
    ASSERT_TRUE(r4.pacing.has_value());
    EXPECT_TRUE(r4.pacing->overloaded);
    EXPECT_EQ(r4.pacing->wait_ns, 0LL);
    EXPECT_EQ(r4.pacing->pacing_offset_ns, 23333333LL);
    EXPECT_NEAR(static_cast<double>(r4.pacing->pacing_offset_ns) / 1e6, 23.33, 0.01);
    EXPECT_EQ(r4.pacing->pacing_version, 3u);
    EXPECT_EQ(release_wall_ns[3], 156666666LL);
    EXPECT_EQ(wall.NowNs(), 176666666LL);

    // Frame 5 (t=5/30s): recovery to 20 ms -> waits 13.33 ms -> releases at 190.00 ms, S stays 23.33 ms!
    auto r5 = scheduler.RunAutoInterval();
    ASSERT_EQ(r5.code, SimErrorCode::kOk);
    ASSERT_TRUE(r5.pacing.has_value());
    EXPECT_FALSE(r5.pacing->overloaded);
    EXPECT_EQ(r5.pacing->wait_ns, 13333333LL);
    EXPECT_EQ(r5.pacing->pacing_offset_ns, 23333333LL);
    EXPECT_EQ(r5.pacing->pacing_version, 3u);
    EXPECT_EQ(release_wall_ns[4], 189999999LL);
    EXPECT_EQ(wall.NowNs(), 189999999LL);

    // Continuous sequence numbers 1..5, zero burst catch-up.
    ASSERT_EQ(seqs.size(), 5u);
    EXPECT_EQ(seqs, (std::vector<uint64_t>{1, 2, 3, 4, 5}));

    // Sustained 45 ms overload => ~22.22 FPS and RTF ~0.741.
    VirtualWallClock wall2(0);
    SimulationClock clock2(&wall2, 2, RationalTime(0, 1));
    MasterScheduler sched2(&clock2);
    ASSERT_EQ(sched2.ConfigureStepping(sc), SimErrorCode::kOk);

    uint64_t sustained_count = 0;
    int64_t first_release_ns = 0;
    sched2.RegisterPeriodic(
        30, 1, RationalTime(0, 1), ExecutionPhase::k10_SensorTasks, 100,
        [&](const TaskContext& ctx) {
            EXPECT_EQ(ctx.occurrence_seq, sustained_count + 1);
            if (sustained_count == 0) {
                first_release_ns = wall2.NowNs();
            }
            ++sustained_count;
            wall2.AdvanceByNs(45000000LL);
        },
        PeriodicTaskCategory::kPeriodicSensor, "cam_30hz");

    const uint64_t kFrames = 300;  // 10.0 s simulated time
    for (uint64_t i = 0; i < kFrames; ++i) {
        auto r = sched2.RunAutoInterval();
        ASSERT_EQ(r.code, SimErrorCode::kOk);
        if (i >= 1) {
            EXPECT_EQ(r.pacing->wait_ns, 0LL);
        }
    }
    EXPECT_EQ(sustained_count, kFrames);
    const double steady_wall_s = static_cast<double>(wall2.NowNs() - first_release_ns) * 1e-9;
    const double actual_fps = static_cast<double>(kFrames) / steady_wall_s;
    const double rtf = clock2.RealTimeFactor();
    EXPECT_NEAR(actual_fps, 22.2222, 0.01);
    EXPECT_NEAR(rtf, 0.74074, 0.005);
}

// ============================================================================
// 3. Strict Real-Time Deadline Breach -> kRealtimeDeadlineExceeded + Freeze + Error
// ============================================================================
TEST(RealTimePacingTest, StrictRealtimeDeadlineBreachFreezesAndEntersError) {
    VirtualWallClock wall(0);
    std::optional<DeadlineViolation> captured_violation;

    RuntimeHooks hooks;
    hooks.on_deadline_violation = [&](const DeadlineViolation& v) {
        captured_violation = v;
    };

    LifecycleController lc(&wall, hooks);
    ASSERT_EQ(lc.Initialize(MakeRealTimeConfig(/*strict=*/true, RationalTime(1, 30))),
              SimErrorCode::kOk);
    ASSERT_EQ(lc.LoadScene(), SimErrorCode::kOk);

    int frame_num = 0;
    lc.Scheduler().RegisterPeriodic(
        30, 1, RationalTime(0, 1), ExecutionPhase::k10_SensorTasks, 1,
        [&](const TaskContext&) {
            ++frame_num;
            if (frame_num == 1) {
                wall.AdvanceByNs(20000000LL);  // 20 ms -> within 33.33 ms budget
            } else {
                wall.AdvanceByNs(45000000LL);  // 45 ms -> overruns next frame's strict release B!
            }
        },
        PeriodicTaskCategory::kPeriodicSensor, "strict_cam");

    ASSERT_EQ(lc.Start(), SimErrorCode::kOk);

    // Pause is rejected in strict HIL mode.
    EXPECT_EQ(lc.Pause().code, SimErrorCode::kInvalidState);
    // Step is rejected with kModeMismatch in RealTime mode.
    EXPECT_EQ(lc.Step(1).code, SimErrorCode::kModeMismatch);

    // Frame 1 (t=1/30s) releases at 33.33 ms, finishes at 53.33 ms -> OK, S == 0.
    auto r1 = lc.ExecuteAutoInterval();
    ASSERT_EQ(r1.code, SimErrorCode::kOk);
    EXPECT_EQ(lc.Clock().PacingOffsetNs(), 0LL);
    EXPECT_EQ(lc.State(), LifecycleState::kRunning);

    // Frame 2 (t=2/30s) releases on time at 66.67 ms, runs 45 ms -> finishes at 111.67 ms.
    auto r2 = lc.ExecuteAutoInterval();
    ASSERT_EQ(r2.code, SimErrorCode::kOk);
    EXPECT_EQ(lc.Clock().PacingOffsetNs(), 0LL);

    // Frame 3 (t=3/30s = 100.00 ms) sees wall=111.67 ms > B -> kRealtimeDeadlineExceeded!
    auto r3 = lc.ExecuteAutoInterval();
    EXPECT_EQ(r3.code, SimErrorCode::kRealtimeDeadlineExceeded);
    EXPECT_EQ(lc.Clock().PacingOffsetNs(), 0LL);
    EXPECT_TRUE(lc.Scheduler().AreAuthorizationsFrozen());
    EXPECT_EQ(lc.State(), LifecycleState::kError);
    ASSERT_TRUE(captured_violation.has_value());
    EXPECT_EQ(captured_violation->run_batch, lc.RunBatch());
    EXPECT_GT(captured_violation->overrun_ns, 0LL);

    // Subsequent execution rejected while in Error state.
    EXPECT_EQ(lc.ExecuteAutoInterval().code, SimErrorCode::kInvalidState);
}

// ============================================================================
// 4. Optional Logical Tick (Exclusion of NPCs/Collisions/One-shots + Overflow Fallback)
//    & Generation-Safe Cancel
// ============================================================================
TEST(MasterSchedulerTest, OptionalLogicalTickAndGenerationSafeCancel) {
    VirtualWallClock wall(0);
    SimulationClock clock(&wall, 1, RationalTime(0, 1));
    MasterScheduler sched(&clock);

    // Register ego (100 Hz), chassis (100 Hz), front (30 Hz), rear (20 Hz), lidar (10 Hz).
    auto h_ego = sched.RegisterPeriodic(100, 1, {0, 1}, ExecutionPhase::k02_MotionIntegration, 1,
                                        nullptr, PeriodicTaskCategory::kEgoDynamics, "ego");
    auto h_chassis = sched.RegisterPeriodic(100, 1, {0, 1}, ExecutionPhase::k10_SensorTasks, 2,
                                            nullptr, PeriodicTaskCategory::kPeriodicSensor, "chassis");
    auto h_front = sched.RegisterPeriodic(30, 1, {0, 1}, ExecutionPhase::k10_SensorTasks, 3,
                                          nullptr, PeriodicTaskCategory::kPeriodicSensor, "front");
    auto h_rear = sched.RegisterPeriodic(20, 1, {0, 1}, ExecutionPhase::k10_SensorTasks, 4,
                                         nullptr, PeriodicTaskCategory::kPeriodicSensor, "rear");
    auto h_lidar = sched.RegisterPeriodic(10, 1, {0, 1}, ExecutionPhase::k10_SensorTasks, 5,
                                          nullptr, PeriodicTaskCategory::kPeriodicSensor, "lidar");
    ASSERT_TRUE(h_ego.IsValid() && h_chassis.IsValid() && h_front.IsValid() &&
                h_rear.IsValid() && h_lidar.IsValid());

    // Expected logical tick = 1/300 s (300 Hz).
    auto tick = sched.ComputeLogicalTick();
    ASSERT_TRUE(tick.available);
    EXPECT_FALSE(tick.overflow_fallback);
    EXPECT_EQ(tick.tick_period, RationalTime(1, 300));
    EXPECT_EQ(tick.included_task_count, 5u);

    // Adding NPC (40 Hz), Collision (73 Hz), and one-shot event MUST NOT change logical tick!
    sched.RegisterPeriodic(40, 1, {0, 1}, ExecutionPhase::k02_MotionIntegration, 50,
                           nullptr, PeriodicTaskCategory::kNpc, "npc_40hz");
    sched.RegisterPeriodic(73, 1, {0, 1}, ExecutionPhase::k03_ContactSolving, 51,
                           nullptr, PeriodicTaskCategory::kCollision, "collision_73hz");
    sched.ScheduleAt(RationalTime(17, 1000), ExecutionPhase::k05_ExternalAndEnvEvents, 52,
                     nullptr, 0, "signal_oneshot");

    auto tick_after_npc = sched.ComputeLogicalTick();
    ASSERT_TRUE(tick_after_npc.available);
    EXPECT_EQ(tick_after_npc.tick_period, RationalTime(1, 300));
    EXPECT_EQ(tick_after_npc.included_task_count, 5u);

    // Overflow fallback when denominator exceeds cap (e.g. 29.97 Hz + prime rates).
    sched.RegisterPeriodic(30000, 1001, {0, 1}, ExecutionPhase::k10_SensorTasks, 60,
                           nullptr, PeriodicTaskCategory::kPeriodicSensor, "ntsc_cam");
    sched.RegisterPeriodic(997, 1, {0, 1}, ExecutionPhase::k10_SensorTasks, 61,
                           nullptr, PeriodicTaskCategory::kPeriodicSensor, "prime_sensor");
    auto tick_overflow = sched.ComputeLogicalTick(/*max_denominator=*/1000000LL);
    EXPECT_FALSE(tick_overflow.available);
    EXPECT_TRUE(tick_overflow.overflow_fallback);

    // Generation-safe Cancel: cancelling front camera does NOT reset ego or rear camera sequences.
    VirtualWallClock wall2(0);
    SimulationClock clock2(&wall2, 1, RationalTime(0, 1));
    MasterScheduler sched2(&clock2);
    sched2.ConfigureStepping({SteppingMode::kSynchronous, RationalTime(1, 20), std::nullopt, false, 0});

    std::vector<uint64_t> ego_seqs, front_seqs;
    sched2.RegisterPeriodic(100, 1, {0, 1}, ExecutionPhase::k02_MotionIntegration, 1,
                            [&](const TaskContext& c) { ego_seqs.push_back(c.occurrence_seq); },
                            PeriodicTaskCategory::kEgoDynamics);
    auto front_h = sched2.RegisterPeriodic(
        20, 1, {0, 1}, ExecutionPhase::k10_SensorTasks, 2,
        [&](const TaskContext& c) { front_seqs.push_back(c.occurrence_seq); },
        PeriodicTaskCategory::kPeriodicSensor);

    ASSERT_EQ(sched2.Step().code, SimErrorCode::kOk);  // (0, 50 ms]
    EXPECT_EQ(ego_seqs.size(), 5u);
    EXPECT_EQ(front_seqs.size(), 1u);

    ASSERT_TRUE(sched2.Cancel(front_h));
    EXPECT_FALSE(sched2.Cancel(front_h));  // Double cancel returns false (generation-safe).

    ASSERT_EQ(sched2.Step().code, SimErrorCode::kOk);  // (50 ms, 100 ms]
    EXPECT_EQ(front_seqs.size(), 1u);                  // Cancelled task did not fire again.
    ASSERT_EQ(ego_seqs.size(), 10u);
    EXPECT_EQ(ego_seqs.back(), 10u);  // Ego seq continued seamlessly 6..10!
}

// ============================================================================
// 5. Multi-Rate 100 ms Equivalence across:
//    - 3 x 1/30 s Synchronous (verifying 4, 5, 7 samples per step!)
//    - 10 x 1/100 s Synchronous
//    - RealTime (non-strict)
//    - Fast
// ============================================================================
struct MultiRateRunSummary {
    int ego_commits = 0;
    int chassis_samples = 0;
    int front_samples = 0;
    int rear_samples = 0;
    int lidar_full_scans = 0;
    std::vector<int> samples_per_step;
    std::vector<AcquisitionState> lidar_state_per_step;
    ReplayLog replay_log;
};

static MultiRateRunSummary RunMultiRate100msScenario(SteppingConfig sc, int num_sync_steps) {
    VirtualWallClock wall(0);
    SimulationClock clock(&wall, 1, RationalTime(0, 1));
    MasterScheduler sched(&clock);
    EXPECT_EQ(sched.ConfigureStepping(sc), SimErrorCode::kOk);

    CrossStepAcquisitionManager acq;
    AcquisitionDeviceConfig lidar_cfg;
    lidar_cfg.device_id = "lidar";
    lidar_cfg.kind = AcquisitionKind::kSpinningLidar;
    lidar_cfg.rate_p = 10;
    lidar_cfg.rate_q = 1;
    lidar_cfg.phase = RationalTime(0, 1);
    lidar_cfg.subsamples_per_window = 360;
    lidar_cfg.span_value = 360.0;
    EXPECT_EQ(acq.RegisterDevice(lidar_cfg, 1, RationalTime(0, 1)), SimErrorCode::kOk);

    MultiRateRunSummary out;
    out.replay_log.stepping_mode = sc.mode;
    int step_samples = 0;
    RationalTime last_lidar_t(0, 1);
    uint64_t state_version = 0;

    // 100 Hz Ego dynamics (Stage 04 commit)
    sched.RegisterPeriodic(
        100, 1, {0, 1}, ExecutionPhase::k04_AuthoritativeCommit, 10,
        [&](const TaskContext& ctx) {
            ++out.ego_commits;
            ++state_version;
            ReplayRecord rec;
            rec.event_time = ctx.logical_time;
            rec.stage = ctx.stage;
            rec.actor = "ego";
            rec.event_kind = "commit";
            rec.discrete_fields["seq"] = std::to_string(ctx.occurrence_seq);
            rec.continuous_fields["x_m"] = 10.0 * ctx.logical_time.ToSecondsDouble();
            out.replay_log.RecordEvent(std::move(rec));
        },
        PeriodicTaskCategory::kEgoDynamics, "ego");

    // 100 Hz Chassis (Stage 10)
    sched.RegisterPeriodic(
        100, 1, {0, 1}, ExecutionPhase::k10_SensorTasks, 20,
        [&](const TaskContext& ctx) {
            ++out.chassis_samples;
            ++step_samples;
            ReplayRecord rec;
            rec.event_time = ctx.logical_time;
            rec.stage = ctx.stage;
            rec.actor = "chassis";
            rec.event_kind = "sample";
            rec.discrete_fields["seq"] = std::to_string(ctx.occurrence_seq);
            out.replay_log.RecordEvent(std::move(rec));
        },
        PeriodicTaskCategory::kPeriodicSensor, "chassis");

    // 30 Hz Front camera (Stage 10)
    sched.RegisterPeriodic(
        30, 1, {0, 1}, ExecutionPhase::k10_SensorTasks, 30,
        [&](const TaskContext& ctx) {
            ++out.front_samples;
            ++step_samples;
            ReplayRecord rec;
            rec.event_time = ctx.logical_time;
            rec.stage = ctx.stage;
            rec.actor = "front";
            rec.event_kind = "sample";
            rec.discrete_fields["seq"] = std::to_string(ctx.occurrence_seq);
            rec.continuous_fields["ego_x_m"] = 10.0 * ctx.logical_time.ToSecondsDouble();
            out.replay_log.RecordEvent(std::move(rec));
        },
        PeriodicTaskCategory::kPeriodicSensor, "front");

    // 20 Hz Rear camera (Stage 10)
    sched.RegisterPeriodic(
        20, 1, {0, 1}, ExecutionPhase::k10_SensorTasks, 40,
        [&](const TaskContext& ctx) {
            ++out.rear_samples;
            ++step_samples;
            ReplayRecord rec;
            rec.event_time = ctx.logical_time;
            rec.stage = ctx.stage;
            rec.actor = "rear";
            rec.event_kind = "sample";
            rec.discrete_fields["seq"] = std::to_string(ctx.occurrence_seq);
            out.replay_log.RecordEvent(std::move(rec));
        },
        PeriodicTaskCategory::kPeriodicSensor, "rear");

    // 10 Hz Full-scan LiDAR completion trigger (Stage 10) backed by CrossStepAcquisitionManager
    sched.RegisterPeriodic(
        10, 1, {0, 1}, ExecutionPhase::k10_SensorTasks, 50,
        [&](const TaskContext& ctx) {
            auto completed = acq.AdvanceDevice("lidar", last_lidar_t, ctx.logical_time, state_version);
            last_lidar_t = ctx.logical_time;
            for (const auto& scan : completed) {
                ++out.lidar_full_scans;
                ++step_samples;
                ReplayRecord rec;
                rec.event_time = scan.window_end;
                rec.stage = ctx.stage;
                rec.actor = "lidar";
                rec.event_kind = "full_scan";
                rec.discrete_fields["acq_seq"] = std::to_string(scan.acq_seq);
                rec.discrete_fields["subsamples"] = std::to_string(scan.collected_subsamples.size());
                out.replay_log.RecordEvent(std::move(rec));
            }
        },
        PeriodicTaskCategory::kPeriodicSensor, "lidar");

    if (sc.mode == SteppingMode::kSynchronous) {
        for (int s = 0; s < num_sync_steps; ++s) {
            step_samples = 0;
            auto r = sched.Step();
            EXPECT_EQ(r.code, SimErrorCode::kOk);
            // Advance cross-step LiDAR partial scan up to step boundary.
            if (r.interval_end > last_lidar_t) {
                auto completed = acq.AdvanceDevice("lidar", last_lidar_t, r.interval_end, state_version);
                last_lidar_t = r.interval_end;
                for (const auto& scan : completed) {
                    ++out.lidar_full_scans;
                    ++step_samples;
                    ReplayRecord rec;
                    rec.event_time = scan.window_end;
                    rec.stage = ExecutionPhase::k10_SensorTasks;
                    rec.actor = "lidar";
                    rec.event_kind = "full_scan";
                    rec.discrete_fields["acq_seq"] = std::to_string(scan.acq_seq);
                    rec.discrete_fields["subsamples"] = std::to_string(scan.collected_subsamples.size());
                    out.replay_log.RecordEvent(std::move(rec));
                }
            }
            out.samples_per_step.push_back(step_samples);
            auto active = acq.GetActiveInstance("lidar");
            if (active.has_value()) {
                out.lidar_state_per_step.push_back(active->state);
            }
        }
    } else {
        auto r = sched.RunUntil(RationalTime(1, 10));
        EXPECT_EQ(r.code, SimErrorCode::kOk);
    }

    EXPECT_EQ(clock.Now(), RationalTime(1, 10));
    return out;
}

TEST(MasterSchedulerTest, MultiRate100msEquivalenceAcrossAllModes) {
    auto sync_30 = RunMultiRate100msScenario(
        {SteppingMode::kSynchronous, RationalTime(1, 30), std::nullopt, false, 0}, 3);
    auto sync_100 = RunMultiRate100msScenario(
        {SteppingMode::kSynchronous, RationalTime(1, 100), std::nullopt, false, 0}, 10);
    auto rt_auto = RunMultiRate100msScenario(
        {SteppingMode::kRealTime, RationalTime(1, 30), std::nullopt, false, 0}, 0);
    auto fast_auto = RunMultiRate100msScenario(
        {SteppingMode::kFast, RationalTime(1, 30), std::nullopt, false, 0}, 0);

    // Exact counts across all 4 runs: 10 ego, 10 chassis, 3 front, 2 rear, 1 full LiDAR scan.
    for (const auto* r : {&sync_30, &sync_100, &rt_auto, &fast_auto}) {
        EXPECT_EQ(r->ego_commits, 10);
        EXPECT_EQ(r->chassis_samples, 10);
        EXPECT_EQ(r->front_samples, 3);
        EXPECT_EQ(r->rear_samples, 2);
        EXPECT_EQ(r->lidar_full_scans, 1);
    }

    // 1/30 s Sync steps 1, 2, 3 deliver 4, 5, 7 sensor samples!
    ASSERT_EQ(sync_30.samples_per_step.size(), 3u);
    EXPECT_EQ(sync_30.samples_per_step, (std::vector<int>{4, 5, 7}));

    // Identical event sequences across ALL 4 modes verified via ReplayLog::Diff!
    EXPECT_TRUE(ReplayLog::Diff(sync_30.replay_log, sync_100.replay_log).identical);
    EXPECT_TRUE(ReplayLog::Diff(sync_30.replay_log, rt_auto.replay_log).identical);
    EXPECT_TRUE(ReplayLog::Diff(sync_30.replay_log, fast_auto.replay_log).identical);
}

// ============================================================================
// 6. P0-2: Same-Timestamp 11-Stage Order Invariance & Non-Reentrancy Guard
// ============================================================================
struct P02Outcome {
    std::vector<StageLogEntry> commit_log;
    bool scenario_saw_contact = false;
    bool scenario_saw_green_signal = false;
    bool stale_cmd_latched = false;
    uint32_t latched_authority_gen = 0;
    float latched_brake = 0.0f;
    uint64_t chassis_boundary_version = 0;
    uint64_t camera_boundary_version = 0;
    bool reentrant_past_stage_rejected = false;
    bool reentrant_same_stage_rejected = false;
    bool forward_stage_accepted = false;
};

static P02Outcome RunP02SameTimestamp100ms(bool reverse_worker_completion) {
    VirtualWallClock wall(0);
    SimulationClock clock(&wall, 1, RationalTime(0, 1));
    MasterScheduler sched(&clock);
    sched.SetRecordExecutionLog(true);

    const RationalTime t100(1, 10);
    P02Outcome out;

    // Shared authoritative state updated strictly by stage order 01..11.
    struct CandidateCmd {
        uint32_t authority_gen = 0;
        float brake = 0.0f;
    };
    std::vector<CandidateCmd> candidate_cmds;
    bool contact_committed = false;
    std::string signal_state = "RED";
    uint32_t active_authority_gen = 1;
    uint64_t boundary_version = 0;
    bool forward_stage_ran = false;

    // Launch worker threads that submit same-timestamp events in either forward or reversed order.
    struct WorkerSpec {
        int delay_ms;
        ExecutionPhase stage;
        uint64_t task_id;
        uint64_t intra_seq;
        std::string label;
        TaskCallback cb;
    };

    std::vector<WorkerSpec> specs;
    // Stage 01: Stale cmd (gen=1) and valid cmd (gen=2)
    specs.push_back({1, ExecutionPhase::k01_InputFiltering, 10, 0, "stale_cmd",
                     [&](const TaskContext&) { candidate_cmds.push_back({1, 0.2f}); }});
    specs.push_back({2, ExecutionPhase::k01_InputFiltering, 10, 1, "new_cmd",
                     [&](const TaskContext&) { candidate_cmds.push_back({2, 0.8f}); }});
    // Stage 02: Motion integration
    specs.push_back({3, ExecutionPhase::k02_MotionIntegration, 20, 0, "motion_integrate",
                     [&](const TaskContext&) {}});
    // Stage 03: Contact solving
    specs.push_back({4, ExecutionPhase::k03_ContactSolving, 30, 0, "contact_solve",
                     [&](const TaskContext&) {}});
    // Stage 04: Authoritative commit
    specs.push_back({5, ExecutionPhase::k04_AuthoritativeCommit, 40, 0, "auth_commit",
                     [&](const TaskContext&) { contact_committed = true; }});
    // Stage 05: External & Env events (traffic signal RED -> GREEN)
    specs.push_back({6, ExecutionPhase::k05_ExternalAndEnvEvents, 50, 0, "signal_switch",
                     [&](const TaskContext&) { signal_state = "GREEN"; }});
    // Stage 06: Scenario & Arbitration (sees contact + new signal, triggers takeover gen=2)
    specs.push_back({7, ExecutionPhase::k06_ScenarioAndArbitration, 60, 0, "scenario_takeover",
                     [&](const TaskContext& ctx) {
                         out.scenario_saw_contact = contact_committed;
                         out.scenario_saw_green_signal = (signal_state == "GREEN");
                         if (contact_committed && signal_state == "GREEN") {
                             active_authority_gen = 2;  // Takeover invalidates gen=1!
                         }
                         // Non-reentrancy checks: inserting into Stage 02 or Stage 06 at same t MUST fail.
                         SimErrorCode err_past = SimErrorCode::kOk;
                         auto h_past = sched.ScheduleAt(ctx.logical_time,
                                                        ExecutionPhase::k02_MotionIntegration,
                                                        999, nullptr, 0, "bad_past", &err_past);
                         out.reentrant_past_stage_rejected =
                             (!h_past.IsValid() && err_past == SimErrorCode::kCausalDependency);

                         SimErrorCode err_same = SimErrorCode::kOk;
                         auto h_same = sched.ScheduleAt(ctx.logical_time,
                                                        ExecutionPhase::k06_ScenarioAndArbitration,
                                                        998, nullptr, 0, "bad_same", &err_same);
                         out.reentrant_same_stage_rejected =
                             (!h_same.IsValid() && err_same == SimErrorCode::kCausalDependency);

                         // Scheduling into a LATER stage (Stage 08) at same t is allowed!
                         SimErrorCode err_fwd = SimErrorCode::kOk;
                         auto h_fwd = sched.ScheduleAt(
                             ctx.logical_time, ExecutionPhase::k08_StructuralChanges, 81,
                             [&](const TaskContext&) { forward_stage_ran = true; },
                             0, "spawn_from_scenario", &err_fwd);
                         out.forward_stage_accepted =
                             (h_fwd.IsValid() && err_fwd == SimErrorCode::kOk);
                     }});
    // Stage 07: Control latching (reject stale gen=1, latch only gen=2)
    specs.push_back({8, ExecutionPhase::k07_ControlLatching, 70, 0, "control_latch",
                     [&](const TaskContext&) {
                         for (const auto& cmd : candidate_cmds) {
                             if (cmd.authority_gen < active_authority_gen) {
                                 continue;  // Reject stale command!
                             }
                             if (cmd.authority_gen == 1) out.stale_cmd_latched = true;
                             out.latched_authority_gen = cmd.authority_gen;
                             out.latched_brake = cmd.brake;
                         }
                     }});
    // Stage 08: Structural changes
    specs.push_back({9, ExecutionPhase::k08_StructuralChanges, 80, 0, "structural_change",
                     [&](const TaskContext&) {}});
    // Stage 09: History & Snapshot
    specs.push_back({10, ExecutionPhase::k09_HistoryAndSnapshot, 90, 0, "publish_snapshot",
                     [&](const TaskContext&) { boundary_version = 1001; }});
    // Stage 10: Chassis & Camera sampling (both must observe boundary_version == 1001)
    specs.push_back({11, ExecutionPhase::k10_SensorTasks, 100, 0, "chassis_sample",
                     [&](const TaskContext&) { out.chassis_boundary_version = boundary_version; }});
    specs.push_back({12, ExecutionPhase::k10_SensorTasks, 101, 0, "camera_sample",
                     [&](const TaskContext&) { out.camera_boundary_version = boundary_version; }});
    // Stage 11: Output & Notification
    specs.push_back({13, ExecutionPhase::k11_OutputAndNotification, 110, 0, "output_notify",
                     [&](const TaskContext&) {}});

    std::vector<std::thread> workers;
    workers.reserve(specs.size());
    for (size_t i = 0; i < specs.size(); ++i) {
        int delay = reverse_worker_completion
                        ? static_cast<int>(specs.size() - i)
                        : static_cast<int>(i + 1);
        workers.emplace_back([&, i, delay]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(delay));
            sched.SubmitThreadSafeEvent(t100, specs[i].stage, specs[i].task_id,
                                        specs[i].cb, specs[i].intra_seq, specs[i].label);
        });
    }
    for (auto& w : workers) w.join();

    BatchResult br = sched.RunNextBatch();
    EXPECT_TRUE(br.executed);
    EXPECT_EQ(br.batch_time, t100);
    EXPECT_TRUE(forward_stage_ran);
    out.commit_log = sched.ExecutionLog();
    return out;
}

TEST(MasterSchedulerTest, P0_2_SameTimestamp11StageOrderInvariance) {
    P02Outcome fwd = RunP02SameTimestamp100ms(/*reverse_worker_completion=*/false);
    P02Outcome rev = RunP02SameTimestamp100ms(/*reverse_worker_completion=*/true);

    for (const auto* o : {&fwd, &rev}) {
        EXPECT_TRUE(o->scenario_saw_contact);
        EXPECT_TRUE(o->scenario_saw_green_signal);
        EXPECT_FALSE(o->stale_cmd_latched);
        EXPECT_EQ(o->latched_authority_gen, 2u);
        EXPECT_FLOAT_EQ(o->latched_brake, 0.8f);
        EXPECT_EQ(o->chassis_boundary_version, 1001u);
        EXPECT_EQ(o->camera_boundary_version, 1001u);
        EXPECT_TRUE(o->reentrant_past_stage_rejected);
        EXPECT_TRUE(o->reentrant_same_stage_rejected);
        EXPECT_TRUE(o->forward_stage_accepted);

        // Verify stages in commit log are monotonically non-decreasing 01..11.
        ASSERT_FALSE(o->commit_log.empty());
        uint8_t prev_stage = 0;
        for (const auto& entry : o->commit_log) {
            uint8_t s = static_cast<uint8_t>(entry.stage);
            EXPECT_GE(s, prev_stage);
            prev_stage = s;
        }
        EXPECT_EQ(prev_stage, 11u);
    }

    // Reversed worker thread completion order produces IDENTICAL commit logs!
    ASSERT_EQ(fwd.commit_log.size(), rev.commit_log.size());
    for (size_t i = 0; i < fwd.commit_log.size(); ++i) {
        EXPECT_EQ(fwd.commit_log[i].logical_time, rev.commit_log[i].logical_time);
        EXPECT_EQ(fwd.commit_log[i].stage, rev.commit_log[i].stage);
        EXPECT_EQ(fwd.commit_log[i].stable_task_id, rev.commit_log[i].stable_task_id);
        EXPECT_EQ(fwd.commit_log[i].intra_task_seq, rev.commit_log[i].intra_task_seq);
        EXPECT_EQ(fwd.commit_log[i].label, rev.commit_log[i].label);
    }
}

// ============================================================================
// 7. Cross-Step Acquisition State Machine: LiDAR, Rolling Shutter, USS, Discard, Checkpoint
// ============================================================================
TEST(CrossStepAcquisitionTest, Lidar3StepRollingShutterUssDiscardAndCheckpoint) {
    CrossStepAcquisitionManager mgr;

    AcquisitionDeviceConfig lidar;
    lidar.device_id = "lidar_top";
    lidar.kind = AcquisitionKind::kSpinningLidar;
    lidar.rate_p = 10;
    lidar.rate_q = 1;
    lidar.subsamples_per_window = 360;
    lidar.span_value = 360.0;
    ASSERT_EQ(mgr.RegisterDevice(lidar, 1), SimErrorCode::kOk);

    AcquisitionDeviceConfig rolling;
    rolling.device_id = "cam_rolling";
    rolling.kind = AcquisitionKind::kRollingShutterCamera;
    rolling.rate_p = 30;
    rolling.rate_q = 1;
    rolling.subsamples_per_window = 100;
    rolling.span_value = 100.0;
    rolling.active_window_duration = RationalTime(1, 100);  // 10 ms exposure inside 33.33 ms
    ASSERT_EQ(mgr.RegisterDevice(rolling, 1), SimErrorCode::kOk);

    AcquisitionDeviceConfig uss;
    uss.device_id = "uss_front";
    uss.kind = AcquisitionKind::kUltrasonicWindow;
    uss.rate_p = 20;
    uss.rate_q = 1;
    uss.subsamples_per_window = 20;
    uss.span_value = 0.020;
    uss.active_window_duration = RationalTime(2, 100);  // 20 ms receive window inside 50 ms
    ASSERT_EQ(mgr.RegisterDevice(uss, 1), SimErrorCode::kOk);

    // Step 1: (0, 1/30 s] => LiDAR collects 120 deg (Collecting), Rolling & USS complete window 1.
    auto c1 = mgr.AdvanceInterval(RationalTime(0, 1), RationalTime(1, 30), 10);
    auto lidar_s1 = mgr.GetActiveInstance("lidar_top");
    ASSERT_TRUE(lidar_s1.has_value());
    EXPECT_EQ(lidar_s1->state, AcquisitionState::kCollecting);
    EXPECT_EQ(lidar_s1->acq_seq, 1u);
    EXPECT_EQ(lidar_s1->collected_subsamples.size(), 120u);
    EXPECT_NEAR(lidar_s1->accumulated_fraction, 1.0 / 3.0, 1e-6);

    bool saw_rolling_1 = false, saw_uss_1 = false, saw_lidar_1 = false;
    for (const auto& inst : c1) {
        if (inst.device_id == "cam_rolling") saw_rolling_1 = (inst.state == AcquisitionState::kComplete);
        if (inst.device_id == "uss_front") saw_uss_1 = (inst.state == AcquisitionState::kComplete);
        if (inst.device_id == "lidar_top") saw_lidar_1 = true;
    }
    EXPECT_TRUE(saw_rolling_1);
    EXPECT_TRUE(saw_uss_1);
    EXPECT_FALSE(saw_lidar_1);

    // Dynamic subscription mid-revolution (at 1/30 s): first complete scan for new subscriber is seq=2!
    EXPECT_EQ(mgr.FirstCompleteSeqAfter("lidar_top", RationalTime(1, 30)), 2u);

    // Step 2: (1/30 s, 2/30 s] => LiDAR collects another 120 deg -> 240 deg (still Collecting).
    mgr.AdvanceInterval(RationalTime(1, 30), RationalTime(2, 30), 20);
    auto lidar_s2 = mgr.GetActiveInstance("lidar_top");
    ASSERT_TRUE(lidar_s2.has_value());
    EXPECT_EQ(lidar_s2->state, AcquisitionState::kCollecting);
    EXPECT_EQ(lidar_s2->collected_subsamples.size(), 240u);
    EXPECT_NEAR(lidar_s2->accumulated_fraction, 2.0 / 3.0, 1e-6);

    // Checkpoint mid-scan and restore into a new manager (new run_batch = 2).
    nlohmann::json saved = mgr.SerializeToJson();
    CrossStepAcquisitionManager restored;
    ASSERT_TRUE(restored.DeserializeFromJson(saved, 2));

    // Step 3: (2/30 s, 3/30 s = 1/10 s] => LiDAR completes 360 deg (seq = 1)!
    auto c3 = restored.AdvanceInterval(RationalTime(2, 30), RationalTime(1, 10), 30);
    bool lidar_done = false;
    for (const auto& inst : c3) {
        if (inst.device_id == "lidar_top") {
            lidar_done = true;
            EXPECT_EQ(inst.run_batch, 2u);
            EXPECT_EQ(inst.state, AcquisitionState::kComplete);
            EXPECT_EQ(inst.acq_seq, 1u);
            EXPECT_EQ(inst.collected_subsamples.size(), 360u);
            EXPECT_DOUBLE_EQ(inst.accumulated_fraction, 1.0);
            EXPECT_EQ(inst.window_start, RationalTime(0, 1));
            EXPECT_EQ(inst.window_end, RationalTime(1, 10));
        }
    }
    EXPECT_TRUE(lidar_done);

    // Advance partially into Window 2, then DiscardAll("stop") -> reports discarded reason.
    restored.AdvanceInterval(RationalTime(1, 10), RationalTime(4, 30), 40);
    auto discarded = restored.DiscardAll("stop");
    ASSERT_FALSE(discarded.empty());
    bool found_lidar_discard = false;
    for (const auto& d : discarded) {
        if (d.device_id == "lidar_top") {
            found_lidar_discard = true;
            EXPECT_EQ(d.state, AcquisitionState::kDiscarded);
            EXPECT_EQ(d.discard_reason, "stop");
            EXPECT_EQ(d.acq_seq, 2u);
        }
    }
    EXPECT_TRUE(found_lidar_discard);
}

// ============================================================================
// 8. P1-2: Full Lifecycle Operation Matrix + Warmup Isolation + Concurrency
// ============================================================================
TEST(LifecycleOperationMatrixTest, P1_2_FullOperationMatrixAndConcurrency) {
    VirtualWallClock wall(1000000LL);

    // Synchronization primitives to deterministically hold an in-flight step open.
    std::mutex gate_mu;
    std::condition_variable gate_cv;
    bool step_entered = false;
    bool allow_step_finish = false;
    bool hold_next_step = false;

    int warmup_runs = 0;
    int reset_init_runs = 0;
    int world_counter = 0;
    uint64_t rng_val_after_warmup = 0;
    int stop_batch_calls = 0;
    int cancel_inflight_calls = 0;
    bool fail_next_load = false;

    RuntimeHooks hooks;
    hooks.on_load_scene = [&](const EffectiveConfig&, RunBatchId) {
        if (fail_next_load) {
            return SimErrorCode::kMapAssetMissing;
        }
        return SimErrorCode::kOk;
    };
    hooks.on_warmup = [&](const EffectiveConfig&, RunBatchId) {
        ++warmup_runs;
        world_counter = 9999;  // Isolated warmup mutation!
        return SimErrorCode::kOk;
    };
    hooks.on_reset_initial_state = [&](RunBatchId) {
        ++reset_init_runs;
        world_counter = 0;  // Must be reset before formal ticks!
        return SimErrorCode::kOk;
    };
    hooks.on_execute_step = [&](const StepExecutionContext& ctx) {
        if (hold_next_step) {
            std::unique_lock<std::mutex> lk(gate_mu);
            step_entered = true;
            gate_cv.notify_all();
            gate_cv.wait(lk, [&]() {
                return allow_step_finish || ctx.cancel_requested->load(std::memory_order_acquire);
            });
            if (ctx.cancel_requested->load(std::memory_order_acquire)) {
                return SimErrorCode::kStepCancelled;
            }
        }
        auto adv = ctx.scheduler->Step();
        ++world_counter;
        return adv.code;
    };
    hooks.on_cancel_inflight = [&](RunBatchId, const std::string&) {
        ++cancel_inflight_calls;
        gate_cv.notify_all();
    };
    hooks.on_stop_batch = [&](RunBatchId, const std::string&) {
        ++stop_batch_calls;
    };

    LifecycleController lc(&wall, hooks);
    EXPECT_EQ(lc.State(), LifecycleState::kCreated);

    // Invalid state transitions before Initialize.
    EXPECT_EQ(lc.Start(), SimErrorCode::kInvalidState);
    EXPECT_EQ(lc.Pause().code, SimErrorCode::kInvalidState);
    EXPECT_EQ(lc.Step(1).code, SimErrorCode::kInvalidState);

    ASSERT_EQ(lc.Initialize(MakeSyncConfig(RationalTime(1, 30), 42)), SimErrorCode::kOk);
    EXPECT_EQ(lc.State(), LifecycleState::kInitialized);

    // LoadScene runs Warmup (mutating world_counter=9999) and resets initial state & RNG before Ready!
    ASSERT_EQ(lc.LoadScene(), SimErrorCode::kOk);
    EXPECT_EQ(lc.State(), LifecycleState::kReady);
    EXPECT_EQ(warmup_runs, 1);
    EXPECT_EQ(reset_init_runs, 1);
    EXPECT_EQ(world_counter, 0);
    EXPECT_EQ(lc.Clock().Now(), RationalTime(0, 1));
    rng_val_after_warmup = lc.RngManager().Derive("front", 1, 0).NextU64();
    EXPECT_EQ(rng_val_after_warmup, DeterministicRng(42, DeterministicRng::HashString("front"), 1, 0).NextU64());

    ASSERT_EQ(lc.Start(), SimErrorCode::kOk);
    EXPECT_EQ(lc.State(), LifecycleState::kRunning);

    // --- Test A: In-flight Step(1) encountering Step(2), idempotent Step(1), Checkpoint, and Pause ---
    hold_next_step = true;
    step_entered = false;
    allow_step_finish = false;

    StepResult step1_res;
    std::thread t_step1([&]() { step1_res = lc.Step(101); });

    {
        std::unique_lock<std::mutex> lk(gate_mu);
        gate_cv.wait(lk, [&]() { return step_entered; });
    }

    // Different request_id -> kStepInProgress.
    EXPECT_EQ(lc.Step(102).code, SimErrorCode::kStepInProgress);

    // Checkpoint during in-flight step -> kCheckpointBusy.
    CheckpointData busy_cp;
    EXPECT_EQ(lc.Checkpoint(&busy_cp), SimErrorCode::kCheckpointBusy);

    // Idempotent query with same request_id=101 waits and receives same result!
    StepResult step1_idem;
    std::thread t_idem([&]() { step1_idem = lc.Step(101); });

    // Pause blocks next auth, lets in-flight Step(101) finish, then enters Paused!
    PauseResult pause_res;
    std::thread t_pause([&]() { pause_res = lc.Pause(); });

    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    {
        std::lock_guard<std::mutex> lk(gate_mu);
        allow_step_finish = true;
        gate_cv.notify_all();
    }

    t_step1.join();
    t_idem.join();
    t_pause.join();

    EXPECT_EQ(step1_res.code, SimErrorCode::kOk);
    EXPECT_EQ(step1_res.committed_time, RationalTime(1, 30));
    EXPECT_EQ(step1_idem.code, SimErrorCode::kOk);
    EXPECT_TRUE(step1_idem.idempotent_hit);
    EXPECT_EQ(step1_idem.committed_time, RationalTime(1, 30));

    EXPECT_EQ(pause_res.code, SimErrorCode::kOk);
    EXPECT_EQ(pause_res.paused_time, RationalTime(1, 30));
    EXPECT_EQ(lc.State(), LifecycleState::kPaused);

    // Post-completion idempotent replay of request_id=101 returns cached hit without advancing time!
    StepResult cached_hit = lc.Step(101);
    EXPECT_EQ(cached_hit.code, SimErrorCode::kOk);
    EXPECT_TRUE(cached_hit.idempotent_hit);
    EXPECT_EQ(lc.Clock().Now(), RationalTime(1, 30));

    // Single-step in Paused (sync mode only) executes one step and returns to Paused!
    hold_next_step = false;
    StepResult single_step = lc.Step(103);
    EXPECT_EQ(single_step.code, SimErrorCode::kOk);
    EXPECT_EQ(single_step.committed_time, RationalTime(2, 30));
    EXPECT_EQ(lc.State(), LifecycleState::kPaused);

    // Pending callback blocks Checkpoint with kCheckpointBusy.
    lc.SetPendingCallbacks(1);
    EXPECT_EQ(lc.Checkpoint(&busy_cp), SimErrorCode::kCheckpointBusy);
    lc.SetPendingCallbacks(0);
    lc.MarkSafeBoundary(true);
    EXPECT_EQ(lc.Checkpoint(&busy_cp), SimErrorCode::kOk);

    ASSERT_EQ(lc.Resume(), SimErrorCode::kOk);
    EXPECT_EQ(lc.State(), LifecycleState::kRunning);

    // --- Test B: In-flight Step + pending Pause interrupted by Reset ---
    hold_next_step = true;
    step_entered = false;
    allow_step_finish = false;

    const RunBatchId batch_before_reset = lc.RunBatch();
    StepResult cancelled_step;
    std::thread t_step_reset([&]() { cancelled_step = lc.Step(201); });

    {
        std::unique_lock<std::mutex> lk(gate_mu);
        gate_cv.wait(lk, [&]() { return step_entered; });
    }

    PauseResult interrupted_pause;
    std::thread t_pause_int([&]() { interrupted_pause = lc.Pause(); });
    std::this_thread::sleep_for(std::chrono::milliseconds(15));

    // Reset interrupts pending Pause, cancels in-flight Step, increments run_batch, re-warms -> Ready!
    ASSERT_EQ(lc.Reset(), SimErrorCode::kOk);
    t_step_reset.join();
    t_pause_int.join();

    EXPECT_EQ(cancelled_step.code, SimErrorCode::kStepCancelled);
    EXPECT_TRUE(cancelled_step.was_cancelled);
    EXPECT_EQ(interrupted_pause.code, SimErrorCode::kStepCancelled);
    EXPECT_EQ(lc.RunBatch(), batch_before_reset + 1);
    EXPECT_EQ(lc.State(), LifecycleState::kReady);
    EXPECT_EQ(lc.Clock().Now(), RationalTime(0, 1));
    EXPECT_EQ(world_counter, 0);
    EXPECT_GE(cancel_inflight_calls, 1);

    // --- Test C: In-flight Step encountering Stop + idempotent Stop ---
    ASSERT_EQ(lc.Start(), SimErrorCode::kOk);
    hold_next_step = true;
    step_entered = false;
    allow_step_finish = false;

    StepResult stopped_step;
    std::thread t_step_stop([&]() { stopped_step = lc.Step(301); });
    {
        std::unique_lock<std::mutex> lk(gate_mu);
        gate_cv.wait(lk, [&]() { return step_entered; });
    }
    ASSERT_EQ(lc.Stop(), SimErrorCode::kOk);
    t_step_stop.join();

    EXPECT_EQ(stopped_step.code, SimErrorCode::kStepCancelled);
    EXPECT_EQ(lc.State(), LifecycleState::kStopped);
    // Repeated Stop is idempotent.
    EXPECT_EQ(lc.Stop(), SimErrorCode::kOk);
    EXPECT_EQ(lc.State(), LifecycleState::kStopped);

    // --- Test D: Reload failure never leaves half-loaded resources; valid Reload succeeds ---
    // Invalid config (conflicting step_period + tick_period) rejected cleanly.
    EffectiveConfig bad_cfg = MakeSyncConfig();
    bad_cfg.run.time.tick_period = RationalTime(1, 30);
    EXPECT_EQ(lc.Reload(bad_cfg), SimErrorCode::kTimeModeConflict);
    EXPECT_EQ(lc.State(), LifecycleState::kStopped);

    // Scene load failure during Reload cleans up and stays Stopped (no half-loaded resources).
    fail_next_load = true;
    EXPECT_EQ(lc.Reload(MakeRealTimeConfig(/*strict=*/false)), SimErrorCode::kMapAssetMissing);
    EXPECT_EQ(lc.State(), LifecycleState::kStopped);
    fail_next_load = false;

    // Valid Reload into non-strict RealTime succeeds -> Ready; Resume bumps pacing_version!
    const RunBatchId batch_before_reload = lc.RunBatch();
    ASSERT_EQ(lc.Reload(MakeRealTimeConfig(/*strict=*/false, RationalTime(1, 30))),
              SimErrorCode::kOk);
    EXPECT_EQ(lc.State(), LifecycleState::kReady);
    EXPECT_GT(lc.RunBatch(), batch_before_reload);
    ASSERT_EQ(lc.Start(), SimErrorCode::kOk);

    // Step in RealTime mode -> kModeMismatch (even in Paused!).
    EXPECT_EQ(lc.Step(401).code, SimErrorCode::kModeMismatch);
    ASSERT_EQ(lc.Pause().code, SimErrorCode::kOk);
    EXPECT_EQ(lc.Step(402).code, SimErrorCode::kModeMismatch);

    const uint64_t pv_before = lc.Clock().PacingVersion();
    wall.AdvanceByNs(500000000LL);  // 500 ms wall pause
    ASSERT_EQ(lc.Resume(), SimErrorCode::kOk);
    EXPECT_EQ(lc.Clock().PacingVersion(), pv_before + 1);

    // --- Test E: Error -> Recovery -> Stopped -> Destroyed ---
    ASSERT_EQ(lc.EnterError(SimErrorCode::kBufferPoolExhausted, "injected fault"),
              SimErrorCode::kOk);
    EXPECT_EQ(lc.State(), LifecycleState::kError);
    EXPECT_EQ(lc.LastErrorCode(), SimErrorCode::kBufferPoolExhausted);
    ASSERT_EQ(lc.BeginRecovery(), SimErrorCode::kOk);
    EXPECT_EQ(lc.State(), LifecycleState::kRecovery);
    ASSERT_EQ(lc.FinishRecovery(/*return_to_initialized=*/false), SimErrorCode::kOk);
    EXPECT_EQ(lc.State(), LifecycleState::kStopped);
    ASSERT_EQ(lc.Destroy(), SimErrorCode::kOk);
    EXPECT_EQ(lc.State(), LifecycleState::kDestroyed);
    EXPECT_EQ(lc.Start(), SimErrorCode::kInvalidState);
    EXPECT_EQ(lc.Step(500).code, SimErrorCode::kInvalidState);
}

// ============================================================================
// 9. Safe-Boundary Checkpoint Save/Restore Equivalence & ReplayLog Diffing
// ============================================================================
TEST(ReplayCheckpointTest, SafeBoundaryCheckpointEquivalenceAndReplayDiff) {
    auto setup_runtime = [](LifecycleController& lc,
                            double& ego_x,
                            RationalTime& last_lidar_t,
                            ReplayLog& log) {
        RuntimeHooks hooks;
        hooks.on_serialize_world_state = [&ego_x, &last_lidar_t](RunBatchId) {
            nlohmann::json j = {
                {"ego_x", ego_x},
                {"last_lidar_num", last_lidar_t.num},
                {"last_lidar_den", last_lidar_t.den},
            };
            return j.dump();
        };
        hooks.on_deserialize_world_state = [&ego_x, &last_lidar_t](RunBatchId, const std::string& blob) {
            nlohmann::json j = nlohmann::json::parse(blob);
            ego_x = j.at("ego_x").get<double>();
            last_lidar_t = RationalTime(j.at("last_lidar_num").get<int64_t>(),
                                        j.at("last_lidar_den").get<int64_t>());
            return SimErrorCode::kOk;
        };
        lc.SetHooks(hooks);

        ASSERT_EQ(lc.Initialize(MakeSyncConfig(RationalTime(1, 30), 777)), SimErrorCode::kOk);
        ASSERT_EQ(lc.LoadScene(), SimErrorCode::kOk);

        AcquisitionDeviceConfig lidar;
        lidar.device_id = "lidar";
        lidar.kind = AcquisitionKind::kSpinningLidar;
        lidar.rate_p = 10;
        lidar.rate_q = 1;
        lidar.subsamples_per_window = 360;
        lidar.span_value = 360.0;
        ASSERT_EQ(lc.Acquisitions().RegisterDevice(lidar, lc.RunBatch()), SimErrorCode::kOk);

        // 100 Hz Ego + 30 Hz Front Cam (with deterministic RNG noise) + 10 Hz LiDAR
        lc.Scheduler().RegisterPeriodic(
            100, 1, {0, 1}, ExecutionPhase::k04_AuthoritativeCommit, 1,
            [&](const TaskContext& ctx) {
                ego_x += 0.1;  // 10 m/s * 0.01 s
                ReplayRecord r;
                r.event_time = ctx.logical_time;
                r.stage = ctx.stage;
                r.actor = "ego";
                r.event_kind = "commit";
                r.discrete_fields["seq"] = std::to_string(ctx.occurrence_seq);
                r.continuous_fields["x_m"] = ego_x;
                log.RecordEvent(std::move(r));
            },
            PeriodicTaskCategory::kEgoDynamics, "ego");

        lc.Scheduler().RegisterPeriodic(
            30, 1, {0, 1}, ExecutionPhase::k10_SensorTasks, 2,
            [&](const TaskContext& ctx) {
                uint64_t stream_seq = 0;
                auto rng = lc.RngManager().NextForStream("front", &stream_seq);
                double noise = rng.NextUniform01();
                ReplayRecord r;
                r.event_time = ctx.logical_time;
                r.stage = ctx.stage;
                r.actor = "front";
                r.event_kind = "sample";
                r.discrete_fields["seq"] = std::to_string(stream_seq);
                r.continuous_fields["noise"] = noise;
                log.RecordEvent(std::move(r));
            },
            PeriodicTaskCategory::kPeriodicSensor, "front");

        lc.Scheduler().RegisterPeriodic(
            10, 1, {0, 1}, ExecutionPhase::k10_SensorTasks, 3,
            [&](const TaskContext& ctx) {
                auto done = lc.Acquisitions().AdvanceDevice("lidar", last_lidar_t, ctx.logical_time, 1);
                last_lidar_t = ctx.logical_time;
                for (const auto& scan : done) {
                    ReplayRecord r;
                    r.event_time = scan.window_end;
                    r.stage = ctx.stage;
                    r.actor = "lidar";
                    r.event_kind = "full_scan";
                    r.discrete_fields["acq_seq"] = std::to_string(scan.acq_seq);
                    r.discrete_fields["subsamples"] = std::to_string(scan.collected_subsamples.size());
                    log.RecordEvent(std::move(r));
                }
            },
            PeriodicTaskCategory::kPeriodicSensor, "lidar");
    };

    // Baseline uninterrupted 3-step run (0 -> 100 ms).
    VirtualWallClock wall_base(0);
    LifecycleController lc_base(&wall_base);
    double ego_x_base = 0.0;
    RationalTime last_lidar_base(0, 1);
    ReplayLog log_base;
    setup_runtime(lc_base, ego_x_base, last_lidar_base, log_base);
    ASSERT_EQ(lc_base.Start(), SimErrorCode::kOk);

    for (uint64_t s = 1; s <= 3; ++s) {
        auto r = lc_base.Step(s);
        ASSERT_EQ(r.code, SimErrorCode::kOk);
        if (r.committed_time > last_lidar_base) {
            lc_base.Acquisitions().AdvanceDevice("lidar", last_lidar_base, r.committed_time, s);
            last_lidar_base = r.committed_time;
        }
    }

    // Checkpointed run: run Steps 1..2 (0 -> 66.67 ms, mid-LiDAR scan 240 deg),
    // Pause, save Checkpoint (JSON + Binary round-trip), restore into fresh controller, run Step 3!
    VirtualWallClock wall_a(0);
    LifecycleController lc_a(&wall_a);
    double ego_x_a = 0.0;
    RationalTime last_lidar_a(0, 1);
    ReplayLog log_split;
    setup_runtime(lc_a, ego_x_a, last_lidar_a, log_split);
    ASSERT_EQ(lc_a.Start(), SimErrorCode::kOk);

    for (uint64_t s = 1; s <= 2; ++s) {
        auto r = lc_a.Step(s);
        ASSERT_EQ(r.code, SimErrorCode::kOk);
        if (r.committed_time > last_lidar_a) {
            lc_a.Acquisitions().AdvanceDevice("lidar", last_lidar_a, r.committed_time, s);
            last_lidar_a = r.committed_time;
        }
    }

    ASSERT_EQ(lc_a.Pause().code, SimErrorCode::kOk);
    CheckpointData cp;
    ASSERT_EQ(lc_a.Checkpoint(&cp), SimErrorCode::kOk);
    EXPECT_EQ(cp.logical_time, RationalTime(2, 30));

    // Verify JSON & Binary round-trips and checksum tamper detection.
    std::string json_err;
    auto cp_from_json = CheckpointData::FromJson(cp.ToJson(), &json_err);
    ASSERT_TRUE(cp_from_json.has_value()) << json_err;

    auto bin_bytes = cp_from_json->ToBinary();
    std::string bin_err;
    auto cp_from_bin = CheckpointData::FromBinary(bin_bytes, &bin_err);
    ASSERT_TRUE(cp_from_bin.has_value()) << bin_err;

    auto tampered = bin_bytes;
    tampered[20] ^= 0xFFu;
    EXPECT_FALSE(CheckpointData::FromBinary(tampered, &bin_err).has_value());

    // Restore into a brand-new controller (creates new run_batch) and run Step 3!
    VirtualWallClock wall_b(500000000LL);
    LifecycleController lc_b(&wall_b);
    double ego_x_b = 0.0;
    RationalTime last_lidar_b(0, 1);
    setup_runtime(lc_b, ego_x_b, last_lidar_b, log_split);

    ASSERT_EQ(lc_b.RestoreCheckpoint(*cp_from_bin), SimErrorCode::kOk);
    EXPECT_GT(lc_b.RunBatch(), cp_from_bin->run_batch);
    EXPECT_EQ(lc_b.Clock().Now(), RationalTime(2, 30));
    EXPECT_NEAR(ego_x_b, ego_x_a, 1e-9);

    ASSERT_EQ(lc_b.Start(), SimErrorCode::kOk);
    auto r3 = lc_b.Step(3);
    ASSERT_EQ(r3.code, SimErrorCode::kOk);
    EXPECT_EQ(r3.committed_time, RationalTime(1, 10));

    // Full 0..100 ms trajectory, RNG noise, and cross-step LiDAR completion MUST be identical!
    auto diff_ok = ReplayLog::Diff(log_base, log_split, 1e-9);
    EXPECT_TRUE(diff_ok.identical);
    EXPECT_EQ(diff_ok.records_compared, log_base.records.size());

    // ReplayLog JSON round-trip + first-divergence localization by (event_time, actor, field).
    auto log_roundtrip = ReplayLog::FromJson(log_base.ToJson());
    ASSERT_TRUE(log_roundtrip.has_value());
    EXPECT_TRUE(ReplayLog::Diff(log_base, *log_roundtrip, 1e-9).identical);

    ReplayLog mutated = log_base;
    size_t target_idx = 0;
    for (size_t i = 0; i < mutated.records.size(); ++i) {
        if (mutated.records[i].actor == "ego" &&
            mutated.records[i].event_time == RationalTime(1, 10)) {
            mutated.records[i].continuous_fields["x_m"] += 0.05;
            target_idx = i;
            break;
        }
    }
    auto diff_bad = ReplayLog::Diff(log_base, mutated, 1e-6);
    EXPECT_FALSE(diff_bad.identical);
    ASSERT_TRUE(diff_bad.first_divergence.has_value());
    EXPECT_EQ(diff_bad.first_divergence->record_index, target_idx);
    EXPECT_EQ(diff_bad.first_divergence->event_time, RationalTime(1, 10));
    EXPECT_EQ(diff_bad.first_divergence->actor, "ego");
    EXPECT_EQ(diff_bad.first_divergence->field, "x_m");
}

// ============================================================================
// 10. Fast Mode Mismatch, Non-Integer Step Period (1/25 s), Empty Step, Non-Zero Phase,
//     and YAML Config InitializeFromFile / ReloadFromFile
// ============================================================================
TEST(MasterSchedulerTest, NonIntegerStepEmptyStepNonZeroPhaseAndFastModeMismatch) {
    VirtualWallClock wall(0);
    SimulationClock clock(&wall, 1, RationalTime(0, 1));
    MasterScheduler sched(&clock);

    // Fast mode rejects Step() with kModeMismatch.
    ASSERT_EQ(sched.ConfigureStepping({SteppingMode::kFast, RationalTime(1, 30), std::nullopt, false, 0}),
              SimErrorCode::kOk);
    EXPECT_EQ(sched.Step().code, SimErrorCode::kModeMismatch);
    EXPECT_EQ(clock.Now(), RationalTime(0, 1));

    // Empty step in Synchronous mode advances clock cleanly without errors.
    ASSERT_EQ(sched.ConfigureStepping({SteppingMode::kSynchronous, RationalTime(1, 25), std::nullopt, false, 0}),
              SimErrorCode::kOk);
    auto empty_r = sched.Step();
    ASSERT_EQ(empty_r.code, SimErrorCode::kOk);
    EXPECT_EQ(empty_r.events_executed, 0u);
    EXPECT_EQ(clock.Now(), RationalTime(1, 25));

    // Non-zero phase (5 ms phase at 100 Hz => fires at 5, 15, 25, ... ms).
    clock.ResetForNewBatch(2, RationalTime(0, 1));
    sched.ResetForNewBatch(2, false);
    std::vector<RationalTime> fire_times;
    auto h = sched.RegisterPeriodic(
        100, 1, RationalTime(5, 1000), ExecutionPhase::k04_AuthoritativeCommit, 1,
        [&](const TaskContext& ctx) { fire_times.push_back(ctx.logical_time); },
        PeriodicTaskCategory::kEgoDynamics, "phased_ego");
    ASSERT_TRUE(h.IsValid());

    // Invalid phase >= period must be rejected with kInvalidFrequency.
    SimErrorCode bad_err = SimErrorCode::kOk;
    auto h_bad = sched.RegisterPeriodic(
        100, 1, RationalTime(10, 1000), ExecutionPhase::k04_AuthoritativeCommit, 2,
        nullptr, PeriodicTaskCategory::kEgoDynamics, "bad_phase", &bad_err);
    EXPECT_FALSE(h_bad.IsValid());
    EXPECT_EQ(bad_err, SimErrorCode::kInvalidFrequency);

    // 1/25 s (40 ms) step collects 5, 15, 25, 35 ms (4 occurrences).
    auto s1 = sched.Step();
    ASSERT_EQ(s1.code, SimErrorCode::kOk);
    ASSERT_EQ(fire_times.size(), 4u);
    EXPECT_EQ(fire_times[0], RationalTime(5, 1000));
    EXPECT_EQ(fire_times[1], RationalTime(15, 1000));
    EXPECT_EQ(fire_times[2], RationalTime(25, 1000));
    EXPECT_EQ(fire_times[3], RationalTime(35, 1000));

    // LifecycleController InitializeFromFile + ReloadFromFile (negative case preserves safe Stopped).
    VirtualWallClock wall_cfg(0);
    LifecycleController lc(&wall_cfg);
#ifdef GS_SOURCE_DIR
    const std::string run_yaml = std::string(GS_SOURCE_DIR) + "/docs/examples/run.yaml";
    const std::string missing_yaml = std::string(GS_SOURCE_DIR) + "/docs/examples/does_not_exist.yaml";
#else
    const std::string run_yaml = "docs/examples/run.yaml";
    const std::string missing_yaml = "docs/examples/does_not_exist.yaml";
#endif
    ASSERT_EQ(lc.InitializeFromFile(run_yaml), SimErrorCode::kOk);
    ASSERT_EQ(lc.LoadScene(), SimErrorCode::kOk);
    EXPECT_EQ(lc.State(), LifecycleState::kReady);
    EXPECT_TRUE(lc.Config().IsFrozen());
    EXPECT_EQ(lc.Config().run.time.mode, SteppingMode::kSynchronous);
    ASSERT_EQ(lc.Start(), SimErrorCode::kOk);

    // Reload from missing file safe-stops old batch and stays Stopped without half-loaded state.
    EXPECT_EQ(lc.ReloadFromFile(missing_yaml),
              SimErrorCode::kConfigReferenceMissing);
    EXPECT_EQ(lc.State(), LifecycleState::kStopped);

    // Reload into Fast mode rejects Step() with kModeMismatch.
    ASSERT_EQ(lc.Reload(MakeFastConfig()), SimErrorCode::kOk);
    ASSERT_EQ(lc.Start(), SimErrorCode::kOk);
    EXPECT_EQ(lc.Step(1).code, SimErrorCode::kModeMismatch);
}

// ============================================================================
// 11. Regression Tests: Pace-Before-Execute, Jitter Tolerance, Pause/Resume RTF
// ============================================================================
TEST(RealTimePacingTest, PaceBeforeExecuteJitterToleranceAndPauseResumeRtf) {
    VirtualWallClock wall(0);
    SimulationClock clock(&wall, 1, RationalTime(0, 1));
    MasterScheduler sched(&clock);

    SteppingConfig sc;
    sc.mode = SteppingMode::kRealTime;
    sc.tick_period = RationalTime(1, 10);  // 100 ms interval
    sc.strict = false;
    ASSERT_EQ(sched.ConfigureStepping(sc), SimErrorCode::kOk);

    std::vector<int64_t> observed_wall_ns;
    sched.ScheduleAt(RationalTime::FromMilliseconds(10), ExecutionPhase::k04_AuthoritativeCommit, 1,
                     [&](const TaskContext&) { observed_wall_ns.push_back(wall.NowNs()); });
    sched.ScheduleAt(RationalTime::FromMilliseconds(50), ExecutionPhase::k04_AuthoritativeCommit, 2,
                     [&](const TaskContext&) { observed_wall_ns.push_back(wall.NowNs()); });
    sched.ScheduleAt(RationalTime::FromMilliseconds(100), ExecutionPhase::k04_AuthoritativeCommit, 3,
                     [&](const TaskContext&) { observed_wall_ns.push_back(wall.NowNs()); });

    auto r = sched.RunAutoInterval();
    ASSERT_EQ(r.code, SimErrorCode::kOk);
    ASSERT_EQ(observed_wall_ns.size(), 3u);
    // Each batch must observe wall time ALREADY paced to its scheduled release time!
    EXPECT_EQ(observed_wall_ns[0], 10000000LL);
    EXPECT_EQ(observed_wall_ns[1], 50000000LL);
    EXPECT_EQ(observed_wall_ns[2], 100000000LL);

    // Minor wake jitter within default 100 us tolerance must NOT bump pacing_version or overload_count.
    const uint64_t pv_before_jitter = clock.PacingVersion();
    clock.AdvanceTo(RationalTime::FromMilliseconds(200));
    wall.SetNowNs(200050000LL);  // 50 us late (< 100 us jitter tolerance)
    auto jitter_res = clock.PaceTo(RationalTime::FromMilliseconds(200), /*strict=*/false);
    EXPECT_FALSE(jitter_res.overloaded);
    EXPECT_EQ(jitter_res.wake_jitter_ns, 50000LL);
    EXPECT_EQ(clock.PacingOffsetNs(), 0LL);
    EXPECT_EQ(clock.PacingVersion(), pv_before_jitter);
    EXPECT_EQ(clock.OverloadCount(), 0u);

    // Genuine 5 ms overload bumps S and pacing_version.
    clock.AdvanceTo(RationalTime::FromMilliseconds(300));
    wall.SetNowNs(305000000LL);
    auto ov_res = clock.PaceTo(RationalTime::FromMilliseconds(300), /*strict=*/false);
    EXPECT_TRUE(ov_res.overloaded);
    EXPECT_EQ(clock.PacingOffsetNs(), 5000000LL);
    EXPECT_EQ(clock.PacingVersion(), pv_before_jitter + 1);

    // Pause for 500 ms and resume: S must be PRESERVED and paused duration excluded from RTF!
    clock.MarkPaused();
    wall.AdvanceByNs(500000000LL);
    clock.ReanchorForResume();
    EXPECT_EQ(clock.PacingOffsetNs(), 5000000LL);
    EXPECT_EQ(clock.TotalPausedWallNs(), 500000000LL);
    EXPECT_EQ(clock.PacingVersion(), pv_before_jitter + 2);
    // Active elapsed wall = 305 ms, sim = 300 ms => RTF = 300/305 (~0.9836), NOT 300/805!
    EXPECT_NEAR(clock.RealTimeFactor(), 300.0 / 305.0, 1e-4);
}

// ============================================================================
// 12. Regression Tests: clamp_end, External Rejects, WaitingTable, One-Shot Checkpoint
// ============================================================================
TEST(MasterSchedulerTest, ClampEndNoDriftExternalRejectionWaitingTableAndCheckpointOneshot) {
    VirtualWallClock wall(0);
    SimulationClock clock(&wall, 1, RationalTime(0, 1));
    MasterScheduler sched(&clock);

    SteppingConfig sc;
    sc.mode = SteppingMode::kFast;
    sc.tick_period = RationalTime(1, 10);  // 100 ms
    ASSERT_EQ(sched.ConfigureStepping(sc), SimErrorCode::kOk);

    // Clamping before full interval boundary must NOT increment auto_interval_index_.
    auto clamped = sched.RunAutoInterval(RationalTime(1, 20));  // 50 ms < 100 ms
    ASSERT_EQ(clamped.code, SimErrorCode::kOk);
    EXPECT_EQ(clock.Now(), RationalTime(1, 20));
    EXPECT_EQ(sched.AutoIntervalIndex(), 0u);

    // Next unclamped interval reaches the full 100 ms boundary and increments index to 1.
    auto full = sched.RunAutoInterval();
    ASSERT_EQ(full.code, SimErrorCode::kOk);
    EXPECT_EQ(clock.Now(), RationalTime(1, 10));
    EXPECT_EQ(sched.AutoIntervalIndex(), 1u);

    // External submission in the past must NOT be silently discarded: record rejection diagnostics.
    sched.SubmitThreadSafeEvent(RationalTime(1, 20), ExecutionPhase::k05_ExternalAndEnvEvents,
                                99, nullptr, 0, "stale_external");
    (void)sched.PeekNextEventTime();
    EXPECT_EQ(sched.RejectedExternalSubmissionCount(), 1u);
    ASSERT_EQ(sched.RejectedExternalSubmissions().size(), 1u);
    EXPECT_EQ(sched.RejectedExternalSubmissions()[0].error, SimErrorCode::kCausalDependency);
    EXPECT_EQ(sched.RejectedExternalSubmissions()[0].label, "stale_external");

    // Interpolation WaitingTable: register, resume matching entity/time, cancel remaining on Reset.
    int resumed_e7_40 = 0;
    int cancelled_e7_80 = 0;
    int cancelled_e8_40 = 0;
    sched.RegisterWaitingForFutureState(
        EntityId{7, 1}, RationalTime::FromMilliseconds(40),
        [&](bool resumed) { if (resumed) ++resumed_e7_40; }, "w1");
    sched.RegisterWaitingForFutureState(
        EntityId{7, 1}, RationalTime::FromMilliseconds(80),
        [&](bool resumed) { if (!resumed) ++cancelled_e7_80; }, "w2");
    sched.RegisterWaitingForFutureState(
        EntityId{8, 1}, RationalTime::FromMilliseconds(40),
        [&](bool resumed) { if (!resumed) ++cancelled_e8_40; }, "w3");
    EXPECT_EQ(sched.GetWaitingTable().PendingCount(), 3u);

    EXPECT_EQ(sched.NotifyEntityStateCommitted(EntityId{7, 1}, RationalTime::FromMilliseconds(50)), 1u);
    EXPECT_EQ(resumed_e7_40, 1);
    EXPECT_EQ(sched.GetWaitingTable().PendingCount(), 2u);

    sched.ResetForNewBatch(2, false);
    EXPECT_EQ(cancelled_e7_80, 1);
    EXPECT_EQ(cancelled_e8_40, 1);
    EXPECT_TRUE(sched.GetWaitingTable().Empty());

    // Checkpoint persists auto_interval_index and pending one-shots, and rejects task ID mismatch.
    clock.ResetForNewBatch(3, RationalTime(0, 1));
    sched.ResetForNewBatch(3, false);
    sched.RegisterPeriodic(10, 1, RationalTime(0, 1), ExecutionPhase::k04_AuthoritativeCommit,
                           11, nullptr, PeriodicTaskCategory::kEgoDynamics, "ego10");
    sched.ScheduleAt(RationalTime(1, 1), ExecutionPhase::k05_ExternalAndEnvEvents,
                     777, nullptr, 3, "late_oneshot");
    ASSERT_EQ(sched.RunAutoInterval().code, SimErrorCode::kOk);
    EXPECT_EQ(sched.AutoIntervalIndex(), 1u);

    CheckpointData cp;
    cp.run_batch = 3;
    cp.logical_time = clock.Now();
    cp.logical_origin = clock.LogicalOrigin();
    cp.step_index = sched.StepIndex();
    cp.auto_interval_index = sched.AutoIntervalIndex();
    cp.periodic_tasks = sched.ExportPeriodicTasks();
    cp.pending_oneshot_events = sched.ExportPendingOneShotEvents();
    ASSERT_EQ(cp.pending_oneshot_events.size(), 1u);
    EXPECT_EQ(cp.pending_oneshot_events[0].label, "late_oneshot");

    auto cp_rt = CheckpointData::FromJson(cp.ToJson());
    ASSERT_TRUE(cp_rt.has_value());
    EXPECT_EQ(cp_rt->auto_interval_index, 1u);
    ASSERT_EQ(cp_rt->pending_oneshot_events.size(), 1u);

    // Mismatched registered periodic task ID -> RestorePeriodicTaskSeqs returns false.
    VirtualWallClock wall_bad(0);
    SimulationClock clock_bad(&wall_bad, 4, RationalTime(0, 1));
    MasterScheduler sched_bad(&clock_bad);
    sched_bad.RegisterPeriodic(10, 1, RationalTime(0, 1), ExecutionPhase::k04_AuthoritativeCommit,
                               99 /*wrong id*/, nullptr, PeriodicTaskCategory::kEgoDynamics, "other");
    EXPECT_FALSE(sched_bad.RestorePeriodicTaskSeqs(cp_rt->periodic_tasks, cp_rt->step_index,
                                                   cp_rt->auto_interval_index,
                                                   cp_rt->pending_oneshot_events));

    // Matching periodic task ID + one-shot resolver restores index & executes one-shot!
    VirtualWallClock wall_ok(0);
    SimulationClock clock_ok(&wall_ok, 5, RationalTime(0, 1));
    MasterScheduler sched_ok(&clock_ok);
    ASSERT_EQ(sched_ok.ConfigureStepping(sc), SimErrorCode::kOk);
    sched_ok.RegisterPeriodic(10, 1, RationalTime(0, 1), ExecutionPhase::k04_AuthoritativeCommit,
                              11, nullptr, PeriodicTaskCategory::kEgoDynamics, "ego10");
    clock_ok.RestoreFromCheckpoint(5, cp_rt->logical_time, cp_rt->logical_origin);

    bool oneshot_ran = false;
    ASSERT_TRUE(sched_ok.RestorePeriodicTaskSeqs(
        cp_rt->periodic_tasks, cp_rt->step_index, cp_rt->auto_interval_index,
        cp_rt->pending_oneshot_events,
        [&](const OneShotEventSnapshot& os) -> TaskCallback {
            if (os.stable_task_id == 777 && os.label == "late_oneshot") {
                return [&](const TaskContext&) { oneshot_ran = true; };
            }
            return nullptr;
        }));
    EXPECT_EQ(sched_ok.AutoIntervalIndex(), 1u);
    ASSERT_EQ(sched_ok.RunUntil(RationalTime(1, 1)).code, SimErrorCode::kOk);
    EXPECT_TRUE(oneshot_ran);
}

// ============================================================================
// 13. Regression Test: Non-Contiguous Cross-Step Acquisition Indexing
// ============================================================================
TEST(CrossStepAcquisitionTest, NonContiguousAndOverlappingIntervalsNoDuplicateSubsamples) {
    CrossStepAcquisitionManager mgr;
    AcquisitionDeviceConfig cfg;
    cfg.device_id = "lidar_noncontig";
    cfg.kind = AcquisitionKind::kSpinningLidar;
    cfg.rate_p = 10;
    cfg.rate_q = 1;
    cfg.subsamples_per_window = 100;  // 1 ms per subsample
    cfg.span_value = 360.0;
    ASSERT_EQ(mgr.RegisterDevice(cfg, 1), SimErrorCode::kOk);

    // (0, 10 ms] -> indices 0..9
    mgr.AdvanceDevice("lidar_noncontig", RationalTime(0, 1), RationalTime::FromMilliseconds(10), 1);
    auto inst1 = mgr.GetActiveInstance("lidar_noncontig");
    ASSERT_TRUE(inst1.has_value());
    EXPECT_EQ(inst1->collected_subsamples.size(), 10u);
    EXPECT_EQ(inst1->next_subsample_index, 10u);

    // Skip (10 ms, 20 ms], advance (20 ms, 30 ms] -> indices 20..29 (10 new)
    mgr.AdvanceDevice("lidar_noncontig", RationalTime::FromMilliseconds(20),
                      RationalTime::FromMilliseconds(30), 2);
    auto inst2 = mgr.GetActiveInstance("lidar_noncontig");
    ASSERT_TRUE(inst2.has_value());
    EXPECT_EQ(inst2->collected_subsamples.size(), 20u);
    EXPECT_EQ(inst2->next_subsample_index, 30u);

    // Overlapping (25 ms, 35 ms] -> only indices 30..34 (5 new), zero duplicates of 25..29!
    mgr.AdvanceDevice("lidar_noncontig", RationalTime::FromMilliseconds(25),
                      RationalTime::FromMilliseconds(35), 3);
    auto inst3 = mgr.GetActiveInstance("lidar_noncontig");
    ASSERT_TRUE(inst3.has_value());
    EXPECT_EQ(inst3->collected_subsamples.size(), 25u);
    EXPECT_EQ(inst3->next_subsample_index, 35u);
    for (size_t i = 1; i < inst3->collected_subsamples.size(); ++i) {
        EXPECT_GT(inst3->collected_subsamples[i].index_in_window,
                  inst3->collected_subsamples[i - 1].index_in_window);
    }
}

// ============================================================================
// 14. Regression Tests: Lifecycle Concurrent Stop during Reset, Pause Gating,
//     Step Error Clears pause_pending, step_timeout_ms, Config Hash & Warmup Hook
// ============================================================================
TEST(LifecycleOperationMatrixTest,
     ConcurrentStopDuringResetPendingCallbackPauseStepTimeoutAndConfigHashCheck) {
    VirtualWallClock wall(0);
    std::mutex mu;
    std::condition_variable cv;
    bool in_stop_hook = false;
    bool release_stop_hook = false;
    bool fail_step = false;
    int sleep_step_ms = 0;
    int post_restore_warmup_calls = 0;

    RuntimeHooks hooks;
    hooks.on_stop_batch = [&](RunBatchId, const std::string& reason) {
        if (reason == "reset") {
            std::unique_lock<std::mutex> lk(mu);
            in_stop_hook = true;
            cv.notify_all();
            cv.wait(lk, [&]() { return release_stop_hook; });
        }
    };
    hooks.on_execute_step = [&](const StepExecutionContext& ctx) {
        if (sleep_step_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(sleep_step_ms));
        }
        if (fail_step) {
            return SimErrorCode::kBufferPoolExhausted;
        }
        return ctx.scheduler->Step().code;
    };
    hooks.on_post_restore_warmup = [&](const EffectiveConfig&, RunBatchId) {
        ++post_restore_warmup_calls;
        return SimErrorCode::kOk;
    };

    LifecycleController lc(&wall, hooks);
    EffectiveConfig cfg = MakeSyncConfig(RationalTime(1, 30), 42);
    cfg.run.time.step_timeout_ms = 25;
    ASSERT_EQ(lc.Initialize(cfg), SimErrorCode::kOk);
    ASSERT_EQ(lc.LoadScene(), SimErrorCode::kOk);
    ASSERT_EQ(lc.Start(), SimErrorCode::kOk);

    // 1. Concurrent Stop() while Reset() is inside kStopping -> must NOT deadlock!
    SimErrorCode reset_rc = SimErrorCode::kInvalidState;
    SimErrorCode stop_rc = SimErrorCode::kInvalidState;
    std::thread t_reset([&]() { reset_rc = lc.Reset(); });
    {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&]() { return in_stop_hook; });
    }
    std::thread t_stop([&]() { stop_rc = lc.Stop(); });
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    {
        std::lock_guard<std::mutex> lk(mu);
        release_stop_hook = true;
        cv.notify_all();
    }
    t_reset.join();
    t_stop.join();
    EXPECT_EQ(reset_rc, SimErrorCode::kOk);
    EXPECT_EQ(lc.State(), LifecycleState::kReady);
    EXPECT_TRUE(stop_rc == SimErrorCode::kOk || stop_rc == SimErrorCode::kInvalidState);

    ASSERT_EQ(lc.Start(), SimErrorCode::kOk);

    // 2. Pause() is gated on pending_callbacks_ == 0.
    lc.SetPendingCallbacks(1);
    PauseResult gated_pause;
    std::thread t_pause([&]() { gated_pause = lc.Pause(); });
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    // New Step must be blocked while Pause is pending.
    EXPECT_EQ(lc.Step(10).code, SimErrorCode::kInvalidState);
    lc.SetPendingCallbacks(0);
    t_pause.join();
    EXPECT_EQ(gated_pause.code, SimErrorCode::kOk);
    EXPECT_EQ(lc.State(), LifecycleState::kPaused);
    ASSERT_EQ(lc.Resume(), SimErrorCode::kOk);

    // 3. Step() returning an error clears pause_pending_ so subsequent Steps are not wedged.
    fail_step = true;
    auto err_step = lc.Step(20);
    EXPECT_EQ(err_step.code, SimErrorCode::kBufferPoolExhausted);
    fail_step = false;
    auto ok_step = lc.Step(21);
    EXPECT_EQ(ok_step.code, SimErrorCode::kOk);

    // 4. step_timeout_ms deadline check returns kDeliveryAckTimeout when exceeded.
    sleep_step_ms = 45;  // > 25 ms step_timeout_ms
    auto timeout_step = lc.Step(22);
    EXPECT_EQ(timeout_step.code, SimErrorCode::kDeliveryAckTimeout);
    sleep_step_ms = 0;

    // 5. RestoreCheckpoint validates config_hash and invokes on_post_restore_warmup.
    ASSERT_EQ(lc.Pause().code, SimErrorCode::kOk);
    CheckpointData cp;
    ASSERT_EQ(lc.Checkpoint(&cp), SimErrorCode::kOk);

    CheckpointData bad_hash_cp = cp;
    bad_hash_cp.config_hash = "wrong_config_hash";
    EXPECT_EQ(lc.RestoreCheckpoint(bad_hash_cp), SimErrorCode::kInvalidArgument);

    EXPECT_EQ(lc.RestoreCheckpoint(cp), SimErrorCode::kOk);
    EXPECT_EQ(post_restore_warmup_calls, 1);

    // 6. Sync Resume clears clock paused state and WaitingTable callback on Stop does not deadlock.
    EXPECT_EQ(lc.State(), LifecycleState::kPaused);
    ASSERT_EQ(lc.Resume(), SimErrorCode::kOk);
    EXPECT_FALSE(lc.Clock().IsPaused());

    bool callback_ran = false;
    LifecycleState observed_state = LifecycleState::kCreated;
    lc.Scheduler().RegisterWaitingForFutureState(
        EntityId{99}, RationalTime(10, 1),
        [&](bool resumed) {
            EXPECT_FALSE(resumed);
            observed_state = lc.State();
            callback_ran = true;
        },
        "stop_deadlock_check");
    ASSERT_EQ(lc.Stop(), SimErrorCode::kOk);
    EXPECT_TRUE(callback_ran);
    EXPECT_EQ(observed_state, LifecycleState::kStopping);
}

TEST(MasterSchedulerTest, ExternalEventWakeDoesNotTriggerSpuriousStepCancelled) {
    VirtualWallClock wall(0);
    SimulationClock clock(&wall, 1, RationalTime(0, 1));
    MasterScheduler sched(&clock);

    SteppingConfig cfg;
    cfg.mode = SteppingMode::kRealTime;
    cfg.strict = false;
    cfg.tick_period = RationalTime(1, 10);  // 100 ms
    ASSERT_EQ(sched.ConfigureStepping(cfg), SimErrorCode::kOk);

    int later_ev_ran = 0;
    // Pre-arm a non-cancel wakeup (simulating an external submission with t >= target_t waking PaceTo).
    sched.SubmitThreadSafeEvent(
        RationalTime(1, 10), ExecutionPhase::k05_ExternalAndEnvEvents, 500,
        [&](const TaskContext&) { ++later_ev_ran; });
    sched.WakeUp();

    auto res = sched.RunAutoInterval();
    EXPECT_EQ(res.code, SimErrorCode::kOk);
    EXPECT_EQ(later_ev_ran, 1);
    EXPECT_EQ(clock.Now(), RationalTime(1, 10));

    // Explicit RequestCancel MUST return kStepCancelled.
    sched.RequestCancel();
    auto cancelled = sched.RunAutoInterval();
    EXPECT_EQ(cancelled.code, SimErrorCode::kStepCancelled);

    // Subsequent RunAutoInterval after consuming cancel succeeds cleanly.
    auto next_res = sched.RunAutoInterval();
    EXPECT_EQ(next_res.code, SimErrorCode::kOk);
}

TEST(ReplayCheckpointTest, SchedulerCheckpointNamedOneShotsAndReplayLogRingVerify) {
    struct SimCounters {
        int periodic_ticks = 0;
        int weather_events = 0;
        int signal_events = 0;
        ReplayLog replay;
    };

    auto configure_scheduler = [](MasterScheduler& sched, SimCounters& c) {
        SteppingConfig cfg;
        cfg.mode = SteppingMode::kSynchronous;
        cfg.step_period = RationalTime(1, 20);  // 50 ms
        EXPECT_EQ(sched.ConfigureStepping(cfg), SimErrorCode::kOk);

        // Register re-bindable named one-shot callbacks.
        sched.RegisterOneShotCallback("weather_rain_onset", [&](const TaskContext& ctx) {
            ++c.weather_events;
            ReplayRecord rec;
            rec.event_time = ctx.logical_time;
            rec.stage = ctx.stage;
            rec.actor = "weather";
            rec.event_kind = "rain_onset";
            rec.discrete_fields["state"] = "wet";
            c.replay.RecordEvent(rec);
        });
        sched.RegisterOneShotCallback("signal_turn_green", [&](const TaskContext& ctx) {
            ++c.signal_events;
            ReplayRecord rec;
            rec.event_time = ctx.logical_time;
            rec.stage = ctx.stage;
            rec.actor = "sig_1";
            rec.event_kind = "phase_change";
            rec.discrete_fields["phase"] = "GREEN";
            c.replay.RecordEvent(rec);
        });

        // Register periodic task (20 Hz).
        sched.RegisterPeriodic(
            20, 1, RationalTime(0, 1), ExecutionPhase::k02_MotionIntegration, 1001,
            [&](const TaskContext& ctx) {
                ++c.periodic_ticks;
                ReplayStepFrame frame;
                frame.step_index = static_cast<uint64_t>(c.periodic_ticks);
                frame.sim_time = ctx.logical_time;

                ReplayActorPose ego;
                ego.entity = EntityId{1, 1};
                ego.name = "ego";
                const double t_s = ctx.logical_time.ToSecondsDouble();
                ego.pose.translation = {static_cast<float>(10.0 * t_s), 0.0f, 0.0f};
                ego.velocity = {10.0f, 0.0f, 0.0f};
                ego.speed_mps = 10.0;
                frame.actor_poses.push_back(ego);
                frame.signal_phases["sig_1"] = (c.signal_events > 0) ? 3u : 1u;
                c.replay.RecordStepFrame(std::move(frame));
            },
            PeriodicTaskCategory::kEgoDynamics, "ego_step");
    };

    // 1. Run baseline continuously for 30 steps (0 -> 1.5 s), scheduling two named one-shots
    //    at t = 0.85 s and t = 1.25 s (both AFTER checkpoint at t = 0.50 s!).
    VirtualWallClock wall_base(0);
    SimulationClock clock_base(&wall_base, 1, RationalTime(0, 1));
    MasterScheduler sched_base(&clock_base);
    SimCounters base_c;
    configure_scheduler(sched_base, base_c);

    SimErrorCode err = SimErrorCode::kOk;
    ASSERT_TRUE(sched_base.ScheduleNamedOneShot(
        RationalTime(17, 20), ExecutionPhase::k05_ExternalAndEnvEvents, 5001,
        "weather_rain_onset", 0, &err).IsValid());
    ASSERT_EQ(err, SimErrorCode::kOk);
    ASSERT_TRUE(sched_base.ScheduleNamedOneShot(
        RationalTime(25, 20), ExecutionPhase::k05_ExternalAndEnvEvents, 5002,
        "signal_turn_green", 0, &err).IsValid());
    ASSERT_EQ(err, SimErrorCode::kOk);

    SchedulerCheckpointState sched_cp;
    CheckpointData cp_data;
    for (int step = 1; step <= 30; ++step) {
        ASSERT_EQ(sched_base.Step().code, SimErrorCode::kOk);
        if (step == 10) {
            sched_cp = sched_base.ExportCheckpointState();
            EXPECT_EQ(sched_cp.step_index, 10u);
            EXPECT_EQ(sched_cp.logical_time, RationalTime(10, 20));
            ASSERT_EQ(sched_cp.periodic_tasks.size(), 1u);
            EXPECT_EQ(sched_cp.periodic_tasks[0].next_fire_time, RationalTime(11, 20));
            ASSERT_EQ(sched_cp.pending_oneshot_events.size(), 2u);

            cp_data.run_batch = sched_cp.run_batch;
            cp_data.logical_time = sched_cp.logical_time;
            cp_data.logical_origin = sched_cp.logical_origin;
            cp_data.step_index = sched_cp.step_index;
            cp_data.auto_interval_index = sched_cp.auto_interval_index;
            cp_data.config_hash = "sched_cp_test";
            cp_data.periodic_tasks = sched_cp.periodic_tasks;
            cp_data.pending_oneshot_events = sched_cp.pending_oneshot_events;
            cp_data.state_digest = cp_data.ComputeStateDigest();
        }
    }
    EXPECT_EQ(base_c.periodic_ticks, 30);
    EXPECT_EQ(base_c.weather_events, 1);
    EXPECT_EQ(base_c.signal_events, 1);

    // Round-trip CheckpointData through JSON & Binary and verify digest integrity.
    std::string parse_err;
    auto cp_rt = CheckpointData::FromBinary(cp_data.ToBinary(), &parse_err);
    ASSERT_TRUE(cp_rt.has_value()) << parse_err;
    EXPECT_EQ(cp_rt->state_digest, cp_data.state_digest);

    // 2. Restore into a completely fresh MasterScheduler at t = 0.50 s and run steps 11..30.
    VirtualWallClock wall_rest(0);
    SimulationClock clock_rest(&wall_rest, 1, RationalTime(0, 1));
    MasterScheduler sched_rest(&clock_rest);
    SimCounters rest_c;
    configure_scheduler(sched_rest, rest_c);
    rest_c.periodic_ticks = 10;

    SchedulerCheckpointState cp_to_import;
    cp_to_import.run_batch = cp_rt->run_batch;
    cp_to_import.logical_time = cp_rt->logical_time;
    cp_to_import.logical_origin = cp_rt->logical_origin;
    cp_to_import.step_index = cp_rt->step_index;
    cp_to_import.auto_interval_index = cp_rt->auto_interval_index;
    cp_to_import.periodic_tasks = cp_rt->periodic_tasks;
    cp_to_import.pending_oneshot_events = cp_rt->pending_oneshot_events;
    ASSERT_TRUE(sched_rest.ImportCheckpointState(cp_to_import));

    for (int step = 11; step <= 30; ++step) {
        ASSERT_EQ(sched_rest.Step().code, SimErrorCode::kOk);
    }

    EXPECT_EQ(rest_c.periodic_ticks, 30);
    EXPECT_EQ(rest_c.weather_events, 1) << "Pending named one-shot callback must survive restore";
    EXPECT_EQ(rest_c.signal_events, 1) << "Pending named one-shot callback must survive restore";

    // Build suffix of baseline replay log (t > 0.50 s) and verify BIT-EXACT match via VerifyAgainst!
    ReplayLog base_suffix;
    for (const auto& rec : base_c.replay.records) {
        if (rec.event_time > RationalTime(10, 20)) base_suffix.RecordEvent(rec);
    }
    for (const auto& f : base_c.replay.frames) {
        if (f.sim_time > RationalTime(10, 20)) base_suffix.RecordStepFrame(f);
    }

    auto verify_ok = base_suffix.VerifyAgainst(rest_c.replay, /*continuous_tolerance=*/0.0);
    EXPECT_TRUE(verify_ok.identical)
        << (verify_ok.first_divergence ? verify_ok.first_divergence->reason : "");

    // Verify ReplayFrameAt exact playback (Stage 02 at t=25/20 runs before Stage 05 signal flip,
    // so phase=1 at 25/20 and phase=3 from 26/20 onward) & JSON round-trip.
    auto f_125 = rest_c.replay.ReplayFrameAt(RationalTime(25, 20));
    ASSERT_TRUE(f_125.has_value());
    EXPECT_EQ(f_125->signal_phases.at("sig_1"), 1u);
    auto f_130 = rest_c.replay.ReplayFrameAt(RationalTime(26, 20));
    ASSERT_TRUE(f_130.has_value());
    EXPECT_EQ(f_130->signal_phases.at("sig_1"), 3u);

    auto replay_rt = ReplayLog::FromJson(rest_c.replay.ToJson());
    ASSERT_TRUE(replay_rt.has_value());
    EXPECT_TRUE(rest_c.replay.VerifyAgainst(*replay_rt, 0.0).identical);

    // Inject a small divergence and verify VerifyAgainst pinpoints it.
    ReplayLog mutated = rest_c.replay;
    mutated.frames[5].actor_poses[0].pose.translation.x += 0.25f;
    auto verify_bad = rest_c.replay.VerifyAgainst(mutated, 1e-6);
    EXPECT_FALSE(verify_bad.identical);
    ASSERT_TRUE(verify_bad.first_divergence.has_value());
    EXPECT_EQ(verify_bad.first_divergence->field, "pos.x");

    // Verify bounded ring mode prevents unbounded RAM growth.
    ReplayLog ring_log;
    ring_log.SetMaxFrames(10);
    for (int i = 1; i <= 50; ++i) {
        ReplayStepFrame f;
        f.step_index = static_cast<uint64_t>(i);
        f.sim_time = RationalTime(i, 20);
        ring_log.RecordStepFrame(std::move(f));
    }
    EXPECT_EQ(ring_log.frames.size(), 10u);
    EXPECT_EQ(ring_log.DroppedFrameCount(), 40u);
    EXPECT_EQ(ring_log.TotalRecordedFrames(), 50u);
    EXPECT_FALSE(ring_log.ReplayFrameAt(RationalTime(1, 20)).has_value());
    EXPECT_TRUE(ring_log.ReplayFrameAt(RationalTime(50, 20)).has_value());
}



