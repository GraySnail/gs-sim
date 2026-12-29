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

    const std::vector<int64_t> work_ms = {20, 45, 45, 20};
    std::vector<uint64_t> seqs;
    size_t work_idx = 0;

    scheduler.RegisterPeriodic(
        30, 1, RationalTime(0, 1), ExecutionPhase::k10_SensorTasks, 100,
        [&](const TaskContext& ctx) {
            seqs.push_back(ctx.occurrence_seq);
            wall.AdvanceByNs(work_ms[work_idx++] * 1000000LL);
        },
        PeriodicTaskCategory::kPeriodicSensor, "cam_30hz");

    // Frame 1: work 20 ms -> wait 13.33 ms -> next start 33.33 ms, S = 0.00 ms
    auto r1 = scheduler.RunAutoInterval();
    ASSERT_EQ(r1.code, SimErrorCode::kOk);
    ASSERT_TRUE(r1.pacing.has_value());
    EXPECT_EQ(r1.pacing->wait_ns, 13333333LL);
    EXPECT_EQ(r1.pacing->pacing_offset_ns, 0LL);
    EXPECT_EQ(r1.pacing->pacing_version, 1u);
    EXPECT_EQ(wall.NowNs(), 33333333LL);

    // Frame 2: work 45 ms -> finish 78.33 ms > 66.67 ms -> wait 0, S = 11.67 ms
    auto r2 = scheduler.RunAutoInterval();
    ASSERT_EQ(r2.code, SimErrorCode::kOk);
    ASSERT_TRUE(r2.pacing.has_value());
    EXPECT_TRUE(r2.pacing->overloaded);
    EXPECT_EQ(r2.pacing->wait_ns, 0LL);
    EXPECT_EQ(r2.pacing->pacing_offset_ns, 11666667LL);
    EXPECT_NEAR(static_cast<double>(r2.pacing->pacing_offset_ns) / 1e6, 11.67, 0.01);
    EXPECT_EQ(r2.pacing->pacing_version, 2u);
    EXPECT_EQ(wall.NowNs(), 78333333LL);

    // Frame 3: work 45 ms -> finish 123.33 ms > 111.67 ms -> wait 0, S = 23.33 ms
    auto r3 = scheduler.RunAutoInterval();
    ASSERT_EQ(r3.code, SimErrorCode::kOk);
    ASSERT_TRUE(r3.pacing.has_value());
    EXPECT_TRUE(r3.pacing->overloaded);
    EXPECT_EQ(r3.pacing->wait_ns, 0LL);
    EXPECT_EQ(r3.pacing->pacing_offset_ns, 23333333LL);
    EXPECT_NEAR(static_cast<double>(r3.pacing->pacing_offset_ns) / 1e6, 23.33, 0.01);
    EXPECT_EQ(r3.pacing->pacing_version, 3u);
    EXPECT_EQ(wall.NowNs(), 123333333LL);

    // Frame 4: recovery to 20 ms -> wait 13.33 ms -> next start 156.67 ms, S stays 23.33 ms!
    auto r4 = scheduler.RunAutoInterval();
    ASSERT_EQ(r4.code, SimErrorCode::kOk);
    ASSERT_TRUE(r4.pacing.has_value());
    EXPECT_FALSE(r4.pacing->overloaded);
    EXPECT_EQ(r4.pacing->wait_ns, 13333333LL);
    EXPECT_EQ(r4.pacing->pacing_offset_ns, 23333333LL);
    EXPECT_EQ(r4.pacing->pacing_version, 3u);
    EXPECT_EQ(wall.NowNs(), 156666666LL);

    // Continuous sequence numbers 1..4, zero burst catch-up.
    ASSERT_EQ(seqs.size(), 4u);
    EXPECT_EQ(seqs, (std::vector<uint64_t>{1, 2, 3, 4}));

    // Sustained 45 ms overload => ~22.22 FPS and RTF ~0.741.
    VirtualWallClock wall2(0);
    SimulationClock clock2(&wall2, 2, RationalTime(0, 1));
    MasterScheduler sched2(&clock2);
    ASSERT_EQ(sched2.ConfigureStepping(sc), SimErrorCode::kOk);

    uint64_t sustained_count = 0;
    sched2.RegisterPeriodic(
        30, 1, RationalTime(0, 1), ExecutionPhase::k10_SensorTasks, 100,
        [&](const TaskContext& ctx) {
            EXPECT_EQ(ctx.occurrence_seq, sustained_count + 1);
            ++sustained_count;
            wall2.AdvanceByNs(45000000LL);
        },
        PeriodicTaskCategory::kPeriodicSensor, "cam_30hz");

    const uint64_t kFrames = 90;  // 3.0 s simulated time
    for (uint64_t i = 0; i < kFrames; ++i) {
        auto r = sched2.RunAutoInterval();
        ASSERT_EQ(r.code, SimErrorCode::kOk);
        EXPECT_EQ(r.pacing->wait_ns, 0LL);
    }
    EXPECT_EQ(sustained_count, kFrames);
    const double elapsed_wall_s = static_cast<double>(wall2.NowNs()) * 1e-9;
    const double actual_fps = static_cast<double>(kFrames) / elapsed_wall_s;
    const double rtf = clock2.RealTimeFactor();
    EXPECT_NEAR(actual_fps, 22.2222, 0.01);
    EXPECT_NEAR(rtf, 0.74074, 0.002);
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
                wall.AdvanceByNs(20000000LL);  // 20 ms -> within 33.33 ms deadline
            } else {
                wall.AdvanceByNs(45000000LL);  // 45 ms -> breaches original B!
            }
        },
        PeriodicTaskCategory::kPeriodicSensor, "strict_cam");

    ASSERT_EQ(lc.Start(), SimErrorCode::kOk);

    // Pause is rejected in strict HIL mode.
    EXPECT_EQ(lc.Pause().code, SimErrorCode::kInvalidState);
    // Step is rejected with kModeMismatch in RealTime mode.
    EXPECT_EQ(lc.Step(1).code, SimErrorCode::kModeMismatch);

    // Frame 1 passes with S == 0.
    auto r1 = lc.ExecuteAutoInterval();
    ASSERT_EQ(r1.code, SimErrorCode::kOk);
    EXPECT_EQ(lc.Clock().PacingOffsetNs(), 0LL);
    EXPECT_EQ(lc.State(), LifecycleState::kRunning);

    // Frame 2 breaches strict deadline -> kRealtimeDeadlineExceeded, S stays 0, frozen, Error state.
    auto r2 = lc.ExecuteAutoInterval();
    EXPECT_EQ(r2.code, SimErrorCode::kRealtimeDeadlineExceeded);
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
