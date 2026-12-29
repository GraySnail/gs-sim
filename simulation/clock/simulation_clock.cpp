#include "simulation/clock/simulation_clock.hpp"

#include <algorithm>
#include <stdexcept>

namespace gs {

SimulationClock::SimulationClock(IWallClock* wall_clock,
                                 RunBatchId run_batch,
                                 RationalTime logical_origin)
    : run_batch_(run_batch),
      logical_origin_(logical_origin),
      current_time_(logical_origin),
      wall_anchor_logical_(logical_origin),
      rtf_start_logical_(logical_origin) {
    if (wall_clock != nullptr) {
        wall_clock_ = wall_clock;
    } else {
        owned_wall_clock_ = std::make_unique<LinuxMonotonicWallClock>();
        wall_clock_ = owned_wall_clock_.get();
    }
    wall_origin_ns_ = wall_clock_->NowNs();
    rtf_start_wall_ns_ = wall_origin_ns_;
}

bool SimulationClock::AdvanceTo(RationalTime target) {
    if (target < current_time_) {
        return false;
    }
    current_time_ = target;
    return true;
}

RationalTime SimulationClock::ReleaseAt(int64_t rate_p, int64_t rate_q,
                                        RationalTime phase, uint64_t n) const {
    if (rate_p <= 0 || rate_q <= 0) {
        throw std::invalid_argument("SimulationClock::ReleaseAt requires strictly positive rate");
    }
    return logical_origin_ + RationalTime::ReleaseAt(phase, rate_p, rate_q, n);
}

int64_t SimulationClock::ReleaseAtNs(int64_t rate_p, int64_t rate_q,
                                     RationalTime phase, uint64_t n) const {
    if (rate_p <= 0 || rate_q <= 0) {
        throw std::invalid_argument("SimulationClock::ReleaseAtNs requires strictly positive rate");
    }
    // Keep exact rational arithmetic until the single final floor-to-ns conversion.
    const RationalTime logical_release = ReleaseAt(rate_p, rate_q, phase, n);
    return BaseWallTimeNs(logical_release);
}

int64_t SimulationClock::BaseWallTimeNs(RationalTime logical_t) const {
    const RationalTime delta = logical_t - wall_anchor_logical_;
    return wall_origin_ns_ + delta.ToNanosecondsFloor();
}

int64_t SimulationClock::ScheduledWallTimeNs(RationalTime logical_t) const {
    return BaseWallTimeNs(logical_t) + pacing_offset_ns_;
}

double SimulationClock::RealTimeFactor() const {
    const int64_t elapsed_wall_ns = wall_clock_->NowNs() - rtf_start_wall_ns_;
    if (elapsed_wall_ns <= 0) {
        return 0.0;
    }
    const double delta_sim_s = (current_time_ - rtf_start_logical_).ToSecondsDouble();
    const double delta_wall_s = static_cast<double>(elapsed_wall_ns) * 1e-9;
    return delta_sim_s / delta_wall_s;
}

PacingResult SimulationClock::PaceTo(RationalTime target_logical_time,
                                     bool strict,
                                     int64_t deadline_allowance_ns,
                                     const std::string& task_or_device,
                                     uint64_t sequence) {
    PacingResult res;
    const int64_t base_ns = BaseWallTimeNs(target_logical_time);
    res.base_release_ns = base_ns;

    if (strict) {
        // Strict real-time: never increase S, enforce against original B + allowance.
        const int64_t deadline_ns = base_ns + std::max<int64_t>(0, deadline_allowance_ns);
        res.scheduled_release_ns = base_ns;
        res.pacing_offset_ns = pacing_offset_ns_;
        res.pacing_version = pacing_version_;

        const int64_t now_ns = wall_clock_->NowNs();
        if (now_ns > deadline_ns) {
            res.status = SimErrorCode::kRealtimeDeadlineExceeded;
            res.actual_release_ns = now_ns;
            res.overrun_ns = now_ns - deadline_ns;
            res.overloaded = true;
            DeadlineViolation v;
            v.run_batch = run_batch_;
            v.task_or_device = task_or_device;
            v.sequence = sequence;
            v.sim_time = target_logical_time;
            v.planned_ns = base_ns;
            v.deadline_ns = deadline_ns;
            v.actual_ns = now_ns;
            v.overrun_ns = res.overrun_ns;
            v.still_incomplete = false;
            v.category = "release";
            res.violation = v;
            return res;
        }

        if (now_ns < base_ns) {
            wall_clock_->SleepUntilNs(base_ns);
            const int64_t after_ns = wall_clock_->NowNs();
            res.wait_ns = std::max<int64_t>(0, after_ns - now_ns);
            res.actual_release_ns = after_ns;
            if (after_ns > base_ns) {
                res.wake_jitter_ns = after_ns - base_ns;
                total_wake_jitter_ns_ += res.wake_jitter_ns;
            }
            if (after_ns > deadline_ns) {
                res.status = SimErrorCode::kRealtimeDeadlineExceeded;
                res.overrun_ns = after_ns - deadline_ns;
                res.overloaded = true;
                DeadlineViolation v;
                v.run_batch = run_batch_;
                v.task_or_device = task_or_device;
                v.sequence = sequence;
                v.sim_time = target_logical_time;
                v.planned_ns = base_ns;
                v.deadline_ns = deadline_ns;
                v.actual_ns = after_ns;
                v.overrun_ns = res.overrun_ns;
                v.still_incomplete = false;
                v.category = "release";
                res.violation = v;
                return res;
            }
        } else {
            res.actual_release_ns = now_ns;
            res.wait_ns = 0;
        }
        return res;
    }

    // Non-strict real-time: scheduled target is B + S.
    const int64_t scheduled_ns = base_ns + pacing_offset_ns_;
    res.scheduled_release_ns = scheduled_ns;

    const int64_t now_ns = wall_clock_->NowNs();
    if (now_ns < scheduled_ns) {
        // Finished early: wait until B + S. Never roll back S.
        wall_clock_->SleepUntilNs(scheduled_ns);
        const int64_t after_ns = wall_clock_->NowNs();
        res.wait_ns = std::max<int64_t>(0, after_ns - now_ns);
        res.actual_release_ns = after_ns;
        if (after_ns > scheduled_ns) {
            res.wake_jitter_ns = after_ns - scheduled_ns;
            total_wake_jitter_ns_ += res.wake_jitter_ns;
        }
        res.pacing_offset_ns = pacing_offset_ns_;
        res.pacing_version = pacing_version_;
        return res;
    }

    if (now_ns > scheduled_ns) {
        // Overload past B + S: absorb overrun into monotonic S, bump pacing_version,
        // release once immediately (no burst catch-up).
        const int64_t overrun_ns = now_ns - scheduled_ns;
        pacing_offset_ns_ += overrun_ns;
        ++pacing_version_;
        ++overload_count_;

        res.overloaded = true;
        res.overrun_ns = overrun_ns;
        res.wait_ns = 0;
        res.actual_release_ns = now_ns;
        res.pacing_offset_ns = pacing_offset_ns_;
        res.pacing_version = pacing_version_;
        return res;
    }

    // Exact on-time boundary (now_ns == scheduled_ns).
    res.actual_release_ns = now_ns;
    res.wait_ns = 0;
    res.pacing_offset_ns = pacing_offset_ns_;
    res.pacing_version = pacing_version_;
    return res;
}

void SimulationClock::ReanchorForResume() {
    const int64_t now_ns = wall_clock_->NowNs();
    wall_anchor_logical_ = current_time_;
    wall_origin_ns_ = now_ns;
    pacing_offset_ns_ = 0;
    ++pacing_version_;
}

void SimulationClock::ResetForNewBatch(RunBatchId new_batch, RationalTime logical_origin) {
    run_batch_ = new_batch;
    logical_origin_ = logical_origin;
    current_time_ = logical_origin;
    wall_anchor_logical_ = logical_origin;
    wall_origin_ns_ = wall_clock_->NowNs();
    rtf_start_wall_ns_ = wall_origin_ns_;
    rtf_start_logical_ = logical_origin;
    pacing_offset_ns_ = 0;
    pacing_version_ = 1;
    total_wake_jitter_ns_ = 0;
    overload_count_ = 0;
}

void SimulationClock::RestoreFromCheckpoint(RunBatchId new_batch,
                                            RationalTime restored_time,
                                            RationalTime logical_origin) {
    run_batch_ = new_batch;
    logical_origin_ = logical_origin;
    current_time_ = restored_time;
    wall_anchor_logical_ = restored_time;
    wall_origin_ns_ = wall_clock_->NowNs();
    rtf_start_wall_ns_ = wall_origin_ns_;
    rtf_start_logical_ = restored_time;
    pacing_offset_ns_ = 0;
    pacing_version_ = 1;
    total_wake_jitter_ns_ = 0;
    overload_count_ = 0;
}

}  // namespace gs
