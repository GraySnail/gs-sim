#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "engine/core/platform/linux_platform.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"

namespace gs {

struct DeadlineViolation {
    RunBatchId run_batch = 0;
    std::string task_or_device;
    uint64_t sequence = 0;
    RationalTime sim_time{};
    int64_t planned_ns = 0;
    int64_t deadline_ns = 0;
    int64_t actual_ns = 0;
    int64_t overrun_ns = 0;
    bool still_incomplete = false;
    std::string category = "release";  // "release", "compute", "delivery", "ack", "control"
};

struct PacingResult {
    SimErrorCode status = SimErrorCode::kOk;
    int64_t base_release_ns = 0;       // B
    int64_t scheduled_release_ns = 0;  // B + S prior to this boundary
    int64_t actual_release_ns = 0;     // Wall time when released
    int64_t wait_ns = 0;               // Duration waited
    int64_t wake_jitter_ns = 0;        // Late wakeup jitter after sleep (not folded into S)
    int64_t overrun_ns = 0;            // Overload amount max(0, F - (B+S)) or strict miss
    int64_t pacing_offset_ns = 0;      // Monotonic S after this call
    uint64_t pacing_version = 0;
    bool overloaded = false;
    std::optional<DeadlineViolation> violation;
    bool interrupted = false;
};

// Unified Simulation Clock (docs/simulation-runtime.md).
// Maintains run_batch, exact RationalTime logical timeline, CLOCK_MONOTONIC wall origin T0
// (via injectable IWallClock* for deterministic tests), and real-time pacing offset S.
class SimulationClock {
public:
    explicit SimulationClock(IWallClock* wall_clock = nullptr,
                             RunBatchId run_batch = 1,
                             RationalTime logical_origin = RationalTime(0, 1));

    RunBatchId RunBatch() const { return run_batch_; }
    RationalTime LogicalOrigin() const { return logical_origin_; }
    RationalTime Now() const { return current_time_; }

    // Monotonic logical advance within the current run_batch.
    // Returns false and leaves Now() unchanged if target < Now().
    bool AdvanceTo(RationalTime target);

    // Exact rational release timestamp for periodic task with rate (rate_p / rate_q) Hz,
    // phase in [0, period), and occurrence index n.
    RationalTime ReleaseAt(int64_t rate_p, int64_t rate_q,
                           RationalTime phase, uint64_t n) const;

    // Exact base wall-clock release timestamp B (in ns) for periodic task occurrence n.
    // Zero cumulative drift over arbitrary horizons (e.g., 108,000 frames @ 30 Hz = 3600 s).
    int64_t ReleaseAtNs(int64_t rate_p, int64_t rate_q,
                        RationalTime phase, uint64_t n) const;

    // Exact base wall-clock mapping B for a logical time relative to current wall anchor.
    int64_t BaseWallTimeNs(RationalTime logical_t) const;

    // Scheduled wall-clock target B + S (in non-strict real-time mode; S == 0 in strict mode).
    int64_t ScheduledWallTimeNs(RationalTime logical_t) const;

    int64_t WallOriginNs() const { return wall_origin_ns_; }
    int64_t WallNowNs() const { return wall_clock_->NowNs(); }
    int64_t PacingOffsetNs() const { return pacing_offset_ns_; }
    uint64_t PacingVersion() const { return pacing_version_; }
    int64_t TotalWakeJitterNs() const { return total_wake_jitter_ns_; }
    uint64_t OverloadCount() const { return overload_count_; }
    int64_t TotalPausedWallNs() const { return total_paused_wall_ns_; }
    bool IsPaused() const { return is_paused_; }

    // Configurable tolerance (ns) below which minor OS wake/scheduling jitter in non-strict
    // PaceTo is accounted as wake_jitter_ns rather than triggering overload / bumping pacing_version.
    void SetJitterToleranceNs(int64_t tolerance_ns);
    int64_t JitterToleranceNs() const { return jitter_tolerance_ns_; }

    // Interruptible sleep / wakeup forwarding to underlying IWallClock.
    bool SleepUntilInterruptibleNs(int64_t target_ns) {
        return wall_clock_->SleepUntilInterruptibleNs(target_ns);
    }
    void WakeUp() { wall_clock_->WakeUp(); }
    void ClearWakeUp() { wall_clock_->ClearWakeUp(); }

    // Real-time factor = delta_sim_time / true_active_wall_time
    // (excludes paused wall duration, never subtracts overload S).
    double RealTimeFactor() const;

    // Real-time pacing at a logical boundary.
    // - Non-strict (strict == false): waits until B + S if early; on overload (F - (B + S) > jitter_tolerance),
    //   updates S += (F - (B + S)), bumps pacing_version, releases once immediately, never
    //   rolls back S on recovery, and never burst-releases history.
    // - Strict (strict == true): never increases S; checks deadline against original B + allowance;
    //   returns kRealtimeDeadlineExceeded with DeadlineViolation on miss.
    PacingResult PaceTo(RationalTime target_logical_time,
                        bool strict,
                        int64_t deadline_allowance_ns = 0,
                        const std::string& task_or_device = "scheduler",
                        uint64_t sequence = 0);

    // Record pause wall timestamp so paused duration is excluded from RealTimeFactor and
    // cleanly shifted out of wall_origin_ns_ upon Resume while preserving cumulative overload S.
    void MarkPaused();

    // Clear pause state for Synchronous/Fast modes (accumulating total_paused_wall_ns_ without
    // bumping pacing_version_ or re-anchoring real-time schedule).
    void MarkResumed();

    // Re-anchor wall-clock mapping when resuming non-strict real-time from Paused.
    // Preserves cumulative overload offset S, shifts wall_origin_ns_ by pause duration,
    // and increments pacing_version so downstream receivers know pacing was re-anchored.
    void ReanchorForResume();

    // Start a fresh run_batch (Reset / Reload). Clears pacing offset S and anchors T0 to now.
    void ResetForNewBatch(RunBatchId new_batch,
                          RationalTime logical_origin = RationalTime(0, 1));

    // Restore from a safe-boundary checkpoint into a new run_batch.
    // Preserves restored logical time and re-anchors wall clock T0 at restored_time.
    void RestoreFromCheckpoint(RunBatchId new_batch,
                               RationalTime restored_time,
                               RationalTime logical_origin = RationalTime(0, 1));

private:
    std::unique_ptr<LinuxMonotonicWallClock> owned_wall_clock_;
    IWallClock* wall_clock_ = nullptr;

    RunBatchId run_batch_ = 1;
    RationalTime logical_origin_{0, 1};
    RationalTime current_time_{0, 1};

    // Wall-clock anchor: logical time `wall_anchor_logical_` maps to `wall_origin_ns_` (T0).
    RationalTime wall_anchor_logical_{0, 1};
    int64_t wall_origin_ns_ = 0;

    // True start wall time & sim time for RTF denominator (never deducts S; excludes paused duration).
    int64_t rtf_start_wall_ns_ = 0;
    RationalTime rtf_start_logical_{0, 1};
    bool is_paused_ = false;
    int64_t pause_start_wall_ns_ = 0;
    int64_t total_paused_wall_ns_ = 0;

    // Global non-negative monotonic overload offset S (ns) for non-strict real-time mode.
    int64_t pacing_offset_ns_ = 0;
    uint64_t pacing_version_ = 1;
    int64_t total_wake_jitter_ns_ = 0;
    uint64_t overload_count_ = 0;
    int64_t jitter_tolerance_ns_ = 100000;  // 100 us default OS wake jitter tolerance
};

}  // namespace gs
