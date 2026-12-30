#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <queue>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"
#include "simulation/clock/simulation_clock.hpp"

namespace gs {

struct TaskHandle {
    uint64_t handle_id = 0;
    uint64_t generation = 0;

    bool IsValid() const { return handle_id != 0; }
    bool operator==(const TaskHandle& o) const {
        return handle_id == o.handle_id && generation == o.generation;
    }
    bool operator!=(const TaskHandle& o) const { return !(*this == o); }
};

enum class PeriodicTaskCategory : uint8_t {
    kEgoDynamics = 0,      // Included in optional integer logical tick
    kPeriodicSensor = 1,   // Included in optional integer logical tick
    kPeriodicControl = 2,  // Included in optional integer logical tick
    kNpc = 3,              // Explicitly EXCLUDED from integer logical tick
    kCollision = 4,        // Explicitly EXCLUDED from integer logical tick
    kOther = 5,            // Explicitly EXCLUDED from integer logical tick
};

// Deterministic min-heap key: (logical_time, stage, stable_task_id, intra_task_seq).
struct EventKey {
    RationalTime logical_time{};
    ExecutionPhase stage = ExecutionPhase::k01_InputFiltering;
    uint64_t stable_task_id = 0;
    uint64_t intra_task_seq = 0;

    bool operator<(const EventKey& rhs) const {
        if (logical_time != rhs.logical_time) return logical_time < rhs.logical_time;
        const uint8_t lhs_stage = static_cast<uint8_t>(stage);
        const uint8_t rhs_stage = static_cast<uint8_t>(rhs.stage);
        if (lhs_stage != rhs_stage) return lhs_stage < rhs_stage;
        if (stable_task_id != rhs.stable_task_id) return stable_task_id < rhs.stable_task_id;
        return intra_task_seq < rhs.intra_task_seq;
    }

    bool operator>(const EventKey& rhs) const { return rhs < *this; }
    bool operator==(const EventKey& rhs) const {
        return logical_time == rhs.logical_time &&
               stage == rhs.stage &&
               stable_task_id == rhs.stable_task_id &&
               intra_task_seq == rhs.intra_task_seq;
    }
};

struct TaskContext {
    RunBatchId run_batch = 0;
    RationalTime logical_time{};
    ExecutionPhase stage = ExecutionPhase::k01_InputFiltering;
    uint64_t stable_task_id = 0;
    uint64_t occurrence_seq = 0;  // 1-based periodic seq (0 for one-shot)
    uint64_t intra_task_seq = 0;
    TaskHandle handle{};
};

using TaskCallback = std::function<void(const TaskContext&)>;

struct LogicalTickResult {
    bool available = false;
    bool overflow_fallback = false;
    RationalTime tick_period{0, 1};
    int64_t tick_freq_num = 0;
    int64_t tick_freq_den = 1;
    size_t included_task_count = 0;
};

struct SteppingConfig {
    SteppingMode mode = SteppingMode::kSynchronous;
    RationalTime step_period{1, 30};              // Used in Synchronous mode
    std::optional<RationalTime> tick_period;      // Used in RealTime / Fast (nullopt => auto)
    bool strict = false;                          // Used in RealTime mode
    int64_t strict_deadline_allowance_ns = 0;     // Allowed slack past B in strict mode
};

struct BatchResult {
    bool executed = false;
    RationalTime batch_time{};
    size_t events_executed = 0;
    uint32_t stages_executed_mask = 0;  // Bit i set if stage i executed
};

struct StepAdvanceResult {
    SimErrorCode code = SimErrorCode::kOk;
    RationalTime interval_start{};
    RationalTime interval_end{};
    size_t batches_executed = 0;
    size_t events_executed = 0;
    uint64_t step_or_interval_index = 0;
    std::optional<PacingResult> pacing;
};

struct StageLogEntry {
    RunBatchId run_batch = 0;
    RationalTime logical_time{};
    ExecutionPhase stage = ExecutionPhase::k01_InputFiltering;
    uint64_t stable_task_id = 0;
    uint64_t occurrence_seq = 0;
    uint64_t intra_task_seq = 0;
    std::string label;
};

struct PeriodicTaskSnapshot {
    uint64_t handle_id = 0;
    uint64_t generation = 0;
    uint64_t stable_task_id = 0;
    int64_t rate_p = 1;
    int64_t rate_q = 1;
    RationalTime phase{0, 1};
    ExecutionPhase stage = ExecutionPhase::k02_MotionIntegration;
    PeriodicTaskCategory category = PeriodicTaskCategory::kPeriodicSensor;
    uint64_t next_seq = 1;
    uint64_t occurrence_count = 0;
    bool active = true;
    std::string label;
    RationalTime next_fire_time{0, 1};
};

struct OneShotEventSnapshot {
    uint64_t handle_id = 0;
    uint64_t generation = 0;
    RationalTime logical_time{};
    ExecutionPhase stage = ExecutionPhase::k01_InputFiltering;
    uint64_t stable_task_id = 0;
    uint64_t intra_task_seq = 0;
    std::string label;
    std::string callback_key;
};

struct SchedulerCheckpointState {
    RunBatchId run_batch = 0;
    RationalTime logical_time{0, 1};
    RationalTime logical_origin{0, 1};
    uint64_t step_index = 0;
    uint64_t auto_interval_index = 0;
    uint64_t next_handle_id = 1;
    uint64_t next_generation = 1;
    std::vector<PeriodicTaskSnapshot> periodic_tasks;
    std::vector<OneShotEventSnapshot> pending_oneshot_events;
};

struct RejectedSubmissionRecord {
    RationalTime logical_time{};
    ExecutionPhase stage = ExecutionPhase::k01_InputFiltering;
    uint64_t stable_task_id = 0;
    uint64_t intra_task_seq = 0;
    SimErrorCode error = SimErrorCode::kOk;
    std::string label;
};

struct WaitingCallbackEntry {
    uint64_t wait_id = 0;
    RunBatchId run_batch = 0;
    EntityId entity{};
    RationalTime target_time{};
    std::string label;
    std::function<void(bool resumed)> callback;
};

// Interpolation Waiting Table for suspended kWaitingForFutureState callbacks keyed by (entity, target_time).
// Automatically resumes callbacks when an entity commits a state segment covering target_time,
// and cancels/drains all pending entries on Reset/Stop.
class WaitingTable {
public:
    uint64_t Register(RunBatchId run_batch,
                      EntityId entity,
                      RationalTime target_time,
                      std::function<void(bool resumed)> callback,
                      const std::string& label = "");

    bool Cancel(uint64_t wait_id);

    // Resume and drain all entries for `entity` whose target_time <= committed_end_time
    // (and matching run_batch when run_batch != 0). Returns count of resumed callbacks.
    size_t NotifyEntityCommitted(EntityId entity,
                                 RationalTime committed_end_time,
                                 RunBatchId run_batch = 0);

    // Cancel and drain all pending entries (invoking callback(false)). Returns count cancelled.
    size_t CancelAll();

    size_t PendingCount() const {
        std::lock_guard<std::mutex> lock(mu_);
        return entries_.size();
    }
    bool Empty() const {
        std::lock_guard<std::mutex> lock(mu_);
        return entries_.empty();
    }

private:
    mutable std::mutex mu_;
    uint64_t next_wait_id_ = 1;
    std::vector<WaitingCallbackEntry> entries_;
};

// Master deterministic multi-rate event scheduler (docs/simulation-runtime.md, P0-2).
// Owns the single logical event min-heap, enforces strict 11-stage same-timestamp execution
// with non-reentrancy guards, and drives Synchronous, RealTime (strict/non-strict), and Fast modes.
class MasterScheduler {
public:
    using OneShotCallbackResolver = std::function<TaskCallback(const OneShotEventSnapshot&)>;

    explicit MasterScheduler(SimulationClock* clock);

    SimErrorCode ConfigureStepping(const SteppingConfig& config);
    const SteppingConfig& GetSteppingConfig() const { return stepping_config_; }
    SteppingMode Mode() const { return stepping_config_.mode; }

    // Register a periodic task (enqueues ONLY its next single occurrence).
    // Validates rate_p > 0, rate_q > 0, and 0 <= phase < period.
    TaskHandle RegisterPeriodic(int64_t rate_p,
                                int64_t rate_q,
                                RationalTime phase,
                                ExecutionPhase stage,
                                uint64_t stable_task_id,
                                TaskCallback callback,
                                PeriodicTaskCategory category = PeriodicTaskCategory::kPeriodicSensor,
                                const std::string& label = "",
                                SimErrorCode* error_out = nullptr);

    // Schedule a one-shot event at exact logical time `t` and stage `stage`.
    // Enforces causal & non-reentrancy guards: rejects t < Now() or inserting into an
    // already-executed / currently-executing stage at the active batch timestamp.
    TaskHandle ScheduleAt(RationalTime t,
                          ExecutionPhase stage,
                          uint64_t stable_task_id,
                          TaskCallback callback,
                          uint64_t intra_task_seq = 0,
                          const std::string& label = "",
                          SimErrorCode* error_out = nullptr);

    // Thread-safe intake for worker threads producing candidate events out of order.
    // Events are drained into the deterministic min-heap before stage execution so worker
    // thread completion order never affects logical commit order (P0-2).
    // Also wakes real-time pacing sleep if currently waiting in PaceTo().
    void SubmitThreadSafeEvent(RationalTime t,
                               ExecutionPhase stage,
                               uint64_t stable_task_id,
                               TaskCallback callback,
                               uint64_t intra_task_seq = 0,
                               const std::string& label = "");

    // Diagnostics for external submissions rejected by ScheduleAt during DrainExternalSubmissions().
    uint64_t RejectedExternalSubmissionCount() const { return rejected_external_submissions_; }
    const std::vector<RejectedSubmissionRecord>& RejectedExternalSubmissions() const {
        return rejected_submission_log_;
    }
    void ClearRejectedExternalSubmissions() {
        rejected_external_submissions_ = 0;
        rejected_submission_log_.clear();
    }

    // Wake an in-flight real-time sleep immediately (e.g., on urgent external input).
    // Does NOT mark cancellation; use RequestCancel()/WakeUpForCancel() for Stop/Reset/Error.
    void WakeUp() {
        if (clock_ != nullptr) {
            clock_->WakeUp();
        }
    }

    // Request cancellation of an in-flight RunAutoInterval() and wake any sleeping real-time pacer.
    void RequestCancel() {
        cancel_requested_.store(true, std::memory_order_seq_cst);
        if (clock_ != nullptr) {
            clock_->WakeUp();
        }
    }
    void WakeUpForCancel() { RequestCancel(); }
    void ClearCancelRequest() {
        cancel_requested_.store(false, std::memory_order_seq_cst);
    }

    // Interpolation Waiting Table integration for kWaitingForFutureState callbacks.
    WaitingTable& GetWaitingTable() { return waiting_table_; }
    const WaitingTable& GetWaitingTable() const { return waiting_table_; }
    uint64_t RegisterWaitingForFutureState(EntityId entity,
                                           RationalTime target_time,
                                           std::function<void(bool resumed)> callback,
                                           const std::string& label = "");
    size_t NotifyEntityStateCommitted(EntityId entity, RationalTime committed_end_time);
    size_t CancelAllWaiting();

    // Generation-safe cancellation. Never resets any other task's origin, phase, or seq.
    bool Cancel(TaskHandle handle);

    // Compute optional integer logical tick across ONLY enabled periodic sensors,
    // ego dynamics, and registered periodic controls (excluding NPCs, collisions, one-shots).
    // Falls back to rational queue if common denominator exceeds max_denominator or overflows.
    LogicalTickResult ComputeLogicalTick(int64_t max_denominator = 1000000000LL) const;

    // Execute the earliest logical timestamp batch in strict stage order 01..11.
    // If upper_bound is specified, only executes if next event time <= *upper_bound.
    BatchResult RunNextBatch(std::optional<RationalTime> upper_bound = std::nullopt);

    // Peek earliest valid event logical time in the queue (drains external submissions first).
    std::optional<RationalTime> PeekNextEventTime();

    // Synchronous stepping: advances by exactly one configured step_period.
    // Returns kModeMismatch immediately in RealTime or Fast modes without advancing time.
    StepAdvanceResult Step();

    // Automatic stepping (RealTime or Fast): executes one server interval (explicit tick_period
    // or next event when auto). In RealTime mode, paces to each batch's scheduled release time
    // BEFORE executing that batch.
    // Returns kModeMismatch if called in Synchronous mode.
    StepAdvanceResult RunAutoInterval(std::optional<RationalTime> clamp_end = std::nullopt);

    // Run automatic mode (RealTime or Fast) continuously until clock reaches target_end
    // (or strict realtime deadline is violated).
    StepAdvanceResult RunUntil(RationalTime target_end);

    // Deadline violation tracking & authorization freeze (strict RealTime).
    bool AreAuthorizationsFrozen() const {
        return authorizations_frozen_.load(std::memory_order_acquire);
    }
    void FreezeAuthorizations() {
        authorizations_frozen_.store(true, std::memory_order_release);
    }
    std::optional<DeadlineViolation> LastDeadlineViolation() const { return last_violation_; }
    void SetDeadlineViolationCallback(std::function<void(const DeadlineViolation&)> cb) {
        on_deadline_exceeded_ = std::move(cb);
    }

    // Execution commit log recording (for determinism / P0-2 / replay verification).
    void SetRecordExecutionLog(bool enable) { record_execution_log_ = enable; }
    const std::vector<StageLogEntry>& ExecutionLog() const { return execution_log_; }
    void ClearExecutionLog() { execution_log_.clear(); }

    // State queries & checkpoint support.
    uint64_t StepIndex() const { return step_index_; }
    uint64_t AutoIntervalIndex() const { return auto_interval_index_; }
    size_t PendingQueueSize() const { return heap_.size(); }
    bool IsExecutingBatch() const { return in_batch_; }
    ExecutionPhase ActiveStage() const { return static_cast<ExecutionPhase>(active_stage_); }

    void SetOneShotCallbackResolver(OneShotCallbackResolver resolver) {
        oneshot_resolver_ = std::move(resolver);
    }

    // Re-bindable named one-shot callback registry so pending one-shot events survive
    // checkpoint export/import deterministically by string key.
    void RegisterOneShotCallback(const std::string& callback_key, TaskCallback callback);
    void UnregisterOneShotCallback(const std::string& callback_key);
    void ClearOneShotCallbackRegistry();
    TaskHandle ScheduleNamedOneShot(RationalTime t,
                                    ExecutionPhase stage,
                                    uint64_t stable_task_id,
                                    const std::string& callback_key,
                                    uint64_t intra_task_seq = 0,
                                    SimErrorCode* error_out = nullptr);

    std::vector<PeriodicTaskSnapshot> ExportPeriodicTasks() const;
    std::vector<OneShotEventSnapshot> ExportPendingOneShotEvents() const;
    bool ValidatePeriodicTasksMatch(const std::vector<PeriodicTaskSnapshot>& snapshots) const;

    // Restores periodic task next_seq/occurrence_count, auto_interval_index, and pending one-shot
    // events. Returns false without mutating scheduler state if restored task IDs mismatch.
    bool RestorePeriodicTaskSeqs(const std::vector<PeriodicTaskSnapshot>& snapshots,
                                 uint64_t restored_step_index,
                                 uint64_t restored_auto_interval_index = 0,
                                 const std::vector<OneShotEventSnapshot>& pending_oneshots = {},
                                 OneShotCallbackResolver oneshot_resolver = {});

    // Complete deterministic checkpoint export/import (periodic schedules, next-fire RationalTimes,
    // step counters, and pending one-shot event descriptors re-bound via callback registry).
    SchedulerCheckpointState ExportCheckpointState() const;
    bool ImportCheckpointState(const SchedulerCheckpointState& cp,
                               OneShotCallbackResolver fallback_resolver = {},
                               bool restore_clock = true);

    // Clear queue & reset indices for a fresh run_batch (keeps or clears registered tasks).
    void ResetForNewBatch(RunBatchId new_batch, bool keep_periodic_tasks = false);

private:
    struct PeriodicTaskState {
        TaskHandle handle{};
        uint64_t stable_task_id = 0;
        int64_t rate_p = 1;
        int64_t rate_q = 1;
        RationalTime phase{0, 1};
        ExecutionPhase stage = ExecutionPhase::k02_MotionIntegration;
        PeriodicTaskCategory category = PeriodicTaskCategory::kPeriodicSensor;
        uint64_t next_seq = 1;
        uint64_t occurrence_count = 0;
        bool active = true;
        std::string label;
        TaskCallback callback;
    };

    struct QueuedEvent {
        EventKey key{};
        RunBatchId run_batch = 0;
        TaskHandle handle{};
        bool is_periodic = false;
        uint64_t occurrence_seq = 0;
        std::string label;
        std::string callback_key;
        TaskCallback callback;

        // std::priority_queue is a max-heap, so reverse comparison for min-heap.
        bool operator<(const QueuedEvent& rhs) const { return rhs.key < key; }
    };

    struct PendingExternalEvent {
        RationalTime logical_time{};
        ExecutionPhase stage = ExecutionPhase::k01_InputFiltering;
        uint64_t stable_task_id = 0;
        uint64_t intra_task_seq = 0;
        std::string label;
        TaskCallback callback;
    };

    void EnqueueNextPeriodicOccurrence(PeriodicTaskState& task);
    void DrainExternalSubmissions();
    bool IsEventValid(const QueuedEvent& ev) const;
    void PruneTopInvalid();
    uint64_t ComputeInitialPeriodicSeq(int64_t rate_p, int64_t rate_q, RationalTime phase) const;
    TaskCallback ResolveOneShotCallback(const OneShotEventSnapshot& os,
                                        const OneShotCallbackResolver& fallback_resolver) const;

    SimulationClock* clock_ = nullptr;
    SteppingConfig stepping_config_{};

    uint64_t next_handle_id_ = 1;
    uint64_t next_generation_ = 1;
    uint64_t step_index_ = 0;
    uint64_t auto_interval_index_ = 0;

    std::priority_queue<QueuedEvent> heap_;
    std::unordered_map<uint64_t, PeriodicTaskState> periodic_tasks_;
    std::unordered_map<uint64_t, uint64_t> active_oneshot_generations_;
    std::unordered_map<std::string, TaskCallback> oneshot_callback_registry_;

    // Thread-safe external submission intake queue (P0-2).
    mutable std::mutex external_mu_;
    std::vector<PendingExternalEvent> external_submissions_;
    uint64_t rejected_external_submissions_ = 0;
    std::vector<RejectedSubmissionRecord> rejected_submission_log_;

    // Interpolation waiting table for suspended kWaitingForFutureState callbacks.
    WaitingTable waiting_table_;

    // Tracks whether RunAutoInterval is currently sleeping in clock_->PaceTo(), and whether an
    // explicit cancellation wakeup (Stop/Reset/Error) was requested.
    std::atomic<bool> pacing_in_progress_{false};
    std::atomic<bool> cancel_requested_{false};

    // Active batch non-reentrancy guards.
    bool in_batch_ = false;
    RationalTime active_batch_time_{0, 1};
    uint8_t active_stage_ = 0;  // 0 when outside stages; 1..11 during stage execution

    std::atomic<bool> authorizations_frozen_{false};
    std::optional<DeadlineViolation> last_violation_;
    std::function<void(const DeadlineViolation&)> on_deadline_exceeded_;
    OneShotCallbackResolver oneshot_resolver_;

    bool record_execution_log_ = false;
    std::vector<StageLogEntry> execution_log_;
};

}  // namespace gs
