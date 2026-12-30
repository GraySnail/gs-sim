#include "simulation/scheduler/master_scheduler.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace gs {

namespace {

__int128 Gcd128(__int128 a, __int128 b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) {
        __int128 t = a % b;
        a = b;
        b = t;
    }
    return a == 0 ? 1 : a;
}

bool SafeLcm128(__int128 a, __int128 b, int64_t max_val, __int128* out) {
    if (a <= 0 || b <= 0) return false;
    __int128 g = Gcd128(a, b);
    __int128 q = a / g;
    if (q > static_cast<__int128>(max_val) / b) {
        return false;
    }
    __int128 res = q * b;
    if (res > static_cast<__int128>(max_val)) {
        return false;
    }
    *out = res;
    return true;
}

struct ScopedAtomicFlag {
    std::atomic<bool>& flag;
    explicit ScopedAtomicFlag(std::atomic<bool>& f) : flag(f) {
        flag.store(true, std::memory_order_seq_cst);
    }
    ~ScopedAtomicFlag() {
        flag.store(false, std::memory_order_seq_cst);
    }
};

constexpr size_t kMaxRejectedSubmissionLogEntries = 1024;

}  // namespace

uint64_t WaitingTable::Register(RunBatchId run_batch,
                                EntityId entity,
                                RationalTime target_time,
                                std::function<void(bool resumed)> callback,
                                const std::string& label) {
    std::lock_guard<std::mutex> lock(mu_);
    WaitingCallbackEntry entry;
    entry.wait_id = next_wait_id_++;
    entry.run_batch = run_batch;
    entry.entity = entity;
    entry.target_time = target_time;
    entry.label = label;
    entry.callback = std::move(callback);
    const uint64_t id = entry.wait_id;
    entries_.push_back(std::move(entry));
    return id;
}

bool WaitingTable::Cancel(uint64_t wait_id) {
    std::function<void(bool)> cb;
    bool found = false;
    {
        std::lock_guard<std::mutex> lock(mu_);
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->wait_id == wait_id) {
                cb = std::move(it->callback);
                entries_.erase(it);
                found = true;
                break;
            }
        }
    }
    if (found && cb) {
        cb(false);
    }
    return found;
}

size_t WaitingTable::NotifyEntityCommitted(EntityId entity,
                                           RationalTime committed_end_time,
                                           RunBatchId run_batch) {
    std::vector<WaitingCallbackEntry> ready;
    {
        std::lock_guard<std::mutex> lock(mu_);
        std::vector<WaitingCallbackEntry> remaining;
        remaining.reserve(entries_.size());
        for (auto& e : entries_) {
            const bool batch_ok = (run_batch == 0 || e.run_batch == 0 || e.run_batch == run_batch);
            if (batch_ok && e.entity == entity && e.target_time <= committed_end_time) {
                ready.push_back(std::move(e));
            } else {
                remaining.push_back(std::move(e));
            }
        }
        entries_ = std::move(remaining);
    }

    std::sort(ready.begin(), ready.end(),
              [](const WaitingCallbackEntry& a, const WaitingCallbackEntry& b) {
                  if (a.target_time != b.target_time) return a.target_time < b.target_time;
                  return a.wait_id < b.wait_id;
              });

    for (auto& e : ready) {
        if (e.callback) {
            e.callback(true);
        }
    }
    return ready.size();
}

size_t WaitingTable::CancelAll() {
    std::vector<WaitingCallbackEntry> cancelled;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (entries_.empty()) {
            return 0;
        }
        cancelled.swap(entries_);
    }
    std::sort(cancelled.begin(), cancelled.end(),
              [](const WaitingCallbackEntry& a, const WaitingCallbackEntry& b) {
                  return a.wait_id < b.wait_id;
              });
    for (auto& e : cancelled) {
        if (e.callback) {
            e.callback(false);
        }
    }
    return cancelled.size();
}

MasterScheduler::MasterScheduler(SimulationClock* clock) : clock_(clock) {
    if (clock_ == nullptr) {
        throw std::invalid_argument("MasterScheduler requires a non-null SimulationClock");
    }
}

SimErrorCode MasterScheduler::ConfigureStepping(const SteppingConfig& config) {
    if (config.mode == SteppingMode::kSynchronous) {
        if (config.step_period <= RationalTime(0, 1)) {
            return SimErrorCode::kInvalidFrequency;
        }
    } else {
        if (config.tick_period.has_value() && *config.tick_period <= RationalTime(0, 1)) {
            return SimErrorCode::kInvalidFrequency;
        }
    }
    stepping_config_ = config;
    return SimErrorCode::kOk;
}

uint64_t MasterScheduler::ComputeInitialPeriodicSeq(int64_t rate_p,
                                                    int64_t rate_q,
                                                    RationalTime phase) const {
    // Per docs/simulation-runtime.md:
    // Initial state at t=0 is handled separately.
    // For phase == 0, first periodic occurrence is at seq = 1 (time = origin + P).
    // For 0 < phase < P, first occurrence > origin is at seq = 0 (time = origin + phase).
    const RationalTime now = clock_->Now();
    uint64_t seq = (phase == RationalTime(0, 1)) ? 1ULL : 0ULL;
    RationalTime t = clock_->ReleaseAt(rate_p, rate_q, phase, seq);
    if (t <= now) {
        // Advance to the smallest seq whose release time is strictly greater than now.
        const RationalTime period = RationalTime::FromRateHz(rate_p, rate_q);
        const RationalTime delta = now - t;
        __int128 num = static_cast<__int128>(delta.num) * static_cast<__int128>(period.den);
        __int128 den = static_cast<__int128>(delta.den) * static_cast<__int128>(period.num);
        __int128 steps = (num / den) + 1;
        seq += static_cast<uint64_t>(steps);
    }
    return seq;
}

void MasterScheduler::EnqueueNextPeriodicOccurrence(PeriodicTaskState& task) {
    if (!task.active) {
        return;
    }
    QueuedEvent ev;
    ev.key.logical_time = clock_->ReleaseAt(task.rate_p, task.rate_q, task.phase, task.next_seq);
    ev.key.stage = task.stage;
    ev.key.stable_task_id = task.stable_task_id;
    ev.key.intra_task_seq = 0;
    ev.run_batch = clock_->RunBatch();
    ev.handle = task.handle;
    ev.is_periodic = true;
    // 1-based user-visible occurrence count: if phase == 0, next_seq starts at 1;
    // if phase > 0, next_seq starts at 0 so occurrence_seq is next_seq + 1.
    ev.occurrence_seq = task.occurrence_count + 1;
    ev.label = task.label;
    heap_.push(std::move(ev));
}

TaskHandle MasterScheduler::RegisterPeriodic(int64_t rate_p,
                                             int64_t rate_q,
                                             RationalTime phase,
                                             ExecutionPhase stage,
                                             uint64_t stable_task_id,
                                             TaskCallback callback,
                                             PeriodicTaskCategory category,
                                             const std::string& label,
                                             SimErrorCode* error_out) {
    if (rate_p <= 0 || rate_q <= 0) {
        if (error_out) *error_out = SimErrorCode::kInvalidFrequency;
        return {};
    }
    const RationalTime period = RationalTime::FromRateHz(rate_p, rate_q);
    if (phase < RationalTime(0, 1) || phase >= period) {
        if (error_out) *error_out = SimErrorCode::kInvalidFrequency;
        return {};
    }

    TaskHandle handle{next_handle_id_++, next_generation_++};
    PeriodicTaskState task;
    task.handle = handle;
    task.stable_task_id = stable_task_id;
    task.rate_p = rate_p;
    task.rate_q = rate_q;
    task.phase = phase;
    task.stage = stage;
    task.category = category;
    task.next_seq = ComputeInitialPeriodicSeq(rate_p, rate_q, phase);
    task.occurrence_count = 0;
    task.active = true;
    task.label = label;
    task.callback = std::move(callback);

    auto [it, inserted] = periodic_tasks_.emplace(handle.handle_id, std::move(task));
    EnqueueNextPeriodicOccurrence(it->second);

    if (error_out) *error_out = SimErrorCode::kOk;
    return handle;
}

TaskHandle MasterScheduler::ScheduleAt(RationalTime t,
                                       ExecutionPhase stage,
                                       uint64_t stable_task_id,
                                       TaskCallback callback,
                                       uint64_t intra_task_seq,
                                       const std::string& label,
                                       SimErrorCode* error_out) {
    // Causal guard: never schedule in the past.
    if (t < clock_->Now()) {
        if (error_out) *error_out = SimErrorCode::kCausalDependency;
        return {};
    }
    // Non-reentrancy guard: during an active same-timestamp batch, reject inserting into
    // already-executed or currently-executing stages at active_batch_time_.
    if (in_batch_) {
        if (t < active_batch_time_) {
            if (error_out) *error_out = SimErrorCode::kCausalDependency;
            return {};
        }
        if (t == active_batch_time_ && static_cast<uint8_t>(stage) <= active_stage_) {
            if (error_out) *error_out = SimErrorCode::kCausalDependency;
            return {};
        }
    }

    TaskHandle handle{next_handle_id_++, next_generation_++};
    active_oneshot_generations_[handle.handle_id] = handle.generation;

    QueuedEvent ev;
    ev.key.logical_time = t;
    ev.key.stage = stage;
    ev.key.stable_task_id = stable_task_id;
    ev.key.intra_task_seq = intra_task_seq;
    ev.run_batch = clock_->RunBatch();
    ev.handle = handle;
    ev.is_periodic = false;
    ev.occurrence_seq = 0;
    ev.label = label;
    ev.callback = std::move(callback);
    heap_.push(std::move(ev));

    if (error_out) *error_out = SimErrorCode::kOk;
    return handle;
}

void MasterScheduler::SubmitThreadSafeEvent(RationalTime t,
                                            ExecutionPhase stage,
                                            uint64_t stable_task_id,
                                            TaskCallback callback,
                                            uint64_t intra_task_seq,
                                            const std::string& label) {
    {
        std::lock_guard<std::mutex> lock(external_mu_);
        PendingExternalEvent pe;
        pe.logical_time = t;
        pe.stage = stage;
        pe.stable_task_id = stable_task_id;
        pe.intra_task_seq = intra_task_seq;
        pe.label = label;
        pe.callback = std::move(callback);
        external_submissions_.push_back(std::move(pe));
    }
    if (pacing_in_progress_.load(std::memory_order_seq_cst) && clock_ != nullptr) {
        clock_->WakeUp();
    }
}

void MasterScheduler::DrainExternalSubmissions() {
    std::vector<PendingExternalEvent> local;
    {
        std::lock_guard<std::mutex> lock(external_mu_);
        if (external_submissions_.empty()) {
            return;
        }
        local.swap(external_submissions_);
    }
    for (auto& pe : local) {
        SimErrorCode err = SimErrorCode::kOk;
        TaskHandle h = ScheduleAt(pe.logical_time, pe.stage, pe.stable_task_id,
                                  std::move(pe.callback), pe.intra_task_seq, pe.label, &err);
        if (!h.IsValid() || err != SimErrorCode::kOk) {
            ++rejected_external_submissions_;
            if (rejected_submission_log_.size() < kMaxRejectedSubmissionLogEntries) {
                RejectedSubmissionRecord rec;
                rec.logical_time = pe.logical_time;
                rec.stage = pe.stage;
                rec.stable_task_id = pe.stable_task_id;
                rec.intra_task_seq = pe.intra_task_seq;
                rec.error = (err != SimErrorCode::kOk) ? err : SimErrorCode::kCausalDependency;
                rec.label = pe.label;
                rejected_submission_log_.push_back(std::move(rec));
            }
        }
    }
}

uint64_t MasterScheduler::RegisterWaitingForFutureState(EntityId entity,
                                                        RationalTime target_time,
                                                        std::function<void(bool resumed)> callback,
                                                        const std::string& label) {
    return waiting_table_.Register(clock_->RunBatch(), entity, target_time,
                                   std::move(callback), label);
}

size_t MasterScheduler::NotifyEntityStateCommitted(EntityId entity,
                                                   RationalTime committed_end_time) {
    return waiting_table_.NotifyEntityCommitted(entity, committed_end_time, clock_->RunBatch());
}

size_t MasterScheduler::CancelAllWaiting() {
    return waiting_table_.CancelAll();
}

bool MasterScheduler::Cancel(TaskHandle handle) {
    if (!handle.IsValid()) {
        return false;
    }
    auto pit = periodic_tasks_.find(handle.handle_id);
    if (pit != periodic_tasks_.end()) {
        if (pit->second.handle.generation == handle.generation && pit->second.active) {
            pit->second.active = false;
            return true;
        }
        return false;
    }
    auto oit = active_oneshot_generations_.find(handle.handle_id);
    if (oit != active_oneshot_generations_.end() && oit->second == handle.generation) {
        active_oneshot_generations_.erase(oit);
        return true;
    }
    return false;
}

bool MasterScheduler::IsEventValid(const QueuedEvent& ev) const {
    if (ev.run_batch != clock_->RunBatch()) {
        return false;
    }
    if (ev.is_periodic) {
        auto it = periodic_tasks_.find(ev.handle.handle_id);
        return it != periodic_tasks_.end() &&
               it->second.active &&
               it->second.handle.generation == ev.handle.generation;
    }
    auto it = active_oneshot_generations_.find(ev.handle.handle_id);
    return it != active_oneshot_generations_.end() && it->second == ev.handle.generation;
}

void MasterScheduler::PruneTopInvalid() {
    while (!heap_.empty() && !IsEventValid(heap_.top())) {
        heap_.pop();
    }
}

LogicalTickResult MasterScheduler::ComputeLogicalTick(int64_t max_denominator) const {
    LogicalTickResult res;
    if (max_denominator <= 0) {
        res.overflow_fallback = true;
        return res;
    }

    // Collect periods (and non-zero phases) ONLY from enabled periodic sensors,
    // ego dynamics, and registered periodic controls — explicitly excluding NPCs,
    // collisions, kOther, and one-shot events.
    std::vector<RationalTime> intervals;
    for (const auto& kv : periodic_tasks_) {
        const PeriodicTaskState& task = kv.second;
        if (!task.active) continue;
        if (task.category != PeriodicTaskCategory::kEgoDynamics &&
            task.category != PeriodicTaskCategory::kPeriodicSensor &&
            task.category != PeriodicTaskCategory::kPeriodicControl) {
            continue;
        }
        ++res.included_task_count;
        intervals.push_back(RationalTime::FromRateHz(task.rate_p, task.rate_q));
        if (task.phase != RationalTime(0, 1)) {
            intervals.push_back(task.phase);
        }
    }

    if (intervals.empty()) {
        res.available = false;
        res.overflow_fallback = false;
        return res;
    }

    // Common denominator D = LCM(den_i), checked against max_denominator.
    __int128 common_den = 1;
    for (const auto& r : intervals) {
        if (!SafeLcm128(common_den, r.den, max_denominator, &common_den)) {
            res.available = false;
            res.overflow_fallback = true;
            return res;
        }
    }

    // Scaled integer numerators N_i = num_i * (D / den_i), then g = GCD(N_i).
    __int128 g = 0;
    for (const auto& r : intervals) {
        __int128 scale = common_den / r.den;
        if (r.num > 0 && scale > static_cast<__int128>(std::numeric_limits<int64_t>::max()) / r.num) {
            res.available = false;
            res.overflow_fallback = true;
            return res;
        }
        __int128 scaled_num = static_cast<__int128>(r.num) * scale;
        g = (g == 0) ? scaled_num : Gcd128(g, scaled_num);
    }

    if (g <= 0) {
        res.available = false;
        res.overflow_fallback = true;
        return res;
    }

    __int128 red = Gcd128(g, common_den);
    __int128 tick_num = g / red;
    __int128 tick_den = common_den / red;
    if (tick_num > std::numeric_limits<int64_t>::max() ||
        tick_den > std::numeric_limits<int64_t>::max()) {
        res.available = false;
        res.overflow_fallback = true;
        return res;
    }

    res.available = true;
    res.overflow_fallback = false;
    res.tick_period = RationalTime(static_cast<int64_t>(tick_num),
                                   static_cast<int64_t>(tick_den));
    res.tick_freq_num = res.tick_period.den;
    res.tick_freq_den = res.tick_period.num;
    return res;
}

std::optional<RationalTime> MasterScheduler::PeekNextEventTime() {
    DrainExternalSubmissions();
    PruneTopInvalid();
    if (heap_.empty()) {
        return std::nullopt;
    }
    return heap_.top().key.logical_time;
}

BatchResult MasterScheduler::RunNextBatch(std::optional<RationalTime> upper_bound) {
    BatchResult res;
    DrainExternalSubmissions();
    PruneTopInvalid();
    if (heap_.empty()) {
        return res;
    }

    const RationalTime t_batch = heap_.top().key.logical_time;
    if (upper_bound.has_value() && t_batch > *upper_bound) {
        return res;
    }

    clock_->AdvanceTo(t_batch);
    res.executed = true;
    res.batch_time = t_batch;

    in_batch_ = true;
    active_batch_time_ = t_batch;
    active_stage_ = 0;

    // Strictly execute stages 01..11 in monotonic order at identical logical time t_batch.
    for (uint8_t stage_num = 1; stage_num <= 11; ++stage_num) {
        DrainExternalSubmissions();
        PruneTopInvalid();

        // Gather all valid events due at (t_batch, stage_num). Because heap_ is a min-heap
        // ordered by (logical_time, stage, stable_task_id, intra_task_seq), popping yields
        // events in exact deterministic order.
        std::vector<QueuedEvent> stage_events;
        while (!heap_.empty()) {
            PruneTopInvalid();
            if (heap_.empty()) break;
            const QueuedEvent& top = heap_.top();
            if (top.key.logical_time != t_batch ||
                static_cast<uint8_t>(top.key.stage) != stage_num) {
                break;
            }
            stage_events.push_back(top);
            heap_.pop();
        }

        // Advance active_stage_ even if stage_events is empty so later stages cannot
        // retroactively inject into already-passed stages.
        active_stage_ = stage_num;
        if (stage_events.empty()) {
            continue;
        }

        res.stages_executed_mask |= (1u << stage_num);

        for (auto& ev : stage_events) {
            if (!IsEventValid(ev)) {
                continue;
            }

            TaskCallback cb;
            uint64_t occurrence_seq = ev.occurrence_seq;
            if (ev.is_periodic) {
                auto pit = periodic_tasks_.find(ev.handle.handle_id);
                if (pit == periodic_tasks_.end() || !pit->second.active) {
                    continue;
                }
                cb = pit->second.callback;
                ++pit->second.occurrence_count;
                occurrence_seq = pit->second.occurrence_count;
                ++pit->second.next_seq;
            } else {
                active_oneshot_generations_.erase(ev.handle.handle_id);
                cb = std::move(ev.callback);
            }

            TaskContext ctx;
            ctx.run_batch = ev.run_batch;
            ctx.logical_time = t_batch;
            ctx.stage = static_cast<ExecutionPhase>(stage_num);
            ctx.stable_task_id = ev.key.stable_task_id;
            ctx.occurrence_seq = occurrence_seq;
            ctx.intra_task_seq = ev.key.intra_task_seq;
            ctx.handle = ev.handle;

            if (record_execution_log_) {
                StageLogEntry entry;
                entry.run_batch = ctx.run_batch;
                entry.logical_time = ctx.logical_time;
                entry.stage = ctx.stage;
                entry.stable_task_id = ctx.stable_task_id;
                entry.occurrence_seq = ctx.occurrence_seq;
                entry.intra_task_seq = ctx.intra_task_seq;
                entry.label = ev.label;
                execution_log_.push_back(std::move(entry));
            }

            if (cb) {
                cb(ctx);
            }
            ++res.events_executed;

            // Re-enqueue only the next single occurrence of this periodic task if still active.
            if (ev.is_periodic) {
                auto pit = periodic_tasks_.find(ev.handle.handle_id);
                if (pit != periodic_tasks_.end() && pit->second.active &&
                    pit->second.handle.generation == ev.handle.generation) {
                    EnqueueNextPeriodicOccurrence(pit->second);
                }
            }
        }
    }

    in_batch_ = false;
    active_stage_ = 0;
    return res;
}

StepAdvanceResult MasterScheduler::Step() {
    StepAdvanceResult res;
    if (stepping_config_.mode != SteppingMode::kSynchronous) {
        res.code = SimErrorCode::kModeMismatch;
        res.interval_start = clock_->Now();
        res.interval_end = clock_->Now();
        return res;
    }

    const RationalTime t_start = clock_->Now();
    const uint64_t next_idx = step_index_ + 1;
    // Exact boundary T_n = origin + n * step_period (zero drift).
    const RationalTime t_end =
        clock_->LogicalOrigin() + (stepping_config_.step_period * static_cast<int64_t>(next_idx));

    res.interval_start = t_start;
    res.interval_end = t_end;

    while (true) {
        BatchResult br = RunNextBatch(t_end);
        if (!br.executed) {
            break;
        }
        ++res.batches_executed;
        res.events_executed += br.events_executed;
    }

    clock_->AdvanceTo(t_end);
    step_index_ = next_idx;
    res.step_or_interval_index = step_index_;
    res.code = SimErrorCode::kOk;
    return res;
}

StepAdvanceResult MasterScheduler::RunAutoInterval(std::optional<RationalTime> clamp_end) {
    StepAdvanceResult res;
    if (stepping_config_.mode == SteppingMode::kSynchronous) {
        res.code = SimErrorCode::kModeMismatch;
        res.interval_start = clock_->Now();
        res.interval_end = clock_->Now();
        return res;
    }
    if (authorizations_frozen_.load(std::memory_order_acquire)) {
        res.code = SimErrorCode::kRealtimeDeadlineExceeded;
        res.interval_start = clock_->Now();
        res.interval_end = clock_->Now();
        return res;
    }

    const RationalTime t_start = clock_->Now();
    RationalTime t_end = t_start;
    const bool has_explicit_period = stepping_config_.tick_period.has_value();
    bool reached_full_interval = false;

    if (has_explicit_period) {
        const uint64_t next_idx = auto_interval_index_ + 1;
        const RationalTime full_end =
            clock_->LogicalOrigin() +
            (*stepping_config_.tick_period * static_cast<int64_t>(next_idx));
        if (clamp_end.has_value() && full_end > *clamp_end) {
            t_end = *clamp_end;
            reached_full_interval = false;
        } else {
            t_end = full_end;
            reached_full_interval = true;
        }
    } else {
        auto next_ev = PeekNextEventTime();
        if (next_ev.has_value() && (!clamp_end.has_value() || *next_ev <= *clamp_end)) {
            t_end = *next_ev;
            reached_full_interval = true;
        } else if (clamp_end.has_value() && *clamp_end > t_start) {
            t_end = *clamp_end;
            reached_full_interval = false;
        } else {
            res.interval_start = t_start;
            res.interval_end = t_start;
            res.code = SimErrorCode::kOk;
            return res;
        }
    }

    res.interval_start = t_start;
    res.interval_end = t_end;
    const uint64_t pace_seq = auto_interval_index_ + 1;

    // Execute batches up to t_end. In RealTime mode, pace to each batch's scheduled release
    // time BEFORE executing that timestamp batch (and allow WakeUp on Stop/Reset/urgent input).
    while (true) {
        if (cancel_requested_.exchange(false, std::memory_order_seq_cst)) {
            res.interval_end = clock_->Now();
            res.step_or_interval_index = auto_interval_index_;
            res.code = SimErrorCode::kStepCancelled;
            return res;
        }

        bool has_batch_in_interval = false;
        RationalTime target_t = t_end;

        if (stepping_config_.mode == SteppingMode::kRealTime) {
            bool should_break = false;
            bool should_continue = false;
            {
                // Arm pacing_in_progress_ BEFORE draining & peeking so no concurrent
                // SubmitThreadSafeEvent() can slip into a lost-wakeup window.
                ScopedAtomicFlag guard(pacing_in_progress_);

                auto next_ev = PeekNextEventTime();
                has_batch_in_interval = next_ev.has_value() && *next_ev <= t_end;
                target_t = has_batch_in_interval ? *next_ev : t_end;

                if (!has_batch_in_interval && clock_->Now() >= t_end) {
                    should_break = true;
                } else if (cancel_requested_.exchange(false, std::memory_order_seq_cst)) {
                    res.interval_end = clock_->Now();
                    res.step_or_interval_index = auto_interval_index_;
                    res.code = SimErrorCode::kStepCancelled;
                    return res;
                } else {
                    PacingResult pacing = clock_->PaceTo(
                        target_t,
                        stepping_config_.strict,
                        stepping_config_.strict_deadline_allowance_ns,
                        "master_scheduler",
                        pace_seq);
                    res.pacing = pacing;
                    if (pacing.interrupted) {
                        if (cancel_requested_.exchange(false, std::memory_order_seq_cst)) {
                            res.interval_end = clock_->Now();
                            res.step_or_interval_index = auto_interval_index_;
                            res.code = SimErrorCode::kStepCancelled;
                            return res;
                        }
                        // Non-cancel wake (e.g., external event submission): re-drain external
                        // submissions and re-pace to the current earliest target_t.
                        should_continue = true;
                    } else if (pacing.status == SimErrorCode::kRealtimeDeadlineExceeded) {
                        authorizations_frozen_.store(true, std::memory_order_release);
                        last_violation_ = pacing.violation;
                        res.interval_end = clock_->Now();
                        res.step_or_interval_index = auto_interval_index_;
                        res.code = SimErrorCode::kRealtimeDeadlineExceeded;
                        if (on_deadline_exceeded_ && pacing.violation.has_value()) {
                            on_deadline_exceeded_(*pacing.violation);
                        }
                        return res;
                    }
                }
            }
            if (should_break) {
                break;
            }
            if (should_continue) {
                continue;
            }
        } else {
            auto next_ev = PeekNextEventTime();
            has_batch_in_interval = next_ev.has_value() && *next_ev <= t_end;
            target_t = has_batch_in_interval ? *next_ev : t_end;
            if (!has_batch_in_interval && clock_->Now() >= t_end) {
                break;
            }
        }

        if (has_batch_in_interval) {
            BatchResult br = RunNextBatch(target_t);
            if (!br.executed) {
                break;
            }
            ++res.batches_executed;
            res.events_executed += br.events_executed;
        } else {
            clock_->AdvanceTo(t_end);
            break;
        }
    }

    if (reached_full_interval) {
        ++auto_interval_index_;
    }
    res.step_or_interval_index = auto_interval_index_;
    res.interval_end = clock_->Now();
    res.code = SimErrorCode::kOk;
    return res;
}

StepAdvanceResult MasterScheduler::RunUntil(RationalTime target_end) {
    StepAdvanceResult total;
    if (stepping_config_.mode == SteppingMode::kSynchronous) {
        total.code = SimErrorCode::kModeMismatch;
        total.interval_start = clock_->Now();
        total.interval_end = clock_->Now();
        return total;
    }

    total.interval_start = clock_->Now();
    while (clock_->Now() < target_end) {
        StepAdvanceResult part = RunAutoInterval(target_end);
        total.batches_executed += part.batches_executed;
        total.events_executed += part.events_executed;
        total.step_or_interval_index = part.step_or_interval_index;
        total.pacing = part.pacing;
        if (part.code != SimErrorCode::kOk) {
            total.code = part.code;
            total.interval_end = clock_->Now();
            return total;
        }
        if (part.interval_end <= part.interval_start) {
            // No progress possible; advance directly to target_end.
            clock_->AdvanceTo(target_end);
            break;
        }
    }
    total.interval_end = clock_->Now();
    total.code = SimErrorCode::kOk;
    return total;
}

void MasterScheduler::RegisterOneShotCallback(const std::string& callback_key,
                                              TaskCallback callback) {
    if (callback_key.empty()) return;
    oneshot_callback_registry_[callback_key] = std::move(callback);
}

void MasterScheduler::UnregisterOneShotCallback(const std::string& callback_key) {
    oneshot_callback_registry_.erase(callback_key);
}

void MasterScheduler::ClearOneShotCallbackRegistry() {
    oneshot_callback_registry_.clear();
}

TaskHandle MasterScheduler::ScheduleNamedOneShot(RationalTime t,
                                                 ExecutionPhase stage,
                                                 uint64_t stable_task_id,
                                                 const std::string& callback_key,
                                                 uint64_t intra_task_seq,
                                                 SimErrorCode* error_out) {
    auto it = oneshot_callback_registry_.find(callback_key);
    if (callback_key.empty() || it == oneshot_callback_registry_.end()) {
        if (error_out) *error_out = SimErrorCode::kNotFound;
        return {};
    }
    // Causal & non-reentrancy checks match ScheduleAt identically.
    if (t < clock_->Now()) {
        if (error_out) *error_out = SimErrorCode::kCausalDependency;
        return {};
    }
    if (in_batch_) {
        if (t < active_batch_time_) {
            if (error_out) *error_out = SimErrorCode::kCausalDependency;
            return {};
        }
        if (t == active_batch_time_ && static_cast<uint8_t>(stage) <= active_stage_) {
            if (error_out) *error_out = SimErrorCode::kCausalDependency;
            return {};
        }
    }

    TaskHandle handle{next_handle_id_++, next_generation_++};
    active_oneshot_generations_[handle.handle_id] = handle.generation;

    QueuedEvent ev;
    ev.key.logical_time = t;
    ev.key.stage = stage;
    ev.key.stable_task_id = stable_task_id;
    ev.key.intra_task_seq = intra_task_seq;
    ev.run_batch = clock_->RunBatch();
    ev.handle = handle;
    ev.is_periodic = false;
    ev.occurrence_seq = 0;
    ev.label = callback_key;
    ev.callback_key = callback_key;
    ev.callback = it->second;
    heap_.push(std::move(ev));

    if (error_out) *error_out = SimErrorCode::kOk;
    return handle;
}

TaskCallback MasterScheduler::ResolveOneShotCallback(
    const OneShotEventSnapshot& os,
    const OneShotCallbackResolver& fallback_resolver) const {
    const std::string& key = os.callback_key.empty() ? os.label : os.callback_key;
    if (!key.empty()) {
        auto it = oneshot_callback_registry_.find(key);
        if (it != oneshot_callback_registry_.end()) {
            return it->second;
        }
    }
    if (fallback_resolver) {
        return fallback_resolver(os);
    }
    if (oneshot_resolver_) {
        return oneshot_resolver_(os);
    }
    return TaskCallback{};
}

std::vector<PeriodicTaskSnapshot> MasterScheduler::ExportPeriodicTasks() const {
    std::vector<PeriodicTaskSnapshot> out;
    out.reserve(periodic_tasks_.size());
    for (const auto& kv : periodic_tasks_) {
        const PeriodicTaskState& t = kv.second;
        PeriodicTaskSnapshot snap;
        snap.handle_id = t.handle.handle_id;
        snap.generation = t.handle.generation;
        snap.stable_task_id = t.stable_task_id;
        snap.rate_p = t.rate_p;
        snap.rate_q = t.rate_q;
        snap.phase = t.phase;
        snap.stage = t.stage;
        snap.category = t.category;
        snap.next_seq = t.next_seq;
        snap.occurrence_count = t.occurrence_count;
        snap.active = t.active;
        snap.label = t.label;
        if (clock_ != nullptr) {
            snap.next_fire_time = clock_->ReleaseAt(t.rate_p, t.rate_q, t.phase, t.next_seq);
        }
        out.push_back(std::move(snap));
    }
    std::sort(out.begin(), out.end(),
              [](const PeriodicTaskSnapshot& a, const PeriodicTaskSnapshot& b) {
                  if (a.stable_task_id != b.stable_task_id) {
                      return a.stable_task_id < b.stable_task_id;
                  }
                  return a.handle_id < b.handle_id;
              });
    return out;
}

std::vector<OneShotEventSnapshot> MasterScheduler::ExportPendingOneShotEvents() const {
    std::vector<OneShotEventSnapshot> out;
    std::priority_queue<QueuedEvent> copy = heap_;
    while (!copy.empty()) {
        const QueuedEvent& ev = copy.top();
        if (!ev.is_periodic && IsEventValid(ev)) {
            OneShotEventSnapshot snap;
            snap.handle_id = ev.handle.handle_id;
            snap.generation = ev.handle.generation;
            snap.logical_time = ev.key.logical_time;
            snap.stage = ev.key.stage;
            snap.stable_task_id = ev.key.stable_task_id;
            snap.intra_task_seq = ev.key.intra_task_seq;
            snap.label = ev.label;
            snap.callback_key = ev.callback_key.empty() ? ev.label : ev.callback_key;
            out.push_back(std::move(snap));
        }
        copy.pop();
    }
    return out;
}

bool MasterScheduler::ValidatePeriodicTasksMatch(
    const std::vector<PeriodicTaskSnapshot>& snapshots) const {
    if (snapshots.size() != periodic_tasks_.size()) {
        return false;
    }
    std::unordered_set<uint64_t> matched_handles;
    matched_handles.reserve(periodic_tasks_.size());
    for (const auto& snap : snapshots) {
        bool found = false;
        for (const auto& kv : periodic_tasks_) {
            if (matched_handles.count(kv.first) != 0) continue;
            const PeriodicTaskState& task = kv.second;
            if (task.stable_task_id == snap.stable_task_id &&
                task.stage == snap.stage &&
                task.rate_p == snap.rate_p &&
                task.rate_q == snap.rate_q &&
                task.phase == snap.phase) {
                matched_handles.insert(kv.first);
                found = true;
                break;
            }
        }
        if (!found) {
            return false;
        }
    }
    return matched_handles.size() == periodic_tasks_.size();
}

bool MasterScheduler::RestorePeriodicTaskSeqs(
    const std::vector<PeriodicTaskSnapshot>& snapshots,
    uint64_t restored_step_index,
    uint64_t restored_auto_interval_index,
    const std::vector<OneShotEventSnapshot>& pending_oneshots,
    OneShotCallbackResolver oneshot_resolver) {
    // Validate 1-to-1 periodic task match BEFORE mutating any scheduler state.
    if (!ValidatePeriodicTasksMatch(snapshots)) {
        return false;
    }

    // Clear existing heap, one-shots, external queue, and waiting table.
    while (!heap_.empty()) heap_.pop();
    active_oneshot_generations_.clear();
    {
        std::lock_guard<std::mutex> lock(external_mu_);
        external_submissions_.clear();
    }
    rejected_external_submissions_ = 0;
    rejected_submission_log_.clear();
    waiting_table_.CancelAll();

    step_index_ = restored_step_index;
    auto_interval_index_ = restored_auto_interval_index;
    authorizations_frozen_.store(false, std::memory_order_release);
    cancel_requested_.store(false, std::memory_order_seq_cst);
    last_violation_.reset();

    std::unordered_set<uint64_t> matched_handles;
    matched_handles.reserve(periodic_tasks_.size());
    for (const auto& snap : snapshots) {
        for (auto& kv : periodic_tasks_) {
            if (matched_handles.count(kv.first) != 0) continue;
            PeriodicTaskState& task = kv.second;
            if (task.stable_task_id == snap.stable_task_id &&
                task.stage == snap.stage &&
                task.rate_p == snap.rate_p &&
                task.rate_q == snap.rate_q &&
                task.phase == snap.phase) {
                matched_handles.insert(kv.first);
                task.next_seq = snap.next_seq;
                task.occurrence_count = snap.occurrence_count;
                task.active = snap.active;
                if (task.active) {
                    EnqueueNextPeriodicOccurrence(task);
                }
                break;
            }
        }
    }

    // Re-enqueue pending one-shot events at or after restored logical time,
    // re-binding callbacks via the named callback registry or fallback resolver.
    for (const auto& os : pending_oneshots) {
        if (os.logical_time < clock_->Now()) {
            continue;
        }
        TaskCallback cb = ResolveOneShotCallback(os, oneshot_resolver);
        TaskHandle handle{next_handle_id_++, next_generation_++};
        active_oneshot_generations_[handle.handle_id] = handle.generation;
        QueuedEvent ev;
        ev.key.logical_time = os.logical_time;
        ev.key.stage = os.stage;
        ev.key.stable_task_id = os.stable_task_id;
        ev.key.intra_task_seq = os.intra_task_seq;
        ev.run_batch = clock_->RunBatch();
        ev.handle = handle;
        ev.is_periodic = false;
        ev.occurrence_seq = 0;
        ev.label = os.label;
        ev.callback_key = os.callback_key.empty() ? os.label : os.callback_key;
        ev.callback = std::move(cb);
        heap_.push(std::move(ev));
    }

    return true;
}

SchedulerCheckpointState MasterScheduler::ExportCheckpointState() const {
    SchedulerCheckpointState cp;
    if (clock_ != nullptr) {
        cp.run_batch = clock_->RunBatch();
        cp.logical_time = clock_->Now();
        cp.logical_origin = clock_->LogicalOrigin();
    }
    cp.step_index = step_index_;
    cp.auto_interval_index = auto_interval_index_;
    cp.next_handle_id = next_handle_id_;
    cp.next_generation = next_generation_;
    cp.periodic_tasks = ExportPeriodicTasks();
    cp.pending_oneshot_events = ExportPendingOneShotEvents();
    return cp;
}

bool MasterScheduler::ImportCheckpointState(const SchedulerCheckpointState& cp,
                                            OneShotCallbackResolver fallback_resolver,
                                            bool restore_clock) {
    if (!ValidatePeriodicTasksMatch(cp.periodic_tasks)) {
        return false;
    }
    if (restore_clock && clock_ != nullptr) {
        const RunBatchId batch = (cp.run_batch != 0) ? cp.run_batch : clock_->RunBatch();
        clock_->RestoreFromCheckpoint(batch, cp.logical_time, cp.logical_origin);
    }
    next_handle_id_ = std::max(next_handle_id_, std::max<uint64_t>(1, cp.next_handle_id));
    next_generation_ = std::max(next_generation_, std::max<uint64_t>(1, cp.next_generation));
    return RestorePeriodicTaskSeqs(cp.periodic_tasks,
                                   cp.step_index,
                                   cp.auto_interval_index,
                                   cp.pending_oneshot_events,
                                   std::move(fallback_resolver));
}

void MasterScheduler::ResetForNewBatch(RunBatchId /*new_batch*/, bool keep_periodic_tasks) {
    while (!heap_.empty()) heap_.pop();
    active_oneshot_generations_.clear();
    {
        std::lock_guard<std::mutex> lock(external_mu_);
        external_submissions_.clear();
    }
    rejected_external_submissions_ = 0;
    rejected_submission_log_.clear();
    waiting_table_.CancelAll();
    step_index_ = 0;
    auto_interval_index_ = 0;
    in_batch_ = false;
    active_stage_ = 0;
    authorizations_frozen_.store(false, std::memory_order_release);
    cancel_requested_.store(false, std::memory_order_seq_cst);
    last_violation_.reset();
    execution_log_.clear();

    if (keep_periodic_tasks) {
        for (auto& kv : periodic_tasks_) {
            PeriodicTaskState& task = kv.second;
            if (!task.active) continue;
            task.occurrence_count = 0;
            task.next_seq = ComputeInitialPeriodicSeq(task.rate_p, task.rate_q, task.phase);
            EnqueueNextPeriodicOccurrence(task);
        }
    } else {
        periodic_tasks_.clear();
    }
}

}  // namespace gs
