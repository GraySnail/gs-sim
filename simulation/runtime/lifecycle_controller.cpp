#include "simulation/runtime/lifecycle_controller.hpp"

#include <utility>

#include "engine/core/platform/linux_platform.hpp"

namespace gs {

namespace {

struct ScopedLockedFlag {
    bool& flag;
    std::condition_variable& cv;
    ScopedLockedFlag(bool& f, std::condition_variable& c) : flag(f), cv(c) { flag = true; }
    ~ScopedLockedFlag() {
        flag = false;
        cv.notify_all();
    }
};

}  // namespace

const char* LifecycleStateToString(LifecycleState state) {
    switch (state) {
        case LifecycleState::kCreated: return "Created";
        case LifecycleState::kInitialized: return "Initialized";
        case LifecycleState::kLoadingScene: return "LoadingScene";
        case LifecycleState::kWarmup: return "Warmup";
        case LifecycleState::kReady: return "Ready";
        case LifecycleState::kRunning: return "Running";
        case LifecycleState::kPaused: return "Paused";
        case LifecycleState::kStopping: return "Stopping";
        case LifecycleState::kStopped: return "Stopped";
        case LifecycleState::kDestroyed: return "Destroyed";
        case LifecycleState::kError: return "Error";
        case LifecycleState::kRecovery: return "Recovery";
    }
    return "Unknown";
}

LifecycleController::LifecycleController(IWallClock* wall_clock, RuntimeHooks hooks)
    : hooks_(std::move(hooks)),
      clock_(wall_clock, 1, RationalTime(0, 1)),
      scheduler_(&clock_),
      rng_manager_(0) {
    scheduler_.SetDeadlineViolationCallback([this](const DeadlineViolation& v) {
        if (hooks_.on_deadline_violation) {
            hooks_.on_deadline_violation(v);
        }
    });
}

void LifecycleController::SetHooks(RuntimeHooks hooks) {
    std::lock_guard<std::mutex> lock(mu_);
    hooks_ = std::move(hooks);
}

void LifecycleController::SetPauseSupported(bool supported) {
    std::lock_guard<std::mutex> lock(mu_);
    pause_supported_ = supported;
}

LifecycleState LifecycleController::State() const {
    std::lock_guard<std::mutex> lock(mu_);
    return state_;
}

RunBatchId LifecycleController::RunBatch() const {
    std::lock_guard<std::mutex> lock(mu_);
    return run_batch_;
}

bool LifecycleController::IsAtSafeBoundary() const {
    std::lock_guard<std::mutex> lock(mu_);
    return safe_boundary_ && !step_in_progress_ && !auto_interval_in_progress_ &&
           !checkpoint_in_progress_ && !transition_in_progress_ &&
           pending_callbacks_ == 0;
}

bool LifecycleController::IsInWarmup() const {
    std::lock_guard<std::mutex> lock(mu_);
    return in_warmup_;
}

SimErrorCode LifecycleController::LastErrorCode() const {
    std::lock_guard<std::mutex> lock(mu_);
    return last_error_code_;
}

std::string LifecycleController::LastErrorMessage() const {
    std::lock_guard<std::mutex> lock(mu_);
    return last_error_message_;
}

void LifecycleController::SetPendingCallbacks(uint32_t count) {
    std::lock_guard<std::mutex> lock(mu_);
    pending_callbacks_ = count;
    if (count > 0) {
        safe_boundary_ = false;
    } else {
        if (!step_in_progress_ && !auto_interval_in_progress_ &&
            !checkpoint_in_progress_ && !transition_in_progress_) {
            safe_boundary_ = true;
            if (pause_pending_ && state_ == LifecycleState::kRunning) {
                state_ = LifecycleState::kPaused;
                pause_pending_ = false;
                paused_time_ = clock_.Now();
                clock_.MarkPaused();
            }
        }
        cv_step_done_.notify_all();
    }
}

void LifecycleController::MarkSafeBoundary(bool safe) {
    std::lock_guard<std::mutex> lock(mu_);
    safe_boundary_ = safe;
}

SimErrorCode LifecycleController::ValidateTimeConfig(const TimeConfig& tc) {
    if (tc.mode == SteppingMode::kSynchronous) {
        if (tc.tick_period_auto || tc.tick_period.has_value()) {
            return SimErrorCode::kTimeModeConflict;
        }
        if (!tc.step_period.has_value() || *tc.step_period <= RationalTime(0, 1)) {
            return SimErrorCode::kInvalidFrequency;
        }
        if (tc.step_timeout_ms <= 0) {
            return SimErrorCode::kInvalidArgument;
        }
    } else {
        if (tc.step_period.has_value()) {
            return SimErrorCode::kTimeModeConflict;
        }
        if (tc.tick_period.has_value() && *tc.tick_period <= RationalTime(0, 1)) {
            return SimErrorCode::kInvalidFrequency;
        }
    }
    return SimErrorCode::kOk;
}

SimErrorCode LifecycleController::ApplySteppingFromConfig(const EffectiveConfig& cfg) {
    SteppingConfig sc;
    sc.mode = cfg.run.time.mode;
    if (cfg.run.time.step_period.has_value()) {
        sc.step_period = *cfg.run.time.step_period;
    }
    if (!cfg.run.time.tick_period_auto && cfg.run.time.tick_period.has_value()) {
        sc.tick_period = cfg.run.time.tick_period;
    } else {
        sc.tick_period = std::nullopt;
    }
    sc.strict = cfg.run.time.strict;
    return scheduler_.ConfigureStepping(sc);
}

SimErrorCode LifecycleController::Initialize(const EffectiveConfig& config) {
    std::lock_guard<std::mutex> lock(mu_);
    if (state_ != LifecycleState::kCreated) {
        return SimErrorCode::kInvalidState;
    }
    const SimErrorCode valid = ValidateTimeConfig(config.run.time);
    if (valid != SimErrorCode::kOk) {
        last_error_code_ = valid;
        last_error_message_ = "Invalid time configuration during Initialize";
        return valid;
    }
    config_ = config;
    initialized_ = true;
    const SimErrorCode sc_err = ApplySteppingFromConfig(config_);
    if (sc_err != SimErrorCode::kOk) {
        return sc_err;
    }
    rng_manager_.Reset(config_.run.seed);
    state_ = LifecycleState::kInitialized;
    return SimErrorCode::kOk;
}

SimErrorCode LifecycleController::InitializeFromFile(const std::string& run_yaml_path,
                                                     const ConfigLoadOptions& options) {
    ConfigLoadResult loaded = LoadEffectiveConfig(run_yaml_path, options);
    if (!loaded.ok) {
        std::lock_guard<std::mutex> lock(mu_);
        SimErrorCode code = loaded.diagnostics.empty()
                                ? SimErrorCode::kInvalidArgument
                                : loaded.diagnostics.front().code;
        last_error_code_ = code;
        last_error_message_ = loaded.diagnostics.empty()
                                  ? "Failed to load config"
                                  : loaded.diagnostics.front().message;
        return code;
    }
    return Initialize(loaded.config);
}

SimErrorCode LifecycleController::LoadAndWarmupInternalLocked(std::unique_lock<std::mutex>& lock,
                                                              const EffectiveConfig& cfg,
                                                              bool keep_periodic_tasks) {
    state_ = LifecycleState::kLoadingScene;
    safe_boundary_ = false;
    completed_requests_.clear();
    cv_step_done_.notify_all();

    const SimErrorCode sc_err = ApplySteppingFromConfig(cfg);
    if (sc_err != SimErrorCode::kOk) {
        state_ = LifecycleState::kStopped;
        cv_step_done_.notify_all();
        return sc_err;
    }

    const RunBatchId batch = run_batch_;
    auto was_preempted = [&]() {
        return state_ == LifecycleState::kError || state_ == LifecycleState::kDestroyed ||
               run_batch_ != batch;
    };

    if (!scheduler_.GetWaitingTable().Empty()) {
        lock.unlock();
        scheduler_.CancelAllWaiting();
        lock.lock();
        if (was_preempted()) {
            in_warmup_ = false;
            cv_step_done_.notify_all();
            return SimErrorCode::kInvalidState;
        }
    }

    clock_.ResetForNewBatch(batch, RationalTime(0, 1));
    scheduler_.ResetForNewBatch(batch, keep_periodic_tasks);
    acquisitions_.ResetForNewBatch(batch, RationalTime(0, 1));
    rng_manager_.Reset(cfg.run.seed);

    auto on_load = hooks_.on_load_scene;
    auto on_warmup = hooks_.on_warmup;
    auto on_reset_init = hooks_.on_reset_initial_state;
    auto on_stop = hooks_.on_stop_batch;

    if (on_load) {
        lock.unlock();
        const SimErrorCode load_rc = on_load(cfg, batch);
        lock.lock();
        if (was_preempted()) {
            in_warmup_ = false;
            cv_step_done_.notify_all();
            return SimErrorCode::kInvalidState;
        }
        if (load_rc != SimErrorCode::kOk) {
            if (on_stop) {
                lock.unlock();
                on_stop(batch, "load_failed");
                lock.lock();
                if (was_preempted()) {
                    in_warmup_ = false;
                    cv_step_done_.notify_all();
                    return SimErrorCode::kInvalidState;
                }
            }
            acquisitions_.DiscardAll("load_failed");
            last_error_code_ = load_rc;
            last_error_message_ = "Scene load failed";
            state_ = LifecycleState::kStopped;
            cv_step_done_.notify_all();
            return load_rc;
        }
    }

    // Isolated Warmup phase: runs warmup then resets initial state & RNG before formal ticks.
    state_ = LifecycleState::kWarmup;
    in_warmup_ = true;

    if (on_warmup) {
        lock.unlock();
        const SimErrorCode warm_rc = on_warmup(cfg, batch);
        lock.lock();
        if (was_preempted()) {
            in_warmup_ = false;
            cv_step_done_.notify_all();
            return SimErrorCode::kInvalidState;
        }
        if (warm_rc != SimErrorCode::kOk) {
            in_warmup_ = false;
            if (on_stop) {
                lock.unlock();
                on_stop(batch, "warmup_failed");
                lock.lock();
                if (was_preempted()) {
                    cv_step_done_.notify_all();
                    return SimErrorCode::kInvalidState;
                }
            }
            acquisitions_.DiscardAll("warmup_failed");
            last_error_code_ = warm_rc;
            last_error_message_ = "Warmup failed";
            state_ = LifecycleState::kStopped;
            cv_step_done_.notify_all();
            return warm_rc;
        }
    }

    if (!scheduler_.GetWaitingTable().Empty()) {
        lock.unlock();
        scheduler_.CancelAllWaiting();
        lock.lock();
        if (was_preempted()) {
            in_warmup_ = false;
            cv_step_done_.notify_all();
            return SimErrorCode::kInvalidState;
        }
    }

    // Reset isolated warmup mutations so formal ticks start from clean t=0 & fresh RNG.
    clock_.ResetForNewBatch(batch, RationalTime(0, 1));
    scheduler_.ResetForNewBatch(batch, true /*keep registered periodic tasks*/);
    acquisitions_.ResetForNewBatch(batch, RationalTime(0, 1));
    rng_manager_.Reset(cfg.run.seed);

    if (on_reset_init) {
        lock.unlock();
        const SimErrorCode reset_rc = on_reset_init(batch);
        lock.lock();
        if (was_preempted()) {
            in_warmup_ = false;
            cv_step_done_.notify_all();
            return SimErrorCode::kInvalidState;
        }
        if (reset_rc != SimErrorCode::kOk) {
            in_warmup_ = false;
            if (on_stop) {
                lock.unlock();
                on_stop(batch, "warmup_reset_failed");
                lock.lock();
                if (was_preempted()) {
                    cv_step_done_.notify_all();
                    return SimErrorCode::kInvalidState;
                }
            }
            last_error_code_ = reset_rc;
            last_error_message_ = "Post-warmup initial state reset failed";
            state_ = LifecycleState::kStopped;
            cv_step_done_.notify_all();
            return reset_rc;
        }
    }

    in_warmup_ = false;
    config_ = cfg;
    state_ = LifecycleState::kReady;
    safe_boundary_ = true;
    pending_callbacks_ = 0;
    cv_step_done_.notify_all();
    return SimErrorCode::kOk;
}

SimErrorCode LifecycleController::LoadScene() {
    std::unique_lock<std::mutex> lock(mu_);
    if (checkpoint_in_progress_) {
        return SimErrorCode::kCheckpointBusy;
    }
    if (transition_in_progress_) {
        return SimErrorCode::kInvalidState;
    }
    if (state_ != LifecycleState::kInitialized && state_ != LifecycleState::kStopped) {
        return SimErrorCode::kInvalidState;
    }
    ScopedLockedFlag transition_guard(transition_in_progress_, cv_step_done_);
    if (state_ == LifecycleState::kStopped) {
        ++run_batch_;
    }
    const EffectiveConfig cfg_copy = config_;
    return LoadAndWarmupInternalLocked(lock, cfg_copy, false);
}

SimErrorCode LifecycleController::Start() {
    std::lock_guard<std::mutex> lock(mu_);
    if (checkpoint_in_progress_) {
        return SimErrorCode::kCheckpointBusy;
    }
    if (transition_in_progress_ || state_ != LifecycleState::kReady) {
        return SimErrorCode::kInvalidState;
    }
    pause_pending_ = false;
    pause_interrupted_ = false;
    active_step_cancelled_ = false;
    safe_boundary_ = true;
    scheduler_.ClearCancelRequest();
    // Anchor wall clock at Start() while preserving restored logical time if any.
    if (clock_.Now() == clock_.LogicalOrigin()) {
        clock_.ResetForNewBatch(run_batch_, clock_.LogicalOrigin());
    } else {
        clock_.RestoreFromCheckpoint(run_batch_, clock_.Now(), clock_.LogicalOrigin());
    }
    state_ = LifecycleState::kRunning;
    return SimErrorCode::kOk;
}

StepResult LifecycleController::Step(uint64_t request_id) {
    std::unique_lock<std::mutex> lock(mu_);
    StepResult res;
    res.request_id = request_id;
    res.run_batch = run_batch_;
    res.committed_time = clock_.Now();

    // Operation Matrix priority rule: non-synchronous mode ALWAYS returns MODE_MISMATCH first
    // (even when Paused or while another transaction is active), unless Destroyed/uninitialized.
    if (state_ == LifecycleState::kDestroyed || !initialized_) {
        res.code = SimErrorCode::kInvalidState;
        return res;
    }
    if (config_.run.time.mode != SteppingMode::kSynchronous) {
        res.code = SimErrorCode::kModeMismatch;
        return res;
    }

    // Check idempotent cache for already-completed request in this run_batch.
    auto cached = completed_requests_.find(request_id);
    if (cached != completed_requests_.end()) {
        StepResult hit = cached->second;
        hit.idempotent_hit = true;
        return hit;
    }

    // If a step is currently in progress:
    // - Same request_id => idempotent query (wait for terminal outcome of that request).
    // - Different request_id => STEP_IN_PROGRESS.
    if (step_in_progress_) {
        if (request_id == active_request_id_) {
            const RunBatchId my_batch = run_batch_;
            cv_step_done_.wait(lock, [&]() {
                return !step_in_progress_ || active_request_id_ != request_id ||
                       run_batch_ != my_batch;
            });
            auto it = completed_requests_.find(request_id);
            if (it != completed_requests_.end() && run_batch_ == my_batch) {
                StepResult hit = it->second;
                hit.idempotent_hit = true;
                return hit;
            }
            res.code = SimErrorCode::kStepCancelled;
            res.was_cancelled = true;
            res.committed_time = clock_.Now();
            return res;
        }
        res.code = SimErrorCode::kStepInProgress;
        return res;
    }

    if (checkpoint_in_progress_) {
        res.code = SimErrorCode::kCheckpointBusy;
        return res;
    }
    if (transition_in_progress_) {
        res.code = SimErrorCode::kInvalidState;
        return res;
    }

    // Allowed states for sync Step: Running or Paused (single-step returns to Paused).
    if (state_ != LifecycleState::kRunning && state_ != LifecycleState::kPaused) {
        res.code = SimErrorCode::kInvalidState;
        return res;
    }

    // If a Pause is pending, block new authorizations.
    if (pause_pending_) {
        res.code = SimErrorCode::kInvalidState;
        return res;
    }

    const bool started_from_paused = (state_ == LifecycleState::kPaused);
    const RunBatchId my_batch = run_batch_;
    const int64_t timeout_ms = config_.run.time.step_timeout_ms;
    const int64_t start_mono_ns = MonotonicNowNs();
    const int64_t deadline_mono_ns =
        (timeout_ms > 0) ? (start_mono_ns + timeout_ms * 1000000LL) : 0;

    step_in_progress_ = true;
    active_request_id_ = request_id;
    active_step_cancelled_ = false;
    safe_boundary_ = false;
    cancel_token_ = std::make_shared<std::atomic<bool>>(false);

    StepExecutionContext ctx;
    ctx.run_batch = my_batch;
    ctx.request_id = request_id;
    ctx.next_step_index = scheduler_.StepIndex() + 1;
    ctx.cancel_requested = cancel_token_;
    ctx.clock = &clock_;
    ctx.scheduler = &scheduler_;
    ctx.acquisitions = &acquisitions_;
    ctx.deadline_monotonic_ns = deadline_mono_ns;

    auto exec_hook = hooks_.on_execute_step;

    // Release control mutex during step execution so Pause/Stop/Reset/Checkpoint/concurrent Step
    // are processed without holding callback locks.
    lock.unlock();

    SimErrorCode exec_rc = SimErrorCode::kOk;
    if (exec_hook) {
        exec_rc = exec_hook(ctx);
    } else {
        StepAdvanceResult adv = scheduler_.Step();
        exec_rc = adv.code;
    }
    const int64_t end_mono_ns = MonotonicNowNs();

    lock.lock();

    // Resolve terminal status by server first-committed outcome.
    res.run_batch = my_batch;
    res.committed_time = clock_.Now();
    res.step_index = scheduler_.StepIndex();

    if (active_step_cancelled_ || cancel_token_->load(std::memory_order_acquire) ||
        exec_rc == SimErrorCode::kStepCancelled) {
        res.code = SimErrorCode::kStepCancelled;
        res.was_cancelled = true;
        pause_pending_ = false;
        pause_interrupted_ = true;
    } else if (state_ == LifecycleState::kError || state_ == LifecycleState::kDestroyed ||
               run_batch_ != my_batch) {
        res.code = SimErrorCode::kStepCancelled;
        res.was_cancelled = true;
        pause_pending_ = false;
        pause_interrupted_ = true;
    } else {
        // Enforce step_timeout_ms monotonic wall-clock deadline when configured (> 0).
        if (exec_rc == SimErrorCode::kOk && deadline_mono_ns > 0 && end_mono_ns > deadline_mono_ns) {
            exec_rc = SimErrorCode::kDeliveryAckTimeout;
        }
        if (exec_rc == SimErrorCode::kOk) {
            res.code = SimErrorCode::kOk;
            safe_boundary_ = (pending_callbacks_ == 0);
            if (pause_pending_ && pending_callbacks_ == 0) {
                state_ = LifecycleState::kPaused;
                pause_pending_ = false;
                paused_time_ = res.committed_time;
                clock_.MarkPaused();
            } else if (started_from_paused) {
                state_ = LifecycleState::kPaused;
            }
        } else {
            res.code = exec_rc;
            // Clear pause_pending_ when Step() returns an error so future operations are not wedged.
            pause_pending_ = false;
            pause_interrupted_ = true;
            last_error_code_ = exec_rc;
            last_error_message_ = (exec_rc == SimErrorCode::kDeliveryAckTimeout)
                                      ? "Step exceeded step_timeout_ms deadline"
                                      : (std::string("Step failed: ") + SimErrorCodeToString(exec_rc));
            if (exec_rc == SimErrorCode::kRealtimeDeadlineExceeded) {
                state_ = LifecycleState::kError;
                safe_boundary_ = false;
            } else {
                safe_boundary_ = (pending_callbacks_ == 0);
                if (started_from_paused) {
                    state_ = LifecycleState::kPaused;
                }
            }
        }
    }

    if (run_batch_ == my_batch) {
        completed_requests_[request_id] = res;
    }
    step_in_progress_ = false;
    active_request_id_ = 0;
    cv_step_done_.notify_all();
    return res;
}

StepAdvanceResult LifecycleController::ExecuteAutoInterval() {
    std::unique_lock<std::mutex> lock(mu_);
    StepAdvanceResult res;
    res.interval_start = clock_.Now();
    res.interval_end = clock_.Now();

    if (state_ == LifecycleState::kDestroyed || !initialized_) {
        res.code = SimErrorCode::kInvalidState;
        return res;
    }
    if (config_.run.time.mode == SteppingMode::kSynchronous) {
        res.code = SimErrorCode::kModeMismatch;
        return res;
    }
    if (checkpoint_in_progress_) {
        res.code = SimErrorCode::kCheckpointBusy;
        return res;
    }
    if (transition_in_progress_ || state_ != LifecycleState::kRunning || pause_pending_) {
        res.code = SimErrorCode::kInvalidState;
        return res;
    }
    if (auto_interval_in_progress_) {
        res.code = SimErrorCode::kStepInProgress;
        return res;
    }

    const RunBatchId my_batch = run_batch_;
    auto_interval_in_progress_ = true;
    active_step_cancelled_ = false;
    safe_boundary_ = false;
    cancel_token_ = std::make_shared<std::atomic<bool>>(false);
    scheduler_.ClearCancelRequest();
    auto token = cancel_token_;
    auto auto_hook = hooks_.on_execute_auto_interval;

    lock.unlock();

    if (auto_hook) {
        res.code = auto_hook(my_batch, token, &scheduler_);
        res.interval_end = clock_.Now();
    } else {
        res = scheduler_.RunAutoInterval();
    }

    lock.lock();

    if (active_step_cancelled_ || token->load(std::memory_order_acquire) ||
        res.code == SimErrorCode::kStepCancelled ||
        state_ == LifecycleState::kError || state_ == LifecycleState::kDestroyed ||
        run_batch_ != my_batch) {
        if (res.code == SimErrorCode::kOk) {
            res.code = SimErrorCode::kStepCancelled;
        }
        pause_pending_ = false;
        pause_interrupted_ = true;
    } else if (res.code == SimErrorCode::kRealtimeDeadlineExceeded) {
        scheduler_.FreezeAuthorizations();
        last_error_code_ = SimErrorCode::kRealtimeDeadlineExceeded;
        last_error_message_ = "Strict real-time deadline exceeded";
        state_ = LifecycleState::kError;
        safe_boundary_ = false;
        pause_pending_ = false;
        pause_interrupted_ = true;
    } else if (res.code == SimErrorCode::kOk) {
        safe_boundary_ = (pending_callbacks_ == 0);
        if (pause_pending_ && pending_callbacks_ == 0) {
            state_ = LifecycleState::kPaused;
            pause_pending_ = false;
            paused_time_ = clock_.Now();
            clock_.MarkPaused();
        }
    } else {
        safe_boundary_ = (pending_callbacks_ == 0);
        pause_pending_ = false;
        pause_interrupted_ = true;
        last_error_code_ = res.code;
        last_error_message_ = std::string("Auto interval failed: ") + SimErrorCodeToString(res.code);
    }

    auto_interval_in_progress_ = false;
    cv_step_done_.notify_all();
    return res;
}

PauseResult LifecycleController::Pause() {
    std::unique_lock<std::mutex> lock(mu_);
    PauseResult res;
    res.paused_time = clock_.Now();

    // Strict HIL or unsupported pause configurations reject Pause with INVALID_STATE.
    const bool is_strict_rt =
        (config_.run.time.mode == SteppingMode::kRealTime && config_.run.time.strict);
    if (is_strict_rt || !pause_supported_) {
        res.code = SimErrorCode::kInvalidState;
        return res;
    }
    if (checkpoint_in_progress_ || transition_in_progress_ || state_ != LifecycleState::kRunning) {
        res.code = SimErrorCode::kInvalidState;
        return res;
    }

    pause_pending_ = true;
    pause_interrupted_ = false;

    if (step_in_progress_ || auto_interval_in_progress_ || pending_callbacks_ > 0) {
        // Block next authorization; wait for in-flight step/interval and pending callbacks to drain.
        cv_step_done_.wait(lock, [&]() {
            return (!step_in_progress_ && !auto_interval_in_progress_ &&
                    pending_callbacks_ == 0) ||
                   pause_interrupted_ ||
                   state_ == LifecycleState::kError ||
                   state_ == LifecycleState::kDestroyed;
        });
        if (pause_interrupted_ || state_ == LifecycleState::kError ||
            state_ == LifecycleState::kDestroyed) {
            pause_pending_ = false;
            res.code = SimErrorCode::kStepCancelled;
            res.paused_time = clock_.Now();
            return res;
        }
        if (state_ == LifecycleState::kRunning) {
            pause_pending_ = false;
            state_ = LifecycleState::kPaused;
            paused_time_ = clock_.Now();
            clock_.MarkPaused();
        }
        if (state_ != LifecycleState::kPaused) {
            res.code = SimErrorCode::kStepCancelled;
            res.paused_time = clock_.Now();
            return res;
        }
        res.code = SimErrorCode::kOk;
        res.paused_time = paused_time_;
        return res;
    }

    // Idle at safe boundary with zero pending callbacks: transition immediately to Paused.
    pause_pending_ = false;
    state_ = LifecycleState::kPaused;
    paused_time_ = clock_.Now();
    clock_.MarkPaused();
    res.code = SimErrorCode::kOk;
    res.paused_time = paused_time_;
    return res;
}

SimErrorCode LifecycleController::Resume() {
    std::lock_guard<std::mutex> lock(mu_);
    if (checkpoint_in_progress_) {
        return SimErrorCode::kCheckpointBusy;
    }
    if (transition_in_progress_ || state_ != LifecycleState::kPaused) {
        return SimErrorCode::kInvalidState;
    }
    if (step_in_progress_) {
        return SimErrorCode::kStepInProgress;
    }
    if (config_.run.time.mode == SteppingMode::kRealTime && !config_.run.time.strict) {
        // Non-strict real-time Resume re-anchors schedule (preserving S) and bumps pacing_version.
        clock_.ReanchorForResume();
    } else {
        // Synchronous & Fast modes: clear paused state and accumulate paused wall time without
        // bumping pacing_version or reanchoring RT schedule.
        clock_.MarkResumed();
    }
    scheduler_.ClearCancelRequest();
    state_ = LifecycleState::kRunning;
    return SimErrorCode::kOk;
}

SimErrorCode LifecycleController::StopInternalLocked(std::unique_lock<std::mutex>& lock,
                                                     const std::string& reason) {
    // Interrupt any pending Pause and request cancellation of any sleeping real-time pacer.
    if (pause_pending_) {
        pause_pending_ = false;
        pause_interrupted_ = true;
    }
    scheduler_.RequestCancel();

    state_ = LifecycleState::kStopping;
    const RunBatchId batch = run_batch_;

    if (step_in_progress_ || auto_interval_in_progress_) {
        active_step_cancelled_ = true;
        if (cancel_token_) {
            cancel_token_->store(true, std::memory_order_release);
        }
        auto on_cancel = hooks_.on_cancel_inflight;
        if (on_cancel) {
            lock.unlock();
            on_cancel(batch, reason);
            lock.lock();
        }
        cv_step_done_.notify_all();
        cv_step_done_.wait(lock, [&]() {
            return !step_in_progress_ && !auto_interval_in_progress_;
        });
    }

    // Invoke waiting-table cancellation callbacks outside mu_ so user callbacks cannot
    // deadlock on LifecycleController::mu_.
    lock.unlock();
    scheduler_.CancelAllWaiting();
    lock.lock();

    acquisitions_.DiscardAll(reason);

    auto on_stop = hooks_.on_stop_batch;
    if (on_stop) {
        lock.unlock();
        on_stop(batch, reason);
        lock.lock();
    }

    if (state_ != LifecycleState::kError && state_ != LifecycleState::kDestroyed) {
        state_ = LifecycleState::kStopped;
        safe_boundary_ = true;
    }
    pending_callbacks_ = 0;
    cv_step_done_.notify_all();
    return SimErrorCode::kOk;
}

SimErrorCode LifecycleController::Stop() {
    std::unique_lock<std::mutex> lock(mu_);
    if (state_ == LifecycleState::kStopped) {
        // Idempotent Stop.
        return SimErrorCode::kOk;
    }
    if (state_ == LifecycleState::kStopping) {
        // Wait for state_ != kStopping (not state_ == kStopped) to avoid deadlock when
        // a concurrent Reset(), Reload(), or EnterError() transitions past kStopped.
        cv_step_done_.wait(lock, [&]() { return state_ != LifecycleState::kStopping; });
        return (state_ == LifecycleState::kStopped) ? SimErrorCode::kOk : SimErrorCode::kInvalidState;
    }
    if (checkpoint_in_progress_) {
        return SimErrorCode::kCheckpointBusy;
    }
    if (transition_in_progress_) {
        return SimErrorCode::kInvalidState;
    }
    if (state_ != LifecycleState::kReady &&
        state_ != LifecycleState::kRunning &&
        state_ != LifecycleState::kPaused &&
        state_ != LifecycleState::kError) {
        return SimErrorCode::kInvalidState;
    }
    ScopedLockedFlag transition_guard(transition_in_progress_, cv_step_done_);
    return StopInternalLocked(lock, "stop");
}

SimErrorCode LifecycleController::Reset() {
    std::unique_lock<std::mutex> lock(mu_);
    if (checkpoint_in_progress_) {
        return SimErrorCode::kCheckpointBusy;
    }
    if (transition_in_progress_) {
        return SimErrorCode::kInvalidState;
    }
    if (state_ != LifecycleState::kReady &&
        state_ != LifecycleState::kRunning &&
        state_ != LifecycleState::kPaused) {
        return SimErrorCode::kInvalidState;
    }

    ScopedLockedFlag transition_guard(transition_in_progress_, cv_step_done_);
    StopInternalLocked(lock, "reset");
    if (state_ == LifecycleState::kError || state_ == LifecycleState::kDestroyed) {
        return SimErrorCode::kInvalidState;
    }
    ++run_batch_;
    const EffectiveConfig cfg_copy = config_;
    return LoadAndWarmupInternalLocked(lock, cfg_copy, true /*keep_periodic_tasks*/);
}

SimErrorCode LifecycleController::Checkpoint(CheckpointData* out) {
    if (out == nullptr) {
        return SimErrorCode::kInvalidArgument;
    }
    std::unique_lock<std::mutex> lock(mu_);
    if (state_ != LifecycleState::kPaused &&
        state_ != LifecycleState::kRunning &&
        state_ != LifecycleState::kReady) {
        return SimErrorCode::kInvalidState;
    }
    if (step_in_progress_ || auto_interval_in_progress_ ||
        checkpoint_in_progress_ || transition_in_progress_ ||
        !safe_boundary_ || pending_callbacks_ > 0) {
        return SimErrorCode::kCheckpointBusy;
    }

    ScopedLockedFlag cp_guard(checkpoint_in_progress_, cv_step_done_);

    CheckpointData cp;
    cp.schema_version = 1;
    cp.run_batch = run_batch_;
    cp.logical_time = clock_.Now();
    cp.logical_origin = clock_.LogicalOrigin();
    cp.step_index = scheduler_.StepIndex();
    cp.auto_interval_index = scheduler_.AutoIntervalIndex();
    cp.config_hash = config_.config_hash;
    cp.config_version = config_.config_version;
    cp.scenario_seed = config_.run.seed;
    cp.periodic_tasks = scheduler_.ExportPeriodicTasks();
    cp.pending_oneshot_events = scheduler_.ExportPendingOneShotEvents();
    cp.cross_step_acquisitions = acquisitions_.SerializeToJson();
    cp.stream_next_seqs = rng_manager_.AllNextSeqs();
    for (const auto& kv : cp.stream_next_seqs) {
        cp.rng_stream_seeds[kv.first] = DeterministicRng::HashString(kv.first);
    }

    const RunBatchId batch = run_batch_;
    auto serialize_hook = hooks_.on_serialize_world_state;
    if (serialize_hook) {
        lock.unlock();
        std::string blob = serialize_hook(batch);
        lock.lock();
        if (state_ == LifecycleState::kError || state_ == LifecycleState::kDestroyed ||
            run_batch_ != batch) {
            return SimErrorCode::kInvalidState;
        }
        cp.world_state_blob = std::move(blob);
    }

    *out = std::move(cp);
    return SimErrorCode::kOk;
}

SimErrorCode LifecycleController::RestoreCheckpoint(const CheckpointData& cp) {
    std::unique_lock<std::mutex> lock(mu_);
    if (state_ != LifecycleState::kStopped &&
        state_ != LifecycleState::kReady &&
        state_ != LifecycleState::kPaused) {
        return SimErrorCode::kInvalidState;
    }
    if (step_in_progress_ || auto_interval_in_progress_ ||
        checkpoint_in_progress_ || transition_in_progress_) {
        return SimErrorCode::kCheckpointBusy;
    }
    if (!cp.recoverable) {
        return SimErrorCode::kInvalidState;
    }
    if (!config_.config_hash.empty() && !cp.config_hash.empty() &&
        cp.config_hash != config_.config_hash) {
        last_error_code_ = SimErrorCode::kInvalidArgument;
        last_error_message_ = "Checkpoint config_hash mismatch: expected '" +
                              config_.config_hash + "', got '" + cp.config_hash + "'";
        return SimErrorCode::kInvalidArgument;
    }
    if (!scheduler_.ValidatePeriodicTasksMatch(cp.periodic_tasks)) {
        last_error_code_ = SimErrorCode::kInvalidArgument;
        last_error_message_ = "Checkpoint periodic task IDs do not match registered scheduler tasks";
        return SimErrorCode::kInvalidArgument;
    }

    ScopedLockedFlag cp_guard(checkpoint_in_progress_, cv_step_done_);

    const bool stay_paused = (state_ == LifecycleState::kPaused);
    if (!scheduler_.GetWaitingTable().Empty()) {
        lock.unlock();
        scheduler_.CancelAllWaiting();
        lock.lock();
        if (state_ == LifecycleState::kError || state_ == LifecycleState::kDestroyed) {
            return SimErrorCode::kInvalidState;
        }
    }

    ++run_batch_;
    const RunBatchId new_batch = run_batch_;
    completed_requests_.clear();

    clock_.RestoreFromCheckpoint(new_batch, cp.logical_time, cp.logical_origin);
    if (!scheduler_.RestorePeriodicTaskSeqs(cp.periodic_tasks,
                                            cp.step_index,
                                            cp.auto_interval_index,
                                            cp.pending_oneshot_events)) {
        last_error_code_ = SimErrorCode::kInvalidArgument;
        last_error_message_ = "Failed to restore scheduler task sequences from checkpoint";
        return SimErrorCode::kInvalidArgument;
    }
    if (!acquisitions_.DeserializeFromJson(cp.cross_step_acquisitions, new_batch)) {
        return SimErrorCode::kInvalidArgument;
    }
    rng_manager_.Reset(cp.scenario_seed);
    rng_manager_.RestoreNextSeqs(cp.stream_next_seqs);

    auto deserialize_hook = hooks_.on_deserialize_world_state;
    if (deserialize_hook) {
        lock.unlock();
        SimErrorCode rc = deserialize_hook(new_batch, cp.world_state_blob);
        lock.lock();
        if (state_ == LifecycleState::kError || state_ == LifecycleState::kDestroyed ||
            run_batch_ != new_batch) {
            return SimErrorCode::kInvalidState;
        }
        if (rc != SimErrorCode::kOk) {
            return rc;
        }
    }

    auto post_restore_warmup = hooks_.on_post_restore_warmup;
    if (post_restore_warmup) {
        const EffectiveConfig cfg_copy = config_;
        lock.unlock();
        SimErrorCode wrc = post_restore_warmup(cfg_copy, new_batch);
        lock.lock();
        if (state_ == LifecycleState::kError || state_ == LifecycleState::kDestroyed ||
            run_batch_ != new_batch) {
            return SimErrorCode::kInvalidState;
        }
        if (wrc != SimErrorCode::kOk) {
            last_error_code_ = wrc;
            last_error_message_ = "Post-restore warmup failed";
            return wrc;
        }
    }

    state_ = stay_paused ? LifecycleState::kPaused : LifecycleState::kReady;
    if (stay_paused) {
        clock_.MarkPaused();
    }
    safe_boundary_ = true;
    pending_callbacks_ = 0;
    return SimErrorCode::kOk;
}

SimErrorCode LifecycleController::Reload(const EffectiveConfig& new_config) {
    std::unique_lock<std::mutex> lock(mu_);
    if (checkpoint_in_progress_) {
        return SimErrorCode::kCheckpointBusy;
    }
    if (transition_in_progress_) {
        return SimErrorCode::kInvalidState;
    }
    if (state_ != LifecycleState::kReady &&
        state_ != LifecycleState::kRunning &&
        state_ != LifecycleState::kPaused &&
        state_ != LifecycleState::kStopped) {
        return SimErrorCode::kInvalidState;
    }

    ScopedLockedFlag transition_guard(transition_in_progress_, cv_step_done_);

    // 1. Safe-stop old batch first (cancelling any in-flight work & retiring old resources).
    if (state_ != LifecycleState::kStopped) {
        StopInternalLocked(lock, "reload");
        if (state_ == LifecycleState::kError || state_ == LifecycleState::kDestroyed) {
            return SimErrorCode::kInvalidState;
        }
    }

    // 2. Validate new configuration before staging resources. Never leave half-loaded state.
    const SimErrorCode valid = ValidateTimeConfig(new_config.run.time);
    if (valid != SimErrorCode::kOk) {
        last_error_code_ = valid;
        last_error_message_ = "Reload rejected invalid configuration";
        state_ = LifecycleState::kStopped;
        return valid;
    }

    // 3. Load and warmup into a fresh run_batch.
    ++run_batch_;
    return LoadAndWarmupInternalLocked(lock, new_config, false /*fresh periodic tasks*/);
}

SimErrorCode LifecycleController::ReloadFromFile(const std::string& run_yaml_path,
                                                 const ConfigLoadOptions& options) {
    std::unique_lock<std::mutex> lock(mu_);
    if (checkpoint_in_progress_) {
        return SimErrorCode::kCheckpointBusy;
    }
    if (transition_in_progress_) {
        return SimErrorCode::kInvalidState;
    }
    if (state_ != LifecycleState::kReady &&
        state_ != LifecycleState::kRunning &&
        state_ != LifecycleState::kPaused &&
        state_ != LifecycleState::kStopped) {
        return SimErrorCode::kInvalidState;
    }

    ScopedLockedFlag transition_guard(transition_in_progress_, cv_step_done_);

    // Safe-stop old batch first.
    if (state_ != LifecycleState::kStopped) {
        StopInternalLocked(lock, "reload");
        if (state_ == LifecycleState::kError || state_ == LifecycleState::kDestroyed) {
            return SimErrorCode::kInvalidState;
        }
    }

    const RunBatchId batch_before_load = run_batch_;
    lock.unlock();
    ConfigLoadResult loaded = LoadEffectiveConfig(run_yaml_path, options);
    lock.lock();

    if (state_ == LifecycleState::kError || state_ == LifecycleState::kDestroyed ||
        run_batch_ != batch_before_load) {
        return SimErrorCode::kInvalidState;
    }

    if (!loaded.ok) {
        SimErrorCode code = loaded.diagnostics.empty()
                                ? SimErrorCode::kInvalidArgument
                                : loaded.diagnostics.front().code;
        last_error_code_ = code;
        last_error_message_ = loaded.diagnostics.empty()
                                  ? "Reload failed config validation"
                                  : loaded.diagnostics.front().message;
        state_ = LifecycleState::kStopped;
        return code;
    }

    ++run_batch_;
    return LoadAndWarmupInternalLocked(lock, loaded.config, false);
}

SimErrorCode LifecycleController::Destroy() {
    std::lock_guard<std::mutex> lock(mu_);
    if (state_ == LifecycleState::kDestroyed) {
        return SimErrorCode::kInvalidState;
    }
    if (step_in_progress_ || auto_interval_in_progress_ ||
        checkpoint_in_progress_ || transition_in_progress_) {
        return SimErrorCode::kInvalidState;
    }
    if (state_ != LifecycleState::kCreated &&
        state_ != LifecycleState::kInitialized &&
        state_ != LifecycleState::kStopped &&
        state_ != LifecycleState::kError) {
        return SimErrorCode::kInvalidState;
    }
    state_ = LifecycleState::kDestroyed;
    cv_step_done_.notify_all();
    return SimErrorCode::kOk;
}

SimErrorCode LifecycleController::EnterError(SimErrorCode code, const std::string& reason) {
    std::unique_lock<std::mutex> lock(mu_);
    if (state_ == LifecycleState::kDestroyed) {
        return SimErrorCode::kInvalidState;
    }
    scheduler_.FreezeAuthorizations();
    scheduler_.RequestCancel();
    pause_pending_ = false;
    pause_interrupted_ = true;
    last_error_code_ = code;
    last_error_message_ = reason;

    if (step_in_progress_ || auto_interval_in_progress_) {
        active_step_cancelled_ = true;
        if (cancel_token_) {
            cancel_token_->store(true, std::memory_order_release);
        }
        auto on_cancel = hooks_.on_cancel_inflight;
        const RunBatchId batch = run_batch_;
        if (on_cancel) {
            lock.unlock();
            on_cancel(batch, reason);
            lock.lock();
        }
        cv_step_done_.notify_all();
        cv_step_done_.wait(lock, [&]() {
            return !step_in_progress_ && !auto_interval_in_progress_;
        });
    }

    if (state_ != LifecycleState::kDestroyed) {
        state_ = LifecycleState::kError;
    }
    safe_boundary_ = false;
    cv_step_done_.notify_all();

    // Invoke waiting-table cancellation callbacks outside mu_ so user callbacks cannot
    // deadlock on LifecycleController::mu_.
    lock.unlock();
    scheduler_.CancelAllWaiting();
    return SimErrorCode::kOk;
}

SimErrorCode LifecycleController::BeginRecovery() {
    std::lock_guard<std::mutex> lock(mu_);
    if (state_ != LifecycleState::kError) {
        return SimErrorCode::kInvalidState;
    }
    state_ = LifecycleState::kRecovery;
    return SimErrorCode::kOk;
}

SimErrorCode LifecycleController::FinishRecovery(bool return_to_initialized) {
    std::lock_guard<std::mutex> lock(mu_);
    if (state_ != LifecycleState::kRecovery) {
        return SimErrorCode::kInvalidState;
    }
    acquisitions_.DiscardAll("recovery");
    ++run_batch_;
    clock_.ResetForNewBatch(run_batch_, RationalTime(0, 1));
    scheduler_.ResetForNewBatch(run_batch_, false);
    completed_requests_.clear();
    safe_boundary_ = true;
    pending_callbacks_ = 0;
    state_ = return_to_initialized ? LifecycleState::kInitialized : LifecycleState::kStopped;
    return SimErrorCode::kOk;
}

}  // namespace gs
