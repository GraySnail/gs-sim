#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>

#include "engine/assets/config_loader.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"
#include "simulation/clock/simulation_clock.hpp"
#include "simulation/replay/replay_checkpoint.hpp"
#include "simulation/scheduler/cross_step_acquisition.hpp"
#include "simulation/scheduler/master_scheduler.hpp"

namespace gs {

const char* LifecycleStateToString(LifecycleState state);

struct StepExecutionContext {
    RunBatchId run_batch = 0;
    uint64_t request_id = 0;
    uint64_t next_step_index = 0;
    std::shared_ptr<std::atomic<bool>> cancel_requested;
    SimulationClock* clock = nullptr;
    MasterScheduler* scheduler = nullptr;
    CrossStepAcquisitionManager* acquisitions = nullptr;
    int64_t deadline_monotonic_ns = 0;
};

struct StepResult {
    SimErrorCode code = SimErrorCode::kOk;
    uint64_t request_id = 0;
    RunBatchId run_batch = 0;
    RationalTime committed_time{0, 1};
    uint64_t step_index = 0;
    bool idempotent_hit = false;
    bool was_cancelled = false;
};

struct PauseResult {
    SimErrorCode code = SimErrorCode::kOk;
    RationalTime paused_time{0, 1};
};

// Clean adapter callbacks decoupling sim_runtime from sim_world, sim_sensors, sim_gpu, and sim_io.
struct RuntimeHooks {
    // Load scene/world resources for the new batch. Return non-kOk to abort load cleanly.
    std::function<SimErrorCode(const EffectiveConfig& config, RunBatchId batch)> on_load_scene;
    // Execute warmup in isolated state before formal ticks begin.
    std::function<SimErrorCode(const EffectiveConfig& config, RunBatchId batch)> on_warmup;
    // Reset initial world state and RNG after isolated warmup (and before Ready).
    std::function<SimErrorCode(RunBatchId batch)> on_reset_initial_state;
    // Optional custom synchronous step execution (runs WITHOUT holding the control mutex).
    // If null, LifecycleController invokes scheduler_.Step() directly.
    std::function<SimErrorCode(const StepExecutionContext& ctx)> on_execute_step;
    // Optional custom auto-interval execution for RealTime / Fast modes.
    // If null, LifecycleController invokes scheduler_.RunAutoInterval() directly.
    std::function<SimErrorCode(RunBatchId batch,
                               std::shared_ptr<std::atomic<bool>> cancel_requested,
                               MasterScheduler* scheduler)>
        on_execute_auto_interval;
    // Called when Stop/Reset/Reload cancels an in-flight step to unblock waits & retire buffers.
    std::function<void(RunBatchId batch, const std::string& reason)> on_cancel_inflight;
    // Called when stopping or cleaning up a run_batch (including failed Reload cleanup).
    std::function<void(RunBatchId batch, const std::string& reason)> on_stop_batch;
    // Checkpoint world/actor state serialization & restoration hooks.
    std::function<std::string(RunBatchId batch)> on_serialize_world_state;
    std::function<SimErrorCode(RunBatchId batch, const std::string& blob)>
        on_deserialize_world_state;
    // Called on strict realtime deadline violation.
    std::function<void(const DeadlineViolation& violation)> on_deadline_violation;
    // Optional warmup hook invoked after restoring a checkpoint (e.g., GPU/sensor pipeline warmup).
    std::function<SimErrorCode(const EffectiveConfig& config, RunBatchId batch)>
        on_post_restore_warmup;
};

// Lifecycle State Machine & Operation Matrix controller (docs/operations.md, P1-2).
// Enforces:
//   Created -> Initialized -> LoadingScene -> Warmup -> Ready -> Running <-> Paused
//   Ready / Running / Paused -> Stopping -> Stopped -> LoadingScene | Destroyed
//   Any active state -> Error -> Recovery -> Initialized | Stopped
class LifecycleController {
public:
    explicit LifecycleController(IWallClock* wall_clock = nullptr,
                                 RuntimeHooks hooks = {});

    void SetHooks(RuntimeHooks hooks);
    void SetPauseSupported(bool supported);

    // State inspection
    LifecycleState State() const;
    RunBatchId RunBatch() const;
    bool IsAtSafeBoundary() const;
    bool IsInWarmup() const;
    SimErrorCode LastErrorCode() const;
    std::string LastErrorMessage() const;
    const EffectiveConfig& Config() const { return config_; }

    // Owned runtime subcomponents
    SimulationClock& Clock() { return clock_; }
    const SimulationClock& Clock() const { return clock_; }
    MasterScheduler& Scheduler() { return scheduler_; }
    const MasterScheduler& Scheduler() const { return scheduler_; }
    CrossStepAcquisitionManager& Acquisitions() { return acquisitions_; }
    const CrossStepAcquisitionManager& Acquisitions() const { return acquisitions_; }
    DeterministicStreamRngManager& RngManager() { return rng_manager_; }
    const DeterministicStreamRngManager& RngManager() const { return rng_manager_; }

    // Lifecycle transitions
    SimErrorCode Initialize(const EffectiveConfig& config);
    SimErrorCode InitializeFromFile(const std::string& run_yaml_path,
                                    const ConfigLoadOptions& options = {});
    SimErrorCode LoadScene();
    SimErrorCode Start();

    // Operation Matrix (P1-2)
    StepResult Step(uint64_t request_id);
    StepAdvanceResult ExecuteAutoInterval();
    PauseResult Pause();
    SimErrorCode Resume();
    SimErrorCode Reset();
    SimErrorCode Stop();
    SimErrorCode Checkpoint(CheckpointData* out);
    SimErrorCode RestoreCheckpoint(const CheckpointData& cp);
    SimErrorCode Reload(const EffectiveConfig& new_config);
    SimErrorCode ReloadFromFile(const std::string& run_yaml_path,
                                const ConfigLoadOptions& options = {});
    SimErrorCode Destroy();

    // Error & Recovery paths
    SimErrorCode EnterError(SimErrorCode code, const std::string& reason);
    SimErrorCode BeginRecovery();
    SimErrorCode FinishRecovery(bool return_to_initialized);

    // Pending callback / safe-boundary tracking (for sync completion barrier / checkpoint gate).
    void SetPendingCallbacks(uint32_t count);
    void MarkSafeBoundary(bool safe);

private:
    static SimErrorCode ValidateTimeConfig(const TimeConfig& tc);
    SimErrorCode ApplySteppingFromConfig(const EffectiveConfig& cfg);
    SimErrorCode StopInternalLocked(std::unique_lock<std::mutex>& lock,
                                    const std::string& reason);
    SimErrorCode LoadAndWarmupInternalLocked(std::unique_lock<std::mutex>& lock,
                                             const EffectiveConfig& cfg,
                                             bool keep_periodic_tasks);

    mutable std::mutex mu_;
    std::condition_variable cv_step_done_;

    LifecycleState state_ = LifecycleState::kCreated;
    RunBatchId run_batch_ = 1;
    bool initialized_ = false;
    bool pause_supported_ = true;
    bool in_warmup_ = false;

    EffectiveConfig config_{};
    RuntimeHooks hooks_{};

    SimulationClock clock_;
    MasterScheduler scheduler_;
    CrossStepAcquisitionManager acquisitions_;
    DeterministicStreamRngManager rng_manager_;

    // In-flight transaction & concurrency control
    bool step_in_progress_ = false;
    bool auto_interval_in_progress_ = false;
    bool checkpoint_in_progress_ = false;
    bool transition_in_progress_ = false;
    uint64_t active_request_id_ = 0;
    bool active_step_cancelled_ = false;
    std::shared_ptr<std::atomic<bool>> cancel_token_;

    bool pause_pending_ = false;
    bool pause_interrupted_ = false;
    RationalTime paused_time_{0, 1};

    bool safe_boundary_ = true;
    uint32_t pending_callbacks_ = 0;

    // Idempotent request cache scoped to current run_batch_
    std::unordered_map<uint64_t, StepResult> completed_requests_;

    SimErrorCode last_error_code_ = SimErrorCode::kOk;
    std::string last_error_message_;
};

}  // namespace gs
