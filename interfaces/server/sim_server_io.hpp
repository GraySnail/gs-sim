#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "engine/core/diagnostics/metrics.hpp"
#include "engine/core/interfaces/sim_interfaces.hpp"
#include "engine/core/platform/linux_platform.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"
#include "interfaces/shared_memory/buffer_lease_pool.hpp"

namespace gs {

enum class ClientRole : uint32_t {
    kNone = 0u,
    kAdvancingClient = 1u << 0,
    kControlClient = 1u << 1,
    kObserver = 1u << 2,
    kExternalEvaluator = 1u << 3,
};

inline uint32_t operator|(ClientRole a, ClientRole b) {
    return static_cast<uint32_t>(a) | static_cast<uint32_t>(b);
}
inline uint32_t operator|(uint32_t a, ClientRole b) {
    return a | static_cast<uint32_t>(b);
}
inline bool HasRole(uint32_t mask, ClientRole role) {
    return (mask & static_cast<uint32_t>(role)) != 0u;
}

struct IoStreamDescriptor {
    uint32_t stream_id = 0;
    std::string sensor_id;
    std::string stream_name;
    int64_t rate_num = 30;
    int64_t rate_den = 1;
    RationalTime phase{0, 1};
    bool is_cross_step = false;
    bool is_event_driven = false;
    bool is_ground_truth = false;
    uint32_t calibration_version = 1;
    uint32_t config_version = 1;
};

struct SubscriptionAck {
    RunBatchId run_id = 0;
    uint32_t stream_id = 0;
    uint64_t subscription_id = 0;
    uint32_t generation = 0;
    RationalTime effective_from{};
    uint64_t first_expected_sequence = 0;
    RationalTime first_delivery_time{};
    bool sequence_pending = false;
    SimErrorCode error = SimErrorCode::kOk;
};

struct StreamExpectation {
    std::string sensor_id;
    uint32_t stream_id = 0;
    uint64_t subscription_id = 0;
    uint32_t generation = 0;
    uint32_t expected_count = 0;
    std::vector<uint64_t> expected_sequences;
    SimErrorCode stream_error = SimErrorCode::kOk;
};

struct StepCompletionManifest {
    RunBatchId run_id = 0;
    uint64_t request_id = 0;
    uint64_t step_index = 0;
    RationalTime t_start{};
    RationalTime t_end{};
    uint64_t participant_client_id = 0;
    uint64_t subscription_version = 0;
    SimErrorCode server_status = SimErrorCode::kOk;
    std::string error_detail;
    std::vector<StreamExpectation> streams;
};

struct BarrierAck {
    RunBatchId run_id = 0;
    uint64_t request_id = 0;
    uint64_t step_index = 0;
    uint64_t participant_client_id = 0;
    uint64_t subscription_version = 0;
    CompletionLevel achieved_level = CompletionLevel::kServerCompleted;
    SimErrorCode status = SimErrorCode::kOk;
    std::unordered_map<uint32_t, std::vector<uint64_t>> missing_sequences;
    std::string failure_reason;
};

struct DeliveredSample {
    SensorSampleHeader header{};
    uint64_t subscription_id = 0;
    uint32_t subscription_generation = 0;
    std::vector<uint8_t> payload;
};

struct StepRequest {
    RunBatchId run_id = 0;
    uint64_t request_id = 0;
    uint64_t expected_step = 0;
    std::unordered_map<std::string, uint64_t> input_fence;
    uint64_t step_timeout_ms = 5000;
};

enum class StepExecutionState : uint8_t {
    kNotFound = 0,
    kInProgress = 1,
    kServerCommittedWaitingBarrier = 2,
    kSucceeded = 3,
    kFailed = 4,
};

struct StepResponse {
    RunBatchId run_id = 0;
    uint64_t request_id = 0;
    uint64_t step_index = 0;
    RationalTime t_start{};
    RationalTime t_end{};
    StepExecutionState state = StepExecutionState::kNotFound;
    CompletionLevel completion_level = CompletionLevel::kCallbackCompleted;
    SimErrorCode error = SimErrorCode::kOk;
    std::string error_detail;
    uint32_t total_expected_samples = 0;
};

struct SessionInfo {
    uint64_t client_id = 0;
    RunBatchId run_id = 0;
    uint32_t roles_mask = 0;
    bool is_participant = false;
    CompletionLevel completion_level = CompletionLevel::kCallbackCompleted;
    uint32_t protocol_version = 1;
    SimErrorCode error = SimErrorCode::kOk;
};

struct ServerCapabilities {
    uint32_t protocol_version = 1;
    SteppingMode stepping_mode = SteppingMode::kSynchronous;
    RationalTime step_period{1, 30};
    bool supports_shared_memory = true;
    bool supports_ground_truth = true;
    LifecycleState lifecycle_state = LifecycleState::kCreated;
};

struct ServerConfig {
    SteppingMode stepping_mode = SteppingMode::kSynchronous;
    RationalTime step_period{1, 30};
    CompletionLevel default_completion_level = CompletionLevel::kCallbackCompleted;
    size_t buffer_pool_slots = 16;
    size_t buffer_slot_bytes = 4096;
    size_t retired_pool_byte_budget = 1024 * 1024;
    const IWallClock* clock = nullptr;
    size_t max_completed_steps_history = 4096;
    size_t max_command_status_history = 16384;
};

// Receiver interface implemented by SimClientSdk or test harnesses.
class IServerClientSink {
public:
    virtual ~IServerClientSink() = default;
    virtual void OnSamplePushed(const DeliveredSample& sample) = 0;
    virtual void OnStepManifest(const StepCompletionManifest& manifest) = 0;
    virtual void OnEventNotice(const std::string& channel,
                               uint64_t seq,
                               const std::string& detail) {
        (void)channel;
        (void)seq;
        (void)detail;
    }
};

// Optional test hook allowing deterministic fault/delay injection on sample/manifest delivery.
struct ServerDeliveryHooks {
    // Return false to suppress sending a sample (e.g., simulate dropped packet).
    std::function<bool(uint64_t client_id, DeliveredSample& sample)> before_send_sample;
    // Return false to defer/suppress sending manifest (e.g., delayed manifest test).
    std::function<bool(uint64_t client_id, const StepCompletionManifest& manifest)>
        before_send_manifest;
    // Optional payload generator per sample.
    std::function<std::vector<uint8_t>(const IoStreamDescriptor& stream,
                                       uint64_t seq,
                                       RationalTime t_end)>
        payload_generator;
};

// Server-side I/O coordinator: sessions, roles, GT isolation, dynamic subscriptions (P1-1),
// idempotent Step transactions, 3-level sync completion barrier (P0-4), BufferLeasePoolManager.
class SimServerIo {
public:
    explicit SimServerIo(const ServerConfig& config = ServerConfig{});
    ~SimServerIo() = default;

    SimServerIo(const SimServerIo&) = delete;
    SimServerIo& operator=(const SimServerIo&) = delete;

    // Lifecycle & setup
    SimErrorCode RegisterStream(const IoStreamDescriptor& desc);
    SimErrorCode LoadScene(const std::string& scene_name);
    SimErrorCode Start();
    SimErrorCode Pause();
    SimErrorCode Resume();
    SimErrorCode Stop();
    SimErrorCode Reset();
    LifecycleState GetLifecycleState() const;
    ServerCapabilities GetCapabilities() const;

    // Session & role management
    SessionInfo Connect(uint32_t requested_roles,
                        IServerClientSink* sink,
                        bool explicit_participant = false,
                        std::optional<CompletionLevel> completion_override = std::nullopt);
    SimErrorCode AcquireRole(uint64_t client_id, ClientRole role);
    SimErrorCode Disconnect(uint64_t client_id);

    // Sensor subscriptions (P1-1)
    std::vector<IoStreamDescriptor> ListSensors() const;
    SubscriptionAck SubscribeByStreamId(uint64_t client_id, uint32_t stream_id);
    SubscriptionAck SubscribeBySensorId(uint64_t client_id, const std::string& sensor_id);
    SimErrorCode Unsubscribe(uint64_t client_id, uint64_t subscription_id);

    // Buffer lease release routed through server pool manager
    SimErrorCode ReleaseLease(const BufferLease& lease, const std::string& holder_id = "");
    BufferLeasePoolManager& BufferPool() { return *pool_manager_; }
    const BufferLeasePoolManager& BufferPool() const { return *pool_manager_; }

    // Vehicle control authorization & submission
    SimErrorCode AcquireControl(uint64_t client_id, EntityId vehicle_id, uint32_t domain_mask);
    SimErrorCode ReleaseControl(uint64_t client_id, EntityId vehicle_id, uint32_t domain_mask);
    SimErrorCode SubmitControl(uint64_t client_id, const VehicleCommand& cmd);
    CommandStatus GetCommandStatus(const std::string& source, uint64_t seq) const;

    // Actor registry (minimal RPC surface)
    SimErrorCode SpawnActor(uint64_t client_id, const ActorSnapshot& actor);
    SimErrorCode DestroyActor(uint64_t client_id, EntityId id);
    std::vector<ActorSnapshot> ListActors() const;

    // Synchronous stepping & completion barrier (P0-4)
    // Executes the step and blocks until the active completion level is satisfied or timeout expires.
    StepResponse Step(uint64_t client_id, const StepRequest& req);
    StepResponse GetStepStatus(uint64_t request_id) const;
    RationalTime GetTime() const;
    RunBatchId GetRunId() const;
    uint64_t GetStepIndex() const;

    // Called by participating clients when their completion condition is met (or failed).
    SimErrorCode SubmitBarrierAck(const BarrierAck& ack);

    // Diagnostics & test hooks
    void SetDeliveryHooks(ServerDeliveryHooks hooks);
    MetricsRegistry& Metrics() { return metrics_; }
    const MetricsRegistry& Metrics() const { return metrics_; }

    // Helper exposed for exact due-sequence calculation in (t_start, t_end].
    static std::vector<uint64_t> ComputeDueSequences(const IoStreamDescriptor& desc,
                                                     RationalTime t_start,
                                                     RationalTime t_end);

private:
    struct SubscriptionRecord {
        uint64_t subscription_id = 0;
        uint64_t client_id = 0;
        uint32_t stream_id = 0;
        uint32_t generation = 1;
        RationalTime effective_from{};
        uint64_t first_expected_sequence = 0;
        RationalTime first_delivery_time{};
        bool active = true;
        bool pending_unsubscribe = false;
        uint32_t config_version = 1;
        uint32_t calibration_version = 1;
    };

    struct ClientSession {
        uint64_t client_id = 0;
        uint32_t roles_mask = 0;
        bool is_participant = false;
        CompletionLevel completion_level = CompletionLevel::kCallbackCompleted;
        IServerClientSink* sink = nullptr;
        uint64_t subscription_version = 0;
        bool connected = true;
    };

    struct ActiveStepState {
        uint64_t request_id = 0;
        RunBatchId run_id = 0;
        uint64_t step_index = 0;
        RationalTime t_start{};
        RationalTime t_end{};
        CompletionLevel level = CompletionLevel::kCallbackCompleted;
        int64_t deadline_ns = 0;
        StepRequest original_request{};
        std::unordered_set<uint64_t> frozen_participants;
        std::unordered_set<uint64_t> barrier_wait_participants;
        std::unordered_map<uint64_t, uint64_t> frozen_sub_versions;
        std::unordered_map<uint64_t, CompletionLevel> frozen_participant_levels;
        std::unordered_map<uint64_t, BarrierAck> received_acks;
        bool finished = false;
        StepResponse final_response{};
    };

    int64_t NowNs() const;
    bool HasFullHistoryPreservedLocked(uint32_t stream_id,
                                       RationalTime window_start,
                                       uint32_t config_ver,
                                       uint32_t calib_ver) const;
    static bool StepRequestsMatch(const StepRequest& a, const StepRequest& b);
    SubscriptionAck SubscribeLocked(uint64_t client_id, const IoStreamDescriptor& desc);
    void RecordCompletedStepLocked(uint64_t request_id,
                                   const StepRequest& req,
                                   const StepResponse& resp);
    void RecordCommandStatusLocked(const std::string& key, CommandStatus status);

    ServerConfig config_;
    std::unique_ptr<BufferLeasePoolManager> pool_manager_;
    MetricsRegistry metrics_;

    mutable std::mutex mu_;
    std::condition_variable step_cv_;

    LifecycleState lifecycle_state_ = LifecycleState::kCreated;
    RunBatchId run_batch_ = 1;
    uint64_t step_index_ = 0;
    RationalTime current_time_{0, 1};
    uint64_t next_client_id_ = 1;
    uint64_t next_subscription_id_ = 1;
    uint64_t next_sample_id_ = 1;
    uint64_t advancing_client_id_ = 0;

    std::unordered_map<uint32_t, IoStreamDescriptor> streams_;
    std::unordered_map<uint64_t, ClientSession> clients_;
    std::unordered_map<uint64_t, SubscriptionRecord> subscriptions_;
    // Tracks next generation per (client_id, stream_id) so re-subscribing increments generation.
    std::unordered_map<uint64_t, uint32_t> client_stream_gen_;

    // Vehicle control state
    std::unordered_map<uint64_t, uint64_t> vehicle_domain_owner_;  // (entity.id<<32 | domain) -> client_id
    std::unordered_map<std::string, uint64_t> latest_control_seq_;
    std::unordered_map<std::string, CommandStatus> command_status_;
    std::deque<std::string> command_status_order_;

    // Actors
    std::vector<ActorSnapshot> actors_;

    // Step transaction tracking
    std::shared_ptr<ActiveStepState> active_step_;
    std::unordered_map<uint64_t, std::pair<StepRequest, StepResponse>> completed_steps_;
    std::deque<uint64_t> completed_step_order_;

    ServerDeliveryHooks hooks_;
};

}  // namespace gs
