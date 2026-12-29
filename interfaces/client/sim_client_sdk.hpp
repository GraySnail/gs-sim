#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "interfaces/server/sim_server_io.hpp"

namespace gs {

using SampleCallback = std::function<void(const DeliveredSample&)>;

struct ClientSdkConfig {
    uint32_t roles_mask = static_cast<uint32_t>(ClientRole::kAdvancingClient);
    bool explicit_participant = false;
    CompletionLevel completion_level = CompletionLevel::kCallbackCompleted;
    size_t max_buffered_samples_per_stream = 64;
    uint64_t default_step_timeout_ms = 5000;
    size_t max_tracked_seqs_per_stream = 16384;
    size_t max_pending_manifests = 256;
    size_t max_reorder_gap = 0;  // 0 => defaults to max_buffered_samples_per_stream
    size_t callback_worker_threads = 4;
};

struct ManifestCheckResult {
    bool data_received_complete = false;
    bool callback_completed_complete = false;
    bool callback_error_occurred = false;
    std::unordered_map<uint32_t, std::vector<uint64_t>> missing_received;
    std::unordered_map<uint32_t, std::vector<uint64_t>> missing_callbacks;
};

// Client-side SDK with decoupled SampleReceived / CallbackCompleted / BufferReleased tracking,
// bounded SDK storage for immediate transport BufferLease release, dedup + reordering,
// asynchronous per-subscription parallel callback worker pool, and 3-level sync completion barrier (P0-4).
class SimClientSdk final : public IServerClientSink {
public:
    explicit SimClientSdk(const ClientSdkConfig& config = ClientSdkConfig{});
    ~SimClientSdk() override;

    SimClientSdk(const SimClientSdk&) = delete;
    SimClientSdk& operator=(const SimClientSdk&) = delete;

    // Connect / Disconnect to an in-process SimServerIo.
    SessionInfo Connect(SimServerIo* server);
    SimErrorCode Disconnect();

    // Standalone wiring for unit tests exercising BufferLeasePoolManager directly without SimServerIo.
    void AttachStandalonePool(BufferLeasePoolManager* pool,
                              RunBatchId run_id,
                              const std::string& holder_id,
                              uint64_t client_id = 1);
    void RegisterStandaloneSubscription(uint32_t stream_id,
                                        uint64_t subscription_id,
                                        uint32_t generation,
                                        uint64_t first_expected_sequence,
                                        SampleCallback cb);

    // Sensor subscriptions
    SubscriptionAck Subscribe(const std::string& sensor_id, SampleCallback cb);
    SubscriptionAck SubscribeStream(uint32_t stream_id, SampleCallback cb);
    SimErrorCode Unsubscribe(uint64_t subscription_id);

    // Vehicle control & synchronous stepping
    SimErrorCode AcquireControl(EntityId vehicle_id, uint32_t domain_mask);
    SimErrorCode ReleaseControl(EntityId vehicle_id, uint32_t domain_mask);
    SimErrorCode SubmitControl(const VehicleCommand& cmd);

    StepResponse Step(const std::unordered_map<std::string, uint64_t>& input_fence = {},
                      uint64_t timeout_ms = 0);
    StepResponse StepRaw(const StepRequest& req);

    // IServerClientSink overrides (called from server/network receive path)
    void OnSamplePushed(const DeliveredSample& sample) override;
    void OnStepManifest(const StepCompletionManifest& manifest) override;

    // Decoupled state inspection (P0-4 verification)
    bool IsSampleReceived(RunBatchId run_id, uint32_t stream_id, uint64_t seq) const;
    bool IsCallbackCompleted(RunBatchId run_id, uint32_t stream_id, uint64_t seq) const;
    bool IsBufferReleased(RunBatchId run_id, uint32_t stream_id, uint64_t seq) const;
    ManifestCheckResult CheckManifestStatus(const StepCompletionManifest& manifest) const;

    // Wait helpers for tests
    bool WaitForManifestLevel(const StepCompletionManifest& manifest,
                              CompletionLevel level,
                              int timeout_ms);

    uint64_t ClientId() const { return client_id_; }
    RunBatchId RunId() const;
    bool IsConnected() const { return connected_.load(); }
    uint64_t DroppedObserverSamples() const { return dropped_observer_samples_.load(); }
    uint64_t DroppedGapSamples() const { return dropped_gap_samples_.load(); }
    uint64_t DuplicateSamplesIgnored() const { return duplicate_samples_ignored_.load(); }

private:
    struct StreamKey {
        RunBatchId run_id = 0;
        uint32_t stream_id = 0;
        bool operator==(const StreamKey& o) const {
            return run_id == o.run_id && stream_id == o.stream_id;
        }
    };

    struct StreamKeyHash {
        size_t operator()(const StreamKey& k) const {
            return std::hash<uint64_t>{}(k.run_id) ^
                   (std::hash<uint32_t>{}(k.stream_id) * 2654435761ULL);
        }
    };

    struct BoundedSeqWindow {
        std::unordered_set<uint64_t> seqs;
        std::deque<uint64_t> order;

        bool Contains(uint64_t seq) const { return seqs.count(seq) > 0; }
        bool Insert(uint64_t seq, size_t max_entries) {
            if (!seqs.insert(seq).second) return false;
            order.push_back(seq);
            while (max_entries > 0 && order.size() > max_entries) {
                uint64_t oldest = order.front();
                order.pop_front();
                seqs.erase(oldest);
            }
            return true;
        }
    };

    struct CallbackJob {
        uint64_t subscription_id = 0;
        uint32_t generation = 0;
        SampleCallback callback;
        DeliveredSample sample;
    };

    struct SubState {
        uint64_t subscription_id = 0;
        uint32_t stream_id = 0;
        uint32_t generation = 0;
        uint64_t next_dispatch_seq = 1;
        SampleCallback callback;
        std::map<uint64_t, DeliveredSample> reorder_buffer;
        std::deque<CallbackJob> pending_jobs;
        bool worker_running = false;
        std::thread::id active_worker_tid{};
        bool active = true;
    };

    struct PendingManifest {
        StepCompletionManifest manifest;
        bool ack_sent = false;
    };

    void StartWorkerLocked();
    void StopWorker();
    void WorkerLoop();
    ManifestCheckResult EvaluateManifestLocked(const StepCompletionManifest& manifest) const;
    void TryResolvePendingManifestsLocked(std::vector<BarrierAck>* acks_to_send);
    void PrunePendingManifestsLocked();
    void DispatchBarrierAcks(const std::vector<BarrierAck>& acks);

    ClientSdkConfig config_;
    SimServerIo* server_ = nullptr;
    BufferLeasePoolManager* pool_ = nullptr;
    std::string holder_id_;
    uint64_t client_id_ = 0;
    bool is_participant_ = false;
    std::atomic<bool> connected_{false};
    std::atomic<uint64_t> next_request_id_{1};
    std::atomic<uint64_t> dropped_observer_samples_{0};
    std::atomic<uint64_t> dropped_gap_samples_{0};
    std::atomic<uint64_t> duplicate_samples_ignored_{0};

    mutable std::mutex mu_;
    std::condition_variable worker_cv_;
    std::condition_variable state_cv_;
    bool stop_worker_ = false;
    size_t active_workers_ = 0;
    std::vector<std::thread> worker_threads_;
    std::unordered_set<std::thread::id> worker_thread_ids_;

    RunBatchId run_id_ = 1;
    std::unordered_map<uint64_t, SubState> subscriptions_;
    std::unordered_map<uint32_t, std::vector<uint64_t>> stream_to_subs_;
    std::deque<uint64_t> ready_sub_ids_;

    // Independent bounded decoupled tracking records (persist after buffer release!)
    std::unordered_map<StreamKey, BoundedSeqWindow, StreamKeyHash> received_seqs_;
    std::unordered_map<StreamKey, BoundedSeqWindow, StreamKeyHash> buffer_released_seqs_;
    std::unordered_map<StreamKey, BoundedSeqWindow, StreamKeyHash> callback_completed_seqs_;
    std::unordered_map<StreamKey, BoundedSeqWindow, StreamKeyHash> callback_failed_seqs_;

    std::deque<PendingManifest> pending_manifests_;
};

}  // namespace gs
