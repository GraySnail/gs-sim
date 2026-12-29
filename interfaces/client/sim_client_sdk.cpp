#include "interfaces/client/sim_client_sdk.hpp"

#include <chrono>

namespace gs {

SimClientSdk::SimClientSdk(const ClientSdkConfig& config) : config_(config) {
    is_participant_ =
        HasRole(config.roles_mask, ClientRole::kAdvancingClient) || config.explicit_participant;
}

SimClientSdk::~SimClientSdk() {
    Disconnect();
    StopWorker();
}

void SimClientSdk::StartWorkerLocked() {
    if (worker_thread_.joinable()) return;
    stop_worker_ = false;
    worker_thread_ = std::thread(&SimClientSdk::WorkerLoop, this);
}

void SimClientSdk::StopWorker() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        stop_worker_ = true;
    }
    worker_cv_.notify_all();
    state_cv_.notify_all();
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
}

SessionInfo SimClientSdk::Connect(SimServerIo* server) {
    SessionInfo info;
    if (!server) {
        info.error = SimErrorCode::kInvalidArgument;
        return info;
    }
    info = server->Connect(config_.roles_mask, this, config_.explicit_participant,
                           config_.completion_level);
    if (info.error != SimErrorCode::kOk) {
        return info;
    }

    std::lock_guard<std::mutex> lock(mu_);
    server_ = server;
    pool_ = &server->BufferPool();
    client_id_ = info.client_id;
    holder_id_ = "client_" + std::to_string(client_id_);
    run_id_ = info.run_id;
    is_participant_ = info.is_participant;
    connected_.store(true);
    StartWorkerLocked();
    return info;
}

SimErrorCode SimClientSdk::Disconnect() {
    SimServerIo* srv = nullptr;
    uint64_t cid = 0;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (!connected_.load()) return SimErrorCode::kOk;
        srv = server_;
        cid = client_id_;
        connected_.store(false);
        server_ = nullptr;
    }
    if (srv) {
        srv->Disconnect(cid);
    }
    StopWorker();
    return SimErrorCode::kOk;
}

void SimClientSdk::AttachStandalonePool(BufferLeasePoolManager* pool,
                                        RunBatchId run_id,
                                        const std::string& holder_id,
                                        uint64_t client_id) {
    std::lock_guard<std::mutex> lock(mu_);
    pool_ = pool;
    run_id_ = run_id;
    holder_id_ = holder_id;
    client_id_ = client_id;
    StartWorkerLocked();
}

void SimClientSdk::RegisterStandaloneSubscription(uint32_t stream_id,
                                                  uint64_t subscription_id,
                                                  uint32_t generation,
                                                  uint64_t first_expected_sequence,
                                                  SampleCallback cb) {
    std::lock_guard<std::mutex> lock(mu_);
    SubState st;
    st.subscription_id = subscription_id;
    st.stream_id = stream_id;
    st.generation = generation;
    st.next_dispatch_seq = first_expected_sequence > 0 ? first_expected_sequence : 1;
    st.callback = std::move(cb);
    st.active = true;
    subscriptions_[subscription_id] = std::move(st);
    stream_to_subs_[stream_id].push_back(subscription_id);
    StartWorkerLocked();
}

SubscriptionAck SimClientSdk::Subscribe(const std::string& sensor_id, SampleCallback cb) {
    SubscriptionAck ack;
    SimServerIo* srv = nullptr;
    uint64_t cid = 0;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (!connected_.load() || !server_) {
            ack.error = SimErrorCode::kInvalidState;
            return ack;
        }
        srv = server_;
        cid = client_id_;
    }

    ack = srv->SubscribeBySensorId(cid, sensor_id);
    if (ack.error != SimErrorCode::kOk) return ack;

    std::lock_guard<std::mutex> lock(mu_);
    run_id_ = ack.run_id;
    SubState st;
    st.subscription_id = ack.subscription_id;
    st.stream_id = ack.stream_id;
    st.generation = ack.generation;
    st.next_dispatch_seq = ack.first_expected_sequence > 0 ? ack.first_expected_sequence : 1;
    st.callback = std::move(cb);
    st.active = true;
    subscriptions_[ack.subscription_id] = std::move(st);
    stream_to_subs_[ack.stream_id].push_back(ack.subscription_id);
    return ack;
}

SubscriptionAck SimClientSdk::SubscribeStream(uint32_t stream_id, SampleCallback cb) {
    SubscriptionAck ack;
    SimServerIo* srv = nullptr;
    uint64_t cid = 0;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (!connected_.load() || !server_) {
            ack.error = SimErrorCode::kInvalidState;
            return ack;
        }
        srv = server_;
        cid = client_id_;
    }

    ack = srv->SubscribeByStreamId(cid, stream_id);
    if (ack.error != SimErrorCode::kOk) return ack;

    std::lock_guard<std::mutex> lock(mu_);
    run_id_ = ack.run_id;
    SubState st;
    st.subscription_id = ack.subscription_id;
    st.stream_id = ack.stream_id;
    st.generation = ack.generation;
    st.next_dispatch_seq = ack.first_expected_sequence > 0 ? ack.first_expected_sequence : 1;
    st.callback = std::move(cb);
    st.active = true;
    subscriptions_[ack.subscription_id] = std::move(st);
    stream_to_subs_[ack.stream_id].push_back(ack.subscription_id);
    return ack;
}

SimErrorCode SimClientSdk::Unsubscribe(uint64_t subscription_id) {
    SimServerIo* srv = nullptr;
    uint64_t cid = 0;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (!connected_.load() || !server_) return SimErrorCode::kInvalidState;
        srv = server_;
        cid = client_id_;
    }
    SimErrorCode err = srv->Unsubscribe(cid, subscription_id);
    if (err == SimErrorCode::kOk) {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = subscriptions_.find(subscription_id);
        if (it != subscriptions_.end()) {
            it->second.active = false;
        }
    }
    return err;
}

SimErrorCode SimClientSdk::AcquireControl(EntityId vehicle_id, uint32_t domain_mask) {
    if (!connected_.load() || !server_) return SimErrorCode::kInvalidState;
    return server_->AcquireControl(client_id_, vehicle_id, domain_mask);
}

SimErrorCode SimClientSdk::ReleaseControl(EntityId vehicle_id, uint32_t domain_mask) {
    if (!connected_.load() || !server_) return SimErrorCode::kInvalidState;
    return server_->ReleaseControl(client_id_, vehicle_id, domain_mask);
}

SimErrorCode SimClientSdk::SubmitControl(const VehicleCommand& cmd) {
    if (!connected_.load() || !server_) return SimErrorCode::kInvalidState;
    return server_->SubmitControl(client_id_, cmd);
}

StepResponse SimClientSdk::Step(const std::unordered_map<std::string, uint64_t>& input_fence,
                                uint64_t timeout_ms) {
    StepRequest req;
    if (!connected_.load() || !server_) {
        StepResponse r;
        r.state = StepExecutionState::kFailed;
        r.error = SimErrorCode::kInvalidState;
        return r;
    }
    req.run_id = server_->GetRunId();
    req.request_id = next_request_id_.fetch_add(1);
    req.expected_step = server_->GetStepIndex();
    req.input_fence = input_fence;
    req.step_timeout_ms = timeout_ms > 0 ? timeout_ms : config_.default_step_timeout_ms;
    return StepRaw(req);
}

StepResponse SimClientSdk::StepRaw(const StepRequest& req) {
    if (!connected_.load() || !server_) {
        StepResponse r;
        r.state = StepExecutionState::kFailed;
        r.error = SimErrorCode::kInvalidState;
        return r;
    }
    {
        std::lock_guard<std::mutex> lock(mu_);
        run_id_ = req.run_id;
    }
    return server_->Step(client_id_, req);
}

void SimClientSdk::OnSamplePushed(const DeliveredSample& incoming) {
    DeliveredSample local_copy = incoming;

    // 1. Copy payload from shared transport slot into bounded SDK storage and IMMEDIATELY
    //    release the transport BufferLease (decoupled BufferReleased from callback/manifest!).
    bool released_buffer = false;
    BufferLease lease = incoming.header.lease;
    BufferLeasePoolManager* pool = nullptr;
    std::string holder;
    {
        std::lock_guard<std::mutex> lock(mu_);
        pool = pool_;
        holder = holder_id_;
    }

    if (lease.IsValid() && pool) {
        if (local_copy.payload.empty()) {
            pool->ReadSlotData(lease, &local_copy.payload, holder);
        }
        SimErrorCode rel = pool->ReleaseLease(lease, holder);
        if (rel == SimErrorCode::kOk) {
            released_buffer = true;
        }
    }

    std::vector<BarrierAck> acks_to_send;
    bool notify_worker = false;
    {
        std::lock_guard<std::mutex> lock(mu_);
        StreamKey sk{local_copy.header.run_batch, local_copy.header.stream_id};
        uint64_t seq = local_copy.header.sequence;

        if (released_buffer) {
            buffer_released_seqs_[sk].insert(seq);
        }

        // 2. Deduplicate by (run_id, stream_id, sequence) — duplicate NEVER triggers callback
        //    again and NEVER masks missing sequences!
        auto& recv_set = received_seqs_[sk];
        if (recv_set.count(seq) > 0) {
            duplicate_samples_ignored_.fetch_add(1);
            return;
        }

        // 3. Record SampleReceived (persists after BufferReleased!).
        recv_set.insert(seq);

        // 4. Route to matching subscription(s), reorder per stream, and push contiguous samples
        //    to bounded callback worker queue.
        auto dispatch_sub = [&](SubState& sub) {
            if (!is_participant_ &&
                callback_queue_.size() >= config_.max_buffered_samples_per_stream) {
                // Slow observer isolation: drop excess rather than blocking reception or server!
                dropped_observer_samples_.fetch_add(1);
                return;
            }
            if (sub.reorder_buffer.size() < config_.max_buffered_samples_per_stream) {
                sub.reorder_buffer[seq] = local_copy;
            } else {
                dropped_observer_samples_.fetch_add(1);
                return;
            }
            while (true) {
                auto it = sub.reorder_buffer.find(sub.next_dispatch_seq);
                if (it == sub.reorder_buffer.end()) break;
                CallbackJob job;
                job.subscription_id = sub.subscription_id;
                job.generation = sub.generation;
                job.callback = sub.callback;
                job.sample = std::move(it->second);
                sub.reorder_buffer.erase(it);
                sub.next_dispatch_seq += 1;
                callback_queue_.push_back(std::move(job));
                notify_worker = true;
            }
        };

        if (local_copy.subscription_id != 0) {
            auto sit = subscriptions_.find(local_copy.subscription_id);
            if (sit != subscriptions_.end()) {
                dispatch_sub(sit->second);
            }
        } else {
            auto lit = stream_to_subs_.find(local_copy.header.stream_id);
            if (lit != stream_to_subs_.end()) {
                for (uint64_t sub_id : lit->second) {
                    auto sit = subscriptions_.find(sub_id);
                    if (sit != subscriptions_.end()) {
                        dispatch_sub(sit->second);
                    }
                }
            }
        }

        // 5. Re-evaluate pending manifests (DataReceived can resolve IMMEDIATELY before callbacks!).
        TryResolvePendingManifestsLocked(&acks_to_send);
    }

    if (notify_worker) {
        worker_cv_.notify_one();
    }
    state_cv_.notify_all();
    DispatchBarrierAcks(acks_to_send);
}

void SimClientSdk::OnStepManifest(const StepCompletionManifest& manifest) {
    std::vector<BarrierAck> acks_to_send;
    {
        std::lock_guard<std::mutex> lock(mu_);
        pending_manifests_.push_back(PendingManifest{manifest, false});
        TryResolvePendingManifestsLocked(&acks_to_send);
    }
    state_cv_.notify_all();
    DispatchBarrierAcks(acks_to_send);
}

void SimClientSdk::WorkerLoop() {
    while (true) {
        CallbackJob job;
        {
            std::unique_lock<std::mutex> lock(mu_);
            worker_cv_.wait(lock, [&]() { return stop_worker_ || !callback_queue_.empty(); });
            if (stop_worker_ && callback_queue_.empty()) {
                return;
            }
            job = std::move(callback_queue_.front());
            callback_queue_.pop_front();
        }

        bool failed = false;
        if (job.callback) {
            try {
                job.callback(job.sample);
            } catch (...) {
                failed = true;
            }
        }

        std::vector<BarrierAck> acks_to_send;
        {
            std::lock_guard<std::mutex> lock(mu_);
            StreamKey sk{job.sample.header.run_batch, job.sample.header.stream_id};
            uint64_t seq = job.sample.header.sequence;
            if (failed) {
                callback_failed_seqs_[sk].insert(seq);
            } else {
                callback_completed_seqs_[sk].insert(seq);
            }
            TryResolvePendingManifestsLocked(&acks_to_send);
        }
        state_cv_.notify_all();
        DispatchBarrierAcks(acks_to_send);
    }
}

ManifestCheckResult SimClientSdk::EvaluateManifestLocked(
    const StepCompletionManifest& manifest) const {
    ManifestCheckResult res;
    res.data_received_complete = (manifest.server_status == SimErrorCode::kOk);
    res.callback_completed_complete = (manifest.server_status == SimErrorCode::kOk);

    for (const auto& exp : manifest.streams) {
        if (exp.stream_error != SimErrorCode::kOk) {
            res.data_received_complete = false;
            res.callback_completed_complete = false;
            continue;
        }
        StreamKey sk{manifest.run_id, exp.stream_id};
        auto rec_it = received_seqs_.find(sk);
        auto cb_it = callback_completed_seqs_.find(sk);
        auto fail_it = callback_failed_seqs_.find(sk);

        for (uint64_t expected_seq : exp.expected_sequences) {
            bool has_rec =
                (rec_it != received_seqs_.end() && rec_it->second.count(expected_seq) > 0);
            if (!has_rec) {
                res.data_received_complete = false;
                res.missing_received[exp.stream_id].push_back(expected_seq);
            }
            bool cb_failed =
                (fail_it != callback_failed_seqs_.end() && fail_it->second.count(expected_seq) > 0);
            if (cb_failed) {
                res.callback_error_occurred = true;
                res.callback_completed_complete = false;
            }
            bool has_cb =
                (cb_it != callback_completed_seqs_.end() && cb_it->second.count(expected_seq) > 0);
            if (!has_cb) {
                res.callback_completed_complete = false;
                res.missing_callbacks[exp.stream_id].push_back(expected_seq);
            }
        }
    }
    return res;
}

void SimClientSdk::TryResolvePendingManifestsLocked(std::vector<BarrierAck>* acks_to_send) {
    if (!acks_to_send) return;
    for (auto& pm : pending_manifests_) {
        if (pm.ack_sent) continue;
        ManifestCheckResult chk = EvaluateManifestLocked(pm.manifest);

        if (config_.completion_level == CompletionLevel::kDataReceived) {
            if (chk.data_received_complete) {
                BarrierAck ack;
                ack.run_id = pm.manifest.run_id;
                ack.request_id = pm.manifest.request_id;
                ack.step_index = pm.manifest.step_index;
                ack.participant_client_id = client_id_;
                ack.subscription_version = pm.manifest.subscription_version;
                ack.achieved_level = CompletionLevel::kDataReceived;
                ack.status = SimErrorCode::kOk;
                pm.ack_sent = true;
                acks_to_send->push_back(std::move(ack));
            }
        } else if (config_.completion_level == CompletionLevel::kCallbackCompleted) {
            if (chk.callback_error_occurred) {
                BarrierAck ack;
                ack.run_id = pm.manifest.run_id;
                ack.request_id = pm.manifest.request_id;
                ack.step_index = pm.manifest.step_index;
                ack.participant_client_id = client_id_;
                ack.subscription_version = pm.manifest.subscription_version;
                ack.achieved_level = CompletionLevel::kDataReceived;
                ack.status = SimErrorCode::kInvalidState;
                ack.failure_reason = "Required sensor callback threw an exception";
                pm.ack_sent = true;
                acks_to_send->push_back(std::move(ack));
            } else if (chk.data_received_complete && chk.callback_completed_complete) {
                BarrierAck ack;
                ack.run_id = pm.manifest.run_id;
                ack.request_id = pm.manifest.request_id;
                ack.step_index = pm.manifest.step_index;
                ack.participant_client_id = client_id_;
                ack.subscription_version = pm.manifest.subscription_version;
                ack.achieved_level = CompletionLevel::kCallbackCompleted;
                ack.status = SimErrorCode::kOk;
                pm.ack_sent = true;
                acks_to_send->push_back(std::move(ack));
            }
        }
    }
}

void SimClientSdk::DispatchBarrierAcks(const std::vector<BarrierAck>& acks) {
    if (acks.empty()) return;
    SimServerIo* srv = nullptr;
    {
        std::lock_guard<std::mutex> lock(mu_);
        srv = server_;
    }
    if (!srv) return;
    for (const auto& ack : acks) {
        srv->SubmitBarrierAck(ack);
    }
}

bool SimClientSdk::IsSampleReceived(RunBatchId run_id, uint32_t stream_id, uint64_t seq) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = received_seqs_.find(StreamKey{run_id, stream_id});
    return it != received_seqs_.end() && it->second.count(seq) > 0;
}

bool SimClientSdk::IsCallbackCompleted(RunBatchId run_id, uint32_t stream_id, uint64_t seq) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = callback_completed_seqs_.find(StreamKey{run_id, stream_id});
    return it != callback_completed_seqs_.end() && it->second.count(seq) > 0;
}

bool SimClientSdk::IsBufferReleased(RunBatchId run_id, uint32_t stream_id, uint64_t seq) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = buffer_released_seqs_.find(StreamKey{run_id, stream_id});
    return it != buffer_released_seqs_.end() && it->second.count(seq) > 0;
}

ManifestCheckResult SimClientSdk::CheckManifestStatus(
    const StepCompletionManifest& manifest) const {
    std::lock_guard<std::mutex> lock(mu_);
    return EvaluateManifestLocked(manifest);
}

bool SimClientSdk::WaitForManifestLevel(const StepCompletionManifest& manifest,
                                        CompletionLevel level,
                                        int timeout_ms) {
    std::unique_lock<std::mutex> lock(mu_);
    return state_cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&]() {
        ManifestCheckResult r = EvaluateManifestLocked(manifest);
        if (level == CompletionLevel::kDataReceived) {
            return r.data_received_complete;
        }
        if (level == CompletionLevel::kCallbackCompleted) {
            return r.data_received_complete && r.callback_completed_complete;
        }
        return true;
    });
}

RunBatchId SimClientSdk::RunId() const {
    std::lock_guard<std::mutex> lock(mu_);
    return run_id_;
}

}  // namespace gs
