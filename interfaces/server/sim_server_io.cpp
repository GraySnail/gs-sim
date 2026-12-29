#include "interfaces/server/sim_server_io.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <thread>

namespace gs {

namespace {

// Exact floor(a / b) for 128-bit integers with b > 0.
__int128 FloorDiv128(__int128 a, __int128 b) {
    __int128 q = a / b;
    __int128 r = a % b;
    if (r < 0) q -= 1;
    return q;
}

// Compute smallest k >= 1 such that phase + k * (rate_den / rate_num) > t.
uint64_t FirstSeqStrictlyAfter(RationalTime t,
                               RationalTime phase,
                               int64_t rate_num,
                               int64_t rate_den) {
    RationalTime diff = t - phase;
    if (diff < RationalTime(0, 1)) {
        return 1;
    }
    // diff / P = (diff.num * rate_num) / (diff.den * rate_den)
    __int128 numer = static_cast<__int128>(diff.num) * static_cast<__int128>(rate_num);
    __int128 denom = static_cast<__int128>(diff.den) * static_cast<__int128>(rate_den);
    __int128 q = FloorDiv128(numer, denom);
    if (q < 0) return 1;
    return static_cast<uint64_t>(q + 1);
}

uint64_t PackClientStream(uint64_t client_id, uint32_t stream_id) {
    return (client_id << 32) ^ static_cast<uint64_t>(stream_id);
}

uint64_t PackVehicleDomain(uint32_t entity_id, uint32_t domain) {
    return (static_cast<uint64_t>(entity_id) << 32) | static_cast<uint64_t>(domain);
}

std::string MakeCommandKey(const std::string& source, uint64_t seq) {
    return source + "#" + std::to_string(seq);
}

}  // namespace

SimServerIo::SimServerIo(const ServerConfig& config)
    : config_(config),
      pool_manager_(std::make_unique<BufferLeasePoolManager>(
          config.buffer_pool_slots,
          config.buffer_slot_bytes,
          config.retired_pool_byte_budget,
          1,
          config.clock)) {
    lifecycle_state_ = LifecycleState::kInitialized;
}

int64_t SimServerIo::NowNs() const {
    return config_.clock ? config_.clock->NowNs() : MonotonicNowNs();
}

std::vector<uint64_t> SimServerIo::ComputeDueSequences(const IoStreamDescriptor& desc,
                                                       RationalTime t_start,
                                                       RationalTime t_end) {
    std::vector<uint64_t> seqs;
    if (desc.is_event_driven || desc.rate_num <= 0 || desc.rate_den <= 0 || t_end <= t_start) {
        return seqs;
    }
    uint64_t k = FirstSeqStrictlyAfter(t_start, desc.phase, desc.rate_num, desc.rate_den);
    while (true) {
        RationalTime tk = RationalTime::ReleaseAt(desc.phase, desc.rate_num, desc.rate_den, k);
        if (tk > t_end) break;
        if (tk > t_start) {
            seqs.push_back(k);
        }
        ++k;
    }
    return seqs;
}

SimErrorCode SimServerIo::RegisterStream(const IoStreamDescriptor& desc) {
    if (desc.stream_id == 0 || desc.sensor_id.empty()) return SimErrorCode::kInvalidArgument;
    if (!desc.is_event_driven && (desc.rate_num <= 0 || desc.rate_den <= 0)) {
        return SimErrorCode::kInvalidFrequency;
    }
    std::lock_guard<std::mutex> lock(mu_);
    streams_[desc.stream_id] = desc;
    return SimErrorCode::kOk;
}

SimErrorCode SimServerIo::LoadScene(const std::string& /*scene_name*/) {
    std::lock_guard<std::mutex> lock(mu_);
    lifecycle_state_ = LifecycleState::kReady;
    return SimErrorCode::kOk;
}

SimErrorCode SimServerIo::Start() {
    std::lock_guard<std::mutex> lock(mu_);
    if (lifecycle_state_ != LifecycleState::kReady &&
        lifecycle_state_ != LifecycleState::kInitialized &&
        lifecycle_state_ != LifecycleState::kStopped) {
        return SimErrorCode::kInvalidState;
    }
    if (!pool_manager_->HasActivePool()) {
        SimErrorCode err = pool_manager_->TryActivateNewBatch(run_batch_);
        if (err != SimErrorCode::kOk) return err;
    }
    lifecycle_state_ = LifecycleState::kRunning;
    return SimErrorCode::kOk;
}

SimErrorCode SimServerIo::Pause() {
    std::lock_guard<std::mutex> lock(mu_);
    if (lifecycle_state_ != LifecycleState::kRunning) return SimErrorCode::kInvalidState;
    lifecycle_state_ = LifecycleState::kPaused;
    return SimErrorCode::kOk;
}

SimErrorCode SimServerIo::Resume() {
    std::lock_guard<std::mutex> lock(mu_);
    if (lifecycle_state_ != LifecycleState::kPaused) return SimErrorCode::kInvalidState;
    lifecycle_state_ = LifecycleState::kRunning;
    return SimErrorCode::kOk;
}

SimErrorCode SimServerIo::Stop() {
    std::lock_guard<std::mutex> lock(mu_);
    if (active_step_ && !active_step_->finished) {
        active_step_->finished = true;
        active_step_->final_response.state = StepExecutionState::kFailed;
        active_step_->final_response.error = SimErrorCode::kStepCancelled;
        active_step_->final_response.error_detail = "Step cancelled by Stop";
        step_cv_.notify_all();
    }
    lifecycle_state_ = LifecycleState::kStopped;
    return SimErrorCode::kOk;
}

SimErrorCode SimServerIo::Reset() {
    std::lock_guard<std::mutex> lock(mu_);
    if (active_step_ && !active_step_->finished) {
        active_step_->finished = true;
        active_step_->final_response.state = StepExecutionState::kFailed;
        active_step_->final_response.error = SimErrorCode::kStepCancelled;
        active_step_->final_response.error_detail = "Step cancelled by Reset";
        step_cv_.notify_all();
    }

    RunBatchId next_batch = run_batch_ + 1;
    SimErrorCode pool_err = pool_manager_->RetireOnReset(next_batch);
    run_batch_ = next_batch;
    step_index_ = 0;
    current_time_ = RationalTime(0, 1);
    active_step_.reset();
    completed_steps_.clear();
    completed_step_order_.clear();
    subscriptions_.clear();
    latest_control_seq_.clear();
    command_status_.clear();
    command_status_order_.clear();

    if (pool_err != SimErrorCode::kOk) {
        lifecycle_state_ = LifecycleState::kError;
        return pool_err;
    }
    lifecycle_state_ = LifecycleState::kReady;
    return SimErrorCode::kOk;
}

LifecycleState SimServerIo::GetLifecycleState() const {
    std::lock_guard<std::mutex> lock(mu_);
    return lifecycle_state_;
}

ServerCapabilities SimServerIo::GetCapabilities() const {
    std::lock_guard<std::mutex> lock(mu_);
    ServerCapabilities caps;
    caps.protocol_version = 1;
    caps.stepping_mode = config_.stepping_mode;
    caps.step_period = config_.step_period;
    caps.supports_shared_memory = true;
    caps.supports_ground_truth = true;
    caps.lifecycle_state = lifecycle_state_;
    return caps;
}

SessionInfo SimServerIo::Connect(uint32_t requested_roles,
                                 IServerClientSink* sink,
                                 bool explicit_participant,
                                 std::optional<CompletionLevel> completion_override) {
    std::lock_guard<std::mutex> lock(mu_);
    SessionInfo info;
    info.run_id = run_batch_;
    info.protocol_version = 1;

    if (HasRole(requested_roles, ClientRole::kAdvancingClient)) {
        if (config_.stepping_mode == SteppingMode::kSynchronous && advancing_client_id_ != 0) {
            info.error = SimErrorCode::kRoleConflict;
            return info;
        }
    }

    uint64_t cid = next_client_id_++;
    ClientSession sess;
    sess.client_id = cid;
    sess.roles_mask = requested_roles;
    sess.sink = sink;
    sess.completion_level = completion_override.value_or(config_.default_completion_level);
    // By default, AdvancingClient is a barrier participant; Observers & Evaluators are NOT
    // unless explicitly opted in.
    bool is_advancing = HasRole(requested_roles, ClientRole::kAdvancingClient);
    sess.is_participant = is_advancing || explicit_participant;
    sess.connected = true;

    if (is_advancing) {
        advancing_client_id_ = cid;
    }

    clients_[cid] = sess;

    info.client_id = cid;
    info.roles_mask = sess.roles_mask;
    info.is_participant = sess.is_participant;
    info.completion_level = sess.completion_level;
    info.error = SimErrorCode::kOk;
    return info;
}

SimErrorCode SimServerIo::AcquireRole(uint64_t client_id, ClientRole role) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = clients_.find(client_id);
    if (it == clients_.end() || !it->second.connected) return SimErrorCode::kNotFound;

    if (role == ClientRole::kAdvancingClient) {
        if (config_.stepping_mode == SteppingMode::kSynchronous &&
            advancing_client_id_ != 0 && advancing_client_id_ != client_id) {
            return SimErrorCode::kRoleConflict;
        }
        advancing_client_id_ = client_id;
        it->second.is_participant = true;
    }
    it->second.roles_mask |= static_cast<uint32_t>(role);
    return SimErrorCode::kOk;
}

SimErrorCode SimServerIo::Disconnect(uint64_t client_id) {
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = clients_.find(client_id);
        if (it == clients_.end()) return SimErrorCode::kNotFound;
        it->second.connected = false;
        it->second.sink = nullptr;
        if (advancing_client_id_ == client_id) {
            advancing_client_id_ = 0;
        }

        // Release any vehicle control domains owned by this disconnecting client.
        for (auto vit = vehicle_domain_owner_.begin(); vit != vehicle_domain_owner_.end();) {
            if (vit->second == client_id) {
                vit = vehicle_domain_owner_.erase(vit);
            } else {
                ++vit;
            }
        }

        // Deactivate and remove subscriptions owned by this disconnecting client.
        for (auto sit = subscriptions_.begin(); sit != subscriptions_.end();) {
            if (sit->second.client_id == client_id) {
                sit->second.active = false;
                sit->second.pending_unsubscribe = false;
                sit = subscriptions_.erase(sit);
            } else {
                ++sit;
            }
        }

        // If a frozen barrier participant disconnects mid-step, fail the active step barrier.
        // Observer disconnect NEVER fails or blocks the barrier!
        if (active_step_ && !active_step_->finished &&
            active_step_->barrier_wait_participants.count(client_id) > 0 &&
            active_step_->received_acks.count(client_id) == 0) {
            active_step_->finished = true;
            active_step_->final_response.state = StepExecutionState::kFailed;
            active_step_->final_response.error = SimErrorCode::kStepCancelled;
            active_step_->final_response.error_detail =
                "Participating client disconnected during barrier";
            step_cv_.notify_all();
        }
    }

    // Reclaim any active BufferLeases held by this client (outside mu_ to keep lock ordering clean).
    if (pool_manager_) {
        (void)pool_manager_->ReclaimClientLeases(client_id);
    }
    return SimErrorCode::kOk;
}

std::vector<IoStreamDescriptor> SimServerIo::ListSensors() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<IoStreamDescriptor> out;
    out.reserve(streams_.size());
    for (const auto& kv : streams_) {
        out.push_back(kv.second);
    }
    std::sort(out.begin(), out.end(), [](const IoStreamDescriptor& a, const IoStreamDescriptor& b) {
        return a.stream_id < b.stream_id;
    });
    return out;
}

bool SimServerIo::HasFullHistoryPreservedLocked(uint32_t stream_id,
                                                RationalTime window_start,
                                                uint32_t config_ver,
                                                uint32_t calib_ver) const {
    for (const auto& kv : subscriptions_) {
        const auto& sub = kv.second;
        if (!sub.active || sub.stream_id != stream_id) continue;
        if (sub.config_version != config_ver || sub.calibration_version != calib_ver) continue;
        // Another active subscriber started at or before window_start and thus kept full history.
        if (sub.effective_from <= window_start) {
            return true;
        }
    }
    return false;
}

SubscriptionAck SimServerIo::SubscribeLocked(uint64_t client_id, const IoStreamDescriptor& desc) {
    SubscriptionAck ack;
    ack.run_id = run_batch_;
    ack.stream_id = desc.stream_id;

    auto cit = clients_.find(client_id);
    if (cit == clients_.end() || !cit->second.connected) {
        ack.error = SimErrorCode::kNotFound;
        return ack;
    }

    // Strict Ground Truth access isolation: only ExternalEvaluator may subscribe to GT streams.
    if (desc.is_ground_truth && !HasRole(cit->second.roles_mask, ClientRole::kExternalEvaluator)) {
        ack.error = SimErrorCode::kUnauthorized;
        return ack;
    }

    // Effective at next unaccepted step boundary:
    // If a step is currently in progress, next unaccepted boundary is active_step_->t_end;
    // otherwise it is current_time_.
    RationalTime effective_from =
        (active_step_ && !active_step_->finished) ? active_step_->t_end : current_time_;

    uint64_t first_seq = 0;
    RationalTime first_delivery{0, 1};
    bool seq_pending = false;

    if (desc.is_event_driven) {
        seq_pending = true;
    } else {
        uint64_t k = FirstSeqStrictlyAfter(effective_from, desc.phase, desc.rate_num, desc.rate_den);
        if (desc.is_cross_step) {
            RationalTime win_start =
                RationalTime::ReleaseAt(desc.phase, desc.rate_num, desc.rate_den, k - 1);
            RationalTime win_end =
                RationalTime::ReleaseAt(desc.phase, desc.rate_num, desc.rate_den, k);
            if (effective_from > win_start) {
                // Subscribed mid-window! Only reuse current window if another active subscriber
                // preserved identical full history since <= win_start.
                if (HasFullHistoryPreservedLocked(desc.stream_id, win_start, desc.config_version,
                                                  desc.calibration_version)) {
                    first_seq = k;
                    first_delivery = win_end;
                } else {
                    first_seq = k + 1;
                    first_delivery = RationalTime::ReleaseAt(
                        desc.phase, desc.rate_num, desc.rate_den, first_seq);
                }
            } else {
                first_seq = k;
                first_delivery = win_end;
            }
        } else {
            first_seq = k;
            first_delivery =
                RationalTime::ReleaseAt(desc.phase, desc.rate_num, desc.rate_den, first_seq);
        }
    }

    uint64_t sub_id = next_subscription_id_++;
    uint64_t gen_key = PackClientStream(client_id, desc.stream_id);
    uint32_t gen = ++client_stream_gen_[gen_key];

    SubscriptionRecord rec;
    rec.subscription_id = sub_id;
    rec.client_id = client_id;
    rec.stream_id = desc.stream_id;
    rec.generation = gen;
    rec.effective_from = effective_from;
    rec.first_expected_sequence = first_seq;
    rec.first_delivery_time = first_delivery;
    rec.active = true;
    rec.pending_unsubscribe = false;
    rec.config_version = desc.config_version;
    rec.calibration_version = desc.calibration_version;
    subscriptions_[sub_id] = rec;

    cit->second.subscription_version += 1;

    ack.subscription_id = sub_id;
    ack.generation = gen;
    ack.effective_from = effective_from;
    ack.first_expected_sequence = first_seq;
    ack.first_delivery_time = first_delivery;
    ack.sequence_pending = seq_pending;
    ack.error = SimErrorCode::kOk;
    return ack;
}

SubscriptionAck SimServerIo::SubscribeByStreamId(uint64_t client_id, uint32_t stream_id) {
    std::lock_guard<std::mutex> lock(mu_);
    auto sit = streams_.find(stream_id);
    if (sit == streams_.end()) {
        SubscriptionAck ack;
        ack.run_id = run_batch_;
        ack.stream_id = stream_id;
        ack.error = SimErrorCode::kNotFound;
        return ack;
    }
    return SubscribeLocked(client_id, sit->second);
}

SubscriptionAck SimServerIo::SubscribeBySensorId(uint64_t client_id,
                                                 const std::string& sensor_id) {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<const IoStreamDescriptor*> matches;
    for (const auto& kv : streams_) {
        if (kv.second.sensor_id == sensor_id) {
            matches.push_back(&kv.second);
        }
    }
    SubscriptionAck ack;
    ack.run_id = run_batch_;
    if (matches.empty()) {
        ack.error = SimErrorCode::kNotFound;
        return ack;
    }
    if (matches.size() > 1) {
        // Ambiguous shorthand when sensor has multiple streams -> caller must specify stream_id.
        ack.error = SimErrorCode::kInvalidArgument;
        return ack;
    }
    return SubscribeLocked(client_id, *matches.front());
}

SimErrorCode SimServerIo::Unsubscribe(uint64_t client_id, uint64_t subscription_id) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = subscriptions_.find(subscription_id);
    if (it == subscriptions_.end() || it->second.client_id != client_id) {
        return SimErrorCode::kNotFound;
    }
    // Takes effect at next unaccepted step boundary (does not alter in-flight frozen step).
    if (active_step_ && !active_step_->finished) {
        it->second.pending_unsubscribe = true;
    } else {
        it->second.active = false;
        auto cit = clients_.find(client_id);
        if (cit != clients_.end()) {
            cit->second.subscription_version += 1;
        }
    }
    return SimErrorCode::kOk;
}

SimErrorCode SimServerIo::ReleaseLease(const BufferLease& lease, const std::string& holder_id) {
    return pool_manager_->ReleaseLease(lease, holder_id);
}

SimErrorCode SimServerIo::AcquireControl(uint64_t client_id,
                                         EntityId vehicle_id,
                                         uint32_t domain_mask) {
    std::lock_guard<std::mutex> lock(mu_);
    auto cit = clients_.find(client_id);
    if (cit == clients_.end() || !cit->second.connected) return SimErrorCode::kNotFound;
    if (!HasRole(cit->second.roles_mask, ClientRole::kControlClient)) {
        return SimErrorCode::kUnauthorized;
    }
    for (uint32_t d = 0; d < 5; ++d) {
        if ((domain_mask & (1u << d)) == 0) continue;
        uint64_t key = PackVehicleDomain(vehicle_id.id, d);
        auto oit = vehicle_domain_owner_.find(key);
        if (oit != vehicle_domain_owner_.end() && oit->second != client_id) {
            return SimErrorCode::kRoleConflict;
        }
    }
    for (uint32_t d = 0; d < 5; ++d) {
        if ((domain_mask & (1u << d)) == 0) continue;
        vehicle_domain_owner_[PackVehicleDomain(vehicle_id.id, d)] = client_id;
    }
    return SimErrorCode::kOk;
}

SimErrorCode SimServerIo::ReleaseControl(uint64_t client_id,
                                         EntityId vehicle_id,
                                         uint32_t domain_mask) {
    std::lock_guard<std::mutex> lock(mu_);
    for (uint32_t d = 0; d < 5; ++d) {
        if ((domain_mask & (1u << d)) == 0) continue;
        uint64_t key = PackVehicleDomain(vehicle_id.id, d);
        auto oit = vehicle_domain_owner_.find(key);
        if (oit != vehicle_domain_owner_.end() && oit->second == client_id) {
            vehicle_domain_owner_.erase(oit);
        }
    }
    return SimErrorCode::kOk;
}

void SimServerIo::RecordCompletedStepLocked(uint64_t request_id,
                                            const StepRequest& req,
                                            const StepResponse& resp) {
    auto it = completed_steps_.find(request_id);
    if (it != completed_steps_.end()) {
        it->second = {req, resp};
        return;
    }
    completed_steps_.emplace(request_id, std::make_pair(req, resp));
    completed_step_order_.push_back(request_id);
    while (config_.max_completed_steps_history > 0 &&
           completed_step_order_.size() > config_.max_completed_steps_history) {
        uint64_t oldest = completed_step_order_.front();
        completed_step_order_.pop_front();
        completed_steps_.erase(oldest);
    }
}

void SimServerIo::RecordCommandStatusLocked(const std::string& key, CommandStatus status) {
    auto it = command_status_.find(key);
    if (it != command_status_.end()) {
        it->second = status;
        return;
    }
    command_status_.emplace(key, status);
    command_status_order_.push_back(key);
    while (config_.max_command_status_history > 0 &&
           command_status_order_.size() > config_.max_command_status_history) {
        std::string oldest = std::move(command_status_order_.front());
        command_status_order_.pop_front();
        command_status_.erase(oldest);
    }
}

SimErrorCode SimServerIo::SubmitControl(uint64_t client_id, const VehicleCommand& cmd) {
    std::lock_guard<std::mutex> lock(mu_);
    auto cit = clients_.find(client_id);
    if (cit == clients_.end() || !cit->second.connected) return SimErrorCode::kNotFound;
    if (!HasRole(cit->second.roles_mask, ClientRole::kControlClient)) {
        return SimErrorCode::kUnauthorized;
    }
    if (cmd.run_batch != run_batch_) {
        return SimErrorCode::kInvalidState;
    }
    for (uint32_t d = 0; d < 5; ++d) {
        if ((cmd.field_mask & (1u << d)) == 0) continue;
        uint64_t key = PackVehicleDomain(cmd.vehicle_id.id, d);
        auto oit = vehicle_domain_owner_.find(key);
        if (oit != vehicle_domain_owner_.end() && oit->second != client_id) {
            return SimErrorCode::kUnauthorized;
        }
    }
    std::string ckey = MakeCommandKey(cmd.source, cmd.seq);
    if (command_status_.count(ckey) == 0) {
        RecordCommandStatusLocked(ckey, CommandStatus::kReceived);
    }
    auto& latest = latest_control_seq_[cmd.source];
    if (cmd.seq > latest) latest = cmd.seq;
    metrics_.IncrementCounter("control_commands_received");
    return SimErrorCode::kOk;
}

CommandStatus SimServerIo::GetCommandStatus(const std::string& source, uint64_t seq) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = command_status_.find(MakeCommandKey(source, seq));
    return it == command_status_.end() ? CommandStatus::kRejected : it->second;
}

SimErrorCode SimServerIo::SpawnActor(uint64_t client_id, const ActorSnapshot& actor) {
    std::lock_guard<std::mutex> lock(mu_);
    auto cit = clients_.find(client_id);
    if (cit == clients_.end() || !cit->second.connected) return SimErrorCode::kNotFound;
    if (!HasRole(cit->second.roles_mask, ClientRole::kAdvancingClient)) {
        return SimErrorCode::kUnauthorized;
    }
    actors_.push_back(actor);
    return SimErrorCode::kOk;
}

SimErrorCode SimServerIo::DestroyActor(uint64_t client_id, EntityId id) {
    std::lock_guard<std::mutex> lock(mu_);
    auto cit = clients_.find(client_id);
    if (cit == clients_.end() || !cit->second.connected) return SimErrorCode::kNotFound;
    if (!HasRole(cit->second.roles_mask, ClientRole::kAdvancingClient)) {
        return SimErrorCode::kUnauthorized;
    }
    auto it = std::remove_if(actors_.begin(), actors_.end(),
                             [&](const ActorSnapshot& a) { return a.entity == id; });
    if (it == actors_.end()) return SimErrorCode::kNotFound;
    actors_.erase(it, actors_.end());
    return SimErrorCode::kOk;
}

std::vector<ActorSnapshot> SimServerIo::ListActors() const {
    std::lock_guard<std::mutex> lock(mu_);
    return actors_;
}

bool SimServerIo::StepRequestsMatch(const StepRequest& a, const StepRequest& b) {
    return a.run_id == b.run_id && a.request_id == b.request_id &&
           a.expected_step == b.expected_step && a.input_fence == b.input_fence;
}

StepResponse SimServerIo::Step(uint64_t client_id, const StepRequest& req) {
    struct PushJob {
        uint64_t client_id = 0;
        bool is_participant = false;
        IServerClientSink* sink = nullptr;
        DeliveredSample sample;
        bool needs_lease_from_pool = false;
    };
    struct ManifestJob {
        uint64_t client_id = 0;
        IServerClientSink* sink = nullptr;
        StepCompletionManifest manifest;
    };

    std::shared_ptr<ActiveStepState> step_state;
    std::vector<PushJob> push_jobs;
    std::vector<ManifestJob> manifest_jobs;
    ServerDeliveryHooks local_hooks;
    CompletionLevel step_level = CompletionLevel::kCallbackCompleted;

    {
        std::lock_guard<std::mutex> lock(mu_);
        StepResponse resp;
        resp.run_id = run_batch_;
        resp.request_id = req.request_id;
        resp.step_index = step_index_;
        resp.t_start = current_time_;
        resp.t_end = current_time_;

        if (config_.stepping_mode != SteppingMode::kSynchronous) {
            resp.state = StepExecutionState::kFailed;
            resp.error = SimErrorCode::kModeMismatch;
            resp.error_detail = "Step() is only valid in synchronous mode";
            return resp;
        }

        auto cit = clients_.find(client_id);
        if (cit == clients_.end() || !cit->second.connected ||
            !HasRole(cit->second.roles_mask, ClientRole::kAdvancingClient)) {
            resp.state = StepExecutionState::kFailed;
            resp.error = SimErrorCode::kUnauthorized;
            resp.error_detail = "Client does not hold AdvancingClient role";
            return resp;
        }

        if (req.run_id != run_batch_) {
            resp.state = StepExecutionState::kFailed;
            resp.error = SimErrorCode::kInvalidState;
            resp.error_detail = "RunBatchId mismatch";
            return resp;
        }

        // Idempotent check against completed steps (same request_id).
        auto comp_it = completed_steps_.find(req.request_id);
        if (comp_it != completed_steps_.end()) {
            if (StepRequestsMatch(comp_it->second.first, req)) {
                return comp_it->second.second;
            }
            resp.state = StepExecutionState::kFailed;
            resp.error = SimErrorCode::kInvalidArgument;
            resp.error_detail = "Duplicate request_id with conflicting parameters";
            return resp;
        }

        // Check concurrent in-flight step.
        if (active_step_ && !active_step_->finished) {
            if (StepRequestsMatch(active_step_->original_request, req)) {
                // Same in-flight request_id: return current status without advancing again.
                resp.step_index = active_step_->step_index;
                resp.t_start = active_step_->t_start;
                resp.t_end = active_step_->t_end;
                resp.state = StepExecutionState::kServerCommittedWaitingBarrier;
                resp.error = SimErrorCode::kStepInProgress;
                return resp;
            }
            resp.state = StepExecutionState::kFailed;
            resp.error = SimErrorCode::kStepInProgress;
            resp.error_detail = "Another step is already in progress";
            return resp;
        }

        if (lifecycle_state_ != LifecycleState::kRunning &&
            lifecycle_state_ != LifecycleState::kReady) {
            resp.state = StepExecutionState::kFailed;
            resp.error = SimErrorCode::kInvalidState;
            resp.error_detail = "Server is not in Ready/Running state";
            return resp;
        }
        lifecycle_state_ = LifecycleState::kRunning;

        if (req.expected_step != step_index_) {
            resp.state = StepExecutionState::kFailed;
            resp.error = SimErrorCode::kInvalidState;
            resp.error_detail = "expected_step mismatch";
            return resp;
        }

        // Verify input_fence before accepting step! Missing fenced input returns kInputNotReady
        // and does NOT advance simulation time.
        for (const auto& kv : req.input_fence) {
            auto lit = latest_control_seq_.find(kv.first);
            uint64_t have = (lit == latest_control_seq_.end()) ? 0 : lit->second;
            if (have < kv.second) {
                resp.state = StepExecutionState::kFailed;
                resp.error = SimErrorCode::kInputNotReady;
                resp.error_detail = "Missing fenced input from source: " + kv.first;
                return resp;
            }
        }

        // Apply any deferred unsubscriptions before freezing this new step.
        for (auto& kv : subscriptions_) {
            if (kv.second.pending_unsubscribe) {
                kv.second.active = false;
                kv.second.pending_unsubscribe = false;
                auto sub_cit = clients_.find(kv.second.client_id);
                if (sub_cit != clients_.end()) {
                    sub_cit->second.subscription_version += 1;
                }
            }
        }

        RationalTime t_start = current_time_;
        RationalTime t_end = t_start + config_.step_period;
        uint64_t next_step_idx = step_index_ + 1;
        step_level = cit->second.completion_level;

        // Monotonic step deadline computed at acceptance (retries never refresh it).
        int64_t accept_ns = NowNs();
        int64_t timeout_ns = static_cast<int64_t>(req.step_timeout_ms) * 1000000LL;

        step_state = std::make_shared<ActiveStepState>();
        step_state->request_id = req.request_id;
        step_state->run_id = run_batch_;
        step_state->step_index = next_step_idx;
        step_state->t_start = t_start;
        step_state->t_end = t_end;
        step_state->level = step_level;
        step_state->deadline_ns = accept_ns + timeout_ns;
        step_state->original_request = req;

        // Commit simulation time advance.
        step_index_ = next_step_idx;
        current_time_ = t_end;
        active_step_ = step_state;
        local_hooks = hooks_;

        // Freeze participants & generate manifests and sample push jobs.
        uint32_t total_expected = 0;

        // Precompute due sequences for every registered stream in (t_start, t_end].
        std::unordered_map<uint32_t, std::vector<uint64_t>> stream_due_seqs;
        for (const auto& skv : streams_) {
            stream_due_seqs[skv.first] = ComputeDueSequences(skv.second, t_start, t_end);
        }

        for (const auto& ckv : clients_) {
            const auto& csess = ckv.second;
            if (!csess.connected) continue;

            StepCompletionManifest manifest;
            manifest.run_id = run_batch_;
            manifest.request_id = req.request_id;
            manifest.step_index = next_step_idx;
            manifest.t_start = t_start;
            manifest.t_end = t_end;
            manifest.participant_client_id = csess.client_id;
            manifest.subscription_version = csess.subscription_version;
            manifest.server_status = SimErrorCode::kOk;

            // Gather active subscriptions for this client sorted by stream_id.
            std::vector<const SubscriptionRecord*> csubs;
            for (const auto& sub_kv : subscriptions_) {
                if (sub_kv.second.client_id == csess.client_id && sub_kv.second.active &&
                    sub_kv.second.effective_from <= t_start) {
                    csubs.push_back(&sub_kv.second);
                }
            }
            std::sort(csubs.begin(), csubs.end(),
                      [](const SubscriptionRecord* a, const SubscriptionRecord* b) {
                          return a->stream_id < b->stream_id;
                      });

            for (const SubscriptionRecord* sub : csubs) {
                auto desc_it = streams_.find(sub->stream_id);
                if (desc_it == streams_.end()) continue;
                const IoStreamDescriptor& desc = desc_it->second;

                StreamExpectation exp;
                exp.sensor_id = desc.sensor_id;
                exp.stream_id = desc.stream_id;
                exp.subscription_id = sub->subscription_id;
                exp.generation = sub->generation;

                const auto& all_due = stream_due_seqs[desc.stream_id];
                for (uint64_t seq : all_due) {
                    // P1-1: Never include sequences before subscriber's confirmed first_expected_sequence!
                    if (sub->first_expected_sequence > 0 && seq < sub->first_expected_sequence) {
                        continue;
                    }
                    exp.expected_sequences.push_back(seq);

                    RationalTime sample_end = RationalTime::ReleaseAt(
                        desc.phase, desc.rate_num, desc.rate_den, seq);
                    RationalTime sample_start =
                        desc.is_cross_step
                            ? RationalTime::ReleaseAt(desc.phase, desc.rate_num, desc.rate_den,
                                                      seq - 1)
                            : sample_end;

                    DeliveredSample ds;
                    ds.header.run_batch = run_batch_;
                    ds.header.sensor_id = desc.sensor_id;
                    ds.header.stream_id = desc.stream_id;
                    ds.header.sample_id = next_sample_id_++;
                    ds.header.sequence = seq;
                    ds.header.frame_group_id = next_step_idx;
                    ds.header.sample_time_start = sample_start;
                    ds.header.sample_time_end = sample_end;
                    ds.header.calibration_version = desc.calibration_version;
                    ds.header.valid = true;
                    ds.subscription_id = sub->subscription_id;
                    ds.subscription_generation = sub->generation;

                    if (local_hooks.payload_generator) {
                        ds.payload = local_hooks.payload_generator(desc, seq, sample_end);
                    } else {
                        ds.payload.resize(16, 0);
                        uint64_t s64 = seq;
                        std::memcpy(ds.payload.data(), &s64, sizeof(s64));
                        std::memcpy(ds.payload.data() + 8, &desc.stream_id, sizeof(desc.stream_id));
                    }

                    PushJob pj;
                    pj.client_id = csess.client_id;
                    pj.is_participant = csess.is_participant;
                    pj.sink = csess.sink;
                    pj.sample = std::move(ds);
                    // Required participant channels use the BufferLeasePoolManager;
                    // Observers get isolated bounded copies so they can NEVER pin required slots!
                    pj.needs_lease_from_pool = csess.is_participant;
                    push_jobs.push_back(std::move(pj));
                }

                exp.expected_count = static_cast<uint32_t>(exp.expected_sequences.size());
                if (csess.is_participant) {
                    total_expected += exp.expected_count;
                }
                manifest.streams.push_back(std::move(exp));
            }

            if (csess.is_participant) {
                step_state->frozen_participants.insert(csess.client_id);
                step_state->frozen_sub_versions[csess.client_id] = csess.subscription_version;
                step_state->frozen_participant_levels[csess.client_id] = csess.completion_level;
                if (csess.completion_level != CompletionLevel::kServerCompleted) {
                    step_state->barrier_wait_participants.insert(csess.client_id);
                }
                if (static_cast<uint8_t>(csess.completion_level) >
                    static_cast<uint8_t>(step_level)) {
                    step_level = csess.completion_level;
                }
                if (csess.sink) {
                    manifest_jobs.push_back(ManifestJob{csess.client_id, csess.sink, std::move(manifest)});
                }
            }
        }

        step_state->level = step_level;
        step_state->final_response.run_id = run_batch_;
        step_state->final_response.request_id = req.request_id;
        step_state->final_response.step_index = next_step_idx;
        step_state->final_response.t_start = t_start;
        step_state->final_response.t_end = t_end;
        step_state->final_response.completion_level = step_level;
        step_state->final_response.total_expected_samples = total_expected;
        metrics_.IncrementCounter("steps_executed");
    }

    // Deliver samples OUTSIDE mu_ so callbacks, lease releases, and BarrierAcks never deadlock!
    bool pool_exhausted_error = false;
    const auto pool_wait_real_deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(req.step_timeout_ms);
    for (auto& pj : push_jobs) {
        if (!pj.sink) continue;
        if (pj.needs_lease_from_pool) {
            WriteSlotHandle wh;
            SimErrorCode acq = pool_manager_->AcquireForWrite(&wh);
            // Bounded wait respecting req.step_timeout_ms while consumer threads release slots.
            while (acq == SimErrorCode::kBufferPoolExhausted) {
                if (NowNs() >= step_state->deadline_ns ||
                    std::chrono::steady_clock::now() >= pool_wait_real_deadline) {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                acq = pool_manager_->AcquireForWrite(&wh);
            }
            if (acq != SimErrorCode::kOk) {
                pool_exhausted_error = true;
                break;
            }
            size_t copy_len = std::min(pj.sample.payload.size(), wh.capacity);
            if (copy_len > 0) {
                std::memcpy(wh.data, pj.sample.payload.data(), copy_len);
            }
            pool_manager_->CommitWrite(wh, copy_len, false);
            BufferLease lease;
            std::string holder = "client_" + std::to_string(pj.client_id);
            pool_manager_->GrantLease(wh, holder, &lease);
            pj.sample.header.lease = lease;
            // Clear inline payload when transferred via lease so client must read via lease & release!
            pj.sample.payload.clear();
        }

        bool allow_send = true;
        if (local_hooks.before_send_sample) {
            allow_send = local_hooks.before_send_sample(pj.client_id, pj.sample);
        }
        if (allow_send) {
            pj.sink->OnSamplePushed(pj.sample);
        } else if (pj.sample.header.lease.IsValid()) {
            // Dropped in transit: release lease so pool doesn't leak.
            pool_manager_->ReleaseLease(pj.sample.header.lease,
                                        "client_" + std::to_string(pj.client_id));
        }
    }

    if (pool_exhausted_error) {
        std::lock_guard<std::mutex> lock(mu_);
        step_state->finished = true;
        step_state->final_response.state = StepExecutionState::kFailed;
        step_state->final_response.error = SimErrorCode::kBufferPoolExhausted;
        step_state->final_response.error_detail = "Transport buffer pool exhausted during step";
        RecordCompletedStepLocked(req.request_id, req, step_state->final_response);
        return step_state->final_response;
    }

    // Send StepCompletionManifests to participating clients.
    for (auto& mj : manifest_jobs) {
        bool allow_send = true;
        if (local_hooks.before_send_manifest) {
            allow_send = local_hooks.before_send_manifest(mj.client_id, mj.manifest);
        }
        if (allow_send && mj.sink) {
            mj.sink->OnStepManifest(mj.manifest);
        }
    }

    // If every participant is configured for ServerCompleted, return immediately after handoff!
    if (step_state->barrier_wait_participants.empty()) {
        std::lock_guard<std::mutex> lock(mu_);
        step_state->finished = true;
        step_state->final_response.state = StepExecutionState::kSucceeded;
        step_state->final_response.error = SimErrorCode::kOk;
        RecordCompletedStepLocked(req.request_id, req, step_state->final_response);
        return step_state->final_response;
    }

    // Wait for all frozen barrier participants' BarrierAcks up to monotonic step_timeout_ms.
    std::unique_lock<std::mutex> lock(mu_);
    while (!step_state->finished) {
        // Check if all frozen barrier participants have acked.
        bool all_acked = true;
        for (uint64_t pid : step_state->barrier_wait_participants) {
            if (step_state->received_acks.count(pid) == 0) {
                all_acked = false;
                break;
            }
        }
        if (all_acked) {
            step_state->finished = true;
            step_state->final_response.state = StepExecutionState::kSucceeded;
            step_state->final_response.error = SimErrorCode::kOk;
            break;
        }

        int64_t now = NowNs();
        if (now >= step_state->deadline_ns) {
            step_state->finished = true;
            step_state->final_response.state = StepExecutionState::kFailed;
            step_state->final_response.error = SimErrorCode::kDeliveryAckTimeout;
            step_state->final_response.error_detail =
                "Sync completion barrier timed out waiting for BarrierAck";
            break;
        }

        int64_t wait_ms = std::max<int64_t>(1, (step_state->deadline_ns - now) / 1000000LL);
        if (config_.clock) {
            // VirtualWallClock mode: short real-time wait so BarrierAck thread can signal or clock advances.
            step_cv_.wait_for(lock, std::chrono::milliseconds(std::min<int64_t>(wait_ms, 5)));
        } else {
            step_cv_.wait_for(lock, std::chrono::milliseconds(wait_ms));
        }
    }

    RecordCompletedStepLocked(req.request_id, req, step_state->final_response);
    return step_state->final_response;
}

SimErrorCode SimServerIo::SubmitBarrierAck(const BarrierAck& ack) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!active_step_ || active_step_->run_id != ack.run_id ||
        active_step_->step_index != ack.step_index ||
        active_step_->request_id != ack.request_id) {
        return SimErrorCode::kInvalidState;
    }
    // Terminal state is immutable: late ack after timeout cannot flip failure to success!
    if (active_step_->finished) {
        return SimErrorCode::kInvalidState;
    }
    if (active_step_->frozen_participants.count(ack.participant_client_id) == 0) {
        return SimErrorCode::kUnauthorized;
    }
    auto sv_it = active_step_->frozen_sub_versions.find(ack.participant_client_id);
    if (sv_it != active_step_->frozen_sub_versions.end() &&
        sv_it->second != ack.subscription_version) {
        return SimErrorCode::kInvalidState;
    }

    // Check monotonic deadline before accepting.
    if (NowNs() > active_step_->deadline_ns) {
        active_step_->finished = true;
        active_step_->final_response.state = StepExecutionState::kFailed;
        active_step_->final_response.error = SimErrorCode::kDeliveryAckTimeout;
        active_step_->final_response.error_detail = "Late BarrierAck arrived after step deadline";
        step_cv_.notify_all();
        return SimErrorCode::kDeliveryAckTimeout;
    }

    if (ack.status != SimErrorCode::kOk) {
        active_step_->received_acks[ack.participant_client_id] = ack;
        active_step_->finished = true;
        active_step_->final_response.state = StepExecutionState::kFailed;
        active_step_->final_response.error = ack.status;
        active_step_->final_response.error_detail = ack.failure_reason;
        step_cv_.notify_all();
        return SimErrorCode::kOk;
    }

    // Validate achieved completion level satisfies this participant's configured required level.
    auto lv_it = active_step_->frozen_participant_levels.find(ack.participant_client_id);
    CompletionLevel required_level =
        (lv_it != active_step_->frozen_participant_levels.end()) ? lv_it->second
                                                                 : active_step_->level;
    if (static_cast<uint8_t>(ack.achieved_level) < static_cast<uint8_t>(required_level)) {
        return SimErrorCode::kInvalidArgument;
    }

    active_step_->received_acks[ack.participant_client_id] = ack;

    bool all_acked = true;
    for (uint64_t pid : active_step_->barrier_wait_participants) {
        if (active_step_->received_acks.count(pid) == 0) {
            all_acked = false;
            break;
        }
    }
    if (all_acked) {
        active_step_->finished = true;
        active_step_->final_response.state = StepExecutionState::kSucceeded;
        active_step_->final_response.error = SimErrorCode::kOk;
        step_cv_.notify_all();
    }
    return SimErrorCode::kOk;
}

StepResponse SimServerIo::GetStepStatus(uint64_t request_id) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = completed_steps_.find(request_id);
    if (it != completed_steps_.end()) {
        return it->second.second;
    }
    if (active_step_ && active_step_->request_id == request_id) {
        StepResponse r = active_step_->final_response;
        r.state = active_step_->finished ? r.state
                                         : StepExecutionState::kServerCommittedWaitingBarrier;
        return r;
    }
    StepResponse missing;
    missing.request_id = request_id;
    missing.state = StepExecutionState::kNotFound;
    missing.error = SimErrorCode::kNotFound;
    return missing;
}

RationalTime SimServerIo::GetTime() const {
    std::lock_guard<std::mutex> lock(mu_);
    return current_time_;
}

RunBatchId SimServerIo::GetRunId() const {
    std::lock_guard<std::mutex> lock(mu_);
    return run_batch_;
}

uint64_t SimServerIo::GetStepIndex() const {
    std::lock_guard<std::mutex> lock(mu_);
    return step_index_;
}

void SimServerIo::SetDeliveryHooks(ServerDeliveryHooks hooks) {
    std::lock_guard<std::mutex> lock(mu_);
    hooks_ = std::move(hooks);
}

}  // namespace gs
