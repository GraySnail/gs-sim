#include "sensors/stream_registry.hpp"

#include <algorithm>

namespace gs {

const char* StreamOutputKindToString(StreamOutputKind kind) {
    switch (kind) {
        case StreamOutputKind::kColor: return "color";
        case StreamOutputKind::kDepth: return "depth";
        case StreamOutputKind::kSemantic: return "semantic";
        case StreamOutputKind::kInstance: return "instance";
        case StreamOutputKind::kOpticalFlow: return "optical_flow";
        case StreamOutputKind::kPointCloud: return "point_cloud";
        case StreamOutputKind::kUltrasonic: return "ultrasonic";
        case StreamOutputKind::kRadar: return "radar";
        case StreamOutputKind::kImu: return "imu";
        case StreamOutputKind::kGnss: return "gnss";
        case StreamOutputKind::kChassis: return "chassis";
        case StreamOutputKind::kGroundTruth: return "ground_truth";
    }
    return "unknown";
}

StreamRegistry::StreamRegistry(RunBatchId run_batch) : run_batch_(run_batch) {}

void StreamRegistry::ResetForRunBatch(RunBatchId run_batch) {
    run_batch_ = run_batch;
    next_stream_id_ = 1;
    next_sample_id_ = 1;
    next_subscription_id_ = 1;
    streams_.clear();
    name_to_stream_id_.clear();
    subscriptions_.clear();
    subscriber_generations_.clear();
}

uint32_t StreamRegistry::RegisterStream(StreamDescriptor desc, std::string* error_out) {
    if (desc.sensor_id.empty()) {
        if (error_out) *error_out = "sensor_id must not be empty";
        return 0;
    }
    if (desc.stream_name.empty()) {
        const char* mode_str = (desc.mode == MeasurementMode::kIdeal) ? "ideal" : "realistic";
        desc.stream_name = desc.sensor_id + "/" + mode_str + "/" +
                           StreamOutputKindToString(desc.output_kind);
    }
    if (name_to_stream_id_.count(desc.stream_name) > 0) {
        if (error_out) *error_out = "Duplicate stream_name in run batch: " + desc.stream_name;
        return 0;
    }
    uint32_t assigned_id = next_stream_id_++;
    desc.stream_id = assigned_id;
    name_to_stream_id_[desc.stream_name] = assigned_id;
    streams_[assigned_id] = StreamState{std::move(desc), 0};
    return assigned_id;
}

std::optional<StreamDescriptor> StreamRegistry::FindStream(uint32_t stream_id) const {
    auto it = streams_.find(stream_id);
    if (it == streams_.end()) return std::nullopt;
    return it->second.desc;
}

std::optional<StreamDescriptor> StreamRegistry::FindStreamByName(
    const std::string& stream_name) const {
    auto nit = name_to_stream_id_.find(stream_name);
    if (nit == name_to_stream_id_.end()) return std::nullopt;
    return FindStream(nit->second);
}

std::vector<StreamDescriptor> StreamRegistry::ListStreams() const {
    std::vector<StreamDescriptor> result;
    result.reserve(streams_.size());
    for (const auto& kv : streams_) {
        result.push_back(kv.second.desc);
    }
    std::sort(result.begin(), result.end(),
              [](const StreamDescriptor& a, const StreamDescriptor& b) {
                  return a.stream_id < b.stream_id;
              });
    return result;
}

SensorAcquisition StreamRegistry::BeginAcquisition(const std::string& sensor_id,
                                                   RationalTime sample_time_start,
                                                   RationalTime sample_time_end,
                                                   uint64_t frame_group_id) {
    SensorAcquisition acq;
    acq.run_batch = run_batch_;
    acq.sensor_id = sensor_id;
    acq.sample_id = next_sample_id_++;
    acq.frame_group_id = frame_group_id;
    acq.sample_time_start = sample_time_start;
    acq.sample_time_end = sample_time_end;
    return acq;
}

std::optional<SensorSampleHeader> StreamRegistry::NextPlannedHeader(
    uint32_t stream_id,
    const SensorAcquisition& acquisition,
    bool is_initial_state,
    std::string* error_out) {
    auto it = streams_.find(stream_id);
    if (it == streams_.end()) {
        if (error_out) *error_out = "Unknown stream_id";
        return std::nullopt;
    }
    StreamState& st = it->second;
    if (st.desc.sensor_id != acquisition.sensor_id) {
        if (error_out) {
            *error_out = "Acquisition sensor_id '" + acquisition.sensor_id +
                         "' does not match stream sensor_id '" + st.desc.sensor_id + "'";
        }
        return std::nullopt;
    }

    uint64_t seq = 0;
    if (!is_initial_state) {
        st.planned_sequence += 1;
        seq = st.planned_sequence;
    }

    SensorSampleHeader header;
    header.run_batch = run_batch_;
    header.sensor_id = st.desc.sensor_id;
    header.stream_id = st.desc.stream_id;
    header.sample_id = acquisition.sample_id;
    header.sequence = seq;
    header.frame_group_id = acquisition.frame_group_id;
    header.sample_time_start = acquisition.sample_time_start;
    header.sample_time_end = acquisition.sample_time_end;
    header.mode = st.desc.mode;
    header.calibration_version = st.desc.calibration_version;
    header.schema_version = st.desc.schema_version;
    header.valid = true;
    return header;
}

uint64_t StreamRegistry::CurrentPlannedSequence(uint32_t stream_id) const {
    auto it = streams_.find(stream_id);
    if (it == streams_.end()) return 0;
    return it->second.planned_sequence;
}

std::string StreamRegistry::SubscriberPairKey(uint32_t stream_id,
                                              const std::string& subscriber_id) {
    return std::to_string(stream_id) + "#" + subscriber_id;
}

std::optional<SubscriptionRecord> StreamRegistry::Subscribe(uint32_t stream_id,
                                                            const std::string& subscriber_id,
                                                            bool authorized_ground_truth,
                                                            std::string* error_out) {
    auto it = streams_.find(stream_id);
    if (it == streams_.end()) {
        if (error_out) *error_out = "Unknown stream_id";
        return std::nullopt;
    }
    if (subscriber_id.empty()) {
        if (error_out) *error_out = "subscriber_id must not be empty";
        return std::nullopt;
    }
    if (it->second.desc.privileged_ground_truth && !authorized_ground_truth) {
        if (error_out) {
            *error_out = "Unauthorized subscription to privileged ground-truth stream: " +
                         it->second.desc.stream_name;
        }
        return std::nullopt;
    }

    std::string pair_key = SubscriberPairKey(stream_id, subscriber_id);
    uint32_t gen = ++subscriber_generations_[pair_key];

    SubscriptionRecord rec;
    rec.subscription_id = next_subscription_id_++;
    rec.stream_id = stream_id;
    rec.subscriber_id = subscriber_id;
    rec.generation = gen;
    rec.active = true;
    subscriptions_[rec.subscription_id] = rec;
    return rec;
}

bool StreamRegistry::Unsubscribe(uint64_t subscription_id) {
    auto it = subscriptions_.find(subscription_id);
    if (it == subscriptions_.end() || !it->second.active) return false;
    it->second.active = false;
    return true;
}

std::optional<SubscriptionRecord> StreamRegistry::GetSubscription(uint64_t subscription_id) const {
    auto it = subscriptions_.find(subscription_id);
    if (it == subscriptions_.end()) return std::nullopt;
    return it->second;
}

std::vector<SubscriptionRecord> StreamRegistry::ActiveSubscriptionsForStream(
    uint32_t stream_id) const {
    std::vector<SubscriptionRecord> out;
    for (const auto& kv : subscriptions_) {
        if (kv.second.active && kv.second.stream_id == stream_id) {
            out.push_back(kv.second);
        }
    }
    std::sort(out.begin(), out.end(),
              [](const SubscriptionRecord& a, const SubscriptionRecord& b) {
                  return a.subscription_id < b.subscription_id;
              });
    return out;
}

DeliveryDecision StreamRegistry::EvaluateDelivery(uint64_t subscription_id,
                                                  uint32_t expected_generation,
                                                  const SensorSampleHeader& header) {
    DeliveryDecision d;
    auto it = subscriptions_.find(subscription_id);
    if (it == subscriptions_.end() || !it->second.active) {
        d.inactive = true;
        return d;
    }
    SubscriptionRecord& rec = it->second;
    if (rec.stream_id != header.stream_id) {
        d.stream_mismatch = true;
        return d;
    }
    if (rec.generation != expected_generation) {
        d.stale_generation = true;
        return d;
    }
    if (rec.has_delivered_any && header.sequence <= rec.last_delivered_sequence) {
        d.is_duplicate = true;
        return d;
    }
    rec.has_delivered_any = true;
    rec.last_delivered_sequence = header.sequence;
    rec.callback_count += 1;
    d.deliver = true;
    return d;
}

DeterministicRng StreamRegistry::MakeSensorRng(uint64_t scenario_seed,
                                               const std::string& sensor_id,
                                               MeasurementMode mode,
                                               uint64_t sample_seq,
                                               uint64_t sample_index) {
    const char* mode_tag = (mode == MeasurementMode::kIdeal) ? "::ideal" : "::realistic";
    uint64_t stream_key = DeterministicRng::HashString(sensor_id + mode_tag);
    return DeterministicRng(scenario_seed, stream_key, sample_seq, sample_index);
}

const char* FaultTypeToString(FaultType type) {
    switch (type) {
        case FaultType::kFreeze: return "freeze";
        case FaultType::kBeamDrop: return "beam_drop";
        case FaultType::kDelay: return "delay";
        case FaultType::kDrift: return "drift";
        case FaultType::kLockLoss: return "lock_loss";
    }
    return "unknown";
}

const char* FaultStageToString(FaultStage stage) {
    switch (stage) {
        case FaultStage::kAcquisition: return "acquisition";
        case FaultStage::kPropagation: return "propagation";
        case FaultStage::kMeasurement: return "measurement";
        case FaultStage::kSignalProcessing: return "signal_processing";
        case FaultStage::kOutput: return "output";
    }
    return "unknown";
}

uint64_t FaultInjectionController::AddFault(FaultSpec spec) {
    spec.fault_id = next_fault_id_++;
    faults_.push_back(std::move(spec));
    return faults_.back().fault_id;
}

bool FaultInjectionController::RemoveFault(uint64_t fault_id) {
    auto it = std::remove_if(faults_.begin(), faults_.end(),
                             [fault_id](const FaultSpec& f) { return f.fault_id == fault_id; });
    if (it == faults_.end()) return false;
    faults_.erase(it, faults_.end());
    return true;
}

bool FaultInjectionController::SetFaultEnabled(uint64_t fault_id, bool enabled) {
    for (auto& f : faults_) {
        if (f.fault_id == fault_id) {
            f.enabled = enabled;
            return true;
        }
    }
    return false;
}

void FaultInjectionController::Clear() {
    faults_.clear();
    log_.clear();
    counters_ = FaultCounters{};
    real_drops_by_sensor_.clear();
    real_overruns_by_sensor_.clear();
}

std::vector<FaultSpec> FaultInjectionController::QueryActiveFaults(const std::string& sensor_id,
                                                                   FaultStage stage,
                                                                   RationalTime t) const {
    std::vector<FaultSpec> out;
    for (const auto& f : faults_) {
        if (!f.enabled) continue;
        if (f.sensor_id != sensor_id) continue;
        if (f.stage != stage) continue;
        if (t >= f.t_start && t <= f.t_end) {
            out.push_back(f);
        }
    }
    return out;
}

bool FaultInjectionController::HasActiveFault(const std::string& sensor_id,
                                              FaultStage stage,
                                              FaultType type,
                                              RationalTime t,
                                              FaultSpec* out_spec) const {
    for (const auto& f : faults_) {
        if (!f.enabled) continue;
        if (f.sensor_id != sensor_id) continue;
        if (f.stage != stage) continue;
        if (f.type != type) continue;
        if (t >= f.t_start && t <= f.t_end) {
            if (out_spec) *out_spec = f;
            return true;
        }
    }
    return false;
}

void FaultInjectionController::RecordInjection(const FaultSpec& spec,
                                               RationalTime original_sample_time,
                                               uint64_t sample_id,
                                               const std::string& detail) {
    FaultExecutionRecord rec;
    rec.fault_id = spec.fault_id;
    rec.sensor_id = spec.sensor_id;
    rec.stage = spec.stage;
    rec.type = spec.type;
    rec.original_sample_time = original_sample_time;
    rec.sample_id = sample_id;
    rec.detail = detail;
    log_.push_back(std::move(rec));

    counters_.injected_total += 1;
    switch (spec.type) {
        case FaultType::kFreeze: counters_.injected_freeze += 1; break;
        case FaultType::kBeamDrop: counters_.injected_beam_drop += 1; break;
        case FaultType::kDelay: counters_.injected_delay += 1; break;
        case FaultType::kDrift: counters_.injected_drift += 1; break;
        case FaultType::kLockLoss: counters_.injected_lock_loss += 1; break;
    }
}

void FaultInjectionController::RecordRealFrameDrop(const std::string& sensor_id,
                                                   RationalTime /*sample_time*/) {
    counters_.real_frame_drops += 1;
    real_drops_by_sensor_[sensor_id] += 1;
}

void FaultInjectionController::RecordRealOverrun(const std::string& sensor_id,
                                                 RationalTime /*sample_time*/) {
    counters_.real_overruns += 1;
    real_overruns_by_sensor_[sensor_id] += 1;
}

uint64_t FaultInjectionController::RealDropsForSensor(const std::string& sensor_id) const {
    auto it = real_drops_by_sensor_.find(sensor_id);
    return it == real_drops_by_sensor_.end() ? 0 : it->second;
}

uint64_t FaultInjectionController::RealOverrunsForSensor(const std::string& sensor_id) const {
    auto it = real_overruns_by_sensor_.find(sensor_id);
    return it == real_overruns_by_sensor_.end() ? 0 : it->second;
}

}  // namespace gs
