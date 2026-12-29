#include "simulation/scheduler/cross_step_acquisition.hpp"

#include <algorithm>
#include <cmath>

namespace gs {

const char* AcquisitionKindToString(AcquisitionKind kind) {
    switch (kind) {
        case AcquisitionKind::kSpinningLidar: return "spinning_lidar";
        case AcquisitionKind::kRollingShutterCamera: return "rolling_shutter_camera";
        case AcquisitionKind::kUltrasonicWindow: return "ultrasonic_window";
    }
    return "unknown";
}

const char* AcquisitionStateToString(AcquisitionState state) {
    switch (state) {
        case AcquisitionState::kCollecting: return "collecting";
        case AcquisitionState::kComplete: return "complete";
        case AcquisitionState::kDiscarded: return "discarded";
    }
    return "unknown";
}

AcquisitionInstance CrossStepAcquisitionManager::MakeWindowInstance(const DeviceSlot& slot,
                                                                    RunBatchId run_batch,
                                                                    uint64_t acq_seq,
                                                                    uint64_t global_counter) {
    // Window acq_seq (1-based) spans:
    //   window_start = origin + phase + (acq_seq - 1) * period
    //   window_end   = window_start + active_duration
    AcquisitionInstance inst;
    inst.run_batch = run_batch;
    inst.device_id = slot.config.device_id;
    inst.kind = slot.config.kind;
    inst.acq_seq = acq_seq;
    inst.window_start = slot.origin +
                        RationalTime::ReleaseAt(slot.config.phase,
                                                slot.config.rate_p,
                                                slot.config.rate_q,
                                                acq_seq - 1);
    inst.window_duration = slot.active_duration;
    inst.window_end = inst.window_start + inst.window_duration;
    inst.accumulated_time = RationalTime(0, 1);
    inst.accumulated_fraction = 0.0;
    inst.total_subsamples = slot.config.subsamples_per_window;
    (void)global_counter;
    inst.next_subsample_index = 0;
    inst.state = AcquisitionState::kCollecting;
    return inst;
}

RationalTime CrossStepAcquisitionManager::SubsampleTime(const AcquisitionInstance& inst,
                                                        uint64_t index_in_window) {
    // Subsample k (0 <= k < N) occurs at window_start + window_duration * (k + 1) / N.
    // Using exact __int128 reduction avoids overflow and guarantees boundary subsamples
    // fall into exactly one half-open interval (t_prev, t_curr].
    const uint64_t n = inst.total_subsamples == 0 ? 1 : inst.total_subsamples;
    __int128 num = static_cast<__int128>(inst.window_duration.num) *
                   static_cast<__int128>(index_in_window + 1);
    __int128 den = static_cast<__int128>(inst.window_duration.den) *
                   static_cast<__int128>(n);
    __int128 a = num < 0 ? -num : num;
    __int128 b = den;
    while (b != 0) {
        __int128 t = a % b;
        a = b;
        b = t;
    }
    if (a == 0) a = 1;
    RationalTime offset(static_cast<int64_t>(num / a), static_cast<int64_t>(den / a));
    return inst.window_start + offset;
}

SimErrorCode CrossStepAcquisitionManager::RegisterDevice(const AcquisitionDeviceConfig& cfg,
                                                         RunBatchId run_batch,
                                                         RationalTime origin) {
    if (cfg.device_id.empty() || cfg.rate_p <= 0 || cfg.rate_q <= 0 ||
        cfg.subsamples_per_window == 0) {
        return SimErrorCode::kInvalidFrequency;
    }
    const RationalTime period = RationalTime::FromRateHz(cfg.rate_p, cfg.rate_q);
    if (cfg.phase < RationalTime(0, 1) || cfg.phase >= period) {
        return SimErrorCode::kInvalidFrequency;
    }
    const RationalTime active_dur = cfg.active_window_duration.value_or(period);
    if (active_dur <= RationalTime(0, 1) || active_dur > period) {
        return SimErrorCode::kInvalidArgument;
    }

    DeviceSlot slot;
    slot.config = cfg;
    slot.origin = origin;
    slot.period = period;
    slot.active_duration = active_dur;
    slot.global_subsample_counter = 0;
    slot.current = MakeWindowInstance(slot, run_batch, 1, 0);
    devices_[cfg.device_id] = std::move(slot);
    return SimErrorCode::kOk;
}

bool CrossStepAcquisitionManager::UnregisterDevice(const std::string& device_id) {
    return devices_.erase(device_id) > 0;
}

std::vector<AcquisitionInstance> CrossStepAcquisitionManager::AdvanceDevice(
    const std::string& device_id,
    RationalTime interval_start,
    RationalTime interval_end,
    uint64_t source_state_version) {
    std::vector<AcquisitionInstance> completed;
    if (interval_end <= interval_start) {
        return completed;
    }
    auto it = devices_.find(device_id);
    if (it == devices_.end()) {
        return completed;
    }
    DeviceSlot& slot = it->second;

    // Process one or more acquisition windows overlapping (interval_start, interval_end].
    while (true) {
        AcquisitionInstance& inst = slot.current;
        if (inst.window_start >= interval_end) {
            break;
        }

        // Overlap of (interval_start, interval_end] with (window_start, window_end].
        const RationalTime seg_start =
            interval_start > inst.window_start ? interval_start : inst.window_start;
        const RationalTime seg_end =
            interval_end < inst.window_end ? interval_end : inst.window_end;

        if (seg_end > seg_start) {
            inst.source_state_version = source_state_version;
            inst.accumulated_time = inst.accumulated_time + (seg_end - seg_start);
            if (inst.accumulated_time > inst.window_duration) {
                inst.accumulated_time = inst.window_duration;
            }

            // Collect subsamples whose exact timestamp lies in (seg_start, seg_end],
            // tracking window-local next_subsample_index explicitly so non-contiguous or
            // overlapping intervals never produce duplicate or mis-indexed subsamples.
            while (inst.next_subsample_index < inst.total_subsamples) {
                const uint64_t idx = inst.next_subsample_index;
                const RationalTime t_sub = SubsampleTime(inst, idx);
                if (t_sub > seg_end) {
                    break;
                }
                if (t_sub > seg_start) {
                    AcquisitionSubsample sub;
                    sub.global_index = slot.global_subsample_counter++;
                    sub.index_in_window = idx;
                    sub.sample_time = t_sub;
                    sub.position_value =
                        slot.config.span_value *
                        (static_cast<double>(idx) /
                         static_cast<double>(inst.total_subsamples));
                    sub.source_state_version = source_state_version;
                    inst.collected_subsamples.push_back(sub);
                }
                ++inst.next_subsample_index;
            }

            inst.accumulated_fraction =
                inst.window_duration.ToSecondsDouble() > 0.0
                    ? std::min(1.0, inst.accumulated_time.ToSecondsDouble() /
                                        inst.window_duration.ToSecondsDouble())
                    : 1.0;
        }

        if (interval_end >= inst.window_end) {
            // Window closed: finalize and emit.
            inst.accumulated_time = inst.window_duration;
            inst.accumulated_fraction = 1.0;
            inst.state = AcquisitionState::kComplete;
            completed.push_back(inst);

            // Advance to next window (preserving exact origin, phase, and global subsample index).
            const RunBatchId batch = inst.run_batch;
            const uint64_t next_seq = inst.acq_seq + 1;
            slot.current = MakeWindowInstance(slot, batch, next_seq, slot.global_subsample_counter);
        } else {
            // Still collecting inside current window.
            inst.state = AcquisitionState::kCollecting;
            break;
        }
    }

    return completed;
}

std::vector<AcquisitionInstance> CrossStepAcquisitionManager::AdvanceInterval(
    RationalTime interval_start,
    RationalTime interval_end,
    uint64_t source_state_version) {
    std::vector<AcquisitionInstance> all_completed;
    for (const auto& kv : devices_) {
        auto device_completed =
            AdvanceDevice(kv.first, interval_start, interval_end, source_state_version);
        all_completed.insert(all_completed.end(),
                             std::make_move_iterator(device_completed.begin()),
                             std::make_move_iterator(device_completed.end()));
    }
    std::sort(all_completed.begin(), all_completed.end(),
              [](const AcquisitionInstance& a, const AcquisitionInstance& b) {
                  if (a.window_end != b.window_end) return a.window_end < b.window_end;
                  if (a.device_id != b.device_id) return a.device_id < b.device_id;
                  return a.acq_seq < b.acq_seq;
              });
    return all_completed;
}

std::optional<AcquisitionInstance> CrossStepAcquisitionManager::GetActiveInstance(
    const std::string& device_id) const {
    auto it = devices_.find(device_id);
    if (it == devices_.end()) {
        return std::nullopt;
    }
    return it->second.current;
}

uint64_t CrossStepAcquisitionManager::FirstCompleteSeqAfter(
    const std::string& device_id,
    RationalTime subscribe_time) const {
    auto it = devices_.find(device_id);
    if (it == devices_.end()) {
        return 0;
    }
    const DeviceSlot& slot = it->second;
    const RationalTime first_start = slot.origin + slot.config.phase;
    if (subscribe_time <= first_start) {
        return 1;
    }
    // Find smallest k >= 0 such that first_start + k * period >= subscribe_time.
    // acq_seq = k + 1.
    const RationalTime delta = subscribe_time - first_start;
    // k = ceil(delta / period) = ceil((delta.num * period.den) / (delta.den * period.num))
    __int128 num = static_cast<__int128>(delta.num) * static_cast<__int128>(slot.period.den);
    __int128 den = static_cast<__int128>(delta.den) * static_cast<__int128>(slot.period.num);
    __int128 k = (num + den - 1) / den;
    return static_cast<uint64_t>(k) + 1;
}

std::vector<AcquisitionInstance> CrossStepAcquisitionManager::DiscardAll(
    const std::string& reason) {
    std::vector<AcquisitionInstance> discarded;
    for (auto& kv : devices_) {
        DeviceSlot& slot = kv.second;
        if (slot.current.state == AcquisitionState::kCollecting &&
            (!slot.current.collected_subsamples.empty() ||
             slot.current.accumulated_time > RationalTime(0, 1))) {
            slot.current.state = AcquisitionState::kDiscarded;
            slot.current.discard_reason = reason;
            discarded.push_back(slot.current);
        }
        // Reset instance buffer so stale fragments never carry over.
        slot.current.collected_subsamples.clear();
        slot.current.next_subsample_index = 0;
        slot.current.accumulated_time = RationalTime(0, 1);
        slot.current.accumulated_fraction = 0.0;
        slot.current.state = AcquisitionState::kDiscarded;
        slot.current.discard_reason = reason;
    }
    return discarded;
}

void CrossStepAcquisitionManager::ResetForNewBatch(RunBatchId new_batch, RationalTime origin) {
    for (auto& kv : devices_) {
        DeviceSlot& slot = kv.second;
        slot.origin = origin;
        slot.global_subsample_counter = 0;
        slot.current = MakeWindowInstance(slot, new_batch, 1, 0);
    }
}

std::vector<std::string> CrossStepAcquisitionManager::DeviceIds() const {
    std::vector<std::string> ids;
    ids.reserve(devices_.size());
    for (const auto& kv : devices_) {
        ids.push_back(kv.first);
    }
    return ids;
}

nlohmann::json CrossStepAcquisitionManager::SerializeToJson() const {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& kv : devices_) {
        const DeviceSlot& slot = kv.second;
        const AcquisitionInstance& inst = slot.current;

        nlohmann::json subs = nlohmann::json::array();
        for (const auto& s : inst.collected_subsamples) {
            subs.push_back({
                {"global_index", s.global_index},
                {"index_in_window", s.index_in_window},
                {"sample_time_num", s.sample_time.num},
                {"sample_time_den", s.sample_time.den},
                {"position_value", s.position_value},
                {"source_state_version", s.source_state_version},
            });
        }

        nlohmann::json item = {
            {"device_id", slot.config.device_id},
            {"kind", static_cast<uint8_t>(slot.config.kind)},
            {"rate_p", slot.config.rate_p},
            {"rate_q", slot.config.rate_q},
            {"phase_num", slot.config.phase.num},
            {"phase_den", slot.config.phase.den},
            {"subsamples_per_window", slot.config.subsamples_per_window},
            {"span_value", slot.config.span_value},
            {"origin_num", slot.origin.num},
            {"origin_den", slot.origin.den},
            {"active_dur_num", slot.active_duration.num},
            {"active_dur_den", slot.active_duration.den},
            {"global_subsample_counter", slot.global_subsample_counter},
            {"instance", {
                {"run_batch", inst.run_batch},
                {"acq_seq", inst.acq_seq},
                {"window_start_num", inst.window_start.num},
                {"window_start_den", inst.window_start.den},
                {"window_end_num", inst.window_end.num},
                {"window_end_den", inst.window_end.den},
                {"window_dur_num", inst.window_duration.num},
                {"window_dur_den", inst.window_duration.den},
                {"accum_time_num", inst.accumulated_time.num},
                {"accum_time_den", inst.accumulated_time.den},
                {"accum_fraction", inst.accumulated_fraction},
                {"total_subsamples", inst.total_subsamples},
                {"next_subsample_index", inst.next_subsample_index},
                {"source_state_version", inst.source_state_version},
                {"state", static_cast<uint8_t>(inst.state)},
                {"discard_reason", inst.discard_reason},
                {"collected_subsamples", std::move(subs)},
            }},
        };
        arr.push_back(std::move(item));
    }
    return arr;
}

bool CrossStepAcquisitionManager::DeserializeFromJson(const nlohmann::json& j,
                                                      RunBatchId new_batch) {
    if (!j.is_array()) {
        return false;
    }
    std::map<std::string, DeviceSlot> restored;
    for (const auto& item : j) {
        if (!item.is_object() || !item.contains("device_id") || !item.contains("instance")) {
            return false;
        }
        DeviceSlot slot;
        slot.config.device_id = item.at("device_id").get<std::string>();
        slot.config.kind = static_cast<AcquisitionKind>(item.at("kind").get<uint8_t>());
        slot.config.rate_p = item.at("rate_p").get<int64_t>();
        slot.config.rate_q = item.at("rate_q").get<int64_t>();
        slot.config.phase = RationalTime(item.at("phase_num").get<int64_t>(),
                                         item.at("phase_den").get<int64_t>());
        slot.config.subsamples_per_window = item.at("subsamples_per_window").get<uint64_t>();
        slot.config.span_value = item.at("span_value").get<double>();
        slot.origin = RationalTime(item.at("origin_num").get<int64_t>(),
                                   item.at("origin_den").get<int64_t>());
        slot.period = RationalTime::FromRateHz(slot.config.rate_p, slot.config.rate_q);
        slot.active_duration = RationalTime(item.at("active_dur_num").get<int64_t>(),
                                            item.at("active_dur_den").get<int64_t>());
        if (slot.active_duration != slot.period) {
            slot.config.active_window_duration = slot.active_duration;
        }
        slot.global_subsample_counter = item.at("global_subsample_counter").get<uint64_t>();

        const auto& ji = item.at("instance");
        AcquisitionInstance& inst = slot.current;
        inst.run_batch = new_batch;
        inst.device_id = slot.config.device_id;
        inst.kind = slot.config.kind;
        inst.acq_seq = ji.at("acq_seq").get<uint64_t>();
        inst.window_start = RationalTime(ji.at("window_start_num").get<int64_t>(),
                                         ji.at("window_start_den").get<int64_t>());
        inst.window_end = RationalTime(ji.at("window_end_num").get<int64_t>(),
                                       ji.at("window_end_den").get<int64_t>());
        inst.window_duration = RationalTime(ji.at("window_dur_num").get<int64_t>(),
                                            ji.at("window_dur_den").get<int64_t>());
        inst.accumulated_time = RationalTime(ji.at("accum_time_num").get<int64_t>(),
                                             ji.at("accum_time_den").get<int64_t>());
        inst.accumulated_fraction = ji.at("accum_fraction").get<double>();
        inst.total_subsamples = ji.at("total_subsamples").get<uint64_t>();
        inst.next_subsample_index = ji.at("next_subsample_index").get<uint64_t>();
        inst.source_state_version = ji.at("source_state_version").get<uint64_t>();
        inst.state = static_cast<AcquisitionState>(ji.at("state").get<uint8_t>());
        inst.discard_reason = ji.at("discard_reason").get<std::string>();

        inst.collected_subsamples.clear();
        uint64_t max_window_idx_plus1 = 0;
        for (const auto& js : ji.at("collected_subsamples")) {
            AcquisitionSubsample sub;
            sub.global_index = js.at("global_index").get<uint64_t>();
            sub.index_in_window = js.at("index_in_window").get<uint64_t>();
            sub.sample_time = RationalTime(js.at("sample_time_num").get<int64_t>(),
                                           js.at("sample_time_den").get<int64_t>());
            sub.position_value = js.at("position_value").get<double>();
            sub.source_state_version = js.at("source_state_version").get<uint64_t>();
            if (sub.index_in_window + 1 > max_window_idx_plus1) {
                max_window_idx_plus1 = sub.index_in_window + 1;
            }
            inst.collected_subsamples.push_back(sub);
        }
        if (inst.next_subsample_index > inst.total_subsamples) {
            inst.next_subsample_index = max_window_idx_plus1;
        } else if (inst.next_subsample_index < max_window_idx_plus1) {
            inst.next_subsample_index = max_window_idx_plus1;
        }

        restored[slot.config.device_id] = std::move(slot);
    }
    devices_ = std::move(restored);
    return true;
}

}  // namespace gs
