#include "simulation/replay/replay_checkpoint.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>

namespace gs {

namespace {

constexpr uint8_t kBinaryMagic[4] = {'G', 'S', 'C', 'P'};
constexpr uint32_t kBinaryFormatVersion = 1;

uint64_t Fnv1a64(const uint8_t* data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

void AppendLe32(std::vector<uint8_t>& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }
}

void AppendLe64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }
}

uint32_t ReadLe32(const uint8_t* p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        v |= static_cast<uint32_t>(p[i]) << (i * 8);
    }
    return v;
}

uint64_t ReadLe64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (i * 8);
    }
    return v;
}

std::string FormatDouble(double v) {
    std::ostringstream oss;
    oss.precision(12);
    oss << v;
    return oss.str();
}

}  // namespace

nlohmann::json CheckpointData::ToJsonObject() const {
    nlohmann::json tasks_json = nlohmann::json::array();
    for (const auto& t : periodic_tasks) {
        tasks_json.push_back({
            {"handle_id", t.handle_id},
            {"generation", t.generation},
            {"stable_task_id", t.stable_task_id},
            {"rate_p", t.rate_p},
            {"rate_q", t.rate_q},
            {"phase_num", t.phase.num},
            {"phase_den", t.phase.den},
            {"stage", static_cast<uint8_t>(t.stage)},
            {"category", static_cast<uint8_t>(t.category)},
            {"next_seq", t.next_seq},
            {"occurrence_count", t.occurrence_count},
            {"active", t.active},
            {"label", t.label},
        });
    }

    nlohmann::json oneshots_json = nlohmann::json::array();
    for (const auto& os : pending_oneshot_events) {
        oneshots_json.push_back({
            {"handle_id", os.handle_id},
            {"generation", os.generation},
            {"logical_time_num", os.logical_time.num},
            {"logical_time_den", os.logical_time.den},
            {"stage", static_cast<uint8_t>(os.stage)},
            {"stable_task_id", os.stable_task_id},
            {"intra_task_seq", os.intra_task_seq},
            {"label", os.label},
        });
    }

    return nlohmann::json{
        {"schema_version", schema_version},
        {"run_batch", run_batch},
        {"logical_time_num", logical_time.num},
        {"logical_time_den", logical_time.den},
        {"logical_origin_num", logical_origin.num},
        {"logical_origin_den", logical_origin.den},
        {"step_index", step_index},
        {"auto_interval_index", auto_interval_index},
        {"config_hash", config_hash},
        {"config_version", config_version},
        {"scenario_seed", scenario_seed},
        {"rng_stream_seeds", rng_stream_seeds},
        {"periodic_tasks", std::move(tasks_json)},
        {"pending_oneshot_events", std::move(oneshots_json)},
        {"cross_step_acquisitions", cross_step_acquisitions},
        {"stream_next_seqs", stream_next_seqs},
        {"world_state_blob", world_state_blob},
        {"recoverable", recoverable},
        {"non_recoverable_reason", non_recoverable_reason},
    };
}

std::string CheckpointData::ToJson() const {
    return ToJsonObject().dump(2);
}

std::optional<CheckpointData> CheckpointData::FromJsonObject(const nlohmann::json& j,
                                                             std::string* error_out) {
    try {
        if (!j.is_object()) {
            if (error_out) *error_out = "Checkpoint JSON root must be an object";
            return std::nullopt;
        }
        CheckpointData cp;
        cp.schema_version = j.at("schema_version").get<uint32_t>();
        if (cp.schema_version != 1) {
            if (error_out) *error_out = "Unsupported checkpoint schema_version";
            return std::nullopt;
        }
        cp.run_batch = j.at("run_batch").get<RunBatchId>();
        cp.logical_time = RationalTime(j.at("logical_time_num").get<int64_t>(),
                                       j.at("logical_time_den").get<int64_t>());
        cp.logical_origin = RationalTime(j.at("logical_origin_num").get<int64_t>(),
                                         j.at("logical_origin_den").get<int64_t>());
        cp.step_index = j.at("step_index").get<uint64_t>();
        cp.auto_interval_index = j.value("auto_interval_index", uint64_t{0});
        cp.config_hash = j.at("config_hash").get<std::string>();
        cp.config_version = j.at("config_version").get<uint32_t>();
        cp.scenario_seed = j.at("scenario_seed").get<uint64_t>();
        cp.rng_stream_seeds = j.at("rng_stream_seeds").get<std::map<std::string, uint64_t>>();
        cp.cross_step_acquisitions = j.at("cross_step_acquisitions");
        cp.stream_next_seqs = j.at("stream_next_seqs").get<std::map<std::string, uint64_t>>();
        cp.world_state_blob = j.at("world_state_blob").get<std::string>();
        cp.recoverable = j.value("recoverable", true);
        cp.non_recoverable_reason = j.value("non_recoverable_reason", std::string());

        cp.periodic_tasks.clear();
        for (const auto& jt : j.at("periodic_tasks")) {
            PeriodicTaskSnapshot t;
            t.handle_id = jt.at("handle_id").get<uint64_t>();
            t.generation = jt.at("generation").get<uint64_t>();
            t.stable_task_id = jt.at("stable_task_id").get<uint64_t>();
            t.rate_p = jt.at("rate_p").get<int64_t>();
            t.rate_q = jt.at("rate_q").get<int64_t>();
            t.phase = RationalTime(jt.at("phase_num").get<int64_t>(),
                                   jt.at("phase_den").get<int64_t>());
            t.stage = static_cast<ExecutionPhase>(jt.at("stage").get<uint8_t>());
            t.category = static_cast<PeriodicTaskCategory>(jt.at("category").get<uint8_t>());
            t.next_seq = jt.at("next_seq").get<uint64_t>();
            t.occurrence_count = jt.at("occurrence_count").get<uint64_t>();
            t.active = jt.at("active").get<bool>();
            t.label = jt.value("label", std::string());
            cp.periodic_tasks.push_back(std::move(t));
        }

        cp.pending_oneshot_events.clear();
        if (j.contains("pending_oneshot_events") && j.at("pending_oneshot_events").is_array()) {
            for (const auto& jo : j.at("pending_oneshot_events")) {
                OneShotEventSnapshot os;
                os.handle_id = jo.value("handle_id", uint64_t{0});
                os.generation = jo.value("generation", uint64_t{0});
                os.logical_time = RationalTime(jo.at("logical_time_num").get<int64_t>(),
                                               jo.at("logical_time_den").get<int64_t>());
                os.stage = static_cast<ExecutionPhase>(jo.at("stage").get<uint8_t>());
                os.stable_task_id = jo.at("stable_task_id").get<uint64_t>();
                os.intra_task_seq = jo.value("intra_task_seq", uint64_t{0});
                os.label = jo.value("label", std::string());
                cp.pending_oneshot_events.push_back(std::move(os));
            }
        }
        return cp;
    } catch (const std::exception& e) {
        if (error_out) *error_out = e.what();
        return std::nullopt;
    }
}

std::optional<CheckpointData> CheckpointData::FromJson(const std::string& json_str,
                                                       std::string* error_out) {
    try {
        nlohmann::json j = nlohmann::json::parse(json_str);
        return FromJsonObject(j, error_out);
    } catch (const std::exception& e) {
        if (error_out) *error_out = e.what();
        return std::nullopt;
    }
}

std::vector<uint8_t> CheckpointData::ToBinary() const {
    const std::string payload = ToJsonObject().dump();
    std::vector<uint8_t> out;
    out.reserve(4 + 4 + 8 + payload.size() + 8);
    out.insert(out.end(), std::begin(kBinaryMagic), std::end(kBinaryMagic));
    AppendLe32(out, kBinaryFormatVersion);
    AppendLe64(out, static_cast<uint64_t>(payload.size()));
    out.insert(out.end(), payload.begin(), payload.end());
    const uint64_t checksum =
        Fnv1a64(reinterpret_cast<const uint8_t*>(payload.data()), payload.size());
    AppendLe64(out, checksum);
    return out;
}

std::optional<CheckpointData> CheckpointData::FromBinary(const std::vector<uint8_t>& bytes,
                                                         std::string* error_out) {
    if (bytes.size() < 24) {
        if (error_out) *error_out = "Checkpoint binary truncated";
        return std::nullopt;
    }
    if (std::memcmp(bytes.data(), kBinaryMagic, 4) != 0) {
        if (error_out) *error_out = "Invalid checkpoint binary magic";
        return std::nullopt;
    }
    const uint32_t ver = ReadLe32(bytes.data() + 4);
    if (ver != kBinaryFormatVersion) {
        if (error_out) *error_out = "Unsupported checkpoint binary format version";
        return std::nullopt;
    }
    const uint64_t payload_len = ReadLe64(bytes.data() + 8);
    if (bytes.size() != 16 + payload_len + 8) {
        if (error_out) *error_out = "Checkpoint binary payload length mismatch";
        return std::nullopt;
    }
    const uint8_t* payload_ptr = bytes.data() + 16;
    const uint64_t expected_checksum = ReadLe64(payload_ptr + payload_len);
    const uint64_t actual_checksum = Fnv1a64(payload_ptr, static_cast<size_t>(payload_len));
    if (expected_checksum != actual_checksum) {
        if (error_out) *error_out = "Checkpoint binary checksum mismatch";
        return std::nullopt;
    }
    std::string json_str(reinterpret_cast<const char*>(payload_ptr),
                         static_cast<size_t>(payload_len));
    return FromJson(json_str, error_out);
}

bool CheckpointData::SaveToFile(const std::string& path,
                                bool binary,
                                std::string* error_out) const {
    std::ofstream ofs(path, binary ? (std::ios::binary | std::ios::trunc) : std::ios::trunc);
    if (!ofs.is_open()) {
        if (error_out) *error_out = "Failed to open checkpoint file for writing: " + path;
        return false;
    }
    if (binary) {
        auto bytes = ToBinary();
        ofs.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    } else {
        ofs << ToJson();
    }
    if (!ofs.good()) {
        if (error_out) *error_out = "Failed writing checkpoint file: " + path;
        return false;
    }
    return true;
}

std::optional<CheckpointData> CheckpointData::LoadFromFile(const std::string& path,
                                                           bool binary,
                                                           std::string* error_out) {
    std::ifstream ifs(path, binary ? std::ios::binary : std::ios::in);
    if (!ifs.is_open()) {
        if (error_out) *error_out = "Failed to open checkpoint file for reading: " + path;
        return std::nullopt;
    }
    if (binary) {
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(ifs)),
                                   std::istreambuf_iterator<char>());
        return FromBinary(bytes, error_out);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return FromJson(oss.str(), error_out);
}

void ReplayLog::RecordInput(ReplayInputEvent ev) {
    inputs.push_back(std::move(ev));
}

void ReplayLog::RecordEvent(ReplayRecord rec) {
    records.push_back(std::move(rec));
}

void ReplayLog::Clear() {
    inputs.clear();
    records.clear();
}

nlohmann::json ReplayLog::ToJsonObject() const {
    nlohmann::json j_inputs = nlohmann::json::array();
    for (const auto& in : inputs) {
        j_inputs.push_back({
            {"logical_time_num", in.logical_time.num},
            {"logical_time_den", in.logical_time.den},
            {"arrival_order", in.arrival_order},
            {"effective_time_num", in.effective_time.num},
            {"effective_time_den", in.effective_time.den},
            {"source", in.source},
            {"seq", in.seq},
            {"event_type", in.event_type},
            {"payload", in.payload},
            {"timed_out", in.timed_out},
        });
    }

    nlohmann::json j_records = nlohmann::json::array();
    for (const auto& rec : records) {
        j_records.push_back({
            {"event_time_num", rec.event_time.num},
            {"event_time_den", rec.event_time.den},
            {"stage", static_cast<uint8_t>(rec.stage)},
            {"actor", rec.actor},
            {"event_kind", rec.event_kind},
            {"discrete_fields", rec.discrete_fields},
            {"continuous_fields", rec.continuous_fields},
        });
    }

    return nlohmann::json{
        {"scenario_seed", scenario_seed},
        {"config_hash", config_hash},
        {"run_batch", run_batch},
        {"stepping_mode", static_cast<uint8_t>(stepping_mode)},
        {"inputs", std::move(j_inputs)},
        {"records", std::move(j_records)},
    };
}

std::string ReplayLog::ToJson() const {
    return ToJsonObject().dump(2);
}

std::optional<ReplayLog> ReplayLog::FromJson(const std::string& json_str,
                                             std::string* error_out) {
    try {
        nlohmann::json j = nlohmann::json::parse(json_str);
        ReplayLog log;
        log.scenario_seed = j.at("scenario_seed").get<uint64_t>();
        log.config_hash = j.at("config_hash").get<std::string>();
        log.run_batch = j.at("run_batch").get<RunBatchId>();
        log.stepping_mode = static_cast<SteppingMode>(j.at("stepping_mode").get<uint8_t>());

        for (const auto& ji : j.at("inputs")) {
            ReplayInputEvent ev;
            ev.logical_time = RationalTime(ji.at("logical_time_num").get<int64_t>(),
                                           ji.at("logical_time_den").get<int64_t>());
            ev.arrival_order = ji.at("arrival_order").get<uint64_t>();
            ev.effective_time = RationalTime(ji.at("effective_time_num").get<int64_t>(),
                                             ji.at("effective_time_den").get<int64_t>());
            ev.source = ji.at("source").get<std::string>();
            ev.seq = ji.at("seq").get<uint64_t>();
            ev.event_type = ji.at("event_type").get<std::string>();
            ev.payload = ji.at("payload").get<std::string>();
            ev.timed_out = ji.at("timed_out").get<bool>();
            log.inputs.push_back(std::move(ev));
        }
        for (const auto& jr : j.at("records")) {
            ReplayRecord rec;
            rec.event_time = RationalTime(jr.at("event_time_num").get<int64_t>(),
                                          jr.at("event_time_den").get<int64_t>());
            rec.stage = static_cast<ExecutionPhase>(jr.at("stage").get<uint8_t>());
            rec.actor = jr.at("actor").get<std::string>();
            rec.event_kind = jr.at("event_kind").get<std::string>();
            rec.discrete_fields =
                jr.at("discrete_fields").get<std::map<std::string, std::string>>();
            rec.continuous_fields =
                jr.at("continuous_fields").get<std::map<std::string, double>>();
            log.records.push_back(std::move(rec));
        }
        return log;
    } catch (const std::exception& e) {
        if (error_out) *error_out = e.what();
        return std::nullopt;
    }
}

ReplayDiffResult ReplayLog::Diff(const ReplayLog& expected,
                                 const ReplayLog& actual,
                                 double continuous_tolerance) {
    ReplayDiffResult res;
    const size_t min_len = std::min(expected.records.size(), actual.records.size());
    res.records_compared = min_len;

    auto record_div = [&](ReplayDivergence div) {
        res.identical = false;
        if (!res.first_divergence.has_value()) {
            res.first_divergence = div;
        }
        res.divergences.push_back(std::move(div));
    };

    for (size_t i = 0; i < min_len; ++i) {
        const ReplayRecord& e = expected.records[i];
        const ReplayRecord& a = actual.records[i];

        if (e.event_time != a.event_time) {
            record_div({i, e.event_time, e.actor, "event_time",
                        e.event_time.ToString(), a.event_time.ToString(),
                        "event timestamp mismatch"});
            continue;
        }
        if (e.stage != a.stage) {
            record_div({i, e.event_time, e.actor, "stage",
                        std::to_string(static_cast<uint8_t>(e.stage)),
                        std::to_string(static_cast<uint8_t>(a.stage)),
                        "execution stage mismatch"});
            continue;
        }
        if (e.actor != a.actor) {
            record_div({i, e.event_time, e.actor, "actor",
                        e.actor, a.actor, "actor mismatch"});
            continue;
        }
        if (e.event_kind != a.event_kind) {
            record_div({i, e.event_time, e.actor, "event_kind",
                        e.event_kind, a.event_kind, "event_kind mismatch"});
            continue;
        }

        // Exact discrete field comparison.
        for (const auto& kv : e.discrete_fields) {
            auto it = a.discrete_fields.find(kv.first);
            if (it == a.discrete_fields.end()) {
                record_div({i, e.event_time, e.actor, kv.first,
                            kv.second, "<missing>", "discrete field missing in actual"});
            } else if (it->second != kv.second) {
                record_div({i, e.event_time, e.actor, kv.first,
                            kv.second, it->second, "discrete field value mismatch"});
            }
        }
        for (const auto& kv : a.discrete_fields) {
            if (e.discrete_fields.find(kv.first) == e.discrete_fields.end()) {
                record_div({i, e.event_time, e.actor, kv.first,
                            "<missing>", kv.second, "unexpected discrete field in actual"});
            }
        }

        // Tolerance-based continuous field comparison.
        for (const auto& kv : e.continuous_fields) {
            auto it = a.continuous_fields.find(kv.first);
            if (it == a.continuous_fields.end()) {
                record_div({i, e.event_time, e.actor, kv.first,
                            FormatDouble(kv.second), "<missing>",
                            "continuous field missing in actual"});
            } else if (std::isnan(kv.second) != std::isnan(it->second) ||
                       std::abs(kv.second - it->second) > continuous_tolerance) {
                record_div({i, e.event_time, e.actor, kv.first,
                            FormatDouble(kv.second), FormatDouble(it->second),
                            "continuous field exceeded tolerance"});
            }
        }
        for (const auto& kv : a.continuous_fields) {
            if (e.continuous_fields.find(kv.first) == e.continuous_fields.end()) {
                record_div({i, e.event_time, e.actor, kv.first,
                            "<missing>", FormatDouble(kv.second),
                            "unexpected continuous field in actual"});
            }
        }
    }

    if (expected.records.size() != actual.records.size()) {
        const RationalTime t =
            (expected.records.size() > min_len)
                ? expected.records[min_len].event_time
                : actual.records[min_len].event_time;
        const std::string actor =
            (expected.records.size() > min_len)
                ? expected.records[min_len].actor
                : actual.records[min_len].actor;
        record_div({min_len, t, actor, "record_count",
                    std::to_string(expected.records.size()),
                    std::to_string(actual.records.size()),
                    "replay record count mismatch"});
    }

    return res;
}

DeterministicStreamRngManager::DeterministicStreamRngManager(uint64_t scenario_seed)
    : scenario_seed_(scenario_seed) {}

void DeterministicStreamRngManager::Reset(uint64_t scenario_seed) {
    scenario_seed_ = scenario_seed;
    next_seqs_.clear();
}

DeterministicRng DeterministicStreamRngManager::Derive(const std::string& stream_id,
                                                       uint64_t sample_seq,
                                                       uint64_t sample_index) const {
    return DeterministicRng(scenario_seed_,
                            DeterministicRng::HashString(stream_id),
                            sample_seq,
                            sample_index);
}

DeterministicRng DeterministicStreamRngManager::NextForStream(const std::string& stream_id,
                                                              uint64_t* allocated_seq_out,
                                                              uint64_t sample_index) {
    uint64_t& next_seq = next_seqs_[stream_id];
    if (next_seq == 0) {
        next_seq = 1;
    }
    const uint64_t seq = next_seq++;
    if (allocated_seq_out != nullptr) {
        *allocated_seq_out = seq;
    }
    return Derive(stream_id, seq, sample_index);
}

uint64_t DeterministicStreamRngManager::PeekNextSeq(const std::string& stream_id) const {
    auto it = next_seqs_.find(stream_id);
    return (it == next_seqs_.end() || it->second == 0) ? 1 : it->second;
}

void DeterministicStreamRngManager::RestoreNextSeqs(const std::map<std::string, uint64_t>& seqs) {
    next_seqs_ = seqs;
}

}  // namespace gs
