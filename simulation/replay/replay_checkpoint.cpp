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

namespace {

nlohmann::json BuildCheckpointPayloadJson(const CheckpointData& cp) {
    nlohmann::json tasks_json = nlohmann::json::array();
    for (const auto& t : cp.periodic_tasks) {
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
            {"next_fire_num", t.next_fire_time.num},
            {"next_fire_den", t.next_fire_time.den},
        });
    }

    nlohmann::json oneshots_json = nlohmann::json::array();
    for (const auto& os : cp.pending_oneshot_events) {
        oneshots_json.push_back({
            {"handle_id", os.handle_id},
            {"generation", os.generation},
            {"logical_time_num", os.logical_time.num},
            {"logical_time_den", os.logical_time.den},
            {"stage", static_cast<uint8_t>(os.stage)},
            {"stable_task_id", os.stable_task_id},
            {"intra_task_seq", os.intra_task_seq},
            {"label", os.label},
            {"callback_key", os.callback_key.empty() ? os.label : os.callback_key},
        });
    }

    return nlohmann::json{
        {"schema_version", cp.schema_version},
        {"run_batch", cp.run_batch},
        {"logical_time_num", cp.logical_time.num},
        {"logical_time_den", cp.logical_time.den},
        {"logical_origin_num", cp.logical_origin.num},
        {"logical_origin_den", cp.logical_origin.den},
        {"step_index", cp.step_index},
        {"auto_interval_index", cp.auto_interval_index},
        {"config_hash", cp.config_hash},
        {"config_version", cp.config_version},
        {"scenario_seed", cp.scenario_seed},
        {"rng_stream_seeds", cp.rng_stream_seeds},
        {"periodic_tasks", std::move(tasks_json)},
        {"pending_oneshot_events", std::move(oneshots_json)},
        {"cross_step_acquisitions", cp.cross_step_acquisitions},
        {"stream_next_seqs", cp.stream_next_seqs},
        {"world_state_blob", cp.world_state_blob},
        {"recoverable", cp.recoverable},
        {"non_recoverable_reason", cp.non_recoverable_reason},
    };
}

nlohmann::json ReplayInputToJson(const ReplayInputEvent& in) {
    return {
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
    };
}

ReplayInputEvent ReplayInputFromJson(const nlohmann::json& ji) {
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
    return ev;
}

nlohmann::json ReplayFramePayloadToJson(const ReplayStepFrame& f) {
    nlohmann::json poses = nlohmann::json::array();
    for (const auto& p : f.actor_poses) {
        poses.push_back({
            {"id", p.entity.id},
            {"gen", p.entity.generation},
            {"name", p.name},
            {"pos", {p.pose.translation.x, p.pose.translation.y, p.pose.translation.z}},
            {"rot", {p.pose.rotation.x, p.pose.rotation.y, p.pose.rotation.z, p.pose.rotation.w}},
            {"vel", {p.velocity.x, p.velocity.y, p.velocity.z}},
            {"speed", p.speed_mps},
        });
    }
    nlohmann::json cmds = nlohmann::json::array();
    for (const auto& c : f.step_commands) {
        cmds.push_back(ReplayInputToJson(c));
    }
    return {
        {"step_index", f.step_index},
        {"sim_time_num", f.sim_time.num},
        {"sim_time_den", f.sim_time.den},
        {"actor_poses", std::move(poses)},
        {"signal_phases", f.signal_phases},
        {"step_commands", std::move(cmds)},
    };
}

ReplayStepFrame ReplayFrameFromJson(const nlohmann::json& jf) {
    ReplayStepFrame f;
    f.step_index = jf.value("step_index", uint64_t{0});
    f.sim_time = RationalTime(jf.at("sim_time_num").get<int64_t>(),
                              jf.at("sim_time_den").get<int64_t>());
    f.state_digest = jf.value("state_digest", uint64_t{0});
    if (jf.contains("actor_poses") && jf["actor_poses"].is_array()) {
        for (const auto& jp : jf["actor_poses"]) {
            ReplayActorPose ap;
            ap.entity = EntityId{jp.value("id", uint32_t{0}), jp.value("gen", uint32_t{0})};
            ap.name = jp.value("name", std::string());
            if (jp.contains("pos") && jp["pos"].size() == 3) {
                ap.pose.translation = {jp["pos"][0].get<float>(), jp["pos"][1].get<float>(),
                                       jp["pos"][2].get<float>()};
            }
            if (jp.contains("rot") && jp["rot"].size() == 4) {
                ap.pose.rotation = Quatf{jp["rot"][0].get<float>(), jp["rot"][1].get<float>(),
                                         jp["rot"][2].get<float>(), jp["rot"][3].get<float>()};
            }
            if (jp.contains("vel") && jp["vel"].size() == 3) {
                ap.velocity = {jp["vel"][0].get<float>(), jp["vel"][1].get<float>(),
                               jp["vel"][2].get<float>()};
            }
            ap.speed_mps = jp.value("speed", 0.0);
            f.actor_poses.push_back(std::move(ap));
        }
    }
    if (jf.contains("signal_phases") && jf["signal_phases"].is_object()) {
        f.signal_phases = jf["signal_phases"].get<std::map<std::string, uint8_t>>();
    }
    if (jf.contains("step_commands") && jf["step_commands"].is_array()) {
        for (const auto& jc : jf["step_commands"]) {
            f.step_commands.push_back(ReplayInputFromJson(jc));
        }
    }
    if (f.state_digest == 0) {
        f.state_digest = f.ComputeDigest();
    }
    return f;
}

}  // namespace

uint64_t CheckpointData::ComputeStateDigest() const {
    const std::string canonical = BuildCheckpointPayloadJson(*this).dump();
    return Fnv1a64(reinterpret_cast<const uint8_t*>(canonical.data()), canonical.size());
}

nlohmann::json CheckpointData::ToJsonObject() const {
    nlohmann::json j = BuildCheckpointPayloadJson(*this);
    const std::string canonical = j.dump();
    const uint64_t digest = Fnv1a64(reinterpret_cast<const uint8_t*>(canonical.data()), canonical.size());
    j["state_digest"] = digest;
    return j;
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
            t.next_fire_time = RationalTime(jt.value("next_fire_num", int64_t{0}),
                                            std::max<int64_t>(1, jt.value("next_fire_den", int64_t{1})));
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
                os.callback_key = jo.value("callback_key", os.label);
                cp.pending_oneshot_events.push_back(std::move(os));
            }
        }
        const uint64_t computed_digest = cp.ComputeStateDigest();
        if (j.contains("state_digest") && j["state_digest"].is_number_unsigned()) {
            const uint64_t stored_digest = j["state_digest"].get<uint64_t>();
            if (stored_digest != 0 && stored_digest != computed_digest) {
                if (error_out) *error_out = "CheckpointData state_digest mismatch";
                return std::nullopt;
            }
            cp.state_digest = stored_digest;
        } else {
            cp.state_digest = computed_digest;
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

uint64_t ReplayStepFrame::ComputeDigest() const {
    const std::string canonical = ReplayFramePayloadToJson(*this).dump();
    return Fnv1a64(reinterpret_cast<const uint8_t*>(canonical.data()), canonical.size());
}

void ReplayLog::SetMaxFrames(size_t max_frames) {
    max_frames_ = max_frames;
    if (max_frames_ > 0) {
        while (frames.size() > max_frames_) {
            frames.pop_front();
            ++dropped_frames_;
        }
    }
}

void ReplayLog::SetMaxRecords(size_t max_records) {
    max_records_ = max_records;
    if (max_records_ > 0) {
        if (records.size() > max_records_) {
            const size_t drop = records.size() - max_records_;
            records.erase(records.begin(), records.begin() + static_cast<std::ptrdiff_t>(drop));
        }
        if (inputs.size() > max_records_) {
            const size_t drop = inputs.size() - max_records_;
            inputs.erase(inputs.begin(), inputs.begin() + static_cast<std::ptrdiff_t>(drop));
        }
    }
}

void ReplayLog::RecordInput(ReplayInputEvent ev) {
    if (max_records_ > 0 && inputs.size() >= max_records_) {
        inputs.erase(inputs.begin());
    }
    inputs.push_back(std::move(ev));
}

void ReplayLog::RecordEvent(ReplayRecord rec) {
    if (max_records_ > 0 && records.size() >= max_records_) {
        records.erase(records.begin());
    }
    records.push_back(std::move(rec));
}

void ReplayLog::RecordStepFrame(ReplayStepFrame frame) {
    std::sort(frame.actor_poses.begin(), frame.actor_poses.end(),
              [](const ReplayActorPose& a, const ReplayActorPose& b) {
                  if (a.entity != b.entity) return a.entity < b.entity;
                  return a.name < b.name;
              });
    if (frame.state_digest == 0) {
        frame.state_digest = frame.ComputeDigest();
    }
    if (max_frames_ > 0 && frames.size() >= max_frames_) {
        frames.pop_front();
        ++dropped_frames_;
    }
    frames.push_back(std::move(frame));
    ++total_recorded_frames_;
}

void ReplayLog::Clear() {
    inputs.clear();
    records.clear();
    frames.clear();
    dropped_frames_ = 0;
    total_recorded_frames_ = 0;
}

std::optional<ReplayStepFrame> ReplayLog::ReplayFrameAt(RationalTime t) const {
    if (frames.empty()) return std::nullopt;
    auto it = std::lower_bound(
        frames.begin(), frames.end(), t,
        [](const ReplayStepFrame& f, const RationalTime& target) { return f.sim_time < target; });
    if (it != frames.end() && it->sim_time == t) {
        return *it;
    }
    // Linear fallback in case frames were appended out of strict order.
    for (const auto& f : frames) {
        if (f.sim_time == t) return f;
    }
    return std::nullopt;
}

std::optional<ReplayStepFrame> ReplayLog::ReplayFrameAtOrBefore(RationalTime t) const {
    if (frames.empty()) return std::nullopt;
    auto it = std::upper_bound(
        frames.begin(), frames.end(), t,
        [](const RationalTime& target, const ReplayStepFrame& f) { return target < f.sim_time; });
    if (it == frames.begin()) {
        return std::nullopt;
    }
    --it;
    return *it;
}

nlohmann::json ReplayLog::ToJsonObject() const {
    nlohmann::json j_inputs = nlohmann::json::array();
    for (const auto& in : inputs) {
        j_inputs.push_back(ReplayInputToJson(in));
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

    nlohmann::json j_frames = nlohmann::json::array();
    for (const auto& f : frames) {
        nlohmann::json jf = ReplayFramePayloadToJson(f);
        jf["state_digest"] = f.state_digest;
        j_frames.push_back(std::move(jf));
    }

    return nlohmann::json{
        {"scenario_seed", scenario_seed},
        {"config_hash", config_hash},
        {"run_batch", run_batch},
        {"stepping_mode", static_cast<uint8_t>(stepping_mode)},
        {"max_frames", max_frames_},
        {"max_records", max_records_},
        {"dropped_frames", dropped_frames_},
        {"total_recorded_frames", total_recorded_frames_},
        {"inputs", std::move(j_inputs)},
        {"records", std::move(j_records)},
        {"frames", std::move(j_frames)},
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
        log.max_frames_ = j.value("max_frames", size_t{0});
        log.max_records_ = j.value("max_records", size_t{0});
        log.dropped_frames_ = j.value("dropped_frames", uint64_t{0});
        log.total_recorded_frames_ = j.value("total_recorded_frames", uint64_t{0});

        for (const auto& ji : j.at("inputs")) {
            log.inputs.push_back(ReplayInputFromJson(ji));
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
        if (j.contains("frames") && j["frames"].is_array()) {
            for (const auto& jf : j["frames"]) {
                log.frames.push_back(ReplayFrameFromJson(jf));
            }
            if (log.total_recorded_frames_ < log.frames.size()) {
                log.total_recorded_frames_ = log.frames.size();
            }
        }
        return log;
    } catch (const std::exception& e) {
        if (error_out) *error_out = e.what();
        return std::nullopt;
    }
}

ReplayDiffResult ReplayLog::VerifyAgainst(const ReplayLog& other,
                                          double continuous_tolerance) const {
    ReplayDiffResult res = Diff(*this, other, continuous_tolerance);

    auto record_div = [&](ReplayDivergence div) {
        res.identical = false;
        if (!res.first_divergence.has_value()) {
            res.first_divergence = div;
        }
        res.divergences.push_back(std::move(div));
    };

    const size_t min_frames = std::min(frames.size(), other.frames.size());
    res.records_compared += min_frames;

    for (size_t i = 0; i < min_frames; ++i) {
        const ReplayStepFrame& e = frames[i];
        const ReplayStepFrame& a = other.frames[i];

        if (e.sim_time != a.sim_time) {
            record_div({i, e.sim_time, "frame", "sim_time",
                        e.sim_time.ToString(), a.sim_time.ToString(),
                        "frame timestamp mismatch"});
            continue;
        }
        if (continuous_tolerance == 0.0 && e.state_digest != a.state_digest) {
            record_div({i, e.sim_time, "frame", "state_digest",
                        std::to_string(e.state_digest), std::to_string(a.state_digest),
                        "exact state_digest mismatch"});
        }
        if (e.signal_phases != a.signal_phases) {
            record_div({i, e.sim_time, "signals", "signal_phases",
                        std::to_string(e.signal_phases.size()),
                        std::to_string(a.signal_phases.size()),
                        "traffic signal phase map mismatch"});
        }
        if (e.step_commands.size() != a.step_commands.size()) {
            record_div({i, e.sim_time, "commands", "step_commands.size",
                        std::to_string(e.step_commands.size()),
                        std::to_string(a.step_commands.size()),
                        "step command count mismatch"});
        } else {
            for (size_t ci = 0; ci < e.step_commands.size(); ++ci) {
                const auto& ec = e.step_commands[ci];
                const auto& ac = a.step_commands[ci];
                if (ec.source != ac.source || ec.seq != ac.seq ||
                    ec.event_type != ac.event_type || ec.payload != ac.payload) {
                    record_div({i, e.sim_time, ec.source, "step_command",
                                ec.event_type + ":" + ec.payload,
                                ac.event_type + ":" + ac.payload,
                                "step command mismatch"});
                }
            }
        }
        if (e.actor_poses.size() != a.actor_poses.size()) {
            record_div({i, e.sim_time, "actors", "actor_poses.size",
                        std::to_string(e.actor_poses.size()),
                        std::to_string(a.actor_poses.size()),
                        "actor count mismatch in replay frame"});
            continue;
        }
        for (size_t pi = 0; pi < e.actor_poses.size(); ++pi) {
            const auto& ep = e.actor_poses[pi];
            const auto& ap = a.actor_poses[pi];
            const std::string actor_label = ep.name.empty()
                                                ? ("entity_" + std::to_string(ep.entity.id))
                                                : ep.name;
            if (ep.entity != ap.entity) {
                record_div({i, e.sim_time, actor_label, "entity_id",
                            std::to_string(ep.entity.id), std::to_string(ap.entity.id),
                            "actor entity id mismatch"});
                continue;
            }
            auto check_val = [&](const char* field_name, double ev, double av) {
                if (std::isnan(ev) != std::isnan(av) ||
                    std::abs(ev - av) > continuous_tolerance) {
                    record_div({i, e.sim_time, actor_label, field_name,
                                FormatDouble(ev), FormatDouble(av),
                                "actor continuous state exceeded tolerance"});
                }
            };
            check_val("pos.x", ep.pose.translation.x, ap.pose.translation.x);
            check_val("pos.y", ep.pose.translation.y, ap.pose.translation.y);
            check_val("pos.z", ep.pose.translation.z, ap.pose.translation.z);
            check_val("rot.x", ep.pose.rotation.x, ap.pose.rotation.x);
            check_val("rot.y", ep.pose.rotation.y, ap.pose.rotation.y);
            check_val("rot.z", ep.pose.rotation.z, ap.pose.rotation.z);
            check_val("rot.w", ep.pose.rotation.w, ap.pose.rotation.w);
            check_val("vel.x", ep.velocity.x, ap.velocity.x);
            check_val("vel.y", ep.velocity.y, ap.velocity.y);
            check_val("vel.z", ep.velocity.z, ap.velocity.z);
            check_val("speed_mps", ep.speed_mps, ap.speed_mps);
        }
    }

    if (frames.size() != other.frames.size()) {
        const RationalTime t = (frames.size() > min_frames)
                                   ? frames[min_frames].sim_time
                                   : other.frames[min_frames].sim_time;
        record_div({min_frames, t, "frame", "frame_count",
                    std::to_string(frames.size()), std::to_string(other.frames.size()),
                    "replay frame count mismatch"});
    }

    return res;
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
