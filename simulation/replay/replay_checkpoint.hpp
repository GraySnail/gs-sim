#pragma once

#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "engine/core/math/math_types.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"
#include "simulation/scheduler/master_scheduler.hpp"

namespace gs {

// Safe-boundary checkpoint payload (docs/simulation-runtime.md & docs/operations.md).
// Persists logical time, run_batch, periodic task seqs, cross-step acquisition state,
// per-stream next seqs, RNG seeds, serialized world/actor state blob, config hash, and digest.
struct CheckpointData {
    uint32_t schema_version = 1;
    RunBatchId run_batch = 0;
    RationalTime logical_time{0, 1};
    RationalTime logical_origin{0, 1};
    uint64_t step_index = 0;
    uint64_t auto_interval_index = 0;
    std::string config_hash;
    uint32_t config_version = 1;
    uint64_t scenario_seed = 0;

    std::map<std::string, uint64_t> rng_stream_seeds;
    std::vector<PeriodicTaskSnapshot> periodic_tasks;
    std::vector<OneShotEventSnapshot> pending_oneshot_events;
    nlohmann::json cross_step_acquisitions = nlohmann::json::array();
    std::map<std::string, uint64_t> stream_next_seqs;
    std::string world_state_blob;

    bool recoverable = true;
    std::string non_recoverable_reason;
    uint64_t state_digest = 0;

    uint64_t ComputeStateDigest() const;

    nlohmann::json ToJsonObject() const;
    std::string ToJson() const;
    static std::optional<CheckpointData> FromJsonObject(const nlohmann::json& j,
                                                        std::string* error_out = nullptr);
    static std::optional<CheckpointData> FromJson(const std::string& json_str,
                                                  std::string* error_out = nullptr);

    // Binary envelope with magic "GSCP", version, length, payload, and FNV-1a 64-bit checksum.
    std::vector<uint8_t> ToBinary() const;
    static std::optional<CheckpointData> FromBinary(const std::vector<uint8_t>& bytes,
                                                    std::string* error_out = nullptr);

    bool SaveToFile(const std::string& path,
                    bool binary = false,
                    std::string* error_out = nullptr) const;
    static std::optional<CheckpointData> LoadFromFile(const std::string& path,
                                                      bool binary = false,
                                                      std::string* error_out = nullptr);
};

// Timestamped control / environment input event recorded for deterministic replay.
struct ReplayInputEvent {
    RationalTime logical_time{0, 1};
    uint64_t arrival_order = 0;
    RationalTime effective_time{0, 1};
    std::string source;
    uint64_t seq = 0;
    std::string event_type;
    std::string payload;
    bool timed_out = false;
};

// Authoritative output / trajectory / event record for replay comparison.
struct ReplayRecord {
    RationalTime event_time{0, 1};
    ExecutionPhase stage = ExecutionPhase::k04_AuthoritativeCommit;
    std::string actor;
    std::string event_kind;
    std::map<std::string, std::string> discrete_fields;
    std::map<std::string, double> continuous_fields;
};

// Per-actor pose sample inside a ReplayStepFrame.
struct ReplayActorPose {
    EntityId entity{};
    std::string name;
    Transform3f pose = Transform3f::Identity();
    Vec3f velocity{};
    double speed_mps = 0.0;
};

// Complete deterministic per-step replay frame capturing commands, ego/NPC poses,
// traffic signal phases, and a canonical state digest.
struct ReplayStepFrame {
    uint64_t step_index = 0;
    RationalTime sim_time{0, 1};
    uint64_t state_digest = 0;
    std::vector<ReplayActorPose> actor_poses;
    std::map<std::string, uint8_t> signal_phases;
    std::vector<ReplayInputEvent> step_commands;

    uint64_t ComputeDigest() const;
};

struct ReplayDivergence {
    size_t record_index = 0;
    RationalTime event_time{0, 1};
    std::string actor;
    std::string field;
    std::string expected_value;
    std::string actual_value;
    std::string reason;
};

struct ReplayDiffResult {
    bool identical = true;
    size_t records_compared = 0;
    std::optional<ReplayDivergence> first_divergence;
    std::vector<ReplayDivergence> divergences;
};

// Records timestamped inputs, per-step world frames (poses/signals/commands/digests),
// and authoritative events; supports optional bounded ring mode and exact playback/diffing.
class ReplayLog {
public:
    uint64_t scenario_seed = 0;
    std::string config_hash;
    RunBatchId run_batch = 0;
    SteppingMode stepping_mode = SteppingMode::kSynchronous;

    std::vector<ReplayInputEvent> inputs;
    std::vector<ReplayRecord> records;
    std::deque<ReplayStepFrame> frames;

    // Optional bounded ring caps (0 = unbounded; >0 evicts oldest entries to bound RAM).
    void SetMaxFrames(size_t max_frames);
    size_t MaxFrames() const { return max_frames_; }
    void SetMaxRecords(size_t max_records);
    size_t MaxRecords() const { return max_records_; }
    uint64_t DroppedFrameCount() const { return dropped_frames_; }
    uint64_t TotalRecordedFrames() const { return total_recorded_frames_; }

    void RecordInput(ReplayInputEvent ev);
    void RecordEvent(ReplayRecord rec);
    void RecordStepFrame(ReplayStepFrame frame);
    void Clear();

    // Deterministic frame playback queries.
    std::optional<ReplayStepFrame> ReplayFrameAt(RationalTime t) const;
    std::optional<ReplayStepFrame> ReplayFrameAtOrBefore(RationalTime t) const;

    // Verify this log against another log (checks both per-step frames and legacy records).
    ReplayDiffResult VerifyAgainst(const ReplayLog& other,
                                   double continuous_tolerance = 1e-6) const;

    nlohmann::json ToJsonObject() const;
    std::string ToJson() const;
    static std::optional<ReplayLog> FromJson(const std::string& json_str,
                                             std::string* error_out = nullptr);

    // Compare two replay logs record-by-record. Discrete fields require exact match;
    // continuous fields allow absolute error <= continuous_tolerance.
    static ReplayDiffResult Diff(const ReplayLog& expected,
                                 const ReplayLog& actual,
                                 double continuous_tolerance = 1e-6);

private:
    size_t max_frames_ = 0;
    size_t max_records_ = 0;
    uint64_t dropped_frames_ = 0;
    uint64_t total_recorded_frames_ = 0;
};

// Manages per-stream deterministic RNG derivation from (scenario_seed, stream_id, sample_seq, sample_index)
// and per-stream sequence tracking for safe-boundary checkpoint persistence.
class DeterministicStreamRngManager {
public:
    explicit DeterministicStreamRngManager(uint64_t scenario_seed = 0);

    void Reset(uint64_t scenario_seed);
    uint64_t ScenarioSeed() const { return scenario_seed_; }

    DeterministicRng Derive(const std::string& stream_id,
                            uint64_t sample_seq,
                            uint64_t sample_index = 0) const;

    // Allocates the next monotonic 1-based sequence number for stream_id and returns its RNG.
    DeterministicRng NextForStream(const std::string& stream_id,
                                   uint64_t* allocated_seq_out = nullptr,
                                   uint64_t sample_index = 0);

    uint64_t PeekNextSeq(const std::string& stream_id) const;
    const std::map<std::string, uint64_t>& AllNextSeqs() const { return next_seqs_; }
    void RestoreNextSeqs(const std::map<std::string, uint64_t>& seqs);

private:
    uint64_t scenario_seed_ = 0;
    std::map<std::string, uint64_t> next_seqs_;
};

}  // namespace gs
