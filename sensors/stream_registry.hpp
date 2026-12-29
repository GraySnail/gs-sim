#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/core/math/math_types.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"

namespace gs {

enum class StreamOutputKind : uint8_t {
    kColor = 0,
    kDepth = 1,
    kSemantic = 2,
    kInstance = 3,
    kOpticalFlow = 4,
    kPointCloud = 5,
    kUltrasonic = 6,
    kRadar = 7,
    kImu = 8,
    kGnss = 9,
    kChassis = 10,
    kGroundTruth = 11,
};

const char* StreamOutputKindToString(StreamOutputKind kind);

struct StreamDescriptor {
    uint32_t stream_id = 0;  // Assigned by StreamRegistry (monotonic >= 1).
    std::string stream_name; // Unique within run batch, e.g. "front/realistic/color".
    std::string sensor_id;   // Physical/logical device ID, e.g. "front".
    MeasurementMode mode = MeasurementMode::kRealistic;
    StreamOutputKind output_kind = StreamOutputKind::kColor;
    std::string layout_desc; // e.g. "RGB24:1920x1080"
    bool privileged_ground_truth = false;
    uint32_t calibration_version = 1;
    uint32_t schema_version = 1;
};

struct SensorAcquisition {
    RunBatchId run_batch = 0;
    std::string sensor_id;
    uint64_t sample_id = 0;  // Shared across all derived streams of this device acquisition.
    uint64_t frame_group_id = 0;
    RationalTime sample_time_start{};
    RationalTime sample_time_end{};
};

struct SubscriptionRecord {
    uint64_t subscription_id = 0;
    uint32_t stream_id = 0;
    std::string subscriber_id;
    uint32_t generation = 0;
    bool active = false;
    uint64_t last_delivered_sequence = 0;
    bool has_delivered_any = false;
    uint64_t callback_count = 0;
};

struct DeliveryDecision {
    bool deliver = false;
    bool is_duplicate = false;
    bool stale_generation = false;
    bool inactive = false;
    bool stream_mismatch = false;
};

// Device & output stream identity registry (sensor-system.md / P1-4).
// - Manages sensor_id, shared sample_id per device acquisition, unique stream_id,
//   per-stream monotonic sequence (starts at 1 for periodic outputs, advances per plan
//   even when unsubscribed), and per-consumer subscription_id + generation.
// - Provides isolated DeterministicRng streams for ideal vs realistic modes.
class StreamRegistry {
public:
    explicit StreamRegistry(RunBatchId run_batch = 1);

    RunBatchId RunBatch() const { return run_batch_; }
    void ResetForRunBatch(RunBatchId run_batch);

    // Registers a stream and returns assigned stream_id (0 on invalid/duplicate name).
    uint32_t RegisterStream(StreamDescriptor desc, std::string* error_out = nullptr);

    std::optional<StreamDescriptor> FindStream(uint32_t stream_id) const;
    std::optional<StreamDescriptor> FindStreamByName(const std::string& stream_name) const;
    std::vector<StreamDescriptor> ListStreams() const;

    // Begins a single device acquisition, allocating a shared sample_id for all derived streams.
    SensorAcquisition BeginAcquisition(const std::string& sensor_id,
                                       RationalTime sample_time_start,
                                       RationalTime sample_time_end,
                                       uint64_t frame_group_id = 0);

    // Produces the next planned SensorSampleHeader for stream_id.
    // Periodic outputs start at sequence 1 and increment per plan regardless of subscriptions.
    // Initial state outputs use sequence 0 without incrementing the periodic sequence counter.
    std::optional<SensorSampleHeader> NextPlannedHeader(uint32_t stream_id,
                                                        const SensorAcquisition& acquisition,
                                                        bool is_initial_state = false,
                                                        std::string* error_out = nullptr);

    uint64_t CurrentPlannedSequence(uint32_t stream_id) const;

    // Consumer subscriptions with independent generation tracking and ground-truth authorization.
    std::optional<SubscriptionRecord> Subscribe(uint32_t stream_id,
                                                const std::string& subscriber_id,
                                                bool authorized_ground_truth = false,
                                                std::string* error_out = nullptr);
    bool Unsubscribe(uint64_t subscription_id);
    std::optional<SubscriptionRecord> GetSubscription(uint64_t subscription_id) const;
    std::vector<SubscriptionRecord> ActiveSubscriptionsForStream(uint32_t stream_id) const;

    // Evaluates delivery eligibility and per-subscription deduplication without mutating
    // other streams or device sequence numbers.
    DeliveryDecision EvaluateDelivery(uint64_t subscription_id,
                                      uint32_t expected_generation,
                                      const SensorSampleHeader& header);

    // Isolated RNG derivation: ideal and realistic streams use distinct stream keys so
    // enabling/querying ideal never alters realistic values or RNG state.
    static DeterministicRng MakeSensorRng(uint64_t scenario_seed,
                                          const std::string& sensor_id,
                                          MeasurementMode mode,
                                          uint64_t sample_seq,
                                          uint64_t sample_index = 0);

private:
    struct StreamState {
        StreamDescriptor desc;
        uint64_t planned_sequence = 0;  // Next periodic sequence will be planned_sequence + 1.
    };

    RunBatchId run_batch_ = 1;
    uint32_t next_stream_id_ = 1;
    uint64_t next_sample_id_ = 1;
    uint64_t next_subscription_id_ = 1;

    std::unordered_map<uint32_t, StreamState> streams_;
    std::unordered_map<std::string, uint32_t> name_to_stream_id_;
    std::unordered_map<uint64_t, SubscriptionRecord> subscriptions_;
    // Tracks highest generation per (stream_id, subscriber_id) pair.
    std::unordered_map<std::string, uint32_t> subscriber_generations_;

    static std::string SubscriberPairKey(uint32_t stream_id, const std::string& subscriber_id);
};

// Fault injection types and stages (sensor-system.md).
enum class FaultType : uint8_t {
    kFreeze = 0,
    kBeamDrop = 1,
    kDelay = 2,
    kDrift = 3,
    kLockLoss = 4,
};

enum class FaultStage : uint8_t {
    kAcquisition = 0,
    kPropagation = 1,
    kMeasurement = 2,
    kSignalProcessing = 3,
    kOutput = 4,
};

const char* FaultTypeToString(FaultType type);
const char* FaultStageToString(FaultStage stage);

struct FaultSpec {
    uint64_t fault_id = 0;  // Assigned by FaultInjectionController.
    std::string sensor_id;
    FaultStage stage = FaultStage::kMeasurement;
    FaultType type = FaultType::kFreeze;
    RationalTime t_start{};
    RationalTime t_end{};

    // Fault-specific parameters.
    float drop_probability = 1.0f;  // For kBeamDrop in [0, 1].
    RationalTime delay_duration{};  // For kDelay.
    Vec3f drift_rate{};             // For kDrift (per second or offset vector).
    float scalar_drift = 0.0f;      // For scalar kDrift.
    bool enabled = true;
};

struct FaultExecutionRecord {
    uint64_t fault_id = 0;
    std::string sensor_id;
    FaultStage stage = FaultStage::kMeasurement;
    FaultType type = FaultType::kFreeze;
    RationalTime original_sample_time{};
    uint64_t sample_id = 0;
    std::string detail;
};

struct FaultCounters {
    uint64_t injected_total = 0;
    uint64_t injected_freeze = 0;
    uint64_t injected_beam_drop = 0;
    uint64_t injected_delay = 0;
    uint64_t injected_drift = 0;
    uint64_t injected_lock_loss = 0;

    // Strictly isolated real-system fault counters (never conflated with injected faults).
    uint64_t real_frame_drops = 0;
    uint64_t real_overruns = 0;
};

class FaultInjectionController {
public:
    uint64_t AddFault(FaultSpec spec);
    bool RemoveFault(uint64_t fault_id);
    bool SetFaultEnabled(uint64_t fault_id, bool enabled);
    void Clear();

    std::vector<FaultSpec> QueryActiveFaults(const std::string& sensor_id,
                                             FaultStage stage,
                                             RationalTime t) const;

    bool HasActiveFault(const std::string& sensor_id,
                        FaultStage stage,
                        FaultType type,
                        RationalTime t,
                        FaultSpec* out_spec = nullptr) const;

    void RecordInjection(const FaultSpec& spec,
                         RationalTime original_sample_time,
                         uint64_t sample_id,
                         const std::string& detail = "");

    // Real system drop/overrun accounting isolated from injected fault counters.
    void RecordRealFrameDrop(const std::string& sensor_id, RationalTime sample_time);
    void RecordRealOverrun(const std::string& sensor_id, RationalTime sample_time);

    const std::vector<FaultExecutionRecord>& ExecutionLog() const { return log_; }
    const FaultCounters& Counters() const { return counters_; }
    uint64_t RealDropsForSensor(const std::string& sensor_id) const;
    uint64_t RealOverrunsForSensor(const std::string& sensor_id) const;

private:
    uint64_t next_fault_id_ = 1;
    std::vector<FaultSpec> faults_;
    std::vector<FaultExecutionRecord> log_;
    FaultCounters counters_{};
    std::unordered_map<std::string, uint64_t> real_drops_by_sensor_;
    std::unordered_map<std::string, uint64_t> real_overruns_by_sensor_;
};

}  // namespace gs
