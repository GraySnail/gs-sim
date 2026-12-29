#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"

namespace gs {

enum class AcquisitionKind : uint8_t {
    kSpinningLidar = 0,
    kRollingShutterCamera = 1,
    kUltrasonicWindow = 2,
};

enum class AcquisitionState : uint8_t {
    kCollecting = 0,
    kComplete = 1,
    kDiscarded = 2,
};

const char* AcquisitionKindToString(AcquisitionKind kind);
const char* AcquisitionStateToString(AcquisitionState state);

struct AcquisitionSubsample {
    uint64_t global_index = 0;
    uint64_t index_in_window = 0;
    RationalTime sample_time{};
    double position_value = 0.0;  // Azimuth deg (LiDAR), row index (camera), echo time s (USS)
    uint64_t source_state_version = 0;
};

struct AcquisitionDeviceConfig {
    std::string device_id;
    AcquisitionKind kind = AcquisitionKind::kSpinningLidar;
    int64_t rate_p = 10;           // Frequency numerator (Hz)
    int64_t rate_q = 1;            // Frequency denominator
    RationalTime phase{0, 1};      // Must satisfy 0 <= phase < period
    uint64_t subsamples_per_window = 360;
    double span_value = 360.0;     // 360 deg for LiDAR, height rows for rolling shutter, etc.
    // Optional active acquisition duration within each period (defaults to full period rate_q/rate_p).
    std::optional<RationalTime> active_window_duration;
};

struct AcquisitionInstance {
    RunBatchId run_batch = 0;
    std::string device_id;
    AcquisitionKind kind = AcquisitionKind::kSpinningLidar;
    uint64_t acq_seq = 1;  // 1-based acquisition window sequence
    RationalTime window_start{};
    RationalTime window_end{};
    RationalTime window_duration{};
    RationalTime accumulated_time{0, 1};
    double accumulated_fraction = 0.0;
    uint64_t total_subsamples = 0;
    uint64_t next_subsample_index = 0;
    std::vector<AcquisitionSubsample> collected_subsamples;
    uint64_t source_state_version = 0;
    AcquisitionState state = AcquisitionState::kCollecting;
    std::string discard_reason;
};

// Cross-step acquisition state machine (docs/simulation-runtime.md).
// Supports 10 Hz 360-deg spinning LiDAR across 1/30 s steps, rolling shutter cameras,
// and ultrasonic echo windows. Guarantees boundary subsamples are counted exactly once,
// supports checkpoint serialization, and discards incomplete windows with reason on Stop/Reset.
class CrossStepAcquisitionManager {
public:
    SimErrorCode RegisterDevice(const AcquisitionDeviceConfig& cfg,
                                RunBatchId run_batch,
                                RationalTime origin = RationalTime(0, 1));

    bool UnregisterDevice(const std::string& device_id);

    // Advance a single device across (interval_start, interval_end].
    // Returns zero or more completed AcquisitionInstances whose window_end fell in the interval.
    std::vector<AcquisitionInstance> AdvanceDevice(const std::string& device_id,
                                                   RationalTime interval_start,
                                                   RationalTime interval_end,
                                                   uint64_t source_state_version = 0);

    // Advance all registered devices across (interval_start, interval_end].
    // Returned completed instances are ordered deterministically by (window_end, device_id, acq_seq).
    std::vector<AcquisitionInstance> AdvanceInterval(RationalTime interval_start,
                                                     RationalTime interval_end,
                                                     uint64_t source_state_version = 0);

    std::optional<AcquisitionInstance> GetActiveInstance(const std::string& device_id) const;

    // For dynamic subscriptions (P1-1): returns the first acq_seq whose window_start >= subscribe_time,
    // ensuring a mid-scan subscriber does not receive a partial scan masquerading as complete.
    uint64_t FirstCompleteSeqAfter(const std::string& device_id,
                                   RationalTime subscribe_time) const;

    // Discard all currently Collecting instances with an explicit reason (e.g. "stop", "reset").
    // Returns the discarded instances for audit/diagnostics.
    std::vector<AcquisitionInstance> DiscardAll(const std::string& reason);

    // Reset all registered devices for a new run_batch from origin.
    void ResetForNewBatch(RunBatchId new_batch, RationalTime origin = RationalTime(0, 1));

    std::vector<std::string> DeviceIds() const;

    // Checkpoint serialization & restoration.
    nlohmann::json SerializeToJson() const;
    bool DeserializeFromJson(const nlohmann::json& j, RunBatchId new_batch);

private:
    struct DeviceSlot {
        AcquisitionDeviceConfig config;
        RationalTime origin{0, 1};
        RationalTime period{1, 10};
        RationalTime active_duration{1, 10};
        AcquisitionInstance current;
        uint64_t global_subsample_counter = 0;
    };

    static AcquisitionInstance MakeWindowInstance(const DeviceSlot& slot,
                                                  RunBatchId run_batch,
                                                  uint64_t acq_seq,
                                                  uint64_t global_counter);

    static RationalTime SubsampleTime(const AcquisitionInstance& inst, uint64_t index_in_window);

    std::map<std::string, DeviceSlot> devices_;
};

}  // namespace gs
