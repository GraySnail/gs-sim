#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"

namespace gs {

// Lighting bitmask constants (shared between control, dynamics, chassis sensor, and rendering).
namespace LightingMask {
constexpr uint32_t kNone = 0u;
constexpr uint32_t kPositionLights = 1u << 0;
constexpr uint32_t kLowBeam = 1u << 1;
constexpr uint32_t kHighBeam = 1u << 2;
constexpr uint32_t kLeftTurn = 1u << 3;
constexpr uint32_t kRightTurn = 1u << 4;
constexpr uint32_t kHazard = 1u << 5;
constexpr uint32_t kBrakeLight = 1u << 6;    // Auto-derived from actual braking by default
constexpr uint32_t kReverseLight = 1u << 7;  // Auto-derived from actual R gear by default
constexpr uint32_t kAllDriverControllable =
    kPositionLights | kLowBeam | kHighBeam | kLeftTurn | kRightTurn | kHazard;
}  // namespace LightingMask

constexpr uint32_t ControlDomainBit(ControlDomain d) {
    return 1u << static_cast<uint8_t>(d);
}

constexpr uint32_t kAllControlDomainsMask =
    ControlDomainBit(ControlDomain::kLateral) |
    ControlDomainBit(ControlDomain::kLongitudinal) |
    ControlDomainBit(ControlDomain::kGear) |
    ControlDomainBit(ControlDomain::kParkingBrake) |
    ControlDomainBit(ControlDomain::kLighting);

enum class CommandRejectReason : uint8_t {
    kNone = 0,
    kRunBatchMismatch = 1,
    kVehicleMismatch = 2,
    kEmptyOrInvalidFieldMask = 3,
    kDuplicateSeq = 4,
    kMixedMutuallyExclusiveMode = 5,
    kInvalidValue = 6,
    kSimultaneousPedalsRejected = 7,
    kUnsupportedMode = 8,
    kOutOfRange = 9,
    kUnauthorizedSource = 10,
    kStaleAuthorityGeneration = 11,
    kExpiredBeforeLatch = 12,
    kLinkLossReauthRequired = 13,
    kReadOnlyVehicle = 14,
    kGearInterlockRejected = 15,
    kVehicleDestroyed = 16,
    kIntraStepDeadlineMissed = 17,
};

const char* CommandRejectReasonToString(CommandRejectReason r);

enum class LinkLossPolicy : uint8_t {
    kReleaseAuthority = 0,
    kFiniteHoldThenStop = 1,
    kImmediateStop = 2,
};

struct VehicleControlCapabilities {
    // Bitmasks of supported LateralMode / LongitudinalMode enum values.
    uint32_t supported_lateral_modes =
        (1u << static_cast<uint8_t>(LateralMode::kSteeringWheelAngleRad)) |
        (1u << static_cast<uint8_t>(LateralMode::kFrontWheelAngleRad)) |
        (1u << static_cast<uint8_t>(LateralMode::kCurvatureInvM));
    uint32_t supported_longitudinal_modes =
        (1u << static_cast<uint8_t>(LongitudinalMode::kTargetAccelMps2)) |
        (1u << static_cast<uint8_t>(LongitudinalMode::kThrottleBrakePedal));

    float max_steering_wheel_angle_rad = 9.5f;   // ~540 deg
    float max_front_wheel_angle_rad = 0.65f;     // ~37 deg
    float max_curvature_inv_m = 0.25f;
    float min_accel_mps2 = -10.0f;
    float max_accel_mps2 = 6.0f;
    bool allow_simultaneous_pedals = false;
    bool read_only_external_pose = false;

    LinkLossPolicy link_loss_policy = LinkLossPolicy::kFiniteHoldThenStop;
    RationalTime link_loss_timeout = RationalTime(0, 1);  // >0 enables automatic timeout watchdog
    RationalTime finite_hold_duration = RationalTime::FromMilliseconds(100);
};

struct DomainAuthorityState {
    ControlDomain domain = ControlDomain::kLateral;
    std::string owner_source;
    uint32_t authority_generation = 1;
    RationalTime granted_at{};
    bool active = false;
    bool link_lost = false;
    bool requires_reauthorization = false;
    bool link_loss_stop_triggered = false;
    RationalTime link_lost_at{};
    RationalTime last_valid_command_time{};
};

// Pre-registration for synchronous intra-step feedback (docs/vehicle-control.md).
struct IntraStepFeedbackSpec {
    std::string source;
    RationalTime target_boundary_time{};
    uint32_t domain_mask = kAllControlDomainsMask;
    uint64_t associated_observation = 0;
    int64_t deadline_monotonic_ns = 0;  // 0 = no wall deadline check
};

// Complete per-command audit & replay record.
struct CommandAuditRecord {
    uint64_t audit_id = 0;
    RunBatchId run_batch = 0;
    EntityId vehicle_id{};
    std::string source;
    uint64_t source_seq = 0;
    uint32_t authority_generation = 0;
    uint64_t associated_observation = 0;
    uint64_t ingress_seq = 0;
    uint64_t input_cutoff_seq = 0;
    uint32_t field_mask = 0;

    int64_t receive_monotonic_ns = 0;
    RationalTime receive_last_committed_sim_time{};
    RationalTime requested_effective_time{};
    RationalTime valid_until{};
    bool immediate = false;

    std::optional<RationalTime> actual_latch_time;
    std::optional<RationalTime> actuator_first_response_time;
    std::optional<RationalTime> actual_settled_time;

    CommandStatus status = CommandStatus::kReceived;
    CommandRejectReason reject_reason = CommandRejectReason::kNone;
    std::string reject_detail;
};

// Currently latched per-domain control setpoints for a vehicle.
struct LatchedDomainValues {
    // Lateral
    bool has_lateral = false;
    LateralMode lateral_mode = LateralMode::kNone;
    float lateral_value = 0.0f;
    float lateral_rate_limit = 0.0f;
    uint64_t lateral_seq = 0;
    uint64_t lateral_audit_id = 0;
    RationalTime lateral_latch_time{};

    // Longitudinal
    bool has_longitudinal = false;
    LongitudinalMode longitudinal_mode = LongitudinalMode::kNone;
    float target_accel_mps2 = 0.0f;
    float throttle = 0.0f;
    float brake = 0.0f;
    uint64_t longitudinal_seq = 0;
    uint64_t longitudinal_audit_id = 0;
    RationalTime longitudinal_latch_time{};

    // Gear
    bool has_gear = false;
    GearRequest gear = GearRequest::kPark;
    uint64_t gear_seq = 0;
    uint64_t gear_audit_id = 0;
    RationalTime gear_latch_time{};

    // Parking brake (strictly independent of P gear)
    bool has_parking_brake = false;
    bool parking_brake_engage = false;
    uint64_t parking_brake_seq = 0;
    uint64_t parking_brake_audit_id = 0;
    RationalTime parking_brake_latch_time{};

    // Lighting
    bool has_lighting = false;
    uint32_t lighting_mask = 0;
    uint64_t lighting_seq = 0;
    uint64_t lighting_audit_id = 0;
    RationalTime lighting_latch_time{};

    // Link-loss safe-stop active flag
    bool link_loss_stop_active = false;
};

struct CommandSubmitOptions {
    // Optional explicit mode-presence bitmasks so callers can test mixed mutually exclusive modes.
    uint32_t extra_lateral_modes_mask = 0;
    uint32_t extra_longitudinal_modes_mask = 0;
    bool has_valid_until = true;
};

struct CommandSubmitResult {
    bool accepted_to_queue = false;
    uint64_t audit_id = 0;
    uint64_t ingress_seq = 0;
    CommandStatus status = CommandStatus::kReceived;
    CommandRejectReason reject_reason = CommandRejectReason::kNone;
    std::string reject_detail;
};

struct LatchStageResult {
    RationalTime latch_time{};
    uint32_t latched_domain_mask = 0;
    std::vector<uint64_t> latched_audit_ids;
    std::vector<uint64_t> superseded_audit_ids;
    std::vector<uint64_t> rejected_audit_ids;
};

struct QueuedCommandCheckpoint {
    uint64_t audit_id = 0;
    uint64_t ingress_seq = 0;
    int64_t receive_monotonic_ns = 0;
    bool has_valid_until = true;
    VehicleCommand cmd{};
};

struct VehicleControlCheckpointState {
    RunBatchId run_batch = 1;
    EntityId vehicle_id{};
    bool vehicle_destroyed = false;

    std::array<DomainAuthorityState, 5> authorities{};
    LatchedDomainValues latched{};

    uint64_t next_audit_id = 1;
    uint64_t next_ingress_seq = 1;
    uint64_t sync_frozen_ingress_seq = 0;
    bool sync_step_active = false;

    std::vector<std::pair<std::string, uint64_t>> seen_source_seq;
    std::vector<QueuedCommandCheckpoint> pending_queue;
    std::vector<QueuedCommandCheckpoint> stage01_candidates;
    RationalTime stage01_boundary_time{};
    bool stage01_prepared = false;

    std::vector<IntraStepFeedbackSpec> intra_step_registrations;
    std::vector<CommandAuditRecord> audit_log;
};

// Manages control command ingestion, deduplication, atomic validation, per-domain
// authority handover, link-loss policy, Stage 01/06/07 cross-mode latching, and audit logs.
class VehicleControlManager {
public:
    VehicleControlManager(RunBatchId run_batch,
                          EntityId vehicle_id,
                          const VehicleControlCapabilities& caps = {},
                          const IWallClock* wall_clock = nullptr);

    void SetWallClock(const IWallClock* clock) { wall_clock_ = clock; }
    const VehicleControlCapabilities& Capabilities() const { return caps_; }
    EntityId VehicleId() const { return vehicle_id_; }
    RunBatchId RunBatch() const { return run_batch_; }

    // Per-domain authority management & handover.
    uint32_t GrantAuthority(ControlDomain domain,
                            const std::string& source,
                            RationalTime handover_time);
    uint32_t GrantAllDomains(const std::string& source, RationalTime handover_time);
    void RevokeAuthority(ControlDomain domain, RationalTime revoke_time);
    DomainAuthorityState GetAuthority(ControlDomain domain) const;

    // Link-loss detection & mandatory re-authorization on reconnect.
    void EvaluateLinkLoss(RationalTime current_time);
    void NotifyLinkDisconnected(const std::string& source, RationalTime disconnect_time);
    uint32_t ReauthorizeSource(const std::string& source,
                               uint32_t domain_mask,
                               RationalTime reconnect_time);

    // Synchronous stepping freeze & pre-registered intra-step feedback.
    void BeginSynchronousStep(RationalTime step_start, RationalTime step_end);
    void RegisterIntraStepFeedback(const IntraStepFeedbackSpec& spec);
    void ClearIntraStepFeedback();

    // Queue a control command (I/O boundary: validates structure/batch/modes & deduplicates).
    CommandSubmitResult SubmitCommand(const VehicleCommand& cmd,
                                      RationalTime last_committed_sim_time,
                                      std::optional<int64_t> receive_monotonic_ns = std::nullopt,
                                      const CommandSubmitOptions& opts = {});

    // Same-timestamp execution stages (simulation-runtime.md):
    // Stage 01: Freeze eligible candidate set for boundary t without modifying active latched values.
    void Stage01_FilterCandidates(RationalTime boundary_time,
                                  SteppingMode mode,
                                  std::optional<int64_t> realtime_cutoff_monotonic_ns = std::nullopt);

    // Stage 06: Apply authority handovers (e.g., scenario takeover) before Stage 07 latching.
    uint32_t Stage06_HandoverAuthority(ControlDomain domain,
                                       const std::string& new_source,
                                       RationalTime boundary_time);

    // Stage 07: Re-verify authority & validity window, resolve ordering, and latch into active setpoints.
    LatchStageResult Stage07_Latch(RationalTime boundary_time);

    // Update actuator timing telemetry on a latched audit record.
    void MarkActuatorFirstResponse(uint64_t audit_id, RationalTime t);
    void MarkActuatorSettled(uint64_t audit_id, RationalTime t);
    void MarkGearInterlockRejected(uint64_t audit_id, const std::string& detail);

    // Notify vehicle destruction (invalidates all pending commands).
    void NotifyVehicleDestroyed(RationalTime destroy_time);

    // Clear queues, dedup sets, and start a fresh run batch (Reset).
    void Reset(RunBatchId new_run_batch, EntityId new_vehicle_id = {});

    // Complete deterministic checkpoint export/import (authorities, latched commands, queues, dedup, audits).
    VehicleControlCheckpointState ExportCheckpointState() const;
    bool ImportCheckpointState(const VehicleControlCheckpointState& cp,
                               std::optional<RunBatchId> override_run_batch = std::nullopt);

    const LatchedDomainValues& Latched() const { return latched_; }
    const std::vector<CommandAuditRecord>& AuditLog() const { return audit_log_; }
    const CommandAuditRecord* FindAuditRecord(uint64_t audit_id) const;
    size_t PendingQueueSize() const { return pending_queue_.size(); }

private:
    struct QueuedCommand {
        uint64_t audit_id = 0;
        uint64_t ingress_seq = 0;
        int64_t receive_monotonic_ns = 0;
        bool has_valid_until = true;
        VehicleCommand cmd{};
    };

    CommandRejectReason ValidateCommandStructure(const VehicleCommand& cmd,
                                                 const CommandSubmitOptions& opts,
                                                 std::string* detail_out) const;
    bool MatchesIntraStepFeedback(const QueuedCommand& q,
                                  RationalTime boundary_time,
                                  bool* missed_deadline_out) const;
    bool IsDomainAuthorizedForCommand(ControlDomain domain,
                                      const VehicleCommand& cmd,
                                      CommandRejectReason* reason_out,
                                      std::string* detail_out) const;
    CommandAuditRecord* FindAuditRecordMutable(uint64_t audit_id);
    void AppendAuditRecord(CommandAuditRecord record);

    static constexpr size_t kMaxAuditLogEntries = 65536;

    RunBatchId run_batch_ = 1;
    EntityId vehicle_id_{};
    VehicleControlCapabilities caps_{};
    const IWallClock* wall_clock_ = nullptr;
    bool vehicle_destroyed_ = false;

    DomainAuthorityState authorities_[5]{};
    LatchedDomainValues latched_{};

    uint64_t next_audit_id_ = 1;
    uint64_t next_ingress_seq_ = 1;
    uint64_t sync_frozen_ingress_seq_ = 0;
    bool sync_step_active_ = false;

    std::set<std::pair<std::string, uint64_t>> seen_source_seq_;
    std::vector<QueuedCommand> pending_queue_;
    std::vector<QueuedCommand> stage01_candidates_;
    RationalTime stage01_boundary_time_{};
    bool stage01_prepared_ = false;

    std::vector<IntraStepFeedbackSpec> intra_step_registrations_;
    std::vector<CommandAuditRecord> audit_log_;
    std::unordered_map<uint64_t, size_t> audit_index_;
};

}  // namespace gs
