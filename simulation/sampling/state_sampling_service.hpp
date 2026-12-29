#pragma once

#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/assets/config_loader.hpp"
#include "engine/core/math/math_types.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"

namespace gs {

enum class PositionInterpMethod : uint8_t {
    kLinear = 0,
    kHermite = 1,
};

enum class ExtrapolationModel : uint8_t {
    kConstantVelocity = 0,
    kConstantAcceleration = 1,
};

enum class SampleStatus : uint8_t {
    kAvailable = 0,
    kWaitingForFutureState = 1,
    kUnavailable = 2,
};

enum class SampleEvalMethod : uint8_t {
    kNone = 0,
    kExactCommit = 1,
    kAnalytic = 2,
    kLinearInterp = 3,
    kHermiteInterp = 4,
    kConstVelExtrap = 5,
    kConstAccelExtrap = 6,
    kLatestHold = 7,
};

enum class BreakpointReason : uint8_t {
    kNone = 0,
    kCollision = 1,
    kTeleport = 2,
    kSpawn = 3,
    kDestroy = 4,
};

struct StateSamplePolicy {
    StateSamplingMode mode = StateSamplingMode::kInterpolate;
    PositionInterpMethod position_interp = PositionInterpMethod::kHermite;
    ExtrapolationModel extrapolation_model = ExtrapolationModel::kConstantVelocity;
    double max_horizon_ms = 8.0;
    std::unordered_map<std::string, double> max_horizon_ms_by_role;
    OnUnavailablePolicy on_unavailable = OnUnavailablePolicy::kReportInvalid;
    uint32_t policy_version = 1;

    double EffectiveMaxHorizonMs(const std::string& role) const {
        if (!role.empty()) {
            auto it = max_horizon_ms_by_role.find(role);
            if (it != max_horizon_ms_by_role.end()) {
                return it->second;
            }
        }
        return max_horizon_ms;
    }
};

struct DiscreteActorState {
    uint32_t lighting_mask = 0;
    GearRequest gear = GearRequest::kPark;
    bool parking_brake_engaged = false;
    bool alive = true;
    uint32_t mesh_id = 0;
    MaterialHandle material{};
    uint32_t semantic_class_id = 0;
    Vec3f half_extents{2.25f, 0.95f, 0.75f};
    std::string name;
    bool is_ego = false;
    bool is_static = false;
};

struct DiscreteEventRecord {
    RunBatchId run_batch = 0;
    EntityId entity{};
    RationalTime effective_time{};
    DiscreteActorState state{};
    BreakpointReason breakpoint = BreakpointReason::kNone;
};

struct ActorHistoryRecord {
    RunBatchId run_batch = 0;
    EntityId entity{};
    MotionSegment segment{};
    float steering_angle_start_rad = 0.0f;
    float steering_angle_end_rad = 0.0f;
    float cumulative_wheel_angle_start_rad = 0.0f;
    float cumulative_wheel_angle_end_rad = 0.0f;
    DiscreteActorState discrete_state{};
    BreakpointReason breakpoint_start = BreakpointReason::kNone;
    BreakpointReason breakpoint_end = BreakpointReason::kNone;
    bool has_valid_derivatives = true;
};

struct SampledActorState {
    EntityId entity{};
    SampleStatus status = SampleStatus::kUnavailable;
    SampleEvalMethod eval_method = SampleEvalMethod::kNone;
    RationalTime target_time{};
    RationalTime source_time_start{};
    RationalTime source_time_end{};
    double extrapolation_horizon_ms = 0.0;
    std::string failure_reason;

    Transform3f pose = Transform3f::Identity();
    Vec3f velocity{};
    Vec3f acceleration{};
    Vec3f angular_velocity{};
    float steering_angle_rad = 0.0f;
    float cumulative_wheel_angle_rad = 0.0f;
    DiscreteActorState discrete_state{};

    bool IsAvailable() const { return status == SampleStatus::kAvailable; }
    // Wrapped wheel display angle in [0, 2*pi).
    float WrappedWheelAngleRad() const;
};

struct SampleBatchResult {
    RunBatchId run_batch = 0;
    RationalTime target_time{};
    uint64_t history_version = 0;
    bool all_available = true;
    bool any_waiting_for_future = false;
    std::vector<SampledActorState> samples;
};

struct ActorRangeHistory {
    EntityId entity{};
    SampleStatus status = SampleStatus::kUnavailable;
    std::string failure_reason;
    std::vector<ActorHistoryRecord> segments;
    std::vector<DiscreteEventRecord> discrete_events;
};

struct SampleRangeResult {
    RunBatchId run_batch = 0;
    RationalTime begin{};
    RationalTime end{};
    uint64_t history_version = 0;
    std::vector<ActorRangeHistory> actors;
};

// Startup worst-case state age validation for sampling configurations.
struct SamplingRateSpec {
    std::string label;
    int64_t rate_num = 100;
    int64_t rate_den = 1;
    RationalTime phase{};
    double exposure_span_ms = 0.0;
    double input_delay_ms = 0.0;
};

struct SamplingHorizonCheckRequest {
    SamplingRateSpec sensor_spec{};
    SamplingRateSpec actor_spec{};
    double configured_max_horizon_ms = 8.0;
    double calibrated_error_limit_ms = 20.0;
    double lod_handoff_jitter_ms = 0.0;
};

struct SamplingHorizonCheckResult {
    bool ok = false;
    SimErrorCode error_code = SimErrorCode::kOk;
    double worst_state_age_ms = 0.0;
    double configured_max_horizon_ms = 0.0;
    double calibrated_error_limit_ms = 0.0;
    std::string message;
};

// Pure read-only State Sampling Service decoupled from WorldSnapshot & GPU.
// Thread-safe via std::shared_mutex; NEVER advances dynamics or mutates actor state during sampling.
class StateSamplingService {
public:
    explicit StateSamplingService(RunBatchId run_batch = 1, size_t max_ring_capacity = 256);

    RunBatchId RunBatch() const {
        std::shared_lock<std::shared_mutex> lock(mu_);
        return run_batch_;
    }
    uint64_t HistoryVersion() const {
        std::shared_lock<std::shared_mutex> lock(mu_);
        return history_version_;
    }
    size_t RingCapacity() const { return max_ring_capacity_; }

    void Reset(RunBatchId new_run_batch);

    // Authoritative commit ingestion (only called by World / Scheduler at Stage 04 / 08 / 09).
    void RecordSegment(const ActorHistoryRecord& record);
    void RecordPointState(EntityId entity,
                          RationalTime time,
                          const Transform3f& pose,
                          const Vec3f& velocity,
                          const Vec3f& acceleration,
                          const Vec3f& angular_velocity,
                          float steering_angle_rad,
                          float cumulative_wheel_angle_rad,
                          const DiscreteActorState& discrete_state,
                          BreakpointReason breakpoint = BreakpointReason::kNone,
                          bool has_valid_derivatives = true);
    void RecordDiscreteEvent(const DiscreteEventRecord& event);
    void MarkEntityDestroyed(EntityId entity, RationalTime destroy_time);

    void SetActorRole(EntityId entity, const std::string& role);
    std::string GetActorRole(EntityId entity) const;

    // Pure const read-only queries (NEVER advance dynamics).
    SampledActorState SampleAt(EntityId actor_id,
                               RationalTime t,
                               const StateSamplePolicy& policy,
                               const std::string& role_override = "") const;

    SampleBatchResult SampleBatch(const std::vector<EntityId>& actor_ids,
                                  RationalTime t,
                                  const StateSamplePolicy& policy) const;

    SampleRangeResult SampleRange(const std::vector<EntityId>& actor_ids,
                                  RationalTime begin,
                                  RationalTime end,
                                  const StateSamplePolicy& policy) const;

    // Inspect actor history metadata.
    bool HasHistory(EntityId entity) const;
    size_t SegmentCount(EntityId entity) const;
    std::optional<RationalTime> LatestCommittedTime(EntityId entity) const;

    // Startup validator checking worst_state_age_ms <= max_horizon_ms <= error_limit_ms
    // using exact 128-bit rational arithmetic.
    static SamplingHorizonCheckResult ValidateSamplingHorizon(
        const SamplingHorizonCheckRequest& req);

    // Pure math helpers exposed for verification and reuse.
    static Vec3f InterpolatePositionLinear(const Vec3f& p0, const Vec3f& p1, double u);
    static Vec3f InterpolatePositionHermite(const Vec3f& p0, const Vec3f& v0,
                                            const Vec3f& p1, const Vec3f& v1,
                                            double h, double u);
    static Vec3f InterpolateVelocityHermite(const Vec3f& p0, const Vec3f& v0,
                                            const Vec3f& p1, const Vec3f& v1,
                                            double h, double u);
    static Quatf IntegrateOrientation(const Quatf& q0, const Vec3f& angular_vel, double dt_s);

private:
    struct ActorRingBuffer {
        EntityId entity{};
        std::deque<ActorHistoryRecord> segments;
        std::deque<DiscreteEventRecord> discrete_events;
        bool destroyed = false;
        RationalTime destroy_time{};
        bool had_eviction = false;
        RationalTime earliest_retained_time{};
    };

    void RecordSegmentLocked(const ActorHistoryRecord& record);
    void RecordDiscreteEventLocked(const DiscreteEventRecord& event);
    std::string GetActorRoleLocked(EntityId entity) const;
    SampledActorState SampleAtLocked(EntityId actor_id,
                                     RationalTime t,
                                     const StateSamplePolicy& policy,
                                     const std::string& role_override = "") const;

    DiscreteActorState LookupDiscreteState(const ActorRingBuffer& buf,
                                           RationalTime t,
                                           const DiscreteActorState& fallback) const;

    SampledActorState EvaluateWithinRecord(const ActorRingBuffer& buf,
                                           const ActorHistoryRecord& rec,
                                           RationalTime t,
                                           const StateSamplePolicy& policy) const;

    SampledActorState EvaluateBetweenRecords(const ActorRingBuffer& buf,
                                             const ActorHistoryRecord& prev,
                                             const ActorHistoryRecord& next,
                                             RationalTime t,
                                             const StateSamplePolicy& policy) const;

    SampledActorState ExtrapolateFromRecord(const ActorRingBuffer& buf,
                                            const ActorHistoryRecord& rec,
                                            RationalTime t,
                                            const StateSamplePolicy& policy,
                                            const std::string& role) const;

    mutable std::shared_mutex mu_;
    RunBatchId run_batch_ = 1;
    size_t max_ring_capacity_ = 256;
    uint64_t history_version_ = 0;
    std::map<EntityId, ActorRingBuffer> buffers_;
    std::map<EntityId, std::string> actor_roles_;
};

}  // namespace gs
