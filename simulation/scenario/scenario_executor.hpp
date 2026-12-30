#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/core/math/math_types.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"
#include "simulation/sampling/state_sampling_service.hpp"
#include "simulation/vehicle/vehicle_dynamics.hpp"

namespace gs {

class RoadNetwork;

// ---------------------------------------------------------------------------
// 6 Motion Models & Unified IMotionModel Interface
// ---------------------------------------------------------------------------

enum class MotionModelKind : uint8_t {
    kStatic = 0,
    kTrajectory = 1,
    kParametric = 2,
    kKinematic = 3,
    kDynamic = 4,
    kExternal = 5,
};

enum class ScenarioActionType : uint8_t {
    kSpeedAction = 0,
    kLaneChangeAction = 1,
    kLaneOffsetAction = 2,
    kFollowTrajectoryAction = 3,
    kTeleportAction = 4,
    kSetStoryboardState = 5,
};

enum class ActionActivationStrategy : uint8_t {
    kAuto = 0,
    kAnalyticSegment = 1,     // Strategy 1: exact analytic evaluation & new segment at t
    kSplitStep = 2,           // Strategy 2: single-actor split-step to t, keeping next regular grid
    kFixedStepQuantized = 3,  // Strategy 3: latch at next fixed-step boundary, log quantization lag
};

struct TrajectoryWaypoint {
    RationalTime time{};
    Transform3f pose = Transform3f::Identity();
    Vec3f velocity{};
};

struct ScenarioAction {
    std::string action_id;
    EntityId target_entity{};
    ScenarioActionType type = ScenarioActionType::kSpeedAction;
    ActionActivationStrategy strategy = ActionActivationStrategy::kAuto;

    double target_speed_mps = 0.0;
    double target_lateral_offset_m = 0.0;  // +Y left, -Y right for lane change / offset
    double duration_s = 1.0;
    std::vector<TrajectoryWaypoint> waypoints;
    Transform3f teleport_pose = Transform3f::Identity();
    double max_allowed_quantization_lag_ms = 10.0;

    // Optional storyboard target for cascade actions.
    std::string target_element_name;
    std::string target_element_state;

    // Runtime trigger-time evaluation specs (resolved at fire time using live state/road):
    bool resolve_speed_at_trigger = false;
    bool speed_is_relative = false;
    EntityId speed_ref_entity{};
    bool speed_relative_is_factor = false;
    double raw_speed_target_value = 0.0;

    bool resolve_lane_change_at_trigger = false;
    bool lane_change_is_relative = false;
    EntityId lane_change_ref_entity{};
    int32_t target_lane_id = 0;
    int32_t relative_lane_delta = 0;
    double target_lane_offset_m = 0.0;

    bool resolve_lane_offset_at_trigger = false;
    bool lane_offset_is_relative = false;
    EntityId lane_offset_ref_entity{};
    double raw_lane_offset_value = 0.0;
    double max_lateral_acc = 2.0;

    // OpenSCENARIO transition dynamics for runtime rate/distance duration evaluation.
    std::string dynamics_shape;      // "step", "linear", "cubic", "sinusoidal"
    std::string dynamics_dimension;  // "time", "distance", "rate"
    double dynamics_value = 0.0;

    // When true, FollowTrajectoryAction waypoint times are relative to trigger fire time.
    bool trajectory_timing_relative = false;
};

struct ActionApplyResult {
    bool accepted = false;
    std::string action_id;
    EntityId target_entity{};
    ActionActivationStrategy strategy_used = ActionActivationStrategy::kAuto;
    RationalTime requested_time{};
    RationalTime effective_time{};
    double quantization_lag_ms = 0.0;
    bool exceeds_tolerance = false;
    bool authority_changed = false;
    std::string error;
};

class IMotionModel {
public:
    virtual ~IMotionModel() = default;

    virtual EntityId Entity() const = 0;
    virtual MotionModelKind Kind() const = 0;

    // Next required update timestamp. Only Static may return std::nullopt.
    virtual std::optional<RationalTime> NextUpdateTime() const = 0;

    // Advance authoritative motion model to t (scheduler-only).
    virtual MotionSegment AdvanceTo(RationalTime t) = 0;

    // Apply a scenario action at boundary t.
    virtual ActionApplyResult ApplyAction(const ScenarioAction& action, RationalTime t) = 0;

    // Single-owner collision/solver commit hook so post-collision state is written back
    // directly into the authoritative motion model.
    virtual void CommitSolvedState(const Transform3f& /*pose*/,
                                   const Vec3f& /*vel*/,
                                   const Vec3f& /*ang_vel*/) {}

    // Pure read-only const sampling (zero RNG consumption, zero state mutation).
    virtual SampledActorState SampleAt(RationalTime t,
                                       const StateSamplePolicy& policy) const = 0;

    virtual bool SupportsSplitStep() const = 0;
    virtual RationalTime UpdatePeriod() const = 0;
    virtual RationalTime LastCommitTime() const = 0;
    virtual bool SetUpdatePeriod(RationalTime new_period,
                                 RationalTime handoff_time,
                                 double f_min_hz) = 0;

    virtual uint64_t PeriodicUpdateCount() const = 0;
    virtual uint64_t SplitStepCount() const = 0;
};

// 1. StaticMotionModel
class StaticMotionModel final : public IMotionModel {
public:
    StaticMotionModel(EntityId entity,
                      const Transform3f& pose,
                      RationalTime spawn_time = RationalTime(0, 1));

    EntityId Entity() const override { return entity_; }
    MotionModelKind Kind() const override { return MotionModelKind::kStatic; }
    std::optional<RationalTime> NextUpdateTime() const override { return std::nullopt; }
    MotionSegment AdvanceTo(RationalTime t) override;
    ActionApplyResult ApplyAction(const ScenarioAction& action, RationalTime t) override;
    void CommitSolvedState(const Transform3f& pose, const Vec3f&, const Vec3f&) override {
        pose_ = pose;
    }
    SampledActorState SampleAt(RationalTime t, const StateSamplePolicy& policy) const override;
    bool SupportsSplitStep() const override { return false; }
    RationalTime UpdatePeriod() const override { return RationalTime(0, 1); }
    RationalTime LastCommitTime() const override { return last_commit_time_; }
    bool SetUpdatePeriod(RationalTime, RationalTime, double) override { return true; }
    uint64_t PeriodicUpdateCount() const override { return update_count_; }
    uint64_t SplitStepCount() const override { return 0; }

private:
    EntityId entity_{};
    Transform3f pose_ = Transform3f::Identity();
    RationalTime last_commit_time_{};
    uint64_t update_count_ = 0;
};

// 2. TrajectoryMotionModel (time-referenced analytic trajectory; supports 120 ms analytic cut-in)
class TrajectoryMotionModel final : public IMotionModel {
public:
    TrajectoryMotionModel(EntityId entity,
                          std::vector<TrajectoryWaypoint> waypoints,
                          RationalTime refresh_period = RationalTime::FromRateHz(40));

    EntityId Entity() const override { return entity_; }
    MotionModelKind Kind() const override { return MotionModelKind::kTrajectory; }
    std::optional<RationalTime> NextUpdateTime() const override { return next_update_time_; }
    MotionSegment AdvanceTo(RationalTime t) override;
    ActionApplyResult ApplyAction(const ScenarioAction& action, RationalTime t) override;
    void CommitSolvedState(const Transform3f& pose,
                           const Vec3f& vel,
                           const Vec3f& /*ang_vel*/) override;
    SampledActorState SampleAt(RationalTime t, const StateSamplePolicy& policy) const override;
    bool SupportsSplitStep() const override { return true; }
    RationalTime UpdatePeriod() const override { return period_; }
    RationalTime LastCommitTime() const override { return last_commit_time_; }
    bool SetUpdatePeriod(RationalTime new_period, RationalTime handoff_time, double f_min_hz) override;
    uint64_t PeriodicUpdateCount() const override { return periodic_updates_; }
    uint64_t SplitStepCount() const override { return split_steps_; }

private:
    void EvalTrajectoryAt(RationalTime t, Transform3f& pose, Vec3f& vel) const;

    EntityId entity_{};
    std::vector<TrajectoryWaypoint> waypoints_;
    RationalTime period_{};
    RationalTime last_commit_time_{};
    RationalTime next_update_time_{};
    Transform3f last_pose_ = Transform3f::Identity();
    Vec3f last_vel_{};
    uint64_t periodic_updates_ = 0;
    uint64_t split_steps_ = 0;
};

struct ParametricLongSegmentCheckpoint {
    RationalTime t0{};
    double s0 = 0.0;
    double v0 = 0.0;
    double v_target = 0.0;
    double duration_s = 0.0;
};

struct ParametricLatSegmentCheckpoint {
    RationalTime t0{};
    double d0 = 0.0;
    double delta_m = 0.0;
    double duration_s = 0.0;
};

struct ParametricMotionModelCheckpoint {
    EntityId entity{};
    Vec3d base_pos{};
    double base_yaw = 0.0;
    std::vector<ParametricLongSegmentCheckpoint> long_segments;
    std::vector<ParametricLatSegmentCheckpoint> lat_segments;
    RationalTime period{};
    RationalTime last_commit_time{};
    RationalTime next_update_time{};
    uint64_t periodic_updates = 0;
    uint64_t split_steps = 0;
};

// 3. ParametricMotionModel (analytic SpeedAction / LaneChangeAction / LaneOffsetAction)
// Longitudinal and lateral axes maintain independent segment timelines so simultaneous
// SpeedAction and LaneChangeAction/LaneOffsetAction never clobber each other.
class ParametricMotionModel final : public IMotionModel {
public:
    ParametricMotionModel(EntityId entity,
                          const Transform3f& initial_pose,
                          double initial_speed_mps,
                          RationalTime refresh_period = RationalTime::FromRateHz(40));

    EntityId Entity() const override { return entity_; }
    MotionModelKind Kind() const override { return MotionModelKind::kParametric; }
    std::optional<RationalTime> NextUpdateTime() const override { return next_update_time_; }
    MotionSegment AdvanceTo(RationalTime t) override;
    ActionApplyResult ApplyAction(const ScenarioAction& action, RationalTime t) override;
    void CommitSolvedState(const Transform3f& pose,
                           const Vec3f& vel,
                           const Vec3f& /*ang_vel*/) override;
    SampledActorState SampleAt(RationalTime t, const StateSamplePolicy& policy) const override;
    bool SupportsSplitStep() const override { return true; }
    RationalTime UpdatePeriod() const override { return period_; }
    RationalTime LastCommitTime() const override { return last_commit_time_; }
    bool SetUpdatePeriod(RationalTime new_period, RationalTime handoff_time, double f_min_hz) override;
    uint64_t PeriodicUpdateCount() const override { return periodic_updates_; }
    uint64_t SplitStepCount() const override { return split_steps_; }

    ParametricMotionModelCheckpoint ExportCheckpointState() const;
    bool ImportCheckpointState(const ParametricMotionModelCheckpoint& cp);

private:
    struct LongSegment {
        RationalTime t0{};
        double s0 = 0.0;
        double v0 = 0.0;
        double v_target = 0.0;
        double duration_s = 0.0;
    };

    struct LatSegment {
        RationalTime t0{};
        double d0 = 0.0;
        double delta_m = 0.0;
        double duration_s = 0.0;
    };

    void EvalLongitudinalAt(RationalTime t, double& s_pos, double& v_long, double& a_long) const;
    void EvalLateralAt(RationalTime t, double& d_lat, double& v_lat, double& a_lat) const;
    void EvalParametricAt(RationalTime t, Transform3f& pose, Vec3f& vel, Vec3f& accel) const;

    EntityId entity_{};
    Vec3d base_pos_{};
    double base_yaw_ = 0.0;
    std::vector<LongSegment> long_segments_;
    std::vector<LatSegment> lat_segments_;
    RationalTime period_{};
    RationalTime last_commit_time_{};
    RationalTime next_update_time_{};
    uint64_t periodic_updates_ = 0;
    uint64_t split_steps_ = 0;
};

struct KinematicMotionModelCheckpoint {
    EntityId entity{};
    Transform3f pose = Transform3f::Identity();
    double yaw_rad = 0.0;
    double speed_mps = 0.0;
    double target_speed_mps = 0.0;
    double lateral_remaining_m = 0.0;
    double lateral_speed_mps = 0.0;
    Vec3f velocity{};
    Vec3f accel{};
    std::optional<ScenarioAction> pending_action;
    RationalTime pending_effective_time{};
    RationalTime period{};
    RationalTime last_commit_time{};
    RationalTime next_update_time{};
    RationalTime next_regular_grid_time{};
    bool allow_split_step = true;
    uint64_t periodic_updates = 0;
    uint64_t split_steps = 0;
};

// 4. KinematicMotionModel (simplified kinematic follower / lane-change; supports split-step)
class KinematicMotionModel final : public IMotionModel {
public:
    KinematicMotionModel(EntityId entity,
                         const Transform3f& initial_pose,
                         double initial_speed_mps,
                         RationalTime step_period = RationalTime::FromRateHz(40),
                         bool allow_split_step = true);

    EntityId Entity() const override { return entity_; }
    MotionModelKind Kind() const override { return MotionModelKind::kKinematic; }
    std::optional<RationalTime> NextUpdateTime() const override { return next_update_time_; }
    MotionSegment AdvanceTo(RationalTime t) override;
    ActionApplyResult ApplyAction(const ScenarioAction& action, RationalTime t) override;
    void CommitSolvedState(const Transform3f& pose,
                           const Vec3f& vel,
                           const Vec3f& /*ang_vel*/) override;
    SampledActorState SampleAt(RationalTime t, const StateSamplePolicy& policy) const override;
    bool SupportsSplitStep() const override { return allow_split_step_; }
    RationalTime UpdatePeriod() const override { return period_; }
    RationalTime LastCommitTime() const override { return last_commit_time_; }
    bool SetUpdatePeriod(RationalTime new_period, RationalTime handoff_time, double f_min_hz) override;
    uint64_t PeriodicUpdateCount() const override { return periodic_updates_; }
    uint64_t SplitStepCount() const override { return split_steps_; }

    KinematicMotionModelCheckpoint ExportCheckpointState() const;
    bool ImportCheckpointState(const KinematicMotionModelCheckpoint& cp);

private:
    bool ApplyActionPayload(const ScenarioAction& action, std::string* err_out = nullptr);

    EntityId entity_{};
    Transform3f pose_ = Transform3f::Identity();
    double yaw_rad_ = 0.0;
    double speed_mps_ = 0.0;
    double target_speed_mps_ = 0.0;
    double lateral_remaining_m_ = 0.0;
    double lateral_speed_mps_ = 0.0;
    Vec3f velocity_{};
    Vec3f accel_{};

    std::optional<ScenarioAction> pending_action_;
    RationalTime pending_effective_time_{};

    RationalTime period_{};
    RationalTime last_commit_time_{};
    RationalTime next_update_time_{};
    RationalTime next_regular_grid_time_{};
    bool allow_split_step_ = true;
    uint64_t periodic_updates_ = 0;
    uint64_t split_steps_ = 0;
};

// 5. DynamicMotionModel (wraps IVehicleDynamicsModel with fixed step)
class DynamicMotionModel final : public IMotionModel {
public:
    DynamicMotionModel(EntityId entity,
                       std::unique_ptr<IVehicleDynamicsModel> dynamics,
                       RationalTime step_period = RationalTime::FromRateHz(100));

    EntityId Entity() const override { return entity_; }
    MotionModelKind Kind() const override { return MotionModelKind::kDynamic; }
    std::optional<RationalTime> NextUpdateTime() const override { return next_update_time_; }
    MotionSegment AdvanceTo(RationalTime t) override;
    ActionApplyResult ApplyAction(const ScenarioAction& action, RationalTime t) override;
    void CommitSolvedState(const Transform3f& pose,
                           const Vec3f& vel,
                           const Vec3f& ang_vel) override;
    SampledActorState SampleAt(RationalTime t, const StateSamplePolicy& policy) const override;
    bool SupportsSplitStep() const override { return false; }
    RationalTime UpdatePeriod() const override { return period_; }
    RationalTime LastCommitTime() const override { return last_commit_time_; }
    bool SetUpdatePeriod(RationalTime new_period, RationalTime handoff_time, double f_min_hz) override;
    uint64_t PeriodicUpdateCount() const override { return periodic_updates_; }
    uint64_t SplitStepCount() const override { return 0; }

    void SetLatchedInput(const LatchedDomainValues& latched) { latched_ = latched; }
    IVehicleDynamicsModel* Dynamics() { return dynamics_.get(); }
    const IVehicleDynamicsModel* Dynamics() const { return dynamics_.get(); }

private:
    EntityId entity_{};
    std::unique_ptr<IVehicleDynamicsModel> dynamics_;
    LatchedDomainValues latched_{};
    RationalTime period_{};
    RationalTime last_commit_time_{};
    RationalTime next_update_time_{};
    uint64_t periodic_updates_ = 0;
};

// 6. ExternalMotionModel (fixed-step external model; Strategy 3 quantized boundary activation)
class ExternalMotionModel final : public IMotionModel {
public:
    ExternalMotionModel(EntityId entity,
                        const Transform3f& initial_pose,
                        const Vec3f& initial_velocity,
                        RationalTime fixed_step_period = RationalTime::FromRateHz(40));

    EntityId Entity() const override { return entity_; }
    MotionModelKind Kind() const override { return MotionModelKind::kExternal; }
    std::optional<RationalTime> NextUpdateTime() const override { return next_update_time_; }
    MotionSegment AdvanceTo(RationalTime t) override;
    ActionApplyResult ApplyAction(const ScenarioAction& action, RationalTime t) override;
    void CommitSolvedState(const Transform3f& pose,
                           const Vec3f& vel,
                           const Vec3f& /*ang_vel*/) override;
    SampledActorState SampleAt(RationalTime t, const StateSamplePolicy& policy) const override;
    bool SupportsSplitStep() const override { return false; }
    RationalTime UpdatePeriod() const override { return period_; }
    RationalTime LastCommitTime() const override { return last_commit_time_; }
    bool SetUpdatePeriod(RationalTime new_period, RationalTime handoff_time, double f_min_hz) override;
    uint64_t PeriodicUpdateCount() const override { return periodic_updates_; }
    uint64_t SplitStepCount() const override { return 0; }

    // External authoritative state push (checks gap <= 1/f_min externally via NpcLodManager).
    void PushExternalState(RationalTime t, const Transform3f& pose, const Vec3f& velocity);
    bool HasPendingAction() const { return pending_action_.has_value(); }

private:
    EntityId entity_{};
    Transform3f pose_ = Transform3f::Identity();
    Vec3f velocity_{};
    double lateral_remaining_m_ = 0.0;
    double lateral_speed_mps_ = 0.0;
    std::optional<ScenarioAction> pending_action_;
    RationalTime pending_effective_time_{};

    RationalTime period_{};
    RationalTime last_commit_time_{};
    RationalTime next_update_time_{};
    uint64_t periodic_updates_ = 0;
};

// ---------------------------------------------------------------------------
// Multi-Rate NPC LOD Manager
// ---------------------------------------------------------------------------

struct NpcLodProfile {
    EntityId actor_id{};
    double base_rate_hz = 40.0;
    std::vector<double> allowed_tiers_hz{40.0, 50.0, 100.0};
    double ttc_promote_s = 4.0;
    double ttc_demote_s = 6.0;
    double closing_speed_promote_mps = 12.0;
    double distance_promote_m = 25.0;
    double distance_demote_m = 45.0;
    RationalTime min_dwell_time = RationalTime::FromMilliseconds(500);
    bool locked_tier = false;
    bool is_static_parked = false;
    bool supports_handoff_reanchor = true;
};

struct ActorKinematicSummary {
    EntityId actor_id{};
    Vec3f position{};
    Vec3f velocity{};
    bool is_static = false;
    RationalTime last_commit_time{};
};

struct LodTransitionRecord {
    EntityId actor_id{};
    double from_hz = 0.0;
    double to_hz = 0.0;
    RationalTime transition_time{};
    RationalTime guaranteed_next_update{};
    std::string reason;
};

struct StateGapAlert {
    EntityId actor_id{};
    RationalTime prev_commit{};
    RationalTime next_commit{};
    double actual_gap_ms = 0.0;
    double max_allowed_gap_ms = 0.0;
};

struct NpcLodDistanceTiers {
    bool enabled = true;
    double close_range_m = 40.0;    // < close_range_m -> close_min_hz (default 40 Hz)
    double mid_range_m = 120.0;     // [close_range_m, mid_range_m) -> mid_min_hz (default 20 Hz)
    double close_min_hz = 40.0;
    double mid_min_hz = 20.0;
    double far_min_hz = 10.0;       // >= mid_range_m -> far_min_hz (default 10 Hz)
    double hysteresis_m = 10.0;     // Outward demotion hysteresis around tier boundaries
};

struct NpcLodActorCheckpoint {
    NpcLodProfile profile{};
    double current_rate_hz = 40.0;
    RationalTime last_transition_time{};
    bool has_transitioned = false;
};

struct NpcLodCheckpointState {
    double f_min_hz = 10.0;
    NpcLodDistanceTiers distance_tiers{};
    float spatial_cell_size_m = 45.0f;
    size_t max_transition_history = 4096u;
    uint64_t total_transitions_recorded = 0u;
    std::vector<NpcLodActorCheckpoint> actors;  // Sorted by actor_id
    std::vector<LodTransitionRecord> transitions;
    std::vector<StateGapAlert> gap_alerts;
};

class NpcLodManager {
public:
    // Default constructor enables distance-tiered minimum frequencies (40 / 20 / 10 Hz).
    NpcLodManager();
    // Explicit flat minimum frequency floor (backward compatible with legacy f_min_hz=40 Hz).
    explicit NpcLodManager(double f_min_hz, size_t max_transition_history = 4096);
    // Explicit distance-tiered configuration constructor.
    explicit NpcLodManager(const NpcLodDistanceTiers& tiers,
                           size_t max_transition_history = 4096);

    double FMinHz() const { return f_min_hz_; }
    double MaxAllowedGapMs() const { return 1000.0 / f_min_hz_; }

    void SetDistanceTiers(const NpcLodDistanceTiers& tiers);
    const NpcLodDistanceTiers& DistanceTiers() const { return distance_tiers_; }
    double MinRateHzForDistance(double distance_to_ego_m) const;

    void SetSpatialCellSizeM(float cell_size_m);
    float SpatialCellSizeM() const { return spatial_cell_size_m_; }

    void SetMaxTransitionHistory(size_t max_entries);
    size_t MaxTransitionHistory() const { return max_transition_history_; }
    uint64_t TotalTransitionCount() const { return total_transitions_recorded_; }

    // Load-time validation: rejects if ANY dynamic tier has rate_hz < f_min_hz_.
    SimErrorCode RegisterActor(const NpcLodProfile& profile, std::string* error_out = nullptr);

    // Activate a static parked vehicle into a dynamic tier immediately.
    bool ActivateStaticActor(EntityId actor_id, RationalTime activation_time,
                             double initial_rate_hz = 0.0);

    // Per-tick reusable actor kinematic cache so callers sample each actor at most once per tick
    // without building temporary std::map containers.
    void BeginTickCache(RationalTime tick_time);
    void CacheActorState(const ActorKinematicSummary& summary);
    const ActorKinematicSummary* FindCachedActorState(EntityId actor_id) const;
    RationalTime CachedTickTime() const { return cached_tick_time_; }
    std::vector<LodTransitionRecord> EvaluateRiskAndUpdateFromCache(
        RationalTime current_time,
        EntityId ego_id,
        std::map<EntityId, IMotionModel*>* models = nullptr);

    // Flat zero-map-allocation overload using reusable O(N) spatial hash grid.
    std::vector<LodTransitionRecord> EvaluateRiskAndUpdate(
        RationalTime current_time,
        EntityId ego_id,
        const std::vector<ActorKinematicSummary>& actors,
        std::map<EntityId, IMotionModel*>* models = nullptr);

    // Backward-compatible map overload forwarding directly into the flat O(N) spatial hash path.
    std::vector<LodTransitionRecord> EvaluateRiskAndUpdate(
        RationalTime current_time,
        EntityId ego_id,
        const std::map<EntityId, ActorKinematicSummary>& actors,
        std::map<EntityId, IMotionModel*>* models = nullptr);

    // Runtime check for missing external updates (gap > 1/f_min).
    std::optional<StateGapAlert> CheckCommitGap(EntityId actor_id,
                                                RationalTime prev_commit,
                                                RationalTime next_commit);

    double CurrentRateHz(EntityId actor_id) const;
    const std::vector<LodTransitionRecord>& TransitionLog() const { return transitions_; }
    const std::vector<StateGapAlert>& GapAlerts() const { return gap_alerts_; }

    // Complete deterministic checkpoint export/import.
    NpcLodCheckpointState ExportCheckpointState() const;
    bool ImportCheckpointState(const NpcLodCheckpointState& cp);

private:
    struct ActorLodState {
        NpcLodProfile profile{};
        double current_rate_hz = 40.0;
        RationalTime last_transition_time{};
        bool has_transitioned = false;
    };

    static constexpr uint32_t kSpatialHashTableSize = 4096u;
    static constexpr uint32_t kSpatialHashMask = kSpatialHashTableSize - 1u;
    static constexpr uint32_t kInvalidIndex = 0xFFFFFFFFu;

    void AppendTransition(const LodTransitionRecord& rec);
    void AppendGapAlert(const StateGapAlert& alert);
    std::vector<LodTransitionRecord> EvaluateRiskFlat(
        RationalTime current_time,
        EntityId ego_id,
        const std::vector<ActorKinematicSummary>& actors,
        std::map<EntityId, IMotionModel*>* models);

    double f_min_hz_ = 10.0;
    NpcLodDistanceTiers distance_tiers_{};
    float spatial_cell_size_m_ = 45.0f;
    size_t max_transition_history_ = 4096u;
    uint64_t total_transitions_recorded_ = 0u;

    struct ActorIdHash {
        size_t operator()(const EntityId& id) const noexcept {
            uint64_t h = (static_cast<uint64_t>(id.id) << 32) | static_cast<uint64_t>(id.generation);
            h ^= (h >> 33);
            h *= 0xff51afd7ed558ccdULL;
            h ^= (h >> 33);
            return static_cast<size_t>(h);
        }
    };

    std::unordered_map<EntityId, ActorLodState, ActorIdHash> actors_;
    std::vector<LodTransitionRecord> transitions_;
    std::vector<StateGapAlert> gap_alerts_;

    // Reusable per-tick flat buffers & O(1)-clear stamped spatial hash grid (zero per-tick allocs).
    RationalTime cached_tick_time_{};
    bool has_cached_tick_ = false;
    std::vector<ActorKinematicSummary> cached_actors_;
    std::vector<ActorKinematicSummary> scratch_actors_;
    std::vector<uint32_t> cell_heads_;
    std::vector<uint32_t> cell_stamps_;
    std::vector<uint32_t> actor_next_;
    std::vector<int32_t> actor_cell_x_;
    std::vector<int32_t> actor_cell_y_;
    uint32_t grid_stamp_ = 1u;
};

// ---------------------------------------------------------------------------
// OpenSCENARIO Condition / Trigger State Machine & Executor
// ---------------------------------------------------------------------------

enum class ComparisonRule : uint8_t {
    kEqualTo = 0,
    kGreaterThan = 1,
    kGreaterOrEqual = 2,
    kLessThan = 3,
    kLessOrEqual = 4,
    kNotEqualTo = 5,
};

enum class ConditionEdge : uint8_t {
    kRising = 0,
    kFalling = 1,
    kRisingOrFalling = 2,
    kNone = 3,
};

enum class ConditionKind : uint8_t {
    kSimulationTime = 0,
    kSpeed = 1,
    kRelativeDistance = 2,
    kTimeToCollision = 3,
    kCollision = 4,
    kStoryboardElementState = 5,
};

enum class RelativeDistanceType : uint8_t {
    kEuclidean = 0,
    kLongitudinal = 1,
    kLateral = 2,
};

enum class StoryboardElementState : uint8_t {
    kStandby = 0,
    kRunning = 1,
    kComplete = 2,
    kEndTransition = 3,
};

struct ScenarioCondition {
    std::string name;
    ConditionKind kind = ConditionKind::kSimulationTime;
    ComparisonRule rule = ComparisonRule::kGreaterOrEqual;
    ConditionEdge edge = ConditionEdge::kRising;
    RationalTime delay = RationalTime(0, 1);

    // Condition parameters
    double threshold = 0.0;
    EntityId entity{};
    EntityId target_entity{};
    RelativeDistanceType distance_type = RelativeDistanceType::kEuclidean;
    bool collision_check_interval = false;  // false = active now, true = occurred in interval
    std::string storyboard_element_name;
    StoryboardElementState expected_state = StoryboardElementState::kComplete;

    // Persistent evaluation history (updated even when AND/OR short-circuits!)
    bool first_eval_flag = true;
    bool last_raw_value = false;
    bool delay_pending = false;
    RationalTime delay_expire_time{};
    uint64_t eval_count = 0;

    // Same-timestamp cascade freeze cache for non-storyboard conditions.
    bool has_cached_eval_time = false;
    RationalTime cached_eval_time{};
    bool cached_eval_result = false;
};

struct ConditionGroup {
    std::string name{};
    std::vector<ScenarioCondition> conditions{};  // Combined with logical AND
};

struct ScenarioTrigger {
    std::string name;
    std::vector<ConditionGroup> groups;  // Combined with logical OR
    bool single_shot = true;
    bool fired_once = false;
    std::vector<ScenarioAction> actions;

    // Optional storyboard element whose Running -> Complete lifecycle is tracked
    // across the duration of this trigger's active actions.
    std::string completion_element_name;
};

struct ScenarioEvalContext {
    RationalTime current_time{};
    const StateSamplingService* sampling = nullptr;
    StateSamplePolicy sample_policy{};
    std::vector<CollisionEvent> active_collisions{};
    std::vector<CollisionEvent> interval_collisions{};
    const RoadNetwork* road = nullptr;
};

struct TriggerFireLogEntry {
    std::string trigger_name;
    RationalTime eval_time{};
    std::vector<ActionApplyResult> action_results;
};

struct ScenarioStepReport {
    SimErrorCode status = SimErrorCode::kOk;
    std::string error;
    RationalTime eval_time{};
    bool zero_progress_cascade_detected = false;
    uint32_t cascade_iterations = 0;
    std::vector<TriggerFireLogEntry> fired_triggers;
};

struct ScenarioConditionCheckpoint {
    bool first_eval_flag = true;
    bool last_raw_value = false;
    bool delay_pending = false;
    RationalTime delay_expire_time{};
    uint64_t eval_count = 0;
    bool has_cached_eval_time = false;
    RationalTime cached_eval_time{};
    bool cached_eval_result = false;
};

struct ScenarioTriggerCheckpoint {
    std::string name;
    bool fired_once = false;
    std::vector<std::vector<ScenarioConditionCheckpoint>> group_conditions;
};

struct PendingEventCompletionCheckpoint {
    std::string element_name;
    RationalTime complete_time{};
};

struct ScenarioExecutorCheckpointState {
    uint32_t max_cascade_depth = 32;
    std::vector<ScenarioTriggerCheckpoint> trigger_states;
    std::map<std::string, StoryboardElementState> storyboard_states;
    std::vector<PendingEventCompletionCheckpoint> pending_completions;
    std::vector<TriggerFireLogEntry> fire_history;
};

class ScenarioExecutor {
public:
    explicit ScenarioExecutor(uint32_t max_cascade_depth = 32);

    void AddTrigger(ScenarioTrigger trigger);
    void SetStoryboardElementState(const std::string& name, StoryboardElementState state);
    StoryboardElementState GetStoryboardElementState(const std::string& name) const;

    // Stage 06 evaluation: evaluates all triggers/conditions (updating every condition's
    // history without losing edges due to short-circuiting), detects zero-progress action
    // cascades, resolves runtime action targets, tracks action durations, and executes
    // actions on registered motion models using the configured strategy.
    ScenarioStepReport EvaluateStage06(const ScenarioEvalContext& ctx,
                                       std::map<EntityId, IMotionModel*>& models);

    // Helper for executing a single action on a motion model with explicit strategy logging.
    static ActionApplyResult DispatchActionToModel(const ScenarioAction& action,
                                                   RationalTime eval_time,
                                                   IMotionModel& model);

    const std::vector<ScenarioTrigger>& Triggers() const { return triggers_; }
    const std::vector<TriggerFireLogEntry>& FireHistory() const { return fire_history_; }

    // Complete deterministic checkpoint export/import (trigger states, edge/delay histories,
    // storyboard states, pending multi-second completions, and fire history).
    ScenarioExecutorCheckpointState ExportCheckpointState() const;
    bool ImportCheckpointState(const ScenarioExecutorCheckpointState& cp);

private:
    struct PendingEventCompletion {
        std::string element_name;
        RationalTime complete_time{};
    };

    ScenarioAction ResolveActionAtTriggerTime(
        const ScenarioAction& raw,
        const ScenarioEvalContext& ctx,
        const std::map<EntityId, IMotionModel*>& models) const;
    bool EvaluateRawCondition(const ScenarioCondition& cond,
                              const ScenarioEvalContext& ctx) const;
    bool EvaluateConditionWithHistory(ScenarioCondition& cond,
                                      const ScenarioEvalContext& ctx,
                                      bool is_cascade_pass);
    bool EvaluateTrigger(ScenarioTrigger& trigger,
                         const ScenarioEvalContext& ctx,
                         bool is_cascade_pass);
    std::string BuildCascadeSignature() const;

    uint32_t max_cascade_depth_ = 32;
    std::vector<ScenarioTrigger> triggers_;
    std::map<std::string, StoryboardElementState> storyboard_states_;
    std::vector<PendingEventCompletion> pending_completions_;
    std::vector<TriggerFireLogEntry> fire_history_;
};

}  // namespace gs
