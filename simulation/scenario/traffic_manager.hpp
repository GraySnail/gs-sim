#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "engine/core/math/math_types.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"
#include "simulation/road/road_network.hpp"
#include "simulation/scenario/scenario_executor.hpp"

namespace gs {

// ---------------------------------------------------------------------------
// IDM (Intelligent Driver Model) & MOBIL Tactical Lane-Change Parameters
// ---------------------------------------------------------------------------

struct IdmParams {
    double desired_speed_mps = 13.89;       // v0 (~50 km/h)
    double time_headway_s = 1.5;            // T
    double min_gap_m = 2.5;                 // s0 (bumper-to-bumper standstill gap)
    double max_accel_mps2 = 2.0;            // a
    double comfortable_decel_mps2 = 3.0;    // b
    double max_decel_mps2 = 8.0;            // hard braking clamp
    double delta_exp = 4.0;                 // free-road acceleration exponent
};

struct MobilParams {
    bool enabled = true;
    double politeness = 0.3;                // p
    double safe_decel_mps2 = 4.0;           // b_safe (max braking imposed on new follower)
    double accel_threshold_mps2 = 0.35;     // delta_a_th
    double bias_right_mps2 = 0.0;           // optional right-lane keep-right bias
    double lane_change_duration_s = 2.5;    // smooth lateral interpolation time
    double cooldown_s = 4.0;                // hysteresis after completing a lane change
    double min_speed_for_lc_mps = 1.5;      // suppress lane changes near standstill
};

// ---------------------------------------------------------------------------
// Per-NPC Traffic Configuration, Frenet State & External Obstacles
// ---------------------------------------------------------------------------

struct TrafficActorConfig {
    EntityId entity{};
    int64_t road_id = 0;
    int32_t lane_id = -1;
    double s_m = 0.0;
    double lateral_offset_m = 0.0;          // Signed offset in road t-frame relative to lane center
    double initial_speed_mps = 10.0;
    double vehicle_length_m = 4.6;
    double vehicle_width_m = 1.9;
    bool respect_signals = true;
    bool respect_junction_conflicts = true;
    bool use_road_speed_limit = true;
    double speed_limit_scale = 1.0;
    IdmParams idm{};
    MobilParams mobil{};
    std::vector<int64_t> route_road_ids;    // Optional explicit road sequence
};

struct TrafficActorState {
    EntityId entity{};
    int64_t road_id = 0;
    int32_t lane_section_index = 0;
    int32_t lane_id = -1;
    double s_m = 0.0;
    double lateral_offset_m = 0.0;          // Signed offset in road t-frame relative to lane center
    double speed_mps = 0.0;
    double accel_mps2 = 0.0;

    // MOBIL lane-change state
    bool lane_changing = false;
    int32_t source_lane_id = 0;
    int32_t target_lane_id = 0;
    double lane_change_progress = 0.0;      // [0, 1]
    double lane_change_start_lat_offset_m = 0.0;
    double lane_change_duration_s = 2.5;
    double lane_change_cooldown_s = 0.0;

    size_t route_cursor = 0;
    bool reached_road_end = false;
    bool waiting_at_signal = false;
    bool yielding_at_junction = false;

    Transform3f pose = Transform3f::Identity();
    Vec3f velocity{};
    Vec3f acceleration{};
    Vec3f angular_velocity{};
    RationalTime last_update_time{0, 1};
};

// External obstacle (e.g. Ego vehicle or scenario-controlled actor) visible to TrafficManager.
struct TrafficObstacle {
    EntityId entity{};
    Transform3f pose = Transform3f::Identity();
    Vec3f velocity{};
    double length_m = 4.6;
    double width_m = 1.9;

    // Optional pre-projected Frenet coordinates (auto-projected via RoadNetwork if road_id == 0).
    int64_t road_id = 0;
    int32_t lane_id = 0;
    double s_m = 0.0;
    double speed_mps = 0.0;
};

// ---------------------------------------------------------------------------
// Complete Checkpoint State for TrafficManager
// ---------------------------------------------------------------------------

struct TrafficActorCheckpoint {
    TrafficActorConfig config{};
    TrafficActorState state{};
    bool has_model_schedule = false;
    RationalTime model_period{1, 40};
    RationalTime model_last_commit_time{0, 1};
    RationalTime model_next_update_time{1, 40};
    uint64_t model_periodic_updates = 0;
    uint64_t model_split_steps = 0;
};

struct TrafficManagerCheckpointState {
    uint64_t rng_seed = 0;
    uint64_t rng_state = 0;
    uint64_t rng_calls = 0;
    RationalTime last_step_time{0, 1};
    std::vector<TrafficActorCheckpoint> actors;  // Sorted by EntityId
};

class OpenDriveTrafficMotionModel;

// ---------------------------------------------------------------------------
// TrafficManager: Autonomous OpenDRIVE Traffic Flow AI
//   - Curved OpenDRIVE Frenet lane following + road/junction transitions
//   - IDM longitudinal car-following (reacts to NPCs, Ego, and stop lines)
//   - MOBIL tactical lane-change with safety/politeness/hysteresis
//   - TrafficSignalController & JunctionRegistry conflict-zone yielding
//   - 100% deterministic & checkpointable
// ---------------------------------------------------------------------------

class TrafficManager {
public:
    explicit TrafficManager(const RoadNetwork* road_network = nullptr, uint64_t seed = 42);

    void SetRoadNetwork(const RoadNetwork* road_network);
    const RoadNetwork* GetRoadNetwork() const { return road_; }

    // Deterministic RNG seeding (bit-exact reproducible & checkpointable).
    void SetSeed(uint64_t seed);
    uint64_t Seed() const { return rng_seed_; }
    uint64_t RngState() const { return rng_state_; }
    uint64_t RngCallCount() const { return rng_calls_; }

    // Register / remove autonomous NPC vehicles.
    bool RegisterActor(const TrafficActorConfig& config, RationalTime initial_time = RationalTime(0, 1));
    bool RemoveActor(EntityId entity);
    bool HasActor(EntityId entity) const;
    size_t ActorCount() const { return actors_.size(); }
    void ClearActors();

    // Create an IMotionModel adapter bound to a registered TrafficManager actor.
    std::unique_ptr<OpenDriveTrafficMotionModel> CreateMotionModel(
        EntityId entity,
        RationalTime update_period = RationalTime::FromRateHz(40));

    // Register/update external vehicles (such as Ego) that traffic NPCs react to.
    void UpsertExternalObstacle(const TrafficObstacle& obstacle);
    void RemoveExternalObstacle(EntityId entity);
    void ClearExternalObstacles();

    // Advance a single actor to target timestamp t (used by OpenDriveTrafficMotionModel::AdvanceTo).
    MotionSegment AdvanceActorTo(EntityId entity, RationalTime t);

    // Advance all registered actors simultaneously to timestamp t using frozen start-of-step
    // neighbor states so update ordering never introduces asymmetry.
    std::vector<MotionSegment> StepAll(RationalTime t);

    // Apply scenario actions (SpeedAction / LaneChangeAction / TeleportAction) to an actor.
    ActionApplyResult ApplyAction(EntityId entity, const ScenarioAction& action, RationalTime t);

    // Commit post-collision physics state back into Frenet representation.
    void CommitSolvedState(EntityId entity,
                           const Transform3f& pose,
                           const Vec3f& vel,
                           const Vec3f& ang_vel);

    const TrafficActorState* FindActorState(EntityId entity) const;
    const TrafficActorConfig* FindActorConfig(EntityId entity) const;
    std::vector<EntityId> AllActorIds() const;

    // Pure static math helpers exposed for unit testing & reuse.
    static double ComputeIdmAcceleration(double speed_mps,
                                         double desired_speed_mps,
                                         bool has_leader,
                                         double net_gap_m,
                                         double leader_speed_mps,
                                         const IdmParams& params);

    // Complete deterministic checkpoint export/import.
    TrafficManagerCheckpointState ExportCheckpointState(
        const std::map<EntityId, const OpenDriveTrafficMotionModel*>* models = nullptr) const;
    bool ImportCheckpointState(
        const TrafficManagerCheckpointState& cp,
        std::map<EntityId, OpenDriveTrafficMotionModel*>* models = nullptr);

private:
    struct ManagedActor {
        TrafficActorConfig config{};
        TrafficActorState state{};
    };

    struct FrenetVehicleView {
        EntityId entity{};
        int64_t road_id = 0;
        int32_t lane_id = 0;
        int32_t secondary_lane_id = 0;  // Target lane during an active lane change
        double s_m = 0.0;
        double speed_mps = 0.0;
        double length_m = 4.6;
        Vec3f position_enu{};
        Vec3f velocity_enu{};
        IdmParams idm{};
        double desired_speed_mps = 13.89;
    };

    struct NeighborMatch {
        bool found = false;
        double net_gap_m = 1e9;
        double speed_mps = 0.0;
        EntityId entity{};
        IdmParams idm{};
        double desired_speed_mps = 13.89;
    };

    uint64_t NextRngU64();
    double EffectiveDesiredSpeed(const ManagedActor& actor) const;
    bool ComputeLanePose(const TrafficActorState& st,
                         Transform3f& pose_out,
                         Vec3f& vel_out,
                         Vec3f& ang_vel_out,
                         double lateral_vel_t_mps,
                         double* curvature_out = nullptr,
                         double* total_t_out = nullptr) const;
    void RefreshActorPoseFromFrenet(ManagedActor& actor, double lateral_vel_t_mps = 0.0);

    std::vector<FrenetVehicleView> BuildVehicleSnapshot() const;
    NeighborMatch FindLeaderInLane(EntityId self_id,
                                   int64_t road_id,
                                   int32_t lane_id,
                                   double self_s,
                                   double self_length,
                                   const std::vector<FrenetVehicleView>& views,
                                   double lookahead_m = 150.0) const;
    NeighborMatch FindFollowerInLane(EntityId self_id,
                                     int64_t road_id,
                                     int32_t lane_id,
                                     double self_s,
                                     double self_length,
                                     const std::vector<FrenetVehicleView>& views,
                                     double lookbehind_m = 120.0) const;

    std::optional<double> EvaluateSignalAndJunctionStopGap(
        const ManagedActor& actor,
        RationalTime eval_time,
        const std::vector<FrenetVehicleView>& views,
        bool* signal_waiting_out,
        bool* junction_yielding_out) const;

    void TryInitiateMobilLaneChange(ManagedActor& actor,
                                    double current_idm_accel,
                                    const NeighborMatch& cur_leader,
                                    const std::vector<FrenetVehicleView>& views);

    LaneKey SelectNextSuccessorLane(ManagedActor& actor,
                                    const std::vector<LaneKey>& successors);

    MotionSegment StepSingleActor(ManagedActor& actor,
                                  RationalTime t,
                                  const std::vector<FrenetVehicleView>& views);

    const RoadNetwork* road_ = nullptr;
    uint64_t rng_seed_ = 42;
    uint64_t rng_state_ = 0;
    uint64_t rng_calls_ = 0;
    RationalTime last_step_time_{0, 1};

    std::map<EntityId, ManagedActor> actors_;
    std::map<EntityId, TrafficObstacle> external_obstacles_;
};

// ---------------------------------------------------------------------------
// OpenDriveTrafficMotionModel: IMotionModel adapter for TrafficManager actors
// ---------------------------------------------------------------------------

class OpenDriveTrafficMotionModel final : public IMotionModel {
public:
    OpenDriveTrafficMotionModel(EntityId entity,
                                TrafficManager* manager,
                                RationalTime step_period = RationalTime::FromRateHz(40));

    EntityId Entity() const override { return entity_; }
    MotionModelKind Kind() const override { return MotionModelKind::kKinematic; }
    std::optional<RationalTime> NextUpdateTime() const override { return next_update_time_; }
    MotionSegment AdvanceTo(RationalTime t) override;
    ActionApplyResult ApplyAction(const ScenarioAction& action, RationalTime t) override;
    void CommitSolvedState(const Transform3f& pose,
                           const Vec3f& vel,
                           const Vec3f& ang_vel) override;
    SampledActorState SampleAt(RationalTime t, const StateSamplePolicy& policy) const override;
    bool SupportsSplitStep() const override { return true; }
    RationalTime UpdatePeriod() const override { return period_; }
    RationalTime LastCommitTime() const override { return last_commit_time_; }
    bool SetUpdatePeriod(RationalTime new_period,
                         RationalTime handoff_time,
                         double f_min_hz) override;
    uint64_t PeriodicUpdateCount() const override { return periodic_updates_; }
    uint64_t SplitStepCount() const override { return split_steps_; }

    // Schedule state accessors for deterministic checkpointing.
    void RestoreScheduleState(RationalTime period,
                              RationalTime last_commit_time,
                              RationalTime next_update_time,
                              uint64_t periodic_updates,
                              uint64_t split_steps);

private:
    EntityId entity_{};
    TrafficManager* manager_ = nullptr;
    RationalTime period_{1, 40};
    RationalTime last_commit_time_{0, 1};
    RationalTime next_update_time_{1, 40};
    uint64_t periodic_updates_ = 0;
    uint64_t split_steps_ = 0;
};

}  // namespace gs
