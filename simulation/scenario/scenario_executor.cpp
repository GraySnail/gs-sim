#include "simulation/scenario/scenario_executor.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>

namespace gs {

namespace {

bool CompareDouble(double lhs, double rhs, ComparisonRule rule) {
    constexpr double kEps = 1e-9;
    switch (rule) {
        case ComparisonRule::kEqualTo: return std::abs(lhs - rhs) <= kEps;
        case ComparisonRule::kGreaterThan: return lhs > rhs + kEps;
        case ComparisonRule::kGreaterOrEqual: return lhs >= rhs - kEps;
        case ComparisonRule::kLessThan: return lhs < rhs - kEps;
        case ComparisonRule::kLessOrEqual: return lhs <= rhs + kEps;
        case ComparisonRule::kNotEqualTo: return std::abs(lhs - rhs) > kEps;
    }
    return false;
}

StoryboardElementState ParseStoryboardState(const std::string& s) {
    if (s == "running") return StoryboardElementState::kRunning;
    if (s == "complete") return StoryboardElementState::kComplete;
    if (s == "endTransition") return StoryboardElementState::kEndTransition;
    return StoryboardElementState::kStandby;
}

double ExtractYawRad(const Transform3f& pose) {
    Vec3f fwd = pose.TransformDirection({1.0f, 0.0f, 0.0f});
    return std::atan2(static_cast<double>(fwd.y), static_cast<double>(fwd.x));
}

RationalTime PeriodFromHz(double hz) {
    int64_t scaled = static_cast<int64_t>(std::llround(hz * 1000.0));
    if (scaled <= 0) scaled = 1000;
    return RationalTime(1000, scaled);
}

// Compute smooth S-curve 0 -> 1 on u in [0, 1] and its derivative.
double SmoothStep5(double u) {
    u = std::clamp(u, 0.0, 1.0);
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u));
}

double SmoothStep5Deriv(double u) {
    if (u <= 0.0 || u >= 1.0) return 0.0;
    return 30.0 * u * u * (1.0 - u) * (1.0 - u);
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. StaticMotionModel
// ---------------------------------------------------------------------------

StaticMotionModel::StaticMotionModel(EntityId entity,
                                     const Transform3f& pose,
                                     RationalTime spawn_time)
    : entity_(entity), pose_(pose), last_commit_time_(spawn_time) {}

MotionSegment StaticMotionModel::AdvanceTo(RationalTime t) {
    MotionSegment seg;
    seg.entity = entity_;
    seg.t_start = last_commit_time_;
    seg.t_end = t;
    seg.pose_start = pose_;
    seg.pose_end = pose_;
    seg.has_analytic_eval = true;
    last_commit_time_ = t;
    ++update_count_;
    return seg;
}

ActionApplyResult StaticMotionModel::ApplyAction(const ScenarioAction& action, RationalTime t) {
    ActionApplyResult res;
    res.action_id = action.action_id;
    res.target_entity = entity_;
    res.requested_time = t;
    res.effective_time = t;
    res.strategy_used = ActionActivationStrategy::kAnalyticSegment;
    if (action.type == ScenarioActionType::kTeleportAction) {
        pose_ = action.teleport_pose;
        last_commit_time_ = t;
        res.accepted = true;
    } else {
        res.accepted = false;
        res.error = "StaticMotionModel only accepts TeleportAction";
    }
    return res;
}

SampledActorState StaticMotionModel::SampleAt(RationalTime t,
                                              const StateSamplePolicy& /*policy*/) const {
    SampledActorState out;
    out.entity = entity_;
    out.status = SampleStatus::kAvailable;
    out.eval_method = SampleEvalMethod::kAnalytic;
    out.target_time = t;
    out.source_time_start = last_commit_time_;
    out.source_time_end = last_commit_time_;
    out.pose = pose_;
    out.discrete_state.is_static = true;
    return out;
}

// ---------------------------------------------------------------------------
// 2. TrajectoryMotionModel
// ---------------------------------------------------------------------------

TrajectoryMotionModel::TrajectoryMotionModel(EntityId entity,
                                             std::vector<TrajectoryWaypoint> waypoints,
                                             RationalTime refresh_period)
    : entity_(entity), waypoints_(std::move(waypoints)), period_(refresh_period) {
    std::sort(waypoints_.begin(), waypoints_.end(),
              [](const TrajectoryWaypoint& a, const TrajectoryWaypoint& b) {
                  return a.time < b.time;
              });
    if (!waypoints_.empty()) {
        last_commit_time_ = waypoints_.front().time;
        last_pose_ = waypoints_.front().pose;
        last_vel_ = waypoints_.front().velocity;
    }
    next_update_time_ = last_commit_time_ + period_;
}

void TrajectoryMotionModel::EvalTrajectoryAt(RationalTime t, Transform3f& pose, Vec3f& vel) const {
    if (waypoints_.empty()) {
        pose = Transform3f::Identity();
        vel = Vec3f{};
        return;
    }
    if (t <= waypoints_.front().time) {
        pose = waypoints_.front().pose;
        vel = waypoints_.front().velocity;
        return;
    }
    if (t >= waypoints_.back().time) {
        const auto& last = waypoints_.back();
        double dt = (t - last.time).ToSecondsDouble();
        pose = last.pose;
        pose.translation = {
            static_cast<float>(last.pose.translation.x + last.velocity.x * dt),
            static_cast<float>(last.pose.translation.y + last.velocity.y * dt),
            static_cast<float>(last.pose.translation.z + last.velocity.z * dt),
        };
        vel = last.velocity;
        return;
    }

    for (size_t i = 0; i + 1 < waypoints_.size(); ++i) {
        const auto& a = waypoints_[i];
        const auto& b = waypoints_[i + 1];
        if (t >= a.time && t <= b.time) {
            double h = (b.time - a.time).ToSecondsDouble();
            double u = h > 1e-12 ? (t - a.time).ToSecondsDouble() / h : 0.0;
            pose.translation = StateSamplingService::InterpolatePositionHermite(
                a.pose.translation, a.velocity, b.pose.translation, b.velocity, h, u);
            pose.rotation = Quatf::Slerp(a.pose.rotation, b.pose.rotation, static_cast<float>(u));
            vel = StateSamplingService::InterpolateVelocityHermite(
                a.pose.translation, a.velocity, b.pose.translation, b.velocity, h, u);
            return;
        }
    }
}

MotionSegment TrajectoryMotionModel::AdvanceTo(RationalTime t) {
    Transform3f p0 = last_pose_;
    Vec3f v0 = last_vel_;
    Transform3f p1;
    Vec3f v1;
    EvalTrajectoryAt(t, p1, v1);

    MotionSegment seg;
    seg.entity = entity_;
    seg.t_start = last_commit_time_;
    seg.t_end = t;
    seg.pose_start = p0;
    seg.pose_end = p1;
    seg.vel_start = v0;
    seg.vel_end = v1;
    seg.has_analytic_eval = true;

    bool is_regular = (t == next_update_time_);
    last_commit_time_ = t;
    last_pose_ = p1;
    last_vel_ = v1;
    if (is_regular) {
        ++periodic_updates_;
        next_update_time_ = next_update_time_ + period_;
    } else {
        ++split_steps_;
        if (t >= next_update_time_) {
            next_update_time_ = t + period_;
        }
    }
    return seg;
}

ActionApplyResult TrajectoryMotionModel::ApplyAction(const ScenarioAction& action, RationalTime t) {
    ActionApplyResult res;
    res.action_id = action.action_id;
    res.target_entity = entity_;
    res.requested_time = t;
    res.effective_time = t;
    res.strategy_used = ActionActivationStrategy::kAnalyticSegment;
    res.quantization_lag_ms = 0.0;

    Transform3f cur_pose;
    Vec3f cur_vel;
    EvalTrajectoryAt(t, cur_pose, cur_vel);

    if (action.type == ScenarioActionType::kFollowTrajectoryAction && !action.waypoints.empty()) {
        // Trim future waypoints after t and splice new trajectory starting at exact t.
        std::vector<TrajectoryWaypoint> updated;
        for (const auto& wp : waypoints_) {
            if (wp.time < t) updated.push_back(wp);
        }
        updated.push_back(TrajectoryWaypoint{t, cur_pose, cur_vel});
        for (const auto& wp : action.waypoints) {
            if (wp.time > t) updated.push_back(wp);
        }
        waypoints_ = std::move(updated);
        res.accepted = true;
        res.authority_changed = true;
        return res;
    }

    if (action.type == ScenarioActionType::kLaneChangeAction ||
        action.type == ScenarioActionType::kLaneOffsetAction) {
        double dur = std::max(0.05, action.duration_s);
        int64_t dur_us = static_cast<int64_t>(std::llround(dur * 1e6));
        RationalTime t_end = t + RationalTime::FromMicroseconds(dur_us);

        double yaw = ExtractYawRad(cur_pose);
        Vec3f fwd{static_cast<float>(std::cos(yaw)), static_cast<float>(std::sin(yaw)), 0.0f};
        Vec3f left{static_cast<float>(-std::sin(yaw)), static_cast<float>(std::cos(yaw)), 0.0f};
        float speed = cur_vel.Length();

        Transform3f end_pose = cur_pose;
        end_pose.translation = cur_pose.translation +
                               fwd * static_cast<float>(speed * dur) +
                               left * static_cast<float>(action.target_lateral_offset_m);

        std::vector<TrajectoryWaypoint> updated;
        for (const auto& wp : waypoints_) {
            if (wp.time < t) updated.push_back(wp);
        }
        updated.push_back(TrajectoryWaypoint{t, cur_pose, cur_vel});
        updated.push_back(TrajectoryWaypoint{t_end, end_pose, cur_vel});
        waypoints_ = std::move(updated);
        res.accepted = true;
        res.authority_changed = true;
        return res;
    }

    res.accepted = false;
    res.error = "Unsupported action type for TrajectoryMotionModel";
    return res;
}

SampledActorState TrajectoryMotionModel::SampleAt(RationalTime t,
                                                  const StateSamplePolicy& /*policy*/) const {
    SampledActorState out;
    out.entity = entity_;
    out.status = SampleStatus::kAvailable;
    out.eval_method = SampleEvalMethod::kAnalytic;
    out.target_time = t;
    out.source_time_start = last_commit_time_;
    out.source_time_end = t;
    EvalTrajectoryAt(t, out.pose, out.velocity);
    return out;
}

bool TrajectoryMotionModel::SetUpdatePeriod(RationalTime new_period,
                                            RationalTime handoff_time,
                                            double f_min_hz) {
    if (new_period <= RationalTime(0, 1)) return false;
    double max_gap_s = 1.0 / f_min_hz;
    if (new_period.ToSecondsDouble() > max_gap_s + 1e-9) return false;
    period_ = new_period;
    RationalTime candidate = handoff_time + period_;
    RationalTime latest_allowed = last_commit_time_ + PeriodFromHz(f_min_hz);
    next_update_time_ = (candidate <= latest_allowed) ? candidate : latest_allowed;
    return true;
}

// ---------------------------------------------------------------------------
// 3. ParametricMotionModel
// ---------------------------------------------------------------------------

ParametricMotionModel::ParametricMotionModel(EntityId entity,
                                             const Transform3f& initial_pose,
                                             double initial_speed_mps,
                                             RationalTime refresh_period)
    : entity_(entity), period_(refresh_period) {
    ParametricSegment seg;
    seg.t0 = RationalTime(0, 1);
    seg.p0 = {initial_pose.translation.x, initial_pose.translation.y, initial_pose.translation.z};
    seg.yaw0 = ExtractYawRad(initial_pose);
    seg.v0 = initial_speed_mps;
    seg.v_target = initial_speed_mps;
    segments_.push_back(seg);
    last_commit_time_ = RationalTime(0, 1);
    next_update_time_ = period_;
}

void ParametricMotionModel::EvalParametricAt(RationalTime t,
                                             Transform3f& pose,
                                             Vec3f& vel,
                                             Vec3f& accel) const {
    const ParametricSegment* seg = &segments_.front();
    for (const auto& s : segments_) {
        if (s.t0 <= t) {
            seg = &s;
        } else {
            break;
        }
    }

    double dt = std::max(0.0, (t - seg->t0).ToSecondsDouble());
    double s_dist = 0.0;
    double v_cur = seg->v0;
    double a_long = 0.0;

    if (seg->speed_duration_s > 1e-9) {
        double a = (seg->v_target - seg->v0) / seg->speed_duration_s;
        if (dt <= seg->speed_duration_s) {
            s_dist = seg->v0 * dt + 0.5 * a * dt * dt;
            v_cur = seg->v0 + a * dt;
            a_long = a;
        } else {
            double t1 = seg->speed_duration_s;
            s_dist = seg->v0 * t1 + 0.5 * a * t1 * t1 + seg->v_target * (dt - t1);
            v_cur = seg->v_target;
            a_long = 0.0;
        }
    } else {
        v_cur = seg->v_target;
        s_dist = v_cur * dt;
    }

    double lat_offset = 0.0;
    double v_lat = 0.0;
    if (std::abs(seg->lat_delta_m) > 1e-9 && seg->lat_duration_s > 1e-9) {
        double u = std::clamp(dt / seg->lat_duration_s, 0.0, 1.0);
        lat_offset = seg->lat_delta_m * SmoothStep5(u);
        v_lat = (seg->lat_delta_m / seg->lat_duration_s) * SmoothStep5Deriv(u);
    }

    double c = std::cos(seg->yaw0);
    double s = std::sin(seg->yaw0);
    double px = seg->p0.x + s_dist * c - lat_offset * s;
    double py = seg->p0.y + s_dist * s + lat_offset * c;
    double pz = seg->p0.z;

    double vx = v_cur * c - v_lat * s;
    double vy = v_cur * s + v_lat * c;
    double yaw = (std::hypot(vx, vy) > 1e-4) ? std::atan2(vy, vx) : seg->yaw0;

    pose.translation = {static_cast<float>(px), static_cast<float>(py), static_cast<float>(pz)};
    pose.rotation = Quatf::FromEulerZYX(0.0f, 0.0f, static_cast<float>(yaw));
    vel = {static_cast<float>(vx), static_cast<float>(vy), 0.0f};
    accel = {static_cast<float>(a_long * c), static_cast<float>(a_long * s), 0.0f};
}

MotionSegment ParametricMotionModel::AdvanceTo(RationalTime t) {
    Transform3f p0, p1;
    Vec3f v0, v1, a0, a1;
    EvalParametricAt(last_commit_time_, p0, v0, a0);
    EvalParametricAt(t, p1, v1, a1);

    MotionSegment seg;
    seg.entity = entity_;
    seg.t_start = last_commit_time_;
    seg.t_end = t;
    seg.pose_start = p0;
    seg.pose_end = p1;
    seg.vel_start = v0;
    seg.vel_end = v1;
    seg.accel = a1;
    seg.has_analytic_eval = true;

    bool is_regular = (t == next_update_time_);
    last_commit_time_ = t;
    if (is_regular) {
        ++periodic_updates_;
        next_update_time_ = next_update_time_ + period_;
    } else {
        ++split_steps_;
        if (t >= next_update_time_) {
            next_update_time_ = t + period_;
        }
    }
    return seg;
}

ActionApplyResult ParametricMotionModel::ApplyAction(const ScenarioAction& action, RationalTime t) {
    ActionApplyResult res;
    res.action_id = action.action_id;
    res.target_entity = entity_;
    res.requested_time = t;
    res.effective_time = t;
    res.strategy_used = ActionActivationStrategy::kAnalyticSegment;
    res.quantization_lag_ms = 0.0;

    Transform3f cur_pose;
    Vec3f cur_vel, cur_acc;
    EvalParametricAt(t, cur_pose, cur_vel, cur_acc);

    ParametricSegment next_seg;
    next_seg.t0 = t;
    next_seg.p0 = {cur_pose.translation.x, cur_pose.translation.y, cur_pose.translation.z};
    next_seg.yaw0 = ExtractYawRad(cur_pose);
    next_seg.v0 = cur_vel.Length();
    next_seg.v_target = next_seg.v0;

    if (action.type == ScenarioActionType::kSpeedAction) {
        next_seg.v_target = action.target_speed_mps;
        next_seg.speed_duration_s = std::max(0.0, action.duration_s);
        segments_.push_back(next_seg);
        res.accepted = true;
        return res;
    }
    if (action.type == ScenarioActionType::kLaneChangeAction ||
        action.type == ScenarioActionType::kLaneOffsetAction) {
        next_seg.lat_delta_m = action.target_lateral_offset_m;
        next_seg.lat_duration_s = std::max(0.05, action.duration_s);
        segments_.push_back(next_seg);
        res.accepted = true;
        return res;
    }

    res.accepted = false;
    res.error = "Unsupported action for ParametricMotionModel";
    return res;
}

SampledActorState ParametricMotionModel::SampleAt(RationalTime t,
                                                  const StateSamplePolicy& /*policy*/) const {
    SampledActorState out;
    out.entity = entity_;
    out.status = SampleStatus::kAvailable;
    out.eval_method = SampleEvalMethod::kAnalytic;
    out.target_time = t;
    out.source_time_start = last_commit_time_;
    out.source_time_end = t;
    EvalParametricAt(t, out.pose, out.velocity, out.acceleration);
    return out;
}

bool ParametricMotionModel::SetUpdatePeriod(RationalTime new_period,
                                            RationalTime handoff_time,
                                            double f_min_hz) {
    if (new_period <= RationalTime(0, 1)) return false;
    if (new_period.ToSecondsDouble() > (1.0 / f_min_hz) + 1e-9) return false;
    period_ = new_period;
    RationalTime candidate = handoff_time + period_;
    RationalTime latest_allowed = last_commit_time_ + PeriodFromHz(f_min_hz);
    next_update_time_ = (candidate <= latest_allowed) ? candidate : latest_allowed;
    return true;
}

// ---------------------------------------------------------------------------
// 4. KinematicMotionModel (supports Strategy 2 split-step preserving regular grid)
// ---------------------------------------------------------------------------

KinematicMotionModel::KinematicMotionModel(EntityId entity,
                                           const Transform3f& initial_pose,
                                           double initial_speed_mps,
                                           RationalTime step_period,
                                           bool allow_split_step)
    : entity_(entity),
      pose_(initial_pose),
      yaw_rad_(ExtractYawRad(initial_pose)),
      speed_mps_(initial_speed_mps),
      target_speed_mps_(initial_speed_mps),
      period_(step_period),
      last_commit_time_(0, 1),
      next_update_time_(step_period),
      next_regular_grid_time_(step_period),
      allow_split_step_(allow_split_step) {
    velocity_ = {
        static_cast<float>(speed_mps_ * std::cos(yaw_rad_)),
        static_cast<float>(speed_mps_ * std::sin(yaw_rad_)),
        0.0f,
    };
}

MotionSegment KinematicMotionModel::AdvanceTo(RationalTime t) {
    double dt = std::max(0.0, (t - last_commit_time_).ToSecondsDouble());
    Transform3f pose_start = pose_;
    Vec3f vel_start = velocity_;

    // Proportional speed tracking + lateral lane change execution.
    double max_a = 3.0;
    double dv = std::clamp(target_speed_mps_ - speed_mps_, -max_a * dt, max_a * dt);
    double v_mid = speed_mps_ + 0.5 * dv;
    double a_long = dt > 1e-9 ? dv / dt : 0.0;
    speed_mps_ += dv;

    double d_lat = 0.0;
    double v_lat = 0.0;
    if (std::abs(lateral_remaining_m_) > 1e-6 && std::abs(lateral_speed_mps_) > 1e-6) {
        double max_step = std::abs(lateral_speed_mps_) * dt;
        double step = std::min(std::abs(lateral_remaining_m_), max_step);
        d_lat = (lateral_remaining_m_ > 0.0) ? step : -step;
        lateral_remaining_m_ -= d_lat;
        v_lat = dt > 1e-9 ? d_lat / dt : 0.0;
    }

    double c = std::cos(yaw_rad_);
    double s = std::sin(yaw_rad_);
    pose_.translation = {
        static_cast<float>(pose_start.translation.x + v_mid * dt * c - d_lat * s),
        static_cast<float>(pose_start.translation.y + v_mid * dt * s + d_lat * c),
        pose_start.translation.z,
    };
    velocity_ = {
        static_cast<float>(speed_mps_ * c - v_lat * s),
        static_cast<float>(speed_mps_ * s + v_lat * c),
        0.0f,
    };
    accel_ = {static_cast<float>(a_long * c), static_cast<float>(a_long * s), 0.0f};

    MotionSegment seg;
    seg.entity = entity_;
    seg.t_start = last_commit_time_;
    seg.t_end = t;
    seg.pose_start = pose_start;
    seg.pose_end = pose_;
    seg.vel_start = vel_start;
    seg.vel_end = velocity_;
    seg.accel = accel_;
    seg.has_analytic_eval = false;

    bool is_regular = (t == next_regular_grid_time_);
    last_commit_time_ = t;
    if (is_regular) {
        ++periodic_updates_;
        next_regular_grid_time_ = next_regular_grid_time_ + period_;
        next_update_time_ = next_regular_grid_time_;
    } else {
        ++split_steps_;
        // Preserve the original next regular grid point (e.g. 125 ms after 120 ms split-step)!
        if (t < next_regular_grid_time_) {
            next_update_time_ = next_regular_grid_time_;
        } else {
            next_regular_grid_time_ = t + period_;
            next_update_time_ = next_regular_grid_time_;
        }
    }
    return seg;
}

ActionApplyResult KinematicMotionModel::ApplyAction(const ScenarioAction& action, RationalTime t) {
    ActionApplyResult res;
    res.action_id = action.action_id;
    res.target_entity = entity_;
    res.requested_time = t;

    // Strategy 2: Split-step to exact t when allowed, keeping next regular grid time.
    if (allow_split_step_ && t > last_commit_time_ && t < next_regular_grid_time_) {
        AdvanceTo(t);
        res.strategy_used = ActionActivationStrategy::kSplitStep;
        res.effective_time = t;
        res.quantization_lag_ms = 0.0;
    } else {
        res.strategy_used = ActionActivationStrategy::kSplitStep;
        res.effective_time = t;
        res.quantization_lag_ms = 0.0;
    }

    if (action.type == ScenarioActionType::kSpeedAction) {
        target_speed_mps_ = action.target_speed_mps;
        res.accepted = true;
    } else if (action.type == ScenarioActionType::kLaneChangeAction ||
               action.type == ScenarioActionType::kLaneOffsetAction) {
        lateral_remaining_m_ = action.target_lateral_offset_m;
        double dur = std::max(0.05, action.duration_s);
        lateral_speed_mps_ = std::abs(action.target_lateral_offset_m) / dur;
        res.accepted = true;
    } else if (action.type == ScenarioActionType::kTeleportAction) {
        pose_ = action.teleport_pose;
        yaw_rad_ = ExtractYawRad(pose_);
        res.accepted = true;
    } else {
        res.accepted = false;
        res.error = "Unsupported action for KinematicMotionModel";
    }
    return res;
}

SampledActorState KinematicMotionModel::SampleAt(RationalTime t,
                                                 const StateSamplePolicy& policy) const {
    SampledActorState out;
    out.entity = entity_;
    out.target_time = t;
    out.source_time_start = last_commit_time_;
    out.source_time_end = last_commit_time_;

    if (t == last_commit_time_) {
        out.status = SampleStatus::kAvailable;
        out.eval_method = SampleEvalMethod::kExactCommit;
        out.pose = pose_;
        out.velocity = velocity_;
        out.acceleration = accel_;
        return out;
    }
    if (t > last_commit_time_) {
        if (policy.mode == StateSamplingMode::kExtrapolate) {
            double dt = (t - last_commit_time_).ToSecondsDouble();
            double dt_ms = dt * 1000.0;
            out.extrapolation_horizon_ms = dt_ms;
            if (dt_ms > policy.max_horizon_ms + 1e-9) {
                out.status = SampleStatus::kUnavailable;
                out.failure_reason = "extrapolation_exceeds_max_horizon";
                return out;
            }
            out.status = SampleStatus::kAvailable;
            out.eval_method = SampleEvalMethod::kConstVelExtrap;
            out.pose = pose_;
            out.pose.translation = pose_.translation + velocity_ * static_cast<float>(dt);
            out.velocity = velocity_;
            return out;
        }
        out.status = SampleStatus::kWaitingForFutureState;
        out.failure_reason = "waiting_for_future_kinematic_step";
        return out;
    }
    out.status = SampleStatus::kUnavailable;
    out.failure_reason = "past_time_not_stored_in_model";
    return out;
}

bool KinematicMotionModel::SetUpdatePeriod(RationalTime new_period,
                                           RationalTime handoff_time,
                                           double f_min_hz) {
    if (new_period <= RationalTime(0, 1)) return false;
    if (new_period.ToSecondsDouble() > (1.0 / f_min_hz) + 1e-9) return false;
    period_ = new_period;
    RationalTime candidate = handoff_time + period_;
    RationalTime latest_allowed = last_commit_time_ + PeriodFromHz(f_min_hz);
    next_regular_grid_time_ = (candidate <= latest_allowed) ? candidate : latest_allowed;
    next_update_time_ = next_regular_grid_time_;
    return true;
}

// ---------------------------------------------------------------------------
// 5. DynamicMotionModel
// ---------------------------------------------------------------------------

DynamicMotionModel::DynamicMotionModel(EntityId entity,
                                       std::unique_ptr<IVehicleDynamicsModel> dynamics,
                                       RationalTime step_period)
    : entity_(entity),
      dynamics_(std::move(dynamics)),
      period_(step_period),
      last_commit_time_(0, 1),
      next_update_time_(step_period) {}

MotionSegment DynamicMotionModel::AdvanceTo(RationalTime t) {
    MotionSegment seg = dynamics_->Step(last_commit_time_, t, latched_, nullptr);
    last_commit_time_ = t;
    next_update_time_ = t + period_;
    ++periodic_updates_;
    return seg;
}

ActionApplyResult DynamicMotionModel::ApplyAction(const ScenarioAction& action, RationalTime t) {
    ActionApplyResult res;
    res.action_id = action.action_id;
    res.target_entity = entity_;
    res.requested_time = t;
    res.effective_time = next_update_time_;
    res.strategy_used = ActionActivationStrategy::kFixedStepQuantized;
    res.quantization_lag_ms = std::max(0.0, (next_update_time_ - t).ToSecondsDouble() * 1000.0);
    res.exceeds_tolerance = res.quantization_lag_ms > action.max_allowed_quantization_lag_ms;

    if (action.type == ScenarioActionType::kSpeedAction) {
        double cur_speed = dynamics_->State().speed_mps;
        double dur = std::max(0.1, action.duration_s);
        latched_.has_longitudinal = true;
        latched_.longitudinal_mode = LongitudinalMode::kTargetAccelMps2;
        latched_.target_accel_mps2 = static_cast<float>((action.target_speed_mps - cur_speed) / dur);
        latched_.longitudinal_audit_id += 1;
        latched_.longitudinal_latch_time = next_update_time_;
        res.accepted = true;
    } else {
        res.accepted = false;
        res.error = "DynamicMotionModel expects vehicle control inputs or SpeedAction";
    }
    return res;
}

SampledActorState DynamicMotionModel::SampleAt(RationalTime t,
                                               const StateSamplePolicy& policy) const {
    SampledActorState out;
    out.entity = entity_;
    out.target_time = t;
    out.source_time_start = last_commit_time_;
    out.source_time_end = last_commit_time_;

    const auto& st = dynamics_->State();
    if (t == last_commit_time_) {
        out.status = SampleStatus::kAvailable;
        out.eval_method = SampleEvalMethod::kExactCommit;
        out.pose = st.pose_enu;
        out.velocity = st.velocity_enu;
        out.acceleration = st.acceleration_enu;
        out.angular_velocity = st.angular_velocity_radps;
        out.steering_angle_rad = st.front_axle_angle_rad;
        out.cumulative_wheel_angle_rad = st.cumulative_wheel_angle_rad;
        return out;
    }
    if (t > last_commit_time_ && policy.mode == StateSamplingMode::kExtrapolate) {
        double dt = (t - last_commit_time_).ToSecondsDouble();
        double dt_ms = dt * 1000.0;
        out.extrapolation_horizon_ms = dt_ms;
        if (dt_ms > policy.max_horizon_ms + 1e-9) {
            out.status = SampleStatus::kUnavailable;
            out.failure_reason = "extrapolation_exceeds_max_horizon";
            return out;
        }
        out.status = SampleStatus::kAvailable;
        out.eval_method = SampleEvalMethod::kConstVelExtrap;
        out.pose = st.pose_enu;
        out.pose.translation = st.pose_enu.translation + st.velocity_enu * static_cast<float>(dt);
        out.velocity = st.velocity_enu;
        return out;
    }
    out.status = t > last_commit_time_ ? SampleStatus::kWaitingForFutureState
                                       : SampleStatus::kUnavailable;
    out.failure_reason = "dynamic_model_point_only";
    return out;
}

bool DynamicMotionModel::SetUpdatePeriod(RationalTime new_period,
                                         RationalTime /*handoff_time*/,
                                         double f_min_hz) {
    // Fixed-step dynamic model only allows switching if next boundary stays within 1/f_min.
    if (new_period <= RationalTime(0, 1)) return false;
    if (new_period.ToSecondsDouble() > (1.0 / f_min_hz) + 1e-9) return false;
    if ((last_commit_time_ + new_period - last_commit_time_).ToSecondsDouble() >
        (1.0 / f_min_hz) + 1e-9) {
        return false;
    }
    period_ = new_period;
    next_update_time_ = last_commit_time_ + period_;
    return true;
}

// ---------------------------------------------------------------------------
// 6. ExternalMotionModel (Strategy 3: Fixed-step quantized latch)
// ---------------------------------------------------------------------------

ExternalMotionModel::ExternalMotionModel(EntityId entity,
                                         const Transform3f& initial_pose,
                                         const Vec3f& initial_velocity,
                                         RationalTime fixed_step_period)
    : entity_(entity),
      pose_(initial_pose),
      velocity_(initial_velocity),
      period_(fixed_step_period),
      last_commit_time_(0, 1),
      next_update_time_(fixed_step_period) {}

MotionSegment ExternalMotionModel::AdvanceTo(RationalTime t) {
    double dt = std::max(0.0, (t - last_commit_time_).ToSecondsDouble());
    Transform3f p0 = pose_;
    Vec3f v0 = velocity_;

    // Integrate previous interval BEFORE applying new action at boundary t.
    double d_lat = 0.0;
    if (std::abs(lateral_remaining_m_) > 1e-6 && std::abs(lateral_speed_mps_) > 1e-6) {
        double step = std::min(std::abs(lateral_remaining_m_), std::abs(lateral_speed_mps_) * dt);
        d_lat = lateral_remaining_m_ > 0.0 ? step : -step;
        lateral_remaining_m_ -= d_lat;
    }

    pose_.translation = {
        static_cast<float>(p0.translation.x + velocity_.x * dt),
        static_cast<float>(p0.translation.y + velocity_.y * dt + d_lat),
        static_cast<float>(p0.translation.z + velocity_.z * dt),
    };

    // Latch any pending quantized action whose effective boundary <= t.
    if (pending_action_.has_value() && pending_effective_time_ <= t) {
        const auto& act = *pending_action_;
        if (act.type == ScenarioActionType::kLaneChangeAction ||
            act.type == ScenarioActionType::kLaneOffsetAction) {
            lateral_remaining_m_ = act.target_lateral_offset_m;
            lateral_speed_mps_ = std::abs(act.target_lateral_offset_m) / std::max(0.05, act.duration_s);
        } else if (act.type == ScenarioActionType::kSpeedAction) {
            float cur = velocity_.Length();
            Vec3f dir = cur > 1e-5f ? velocity_ / cur : Vec3f{1.0f, 0.0f, 0.0f};
            velocity_ = dir * static_cast<float>(act.target_speed_mps);
        }
        pending_action_.reset();
    }

    MotionSegment seg;
    seg.entity = entity_;
    seg.t_start = last_commit_time_;
    seg.t_end = t;
    seg.pose_start = p0;
    seg.pose_end = pose_;
    seg.vel_start = v0;
    seg.vel_end = velocity_;
    seg.has_analytic_eval = false;

    last_commit_time_ = t;
    next_update_time_ = t + period_;
    ++periodic_updates_;
    return seg;
}

ActionApplyResult ExternalMotionModel::ApplyAction(const ScenarioAction& action, RationalTime t) {
    ActionApplyResult res;
    res.action_id = action.action_id;
    res.target_entity = entity_;
    res.requested_time = t;
    res.strategy_used = ActionActivationStrategy::kFixedStepQuantized;

    // External fixed-step model latches only at its next regular boundary (e.g. 125 ms for 120 ms request).
    RationalTime eff = (t <= last_commit_time_) ? last_commit_time_
                                                : (t == next_update_time_ ? t : next_update_time_);
    double lag_ms = std::max(0.0, (eff - t).ToSecondsDouble() * 1000.0);
    res.effective_time = eff;
    res.quantization_lag_ms = lag_ms;
    res.exceeds_tolerance = lag_ms > action.max_allowed_quantization_lag_ms + 1e-9;
    res.accepted = true;
    if (res.exceeds_tolerance) {
        res.error = "Fixed-step quantization lag exceeds test tolerance";
    }

    pending_action_ = action;
    pending_effective_time_ = eff;
    return res;
}

void ExternalMotionModel::PushExternalState(RationalTime t,
                                            const Transform3f& pose,
                                            const Vec3f& velocity) {
    pose_ = pose;
    velocity_ = velocity;
    last_commit_time_ = t;
    next_update_time_ = t + period_;
    ++periodic_updates_;
}

SampledActorState ExternalMotionModel::SampleAt(RationalTime t,
                                                const StateSamplePolicy& policy) const {
    SampledActorState out;
    out.entity = entity_;
    out.target_time = t;
    out.source_time_start = last_commit_time_;
    out.source_time_end = last_commit_time_;
    if (t == last_commit_time_) {
        out.status = SampleStatus::kAvailable;
        out.eval_method = SampleEvalMethod::kExactCommit;
        out.pose = pose_;
        out.velocity = velocity_;
        return out;
    }
    if (t > last_commit_time_ && policy.mode == StateSamplingMode::kExtrapolate) {
        double dt = (t - last_commit_time_).ToSecondsDouble();
        double dt_ms = dt * 1000.0;
        out.extrapolation_horizon_ms = dt_ms;
        if (dt_ms > policy.max_horizon_ms + 1e-9) {
            out.status = SampleStatus::kUnavailable;
            out.failure_reason = "extrapolation_exceeds_max_horizon";
            return out;
        }
        out.status = SampleStatus::kAvailable;
        out.eval_method = SampleEvalMethod::kConstVelExtrap;
        out.pose = pose_;
        out.pose.translation = pose_.translation + velocity_ * static_cast<float>(dt);
        out.velocity = velocity_;
        return out;
    }
    out.status = t > last_commit_time_ ? SampleStatus::kWaitingForFutureState
                                       : SampleStatus::kUnavailable;
    out.failure_reason = "external_model_point_only";
    return out;
}

bool ExternalMotionModel::SetUpdatePeriod(RationalTime new_period,
                                          RationalTime handoff_time,
                                          double f_min_hz) {
    // Fixed-step external model rejects transitions that violate 1/f_min handoff gap.
    if (new_period <= RationalTime(0, 1)) return false;
    if (new_period.ToSecondsDouble() > (1.0 / f_min_hz) + 1e-9) return false;
    RationalTime next_t = handoff_time + new_period;
    if ((next_t - last_commit_time_).ToSecondsDouble() > (1.0 / f_min_hz) + 1e-9) {
        return false;
    }
    period_ = new_period;
    next_update_time_ = next_t;
    return true;
}

// ---------------------------------------------------------------------------
// Multi-Rate NPC LOD Manager
// ---------------------------------------------------------------------------

NpcLodManager::NpcLodManager(double f_min_hz)
    : f_min_hz_(std::max(1.0, f_min_hz)) {}

SimErrorCode NpcLodManager::RegisterActor(const NpcLodProfile& profile, std::string* error_out) {
    if (!profile.actor_id.IsValid()) {
        if (error_out) *error_out = "Invalid actor_id for NPC LOD profile";
        return SimErrorCode::kInvalidArgument;
    }

    if (!profile.is_static_parked) {
        if (profile.base_rate_hz < f_min_hz_ - 1e-9) {
            if (error_out) {
                *error_out = "NPC base_rate_hz is below configured f_min_hz (" +
                             std::to_string(f_min_hz_) + " Hz)";
            }
            return SimErrorCode::kInvalidFrequency;
        }
        if (profile.allowed_tiers_hz.empty()) {
            if (error_out) *error_out = "Dynamic NPC profile must list at least one tier";
            return SimErrorCode::kInvalidFrequency;
        }
        for (double tier_hz : profile.allowed_tiers_hz) {
            if (tier_hz < f_min_hz_ - 1e-9) {
                if (error_out) {
                    *error_out = "Dynamic NPC tier " + std::to_string(tier_hz) +
                                 " Hz is below f_min " + std::to_string(f_min_hz_) + " Hz";
                }
                return SimErrorCode::kInvalidFrequency;
            }
        }
    }

    ActorLodState st;
    st.profile = profile;
    std::sort(st.profile.allowed_tiers_hz.begin(), st.profile.allowed_tiers_hz.end());
    st.current_rate_hz = profile.is_static_parked ? 0.0 : profile.base_rate_hz;
    actors_[profile.actor_id] = std::move(st);
    return SimErrorCode::kOk;
}

bool NpcLodManager::ActivateStaticActor(EntityId actor_id,
                                        RationalTime activation_time,
                                        double initial_rate_hz) {
    auto it = actors_.find(actor_id);
    if (it == actors_.end()) return false;
    auto& st = it->second;
    double target_hz = initial_rate_hz > 0.0 ? initial_rate_hz : st.profile.base_rate_hz;
    if (target_hz < f_min_hz_ - 1e-9) return false;

    double prev_hz = st.current_rate_hz;
    st.profile.is_static_parked = false;
    st.current_rate_hz = target_hz;
    st.last_transition_time = activation_time;
    st.has_transitioned = true;
    transitions_.push_back(LodTransitionRecord{
        actor_id, prev_hz, target_hz, activation_time,
        activation_time + PeriodFromHz(target_hz), "static_actor_activated"});
    return true;
}

std::vector<LodTransitionRecord> NpcLodManager::EvaluateRiskAndUpdate(
    RationalTime current_time,
    EntityId ego_id,
    const std::map<EntityId, ActorKinematicSummary>& actors,
    std::map<EntityId, IMotionModel*>* models) {
    std::vector<LodTransitionRecord> step_transitions;

    auto ego_it = actors.find(ego_id);
    if (ego_it == actors.end()) return step_transitions;
    const auto& ego = ego_it->second;

    for (auto& kv : actors_) {
        EntityId aid = kv.first;
        if (aid == ego_id) continue;
        auto& st = kv.second;
        if (st.profile.locked_tier || st.profile.is_static_parked) continue;

        auto ait = actors.find(aid);
        if (ait == actors.end() || ait->second.is_static) continue;
        const auto& npc = ait->second;

        Vec3f rel_pos = npc.position - ego.position;
        double dist = rel_pos.Length();
        Vec3f rel_vel = ego.velocity - npc.velocity;  // Positive along rel_pos => closing!
        double closing_speed = dist > 1e-4 ? (rel_vel.Dot(rel_pos) / dist) : 0.0;
        double ttc = closing_speed > 1e-3 ? (dist / closing_speed)
                                          : std::numeric_limits<double>::infinity();

        double min_tier = st.profile.allowed_tiers_hz.front();
        double max_tier = st.profile.allowed_tiers_hz.back();
        double mid_tier = st.profile.allowed_tiers_hz[st.profile.allowed_tiers_hz.size() / 2];

        double desired_hz = st.current_rate_hz;
        std::string reason;

        // Risk-based promotion (TTC / closing speed / proximity).
        bool high_risk = (ttc <= st.profile.ttc_promote_s) ||
                         (closing_speed >= st.profile.closing_speed_promote_mps && dist <= 120.0);
        bool med_risk = (dist <= st.profile.distance_promote_m);

        if (high_risk && max_tier > st.current_rate_hz + 1e-6) {
            desired_hz = max_tier;
            reason = (ttc <= st.profile.ttc_promote_s) ? "ttc_risk_promotion"
                                                       : "closing_speed_promotion";
        } else if (med_risk && mid_tier > st.current_rate_hz + 1e-6) {
            desired_hz = mid_tier;
            reason = "proximity_promotion";
        } else if (!high_risk && st.current_rate_hz > min_tier + 1e-6) {
            // Hysteresis + minimum dwell time before demotion!
            bool safe_to_demote = (ttc >= st.profile.ttc_demote_s) &&
                                  (dist >= st.profile.distance_demote_m) &&
                                  (closing_speed < st.profile.closing_speed_promote_mps * 0.5);
            bool dwell_elapsed =
                !st.has_transitioned ||
                ((current_time - st.last_transition_time) >= st.profile.min_dwell_time);
            if (safe_to_demote && dwell_elapsed) {
                desired_hz = min_tier;
                reason = "hysteresis_dwell_demotion";
            }
        }

        if (std::abs(desired_hz - st.current_rate_hz) > 1e-6) {
            RationalTime new_period = PeriodFromHz(desired_hz);
            RationalTime max_gap_period = PeriodFromHz(f_min_hz_);
            RationalTime guaranteed_next = current_time + new_period;
            if ((guaranteed_next - npc.last_commit_time) > max_gap_period) {
                if (!st.profile.supports_handoff_reanchor) {
                    continue;  // Reject transition if model cannot meet 1/f_min handoff constraint.
                }
                guaranteed_next = npc.last_commit_time + max_gap_period;
            }

            if (models) {
                auto mit = models->find(aid);
                if (mit != models->end() && mit->second) {
                    if (!mit->second->SetUpdatePeriod(new_period, current_time, f_min_hz_)) {
                        continue;  // Model rejected transition.
                    }
                    if (auto nt = mit->second->NextUpdateTime()) {
                        guaranteed_next = *nt;
                    }
                }
            }

            LodTransitionRecord rec{aid, st.current_rate_hz, desired_hz,
                                    current_time, guaranteed_next, reason};
            st.current_rate_hz = desired_hz;
            st.last_transition_time = current_time;
            st.has_transitioned = true;
            transitions_.push_back(rec);
            step_transitions.push_back(rec);
        }
    }

    return step_transitions;
}

std::optional<StateGapAlert> NpcLodManager::CheckCommitGap(EntityId actor_id,
                                                           RationalTime prev_commit,
                                                           RationalTime next_commit) {
    double gap_ms = (next_commit - prev_commit).ToSecondsDouble() * 1000.0;
    double max_ms = MaxAllowedGapMs();
    if (gap_ms > max_ms + 1e-6) {
        StateGapAlert alert{actor_id, prev_commit, next_commit, gap_ms, max_ms};
        gap_alerts_.push_back(alert);
        return alert;
    }
    return std::nullopt;
}

double NpcLodManager::CurrentRateHz(EntityId actor_id) const {
    auto it = actors_.find(actor_id);
    return it == actors_.end() ? 0.0 : it->second.current_rate_hz;
}

// ---------------------------------------------------------------------------
// OpenSCENARIO Condition / Trigger State Machine & Executor
// ---------------------------------------------------------------------------

ScenarioExecutor::ScenarioExecutor(uint32_t max_cascade_depth)
    : max_cascade_depth_(std::max<uint32_t>(2, max_cascade_depth)) {}

void ScenarioExecutor::AddTrigger(ScenarioTrigger trigger) {
    triggers_.push_back(std::move(trigger));
}

void ScenarioExecutor::SetStoryboardElementState(const std::string& name,
                                                 StoryboardElementState state) {
    storyboard_states_[name] = state;
}

StoryboardElementState ScenarioExecutor::GetStoryboardElementState(const std::string& name) const {
    auto it = storyboard_states_.find(name);
    return it == storyboard_states_.end() ? StoryboardElementState::kStandby : it->second;
}

bool ScenarioExecutor::EvaluateRawCondition(const ScenarioCondition& cond,
                                            const ScenarioEvalContext& ctx) const {
    switch (cond.kind) {
        case ConditionKind::kSimulationTime:
            return CompareDouble(ctx.current_time.ToSecondsDouble(), cond.threshold, cond.rule);

        case ConditionKind::kSpeed: {
            if (!ctx.sampling) return false;
            auto s = ctx.sampling->SampleAt(cond.entity, ctx.current_time, ctx.sample_policy);
            if (!s.IsAvailable()) return false;
            return CompareDouble(s.velocity.Length(), cond.threshold, cond.rule);
        }

        case ConditionKind::kRelativeDistance: {
            if (!ctx.sampling) return false;
            auto sa = ctx.sampling->SampleAt(cond.entity, ctx.current_time, ctx.sample_policy);
            auto sb = ctx.sampling->SampleAt(cond.target_entity, ctx.current_time, ctx.sample_policy);
            if (!sa.IsAvailable() || !sb.IsAvailable()) return false;
            Vec3f diff = sb.pose.translation - sa.pose.translation;
            double d = 0.0;
            if (cond.distance_type == RelativeDistanceType::kEuclidean) {
                d = diff.Length();
            } else if (cond.distance_type == RelativeDistanceType::kLongitudinal) {
                Vec3f fwd = sa.pose.TransformDirection({1.0f, 0.0f, 0.0f}).Normalized();
                d = std::abs(diff.Dot(fwd));
            } else {
                Vec3f left = sa.pose.TransformDirection({0.0f, 1.0f, 0.0f}).Normalized();
                d = std::abs(diff.Dot(left));
            }
            return CompareDouble(d, cond.threshold, cond.rule);
        }

        case ConditionKind::kTimeToCollision: {
            if (!ctx.sampling) return false;
            auto sa = ctx.sampling->SampleAt(cond.entity, ctx.current_time, ctx.sample_policy);
            auto sb = ctx.sampling->SampleAt(cond.target_entity, ctx.current_time, ctx.sample_policy);
            if (!sa.IsAvailable() || !sb.IsAvailable()) return false;
            Vec3f rel_pos = sb.pose.translation - sa.pose.translation;
            double dist = rel_pos.Length();
            if (dist <= 1e-6) return CompareDouble(0.0, cond.threshold, cond.rule);
            Vec3f rel_vel = sa.velocity - sb.velocity;
            double closing = rel_vel.Dot(rel_pos) / dist;
            if (closing <= 1e-4) return false;
            double ttc = dist / closing;
            return CompareDouble(ttc, cond.threshold, cond.rule);
        }

        case ConditionKind::kCollision: {
            const auto& list =
                cond.collision_check_interval ? ctx.interval_collisions : ctx.active_collisions;
            for (const auto& ev : list) {
                bool entity_match = (ev.entity_a == cond.entity || ev.entity_b == cond.entity);
                if (!entity_match) continue;
                if (cond.target_entity.IsValid()) {
                    bool pair_match = (ev.entity_a == cond.entity && ev.entity_b == cond.target_entity) ||
                                      (ev.entity_b == cond.entity && ev.entity_a == cond.target_entity);
                    if (!pair_match) continue;
                }
                if (cond.collision_check_interval || ev.phase != CollisionPhase::kEnd) {
                    return true;
                }
            }
            return false;
        }

        case ConditionKind::kStoryboardElementState: {
            auto cur = GetStoryboardElementState(cond.storyboard_element_name);
            return cur == cond.expected_state;
        }
    }
    return false;
}

bool ScenarioExecutor::EvaluateConditionWithHistory(ScenarioCondition& cond,
                                                    const ScenarioEvalContext& ctx) {
    bool raw = EvaluateRawCondition(cond, ctx);
    bool edge_triggered = false;

    switch (cond.edge) {
        case ConditionEdge::kNone:
            edge_triggered = raw;
            break;
        case ConditionEdge::kRising:
            edge_triggered = (!cond.first_eval_flag && !cond.last_raw_value && raw) ||
                             (cond.first_eval_flag && raw);
            break;
        case ConditionEdge::kFalling:
            edge_triggered = !cond.first_eval_flag && cond.last_raw_value && !raw;
            break;
        case ConditionEdge::kRisingOrFalling:
            edge_triggered = (!cond.first_eval_flag && (cond.last_raw_value != raw)) ||
                             (cond.first_eval_flag && raw);
            break;
    }

    // Update persistent history unconditionally.
    cond.last_raw_value = raw;
    cond.first_eval_flag = false;
    cond.eval_count += 1;

    if (cond.delay > RationalTime(0, 1)) {
        if (edge_triggered && !cond.delay_pending) {
            cond.delay_pending = true;
            cond.delay_expire_time = ctx.current_time + cond.delay;
        }
        if (cond.delay_pending && ctx.current_time >= cond.delay_expire_time) {
            cond.delay_pending = false;
            return true;
        }
        return false;
    }

    return edge_triggered;
}

bool ScenarioExecutor::EvaluateTrigger(ScenarioTrigger& trigger,
                                       const ScenarioEvalContext& ctx) {
    // CRITICAL: NEVER short-circuit condition history updates!
    // Evaluate every condition in every group so edge/delay state stays exact.
    bool any_group_true = false;
    for (auto& group : trigger.groups) {
        bool group_all_true = !group.conditions.empty();
        for (auto& cond : group.conditions) {
            bool c_val = EvaluateConditionWithHistory(cond, ctx);
            if (!c_val) group_all_true = false;
        }
        if (group_all_true) any_group_true = true;
    }
    return any_group_true;
}

std::string ScenarioExecutor::BuildCascadeSignature() const {
    std::ostringstream oss;
    for (const auto& kv : storyboard_states_) {
        oss << kv.first << "=" << static_cast<int>(kv.second) << ";";
    }
    for (const auto& t : triggers_) {
        oss << t.name << ":" << (t.fired_once ? 1 : 0) << ";";
    }
    return oss.str();
}

ActionApplyResult ScenarioExecutor::DispatchActionToModel(const ScenarioAction& action,
                                                          RationalTime eval_time,
                                                          IMotionModel& model) {
    return model.ApplyAction(action, eval_time);
}

ScenarioStepReport ScenarioExecutor::EvaluateStage06(const ScenarioEvalContext& ctx,
                                                     std::map<EntityId, IMotionModel*>& models) {
    ScenarioStepReport report;
    report.eval_time = ctx.current_time;

    std::set<std::string> visited_signatures;
    visited_signatures.insert(BuildCascadeSignature());

    for (uint32_t iter = 0; iter < max_cascade_depth_; ++iter) {
        bool any_fired_this_pass = false;
        report.cascade_iterations = iter + 1;

        for (auto& trig : triggers_) {
            if (trig.single_shot && trig.fired_once) continue;

            // Always evaluate to update all condition histories on pass 0;
            // on subsequent cascade passes, re-evaluate storyboard-dependent triggers.
            if (iter > 0) {
                bool has_sb_cond = false;
                for (const auto& g : trig.groups) {
                    for (const auto& c : g.conditions) {
                        if (c.kind == ConditionKind::kStoryboardElementState) has_sb_cond = true;
                    }
                }
                if (!has_sb_cond) continue;
            }

            if (EvaluateTrigger(trig, ctx)) {
                trig.fired_once = true;
                any_fired_this_pass = true;

                TriggerFireLogEntry log_entry;
                log_entry.trigger_name = trig.name;
                log_entry.eval_time = ctx.current_time;

                for (const auto& act : trig.actions) {
                    if (act.type == ScenarioActionType::kSetStoryboardState) {
                        SetStoryboardElementState(act.target_element_name,
                                                  ParseStoryboardState(act.target_element_state));
                        ActionApplyResult sb_res;
                        sb_res.accepted = true;
                        sb_res.action_id = act.action_id;
                        sb_res.requested_time = ctx.current_time;
                        sb_res.effective_time = ctx.current_time;
                        log_entry.action_results.push_back(std::move(sb_res));
                    } else {
                        auto mit = models.find(act.target_entity);
                        if (mit != models.end() && mit->second) {
                            log_entry.action_results.push_back(
                                DispatchActionToModel(act, ctx.current_time, *mit->second));
                        } else {
                            ActionApplyResult miss;
                            miss.accepted = false;
                            miss.action_id = act.action_id;
                            miss.target_entity = act.target_entity;
                            miss.requested_time = ctx.current_time;
                            miss.error = "Target motion model not registered";
                            log_entry.action_results.push_back(std::move(miss));
                        }
                    }
                }

                fire_history_.push_back(log_entry);
                report.fired_triggers.push_back(std::move(log_entry));
            }
        }

        if (!any_fired_this_pass) {
            break;
        }

        // Detect zero-progress cycle (e.g. non-single-shot A -> B -> A at same timestamp).
        std::string sig = BuildCascadeSignature();
        if (!visited_signatures.insert(sig).second) {
            report.zero_progress_cascade_detected = true;
            report.status = SimErrorCode::kCausalDependency;
            report.error = "Zero-progress same-timestamp action cascade detected";
            return report;
        }
        if (iter + 1 == max_cascade_depth_) {
            report.zero_progress_cascade_detected = true;
            report.status = SimErrorCode::kCausalDependency;
            report.error = "Exceeded max_cascade_depth within same timestamp";
            return report;
        }
    }

    return report;
}

}  // namespace gs
