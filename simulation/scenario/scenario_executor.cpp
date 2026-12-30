#include "simulation/scenario/scenario_executor.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <sstream>

#include "simulation/road/road_network.hpp"

namespace gs {

namespace {

std::string ToLowerCopy(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

int32_t StepLaneIdRuntime(int32_t start_lane, int32_t delta) {
    int32_t cur = start_lane;
    if (cur == 0) cur = -1;
    int32_t step = (delta >= 0) ? 1 : -1;
    int32_t rem = std::abs(delta);
    while (rem > 0) {
        cur += step;
        if (cur == 0) cur += step;  // Skip center lane 0 in OpenDRIVE
        --rem;
    }
    return cur;
}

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

// Clamp candidate next update timestamp so it respects 1/f_min handoff cap
// while NEVER scheduling a timestamp in the past (< handoff_time).
RationalTime ClampHandoffNextUpdate(RationalTime handoff_time,
                                    RationalTime last_commit_time,
                                    RationalTime new_period,
                                    double f_min_hz) {
    RationalTime candidate = handoff_time + new_period;
    RationalTime latest_allowed = last_commit_time + PeriodFromHz(f_min_hz);
    if (candidate > latest_allowed) {
        candidate = latest_allowed;
    }
    if (candidate < handoff_time) {
        candidate = handoff_time;
    }
    return candidate;
}

// Compute smooth S-curve 0 -> 1 on u in [0, 1] and its derivatives.
double SmoothStep5(double u) {
    u = std::clamp(u, 0.0, 1.0);
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u));
}

double SmoothStep5Deriv(double u) {
    if (u <= 0.0 || u >= 1.0) return 0.0;
    return 30.0 * u * u * (1.0 - u) * (1.0 - u);
}

double SmoothStep5SecondDeriv(double u) {
    if (u <= 0.0 || u >= 1.0) return 0.0;
    return 60.0 * u * (1.0 - u) * (1.0 - 2.0 * u);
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
        // If waypoint timing is relative, offset every waypoint by trigger fire time t.
        std::vector<TrajectoryWaypoint> updated;
        for (const auto& wp : waypoints_) {
            if (wp.time < t) updated.push_back(wp);
        }
        updated.push_back(TrajectoryWaypoint{t, cur_pose, cur_vel});
        for (const auto& wp : action.waypoints) {
            TrajectoryWaypoint shifted = wp;
            if (action.trajectory_timing_relative) {
                shifted.time = wp.time + t;
            }
            if (shifted.time > t) {
                updated.push_back(std::move(shifted));
            }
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

void TrajectoryMotionModel::CommitSolvedState(const Transform3f& pose,
                                              const Vec3f& vel,
                                              const Vec3f& /*ang_vel*/) {
    last_pose_ = pose;
    last_vel_ = vel;
    std::vector<TrajectoryWaypoint> updated;
    for (const auto& wp : waypoints_) {
        if (wp.time < last_commit_time_) updated.push_back(wp);
    }
    updated.push_back(TrajectoryWaypoint{last_commit_time_, pose, vel});
    waypoints_ = std::move(updated);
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
    next_update_time_ = ClampHandoffNextUpdate(handoff_time, last_commit_time_, period_, f_min_hz);
    return true;
}

// ---------------------------------------------------------------------------
// 3. ParametricMotionModel (independent longitudinal & lateral axes)
// ---------------------------------------------------------------------------

ParametricMotionModel::ParametricMotionModel(EntityId entity,
                                             const Transform3f& initial_pose,
                                             double initial_speed_mps,
                                             RationalTime refresh_period)
    : entity_(entity),
      base_pos_{initial_pose.translation.x, initial_pose.translation.y, initial_pose.translation.z},
      base_yaw_(ExtractYawRad(initial_pose)),
      period_(refresh_period) {
    LongSegment lseg;
    lseg.t0 = RationalTime(0, 1);
    lseg.s0 = 0.0;
    lseg.v0 = initial_speed_mps;
    lseg.v_target = initial_speed_mps;
    lseg.duration_s = 0.0;
    long_segments_.push_back(lseg);

    LatSegment dseg;
    dseg.t0 = RationalTime(0, 1);
    dseg.d0 = 0.0;
    dseg.delta_m = 0.0;
    dseg.duration_s = 0.0;
    lat_segments_.push_back(dseg);

    last_commit_time_ = RationalTime(0, 1);
    next_update_time_ = period_;
}

void ParametricMotionModel::EvalLongitudinalAt(RationalTime t,
                                               double& s_pos,
                                               double& v_long,
                                               double& a_long) const {
    const LongSegment* seg = &long_segments_.front();
    for (const auto& s : long_segments_) {
        if (s.t0 <= t) {
            seg = &s;
        } else {
            break;
        }
    }

    double dt = std::max(0.0, (t - seg->t0).ToSecondsDouble());
    if (seg->duration_s > 1e-9) {
        double a = (seg->v_target - seg->v0) / seg->duration_s;
        if (dt <= seg->duration_s) {
            s_pos = seg->s0 + seg->v0 * dt + 0.5 * a * dt * dt;
            v_long = seg->v0 + a * dt;
            a_long = a;
        } else {
            double t1 = seg->duration_s;
            s_pos = seg->s0 + seg->v0 * t1 + 0.5 * a * t1 * t1 + seg->v_target * (dt - t1);
            v_long = seg->v_target;
            a_long = 0.0;
        }
    } else {
        v_long = seg->v_target;
        s_pos = seg->s0 + v_long * dt;
        a_long = 0.0;
    }
}

void ParametricMotionModel::EvalLateralAt(RationalTime t,
                                          double& d_lat,
                                          double& v_lat,
                                          double& a_lat) const {
    const LatSegment* seg = &lat_segments_.front();
    for (const auto& s : lat_segments_) {
        if (s.t0 <= t) {
            seg = &s;
        } else {
            break;
        }
    }

    double dt = std::max(0.0, (t - seg->t0).ToSecondsDouble());
    if (std::abs(seg->delta_m) > 1e-9 && seg->duration_s > 1e-9) {
        double u = std::clamp(dt / seg->duration_s, 0.0, 1.0);
        d_lat = seg->d0 + seg->delta_m * SmoothStep5(u);
        v_lat = (seg->delta_m / seg->duration_s) * SmoothStep5Deriv(u);
        a_lat = (seg->delta_m / (seg->duration_s * seg->duration_s)) * SmoothStep5SecondDeriv(u);
    } else {
        d_lat = seg->d0 + seg->delta_m;
        v_lat = 0.0;
        a_lat = 0.0;
    }
}

void ParametricMotionModel::EvalParametricAt(RationalTime t,
                                             Transform3f& pose,
                                             Vec3f& vel,
                                             Vec3f& accel) const {
    double s_dist = 0.0, v_long = 0.0, a_long = 0.0;
    double lat_offset = 0.0, v_lat = 0.0, a_lat = 0.0;
    EvalLongitudinalAt(t, s_dist, v_long, a_long);
    EvalLateralAt(t, lat_offset, v_lat, a_lat);

    double c = std::cos(base_yaw_);
    double s = std::sin(base_yaw_);
    double px = base_pos_.x + s_dist * c - lat_offset * s;
    double py = base_pos_.y + s_dist * s + lat_offset * c;
    double pz = base_pos_.z;

    double vx = v_long * c - v_lat * s;
    double vy = v_long * s + v_lat * c;
    double ax = a_long * c - a_lat * s;
    double ay = a_long * s + a_lat * c;
    double yaw = (std::hypot(vx, vy) > 1e-4) ? std::atan2(vy, vx) : base_yaw_;

    pose.translation = {static_cast<float>(px), static_cast<float>(py), static_cast<float>(pz)};
    pose.rotation = Quatf::FromEulerZYX(0.0f, 0.0f, static_cast<float>(yaw));
    vel = {static_cast<float>(vx), static_cast<float>(vy), 0.0f};
    accel = {static_cast<float>(ax), static_cast<float>(ay), 0.0f};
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

    if (action.type == ScenarioActionType::kSpeedAction) {
        // Modify ONLY the longitudinal axis so any active lane change continues unimpeded.
        double s_cur = 0.0, v_cur = 0.0, a_cur = 0.0;
        EvalLongitudinalAt(t, s_cur, v_cur, a_cur);
        while (!long_segments_.empty() && long_segments_.back().t0 >= t) {
            long_segments_.pop_back();
        }
        LongSegment next_l;
        next_l.t0 = t;
        next_l.s0 = s_cur;
        next_l.v0 = v_cur;
        next_l.v_target = action.target_speed_mps;
        next_l.duration_s = std::max(0.0, action.duration_s);
        long_segments_.push_back(next_l);
        res.accepted = true;
        return res;
    }
    if (action.type == ScenarioActionType::kLaneChangeAction ||
        action.type == ScenarioActionType::kLaneOffsetAction) {
        // Modify ONLY the lateral axis so any active speed profile continues unimpeded.
        double d_cur = 0.0, vd_cur = 0.0, ad_cur = 0.0;
        EvalLateralAt(t, d_cur, vd_cur, ad_cur);
        while (!lat_segments_.empty() && lat_segments_.back().t0 >= t) {
            lat_segments_.pop_back();
        }
        LatSegment next_d;
        next_d.t0 = t;
        next_d.d0 = d_cur;
        next_d.delta_m = action.target_lateral_offset_m;
        next_d.duration_s = std::max(0.05, action.duration_s);
        lat_segments_.push_back(next_d);
        res.accepted = true;
        return res;
    }
    if (action.type == ScenarioActionType::kTeleportAction) {
        double s_cur = 0.0, v_cur = 0.0, a_cur = 0.0;
        EvalLongitudinalAt(t, s_cur, v_cur, a_cur);
        base_pos_ = {action.teleport_pose.translation.x,
                     action.teleport_pose.translation.y,
                     action.teleport_pose.translation.z};
        base_yaw_ = ExtractYawRad(action.teleport_pose);
        long_segments_.clear();
        long_segments_.push_back(LongSegment{t, 0.0, v_cur, v_cur, 0.0});
        lat_segments_.clear();
        lat_segments_.push_back(LatSegment{t, 0.0, 0.0, 0.0});
        res.accepted = true;
        return res;
    }

    res.accepted = false;
    res.error = "Unsupported action for ParametricMotionModel";
    return res;
}

void ParametricMotionModel::CommitSolvedState(const Transform3f& pose,
                                              const Vec3f& vel,
                                              const Vec3f& /*ang_vel*/) {
    base_pos_ = {pose.translation.x, pose.translation.y, pose.translation.z};
    base_yaw_ = ExtractYawRad(pose);
    double v_long = std::cos(base_yaw_) * vel.x + std::sin(base_yaw_) * vel.y;
    long_segments_.clear();
    long_segments_.push_back(LongSegment{last_commit_time_, 0.0, v_long, v_long, 0.0});
    lat_segments_.clear();
    lat_segments_.push_back(LatSegment{last_commit_time_, 0.0, 0.0, 0.0});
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
    next_update_time_ = ClampHandoffNextUpdate(handoff_time, last_commit_time_, period_, f_min_hz);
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

bool KinematicMotionModel::ApplyActionPayload(const ScenarioAction& action, std::string* err_out) {
    if (action.type == ScenarioActionType::kSpeedAction) {
        target_speed_mps_ = action.target_speed_mps;
        return true;
    }
    if (action.type == ScenarioActionType::kLaneChangeAction ||
        action.type == ScenarioActionType::kLaneOffsetAction) {
        lateral_remaining_m_ = action.target_lateral_offset_m;
        double dur = std::max(0.05, action.duration_s);
        lateral_speed_mps_ = std::abs(action.target_lateral_offset_m) / dur;
        return true;
    }
    if (action.type == ScenarioActionType::kTeleportAction) {
        pose_ = action.teleport_pose;
        yaw_rad_ = ExtractYawRad(pose_);
        velocity_ = {
            static_cast<float>(speed_mps_ * std::cos(yaw_rad_)),
            static_cast<float>(speed_mps_ * std::sin(yaw_rad_)),
            0.0f,
        };
        return true;
    }
    if (err_out) *err_out = "Unsupported action for KinematicMotionModel";
    return false;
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

    // Latch any quantized pending action when its scheduled boundary arrives.
    if (pending_action_.has_value() && pending_effective_time_ <= t) {
        ApplyActionPayload(*pending_action_);
        pending_action_.reset();
    }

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

    const bool is_supported =
        (action.type == ScenarioActionType::kSpeedAction ||
         action.type == ScenarioActionType::kLaneChangeAction ||
         action.type == ScenarioActionType::kLaneOffsetAction ||
         action.type == ScenarioActionType::kTeleportAction);
    if (!is_supported) {
        res.accepted = false;
        res.error = "Unsupported action for KinematicMotionModel";
        return res;
    }

    const bool mid_step = (t > last_commit_time_ && t < next_regular_grid_time_);
    if (!allow_split_step_ && mid_step) {
        // Respect allow_split_step_ == false: quantize activation to next regular grid boundary!
        res.strategy_used = ActionActivationStrategy::kFixedStepQuantized;
        res.effective_time = next_regular_grid_time_;
        res.quantization_lag_ms =
            std::max(0.0, (next_regular_grid_time_ - t).ToSecondsDouble() * 1000.0);
        res.exceeds_tolerance =
            res.quantization_lag_ms > action.max_allowed_quantization_lag_ms + 1e-9;
        if (res.exceeds_tolerance) {
            res.error = "Fixed-step quantization lag exceeds tolerance";
        }
        pending_action_ = action;
        pending_effective_time_ = next_regular_grid_time_;
        res.accepted = true;
        return res;
    }

    // Strategy 2: Split-step to exact t when mid-step and allowed, keeping next regular grid time.
    if (allow_split_step_ && mid_step) {
        AdvanceTo(t);
    }
    res.strategy_used =
        allow_split_step_ ? ActionActivationStrategy::kSplitStep
                          : ActionActivationStrategy::kFixedStepQuantized;
    res.effective_time = t;
    res.quantization_lag_ms = 0.0;
    res.accepted = ApplyActionPayload(action, &res.error);
    return res;
}

void KinematicMotionModel::CommitSolvedState(const Transform3f& pose,
                                             const Vec3f& vel,
                                             const Vec3f& /*ang_vel*/) {
    pose_ = pose;
    yaw_rad_ = ExtractYawRad(pose);
    velocity_ = vel;
    speed_mps_ = std::cos(yaw_rad_) * vel.x + std::sin(yaw_rad_) * vel.y;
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
    next_regular_grid_time_ =
        ClampHandoffNextUpdate(handoff_time, last_commit_time_, period_, f_min_hz);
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

void DynamicMotionModel::CommitSolvedState(const Transform3f& pose,
                                           const Vec3f& vel,
                                           const Vec3f& ang_vel) {
    if (dynamics_) {
        dynamics_->CommitSolvedState(pose, vel, ang_vel);
    }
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
                                         RationalTime handoff_time,
                                         double f_min_hz) {
    // Fixed-step dynamic model only allows switching if next boundary stays within 1/f_min
    // and is NEVER scheduled in the past (< handoff_time) on mid-interval LOD promotion!
    if (new_period <= RationalTime(0, 1)) return false;
    if (new_period.ToSecondsDouble() > (1.0 / f_min_hz) + 1e-9) return false;
    period_ = new_period;
    next_update_time_ = ClampHandoffNextUpdate(handoff_time, last_commit_time_, period_, f_min_hz);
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

void ExternalMotionModel::CommitSolvedState(const Transform3f& pose,
                                            const Vec3f& vel,
                                            const Vec3f& /*ang_vel*/) {
    pose_ = pose;
    velocity_ = vel;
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
    if (next_t < handoff_time) {
        next_t = handoff_time;
    }
    period_ = new_period;
    next_update_time_ = next_t;
    return true;
}

// ---------------------------------------------------------------------------
// Multi-Rate NPC LOD Manager
// ---------------------------------------------------------------------------

namespace {

inline uint32_t HashNpcGridCell(int32_t cx, int32_t cy) {
    return (static_cast<uint32_t>(cx) * 73856093u) ^ (static_cast<uint32_t>(cy) * 19349663u);
}

}  // namespace

NpcLodManager::NpcLodManager() {
    distance_tiers_ = NpcLodDistanceTiers{};
    distance_tiers_.enabled = true;
    f_min_hz_ = std::max(1.0, std::min({distance_tiers_.close_min_hz,
                                        distance_tiers_.mid_min_hz,
                                        distance_tiers_.far_min_hz}));
    cell_heads_.assign(kSpatialHashTableSize, kInvalidIndex);
    cell_stamps_.assign(kSpatialHashTableSize, 0u);
}

NpcLodManager::NpcLodManager(double f_min_hz, size_t max_transition_history)
    : f_min_hz_(std::max(1.0, f_min_hz)),
      max_transition_history_(max_transition_history) {
    distance_tiers_.enabled = false;
    distance_tiers_.close_min_hz = f_min_hz_;
    distance_tiers_.mid_min_hz = f_min_hz_;
    distance_tiers_.far_min_hz = f_min_hz_;
    cell_heads_.assign(kSpatialHashTableSize, kInvalidIndex);
    cell_stamps_.assign(kSpatialHashTableSize, 0u);
}

NpcLodManager::NpcLodManager(const NpcLodDistanceTiers& tiers, size_t max_transition_history)
    : max_transition_history_(max_transition_history) {
    cell_heads_.assign(kSpatialHashTableSize, kInvalidIndex);
    cell_stamps_.assign(kSpatialHashTableSize, 0u);
    SetDistanceTiers(tiers);
}

void NpcLodManager::SetDistanceTiers(const NpcLodDistanceTiers& tiers) {
    distance_tiers_ = tiers;
    distance_tiers_.close_range_m = std::max(1.0, distance_tiers_.close_range_m);
    distance_tiers_.mid_range_m = std::max(distance_tiers_.close_range_m, distance_tiers_.mid_range_m);
    distance_tiers_.close_min_hz = std::max(1.0, distance_tiers_.close_min_hz);
    distance_tiers_.mid_min_hz = std::max(1.0, distance_tiers_.mid_min_hz);
    distance_tiers_.far_min_hz = std::max(1.0, distance_tiers_.far_min_hz);
    distance_tiers_.hysteresis_m = std::max(0.0, distance_tiers_.hysteresis_m);
    if (distance_tiers_.enabled) {
        f_min_hz_ = std::min({distance_tiers_.close_min_hz,
                              distance_tiers_.mid_min_hz,
                              distance_tiers_.far_min_hz});
    } else {
        f_min_hz_ = distance_tiers_.close_min_hz;
    }
}

double NpcLodManager::MinRateHzForDistance(double distance_to_ego_m) const {
    if (!distance_tiers_.enabled) {
        return f_min_hz_;
    }
    if (distance_to_ego_m < distance_tiers_.close_range_m) {
        return distance_tiers_.close_min_hz;
    }
    if (distance_to_ego_m < distance_tiers_.mid_range_m) {
        return distance_tiers_.mid_min_hz;
    }
    return distance_tiers_.far_min_hz;
}

void NpcLodManager::SetSpatialCellSizeM(float cell_size_m) {
    spatial_cell_size_m_ = std::clamp(cell_size_m, 10.0f, 200.0f);
}

void NpcLodManager::SetMaxTransitionHistory(size_t max_entries) {
    max_transition_history_ = max_entries;
    if (max_transition_history_ > 0u && transitions_.size() > max_transition_history_) {
        const size_t drop = transitions_.size() - max_transition_history_;
        transitions_.erase(transitions_.begin(),
                           transitions_.begin() + static_cast<std::ptrdiff_t>(drop));
    }
    if (max_transition_history_ > 0u && gap_alerts_.size() > max_transition_history_) {
        const size_t drop = gap_alerts_.size() - max_transition_history_;
        gap_alerts_.erase(gap_alerts_.begin(),
                          gap_alerts_.begin() + static_cast<std::ptrdiff_t>(drop));
    }
}

void NpcLodManager::AppendTransition(const LodTransitionRecord& rec) {
    ++total_transitions_recorded_;
    if (max_transition_history_ == 0u) {
        return;
    }
    if (transitions_.size() >= max_transition_history_) {
        const size_t drop = transitions_.size() - max_transition_history_ + 1u;
        transitions_.erase(transitions_.begin(),
                           transitions_.begin() + static_cast<std::ptrdiff_t>(drop));
    }
    transitions_.push_back(rec);
}

void NpcLodManager::AppendGapAlert(const StateGapAlert& alert) {
    if (max_transition_history_ == 0u) {
        return;
    }
    if (gap_alerts_.size() >= max_transition_history_) {
        const size_t drop = gap_alerts_.size() - max_transition_history_ + 1u;
        gap_alerts_.erase(gap_alerts_.begin(),
                          gap_alerts_.begin() + static_cast<std::ptrdiff_t>(drop));
    }
    gap_alerts_.push_back(alert);
}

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
    AppendTransition(LodTransitionRecord{
        actor_id, prev_hz, target_hz, activation_time,
        activation_time + PeriodFromHz(target_hz), "static_actor_activated"});
    return true;
}

void NpcLodManager::BeginTickCache(RationalTime tick_time) {
    cached_tick_time_ = tick_time;
    has_cached_tick_ = true;
    cached_actors_.clear();
}

void NpcLodManager::CacheActorState(const ActorKinematicSummary& summary) {
    cached_actors_.push_back(summary);
}

const ActorKinematicSummary* NpcLodManager::FindCachedActorState(EntityId actor_id) const {
    if (!has_cached_tick_) return nullptr;
    for (const auto& a : cached_actors_) {
        if (a.actor_id == actor_id) {
            return &a;
        }
    }
    return nullptr;
}

std::vector<LodTransitionRecord> NpcLodManager::EvaluateRiskAndUpdateFromCache(
    RationalTime current_time,
    EntityId ego_id,
    std::map<EntityId, IMotionModel*>* models) {
    if (!has_cached_tick_ || cached_actors_.empty()) {
        return {};
    }
    return EvaluateRiskFlat(current_time, ego_id, cached_actors_, models);
}

std::vector<LodTransitionRecord> NpcLodManager::EvaluateRiskAndUpdate(
    RationalTime current_time,
    EntityId ego_id,
    const std::vector<ActorKinematicSummary>& actors,
    std::map<EntityId, IMotionModel*>* models) {
    return EvaluateRiskFlat(current_time, ego_id, actors, models);
}

std::vector<LodTransitionRecord> NpcLodManager::EvaluateRiskAndUpdate(
    RationalTime current_time,
    EntityId ego_id,
    const std::map<EntityId, ActorKinematicSummary>& actors,
    std::map<EntityId, IMotionModel*>* models) {
    scratch_actors_.clear();
    if (scratch_actors_.capacity() < actors.size()) {
        scratch_actors_.reserve(actors.size());
    }
    for (const auto& kv : actors) {
        scratch_actors_.push_back(kv.second);
    }
    return EvaluateRiskFlat(current_time, ego_id, scratch_actors_, models);
}

std::vector<LodTransitionRecord> NpcLodManager::EvaluateRiskFlat(
    RationalTime current_time,
    EntityId ego_id,
    const std::vector<ActorKinematicSummary>& actors,
    std::map<EntityId, IMotionModel*>* models) {
    std::vector<LodTransitionRecord> step_transitions;
    const size_t n = actors.size();
    if (n == 0u || actors_.empty()) return step_transitions;

    if (cell_heads_.size() != kSpatialHashTableSize) {
        cell_heads_.assign(kSpatialHashTableSize, kInvalidIndex);
        cell_stamps_.assign(kSpatialHashTableSize, 0u);
    }

    // O(1) spatial hash grid reset using monotonic stamp counter.
    ++grid_stamp_;
    if (grid_stamp_ == 0u) {
        std::fill(cell_stamps_.begin(), cell_stamps_.end(), 0u);
        grid_stamp_ = 1u;
    }

    actor_next_.resize(n);
    actor_cell_x_.resize(n);
    actor_cell_y_.resize(n);

    const float inv_cell = 1.0f / std::max(10.0f, spatial_cell_size_m_);
    uint32_t ego_index = kInvalidIndex;

    // 1. Insert all non-static actors into flat spatial hash grid (O(N), zero heap allocs).
    for (size_t i = 0; i < n; ++i) {
        const auto& a = actors[i];
        if (a.actor_id == ego_id) {
            ego_index = static_cast<uint32_t>(i);
        }
        if (a.is_static) {
            actor_next_[i] = kInvalidIndex;
            actor_cell_x_[i] = 0;
            actor_cell_y_[i] = 0;
            continue;
        }
        const int32_t cx = static_cast<int32_t>(std::floor(a.position.x * inv_cell));
        const int32_t cy = static_cast<int32_t>(std::floor(a.position.y * inv_cell));
        actor_cell_x_[i] = cx;
        actor_cell_y_[i] = cy;

        const uint32_t bucket = HashNpcGridCell(cx, cy) & kSpatialHashMask;
        if (cell_stamps_[bucket] != grid_stamp_) {
            cell_stamps_[bucket] = grid_stamp_;
            cell_heads_[bucket] = kInvalidIndex;
        }
        actor_next_[i] = cell_heads_[bucket];
        cell_heads_[bucket] = static_cast<uint32_t>(i);
    }

    // 2. Evaluate risk & distance-tiered frequency per dynamic NPC using O(1) local neighborhood.
    for (size_t idx = 0; idx < n; ++idx) {
        const auto& npc = actors[idx];
        const EntityId aid = npc.actor_id;
        if (aid == ego_id || npc.is_static) continue;

        auto st_it = actors_.find(aid);
        if (st_it == actors_.end()) continue;
        auto& st = st_it->second;
        if (st.profile.locked_tier || st.profile.is_static_parked) continue;

        double dist_sq = std::numeric_limits<double>::infinity();
        double ego_dist = std::numeric_limits<double>::infinity();
        double closing_speed = -std::numeric_limits<double>::infinity();
        double ttc = std::numeric_limits<double>::infinity();
        bool cross_traffic_risk = false;
        bool npc_npc_risk = false;

        const double promote_dist_sq =
            st.profile.distance_promote_m * st.profile.distance_promote_m;

        auto eval_other = [&](uint32_t o_idx, bool is_ego) {
            if (o_idx == static_cast<uint32_t>(idx)) return;
            const auto& other = actors[o_idx];
            if (other.is_static) return;
            const EntityId oid = other.actor_id;
            if (oid == aid) return;

            const double dpx = static_cast<double>(npc.position.x - other.position.x);
            const double dpy = static_cast<double>(npc.position.y - other.position.y);
            const double dpz = static_cast<double>(npc.position.z - other.position.z);
            const double pair_dist_sq = dpx * dpx + dpy * dpy + dpz * dpz;

            if (pair_dist_sq < dist_sq) {
                dist_sq = pair_dist_sq;
            }
            if (!is_ego && pair_dist_sq <= promote_dist_sq) {
                npc_npc_risk = true;
            }

            const double dvx = static_cast<double>(npc.velocity.x - other.velocity.x);
            const double dvy = static_cast<double>(npc.velocity.y - other.velocity.y);
            const double dvz = static_cast<double>(npc.velocity.z - other.velocity.z);
            const double dv2 = dvx * dvx + dvy * dvy + dvz * dvz;

            // Fast path: when relative velocity is negligible (e.g. steady-speed traffic convoy),
            // skip sqrt and CPA division unless Ego distance itself is needed.
            if (dv2 <= 1e-4) {
                if (is_ego) {
                    ego_dist = std::sqrt(pair_dist_sq);
                }
                if (0.0 > closing_speed) closing_speed = 0.0;
                return;
            }

            const double pair_dist = std::sqrt(pair_dist_sq);
            if (is_ego) {
                ego_dist = pair_dist;
            }
            const double dp_dot_dv = dpx * dvx + dpy * dvy + dpz * dvz;
            const double pair_closing = (pair_dist > 1e-4) ? (-dp_dot_dv / pair_dist) : 0.0;
            double pair_ttc = (pair_closing > 1e-3)
                                  ? (pair_dist / pair_closing)
                                  : std::numeric_limits<double>::infinity();

            // 3D Closest Point of Approach (CPA) detects perpendicular / cross-traffic conflicts.
            const double t_cpa = -dp_dot_dv / dv2;
            if (t_cpa > 0.0 && t_cpa <= st.profile.ttc_demote_s) {
                const double sx = dpx + dvx * t_cpa;
                const double sy = dpy + dvy * t_cpa;
                const double sz = dpz + dvz * t_cpa;
                if ((sx * sx + sy * sy + sz * sz) <= (4.5 * 4.5) && t_cpa < pair_ttc) {
                    pair_ttc = t_cpa;
                    if (t_cpa <= st.profile.ttc_promote_s) {
                        cross_traffic_risk = true;
                    }
                }
            }

            if (pair_closing > closing_speed) closing_speed = pair_closing;
            if (pair_ttc < ttc) {
                ttc = pair_ttc;
                if (!is_ego && pair_ttc <= st.profile.ttc_promote_s) {
                    npc_npc_risk = true;
                }
            }
        };

        // Always evaluate Ego directly (exact ego_dist even beyond grid search radius).
        if (ego_index != kInvalidIndex) {
            eval_other(ego_index, /*is_ego=*/true);
        }

        // Query 3x3 Moore neighborhood around this NPC (9 buckets, >= 45 m guaranteed radius).
        const int32_t cx = actor_cell_x_[idx];
        const int32_t cy = actor_cell_y_[idx];

        for (int32_t dx = -1; dx <= 1; ++dx) {
            for (int32_t dy = -1; dy <= 1; ++dy) {
                const int32_t nx = cx + dx;
                const int32_t ny = cy + dy;
                const uint32_t bucket = HashNpcGridCell(nx, ny) & kSpatialHashMask;
                if (cell_stamps_[bucket] != grid_stamp_) {
                    continue;
                }
                for (uint32_t o_idx = cell_heads_[bucket];
                     o_idx != kInvalidIndex;
                     o_idx = actor_next_[o_idx]) {
                    if (o_idx == ego_index) continue;
                    if (actor_cell_x_[o_idx] != nx || actor_cell_y_[o_idx] != ny) continue;
                    eval_other(o_idx, /*is_ego=*/false);
                }
            }
        }

        const double dist = std::isfinite(dist_sq) ? std::sqrt(dist_sq)
                                                   : std::numeric_limits<double>::infinity();
        if (!std::isfinite(closing_speed)) closing_speed = 0.0;

        const double min_tier = st.profile.allowed_tiers_hz.front();
        const double max_tier = st.profile.allowed_tiers_hz.back();
        const double mid_tier = st.profile.allowed_tiers_hz[st.profile.allowed_tiers_hz.size() / 2];

        auto resolve_tier_for_floor = [&](double floor_hz) -> double {
            if (!distance_tiers_.enabled) {
                return min_tier;
            }
            if (min_tier > floor_hz + 1e-6) {
                // Allow distance-tiered demotion below profile default base (e.g. 40 -> 20 / 10 Hz).
                return floor_hz;
            }
            for (double tier_hz : st.profile.allowed_tiers_hz) {
                if (tier_hz >= floor_hz - 1e-6) {
                    return tier_hz;
                }
            }
            return max_tier;
        };

        const double promote_floor_hz = resolve_tier_for_floor(MinRateHzForDistance(ego_dist));
        double demote_dist_floor_hz = f_min_hz_;
        if (distance_tiers_.enabled) {
            if (ego_dist < distance_tiers_.close_range_m + distance_tiers_.hysteresis_m) {
                demote_dist_floor_hz = distance_tiers_.close_min_hz;
            } else if (ego_dist < distance_tiers_.mid_range_m + distance_tiers_.hysteresis_m) {
                demote_dist_floor_hz = distance_tiers_.mid_min_hz;
            } else {
                demote_dist_floor_hz = distance_tiers_.far_min_hz;
            }
        }
        const double demote_floor_hz = resolve_tier_for_floor(demote_dist_floor_hz);

        double desired_hz = st.current_rate_hz;
        std::string reason;

        // Risk-based promotion (TTC / cross-traffic CPA / NPC-NPC / closing speed / proximity).
        bool high_risk = (ttc <= st.profile.ttc_promote_s) ||
                         (closing_speed >= st.profile.closing_speed_promote_mps && dist <= 120.0);
        // In distance-tiered mode, peaceful mid/far-field platoon spacing (no TTC or closing risk)
        // uses ego proximity for med_risk so distant steady traffic can demote to 20 Hz / 10 Hz.
        const bool outside_close_band =
            distance_tiers_.enabled &&
            (ego_dist >= distance_tiers_.close_range_m + distance_tiers_.hysteresis_m);
        const double proximity_eval_dist = outside_close_band ? ego_dist : dist;
        bool med_risk = (proximity_eval_dist <= st.profile.distance_promote_m);

        if (high_risk && max_tier > st.current_rate_hz + 1e-6) {
            desired_hz = max_tier;
            if (npc_npc_risk) {
                reason = "npc_npc_ttc_promotion";
            } else if (cross_traffic_risk) {
                reason = "cross_traffic_cpa_promotion";
            } else {
                reason = (ttc <= st.profile.ttc_promote_s) ? "ttc_risk_promotion"
                                                           : "closing_speed_promotion";
            }
        } else if (med_risk && std::max(mid_tier, promote_floor_hz) > st.current_rate_hz + 1e-6) {
            desired_hz = std::max(mid_tier, promote_floor_hz);
            reason = npc_npc_risk ? "npc_npc_proximity_promotion" : "proximity_promotion";
        } else if (distance_tiers_.enabled && promote_floor_hz > st.current_rate_hz + 1e-6) {
            desired_hz = promote_floor_hz;
            reason = "distance_tier_promotion";
        } else if (!high_risk && !med_risk && st.current_rate_hz > demote_floor_hz + 1e-6) {
            // Hysteresis + minimum dwell time before demotion!
            bool safe_to_demote = (ttc >= st.profile.ttc_demote_s) &&
                                  (proximity_eval_dist >= st.profile.distance_demote_m) &&
                                  (closing_speed < st.profile.closing_speed_promote_mps * 0.5);
            bool dwell_elapsed =
                !st.has_transitioned ||
                ((current_time - st.last_transition_time) >= st.profile.min_dwell_time);
            if (safe_to_demote && dwell_elapsed) {
                desired_hz = demote_floor_hz;
                reason = "hysteresis_dwell_demotion";
            }
        }

        if (std::abs(desired_hz - st.current_rate_hz) > 1e-6) {
            const double effective_min_hz =
                distance_tiers_.enabled ? std::min(f_min_hz_, desired_hz) : f_min_hz_;
            RationalTime new_period = PeriodFromHz(desired_hz);
            RationalTime max_gap_period = PeriodFromHz(effective_min_hz);
            RationalTime guaranteed_next = current_time + new_period;
            if ((guaranteed_next - npc.last_commit_time) > max_gap_period) {
                if (!st.profile.supports_handoff_reanchor) {
                    continue;  // Reject transition if model cannot meet 1/f_min handoff constraint.
                }
                guaranteed_next = npc.last_commit_time + max_gap_period;
            }
            if (guaranteed_next < current_time) {
                guaranteed_next = current_time;
            }

            if (models) {
                auto mit = models->find(aid);
                if (mit != models->end() && mit->second) {
                    if (!mit->second->SetUpdatePeriod(new_period, current_time, effective_min_hz)) {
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
            AppendTransition(rec);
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
        AppendGapAlert(alert);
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

ScenarioAction ScenarioExecutor::ResolveActionAtTriggerTime(
    const ScenarioAction& raw,
    const ScenarioEvalContext& ctx,
    const std::map<EntityId, IMotionModel*>& models) const {
    ScenarioAction resolved = raw;

    auto sample_entity = [&](EntityId eid) -> std::optional<SampledActorState> {
        if (!eid.IsValid()) return std::nullopt;
        if (ctx.sampling) {
            auto s = ctx.sampling->SampleAt(eid, ctx.current_time, ctx.sample_policy);
            if (s.IsAvailable()) return s;
        }
        auto mit = models.find(eid);
        if (mit != models.end() && mit->second) {
            auto s = mit->second->SampleAt(ctx.current_time, ctx.sample_policy);
            if (s.IsAvailable()) return s;
        }
        return std::nullopt;
    };

    if (resolved.type == ScenarioActionType::kSpeedAction && resolved.resolve_speed_at_trigger) {
        auto actor_st = sample_entity(resolved.target_entity);
        double cur_speed = actor_st ? static_cast<double>(actor_st->velocity.Length()) : 0.0;
        double tgt_speed = resolved.target_speed_mps;

        if (resolved.speed_is_relative) {
            if (auto ref_st = sample_entity(resolved.speed_ref_entity)) {
                double ref_spd = static_cast<double>(ref_st->velocity.Length());
                tgt_speed = resolved.speed_relative_is_factor
                                ? (ref_spd * resolved.raw_speed_target_value)
                                : (ref_spd + resolved.raw_speed_target_value);
            }
        } else {
            tgt_speed = resolved.raw_speed_target_value;
        }
        resolved.target_speed_mps = tgt_speed;

        std::string shape = ToLowerCopy(resolved.dynamics_shape);
        std::string dim = ToLowerCopy(resolved.dynamics_dimension);
        if (shape == "step") {
            resolved.duration_s = 0.0;
        } else if (dim == "time") {
            resolved.duration_s = std::max(0.0, resolved.dynamics_value);
        } else if (dim == "rate") {
            double dv = std::abs(tgt_speed - cur_speed);
            resolved.duration_s =
                (resolved.dynamics_value > 1e-6) ? (dv / resolved.dynamics_value) : 0.0;
        } else if (dim == "distance") {
            double avg_v = std::max(0.5, 0.5 * (cur_speed + tgt_speed));
            resolved.duration_s = std::max(0.0, resolved.dynamics_value / avg_v);
        }
    } else if (resolved.type == ScenarioActionType::kLaneChangeAction &&
               resolved.resolve_lane_change_at_trigger) {
        auto actor_st = sample_entity(resolved.target_entity);
        double cur_speed = actor_st ? static_cast<double>(actor_st->velocity.Length()) : 0.0;
        if (actor_st && ctx.road != nullptr) {
            auto qr_actor = ctx.road->QueryPosition(actor_st->pose.translation);
            if (qr_actor.ok && qr_actor.Best()) {
                const auto* best = qr_actor.Best();
                int64_t road_id = best->road_id;
                int32_t actor_lane = best->lane_id != 0 ? best->lane_id : -1;
                double s_now = best->s;
                double t_from = best->t;

                int32_t tgt_lane = resolved.target_lane_id;
                if (resolved.lane_change_is_relative) {
                    int32_t ref_lane = actor_lane;
                    if (auto ref_st = sample_entity(resolved.lane_change_ref_entity)) {
                        auto qr_ref = ctx.road->QueryPosition(ref_st->pose.translation);
                        if (qr_ref.ok && qr_ref.Best() && qr_ref.Best()->lane_id != 0) {
                            ref_lane = qr_ref.Best()->lane_id;
                        }
                    }
                    tgt_lane = StepLaneIdRuntime(ref_lane, resolved.relative_lane_delta);
                }

                double t_to = t_from;
                if (const auto* road_def = ctx.road->Geometry().FindRoad(road_id)) {
                    int32_t sec_idx = ctx.road->Geometry().FindLaneSectionIndex(*road_def, s_now);
                    if (auto bounds = ctx.road->Geometry().LaneLateralBounds(
                            *road_def, sec_idx, tgt_lane, s_now)) {
                        t_to = 0.5 * (bounds->first + bounds->second) + resolved.target_lane_offset_m;
                    } else {
                        // Fallback 3.5 m nominal lane width if target lane not modeled.
                        double nominal = (tgt_lane > 0)
                                             ? ((static_cast<double>(tgt_lane) - 0.5) * 3.5)
                                             : ((static_cast<double>(tgt_lane) + 0.5) * 3.5);
                        t_to = nominal + resolved.target_lane_offset_m;
                    }
                }
                double delta_t = t_to - t_from;
                resolved.target_lateral_offset_m = (actor_lane > 0) ? -delta_t : delta_t;
            }
        }

        std::string shape = ToLowerCopy(resolved.dynamics_shape);
        std::string dim = ToLowerCopy(resolved.dynamics_dimension);
        if (shape == "step") {
            resolved.duration_s = 0.05;
        } else if (dim == "time") {
            resolved.duration_s = std::max(0.05, resolved.dynamics_value);
        } else if (dim == "distance") {
            double spd = std::max(0.5, cur_speed);
            resolved.duration_s = std::max(0.05, resolved.dynamics_value / spd);
        } else if (dim == "rate") {
            double rate = std::max(0.1, resolved.dynamics_value);
            resolved.duration_s = std::max(0.05, std::abs(resolved.target_lateral_offset_m) / rate);
        }
    } else if (resolved.type == ScenarioActionType::kLaneOffsetAction &&
               resolved.resolve_lane_offset_at_trigger) {
        auto actor_st = sample_entity(resolved.target_entity);
        if (actor_st && ctx.road != nullptr) {
            auto qr_actor = ctx.road->QueryPosition(actor_st->pose.translation);
            if (qr_actor.ok && qr_actor.Best()) {
                const auto* best = qr_actor.Best();
                int32_t actor_lane = best->lane_id != 0 ? best->lane_id : -1;
                double actor_lane_center_t = 0.0;
                if (const auto* road_def = ctx.road->Geometry().FindRoad(best->road_id)) {
                    int32_t sec_idx = ctx.road->Geometry().FindLaneSectionIndex(*road_def, best->s);
                    if (auto bounds = ctx.road->Geometry().LaneLateralBounds(
                            *road_def, sec_idx, actor_lane, best->s)) {
                        actor_lane_center_t = 0.5 * (bounds->first + bounds->second);
                    }
                }
                double cur_offset = best->t - actor_lane_center_t;
                double desired_offset = resolved.raw_lane_offset_value;
                if (resolved.lane_offset_is_relative) {
                    double ref_offset = cur_offset;
                    if (auto ref_st = sample_entity(resolved.lane_offset_ref_entity)) {
                        auto qr_ref = ctx.road->QueryPosition(ref_st->pose.translation);
                        if (qr_ref.ok && qr_ref.Best()) {
                            const auto* rbest = qr_ref.Best();
                            double ref_center_t = 0.0;
                            if (const auto* rdef = ctx.road->Geometry().FindRoad(rbest->road_id)) {
                                int32_t rsec =
                                    ctx.road->Geometry().FindLaneSectionIndex(*rdef, rbest->s);
                                if (auto rbounds = ctx.road->Geometry().LaneLateralBounds(
                                        *rdef, rsec, rbest->lane_id, rbest->s)) {
                                    ref_center_t = 0.5 * (rbounds->first + rbounds->second);
                                }
                            }
                            ref_offset = rbest->t - ref_center_t;
                        }
                    }
                    desired_offset = ref_offset + resolved.raw_lane_offset_value;
                }
                double delta_t = desired_offset - cur_offset;
                resolved.target_lateral_offset_m = (actor_lane > 0) ? -delta_t : delta_t;
                double acc = std::max(0.2, resolved.max_lateral_acc);
                resolved.duration_s = std::max(0.05, std::sqrt(4.0 * std::abs(delta_t) / acc));
            }
        }
    } else if (resolved.type == ScenarioActionType::kFollowTrajectoryAction &&
               resolved.trajectory_timing_relative) {
        // Shift relative waypoint times by trigger fire time once and clear the flag
        // so downstream motion models see exact absolute simulation timestamps.
        for (auto& wp : resolved.waypoints) {
            wp.time = wp.time + ctx.current_time;
        }
        resolved.trajectory_timing_relative = false;
    }

    return resolved;
}

bool ScenarioExecutor::EvaluateConditionWithHistory(ScenarioCondition& cond,
                                                    const ScenarioEvalContext& ctx,
                                                    bool is_cascade_pass) {
    // Freeze non-storyboard condition results across same-timestamp cascade passes (iter > 0)
    // so an Act+Event simultaneous cascade does not lose a rising edge observed on iter == 0.
    if (is_cascade_pass &&
        cond.kind != ConditionKind::kStoryboardElementState &&
        cond.has_cached_eval_time &&
        cond.cached_eval_time == ctx.current_time) {
        return cond.cached_eval_result;
    }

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

    bool final_result = edge_triggered;
    if (cond.delay > RationalTime(0, 1)) {
        if (edge_triggered && !cond.delay_pending) {
            cond.delay_pending = true;
            cond.delay_expire_time = ctx.current_time + cond.delay;
        }
        if (cond.delay_pending && ctx.current_time >= cond.delay_expire_time) {
            cond.delay_pending = false;
            final_result = true;
        } else {
            final_result = false;
        }
    }

    cond.has_cached_eval_time = true;
    cond.cached_eval_time = ctx.current_time;
    cond.cached_eval_result = final_result;
    return final_result;
}

bool ScenarioExecutor::EvaluateTrigger(ScenarioTrigger& trigger,
                                       const ScenarioEvalContext& ctx,
                                       bool is_cascade_pass) {
    // CRITICAL: NEVER short-circuit condition history updates!
    // Evaluate every condition in every group so edge/delay state stays exact.
    bool any_group_true = false;
    for (auto& group : trigger.groups) {
        bool group_all_true = !group.conditions.empty();
        for (auto& cond : group.conditions) {
            bool c_val = EvaluateConditionWithHistory(cond, ctx, is_cascade_pass);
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

    // 0. Transition any running multi-second events whose action duration has now elapsed
    //    to kComplete BEFORE evaluating triggers for this timestamp.
    if (!pending_completions_.empty()) {
        std::vector<PendingEventCompletion> remaining;
        remaining.reserve(pending_completions_.size());
        for (const auto& pc : pending_completions_) {
            if (pc.complete_time <= ctx.current_time) {
                SetStoryboardElementState(pc.element_name, StoryboardElementState::kComplete);
            } else {
                remaining.push_back(pc);
            }
        }
        pending_completions_ = std::move(remaining);
    }

    std::set<std::string> visited_signatures;
    visited_signatures.insert(BuildCascadeSignature());

    for (uint32_t iter = 0; iter < max_cascade_depth_; ++iter) {
        bool any_fired_this_pass = false;
        report.cascade_iterations = iter + 1;

        for (auto& trig : triggers_) {
            if (trig.single_shot && trig.fired_once) continue;

            // Always evaluate to update all condition histories on pass 0;
            // on subsequent cascade passes, re-evaluate storyboard-dependent triggers
            // while freezing non-storyboard condition edges from pass 0.
            if (iter > 0) {
                bool has_sb_cond = false;
                for (const auto& g : trig.groups) {
                    for (const auto& c : g.conditions) {
                        if (c.kind == ConditionKind::kStoryboardElementState) has_sb_cond = true;
                    }
                }
                if (!has_sb_cond) continue;
            }

            if (EvaluateTrigger(trig, ctx, iter > 0)) {
                trig.fired_once = true;
                any_fired_this_pass = true;

                TriggerFireLogEntry log_entry;
                log_entry.trigger_name = trig.name;
                log_entry.eval_time = ctx.current_time;

                double max_action_duration_s = 0.0;

                for (const auto& raw_act : trig.actions) {
                    if (raw_act.type == ScenarioActionType::kSetStoryboardState) {
                        SetStoryboardElementState(raw_act.target_element_name,
                                                  ParseStoryboardState(raw_act.target_element_state));
                        ActionApplyResult sb_res;
                        sb_res.accepted = true;
                        sb_res.action_id = raw_act.action_id;
                        sb_res.requested_time = ctx.current_time;
                        sb_res.effective_time = ctx.current_time;
                        log_entry.action_results.push_back(std::move(sb_res));
                    } else {
                        ScenarioAction act = ResolveActionAtTriggerTime(raw_act, ctx, models);
                        if (act.type == ScenarioActionType::kSpeedAction ||
                            act.type == ScenarioActionType::kLaneChangeAction ||
                            act.type == ScenarioActionType::kLaneOffsetAction) {
                            max_action_duration_s =
                                std::max(max_action_duration_s, std::max(0.0, act.duration_s));
                        } else if (act.type == ScenarioActionType::kFollowTrajectoryAction &&
                                   !act.waypoints.empty()) {
                            double traj_dur = std::max(
                                0.0, (act.waypoints.back().time - ctx.current_time).ToSecondsDouble());
                            max_action_duration_s = std::max(max_action_duration_s, traj_dur);
                        }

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

                // Track Event lifecycle duration (Standby -> Running -> Complete)
                // instead of marking multi-second events complete immediately at fire time.
                if (!trig.completion_element_name.empty()) {
                    if (max_action_duration_s <= 1e-6) {
                        SetStoryboardElementState(trig.completion_element_name,
                                                  StoryboardElementState::kComplete);
                    } else {
                        SetStoryboardElementState(trig.completion_element_name,
                                                  StoryboardElementState::kRunning);
                        int64_t dur_us =
                            static_cast<int64_t>(std::llround(max_action_duration_s * 1e6));
                        pending_completions_.push_back(PendingEventCompletion{
                            trig.completion_element_name,
                            ctx.current_time + RationalTime::FromMicroseconds(dur_us),
                        });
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

// ---------------------------------------------------------------------------
// Complete Deterministic Checkpoint Export / Import
// ---------------------------------------------------------------------------

ParametricMotionModelCheckpoint ParametricMotionModel::ExportCheckpointState() const {
    ParametricMotionModelCheckpoint cp;
    cp.entity = entity_;
    cp.base_pos = base_pos_;
    cp.base_yaw = base_yaw_;
    cp.long_segments.reserve(long_segments_.size());
    for (const auto& s : long_segments_) {
        cp.long_segments.push_back(ParametricLongSegmentCheckpoint{
            s.t0, s.s0, s.v0, s.v_target, s.duration_s});
    }
    cp.lat_segments.reserve(lat_segments_.size());
    for (const auto& s : lat_segments_) {
        cp.lat_segments.push_back(ParametricLatSegmentCheckpoint{
            s.t0, s.d0, s.delta_m, s.duration_s});
    }
    cp.period = period_;
    cp.last_commit_time = last_commit_time_;
    cp.next_update_time = next_update_time_;
    cp.periodic_updates = periodic_updates_;
    cp.split_steps = split_steps_;
    return cp;
}

bool ParametricMotionModel::ImportCheckpointState(const ParametricMotionModelCheckpoint& cp) {
    if (cp.entity.IsValid()) {
        entity_ = cp.entity;
    }
    base_pos_ = cp.base_pos;
    base_yaw_ = cp.base_yaw;
    long_segments_.clear();
    long_segments_.reserve(cp.long_segments.size());
    for (const auto& s : cp.long_segments) {
        long_segments_.push_back(LongSegment{s.t0, s.s0, s.v0, s.v_target, s.duration_s});
    }
    lat_segments_.clear();
    lat_segments_.reserve(cp.lat_segments.size());
    for (const auto& s : cp.lat_segments) {
        lat_segments_.push_back(LatSegment{s.t0, s.d0, s.delta_m, s.duration_s});
    }
    period_ = cp.period;
    last_commit_time_ = cp.last_commit_time;
    next_update_time_ = cp.next_update_time;
    periodic_updates_ = cp.periodic_updates;
    split_steps_ = cp.split_steps;
    return true;
}

KinematicMotionModelCheckpoint KinematicMotionModel::ExportCheckpointState() const {
    KinematicMotionModelCheckpoint cp;
    cp.entity = entity_;
    cp.pose = pose_;
    cp.yaw_rad = yaw_rad_;
    cp.speed_mps = speed_mps_;
    cp.target_speed_mps = target_speed_mps_;
    cp.lateral_remaining_m = lateral_remaining_m_;
    cp.lateral_speed_mps = lateral_speed_mps_;
    cp.velocity = velocity_;
    cp.accel = accel_;
    cp.pending_action = pending_action_;
    cp.pending_effective_time = pending_effective_time_;
    cp.period = period_;
    cp.last_commit_time = last_commit_time_;
    cp.next_update_time = next_update_time_;
    cp.next_regular_grid_time = next_regular_grid_time_;
    cp.allow_split_step = allow_split_step_;
    cp.periodic_updates = periodic_updates_;
    cp.split_steps = split_steps_;
    return cp;
}

bool KinematicMotionModel::ImportCheckpointState(const KinematicMotionModelCheckpoint& cp) {
    if (cp.entity.IsValid()) {
        entity_ = cp.entity;
    }
    pose_ = cp.pose;
    yaw_rad_ = cp.yaw_rad;
    speed_mps_ = cp.speed_mps;
    target_speed_mps_ = cp.target_speed_mps;
    lateral_remaining_m_ = cp.lateral_remaining_m;
    lateral_speed_mps_ = cp.lateral_speed_mps;
    velocity_ = cp.velocity;
    accel_ = cp.accel;
    pending_action_ = cp.pending_action;
    pending_effective_time_ = cp.pending_effective_time;
    period_ = cp.period;
    last_commit_time_ = cp.last_commit_time;
    next_update_time_ = cp.next_update_time;
    next_regular_grid_time_ = cp.next_regular_grid_time;
    allow_split_step_ = cp.allow_split_step;
    periodic_updates_ = cp.periodic_updates;
    split_steps_ = cp.split_steps;
    return true;
}

NpcLodCheckpointState NpcLodManager::ExportCheckpointState() const {
    NpcLodCheckpointState cp;
    cp.f_min_hz = f_min_hz_;
    cp.distance_tiers = distance_tiers_;
    cp.spatial_cell_size_m = spatial_cell_size_m_;
    cp.max_transition_history = max_transition_history_;
    cp.total_transitions_recorded = total_transitions_recorded_;
    cp.actors.reserve(actors_.size());
    for (const auto& kv : actors_) {
        cp.actors.push_back(NpcLodActorCheckpoint{
            kv.second.profile,
            kv.second.current_rate_hz,
            kv.second.last_transition_time,
            kv.second.has_transitioned});
    }
    std::sort(cp.actors.begin(), cp.actors.end(),
              [](const NpcLodActorCheckpoint& a, const NpcLodActorCheckpoint& b) {
                  return a.profile.actor_id < b.profile.actor_id;
              });
    cp.transitions = transitions_;
    cp.gap_alerts = gap_alerts_;
    return cp;
}

bool NpcLodManager::ImportCheckpointState(const NpcLodCheckpointState& cp) {
    SetDistanceTiers(cp.distance_tiers);
    if (!cp.distance_tiers.enabled) {
        f_min_hz_ = std::max(1.0, cp.f_min_hz);
    }
    SetSpatialCellSizeM(cp.spatial_cell_size_m);
    max_transition_history_ = cp.max_transition_history;
    total_transitions_recorded_ = cp.total_transitions_recorded;

    actors_.clear();
    for (const auto& a : cp.actors) {
        if (!a.profile.actor_id.IsValid()) continue;
        ActorLodState st;
        st.profile = a.profile;
        std::sort(st.profile.allowed_tiers_hz.begin(), st.profile.allowed_tiers_hz.end());
        st.current_rate_hz = a.current_rate_hz;
        st.last_transition_time = a.last_transition_time;
        st.has_transitioned = a.has_transitioned;
        actors_[a.profile.actor_id] = std::move(st);
    }
    transitions_ = cp.transitions;
    gap_alerts_ = cp.gap_alerts;
    has_cached_tick_ = false;
    cached_actors_.clear();
    return true;
}

ScenarioExecutorCheckpointState ScenarioExecutor::ExportCheckpointState() const {
    ScenarioExecutorCheckpointState cp;
    cp.max_cascade_depth = max_cascade_depth_;
    cp.trigger_states.reserve(triggers_.size());
    for (const auto& trig : triggers_) {
        ScenarioTriggerCheckpoint tc;
        tc.name = trig.name;
        tc.fired_once = trig.fired_once;
        tc.group_conditions.reserve(trig.groups.size());
        for (const auto& g : trig.groups) {
            std::vector<ScenarioConditionCheckpoint> g_conds;
            g_conds.reserve(g.conditions.size());
            for (const auto& c : g.conditions) {
                g_conds.push_back(ScenarioConditionCheckpoint{
                    c.first_eval_flag,
                    c.last_raw_value,
                    c.delay_pending,
                    c.delay_expire_time,
                    c.eval_count,
                    c.has_cached_eval_time,
                    c.cached_eval_time,
                    c.cached_eval_result,
                });
            }
            tc.group_conditions.push_back(std::move(g_conds));
        }
        cp.trigger_states.push_back(std::move(tc));
    }
    cp.storyboard_states = storyboard_states_;
    cp.pending_completions.reserve(pending_completions_.size());
    for (const auto& pc : pending_completions_) {
        cp.pending_completions.push_back(PendingEventCompletionCheckpoint{
            pc.element_name, pc.complete_time});
    }
    cp.fire_history = fire_history_;
    return cp;
}

bool ScenarioExecutor::ImportCheckpointState(const ScenarioExecutorCheckpointState& cp) {
    // Validate trigger topology matches BEFORE mutating any executor state.
    if (cp.trigger_states.size() != triggers_.size()) {
        return false;
    }
    for (size_t ti = 0; ti < triggers_.size(); ++ti) {
        const auto& tc = cp.trigger_states[ti];
        const auto& trig = triggers_[ti];
        if (tc.name != trig.name || tc.group_conditions.size() != trig.groups.size()) {
            return false;
        }
        for (size_t gi = 0; gi < trig.groups.size(); ++gi) {
            if (tc.group_conditions[gi].size() != trig.groups[gi].conditions.size()) {
                return false;
            }
        }
    }

    max_cascade_depth_ = std::max<uint32_t>(2, cp.max_cascade_depth);
    for (size_t ti = 0; ti < triggers_.size(); ++ti) {
        const auto& tc = cp.trigger_states[ti];
        auto& trig = triggers_[ti];
        trig.fired_once = tc.fired_once;
        for (size_t gi = 0; gi < trig.groups.size(); ++gi) {
            for (size_t ci = 0; ci < trig.groups[gi].conditions.size(); ++ci) {
                const auto& cc = tc.group_conditions[gi][ci];
                auto& c = trig.groups[gi].conditions[ci];
                c.first_eval_flag = cc.first_eval_flag;
                c.last_raw_value = cc.last_raw_value;
                c.delay_pending = cc.delay_pending;
                c.delay_expire_time = cc.delay_expire_time;
                c.eval_count = cc.eval_count;
                c.has_cached_eval_time = cc.has_cached_eval_time;
                c.cached_eval_time = cc.cached_eval_time;
                c.cached_eval_result = cc.cached_eval_result;
            }
        }
    }
    storyboard_states_ = cp.storyboard_states;
    pending_completions_.clear();
    pending_completions_.reserve(cp.pending_completions.size());
    for (const auto& pc : cp.pending_completions) {
        pending_completions_.push_back(PendingEventCompletion{pc.element_name, pc.complete_time});
    }
    fire_history_ = cp.fire_history;
    return true;
}

}  // namespace gs
