#include "simulation/sampling/state_sampling_service.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace gs {

namespace {

constexpr double kTwoPiD = 2.0 * kPiD;

__int128 Gcd128(__int128 a, __int128 b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) {
        __int128 t = a % b;
        a = b;
        b = t;
    }
    return a == 0 ? 1 : a;
}

unsigned __int128 MulModU128(unsigned __int128 a,
                             unsigned __int128 b,
                             unsigned __int128 mod) {
    if (mod <= 1) return 0;
    unsigned __int128 res = 0;
    a %= mod;
    while (b > 0) {
        if (b & 1u) {
            if (res >= mod - a) {
                res -= (mod - a);
            } else {
                res += a;
            }
        }
        if (a >= mod - a) {
            a -= (mod - a);
        } else {
            a += a;
        }
        b >>= 1u;
    }
    return res;
}

bool IsHardBreakpoint(BreakpointReason r) {
    return r == BreakpointReason::kCollision ||
           r == BreakpointReason::kTeleport ||
           r == BreakpointReason::kDestroy;
}

}  // namespace

float SampledActorState::WrappedWheelAngleRad() const {
    double a = std::fmod(static_cast<double>(cumulative_wheel_angle_rad), kTwoPiD);
    if (a < 0.0) a += kTwoPiD;
    return static_cast<float>(a);
}

StateSamplingService::StateSamplingService(RunBatchId run_batch, size_t max_ring_capacity)
    : run_batch_(run_batch),
      max_ring_capacity_(std::max<size_t>(2, max_ring_capacity)) {}

void StateSamplingService::Reset(RunBatchId new_run_batch) {
    std::unique_lock<std::shared_mutex> lock(mu_);
    run_batch_ = new_run_batch;
    history_version_ = 0;
    buffers_.clear();
    actor_roles_.clear();
}

void StateSamplingService::SetActorRole(EntityId entity, const std::string& role) {
    if (!entity.IsValid()) return;
    std::unique_lock<std::shared_mutex> lock(mu_);
    actor_roles_[entity] = role;
}

std::string StateSamplingService::GetActorRoleLocked(EntityId entity) const {
    auto it = actor_roles_.find(entity);
    return it == actor_roles_.end() ? std::string{} : it->second;
}

std::string StateSamplingService::GetActorRole(EntityId entity) const {
    std::shared_lock<std::shared_mutex> lock(mu_);
    return GetActorRoleLocked(entity);
}

void StateSamplingService::RecordSegment(const ActorHistoryRecord& record) {
    std::unique_lock<std::shared_mutex> lock(mu_);
    RecordSegmentLocked(record);
}

void StateSamplingService::RecordSegmentLocked(const ActorHistoryRecord& record) {
    if (!record.entity.IsValid()) return;
    if (record.run_batch != 0 && record.run_batch != run_batch_) return;

    ActorRingBuffer& buf = buffers_[record.entity];
    buf.entity = record.entity;

    ActorHistoryRecord stored = record;
    stored.run_batch = run_batch_;
    if (stored.segment.is_breakpoint && stored.breakpoint_start == BreakpointReason::kNone &&
        stored.breakpoint_end == BreakpointReason::kNone) {
        stored.breakpoint_start = BreakpointReason::kCollision;
    }

    // Maintain chronological ordering by t_end (and t_start).
    if (!buf.segments.empty() && stored.segment.t_start < buf.segments.back().segment.t_start) {
        auto pos = std::upper_bound(
            buf.segments.begin(), buf.segments.end(), stored.segment.t_start,
            [](const RationalTime& lhs, const ActorHistoryRecord& rhs) {
                return lhs < rhs.segment.t_start;
            });
        buf.segments.insert(pos, stored);
    } else {
        buf.segments.push_back(stored);
    }

    while (buf.segments.size() > max_ring_capacity_) {
        buf.segments.pop_front();
        buf.had_eviction = true;
    }
    if (!buf.segments.empty()) {
        buf.earliest_retained_time = buf.segments.front().segment.t_start;
    }

    DiscreteEventRecord disc;
    disc.run_batch = run_batch_;
    disc.entity = record.entity;
    disc.effective_time = stored.segment.t_end;
    disc.state = stored.discrete_state;
    disc.breakpoint = stored.breakpoint_end != BreakpointReason::kNone
                          ? stored.breakpoint_end
                          : stored.breakpoint_start;
    RecordDiscreteEventLocked(disc);

    ++history_version_;
}

void StateSamplingService::RecordPointState(EntityId entity,
                                            RationalTime time,
                                            const Transform3f& pose,
                                            const Vec3f& velocity,
                                            const Vec3f& acceleration,
                                            const Vec3f& angular_velocity,
                                            float steering_angle_rad,
                                            float cumulative_wheel_angle_rad,
                                            const DiscreteActorState& discrete_state,
                                            BreakpointReason breakpoint,
                                            bool has_valid_derivatives) {
    std::unique_lock<std::shared_mutex> lock(mu_);
    ActorHistoryRecord rec;
    rec.run_batch = run_batch_;
    rec.entity = entity;
    rec.segment.entity = entity;
    rec.segment.t_start = time;
    rec.segment.t_end = time;
    rec.segment.pose_start = pose;
    rec.segment.pose_end = pose;
    rec.segment.vel_start = velocity;
    rec.segment.vel_end = velocity;
    rec.segment.accel = acceleration;
    rec.segment.angular_vel = angular_velocity;
    rec.segment.has_analytic_eval = false;
    rec.segment.is_breakpoint = IsHardBreakpoint(breakpoint);
    rec.steering_angle_start_rad = steering_angle_rad;
    rec.steering_angle_end_rad = steering_angle_rad;
    rec.cumulative_wheel_angle_start_rad = cumulative_wheel_angle_rad;
    rec.cumulative_wheel_angle_end_rad = cumulative_wheel_angle_rad;
    rec.discrete_state = discrete_state;
    rec.breakpoint_start = breakpoint;
    rec.breakpoint_end = breakpoint;
    rec.has_valid_derivatives = has_valid_derivatives;
    RecordSegmentLocked(rec);
}

void StateSamplingService::RecordDiscreteEvent(const DiscreteEventRecord& event) {
    std::unique_lock<std::shared_mutex> lock(mu_);
    RecordDiscreteEventLocked(event);
}

void StateSamplingService::RecordDiscreteEventLocked(const DiscreteEventRecord& event) {
    if (!event.entity.IsValid()) return;
    if (event.run_batch != 0 && event.run_batch != run_batch_) return;

    ActorRingBuffer& buf = buffers_[event.entity];
    buf.entity = event.entity;

    DiscreteEventRecord stored = event;
    stored.run_batch = run_batch_;

    if (!buf.discrete_events.empty() &&
        stored.effective_time < buf.discrete_events.back().effective_time) {
        auto pos = std::upper_bound(
            buf.discrete_events.begin(), buf.discrete_events.end(), stored.effective_time,
            [](const RationalTime& lhs, const DiscreteEventRecord& rhs) {
                return lhs < rhs.effective_time;
            });
        buf.discrete_events.insert(pos, stored);
    } else {
        buf.discrete_events.push_back(stored);
    }

    const size_t max_disc = max_ring_capacity_ * 2;
    while (buf.discrete_events.size() > max_disc) {
        buf.discrete_events.pop_front();
    }
    ++history_version_;
}

void StateSamplingService::MarkEntityDestroyed(EntityId entity, RationalTime destroy_time) {
    if (!entity.IsValid()) return;
    std::unique_lock<std::shared_mutex> lock(mu_);
    ActorRingBuffer& buf = buffers_[entity];
    buf.entity = entity;
    buf.destroyed = true;
    buf.destroy_time = destroy_time;

    DiscreteEventRecord ev;
    ev.run_batch = run_batch_;
    ev.entity = entity;
    ev.effective_time = destroy_time;
    ev.state.alive = false;
    ev.breakpoint = BreakpointReason::kDestroy;
    RecordDiscreteEventLocked(ev);
}

bool StateSamplingService::HasHistory(EntityId entity) const {
    std::shared_lock<std::shared_mutex> lock(mu_);
    auto it = buffers_.find(entity);
    return it != buffers_.end() && !it->second.segments.empty();
}

size_t StateSamplingService::SegmentCount(EntityId entity) const {
    std::shared_lock<std::shared_mutex> lock(mu_);
    auto it = buffers_.find(entity);
    return it == buffers_.end() ? 0 : it->second.segments.size();
}

std::optional<RationalTime> StateSamplingService::LatestCommittedTime(EntityId entity) const {
    std::shared_lock<std::shared_mutex> lock(mu_);
    auto it = buffers_.find(entity);
    if (it == buffers_.end() || it->second.segments.empty()) return std::nullopt;
    return it->second.segments.back().segment.t_end;
}

Vec3f StateSamplingService::InterpolatePositionLinear(const Vec3f& p0, const Vec3f& p1, double u) {
    double one_minus_u = 1.0 - u;
    return {
        static_cast<float>(one_minus_u * static_cast<double>(p0.x) + u * static_cast<double>(p1.x)),
        static_cast<float>(one_minus_u * static_cast<double>(p0.y) + u * static_cast<double>(p1.y)),
        static_cast<float>(one_minus_u * static_cast<double>(p0.z) + u * static_cast<double>(p1.z)),
    };
}

Vec3f StateSamplingService::InterpolatePositionHermite(const Vec3f& p0, const Vec3f& v0,
                                                       const Vec3f& p1, const Vec3f& v1,
                                                       double h, double u) {
    double u2 = u * u;
    double u3 = u2 * u;
    double h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    double h10 = (u3 - 2.0 * u2 + u) * h;
    double h01 = -2.0 * u3 + 3.0 * u2;
    double h11 = (u3 - u2) * h;
    return {
        static_cast<float>(h00 * p0.x + h10 * v0.x + h01 * p1.x + h11 * v1.x),
        static_cast<float>(h00 * p0.y + h10 * v0.y + h01 * p1.y + h11 * v1.y),
        static_cast<float>(h00 * p0.z + h10 * v0.z + h01 * p1.z + h11 * v1.z),
    };
}

Vec3f StateSamplingService::InterpolateVelocityHermite(const Vec3f& p0, const Vec3f& v0,
                                                       const Vec3f& p1, const Vec3f& v1,
                                                       double h, double u) {
    if (h <= 1e-12) return v0;
    double u2 = u * u;
    double dh00 = (6.0 * u2 - 6.0 * u) / h;
    double dh10 = 3.0 * u2 - 4.0 * u + 1.0;
    double dh01 = (-6.0 * u2 + 6.0 * u) / h;
    double dh11 = 3.0 * u2 - 2.0 * u;
    return {
        static_cast<float>(dh00 * p0.x + dh10 * v0.x + dh01 * p1.x + dh11 * v1.x),
        static_cast<float>(dh00 * p0.y + dh10 * v0.y + dh01 * p1.y + dh11 * v1.y),
        static_cast<float>(dh00 * p0.z + dh10 * v0.z + dh01 * p1.z + dh11 * v1.z),
    };
}

Quatf StateSamplingService::IntegrateOrientation(const Quatf& q0,
                                                 const Vec3f& angular_vel,
                                                 double dt_s) {
    double omega_mag = std::sqrt(
        static_cast<double>(angular_vel.x) * angular_vel.x +
        static_cast<double>(angular_vel.y) * angular_vel.y +
        static_cast<double>(angular_vel.z) * angular_vel.z);
    if (omega_mag <= 1e-12 || std::abs(dt_s) <= 1e-12) {
        return q0.Normalized();
    }
    Vec3f axis{
        static_cast<float>(angular_vel.x / omega_mag),
        static_cast<float>(angular_vel.y / omega_mag),
        static_cast<float>(angular_vel.z / omega_mag),
    };
    Quatf dq = Quatf::FromAxisAngle(axis, static_cast<float>(omega_mag * dt_s));
    return (dq * q0).Normalized();
}

DiscreteActorState StateSamplingService::LookupDiscreteState(
    const ActorRingBuffer& buf,
    RationalTime t,
    const DiscreteActorState& fallback) const {
    if (buf.discrete_events.empty()) return fallback;
    // Piecewise-constant hold: latest discrete event with effective_time <= t.
    const DiscreteEventRecord* chosen = nullptr;
    for (const auto& ev : buf.discrete_events) {
        if (ev.effective_time <= t) {
            chosen = &ev;
        } else {
            break;
        }
    }
    return chosen ? chosen->state : fallback;
}

SampledActorState StateSamplingService::EvaluateWithinRecord(
    const ActorRingBuffer& buf,
    const ActorHistoryRecord& rec,
    RationalTime t,
    const StateSamplePolicy& policy) const {
    SampledActorState out;
    out.entity = rec.entity;
    out.target_time = t;
    out.source_time_start = rec.segment.t_start;
    out.source_time_end = rec.segment.t_end;

    // Exact endpoint hits.
    if (t == rec.segment.t_end) {
        out.status = SampleStatus::kAvailable;
        out.eval_method = SampleEvalMethod::kExactCommit;
        out.pose = rec.segment.pose_end;
        out.velocity = rec.segment.vel_end;
        out.acceleration = rec.segment.accel;
        out.angular_velocity = rec.segment.angular_vel;
        out.steering_angle_rad = rec.steering_angle_end_rad;
        out.cumulative_wheel_angle_rad = rec.cumulative_wheel_angle_end_rad;
        out.discrete_state = LookupDiscreteState(buf, t, rec.discrete_state);
        return out;
    }
    if (t == rec.segment.t_start) {
        out.status = SampleStatus::kAvailable;
        out.eval_method = SampleEvalMethod::kExactCommit;
        out.pose = rec.segment.pose_start;
        out.velocity = rec.segment.vel_start;
        out.acceleration = rec.segment.accel;
        out.angular_velocity = rec.segment.angular_vel;
        out.steering_angle_rad = rec.steering_angle_start_rad;
        out.cumulative_wheel_angle_rad = rec.cumulative_wheel_angle_start_rad;
        out.discrete_state = LookupDiscreteState(buf, t, rec.discrete_state);
        return out;
    }

    double h = (rec.segment.t_end - rec.segment.t_start).ToSecondsDouble();
    double dt = (t - rec.segment.t_start).ToSecondsDouble();
    double u = h > 1e-12 ? std::clamp(dt / h, 0.0, 1.0) : 0.0;

    // Analytic segment evaluation takes priority when marked analytic.
    if (rec.segment.has_analytic_eval) {
        out.status = SampleStatus::kAvailable;
        out.eval_method = SampleEvalMethod::kAnalytic;
        double half_dt2 = 0.5 * dt * dt;
        out.pose.translation = {
            static_cast<float>(rec.segment.pose_start.translation.x +
                               rec.segment.vel_start.x * dt +
                               rec.segment.accel.x * half_dt2),
            static_cast<float>(rec.segment.pose_start.translation.y +
                               rec.segment.vel_start.y * dt +
                               rec.segment.accel.y * half_dt2),
            static_cast<float>(rec.segment.pose_start.translation.z +
                               rec.segment.vel_start.z * dt +
                               rec.segment.accel.z * half_dt2),
        };
        out.pose.rotation = Quatf::Slerp(rec.segment.pose_start.rotation,
                                         rec.segment.pose_end.rotation,
                                         static_cast<float>(u));
        out.velocity = {
            static_cast<float>(rec.segment.vel_start.x + rec.segment.accel.x * dt),
            static_cast<float>(rec.segment.vel_start.y + rec.segment.accel.y * dt),
            static_cast<float>(rec.segment.vel_start.z + rec.segment.accel.z * dt),
        };
        out.acceleration = rec.segment.accel;
        out.angular_velocity = rec.segment.angular_vel;
        out.steering_angle_rad = static_cast<float>(
            (1.0 - u) * rec.steering_angle_start_rad + u * rec.steering_angle_end_rad);
        out.cumulative_wheel_angle_rad = static_cast<float>(
            (1.0 - u) * rec.cumulative_wheel_angle_start_rad +
            u * rec.cumulative_wheel_angle_end_rad);
        out.discrete_state = LookupDiscreteState(buf, t, rec.discrete_state);
        return out;
    }

    if (policy.mode == StateSamplingMode::kAnalyticOnly) {
        out.status = SampleStatus::kUnavailable;
        out.failure_reason = "analytic_only_policy_without_analytic_segment";
        return out;
    }

    // Discontinuity inside the segment itself cannot be interpolated.
    if (rec.segment.is_breakpoint) {
        out.status = SampleStatus::kUnavailable;
        out.failure_reason = "breakpoint_crossed";
        return out;
    }

    out.status = SampleStatus::kAvailable;
    if (policy.position_interp == PositionInterpMethod::kHermite && rec.has_valid_derivatives) {
        out.eval_method = SampleEvalMethod::kHermiteInterp;
        out.pose.translation = InterpolatePositionHermite(
            rec.segment.pose_start.translation, rec.segment.vel_start,
            rec.segment.pose_end.translation, rec.segment.vel_end, h, u);
        out.velocity = InterpolateVelocityHermite(
            rec.segment.pose_start.translation, rec.segment.vel_start,
            rec.segment.pose_end.translation, rec.segment.vel_end, h, u);
    } else {
        out.eval_method = SampleEvalMethod::kLinearInterp;
        out.pose.translation = InterpolatePositionLinear(
            rec.segment.pose_start.translation, rec.segment.pose_end.translation, u);
        out.velocity = InterpolatePositionLinear(rec.segment.vel_start, rec.segment.vel_end, u);
    }
    out.pose.rotation = Quatf::Slerp(rec.segment.pose_start.rotation,
                                     rec.segment.pose_end.rotation,
                                     static_cast<float>(u));
    out.acceleration = rec.segment.accel;
    out.angular_velocity = rec.segment.angular_vel;
    out.steering_angle_rad = static_cast<float>(
        (1.0 - u) * rec.steering_angle_start_rad + u * rec.steering_angle_end_rad);
    out.cumulative_wheel_angle_rad = static_cast<float>(
        (1.0 - u) * rec.cumulative_wheel_angle_start_rad +
        u * rec.cumulative_wheel_angle_end_rad);
    out.discrete_state = LookupDiscreteState(buf, t, rec.discrete_state);
    return out;
}

SampledActorState StateSamplingService::EvaluateBetweenRecords(
    const ActorRingBuffer& buf,
    const ActorHistoryRecord& prev,
    const ActorHistoryRecord& next,
    RationalTime t,
    const StateSamplePolicy& policy) const {
    SampledActorState out;
    out.entity = prev.entity;
    out.target_time = t;
    out.source_time_start = prev.segment.t_end;
    out.source_time_end = next.segment.t_start;

    if (policy.mode == StateSamplingMode::kAnalyticOnly) {
        out.status = SampleStatus::kUnavailable;
        out.failure_reason = "analytic_only_policy_gap";
        return out;
    }

    // Block interpolation across any breakpoint (collision, teleport, destroy).
    if (IsHardBreakpoint(prev.breakpoint_end) ||
        IsHardBreakpoint(next.breakpoint_start) ||
        prev.segment.is_breakpoint || next.segment.is_breakpoint) {
        out.status = SampleStatus::kUnavailable;
        out.failure_reason = "breakpoint_crossed";
        return out;
    }

    // Also block if any discrete breakpoint event occurred strictly within (t0, t1].
    for (const auto& ev : buf.discrete_events) {
        if (ev.effective_time > prev.segment.t_end && ev.effective_time <= next.segment.t_start &&
            IsHardBreakpoint(ev.breakpoint)) {
            out.status = SampleStatus::kUnavailable;
            out.failure_reason = "breakpoint_crossed";
            return out;
        }
    }

    double h = (next.segment.t_start - prev.segment.t_end).ToSecondsDouble();
    if (h <= 1e-12) {
        out.status = SampleStatus::kUnavailable;
        out.failure_reason = "degenerate_interval";
        return out;
    }
    double u = std::clamp((t - prev.segment.t_end).ToSecondsDouble() / h, 0.0, 1.0);

    out.status = SampleStatus::kAvailable;
    bool use_hermite = policy.position_interp == PositionInterpMethod::kHermite &&
                       prev.has_valid_derivatives && next.has_valid_derivatives;
    if (use_hermite) {
        out.eval_method = SampleEvalMethod::kHermiteInterp;
        out.pose.translation = InterpolatePositionHermite(
            prev.segment.pose_end.translation, prev.segment.vel_end,
            next.segment.pose_start.translation, next.segment.vel_start, h, u);
        out.velocity = InterpolateVelocityHermite(
            prev.segment.pose_end.translation, prev.segment.vel_end,
            next.segment.pose_start.translation, next.segment.vel_start, h, u);
    } else {
        out.eval_method = SampleEvalMethod::kLinearInterp;
        out.pose.translation = InterpolatePositionLinear(
            prev.segment.pose_end.translation, next.segment.pose_start.translation, u);
        out.velocity = InterpolatePositionLinear(prev.segment.vel_end, next.segment.vel_start, u);
    }

    out.pose.rotation = Quatf::Slerp(prev.segment.pose_end.rotation,
                                     next.segment.pose_start.rotation,
                                     static_cast<float>(u));
    out.acceleration = InterpolatePositionLinear(prev.segment.accel, next.segment.accel, u);
    out.angular_velocity = InterpolatePositionLinear(
        prev.segment.angular_vel, next.segment.angular_vel, u);
    out.steering_angle_rad = static_cast<float>(
        (1.0 - u) * prev.steering_angle_end_rad + u * next.steering_angle_start_rad);
    out.cumulative_wheel_angle_rad = static_cast<float>(
        (1.0 - u) * prev.cumulative_wheel_angle_end_rad +
        u * next.cumulative_wheel_angle_start_rad);
    out.discrete_state = LookupDiscreteState(buf, t, prev.discrete_state);
    return out;
}

SampledActorState StateSamplingService::ExtrapolateFromRecord(
    const ActorRingBuffer& buf,
    const ActorHistoryRecord& rec,
    RationalTime t,
    const StateSamplePolicy& policy,
    const std::string& role) const {
    SampledActorState out;
    out.entity = rec.entity;
    out.target_time = t;
    out.source_time_start = rec.segment.t_end;
    out.source_time_end = rec.segment.t_end;

    double dt_s = (t - rec.segment.t_end).ToSecondsDouble();
    double dt_ms = dt_s * 1000.0;
    out.extrapolation_horizon_ms = dt_ms;

    if (IsHardBreakpoint(rec.breakpoint_end) || rec.segment.is_breakpoint) {
        out.status = SampleStatus::kUnavailable;
        out.failure_reason = "extrapolation_blocked_by_breakpoint";
        return out;
    }

    if (!rec.has_valid_derivatives) {
        out.status = SampleStatus::kUnavailable;
        out.failure_reason = "invalid_derivatives_for_extrapolation";
        return out;
    }

    double max_h_ms = policy.EffectiveMaxHorizonMs(role);
    if (dt_ms > max_h_ms + 1e-9) {
        out.status = SampleStatus::kUnavailable;
        out.failure_reason = "extrapolation_exceeds_max_horizon";
        return out;
    }

    out.status = SampleStatus::kAvailable;
    if (policy.extrapolation_model == ExtrapolationModel::kConstantAcceleration) {
        out.eval_method = SampleEvalMethod::kConstAccelExtrap;
        double half_dt2 = 0.5 * dt_s * dt_s;
        out.pose.translation = {
            static_cast<float>(rec.segment.pose_end.translation.x +
                               rec.segment.vel_end.x * dt_s +
                               rec.segment.accel.x * half_dt2),
            static_cast<float>(rec.segment.pose_end.translation.y +
                               rec.segment.vel_end.y * dt_s +
                               rec.segment.accel.y * half_dt2),
            static_cast<float>(rec.segment.pose_end.translation.z +
                               rec.segment.vel_end.z * dt_s +
                               rec.segment.accel.z * half_dt2),
        };
        out.velocity = {
            static_cast<float>(rec.segment.vel_end.x + rec.segment.accel.x * dt_s),
            static_cast<float>(rec.segment.vel_end.y + rec.segment.accel.y * dt_s),
            static_cast<float>(rec.segment.vel_end.z + rec.segment.accel.z * dt_s),
        };
        out.acceleration = rec.segment.accel;
    } else {
        out.eval_method = SampleEvalMethod::kConstVelExtrap;
        out.pose.translation = {
            static_cast<float>(rec.segment.pose_end.translation.x +
                               rec.segment.vel_end.x * dt_s),
            static_cast<float>(rec.segment.pose_end.translation.y +
                               rec.segment.vel_end.y * dt_s),
            static_cast<float>(rec.segment.pose_end.translation.z +
                               rec.segment.vel_end.z * dt_s),
        };
        out.velocity = rec.segment.vel_end;
        out.acceleration = Vec3f{};
    }

    out.pose.rotation = IntegrateOrientation(
        rec.segment.pose_end.rotation, rec.segment.angular_vel, dt_s);
    out.angular_velocity = rec.segment.angular_vel;
    out.steering_angle_rad = rec.steering_angle_end_rad;

    // Extrapolate cumulative wheel angle using speed / nominal wheel radius when segment had rate.
    double seg_dur = (rec.segment.t_end - rec.segment.t_start).ToSecondsDouble();
    float wheel_rate = 0.0f;
    if (seg_dur > 1e-9) {
        wheel_rate = static_cast<float>(
            (rec.cumulative_wheel_angle_end_rad - rec.cumulative_wheel_angle_start_rad) / seg_dur);
    }
    out.cumulative_wheel_angle_rad =
        rec.cumulative_wheel_angle_end_rad + static_cast<float>(wheel_rate * dt_s);
    out.discrete_state = LookupDiscreteState(buf, t, rec.discrete_state);
    return out;
}

SampledActorState StateSamplingService::SampleAt(EntityId actor_id,
                                                 RationalTime t,
                                                 const StateSamplePolicy& policy,
                                                 const std::string& role_override) const {
    std::shared_lock<std::shared_mutex> lock(mu_);
    return SampleAtLocked(actor_id, t, policy, role_override);
}

SampledActorState StateSamplingService::SampleAtLocked(EntityId actor_id,
                                                       RationalTime t,
                                                       const StateSamplePolicy& policy,
                                                       const std::string& role_override) const {
    SampledActorState out;
    out.entity = actor_id;
    out.target_time = t;

    if (!actor_id.IsValid()) {
        out.status = SampleStatus::kUnavailable;
        out.failure_reason = "invalid_entity_id";
        return out;
    }

    auto it = buffers_.find(actor_id);
    if (it == buffers_.end() || it->second.segments.empty()) {
        out.status = SampleStatus::kUnavailable;
        out.failure_reason = "actor_history_missing_or_generation_mismatch";
        return out;
    }

    const ActorRingBuffer& buf = it->second;
    if (buf.destroyed && t >= buf.destroy_time) {
        out.status = SampleStatus::kUnavailable;
        out.failure_reason = "actor_destroyed";
        return out;
    }

    if (t < buf.segments.front().segment.t_start) {
        out.status = SampleStatus::kUnavailable;
        out.failure_reason = buf.had_eviction ? "history_evicted" : "before_actor_spawn";
        return out;
    }

    // 1. Check if t falls directly inside any stored segment [t_start, t_end].
    // Scan in reverse so latest committed event wins at shared boundary timestamps.
    for (auto rit = buf.segments.rbegin(); rit != buf.segments.rend(); ++rit) {
        if (t >= rit->segment.t_start && t <= rit->segment.t_end) {
            return EvaluateWithinRecord(buf, *rit, t, policy);
        }
    }

    // 2. Check if t falls in a gap between two adjacent committed records.
    for (size_t i = 0; i + 1 < buf.segments.size(); ++i) {
        const auto& prev = buf.segments[i];
        const auto& next = buf.segments[i + 1];
        if (t > prev.segment.t_end && t < next.segment.t_start) {
            if (policy.mode == StateSamplingMode::kLatest) {
                SampledActorState latest = EvaluateWithinRecord(buf, prev, prev.segment.t_end, policy);
                latest.target_time = t;
                latest.eval_method = SampleEvalMethod::kLatestHold;
                return latest;
            }
            if (policy.mode == StateSamplingMode::kExtrapolate) {
                std::string role = role_override.empty() ? GetActorRoleLocked(actor_id) : role_override;
                return ExtrapolateFromRecord(buf, prev, t, policy, role);
            }
            return EvaluateBetweenRecords(buf, prev, next, t, policy);
        }
    }

    // 3. t > latest committed segment's t_end.
    const auto& latest = buf.segments.back();
    if (t > latest.segment.t_end) {
        switch (policy.mode) {
            case StateSamplingMode::kInterpolate:
                out.status = SampleStatus::kWaitingForFutureState;
                out.source_time_start = latest.segment.t_end;
                out.failure_reason = "waiting_for_future_endpoint";
                return out;
            case StateSamplingMode::kLatest: {
                SampledActorState res = EvaluateWithinRecord(buf, latest, latest.segment.t_end, policy);
                res.target_time = t;
                res.eval_method = SampleEvalMethod::kLatestHold;
                return res;
            }
            case StateSamplingMode::kExtrapolate: {
                std::string role = role_override.empty() ? GetActorRoleLocked(actor_id) : role_override;
                return ExtrapolateFromRecord(buf, latest, t, policy, role);
            }
            case StateSamplingMode::kAnalyticOnly:
                out.status = SampleStatus::kUnavailable;
                out.failure_reason = "analytic_segment_not_covering_target_time";
                return out;
        }
    }

    out.status = SampleStatus::kUnavailable;
    out.failure_reason = "unmatched_time";
    return out;
}

SampleBatchResult StateSamplingService::SampleBatch(const std::vector<EntityId>& actor_ids,
                                                    RationalTime t,
                                                    const StateSamplePolicy& policy) const {
    std::shared_lock<std::shared_mutex> lock(mu_);
    SampleBatchResult result;
    result.run_batch = run_batch_;
    result.target_time = t;
    result.history_version = history_version_;
    result.samples.reserve(actor_ids.size());

    for (const EntityId& id : actor_ids) {
        SampledActorState s = SampleAtLocked(id, t, policy);
        if (s.status == SampleStatus::kWaitingForFutureState) {
            result.any_waiting_for_future = true;
            result.all_available = false;
        } else if (s.status != SampleStatus::kAvailable) {
            result.all_available = false;
        }
        result.samples.push_back(std::move(s));
    }
    return result;
}

SampleRangeResult StateSamplingService::SampleRange(const std::vector<EntityId>& actor_ids,
                                                    RationalTime begin,
                                                    RationalTime end,
                                                    const StateSamplePolicy& /*policy*/) const {
    std::shared_lock<std::shared_mutex> lock(mu_);
    SampleRangeResult result;
    result.run_batch = run_batch_;
    result.begin = begin;
    result.end = end;
    result.history_version = history_version_;
    result.actors.reserve(actor_ids.size());

    for (const EntityId& id : actor_ids) {
        ActorRangeHistory ah;
        ah.entity = id;

        auto it = buffers_.find(id);
        if (it == buffers_.end() || it->second.segments.empty()) {
            ah.status = SampleStatus::kUnavailable;
            ah.failure_reason = "actor_history_missing_or_generation_mismatch";
            result.actors.push_back(std::move(ah));
            continue;
        }

        const ActorRingBuffer& buf = it->second;
        if (begin < buf.segments.front().segment.t_start) {
            ah.status = SampleStatus::kUnavailable;
            ah.failure_reason = buf.had_eviction ? "history_evicted" : "before_actor_spawn";
            result.actors.push_back(std::move(ah));
            continue;
        }
        if (end > buf.segments.back().segment.t_end) {
            if (buf.destroyed && end >= buf.destroy_time) {
                ah.status = SampleStatus::kUnavailable;
                ah.failure_reason = "actor_destroyed";
            } else {
                ah.status = SampleStatus::kWaitingForFutureState;
                ah.failure_reason = "range_end_in_future";
            }
            result.actors.push_back(std::move(ah));
            continue;
        }

        ah.status = SampleStatus::kAvailable;
        for (const auto& rec : buf.segments) {
            if (rec.segment.t_end >= begin && rec.segment.t_start <= end) {
                ah.segments.push_back(rec);
            }
        }
        for (const auto& ev : buf.discrete_events) {
            if (ev.effective_time >= begin && ev.effective_time <= end) {
                ah.discrete_events.push_back(ev);
            }
        }
        result.actors.push_back(std::move(ah));
    }

    return result;
}

SamplingHorizonCheckResult StateSamplingService::ValidateSamplingHorizon(
    const SamplingHorizonCheckRequest& req) {
    SamplingHorizonCheckResult res;
    res.configured_max_horizon_ms = req.configured_max_horizon_ms;
    res.calibrated_error_limit_ms = req.calibrated_error_limit_ms;

    if (req.sensor_spec.rate_num <= 0 || req.sensor_spec.rate_den <= 0 ||
        req.actor_spec.rate_num <= 0 || req.actor_spec.rate_den <= 0) {
        res.ok = false;
        res.error_code = SimErrorCode::kInvalidFrequency;
        res.message = "Sampling and actor rates must be strictly positive";
        return res;
    }

    RationalTime p_sensor = RationalTime::FromRateHz(req.sensor_spec.rate_num, req.sensor_spec.rate_den);
    RationalTime p_actor = RationalTime::FromRateHz(req.actor_spec.rate_num, req.actor_spec.rate_den);

    if (req.sensor_spec.phase < RationalTime(0, 1) || req.sensor_spec.phase >= p_sensor ||
        req.actor_spec.phase < RationalTime(0, 1) || req.actor_spec.phase >= p_actor) {
        res.ok = false;
        res.error_code = SimErrorCode::kInvalidArgument;
        res.message = "Phase offset must lie in [0, period)";
        return res;
    }

    // Exact closed-form O(1) worst-case age using 128-bit rational arithmetic (zero truncation,
    // zero floating-point loop drift):
    //   Let P_s / P_a = a / b in lowest terms (gcd(a, b) = 1, b >= 1).
    //   As n ranges over 0..b-1, (n * a) mod b covers every residue {0, 1, ..., b-1}.
    //   Let delta = ((phi_s - phi_a) / P_a) mod 1 in [0, 1), and f = (b * delta) mod 1 in [0, 1).
    //   Then max_n age(n) / P_a = ((b - 1) + f) / b = 1 - (1 - f) / b.
    __int128 num_ratio = static_cast<__int128>(p_sensor.num) * static_cast<__int128>(p_actor.den);
    __int128 den_ratio = static_cast<__int128>(p_sensor.den) * static_cast<__int128>(p_actor.num);
    __int128 g = Gcd128(num_ratio, den_ratio);
    const unsigned __int128 b = static_cast<unsigned __int128>(den_ratio / g);

    const RationalTime phi_diff = req.sensor_spec.phase - req.actor_spec.phase;
    __int128 pn = static_cast<__int128>(phi_diff.num) * static_cast<__int128>(p_actor.den);
    __int128 pd = static_cast<__int128>(phi_diff.den) * static_cast<__int128>(p_actor.num);
    __int128 gp = Gcd128(pn, pd);
    pn /= gp;
    pd /= gp;

    __int128 pn_mod = pn % pd;
    if (pn_mod < 0) {
        pn_mod += pd;
    }
    const unsigned __int128 f_num = MulModU128(
        b, static_cast<unsigned __int128>(pn_mod), static_cast<unsigned __int128>(pd));
    const double f = static_cast<double>(f_num) / static_cast<double>(pd);
    const double worst_fraction = (b == 1)
                                      ? f
                                      : (1.0 - (1.0 - f) / static_cast<double>(b));
    const double worst_sample_age_ms = p_actor.ToSecondsDouble() * 1000.0 * worst_fraction;

    res.worst_state_age_ms = worst_sample_age_ms +
                             std::max(0.0, req.sensor_spec.exposure_span_ms) +
                             std::max(0.0, req.actor_spec.input_delay_ms) +
                             std::max(0.0, req.lod_handoff_jitter_ms);

    if (req.configured_max_horizon_ms > req.calibrated_error_limit_ms + 1e-9) {
        res.ok = false;
        res.error_code = SimErrorCode::kInvalidArgument;
        res.message = "Configured max_horizon_ms exceeds calibrated error limit";
        return res;
    }

    if (res.worst_state_age_ms > req.configured_max_horizon_ms + 1e-9) {
        res.ok = false;
        res.error_code = SimErrorCode::kInvalidArgument;
        res.message = "Worst-case state age exceeds configured max_horizon_ms";
        return res;
    }

    res.ok = true;
    res.error_code = SimErrorCode::kOk;
    res.message = "Sampling horizon valid";
    return res;
}

}  // namespace gs
