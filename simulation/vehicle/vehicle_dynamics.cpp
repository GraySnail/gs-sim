#include "simulation/vehicle/vehicle_dynamics.hpp"

#include <algorithm>
#include <cmath>

namespace gs {

namespace {

constexpr float kGravityMps2 = 9.81f;

float Quantize(float value, double step) {
    if (step <= 0.0) return value;
    return static_cast<float>(std::round(static_cast<double>(value) / step) * step);
}

std::vector<WheelDynamicState> MakeFourWheels(float mass_kg) {
    std::vector<WheelDynamicState> w(4);
    float load = mass_kg * kGravityMps2 * 0.25f;
    w[0].axle_index = 0; w[0].side = WheelSide::kLeft;  w[0].tire_load_n = load;
    w[1].axle_index = 0; w[1].side = WheelSide::kRight; w[1].tire_load_n = load;
    w[2].axle_index = 1; w[2].side = WheelSide::kLeft;  w[2].tire_load_n = load;
    w[3].axle_index = 1; w[3].side = WheelSide::kRight; w[3].tire_load_n = load;
    return w;
}

}  // namespace

// ---------------------------------------------------------------------------
// ActuatorChannel
// ---------------------------------------------------------------------------

ActuatorChannel::ActuatorChannel(const ActuatorConfig& cfg) : cfg_(cfg) {}

void ActuatorChannel::SetCommand(float commanded_value,
                                 RationalTime latch_time,
                                 uint64_t audit_id,
                                 float rate_limit_override) {
    latest_command_ = commanded_value;

    // Bypass for external dynamics skips deadband, saturation, delay, and lag completely.
    if (cfg_.bypass_for_external_dynamics) {
        delay_line_.clear();
        active_delayed_target_ = commanded_value;
        active_audit_id_ = audit_id;
        active_rate_limit_override_ = 0.0f;
        output_ = commanded_value;
        output_rate_ = 0.0f;
        saturated_ = false;
        first_response_time_ = latch_time;
        settled_time_ = latch_time;
        awaiting_first_response_ = false;
        awaiting_settled_ = false;
        return;
    }

    // Apply deadband and saturation to the target setpoint.
    float target = commanded_value;
    if (std::abs(target) < cfg_.deadband) {
        target = 0.0f;
    }
    if (target > cfg_.max_value) {
        target = cfg_.max_value;
        saturated_ = true;
    } else if (target < cfg_.min_value) {
        target = cfg_.min_value;
        saturated_ = true;
    } else {
        saturated_ = false;
    }

    int64_t delay_us = static_cast<int64_t>(std::llround(std::max(0.0, cfg_.pure_delay_s) * 1e6));
    RationalTime ready_t = latch_time + RationalTime::FromMicroseconds(delay_us);
    float eff_override = (std::isfinite(rate_limit_override) && rate_limit_override > 0.0f)
                             ? rate_limit_override
                             : 0.0f;
    delay_line_.push_back(DelayedInput{ready_t, target, audit_id, eff_override});
}

void ActuatorChannel::IntegrateWindow(double dt_s) {
    if (dt_s <= 0.0) return;
    float desired = active_delayed_target_;

    // First-order lag response if time_constant_s > 0.
    if (cfg_.time_constant_s > 1e-9) {
        double alpha = 1.0 - std::exp(-dt_s / cfg_.time_constant_s);
        desired = static_cast<float>(output_ + alpha * (active_delayed_target_ - output_));
    }

    // Rate limit |dy/dt| <= effective_max_rate_per_s.
    float eff_rate = cfg_.max_rate_per_s;
    if (active_rate_limit_override_ > 0.0f) {
        eff_rate = std::min(eff_rate, active_rate_limit_override_);
    }
    float max_delta = static_cast<float>(eff_rate * dt_s);
    float delta = std::clamp(desired - output_, -max_delta, max_delta);
    output_ = std::clamp(output_ + delta, cfg_.min_value, cfg_.max_value);
}

float ActuatorChannel::Advance(RationalTime t_now,
                               double dt_s,
                               VehicleControlManager* audit_sink) {
    if (cfg_.bypass_for_external_dynamics) {
        if (audit_sink && active_audit_id_ != 0) {
            if (first_response_time_) {
                audit_sink->MarkActuatorFirstResponse(active_audit_id_, *first_response_time_);
            }
            if (settled_time_) {
                audit_sink->MarkActuatorSettled(active_audit_id_, *settled_time_);
            }
        }
        last_advance_time_ = t_now;
        has_last_advance_time_ = true;
        return output_;
    }

    const int64_t step_us = static_cast<int64_t>(std::llround(std::max(0.0, dt_s) * 1e6));
    RationalTime t_cursor =
        has_last_advance_time_ ? last_advance_time_ : (t_now - RationalTime::FromMicroseconds(step_us));
    if (t_cursor > t_now) {
        t_cursor = t_now - RationalTime::FromMicroseconds(step_us);
    }

    const float prev_step_output = output_;

    auto activate_input = [&](const DelayedInput& inp) {
        active_delayed_target_ = inp.target_value;
        active_audit_id_ = inp.audit_id;
        active_rate_limit_override_ = inp.rate_limit_override;
        output_at_command_ = output_;
        awaiting_first_response_ = (inp.audit_id != 0);
        awaiting_settled_ = (inp.audit_id != 0);
        first_response_time_.reset();
        settled_time_.reset();
    };

    auto record_response = [&](RationalTime eval_t, float before_output) {
        if (active_audit_id_ == 0) return;
        bool target_already_matched =
            std::abs(output_at_command_ - active_delayed_target_) <= cfg_.settled_tolerance;
        if (awaiting_first_response_ &&
            (std::abs(output_ - before_output) > 1e-6f || target_already_matched)) {
            awaiting_first_response_ = false;
            first_response_time_ = eval_t;
            if (audit_sink) {
                audit_sink->MarkActuatorFirstResponse(active_audit_id_, eval_t);
            }
        }
        bool no_newer_pending = delay_line_.empty();
        if (awaiting_settled_ && no_newer_pending &&
            std::abs(output_ - active_delayed_target_) <= cfg_.settled_tolerance) {
            awaiting_settled_ = false;
            settled_time_ = eval_t;
            if (audit_sink) {
                audit_sink->MarkActuatorSettled(active_audit_id_, eval_t);
            }
        }
    };

    // Process inputs maturing strictly inside (t_cursor, t_now) with exact sub-step integration.
    bool integrated_any = false;
    while (!delay_line_.empty() && delay_line_.front().ready_time <= t_now) {
        const RationalTime ready_t = delay_line_.front().ready_time;
        if (ready_t > t_cursor && ready_t < t_now) {
            double pre_dt = (ready_t - t_cursor).ToSecondsDouble();
            float before_pre = output_;
            IntegrateWindow(pre_dt);
            record_response(ready_t, before_pre);
            t_cursor = ready_t;
            integrated_any = true;
        }
        DelayedInput inp = delay_line_.front();
        delay_line_.pop_front();
        activate_input(inp);
    }

    // Integrate remaining sub-window [t_cursor, t_now] (or full dt_s when boundary-aligned).
    double rem_dt = integrated_any ? std::max(0.0, (t_now - t_cursor).ToSecondsDouble()) : dt_s;
    float before_rem = output_;
    if (rem_dt > 0.0) {
        IntegrateWindow(rem_dt);
    }
    output_rate_ = (dt_s > 0.0) ? static_cast<float>((output_ - prev_step_output) / dt_s) : 0.0f;
    record_response(t_now, before_rem);

    last_advance_time_ = t_now;
    has_last_advance_time_ = true;
    return output_;
}

void ActuatorChannel::Reset(float initial_output) {
    delay_line_.clear();
    latest_command_ = initial_output;
    active_delayed_target_ = initial_output;
    active_audit_id_ = 0;
    active_rate_limit_override_ = 0.0f;
    output_ = initial_output;
    output_rate_ = 0.0f;
    saturated_ = false;
    awaiting_first_response_ = false;
    awaiting_settled_ = false;
    first_response_time_.reset();
    settled_time_.reset();
    has_last_advance_time_ = false;
    last_advance_time_ = RationalTime{};
}

ChassisCapabilityManifest IVehicleDynamicsModel::BuildChassisCapabilities(double rate_hz) const {
    return ChassisCapabilityManifest::ForFmi2(State().vehicle_id, rate_hz);
}

// ---------------------------------------------------------------------------
// ConstantVelocityVehicleModel ("builtin/constant_velocity")
// ---------------------------------------------------------------------------

ConstantVelocityVehicleModel::ConstantVelocityVehicleModel(EntityId vehicle_id,
                                                           const Transform3f& initial_pose,
                                                           float speed_mps,
                                                           float wheel_radius_m)
    : speed_mps_(speed_mps), wheel_radius_m_(std::max(0.1f, wheel_radius_m)) {
    state_.vehicle_id = vehicle_id;
    state_.pose_enu = initial_pose;
    Vec3f fwd_enu = initial_pose.TransformDirection({1.0f, 0.0f, 0.0f}).Normalized();
    state_.velocity_enu = fwd_enu * speed_mps_;
    state_.body_velocity_mps = {speed_mps_, 0.0f, 0.0f};
    state_.speed_mps = std::abs(speed_mps_);
    state_.is_stationary = std::abs(speed_mps_) < 1e-3f;
    state_.actual_gear = GearRequest::kDrive;
    state_.wheels = MakeFourWheels(1500.0f);
    for (auto& w : state_.wheels) {
        w.linear_speed_mps = speed_mps_;
        w.angular_vel_radps = speed_mps_ / wheel_radius_m_;
    }
}

MotionSegment ConstantVelocityVehicleModel::Step(RationalTime t_start,
                                                 RationalTime t_end,
                                                 const LatchedDomainValues& latched,
                                                 VehicleControlManager* /*control_mgr*/) {
    double dt = (t_end - t_start).ToSecondsDouble();
    Transform3f pose_start = state_.pose_enu;
    Vec3f vel_start = state_.velocity_enu;

    Vec3f fwd_enu = pose_start.TransformDirection({1.0f, 0.0f, 0.0f}).Normalized();
    Vec3f vel_enu = fwd_enu * speed_mps_;

    Transform3f pose_end = pose_start;
    pose_end.translation = {
        static_cast<float>(static_cast<double>(pose_start.translation.x) + vel_enu.x * dt),
        static_cast<float>(static_cast<double>(pose_start.translation.y) + vel_enu.y * dt),
        static_cast<float>(static_cast<double>(pose_start.translation.z) + vel_enu.z * dt),
    };

    double dist = std::abs(static_cast<double>(speed_mps_) * dt);
    state_.sim_time = t_end;
    state_.pose_enu = pose_end;
    state_.velocity_enu = vel_enu;
    state_.acceleration_enu = Vec3f{};
    state_.body_velocity_mps = {speed_mps_, 0.0f, 0.0f};
    state_.speed_mps = std::abs(speed_mps_);
    state_.is_stationary = state_.speed_mps < 1e-3f;
    state_.odometer_m += dist;

    float d_wheel = static_cast<float>((static_cast<double>(speed_mps_) * dt) / wheel_radius_m_);
    state_.cumulative_wheel_angle_rad += d_wheel;
    for (auto& w : state_.wheels) {
        w.linear_speed_mps = speed_mps_;
        w.angular_vel_radps = speed_mps_ / wheel_radius_m_;
        w.cumulative_angle_rad = state_.cumulative_wheel_angle_rad;
    }

    if (latched.has_lighting) {
        state_.commanded_lighting_mask = latched.lighting_mask;
        state_.actual_lighting_mask =
            latched.lighting_mask & LightingMask::kAllDriverControllable;
    }

    MotionSegment seg;
    seg.entity = state_.vehicle_id;
    seg.t_start = t_start;
    seg.t_end = t_end;
    seg.pose_start = pose_start;
    seg.pose_end = pose_end;
    seg.vel_start = vel_start;
    seg.vel_end = vel_enu;
    seg.accel = Vec3f{};
    seg.angular_vel = Vec3f{};
    seg.has_analytic_eval = true;
    seg.is_breakpoint = false;
    return seg;
}

void ConstantVelocityVehicleModel::SetWheelFault(size_t wheel_index, bool fault) {
    if (wheel_index < state_.wheels.size()) {
        state_.wheels[wheel_index].fault = fault;
    }
}

void ConstantVelocityVehicleModel::CommitSolvedState(const Transform3f& pose,
                                                     const Vec3f& vel,
                                                     const Vec3f& ang_vel) {
    state_.pose_enu = pose;
    state_.velocity_enu = vel;
    state_.angular_velocity_radps = ang_vel;
    Vec3f fwd_enu = pose.TransformDirection({1.0f, 0.0f, 0.0f}).Normalized();
    speed_mps_ = vel.Dot(fwd_enu);
    state_.body_velocity_mps = {speed_mps_, 0.0f, 0.0f};
    state_.speed_mps = std::abs(speed_mps_);
    state_.is_stationary = state_.speed_mps < 1e-3f;
    for (auto& w : state_.wheels) {
        w.linear_speed_mps = speed_mps_;
        w.angular_vel_radps = speed_mps_ / wheel_radius_m_;
    }
}

ChassisCapabilityManifest ConstantVelocityVehicleModel::BuildChassisCapabilities(
    double rate_hz) const {
    return ChassisCapabilityManifest::ForConstantVelocity(state_.vehicle_id, rate_hz);
}

// ---------------------------------------------------------------------------
// KinematicBicycleModel
// ---------------------------------------------------------------------------

KinematicBicycleModel::KinematicBicycleModel(EntityId vehicle_id,
                                             const Transform3f& initial_pose,
                                             float initial_speed_mps,
                                             const KinematicBicycleParams& params)
    : params_(params),
      steer_actuator_(params.steering_actuator),
      long_actuator_(params.longitudinal_actuator),
      v_long_mps_(initial_speed_mps) {
    state_.vehicle_id = vehicle_id;
    state_.pose_enu = initial_pose;

    // Extract initial yaw from rotation quaternion (rotated +X axis in XY plane).
    Vec3f fwd = initial_pose.TransformDirection({1.0f, 0.0f, 0.0f});
    yaw_rad_ = std::atan2(static_cast<double>(fwd.y), static_cast<double>(fwd.x));

    state_.velocity_enu = {
        static_cast<float>(v_long_mps_ * std::cos(yaw_rad_)),
        static_cast<float>(v_long_mps_ * std::sin(yaw_rad_)),
        0.0f,
    };
    state_.body_velocity_mps = {static_cast<float>(v_long_mps_), 0.0f, 0.0f};
    state_.speed_mps = static_cast<float>(std::abs(v_long_mps_));
    state_.is_stationary = state_.speed_mps < 1e-3f;
    state_.actual_gear = std::abs(v_long_mps_) > 1e-3 ? GearRequest::kDrive : GearRequest::kPark;
    state_.wheels = MakeFourWheels(params_.mass_kg);

    // Ensure actuator clamp respects physical steering / acceleration limits.
    ActuatorConfig sc = steer_actuator_.Config();
    sc.min_value = std::max(sc.min_value, -params_.max_front_wheel_angle_rad);
    sc.max_value = std::min(sc.max_value, params_.max_front_wheel_angle_rad);
    steer_actuator_.Configure(sc);

    ActuatorConfig lc = long_actuator_.Config();
    lc.min_value = std::max(lc.min_value, -params_.max_decel_mps2);
    lc.max_value = std::min(lc.max_value, params_.max_accel_mps2);
    long_actuator_.Configure(lc);
}

MotionSegment KinematicBicycleModel::Step(RationalTime t_start,
                                          RationalTime t_end,
                                          const LatchedDomainValues& latched,
                                          VehicleControlManager* control_mgr) {
    double dt = std::max(0.0, (t_end - t_start).ToSecondsDouble());
    Transform3f pose_start = state_.pose_enu;
    Vec3f vel_start = state_.velocity_enu;

    // 1. Gear shift interlock processing (independent of parking brake).
    if (latched.has_gear && latched.gear_audit_id != last_gear_audit_id_) {
        last_gear_audit_id_ = latched.gear_audit_id;
        GearRequest req = latched.gear;
        bool reject = false;
        std::string reject_msg;

        if (req == GearRequest::kPark && std::abs(v_long_mps_) > params_.gear_interlock_speed_mps) {
            reject = true;
            reject_msg = "Cannot shift into Park while moving";
        } else if (req == GearRequest::kReverse && v_long_mps_ > params_.gear_interlock_speed_mps) {
            reject = true;
            reject_msg = "Cannot shift into Reverse while moving forward";
        } else if (req == GearRequest::kDrive && v_long_mps_ < -params_.gear_interlock_speed_mps) {
            reject = true;
            reject_msg = "Cannot shift into Drive while moving backward";
        }

        if (reject) {
            state_.shift_state = GearShiftState::kRejected;
            if (control_mgr && latched.gear_audit_id != 0) {
                control_mgr->MarkGearInterlockRejected(latched.gear_audit_id, reject_msg);
            }
        } else {
            state_.actual_gear = req;
            state_.shift_state = GearShiftState::kCompleted;
        }
    }

    // 2. Parking brake (strictly independent from P gear).
    if (latched.has_parking_brake) {
        state_.parking_brake_engaged = latched.parking_brake_engage;
    }

    // 3. Feed newly latched lateral setpoint into steering actuator.
    if (latched.has_lateral && latched.lateral_audit_id != last_lat_audit_id_) {
        last_lat_audit_id_ = latched.lateral_audit_id;
        float target_front_rad = 0.0f;
        float front_rate_limit = 0.0f;
        switch (latched.lateral_mode) {
            case LateralMode::kSteeringWheelAngleRad:
                target_front_rad = latched.lateral_value / params_.steering_ratio;
                if (latched.lateral_rate_limit > 0.0f) {
                    front_rate_limit = latched.lateral_rate_limit / std::max(1.0f, params_.steering_ratio);
                }
                break;
            case LateralMode::kFrontWheelAngleRad:
                target_front_rad = latched.lateral_value;
                front_rate_limit = latched.lateral_rate_limit;
                break;
            case LateralMode::kCurvatureInvM:
                target_front_rad = std::atan(params_.wheelbase_m * latched.lateral_value);
                if (latched.lateral_rate_limit > 0.0f) {
                    front_rate_limit = latched.lateral_rate_limit * params_.wheelbase_m;
                }
                break;
            case LateralMode::kNone:
                break;
        }
        steer_actuator_.SetCommand(target_front_rad, latched.lateral_latch_time,
                                   latched.lateral_audit_id, front_rate_limit);
    }

    // 4. Feed newly latched longitudinal setpoint into longitudinal actuator.
    float pedal_throttle = 0.0f;
    float pedal_brake = 0.0f;
    if (latched.link_loss_stop_active) {
        long_actuator_.SetCommand(-params_.max_decel_mps2 * 0.6f, t_start, 0);
        pedal_brake = 0.6f;
    } else if (latched.has_longitudinal && latched.longitudinal_audit_id != last_long_audit_id_) {
        last_long_audit_id_ = latched.longitudinal_audit_id;
        float target_accel = 0.0f;
        if (latched.longitudinal_mode == LongitudinalMode::kTargetAccelMps2) {
            target_accel = latched.target_accel_mps2;
        } else if (latched.longitudinal_mode == LongitudinalMode::kThrottleBrakePedal) {
            target_accel = latched.throttle * params_.max_accel_mps2 -
                           latched.brake * params_.max_decel_mps2;
        }
        long_actuator_.SetCommand(target_accel, latched.longitudinal_latch_time,
                                  latched.longitudinal_audit_id);
    }

    if (latched.has_longitudinal &&
        latched.longitudinal_mode == LongitudinalMode::kThrottleBrakePedal &&
        !latched.link_loss_stop_active) {
        pedal_throttle = latched.throttle;
        pedal_brake = latched.brake;
    }

    // Advance actuators to t_end.
    float delta_front = steer_actuator_.Advance(t_end, dt, control_mgr);
    float raw_accel_cmd = long_actuator_.Advance(t_end, dt, control_mgr);

    // Apply gear & parking brake constraints to longitudinal acceleration.
    double actual_accel = 0.0;
    bool braking_active = false;

    if (state_.parking_brake_engaged || state_.actual_gear == GearRequest::kPark) {
        // Parking brake or P gear brings vehicle to a halt and holds stationary.
        if (std::abs(v_long_mps_) > 1e-4) {
            double decel = std::min(std::abs(v_long_mps_) / std::max(dt, 1e-6),
                                    static_cast<double>(params_.parking_brake_decel_mps2));
            actual_accel = (v_long_mps_ > 0.0) ? -decel : decel;
            braking_active = true;
        } else {
            v_long_mps_ = 0.0;
            actual_accel = 0.0;
        }
    } else if (state_.actual_gear == GearRequest::kNeutral) {
        // Neutral: no drive propulsion, only braking deceleration.
        if (raw_accel_cmd < 0.0f && std::abs(v_long_mps_) > 1e-4) {
            double decel = std::min(std::abs(v_long_mps_) / std::max(dt, 1e-6),
                                    static_cast<double>(-raw_accel_cmd));
            actual_accel = (v_long_mps_ > 0.0) ? -decel : decel;
            braking_active = (-raw_accel_cmd) >= params_.brake_light_decel_threshold_mps2;
        }
    } else if (state_.actual_gear == GearRequest::kReverse) {
        // Reverse: positive propulsion drives backward (-v_long); braking opposes motion.
        if (raw_accel_cmd >= 0.0f) {
            actual_accel = -static_cast<double>(raw_accel_cmd);
        } else {
            braking_active = (-raw_accel_cmd) >= params_.brake_light_decel_threshold_mps2;
            if (v_long_mps_ < -1e-4) {
                double decel = std::min(std::abs(v_long_mps_) / std::max(dt, 1e-6),
                                        static_cast<double>(-raw_accel_cmd));
                actual_accel = decel;
            }
        }
    } else {
        // Drive gear: positive accel accelerates forward, negative accel brakes down to 0.
        if (raw_accel_cmd >= 0.0f) {
            actual_accel = static_cast<double>(raw_accel_cmd);
        } else {
            braking_active = (-raw_accel_cmd) >= params_.brake_light_decel_threshold_mps2;
            if (v_long_mps_ > 1e-4) {
                double decel = std::min(v_long_mps_ / std::max(dt, 1e-6),
                                        static_cast<double>(-raw_accel_cmd));
                actual_accel = -decel;
            }
        }
    }

    if (pedal_brake > 0.05f || latched.link_loss_stop_active) {
        braking_active = true;
    }

    // Midpoint (RK2) kinematic bicycle integration.
    double v_new = v_long_mps_ + actual_accel * dt;
    if (state_.actual_gear == GearRequest::kDrive) {
        v_new = std::clamp(v_new, 0.0, static_cast<double>(params_.max_speed_mps));
    } else if (state_.actual_gear == GearRequest::kReverse) {
        v_new = std::clamp(v_new, -static_cast<double>(params_.max_reverse_speed_mps), 0.0);
    } else if (state_.actual_gear == GearRequest::kPark || state_.parking_brake_engaged) {
        if ((v_long_mps_ > 0.0 && v_new < 0.0) || (v_long_mps_ < 0.0 && v_new > 0.0)) {
            v_new = 0.0;
        }
    }

    double v_mid = 0.5 * (v_long_mps_ + v_new);
    double yaw_rate = (v_mid / static_cast<double>(params_.wheelbase_m)) *
                      std::tan(static_cast<double>(delta_front));
    double yaw_mid = yaw_rad_ + 0.5 * yaw_rate * dt;

    double new_x = static_cast<double>(pose_start.translation.x) + v_mid * std::cos(yaw_mid) * dt;
    double new_y = static_cast<double>(pose_start.translation.y) + v_mid * std::sin(yaw_mid) * dt;
    double new_z = static_cast<double>(pose_start.translation.z);
    double new_yaw = yaw_rad_ + yaw_rate * dt;

    v_long_mps_ = v_new;
    yaw_rad_ = new_yaw;

    Transform3f pose_end;
    pose_end.translation = {static_cast<float>(new_x), static_cast<float>(new_y),
                            static_cast<float>(new_z)};
    pose_end.rotation = Quatf::FromEulerZYX(0.0f, 0.0f, static_cast<float>(yaw_rad_));

    Vec3f vel_end{
        static_cast<float>(v_long_mps_ * std::cos(yaw_rad_)),
        static_cast<float>(v_long_mps_ * std::sin(yaw_rad_)),
        0.0f,
    };
    Vec3f accel_enu{
        static_cast<float>(actual_accel * std::cos(yaw_rad_)),
        static_cast<float>(actual_accel * std::sin(yaw_rad_)),
        0.0f,
    };

    // Update chassis state.
    state_.sim_time = t_end;
    state_.pose_enu = pose_end;
    state_.velocity_enu = vel_end;
    state_.acceleration_enu = accel_enu;
    state_.body_velocity_mps = {static_cast<float>(v_long_mps_), 0.0f, 0.0f};
    state_.body_accel_mps2 = {
        static_cast<float>(actual_accel),
        static_cast<float>(v_long_mps_ * yaw_rate),  // centripetal lateral accel
        0.0f,
    };
    state_.angular_velocity_radps = {0.0f, 0.0f, static_cast<float>(yaw_rate)};
    state_.speed_mps = static_cast<float>(std::abs(v_long_mps_));
    state_.is_stationary = state_.speed_mps < 1e-3f;
    state_.odometer_m += std::abs(v_mid * dt);

    state_.front_axle_angle_rad = delta_front;
    state_.rear_axle_angle_rad = 0.0f;
    state_.steering_wheel_angle_rad = delta_front * params_.steering_ratio;
    state_.steering_wheel_rate_radps = steer_actuator_.OutputRate() * params_.steering_ratio;
    state_.hand_torque_nm = delta_front * 6.0f;

    // Continuous cumulative wheel angle (never wrapped here).
    float d_wheel = static_cast<float>((v_mid * dt) / params_.wheel_radius_m);
    state_.cumulative_wheel_angle_rad += d_wheel;

    float brake_pressure = braking_active
                               ? std::min(1.0f, std::max(pedal_brake,
                                                         static_cast<float>(std::abs(actual_accel)) /
                                                             params_.max_decel_mps2)) *
                                     1.2e7f
                               : 0.0f;
    state_.brake_pedal = pedal_brake > 0.0f
                             ? pedal_brake
                             : (braking_active ? std::clamp(static_cast<float>(std::abs(actual_accel)) /
                                                                params_.max_decel_mps2,
                                                            0.0f, 1.0f)
                                               : 0.0f);
    state_.throttle_pedal =
        pedal_throttle > 0.0f
            ? pedal_throttle
            : (raw_accel_cmd > 0.0f ? std::clamp(raw_accel_cmd / params_.max_accel_mps2, 0.0f, 1.0f)
                                    : 0.0f);
    state_.master_cylinder_pressure_pa = brake_pressure;
    state_.brake_torque_nm = braking_active
                                 ? static_cast<float>(std::abs(actual_accel)) * params_.mass_kg *
                                       params_.wheel_radius_m
                                 : 0.0f;
    state_.drive_torque_nm =
        actual_accel > 0.0
            ? static_cast<float>(actual_accel) * params_.mass_kg * params_.wheel_radius_m
            : 0.0f;
    state_.motor_rpm =
        static_cast<float>(std::abs(v_long_mps_) / params_.wheel_radius_m * 60.0 / (2.0 * kPiD) * 9.0);

    for (auto& w : state_.wheels) {
        w.linear_speed_mps = static_cast<float>(v_long_mps_);
        w.angular_vel_radps = static_cast<float>(v_long_mps_ / params_.wheel_radius_m);
        w.cumulative_angle_rad = state_.cumulative_wheel_angle_rad;
        w.steer_angle_rad = (w.axle_index == 0) ? delta_front : 0.0f;
        w.brake_pressure_pa = brake_pressure;
    }

    // Lighting: driver-controllable bits from latched command + auto-derived brake & reverse lights.
    if (latched.has_lighting) {
        state_.commanded_lighting_mask = latched.lighting_mask;
    }
    uint32_t actual_lights = state_.commanded_lighting_mask & LightingMask::kAllDriverControllable;
    if (braking_active) {
        actual_lights |= LightingMask::kBrakeLight;
    }
    if (state_.actual_gear == GearRequest::kReverse) {
        actual_lights |= LightingMask::kReverseLight;
    }
    state_.actual_lighting_mask = actual_lights;

    state_.lateral_saturated = steer_actuator_.IsSaturated();
    state_.longitudinal_saturated = long_actuator_.IsSaturated();

    MotionSegment seg;
    seg.entity = state_.vehicle_id;
    seg.t_start = t_start;
    seg.t_end = t_end;
    seg.pose_start = pose_start;
    seg.pose_end = pose_end;
    seg.vel_start = vel_start;
    seg.vel_end = vel_end;
    seg.accel = accel_enu;
    seg.angular_vel = state_.angular_velocity_radps;
    seg.has_analytic_eval = false;
    seg.is_breakpoint = false;
    return seg;
}

void KinematicBicycleModel::SetWheelFault(size_t wheel_index, bool fault) {
    if (wheel_index < state_.wheels.size()) {
        state_.wheels[wheel_index].fault = fault;
    }
}

void KinematicBicycleModel::CommitSolvedState(const Transform3f& pose,
                                              const Vec3f& vel,
                                              const Vec3f& ang_vel) {
    state_.pose_enu = pose;
    Vec3f fwd = pose.TransformDirection({1.0f, 0.0f, 0.0f});
    yaw_rad_ = std::atan2(static_cast<double>(fwd.y), static_cast<double>(fwd.x));
    Vec3f fwd_norm = fwd.Normalized();
    v_long_mps_ = static_cast<double>(vel.Dot(fwd_norm));

    state_.velocity_enu = vel;
    state_.body_velocity_mps = {static_cast<float>(v_long_mps_), 0.0f, 0.0f};
    state_.angular_velocity_radps = ang_vel;
    state_.speed_mps = static_cast<float>(std::abs(v_long_mps_));
    state_.is_stationary = state_.speed_mps < 1e-3f;
    for (auto& w : state_.wheels) {
        w.linear_speed_mps = static_cast<float>(v_long_mps_);
        w.angular_vel_radps = static_cast<float>(v_long_mps_ / params_.wheel_radius_m);
    }
}

ChassisCapabilityManifest KinematicBicycleModel::BuildChassisCapabilities(double rate_hz) const {
    return ChassisCapabilityManifest::ForKinematicBicycle(state_.vehicle_id, rate_hz);
}

// ---------------------------------------------------------------------------
// Unified ChassisSensor
// ---------------------------------------------------------------------------

namespace {

ChassisCapabilityManifest BuildManifestTemplate(EntityId vehicle_id, double rate_hz) {
    ChassisCapabilityManifest m;
    m.vehicle_id = vehicle_id;
    m.sensor_id = "chassis";
    m.wheel_count = 4;
    m.nominal_rate_hz = rate_hz;

    auto add = [&](const std::string& name, uint32_t grp, const std::string& unit,
                   const std::string& sign, bool supported = true) {
        m.signals[name] = ChassisSignalCapability{name, grp, unit, sign, rate_hz, "dynamics", supported};
    };

    // Group 1: BodyMotion
    add("speed_mps", ChassisFieldGroup::kBodyMotion, "m/s", "non_negative");
    add("body_velocity_mps", ChassisFieldGroup::kBodyMotion, "m/s", "+x_fwd_+y_left_+z_up");
    add("body_accel_mps2", ChassisFieldGroup::kBodyMotion, "m/s^2", "+x_fwd_+y_left_+z_up");
    add("angular_velocity_radps", ChassisFieldGroup::kBodyMotion, "rad/s", "right_hand");
    add("orientation", ChassisFieldGroup::kBodyMotion, "quat", "enu_zyx");
    add("is_stationary", ChassisFieldGroup::kBodyMotion, "bool", "true_when_stopped");
    add("odometer_m", ChassisFieldGroup::kBodyMotion, "m", "monotonic_non_negative");

    // Group 2: Steering
    add("steering_wheel_angle_rad", ChassisFieldGroup::kSteering, "rad", "left_positive");
    add("steering_wheel_rate_radps", ChassisFieldGroup::kSteering, "rad/s", "left_positive");
    add("hand_torque_nm", ChassisFieldGroup::kSteering, "N*m", "left_positive");
    add("front_axle_angle_rad", ChassisFieldGroup::kSteering, "rad", "left_positive");
    add("rear_axle_angle_rad", ChassisFieldGroup::kSteering, "rad", "left_positive", false);
    add("steering_assist_active", ChassisFieldGroup::kSteering, "bool", "true_active");
    add("steering_fault", ChassisFieldGroup::kSteering, "bool", "true_faulted");

    // Group 3: Wheels, Suspension & Contact
    add("wheel_speed_mps", ChassisFieldGroup::kWheelsSuspensionContact, "m/s", "forward_positive");
    add("wheel_omega_radps", ChassisFieldGroup::kWheelsSuspensionContact, "rad/s", "forward_positive");
    add("cumulative_angle_rad", ChassisFieldGroup::kWheelsSuspensionContact, "rad", "forward_positive");
    add("tire_load_n", ChassisFieldGroup::kWheelsSuspensionContact, "N", "upward_positive");
    add("slip_ratio", ChassisFieldGroup::kWheelsSuspensionContact, "ratio", "unitless");
    add("tire_pressure_pa", ChassisFieldGroup::kWheelsSuspensionContact, "Pa", "gauge_positive");
    add("suspension_travel_m", ChassisFieldGroup::kWheelsSuspensionContact, "m", "compression_positive");
    add("grounded", ChassisFieldGroup::kWheelsSuspensionContact, "bool", "true_in_contact");

    // Group 4: Powertrain
    add("throttle_pedal", ChassisFieldGroup::kPowertrain, "ratio", "[0,1]");
    add("drive_torque_nm", ChassisFieldGroup::kPowertrain, "N*m", "forward_positive");
    add("regen_torque_nm", ChassisFieldGroup::kPowertrain, "N*m", "retarding_positive", false);
    add("motor_rpm", ChassisFieldGroup::kPowertrain, "rpm", "non_negative");
    add("actual_gear", ChassisFieldGroup::kPowertrain, "enum", "P/R/N/D");
    add("shift_state", ChassisFieldGroup::kPowertrain, "enum", "GearShiftState");
    add("powertrain_available", ChassisFieldGroup::kPowertrain, "bool", "true_available");

    // Group 5: Braking & Parking
    add("brake_pedal", ChassisFieldGroup::kBrakingParking, "ratio", "[0,1]");
    add("master_cylinder_pressure_pa", ChassisFieldGroup::kBrakingParking, "Pa", "non_negative");
    add("brake_torque_nm", ChassisFieldGroup::kBrakingParking, "N*m", "non_negative");
    add("parking_brake_engaged", ChassisFieldGroup::kBrakingParking, "bool", "true_engaged");
    add("auto_hold_active", ChassisFieldGroup::kBrakingParking, "bool", "true_active", false);
    add("abs_active", ChassisFieldGroup::kBrakingParking, "bool", "true_active");
    add("esc_active", ChassisFieldGroup::kBrakingParking, "bool", "true_active");
    add("tcs_active", ChassisFieldGroup::kBrakingParking, "bool", "true_active");

    // Group 6: Body & Lighting
    add("actual_lighting_mask", ChassisFieldGroup::kBodyLighting, "bitmask", "LightingMask");
    add("brake_light_on", ChassisFieldGroup::kBodyLighting, "bool", "auto_derived");
    add("reverse_light_on", ChassisFieldGroup::kBodyLighting, "bool", "auto_derived");

    // Group 7: Control & Diagnostics
    add("control_diagnostics", ChassisFieldGroup::kControlDiagnostics, "struct", "per_domain");

    return m;
}

void DisableSignals(ChassisCapabilityManifest& m, const std::vector<std::string>& names) {
    for (const auto& name : names) {
        auto it = m.signals.find(name);
        if (it != m.signals.end()) {
            it->second.supported = false;
        }
    }
}

}  // namespace

ChassisCapabilityManifest ChassisCapabilityManifest::ForCalibratedFourWheel(EntityId vehicle_id,
                                                                            double rate_hz) {
    // 14-DOF model simulates all body/wheel/suspension/slip/ABS/ESC/TCS dynamics;
    // unmodeled signals (4WS rear_axle, regen_torque, auto_hold, dynamic TPMS) stay unsupported.
    ChassisCapabilityManifest m = BuildManifestTemplate(vehicle_id, rate_hz);
    DisableSignals(m, {"rear_axle_angle_rad", "tire_pressure_pa", "regen_torque_nm",
                       "auto_hold_active"});
    return m;
}

ChassisCapabilityManifest ChassisCapabilityManifest::DefaultPassengerCar(EntityId vehicle_id,
                                                                         double rate_hz) {
    return ForCalibratedFourWheel(vehicle_id, rate_hz);
}

ChassisCapabilityManifest ChassisCapabilityManifest::ForKinematicBicycle(EntityId vehicle_id,
                                                                         double rate_hz) {
    // Kinematic bicycle does not simulate tire loads, wheel slip, suspension travel,
    // contact grounding, TPMS, regen torque, auto-hold, or ABS/ESC/TCS.
    ChassisCapabilityManifest m = BuildManifestTemplate(vehicle_id, rate_hz);
    DisableSignals(m, {
        "rear_axle_angle_rad",
        "tire_load_n",
        "slip_ratio",
        "tire_pressure_pa",
        "suspension_travel_m",
        "grounded",
        "regen_torque_nm",
        "auto_hold_active",
        "abs_active",
        "esc_active",
        "tcs_active",
    });
    return m;
}

ChassisCapabilityManifest ChassisCapabilityManifest::ForConstantVelocity(EntityId vehicle_id,
                                                                         double rate_hz) {
    // Constant-velocity analytic model only models rigid body kinematics, wheel rotation & lighting.
    ChassisCapabilityManifest m = BuildManifestTemplate(vehicle_id, rate_hz);
    DisableSignals(m, {
        "steering_wheel_angle_rad",
        "steering_wheel_rate_radps",
        "hand_torque_nm",
        "front_axle_angle_rad",
        "rear_axle_angle_rad",
        "steering_assist_active",
        "steering_fault",
        "tire_load_n",
        "slip_ratio",
        "tire_pressure_pa",
        "suspension_travel_m",
        "grounded",
        "throttle_pedal",
        "drive_torque_nm",
        "regen_torque_nm",
        "motor_rpm",
        "shift_state",
        "brake_pedal",
        "master_cylinder_pressure_pa",
        "brake_torque_nm",
        "parking_brake_engaged",
        "auto_hold_active",
        "abs_active",
        "esc_active",
        "tcs_active",
    });
    return m;
}

ChassisCapabilityManifest ChassisCapabilityManifest::ForFmi2(EntityId vehicle_id,
                                                             double rate_hz) {
    // Standard FMI 2.0 FMU interface exports body pose/velocities, steer/pedals, and lighting;
    // per-wheel dynamic loads, slip, suspension travel, regen, auto-hold, ABS/ESC/TCS are unmodeled.
    ChassisCapabilityManifest m = BuildManifestTemplate(vehicle_id, rate_hz);
    DisableSignals(m, {
        "rear_axle_angle_rad",
        "hand_torque_nm",
        "tire_load_n",
        "slip_ratio",
        "tire_pressure_pa",
        "suspension_travel_m",
        "grounded",
        "drive_torque_nm",
        "regen_torque_nm",
        "motor_rpm",
        "master_cylinder_pressure_pa",
        "brake_torque_nm",
        "auto_hold_active",
        "abs_active",
        "esc_active",
        "tcs_active",
    });
    return m;
}

ChassisSensor::ChassisSensor(const ChassisCapabilityManifest& manifest,
                             const ChassisRealisticNoiseConfig& noise_cfg)
    : manifest_(manifest), noise_cfg_(noise_cfg) {}

ChassisNegotiationResult ChassisSensor::NegotiateSubscription(
    const ChassisSubscriptionRequest& req) const {
    ChassisNegotiationResult res;

    for (const auto& sig : req.required_signals) {
        if (!manifest_.IsSupported(sig)) {
            res.missing_required.push_back(sig);
        }
    }
    for (const auto& sig : req.optional_signals) {
        if (!manifest_.IsSupported(sig)) {
            res.unavailable_optional.push_back(sig);
        }
    }

    if (!res.missing_required.empty()) {
        res.ok = false;
        res.error_code = SimErrorCode::kHardwareCapabilityMissing;
        res.message = "Mandatory chassis signal(s) missing from capability manifest";
        return res;
    }

    res.ok = true;
    res.error_code = SimErrorCode::kOk;
    res.message = "Chassis capability negotiation succeeded";
    return res;
}

ChassisSample ChassisSensor::Sample(RunBatchId run_batch,
                                    uint64_t sequence,
                                    RationalTime sample_time,
                                    const VehicleChassisState& state,
                                    const VehicleControlManager* control_mgr,
                                    const ChassisSubscriptionRequest& sub,
                                    uint64_t scenario_seed) const {
    ChassisSample out;
    out.vehicle_id = state.vehicle_id;
    out.included_group_mask = sub.field_group_mask;

    out.header.run_batch = run_batch;
    out.header.sensor_id = manifest_.sensor_id;
    out.header.stream_id = sub.stream_id;
    out.header.sample_id = sequence;
    out.header.sequence = sequence;
    out.header.sample_time_start = sample_time;
    out.header.sample_time_end = sample_time;
    out.header.mode = sub.mode;
    out.header.schema_version = 1;
    out.header.valid = true;

    const bool realistic = (sub.mode == MeasurementMode::kRealistic);
    DeterministicRng rng(scenario_seed, DeterministicRng::HashString(manifest_.sensor_id), sequence);

    auto maybe_noise = [&](float val, double stddev) -> float {
        if (!realistic || stddev <= 0.0) return val;
        return static_cast<float>(static_cast<double>(val) + rng.NextGaussian(0.0, stddev));
    };

    // Group 1: BodyMotion
    if (sub.field_group_mask & ChassisFieldGroup::kBodyMotion) {
        out.body_motion.included = true;
        if (manifest_.IsSupported("speed_mps")) {
            float s = std::max(0.0f, maybe_noise(state.speed_mps, noise_cfg_.speed_noise_stddev_mps));
            out.body_motion.speed_mps = ChassisSignalValue<float>::Available(s, sample_time);
        }
        if (manifest_.IsSupported("body_velocity_mps")) {
            Vec3f v = state.body_velocity_mps;
            if (realistic) {
                v.x = maybe_noise(v.x, noise_cfg_.speed_noise_stddev_mps);
                v.y = maybe_noise(v.y, noise_cfg_.speed_noise_stddev_mps);
            }
            out.body_motion.body_velocity_mps = ChassisSignalValue<Vec3f>::Available(v, sample_time);
        }
        if (manifest_.IsSupported("body_accel_mps2")) {
            Vec3f a = state.body_accel_mps2;
            if (realistic) {
                a.x = maybe_noise(a.x, noise_cfg_.accel_noise_stddev_mps2);
                a.y = maybe_noise(a.y, noise_cfg_.accel_noise_stddev_mps2);
                a.z = maybe_noise(a.z, noise_cfg_.accel_noise_stddev_mps2);
            }
            out.body_motion.body_accel_mps2 = ChassisSignalValue<Vec3f>::Available(a, sample_time);
        }
        if (manifest_.IsSupported("angular_velocity_radps")) {
            out.body_motion.angular_velocity_radps =
                ChassisSignalValue<Vec3f>::Available(state.angular_velocity_radps, sample_time);
        }
        if (manifest_.IsSupported("orientation")) {
            out.body_motion.orientation =
                ChassisSignalValue<Quatf>::Available(state.pose_enu.rotation, sample_time);
        }
        if (manifest_.IsSupported("is_stationary")) {
            out.body_motion.is_stationary =
                ChassisSignalValue<bool>::Available(state.is_stationary, sample_time);
        }
        if (manifest_.IsSupported("odometer_m")) {
            out.body_motion.odometer_m =
                ChassisSignalValue<double>::Available(state.odometer_m, sample_time);
        }
    }

    // Group 2: Steering
    if (sub.field_group_mask & ChassisFieldGroup::kSteering) {
        out.steering.included = true;
        if (manifest_.IsSupported("steering_wheel_angle_rad")) {
            float a = realistic
                          ? Quantize(state.steering_wheel_angle_rad,
                                     noise_cfg_.steering_angle_quantization_rad)
                          : state.steering_wheel_angle_rad;
            out.steering.steering_wheel_angle_rad =
                ChassisSignalValue<float>::Available(a, sample_time);
        }
        if (manifest_.IsSupported("steering_wheel_rate_radps")) {
            out.steering.steering_wheel_rate_radps =
                ChassisSignalValue<float>::Available(state.steering_wheel_rate_radps, sample_time);
        }
        if (manifest_.IsSupported("hand_torque_nm")) {
            out.steering.hand_torque_nm =
                ChassisSignalValue<float>::Available(state.hand_torque_nm, sample_time);
        }
        if (manifest_.IsSupported("front_axle_angle_rad")) {
            out.steering.front_axle_angle_rad =
                ChassisSignalValue<float>::Available(state.front_axle_angle_rad, sample_time);
        }
        // Notice: rear_axle_angle_rad stays kUnavailable (std::nullopt, NEVER 0.0!) if unsupported.
        if (manifest_.IsSupported("rear_axle_angle_rad")) {
            out.steering.rear_axle_angle_rad =
                ChassisSignalValue<float>::Available(state.rear_axle_angle_rad, sample_time);
        }
        if (manifest_.IsSupported("steering_assist_active")) {
            out.steering.assist_active =
                ChassisSignalValue<bool>::Available(state.steering_assist_active, sample_time);
        }
        if (manifest_.IsSupported("steering_fault")) {
            out.steering.fault =
                ChassisSignalValue<bool>::Available(state.steering_fault, sample_time);
        }
    }

    // Group 3: Wheels, Suspension & Contact
    if (sub.field_group_mask & ChassisFieldGroup::kWheelsSuspensionContact) {
        out.wheels.included = true;
        out.wheels.wheels.reserve(state.wheels.size());
        for (const auto& w : state.wheels) {
            ChassisWheelSample ws;
            ws.axle_index = w.axle_index;
            ws.side = w.side;
            ws.fault = w.fault;
            if (w.fault) {
                if (manifest_.IsSupported("wheel_speed_mps")) {
                    ws.wheel_speed_mps = ChassisSignalValue<float>::Faulted(sample_time);
                }
                if (manifest_.IsSupported("wheel_omega_radps")) {
                    ws.wheel_omega_radps = ChassisSignalValue<float>::Faulted(sample_time);
                }
                if (manifest_.IsSupported("cumulative_angle_rad")) {
                    ws.cumulative_angle_rad = ChassisSignalValue<float>::Faulted(sample_time);
                }
            } else {
                if (manifest_.IsSupported("wheel_speed_mps")) {
                    ws.wheel_speed_mps = ChassisSignalValue<float>::Available(
                        maybe_noise(w.linear_speed_mps, noise_cfg_.wheel_speed_noise_stddev_mps),
                        sample_time);
                }
                if (manifest_.IsSupported("wheel_omega_radps")) {
                    ws.wheel_omega_radps =
                        ChassisSignalValue<float>::Available(w.angular_vel_radps, sample_time);
                }
                if (manifest_.IsSupported("cumulative_angle_rad")) {
                    ws.cumulative_angle_rad =
                        ChassisSignalValue<float>::Available(w.cumulative_angle_rad, sample_time);
                }
            }
            if (manifest_.IsSupported("tire_load_n")) {
                ws.tire_load_n = ChassisSignalValue<float>::Available(w.tire_load_n, sample_time);
            }
            if (manifest_.IsSupported("slip_ratio")) {
                ws.slip_ratio = ChassisSignalValue<float>::Available(w.slip_ratio, sample_time);
            }
            if (manifest_.IsSupported("tire_pressure_pa")) {
                ws.tire_pressure_pa = ChassisSignalValue<float>::Available(
                    maybe_noise(w.tire_pressure_pa, noise_cfg_.pressure_noise_stddev_pa),
                    sample_time);
            }
            if (manifest_.IsSupported("suspension_travel_m")) {
                ws.suspension_travel_m =
                    ChassisSignalValue<float>::Available(w.suspension_travel_m, sample_time);
            }
            if (manifest_.IsSupported("grounded")) {
                ws.grounded = ChassisSignalValue<bool>::Available(w.grounded, sample_time);
            }
            out.wheels.wheels.push_back(std::move(ws));
        }
    }

    // Group 4: Powertrain (discrete gear never noisy)
    if (sub.field_group_mask & ChassisFieldGroup::kPowertrain) {
        out.powertrain.included = true;
        if (manifest_.IsSupported("throttle_pedal")) {
            out.powertrain.throttle_pedal =
                ChassisSignalValue<float>::Available(state.throttle_pedal, sample_time);
        }
        if (manifest_.IsSupported("drive_torque_nm")) {
            out.powertrain.drive_torque_nm =
                ChassisSignalValue<float>::Available(state.drive_torque_nm, sample_time);
        }
        if (manifest_.IsSupported("regen_torque_nm")) {
            out.powertrain.regen_torque_nm =
                ChassisSignalValue<float>::Available(state.regen_torque_nm, sample_time);
        }
        if (manifest_.IsSupported("motor_rpm")) {
            out.powertrain.motor_rpm =
                ChassisSignalValue<float>::Available(state.motor_rpm, sample_time);
        }
        if (manifest_.IsSupported("actual_gear")) {
            out.powertrain.actual_gear =
                ChassisSignalValue<GearRequest>::Available(state.actual_gear, sample_time);
        }
        if (manifest_.IsSupported("shift_state")) {
            out.powertrain.shift_state =
                ChassisSignalValue<GearShiftState>::Available(state.shift_state, sample_time);
        }
        if (manifest_.IsSupported("powertrain_available")) {
            out.powertrain.powertrain_available =
                ChassisSignalValue<bool>::Available(state.powertrain_available, sample_time);
        }
    }

    // Group 5: Braking & Parking (parking brake discrete & independent of P gear)
    if (sub.field_group_mask & ChassisFieldGroup::kBrakingParking) {
        out.braking_parking.included = true;
        if (manifest_.IsSupported("brake_pedal")) {
            out.braking_parking.brake_pedal =
                ChassisSignalValue<float>::Available(state.brake_pedal, sample_time);
        }
        if (manifest_.IsSupported("master_cylinder_pressure_pa")) {
            out.braking_parking.master_cylinder_pressure_pa = ChassisSignalValue<float>::Available(
                std::max(0.0f, maybe_noise(state.master_cylinder_pressure_pa,
                                           noise_cfg_.pressure_noise_stddev_pa)),
                sample_time);
        }
        if (manifest_.IsSupported("brake_torque_nm")) {
            out.braking_parking.brake_torque_nm =
                ChassisSignalValue<float>::Available(state.brake_torque_nm, sample_time);
        }
        if (manifest_.IsSupported("parking_brake_engaged")) {
            out.braking_parking.parking_brake_engaged =
                ChassisSignalValue<bool>::Available(state.parking_brake_engaged, sample_time);
        }
        if (manifest_.IsSupported("auto_hold_active")) {
            out.braking_parking.auto_hold_active =
                ChassisSignalValue<bool>::Available(state.auto_hold_active, sample_time);
        }
        if (manifest_.IsSupported("abs_active")) {
            out.braking_parking.abs_active =
                ChassisSignalValue<bool>::Available(state.abs_active, sample_time);
        }
        if (manifest_.IsSupported("esc_active")) {
            out.braking_parking.esc_active =
                ChassisSignalValue<bool>::Available(state.esc_active, sample_time);
        }
        if (manifest_.IsSupported("tcs_active")) {
            out.braking_parking.tcs_active =
                ChassisSignalValue<bool>::Available(state.tcs_active, sample_time);
        }
    }

    // Group 6: Body & Lighting (discrete)
    if (sub.field_group_mask & ChassisFieldGroup::kBodyLighting) {
        out.lighting.included = true;
        uint32_t lm = state.actual_lighting_mask;
        if (manifest_.IsSupported("actual_lighting_mask")) {
            out.lighting.actual_lighting_mask =
                ChassisSignalValue<uint32_t>::Available(lm, sample_time);
        }
        out.lighting.position_light_on =
            ChassisSignalValue<bool>::Available((lm & LightingMask::kPositionLights) != 0, sample_time);
        out.lighting.low_beam_on =
            ChassisSignalValue<bool>::Available((lm & LightingMask::kLowBeam) != 0, sample_time);
        out.lighting.high_beam_on =
            ChassisSignalValue<bool>::Available((lm & LightingMask::kHighBeam) != 0, sample_time);
        out.lighting.left_turn_on =
            ChassisSignalValue<bool>::Available((lm & LightingMask::kLeftTurn) != 0, sample_time);
        out.lighting.right_turn_on =
            ChassisSignalValue<bool>::Available((lm & LightingMask::kRightTurn) != 0, sample_time);
        out.lighting.hazard_on =
            ChassisSignalValue<bool>::Available((lm & LightingMask::kHazard) != 0, sample_time);
        out.lighting.brake_light_on =
            ChassisSignalValue<bool>::Available((lm & LightingMask::kBrakeLight) != 0, sample_time);
        out.lighting.reverse_light_on =
            ChassisSignalValue<bool>::Available((lm & LightingMask::kReverseLight) != 0, sample_time);
    }

    // Group 7: Control & Diagnostics
    if (sub.field_group_mask & ChassisFieldGroup::kControlDiagnostics) {
        out.control_diag.included = true;
        out.control_diag.fault_codes = state.fault_codes;
        if (control_mgr) {
            const auto& lat = control_mgr->Latched();
            for (uint8_t d = 0; d < 5; ++d) {
                ControlDomain dom = static_cast<ControlDomain>(d);
                DomainAuthorityState auth = control_mgr->GetAuthority(dom);
                ChassisDomainDiag diag;
                diag.domain = dom;
                diag.active_source = auth.owner_source;
                diag.authority_generation = auth.authority_generation;
                diag.timed_out = auth.link_lost;
                uint64_t audit_id = 0;
                switch (dom) {
                    case ControlDomain::kLateral:
                        diag.latched_seq = lat.lateral_seq;
                        diag.saturated = state.lateral_saturated;
                        audit_id = lat.lateral_audit_id;
                        break;
                    case ControlDomain::kLongitudinal:
                        diag.latched_seq = lat.longitudinal_seq;
                        diag.saturated = state.longitudinal_saturated;
                        audit_id = lat.longitudinal_audit_id;
                        break;
                    case ControlDomain::kGear:
                        diag.latched_seq = lat.gear_seq;
                        audit_id = lat.gear_audit_id;
                        break;
                    case ControlDomain::kParkingBrake:
                        diag.latched_seq = lat.parking_brake_seq;
                        audit_id = lat.parking_brake_audit_id;
                        break;
                    case ControlDomain::kLighting:
                        diag.latched_seq = lat.lighting_seq;
                        audit_id = lat.lighting_audit_id;
                        break;
                }
                if (audit_id != 0) {
                    if (const auto* rec = control_mgr->FindAuditRecord(audit_id)) {
                        diag.last_status = rec->status;
                    }
                }
                out.control_diag.domains.push_back(std::move(diag));
            }
        }
    }

    return out;
}

}  // namespace gs
