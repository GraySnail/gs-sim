#pragma once

#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "engine/core/math/math_types.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"
#include "simulation/control/vehicle_control.hpp"

namespace gs {

// ---------------------------------------------------------------------------
// Configurable Actuator Model (Pure Delay, Deadband, Rate Limit, Saturation, 1st-order Lag)
// ---------------------------------------------------------------------------

struct ActuatorConfig {
    double pure_delay_s = 0.0;
    float deadband = 0.0f;
    float min_value = -1e6f;
    float max_value = 1e6f;
    float max_rate_per_s = 1e6f;
    double time_constant_s = 0.0;
    float settled_tolerance = 1e-3f;
    bool bypass_for_external_dynamics = false;
};

class ActuatorChannel {
public:
    explicit ActuatorChannel(const ActuatorConfig& cfg = {});

    void Configure(const ActuatorConfig& cfg) { cfg_ = cfg; }
    const ActuatorConfig& Config() const { return cfg_; }

    // Submit a newly latched command setpoint at latch_time.
    void SetCommand(float commanded_value,
                    RationalTime latch_time,
                    uint64_t audit_id = 0,
                    float rate_limit_override = 0.0f);

    // Advance actuator internal state from t_prev to t_now.
    float Advance(RationalTime t_now, double dt_s, VehicleControlManager* audit_sink = nullptr);

    float Output() const { return output_; }
    float OutputRate() const { return output_rate_; }
    float CommandedValue() const { return latest_command_; }
    bool IsSaturated() const { return saturated_; }
    std::optional<RationalTime> LastFirstResponseTime() const { return first_response_time_; }
    std::optional<RationalTime> LastSettledTime() const { return settled_time_; }

    void Reset(float initial_output = 0.0f);

private:
    struct DelayedInput {
        RationalTime ready_time{};
        float target_value = 0.0f;
        uint64_t audit_id = 0;
        float rate_limit_override = 0.0f;
    };

    void IntegrateWindow(double dt_s);

    ActuatorConfig cfg_{};
    float latest_command_ = 0.0f;
    float active_delayed_target_ = 0.0f;
    uint64_t active_audit_id_ = 0;
    float active_rate_limit_override_ = 0.0f;
    float output_ = 0.0f;
    float output_rate_ = 0.0f;
    bool saturated_ = false;

    bool awaiting_first_response_ = false;
    bool awaiting_settled_ = false;
    float output_at_command_ = 0.0f;
    std::optional<RationalTime> first_response_time_;
    std::optional<RationalTime> settled_time_;
    bool has_last_advance_time_ = false;
    RationalTime last_advance_time_{};

    std::deque<DelayedInput> delay_line_;
};

// ---------------------------------------------------------------------------
// Vehicle Dynamics State & Models
// ---------------------------------------------------------------------------

struct ChassisCapabilityManifest;

enum class GearShiftState : uint8_t {
    kIdle = 0,
    kReceived = 1,
    kShifting = 2,
    kCompleted = 3,
    kRejected = 4,
};

enum class WheelSide : uint8_t {
    kLeft = 0,
    kRight = 1,
};

struct WheelDynamicState {
    uint8_t axle_index = 0;  // 0 = front, 1 = rear
    WheelSide side = WheelSide::kLeft;
    float linear_speed_mps = 0.0f;
    float angular_vel_radps = 0.0f;
    float cumulative_angle_rad = 0.0f;
    float steer_angle_rad = 0.0f;
    float tire_load_n = 3678.75f;
    float slip_ratio = 0.0f;
    float tire_pressure_pa = 240000.0f;
    float suspension_travel_m = 0.0f;
    float brake_pressure_pa = 0.0f;
    bool grounded = true;
    bool fault = false;
};

struct VehicleChassisState {
    EntityId vehicle_id{};
    RationalTime sim_time{};

    // Pose & body kinematics (ENU world + vehicle body frame: +x fwd, +y left, +z up).
    Transform3f pose_enu = Transform3f::Identity();
    Vec3f velocity_enu{};
    Vec3f acceleration_enu{};
    Vec3f body_velocity_mps{};
    Vec3f body_accel_mps2{};
    Vec3f angular_velocity_radps{};
    float speed_mps = 0.0f;
    bool is_stationary = true;
    double odometer_m = 0.0;

    // Steering
    float steering_wheel_angle_rad = 0.0f;
    float steering_wheel_rate_radps = 0.0f;
    float hand_torque_nm = 0.0f;
    float front_axle_angle_rad = 0.0f;
    float rear_axle_angle_rad = 0.0f;
    bool steering_assist_active = true;
    bool steering_fault = false;

    // Wheels
    std::vector<WheelDynamicState> wheels;
    float cumulative_wheel_angle_rad = 0.0f;

    // Powertrain
    float throttle_pedal = 0.0f;
    float drive_torque_nm = 0.0f;
    float regen_torque_nm = 0.0f;
    float motor_rpm = 0.0f;
    GearRequest actual_gear = GearRequest::kDrive;
    GearShiftState shift_state = GearShiftState::kIdle;
    bool powertrain_available = true;

    // Braking & parking (independent of P gear)
    float brake_pedal = 0.0f;
    float master_cylinder_pressure_pa = 0.0f;
    float brake_torque_nm = 0.0f;
    bool parking_brake_engaged = false;
    bool auto_hold_active = false;
    bool abs_active = false;
    bool esc_active = false;
    bool tcs_active = false;

    // Lighting (commanded vs actual including auto-derived brake & reverse lights)
    uint32_t commanded_lighting_mask = 0;
    uint32_t actual_lighting_mask = 0;

    // Diagnostics / saturation
    bool lateral_saturated = false;
    bool longitudinal_saturated = false;
    std::vector<std::string> fault_codes;
};

class IVehicleDynamicsModel {
public:
    virtual ~IVehicleDynamicsModel() = default;
    virtual std::string ModelName() const = 0;
    virtual bool ProvidesAnalyticSegments() const = 0;
    virtual MotionSegment Step(RationalTime t_start,
                               RationalTime t_end,
                               const LatchedDomainValues& latched,
                               VehicleControlManager* control_mgr = nullptr) = 0;
    virtual const VehicleChassisState& State() const = 0;
    virtual void SetWheelFault(size_t wheel_index, bool fault) = 0;

    // Single-owner post-collision authoritative state commit (default no-op for external models).
    virtual void CommitSolvedState(const Transform3f& /*pose*/,
                                   const Vec3f& /*vel*/,
                                   const Vec3f& /*ang_vel*/) {}

    // Honest capability manifest reflecting signals genuinely modeled by this dynamics backend.
    virtual ChassisCapabilityManifest BuildChassisCapabilities(double rate_hz = 100.0) const;
};

// Builtin exact analytic constant-velocity vehicle model ("builtin/constant_velocity").
class ConstantVelocityVehicleModel final : public IVehicleDynamicsModel {
public:
    ConstantVelocityVehicleModel(EntityId vehicle_id,
                                 const Transform3f& initial_pose,
                                 float speed_mps,
                                 float wheel_radius_m = 0.34f);

    std::string ModelName() const override { return "builtin/constant_velocity"; }
    bool ProvidesAnalyticSegments() const override { return true; }

    MotionSegment Step(RationalTime t_start,
                       RationalTime t_end,
                       const LatchedDomainValues& latched,
                       VehicleControlManager* control_mgr = nullptr) override;

    const VehicleChassisState& State() const override { return state_; }
    void SetWheelFault(size_t wheel_index, bool fault) override;
    void CommitSolvedState(const Transform3f& pose,
                           const Vec3f& vel,
                           const Vec3f& ang_vel) override;
    ChassisCapabilityManifest BuildChassisCapabilities(double rate_hz = 100.0) const override;

private:
    float speed_mps_ = 10.0f;
    float wheel_radius_m_ = 0.34f;
    VehicleChassisState state_{};
};

struct KinematicBicycleParams {
    float wheelbase_m = 2.8f;
    float track_width_m = 1.6f;
    float wheel_radius_m = 0.34f;
    float steering_ratio = 16.0f;
    float max_front_wheel_angle_rad = 0.6f;
    float max_accel_mps2 = 4.0f;
    float max_decel_mps2 = 8.0f;
    float parking_brake_decel_mps2 = 6.0f;
    float max_speed_mps = 50.0f;
    float max_reverse_speed_mps = 12.0f;
    float mass_kg = 1600.0f;
    float gear_interlock_speed_mps = 0.5f;
    float brake_light_decel_threshold_mps2 = 0.3f;
    ActuatorConfig steering_actuator{};
    ActuatorConfig longitudinal_actuator{};
};

// Validated kinematic bicycle dynamics with actuators, gear interlocks, independent parking brake,
// cumulative wheel rotation, and auto-derived brake/reverse lights.
class KinematicBicycleModel final : public IVehicleDynamicsModel {
public:
    KinematicBicycleModel(EntityId vehicle_id,
                          const Transform3f& initial_pose = Transform3f::Identity(),
                          float initial_speed_mps = 0.0f,
                          const KinematicBicycleParams& params = {});

    std::string ModelName() const override { return "builtin/kinematic_bicycle"; }
    bool ProvidesAnalyticSegments() const override { return false; }

    MotionSegment Step(RationalTime t_start,
                       RationalTime t_end,
                       const LatchedDomainValues& latched,
                       VehicleControlManager* control_mgr = nullptr) override;

    const VehicleChassisState& State() const override { return state_; }
    void SetWheelFault(size_t wheel_index, bool fault) override;
    void CommitSolvedState(const Transform3f& pose,
                           const Vec3f& vel,
                           const Vec3f& ang_vel) override;
    ChassisCapabilityManifest BuildChassisCapabilities(double rate_hz = 100.0) const override;

    const ActuatorChannel& SteeringActuator() const { return steer_actuator_; }
    const ActuatorChannel& LongitudinalActuator() const { return long_actuator_; }
    ActuatorChannel& MutableSteeringActuator() { return steer_actuator_; }
    ActuatorChannel& MutableLongitudinalActuator() { return long_actuator_; }

private:
    KinematicBicycleParams params_{};
    ActuatorChannel steer_actuator_;
    ActuatorChannel long_actuator_;
    VehicleChassisState state_{};
    double yaw_rad_ = 0.0;
    double v_long_mps_ = 0.0;
    uint64_t last_lat_audit_id_ = 0;
    uint64_t last_long_audit_id_ = 0;
    uint64_t last_gear_audit_id_ = 0;
};

// ---------------------------------------------------------------------------
// Unified ChassisSensor (7 Field Groups, Capability Negotiation, Ideal/Realistic)
// ---------------------------------------------------------------------------

namespace ChassisFieldGroup {
constexpr uint32_t kNone = 0u;
constexpr uint32_t kBodyMotion = 1u << 0;
constexpr uint32_t kSteering = 1u << 1;
constexpr uint32_t kWheelsSuspensionContact = 1u << 2;
constexpr uint32_t kPowertrain = 1u << 3;
constexpr uint32_t kBrakingParking = 1u << 4;
constexpr uint32_t kBodyLighting = 1u << 5;
constexpr uint32_t kControlDiagnostics = 1u << 6;
constexpr uint32_t kAll = 0x7Fu;
}  // namespace ChassisFieldGroup

enum class SignalAvailability : uint8_t {
    kAvailable = 0,
    kUnavailable = 1,
    kFaulted = 2,
    kStale = 3,
};

template <typename T>
struct ChassisSignalValue {
    SignalAvailability availability = SignalAvailability::kUnavailable;
    std::optional<T> value;
    RationalTime source_time{};
    bool expired = false;

    bool IsAvailable() const {
        return availability == SignalAvailability::kAvailable && value.has_value();
    }

    static ChassisSignalValue<T> Available(const T& v, RationalTime t) {
        return {SignalAvailability::kAvailable, v, t, false};
    }
    static ChassisSignalValue<T> Unavailable() {
        return {SignalAvailability::kUnavailable, std::nullopt, {}, false};
    }
    static ChassisSignalValue<T> Faulted(RationalTime t) {
        return {SignalAvailability::kFaulted, std::nullopt, t, false};
    }
};

struct ChassisSignalCapability {
    std::string signal_name;
    uint32_t group_bit = 0;
    std::string unit;
    std::string sign_convention;
    double rate_hz = 100.0;
    std::string source = "dynamics";
    bool supported = true;
};

struct ChassisCapabilityManifest {
    EntityId vehicle_id{};
    std::string sensor_id = "chassis";
    uint32_t wheel_count = 4;
    double nominal_rate_hz = 100.0;
    std::map<std::string, ChassisSignalCapability> signals;

    bool IsSupported(const std::string& signal_name) const {
        auto it = signals.find(signal_name);
        return it != signals.end() && it->second.supported;
    }

    static ChassisCapabilityManifest DefaultPassengerCar(EntityId vehicle_id,
                                                         double rate_hz = 100.0);
    static ChassisCapabilityManifest ForCalibratedFourWheel(EntityId vehicle_id,
                                                            double rate_hz = 100.0);
    static ChassisCapabilityManifest ForKinematicBicycle(EntityId vehicle_id,
                                                         double rate_hz = 100.0);
    static ChassisCapabilityManifest ForConstantVelocity(EntityId vehicle_id,
                                                         double rate_hz = 100.0);
    static ChassisCapabilityManifest ForFmi2(EntityId vehicle_id,
                                             double rate_hz = 100.0);
};

struct ChassisSubscriptionRequest {
    uint32_t field_group_mask = ChassisFieldGroup::kAll;
    std::vector<std::string> required_signals;
    std::vector<std::string> optional_signals;
    MeasurementMode mode = MeasurementMode::kIdeal;
    uint32_t stream_id = 1;
};

struct ChassisNegotiationResult {
    bool ok = false;
    SimErrorCode error_code = SimErrorCode::kOk;
    std::string message;
    std::vector<std::string> missing_required;
    std::vector<std::string> unavailable_optional;
};

struct ChassisRealisticNoiseConfig {
    double speed_noise_stddev_mps = 0.02;
    double accel_noise_stddev_mps2 = 0.05;
    double steering_angle_quantization_rad = 0.001;
    double wheel_speed_noise_stddev_mps = 0.03;
    double pressure_noise_stddev_pa = 500.0;
};

struct ChassisBodyMotionGroup {
    bool included = false;
    ChassisSignalValue<float> speed_mps;
    ChassisSignalValue<Vec3f> body_velocity_mps;
    ChassisSignalValue<Vec3f> body_accel_mps2;
    ChassisSignalValue<Vec3f> angular_velocity_radps;
    ChassisSignalValue<Quatf> orientation;
    ChassisSignalValue<bool> is_stationary;
    ChassisSignalValue<double> odometer_m;
};

struct ChassisSteeringGroup {
    bool included = false;
    ChassisSignalValue<float> steering_wheel_angle_rad;
    ChassisSignalValue<float> steering_wheel_rate_radps;
    ChassisSignalValue<float> hand_torque_nm;
    ChassisSignalValue<float> front_axle_angle_rad;
    ChassisSignalValue<float> rear_axle_angle_rad;
    ChassisSignalValue<bool> assist_active;
    ChassisSignalValue<bool> fault;
};

struct ChassisWheelSample {
    uint8_t axle_index = 0;
    WheelSide side = WheelSide::kLeft;
    ChassisSignalValue<float> wheel_speed_mps;
    ChassisSignalValue<float> wheel_omega_radps;
    ChassisSignalValue<float> cumulative_angle_rad;
    ChassisSignalValue<float> tire_load_n;
    ChassisSignalValue<float> slip_ratio;
    ChassisSignalValue<float> tire_pressure_pa;
    ChassisSignalValue<float> suspension_travel_m;
    ChassisSignalValue<bool> grounded;
    bool fault = false;
};

struct ChassisWheelsGroup {
    bool included = false;
    std::vector<ChassisWheelSample> wheels;
};

struct ChassisPowertrainGroup {
    bool included = false;
    ChassisSignalValue<float> throttle_pedal;
    ChassisSignalValue<float> drive_torque_nm;
    ChassisSignalValue<float> regen_torque_nm;
    ChassisSignalValue<float> motor_rpm;
    ChassisSignalValue<GearRequest> actual_gear;
    ChassisSignalValue<GearShiftState> shift_state;
    ChassisSignalValue<bool> powertrain_available;
};

struct ChassisBrakingParkingGroup {
    bool included = false;
    ChassisSignalValue<float> brake_pedal;
    ChassisSignalValue<float> master_cylinder_pressure_pa;
    ChassisSignalValue<float> brake_torque_nm;
    ChassisSignalValue<bool> parking_brake_engaged;
    ChassisSignalValue<bool> auto_hold_active;
    ChassisSignalValue<bool> abs_active;
    ChassisSignalValue<bool> esc_active;
    ChassisSignalValue<bool> tcs_active;
};

struct ChassisLightingGroup {
    bool included = false;
    ChassisSignalValue<uint32_t> actual_lighting_mask;
    ChassisSignalValue<bool> position_light_on;
    ChassisSignalValue<bool> low_beam_on;
    ChassisSignalValue<bool> high_beam_on;
    ChassisSignalValue<bool> left_turn_on;
    ChassisSignalValue<bool> right_turn_on;
    ChassisSignalValue<bool> hazard_on;
    ChassisSignalValue<bool> brake_light_on;
    ChassisSignalValue<bool> reverse_light_on;
};

struct ChassisDomainDiag {
    ControlDomain domain = ControlDomain::kLateral;
    std::string active_source;
    uint32_t authority_generation = 0;
    uint64_t latched_seq = 0;
    CommandStatus last_status = CommandStatus::kReceived;
    bool saturated = false;
    bool timed_out = false;
};

struct ChassisControlDiagGroup {
    bool included = false;
    std::vector<ChassisDomainDiag> domains;
    std::vector<std::string> fault_codes;
    std::map<std::string, double> vendor_extensions;
};

struct ChassisSample {
    SensorSampleHeader header{};
    EntityId vehicle_id{};
    uint32_t included_group_mask = 0;

    ChassisBodyMotionGroup body_motion{};
    ChassisSteeringGroup steering{};
    ChassisWheelsGroup wheels{};
    ChassisPowertrainGroup powertrain{};
    ChassisBrakingParkingGroup braking_parking{};
    ChassisLightingGroup lighting{};
    ChassisControlDiagGroup control_diag{};
};

// Unified logical ChassisSensor: read-only, runs independently with zero cameras/GPU.
class ChassisSensor {
public:
    explicit ChassisSensor(const ChassisCapabilityManifest& manifest,
                           const ChassisRealisticNoiseConfig& noise_cfg = {});

    const ChassisCapabilityManifest& Manifest() const { return manifest_; }
    ChassisCapabilityManifest& MutableManifest() { return manifest_; }

    ChassisNegotiationResult NegotiateSubscription(const ChassisSubscriptionRequest& req) const;

    // Pure read-only sampling: never mutates vehicle dynamics or control authority.
    ChassisSample Sample(RunBatchId run_batch,
                         uint64_t sequence,
                         RationalTime sample_time,
                         const VehicleChassisState& state,
                         const VehicleControlManager* control_mgr,
                         const ChassisSubscriptionRequest& sub,
                         uint64_t scenario_seed = 42) const;

private:
    ChassisCapabilityManifest manifest_;
    ChassisRealisticNoiseConfig noise_cfg_;
};

}  // namespace gs
