#pragma once

#include <array>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "engine/core/interfaces/sim_interfaces.hpp"
#include "engine/core/math/math_types.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"
#include "simulation/vehicle/tir_parser.hpp"
#include "simulation/vehicle/vehicle_dynamics.hpp"

namespace gs {

// Monotonic 1D piecewise-linear lookup table with endpoint clamping.
struct LookupTable1D {
    std::vector<float> x;
    std::vector<float> y;

    bool IsValid() const { return !x.empty() && x.size() == y.size(); }
    float Evaluate(float query_x) const;
};

// Bilinear 2D lookup table (x_axis x y_axis -> values[ix][iy]) with endpoint clamping.
struct LookupTable2D {
    std::vector<float> x_axis;
    std::vector<float> y_axis;
    std::vector<std::vector<float>> values;  // values.size() == x_axis.size(), each row == y_axis.size()

    bool IsValid() const;
    float Evaluate(float query_x, float query_y) const;
};

enum class DrivetrainType : uint8_t {
    kFwd = 0,
    kRwd = 1,
    kAwd = 2,
};

// Per-wheel terrain/road contact query result for 3D ground height, normal, and surface friction.
struct WheelGroundContact {
    float height_m = 0.0f;
    Vec3f normal_enu{0.0f, 0.0f, 1.0f};
    float friction_scale = -1.0f;  // < 0 => inherit model's road_mu_scale_
    bool hit = true;
};

using GroundContactQueryFn = std::function<WheelGroundContact(const Vec3f& wheel_world_pos)>;

// Complete YAML-backed vehicle calibration profile for the Ego 14-DOF vehicle model.
struct VehicleCalibrationProfile {
    std::string name = "c_segment_ev_sedan";
    std::string vehicle_class = "passenger_sedan";
    std::string tir_file_path = "passenger_sedan_235_45R18.tir";
    std::string resolved_tir_path;

    // Mass & Inertia (sprung + 4 unsprung corners)
    float sprung_mass_kg = 1520.0f;
    float unsprung_mass_front_kg = 45.0f;  // Per front wheel
    float unsprung_mass_rear_kg = 45.0f;   // Per rear wheel
    float cg_height_m = 0.54f;
    float cg_to_front_axle_m = 1.32f;      // a
    float cg_to_rear_axle_m = 1.48f;       // b (wheelbase = a + b = 2.80 m)
    float track_front_m = 1.60f;
    float track_rear_m = 1.60f;
    float ixx_kgm2 = 580.0f;               // Roll inertia
    float iyy_kgm2 = 2650.0f;              // Pitch inertia
    float izz_kgm2 = 2950.0f;              // Yaw inertia
    float wheel_inertia_kgm2 = 1.25f;
    float wheel_radius_m = 0.334f;

    // Aerodynamics
    float air_density_kgm3 = 1.225f;
    float frontal_area_m2 = 2.32f;
    float drag_coeff_cd = 0.26f;
    float downforce_coeff_cl = 0.05f;

    // Suspension & Anti-Roll Bars
    float front_spring_stiffness_npm = 32000.0f;
    float rear_spring_stiffness_npm = 36000.0f;
    float front_damper_nspm = 3400.0f;
    float rear_damper_nspm = 3800.0f;
    float front_arb_stiffness_npm = 18000.0f;
    float rear_arb_stiffness_npm = 14000.0f;
    float max_suspension_compression_m = 0.11f;
    float max_suspension_droop_m = 0.11f;
    float roll_center_height_front_m = 0.12f;
    float roll_center_height_rear_m = 0.16f;
    float pitch_center_height_m = 0.15f;

    // Steering & Drivetrain & Braking
    float steering_ratio = 15.2f;
    float max_steering_wheel_rad = 9.0f;
    float max_front_wheel_angle_rad = 0.62f;
    DrivetrainType drivetrain = DrivetrainType::kAwd;
    float awd_front_torque_split = 0.35f;
    float final_drive_ratio = 9.0f;
    float drivetrain_efficiency = 0.94f;
    float max_motor_rpm = 16000.0f;
    float max_speed_mps = 58.0f;
    float max_reverse_speed_mps = 12.0f;
    float brake_front_bias = 0.65f;
    float max_brake_pressure_pa = 1.2e7f;
    float parking_brake_torque_nm = 2600.0f;
    float gear_interlock_speed_mps = 0.5f;
    float brake_light_decel_threshold_mps2 = 0.3f;

    // Calibrated Lookup Tables (LUTs)
    LookupTable1D steering_wheel_to_left_wheel_rad;   // SW angle (rad) -> FL road wheel (rad)
    LookupTable1D steering_wheel_to_right_wheel_rad;  // SW angle (rad) -> FR road wheel (rad)
    LookupTable2D throttle_rpm_to_motor_torque_nm;    // throttle [0..1] x RPM -> motor torque (Nm)
    LookupTable1D brake_pedal_to_front_torque_nm;     // brake pedal [0..1] -> per-wheel front Nm
    LookupTable1D brake_pedal_to_rear_torque_nm;      // brake pedal [0..1] -> per-wheel rear Nm

    // Actuators
    ActuatorConfig steering_actuator{};
    ActuatorConfig throttle_actuator{};
    ActuatorConfig brake_actuator{};

    // Active Safety: ABS / ESC / TCS
    bool abs_enabled = true;
    float abs_slip_threshold = -0.14f;
    float abs_slip_release = -0.06f;
    float abs_min_speed_mps = 2.0f;
    float abs_min_pressure_scale = 0.12f;

    bool esc_enabled = true;
    float esc_yaw_rate_deadband_radps = 0.06f;
    float esc_yaw_gain_nm_per_radps = 4200.0f;
    float esc_max_brake_torque_nm = 2800.0f;
    float esc_min_speed_mps = 3.5f;

    bool tcs_enabled = true;
    float tcs_slip_threshold = 0.14f;

    float TotalMassKg() const {
        return sprung_mass_kg + 2.0f * (unsprung_mass_front_kg + unsprung_mass_rear_kg);
    }
    float WheelbaseM() const { return cg_to_front_axle_m + cg_to_rear_axle_m; }

    static VehicleCalibrationProfile DefaultPassengerSedan();
    static bool LoadFromYaml(const std::string& yaml_path,
                             VehicleCalibrationProfile* out,
                             std::string* err_out = nullptr);
};

// Complete bit-exact checkpoint state for an ActuatorChannel shadow & 14-DOF vehicle model.
struct ActuatorDelayedCmdSnapshot {
    RationalTime latch_time{};
    RationalTime ready_time{};
    float commanded_value = 0.0f;
    uint64_t audit_id = 0;
    float rate_limit_override = 0.0f;
};

struct ActuatorChannelCheckpointState {
    float output = 0.0f;
    float output_rate = 0.0f;
    float latest_command = 0.0f;
    bool saturated = false;
    bool has_active_cmd = false;
    float active_cmd_value = 0.0f;
    float active_cmd_rate_limit = 0.0f;
    bool has_last_advance_time = false;
    RationalTime last_advance_time{};
    std::vector<ActuatorDelayedCmdSnapshot> pending_delay_line;
};

struct FourWheelCheckpointState {
    EntityId vehicle_id{};
    RationalTime sim_time{};

    // 6-DOF sprung body pose, elevation reference, and velocities
    double x_m = 0.0;
    double y_m = 0.0;
    double z_m = 0.0;
    double base_z_m = 0.0;
    double z_heave_m = 0.0;
    double roll_rad = 0.0;
    double pitch_rad = 0.0;
    double yaw_rad = 0.0;

    double vx_mps = 0.0;
    double vy_mps = 0.0;
    double vz_mps = 0.0;
    double p_radps = 0.0;
    double q_radps = 0.0;
    double r_radps = 0.0;

    double ax_body_mps2 = 0.0;
    double ay_body_mps2 = 0.0;
    double az_body_mps2 = 0.0;

    double prev_fx_total_n = 0.0;
    double prev_fy_front_n = 0.0;
    double prev_fy_rear_n = 0.0;

    // 4-DOF unsprung vertical states & 4-DOF wheel spin states
    std::array<double, 4> z_unsprung_m{0.0, 0.0, 0.0, 0.0};
    std::array<double, 4> vz_unsprung_mps{0.0, 0.0, 0.0, 0.0};
    std::array<double, 4> omega_radps{0.0, 0.0, 0.0, 0.0};
    std::array<double, 4> wheel_cum_angle_rad{0.0, 0.0, 0.0, 0.0};

    // Per-wheel loads, suspension, slip, ABS pressure & fault flags
    std::array<float, 4> static_corner_load_n{};
    std::array<float, 4> wheel_fz_n{};
    std::array<float, 4> susp_travel_m{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> slip_ratio{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> slip_angle_rad{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> wheel_steer_rad{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> wheel_brake_torque_nm{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> abs_pressure_scale{1.0f, 1.0f, 1.0f, 1.0f};
    std::array<bool, 4> wheel_grounded{true, true, true, true};
    std::array<float, 4> wheel_aligning_mz_nm{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<bool, 4> wheel_fault{false, false, false, false};

    // Surface friction, substep rate, active safety & audit tracking
    float road_mu_scale = 0.95f;
    double substep_hz = 400.0;
    float last_drive_torque_nm = 0.0f;
    float last_brake_torque_nm = 0.0f;
    bool step_abs_active = false;
    bool step_esc_active = false;
    bool step_tcs_active = false;

    uint64_t last_lat_audit_id = 0;
    uint64_t last_long_audit_id = 0;
    uint64_t last_gear_audit_id = 0;

    // Actuator lag & delay-line states
    ActuatorChannelCheckpointState steer_actuator{};
    ActuatorChannelCheckpointState throttle_actuator{};
    ActuatorChannelCheckpointState brake_actuator{};

    // Persistent chassis state fields
    double odometer_m = 0.0;
    GearRequest actual_gear = GearRequest::kDrive;
    GearShiftState shift_state = GearShiftState::kIdle;
    bool parking_brake_engaged = false;
    uint32_t commanded_lighting_mask = 0;
    uint32_t actual_lighting_mask = 0;
    std::vector<std::string> fault_codes;
};

// High-fidelity 14-DOF Ego Vehicle Dynamics Model:
//   - 6-DOF sprung body (x, y, z_heave, roll, pitch, yaw)
//   - 4-DOF wheel unsprung vertical suspension travel (FL, FR, RL, RR)
//   - 4-DOF wheel spin angular velocities (omega_FL, FR, RL, RR)
//   - Combined-slip Pacejka MF-Tyre (.tir) tire forces with friction ellipse
//   - Calibrated 1D/2D YAML LUTs (Ackermann steering, motor torque, F/R brakes)
//   - Dynamic road surface friction coupling + active ABS / ESC / TCS
class CalibratedFourWheelModel final : public IVehicleDynamicsModel {
public:
    CalibratedFourWheelModel(EntityId vehicle_id,
                             const VehicleCalibrationProfile& profile,
                             const PacejkaTirParams& tir_params,
                             const Transform3f& initial_pose = Transform3f::Identity(),
                             float initial_speed_mps = 0.0f);

    static std::unique_ptr<CalibratedFourWheelModel> CreateFromYaml(
        EntityId vehicle_id,
        const std::string& yaml_path,
        const Transform3f& initial_pose = Transform3f::Identity(),
        float initial_speed_mps = 0.0f,
        std::string* err_out = nullptr);

    std::string ModelName() const override { return "calibrated/four_wheel_14dof"; }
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

    // Optional terrain/road contact query hook (defaults to flat z = base_z_m_ when unset).
    void SetGroundQueryCallback(GroundContactQueryFn cb);

    // Dynamic road friction coupling (dry ~0.95-1.0, wet ~0.45-0.55, icy ~0.25).
    void SetRoadFrictionScale(float mu_scale);
    void SetSurfaceState(const DynamicSurfaceState& surface);
    float RoadFrictionScale() const { return road_mu_scale_; }

    // Internal substep frequency (default 400 Hz for stiff-tire stability).
    void SetSubstepHz(double hz);
    double SubstepHz() const { return substep_hz_; }

    // Enable/disable active safety controllers for A/B testing (e.g. wet ABS benchmark).
    void SetAbsEnabled(bool enabled) { profile_.abs_enabled = enabled; }
    void SetEscEnabled(bool enabled) { profile_.esc_enabled = enabled; }
    void SetTcsEnabled(bool enabled) { profile_.tcs_enabled = enabled; }

    // 14-DOF telemetry accessors
    float BodyRollRad() const { return static_cast<float>(roll_rad_); }
    float BodyPitchRad() const { return static_cast<float>(pitch_rad_); }
    float BodyYawRad() const { return static_cast<float>(yaw_rad_); }
    float BodyHeaveM() const { return static_cast<float>(z_heave_m_); }
    Vec3f BodyAngularVelocityRadps() const {
        return {static_cast<float>(p_radps_),
                static_cast<float>(q_radps_),
                static_cast<float>(r_radps_)};
    }
    const std::array<float, 4>& WheelSuspensionTravelM() const { return susp_travel_m_; }
    const std::array<float, 4>& WheelSlipAnglesRad() const { return slip_angle_rad_; }
    const std::array<float, 4>& WheelVerticalLoadsN() const { return wheel_fz_n_; }

    const VehicleCalibrationProfile& Profile() const { return profile_; }
    const PacejkaTirParams& TirParams() const { return tir_; }

    // Complete deterministic checkpoint export/import (preserves full 14-DOF + actuator state).
    FourWheelCheckpointState ExportCheckpointState() const;
    bool ImportCheckpointState(const FourWheelCheckpointState& cp);

private:
    struct ActuatorShadow {
        bool has_active_cmd = false;
        float active_cmd_value = 0.0f;
        float active_cmd_rate_limit = 0.0f;
        bool has_last_advance_time = false;
        RationalTime last_advance_time{};
        std::vector<ActuatorDelayedCmdSnapshot> delay_line;

        void RecordSetCommand(const ActuatorConfig& cfg,
                              float value,
                              RationalTime latch_time,
                              uint64_t audit_id,
                              float rate_limit_override);
        void RecordAdvance(RationalTime t_end);
        ActuatorChannelCheckpointState Export(const ActuatorChannel& ch) const;
        void Import(const ActuatorChannelCheckpointState& cp,
                    ActuatorChannel& ch,
                    RationalTime fallback_time);
    };

    void InitializeEquilibrium(const Transform3f& initial_pose, float initial_speed_mps);
    void IntegrateSubstep(double dt,
                          float steer_wheel_rad,
                          float throttle_eff,
                          float brake_eff,
                          bool braking_requested);

    VehicleCalibrationProfile profile_{};
    PacejkaTirParams tir_{};

    ActuatorChannel steer_actuator_;
    ActuatorChannel throttle_actuator_;
    ActuatorChannel brake_actuator_;
    ActuatorShadow steer_shadow_;
    ActuatorShadow throttle_shadow_;
    ActuatorShadow brake_shadow_;
    GroundContactQueryFn ground_query_cb_;

    VehicleChassisState state_{};

    // 6-DOF sprung body states (world ENU position + Euler ZYX + body-frame velocities).
    double x_m_ = 0.0;
    double y_m_ = 0.0;
    double z_m_ = 0.0;       // Absolute world ENU elevation (unbounded for hills/ramps/overpasses)
    double base_z_m_ = 0.0;  // Continuously tracked local ground reference elevation
    double z_heave_m_ = 0.0; // Local heave relative to base_z_m_ (z_m_ - base_z_m_)
    double roll_rad_ = 0.0;
    double pitch_rad_ = 0.0;
    double yaw_rad_ = 0.0;

    double vx_mps_ = 0.0;
    double vy_mps_ = 0.0;
    double vz_mps_ = 0.0;
    double p_radps_ = 0.0;  // Roll rate (body frame)
    double q_radps_ = 0.0;  // Pitch rate (body frame)
    double r_radps_ = 0.0;  // Yaw rate (body frame)

    double ax_body_mps2_ = 0.0;
    double ay_body_mps2_ = 0.0;
    double az_body_mps2_ = 0.0;

    // Previous-substep tire forces for instantaneous geometric roll/pitch-center load transfer.
    double prev_fx_total_n_ = 0.0;
    double prev_fy_front_n_ = 0.0;
    double prev_fy_rear_n_ = 0.0;

    // 4-DOF unsprung vertical states (relative to nominal static equilibrium)
    std::array<double, 4> z_unsprung_m_{0.0, 0.0, 0.0, 0.0};
    std::array<double, 4> vz_unsprung_mps_{0.0, 0.0, 0.0, 0.0};

    // 4-DOF wheel spin angular velocities
    std::array<double, 4> omega_radps_{0.0, 0.0, 0.0, 0.0};
    std::array<double, 4> wheel_cum_angle_rad_{0.0, 0.0, 0.0, 0.0};

    // Per-wheel telemetry & active control states (order: 0=FL, 1=FR, 2=RL, 3=RR)
    std::array<float, 4> static_corner_load_n_{};
    std::array<float, 4> wheel_fz_n_{};
    std::array<float, 4> susp_travel_m_{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> slip_ratio_{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> slip_angle_rad_{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> wheel_steer_rad_{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> wheel_brake_torque_nm_{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> abs_pressure_scale_{1.0f, 1.0f, 1.0f, 1.0f};
    std::array<bool, 4> wheel_grounded_{true, true, true, true};
    std::array<float, 4> wheel_aligning_mz_nm_{0.0f, 0.0f, 0.0f, 0.0f};

    float road_mu_scale_ = 0.95f;
    double substep_hz_ = 400.0;
    float last_drive_torque_nm_ = 0.0f;
    float last_brake_torque_nm_ = 0.0f;
    bool step_abs_active_ = false;
    bool step_esc_active_ = false;
    bool step_tcs_active_ = false;

    uint64_t last_lat_audit_id_ = 0;
    uint64_t last_long_audit_id_ = 0;
    uint64_t last_gear_audit_id_ = 0;
};

}  // namespace gs
