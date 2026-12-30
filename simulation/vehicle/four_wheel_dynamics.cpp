#include "simulation/vehicle/four_wheel_dynamics.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>

#include <yaml-cpp/yaml.h>

namespace gs {

namespace {

constexpr double kGravity = 9.81;

float ClampFinite(float v, float lo, float hi) {
    if (!std::isfinite(v)) return 0.0f;
    return std::clamp(v, lo, hi);
}

double ClampFiniteD(double v, double lo, double hi) {
    if (!std::isfinite(v)) return 0.0;
    return std::clamp(v, lo, hi);
}

// Double-precision 3D rotation matrix R = Rz(yaw) * Ry(pitch) * Rx(roll) mapping body -> world ENU.
struct Rotation3d {
    double r00 = 1.0, r01 = 0.0, r02 = 0.0;
    double r10 = 0.0, r11 = 1.0, r12 = 0.0;
    double r20 = 0.0, r21 = 0.0, r22 = 1.0;

    static Rotation3d FromEulerZYX(double roll, double pitch, double yaw) {
        const double cr = std::cos(roll), sr = std::sin(roll);
        const double cp = std::cos(pitch), sp = std::sin(pitch);
        const double cy = std::cos(yaw), sy = std::sin(yaw);
        Rotation3d m;
        m.r00 = cy * cp;
        m.r01 = cy * sp * sr - sy * cr;
        m.r02 = cy * sp * cr + sy * sr;
        m.r10 = sy * cp;
        m.r11 = sy * sp * sr + cy * cr;
        m.r12 = sy * sp * cr - cy * sr;
        m.r20 = -sp;
        m.r21 = cp * sr;
        m.r22 = cp * cr;
        return m;
    }

    Vec3d BodyToWorld(double x, double y, double z) const {
        return {
            r00 * x + r01 * y + r02 * z,
            r10 * x + r11 * y + r12 * z,
            r20 * x + r21 * y + r22 * z,
        };
    }

    Vec3d WorldToBody(double x, double y, double z) const {
        return {
            r00 * x + r10 * y + r20 * z,
            r01 * x + r11 * y + r21 * z,
            r02 * x + r12 * y + r22 * z,
        };
    }
};

void ExtractEulerZYX(const Quatf& q_in, double& roll_out, double& pitch_out, double& yaw_out) {
    const Quatf q = q_in.Normalized();
    const double sinr_cosp = 2.0 * (static_cast<double>(q.w) * q.x + static_cast<double>(q.y) * q.z);
    const double cosr_cosp = 1.0 - 2.0 * (static_cast<double>(q.x) * q.x + static_cast<double>(q.y) * q.y);
    roll_out = std::atan2(sinr_cosp, cosr_cosp);

    const double sinp = std::clamp(
        2.0 * (static_cast<double>(q.w) * q.y - static_cast<double>(q.z) * q.x), -1.0, 1.0);
    pitch_out = std::asin(sinp);

    const double siny_cosp = 2.0 * (static_cast<double>(q.w) * q.z + static_cast<double>(q.x) * q.y);
    const double cosy_cosp = 1.0 - 2.0 * (static_cast<double>(q.y) * q.y + static_cast<double>(q.z) * q.z);
    yaw_out = std::atan2(siny_cosp, cosy_cosp);
}

bool IsStrictlyIncreasing(const std::vector<float>& axis) {
    if (axis.empty()) return false;
    if (!std::isfinite(axis.front())) return false;
    for (size_t i = 1; i < axis.size(); ++i) {
        if (!std::isfinite(axis[i]) || !(axis[i] > axis[i - 1])) {
            return false;
        }
    }
    return true;
}

bool ParseLut1D(const YAML::Node& node, LookupTable1D* out, std::string* err_out = nullptr) {
    if (!node || !node.IsMap()) {
        if (err_out) *err_out = "LUT1D node is missing or not a YAML map";
        return false;
    }
    auto x_node = node["x"];
    auto y_node = node["y"];
    if (!x_node || !y_node || !x_node.IsSequence() || !y_node.IsSequence()) {
        if (err_out) *err_out = "LUT1D requires sequence fields 'x' and 'y'";
        return false;
    }
    if (x_node.size() == 0 || x_node.size() != y_node.size()) {
        if (err_out) *err_out = "LUT1D 'x' and 'y' must be non-empty and equal length";
        return false;
    }

    LookupTable1D lut;
    lut.x.reserve(x_node.size());
    lut.y.reserve(y_node.size());
    for (size_t i = 0; i < x_node.size(); ++i) {
        float xv = x_node[i].as<float>();
        float yv = y_node[i].as<float>();
        if (!std::isfinite(xv) || !std::isfinite(yv)) {
            if (err_out) *err_out = "LUT1D contains non-finite value";
            return false;
        }
        lut.x.push_back(xv);
        lut.y.push_back(yv);
    }
    if (!IsStrictlyIncreasing(lut.x)) {
        if (err_out) *err_out = "LUT1D 'x' axis must be strictly increasing";
        return false;
    }
    *out = std::move(lut);
    return true;
}

bool ParseLut2D(const YAML::Node& node, LookupTable2D* out, std::string* err_out = nullptr) {
    if (!node || !node.IsMap()) {
        if (err_out) *err_out = "LUT2D node is missing or not a YAML map";
        return false;
    }
    auto x_node = node["x_axis"];
    auto y_node = node["y_axis"];
    auto v_node = node["values"];
    if (!x_node || !y_node || !v_node) {
        if (err_out) *err_out = "LUT2D requires 'x_axis', 'y_axis', and 'values'";
        return false;
    }
    if (!x_node.IsSequence() || !y_node.IsSequence() || !v_node.IsSequence()) {
        if (err_out) *err_out = "LUT2D 'x_axis', 'y_axis', and 'values' must be sequences";
        return false;
    }
    if (x_node.size() == 0 || y_node.size() == 0 || v_node.size() != x_node.size()) {
        if (err_out) *err_out = "LUT2D dimensions are empty or mismatched";
        return false;
    }

    LookupTable2D lut;
    for (size_t i = 0; i < x_node.size(); ++i) lut.x_axis.push_back(x_node[i].as<float>());
    for (size_t j = 0; j < y_node.size(); ++j) lut.y_axis.push_back(y_node[j].as<float>());
    if (!IsStrictlyIncreasing(lut.x_axis) || !IsStrictlyIncreasing(lut.y_axis)) {
        if (err_out) *err_out = "LUT2D 'x_axis' and 'y_axis' must be strictly increasing";
        return false;
    }

    lut.values.resize(lut.x_axis.size());
    for (size_t i = 0; i < lut.x_axis.size(); ++i) {
        if (!v_node[i].IsSequence() || v_node[i].size() != lut.y_axis.size()) {
            if (err_out) *err_out = "LUT2D row length does not match 'y_axis' length";
            return false;
        }
        lut.values[i].reserve(lut.y_axis.size());
        for (size_t j = 0; j < lut.y_axis.size(); ++j) {
            float vv = v_node[i][j].as<float>();
            if (!std::isfinite(vv)) {
                if (err_out) *err_out = "LUT2D contains non-finite value";
                return false;
            }
            lut.values[i].push_back(vv);
        }
    }
    if (!lut.IsValid()) {
        if (err_out) *err_out = "LUT2D failed structural validation";
        return false;
    }
    *out = std::move(lut);
    return true;
}

void ParseActuatorYaml(const YAML::Node& node, ActuatorConfig* cfg) {
    if (!node || !node.IsMap() || !cfg) return;
    if (node["pure_delay_s"]) cfg->pure_delay_s = node["pure_delay_s"].as<double>();
    if (node["deadband"]) cfg->deadband = node["deadband"].as<float>();
    if (node["min_value"]) cfg->min_value = node["min_value"].as<float>();
    if (node["max_value"]) cfg->max_value = node["max_value"].as<float>();
    if (node["max_rate_per_s"]) cfg->max_rate_per_s = node["max_rate_per_s"].as<float>();
    if (node["time_constant_s"]) cfg->time_constant_s = node["time_constant_s"].as<double>();
}

}  // namespace

// ---------------------------------------------------------------------------
// LookupTable1D & LookupTable2D
// ---------------------------------------------------------------------------

float LookupTable1D::Evaluate(float query_x) const {
    if (!IsValid()) return 0.0f;
    if (x.size() == 1 || query_x <= x.front()) return y.front();
    if (query_x >= x.back()) return y.back();

    auto it = std::upper_bound(x.begin(), x.end(), query_x);
    size_t hi = static_cast<size_t>(std::distance(x.begin(), it));
    size_t lo = hi - 1;
    float denom = x[hi] - x[lo];
    if (std::abs(denom) < 1e-12f) return y[lo];
    float t = (query_x - x[lo]) / denom;
    return y[lo] + t * (y[hi] - y[lo]);
}

bool LookupTable2D::IsValid() const {
    if (x_axis.empty() || y_axis.empty() || values.size() != x_axis.size()) return false;
    for (const auto& row : values) {
        if (row.size() != y_axis.size()) return false;
    }
    return true;
}

float LookupTable2D::Evaluate(float query_x, float query_y) const {
    if (!IsValid()) return 0.0f;

    auto find_bracket = [](const std::vector<float>& axis, float q,
                           size_t* i0, size_t* i1, float* frac) {
        if (axis.size() == 1 || q <= axis.front()) {
            *i0 = 0; *i1 = 0; *frac = 0.0f;
            return;
        }
        if (q >= axis.back()) {
            *i0 = axis.size() - 1; *i1 = axis.size() - 1; *frac = 0.0f;
            return;
        }
        auto it = std::upper_bound(axis.begin(), axis.end(), q);
        *i1 = static_cast<size_t>(std::distance(axis.begin(), it));
        *i0 = *i1 - 1;
        float d = axis[*i1] - axis[*i0];
        *frac = (std::abs(d) > 1e-12f) ? ((q - axis[*i0]) / d) : 0.0f;
    };

    size_t ix0 = 0, ix1 = 0, iy0 = 0, iy1 = 0;
    float fx = 0.0f, fy = 0.0f;
    find_bracket(x_axis, query_x, &ix0, &ix1, &fx);
    find_bracket(y_axis, query_y, &iy0, &iy1, &fy);

    float v00 = values[ix0][iy0];
    float v01 = values[ix0][iy1];
    float v10 = values[ix1][iy0];
    float v11 = values[ix1][iy1];
    float v0 = v00 + fy * (v01 - v00);
    float v1 = v10 + fy * (v11 - v10);
    return v0 + fx * (v1 - v0);
}

// ---------------------------------------------------------------------------
// VehicleCalibrationProfile
// ---------------------------------------------------------------------------

VehicleCalibrationProfile VehicleCalibrationProfile::DefaultPassengerSedan() {
    VehicleCalibrationProfile p;

    // Ackermann 1D steering LUTs: inner wheel turns slightly sharper than outer wheel.
    // Steering wheel angle in rad (positive = left turn) -> FL (left) and FR (right) wheel angles.
    const std::vector<float> sw_angles = {
        -9.0f, -6.0f, -3.0f, -1.5f, -0.5f, 0.0f, 0.5f, 1.5f, 3.0f, 6.0f, 9.0f
    };
    p.steering_wheel_to_left_wheel_rad.x = sw_angles;
    p.steering_wheel_to_right_wheel_rad.x = sw_angles;
    p.steering_wheel_to_left_wheel_rad.y.reserve(sw_angles.size());
    p.steering_wheel_to_right_wheel_rad.y.reserve(sw_angles.size());

    const float L = p.WheelbaseM();
    const float W = p.track_front_m;
    for (float sw : sw_angles) {
        float avg = std::clamp(sw / p.steering_ratio, -p.max_front_wheel_angle_rad,
                               p.max_front_wheel_angle_rad);
        if (std::abs(avg) < 1e-5f) {
            p.steering_wheel_to_left_wheel_rad.y.push_back(0.0f);
            p.steering_wheel_to_right_wheel_rad.y.push_back(0.0f);
        } else {
            float cot_avg = 1.0f / std::tan(avg);
            float delta_l = std::atan(1.0f / (cot_avg - 0.5f * W / L));
            float delta_r = std::atan(1.0f / (cot_avg + 0.5f * W / L));
            p.steering_wheel_to_left_wheel_rad.y.push_back(
                std::clamp(delta_l, -0.68f, 0.68f));
            p.steering_wheel_to_right_wheel_rad.y.push_back(
                std::clamp(delta_r, -0.68f, 0.68f));
        }
    }

    // 2D throttle [0..1] x motor RPM [0..16000] -> motor shaft torque (Nm)
    // Realistic ~220 kW EV drivetrain: 420 Nm peak up to 5000 RPM, then constant-power taper.
    p.throttle_rpm_to_motor_torque_nm.x_axis = {0.0f, 0.25f, 0.50f, 0.75f, 1.0f};
    p.throttle_rpm_to_motor_torque_nm.y_axis = {
        0.0f, 2000.0f, 4000.0f, 6000.0f, 8000.0f, 10000.0f, 12000.0f, 16000.0f
    };
    const std::vector<float> full_torque = {
        420.0f, 420.0f, 420.0f, 360.0f, 275.0f, 220.0f, 180.0f, 125.0f
    };
    p.throttle_rpm_to_motor_torque_nm.values.resize(5);
    const std::vector<float> throttle_scale = {0.0f, 0.22f, 0.48f, 0.76f, 1.0f};
    for (size_t i = 0; i < 5; ++i) {
        p.throttle_rpm_to_motor_torque_nm.values[i].resize(full_torque.size());
        for (size_t j = 0; j < full_torque.size(); ++j) {
            p.throttle_rpm_to_motor_torque_nm.values[i][j] = throttle_scale[i] * full_torque[j];
        }
    }

    // 1D Brake pedal [0..1] -> per-wheel brake torque (Nm) (65/35 F/R hydraulic split).
    p.brake_pedal_to_front_torque_nm.x = {0.0f, 0.1f, 0.3f, 0.6f, 0.85f, 1.0f};
    p.brake_pedal_to_front_torque_nm.y = {0.0f, 220.0f, 750.0f, 1650.0f, 2400.0f, 2900.0f};
    p.brake_pedal_to_rear_torque_nm.x = {0.0f, 0.1f, 0.3f, 0.6f, 0.85f, 1.0f};
    p.brake_pedal_to_rear_torque_nm.y = {0.0f, 120.0f, 400.0f, 900.0f, 1300.0f, 1550.0f};

    // Realistic passenger EV actuator dynamics
    p.steering_actuator.pure_delay_s = 0.015;
    p.steering_actuator.deadband = 0.002f;
    p.steering_actuator.min_value = -p.max_steering_wheel_rad;
    p.steering_actuator.max_value = p.max_steering_wheel_rad;
    p.steering_actuator.max_rate_per_s = 12.0f;
    p.steering_actuator.time_constant_s = 0.035;

    p.throttle_actuator.pure_delay_s = 0.010;
    p.throttle_actuator.deadband = 0.01f;
    p.throttle_actuator.min_value = 0.0f;
    p.throttle_actuator.max_value = 1.0f;
    p.throttle_actuator.max_rate_per_s = 8.0f;
    p.throttle_actuator.time_constant_s = 0.030;

    p.brake_actuator.pure_delay_s = 0.015;
    p.brake_actuator.deadband = 0.01f;
    p.brake_actuator.min_value = 0.0f;
    p.brake_actuator.max_value = 1.0f;
    p.brake_actuator.max_rate_per_s = 10.0f;
    p.brake_actuator.time_constant_s = 0.025;

    return p;
}

bool VehicleCalibrationProfile::LoadFromYaml(const std::string& yaml_path,
                                             VehicleCalibrationProfile* out,
                                             std::string* err_out) {
    if (!out) {
        if (err_out) *err_out = "Null VehicleCalibrationProfile output pointer";
        return false;
    }

    YAML::Node root;
    try {
        root = YAML::LoadFile(yaml_path);
    } catch (const std::exception& e) {
        if (err_out) *err_out = std::string("Failed to load calibration YAML: ") + e.what();
        return false;
    }

    VehicleCalibrationProfile p = DefaultPassengerSedan();

    try {
        if (root["vehicle"]) {
            const auto& v = root["vehicle"];
            if (v["name"]) p.name = v["name"].as<std::string>();
            if (v["class"]) p.vehicle_class = v["class"].as<std::string>();
            if (v["tir_file"]) p.tir_file_path = v["tir_file"].as<std::string>();
        }
        if (root["tir_file"]) {
            p.tir_file_path = root["tir_file"].as<std::string>();
        }

        if (root["mass_inertia"]) {
            const auto& m = root["mass_inertia"];
            if (m["sprung_mass_kg"]) p.sprung_mass_kg = m["sprung_mass_kg"].as<float>();
            if (m["unsprung_mass_front_kg"]) p.unsprung_mass_front_kg = m["unsprung_mass_front_kg"].as<float>();
            if (m["unsprung_mass_rear_kg"]) p.unsprung_mass_rear_kg = m["unsprung_mass_rear_kg"].as<float>();
            if (m["cg_height_m"]) p.cg_height_m = m["cg_height_m"].as<float>();
            if (m["cg_to_front_axle_m"]) p.cg_to_front_axle_m = m["cg_to_front_axle_m"].as<float>();
            if (m["cg_to_rear_axle_m"]) p.cg_to_rear_axle_m = m["cg_to_rear_axle_m"].as<float>();
            if (m["track_front_m"]) p.track_front_m = m["track_front_m"].as<float>();
            if (m["track_rear_m"]) p.track_rear_m = m["track_rear_m"].as<float>();
            if (m["ixx_kgm2"]) p.ixx_kgm2 = m["ixx_kgm2"].as<float>();
            if (m["iyy_kgm2"]) p.iyy_kgm2 = m["iyy_kgm2"].as<float>();
            if (m["izz_kgm2"]) p.izz_kgm2 = m["izz_kgm2"].as<float>();
            if (m["wheel_inertia_kgm2"]) p.wheel_inertia_kgm2 = m["wheel_inertia_kgm2"].as<float>();
            if (m["wheel_radius_m"]) p.wheel_radius_m = m["wheel_radius_m"].as<float>();
        }

        if (root["aerodynamics"]) {
            const auto& a = root["aerodynamics"];
            if (a["air_density_kgm3"]) p.air_density_kgm3 = a["air_density_kgm3"].as<float>();
            if (a["frontal_area_m2"]) p.frontal_area_m2 = a["frontal_area_m2"].as<float>();
            if (a["drag_coeff_cd"]) p.drag_coeff_cd = a["drag_coeff_cd"].as<float>();
            if (a["downforce_coeff_cl"]) p.downforce_coeff_cl = a["downforce_coeff_cl"].as<float>();
        }

        if (root["suspension"]) {
            const auto& s = root["suspension"];
            if (s["front_spring_stiffness_npm"]) p.front_spring_stiffness_npm = s["front_spring_stiffness_npm"].as<float>();
            if (s["rear_spring_stiffness_npm"]) p.rear_spring_stiffness_npm = s["rear_spring_stiffness_npm"].as<float>();
            if (s["front_damper_nspm"]) p.front_damper_nspm = s["front_damper_nspm"].as<float>();
            if (s["rear_damper_nspm"]) p.rear_damper_nspm = s["rear_damper_nspm"].as<float>();
            if (s["front_arb_stiffness_npm"]) p.front_arb_stiffness_npm = s["front_arb_stiffness_npm"].as<float>();
            if (s["rear_arb_stiffness_npm"]) p.rear_arb_stiffness_npm = s["rear_arb_stiffness_npm"].as<float>();
            if (s["max_compression_m"]) p.max_suspension_compression_m = s["max_compression_m"].as<float>();
            if (s["max_droop_m"]) p.max_suspension_droop_m = s["max_droop_m"].as<float>();
            if (s["roll_center_height_front_m"]) p.roll_center_height_front_m = s["roll_center_height_front_m"].as<float>();
            if (s["roll_center_height_rear_m"]) p.roll_center_height_rear_m = s["roll_center_height_rear_m"].as<float>();
            if (s["pitch_center_height_m"]) p.pitch_center_height_m = s["pitch_center_height_m"].as<float>();
        }

        if (root["drivetrain"]) {
            const auto& d = root["drivetrain"];
            if (d["type"]) {
                std::string dt = d["type"].as<std::string>();
                if (dt == "FWD" || dt == "fwd") p.drivetrain = DrivetrainType::kFwd;
                else if (dt == "RWD" || dt == "rwd") p.drivetrain = DrivetrainType::kRwd;
                else p.drivetrain = DrivetrainType::kAwd;
            }
            if (d["awd_front_torque_split"]) p.awd_front_torque_split = d["awd_front_torque_split"].as<float>();
            if (d["final_drive_ratio"]) p.final_drive_ratio = d["final_drive_ratio"].as<float>();
            if (d["efficiency"]) p.drivetrain_efficiency = d["efficiency"].as<float>();
            if (d["max_motor_rpm"]) p.max_motor_rpm = d["max_motor_rpm"].as<float>();
            if (d["max_speed_mps"]) p.max_speed_mps = d["max_speed_mps"].as<float>();
            if (d["steering_ratio"]) p.steering_ratio = d["steering_ratio"].as<float>();
            if (d["max_front_wheel_angle_rad"]) p.max_front_wheel_angle_rad = d["max_front_wheel_angle_rad"].as<float>();
            if (d["max_steering_wheel_rad"]) p.max_steering_wheel_rad = d["max_steering_wheel_rad"].as<float>();
            if (d["brake_front_bias"]) p.brake_front_bias = d["brake_front_bias"].as<float>();
            if (d["max_brake_pressure_pa"]) p.max_brake_pressure_pa = d["max_brake_pressure_pa"].as<float>();
        }

        if (root["luts"]) {
            const auto& l = root["luts"];
            std::string lut_err;
            if (l["steering_wheel_to_left_wheel_rad"]) {
                if (!ParseLut1D(l["steering_wheel_to_left_wheel_rad"],
                                &p.steering_wheel_to_left_wheel_rad, &lut_err)) {
                    if (err_out) *err_out = "Invalid LUT steering_wheel_to_left_wheel_rad: " + lut_err;
                    return false;
                }
            }
            if (l["steering_wheel_to_right_wheel_rad"]) {
                if (!ParseLut1D(l["steering_wheel_to_right_wheel_rad"],
                                &p.steering_wheel_to_right_wheel_rad, &lut_err)) {
                    if (err_out) *err_out = "Invalid LUT steering_wheel_to_right_wheel_rad: " + lut_err;
                    return false;
                }
            }
            if (l["throttle_rpm_to_motor_torque_nm"]) {
                if (!ParseLut2D(l["throttle_rpm_to_motor_torque_nm"],
                                &p.throttle_rpm_to_motor_torque_nm, &lut_err)) {
                    if (err_out) *err_out = "Invalid LUT throttle_rpm_to_motor_torque_nm: " + lut_err;
                    return false;
                }
            }
            if (l["brake_pedal_to_front_torque_nm"]) {
                if (!ParseLut1D(l["brake_pedal_to_front_torque_nm"],
                                &p.brake_pedal_to_front_torque_nm, &lut_err)) {
                    if (err_out) *err_out = "Invalid LUT brake_pedal_to_front_torque_nm: " + lut_err;
                    return false;
                }
            }
            if (l["brake_pedal_to_rear_torque_nm"]) {
                if (!ParseLut1D(l["brake_pedal_to_rear_torque_nm"],
                                &p.brake_pedal_to_rear_torque_nm, &lut_err)) {
                    if (err_out) *err_out = "Invalid LUT brake_pedal_to_rear_torque_nm: " + lut_err;
                    return false;
                }
            }
        }

        if (root["actuators"]) {
            const auto& act = root["actuators"];
            if (act["steering"]) ParseActuatorYaml(act["steering"], &p.steering_actuator);
            if (act["throttle"]) ParseActuatorYaml(act["throttle"], &p.throttle_actuator);
            if (act["brake"]) ParseActuatorYaml(act["brake"], &p.brake_actuator);
        }

        if (root["active_safety"]) {
            const auto& as = root["active_safety"];
            if (as["abs_enabled"]) p.abs_enabled = as["abs_enabled"].as<bool>();
            if (as["abs_slip_threshold"]) p.abs_slip_threshold = as["abs_slip_threshold"].as<float>();
            if (as["abs_slip_release"]) p.abs_slip_release = as["abs_slip_release"].as<float>();
            if (as["abs_min_speed_mps"]) p.abs_min_speed_mps = as["abs_min_speed_mps"].as<float>();
            if (as["esc_enabled"]) p.esc_enabled = as["esc_enabled"].as<bool>();
            if (as["esc_yaw_rate_deadband_radps"]) p.esc_yaw_rate_deadband_radps = as["esc_yaw_rate_deadband_radps"].as<float>();
            if (as["esc_yaw_gain_nm_per_radps"]) p.esc_yaw_gain_nm_per_radps = as["esc_yaw_gain_nm_per_radps"].as<float>();
            if (as["esc_max_brake_torque_nm"]) p.esc_max_brake_torque_nm = as["esc_max_brake_torque_nm"].as<float>();
            if (as["esc_min_speed_mps"]) p.esc_min_speed_mps = as["esc_min_speed_mps"].as<float>();
            if (as["tcs_enabled"]) p.tcs_enabled = as["tcs_enabled"].as<bool>();
            if (as["tcs_slip_threshold"]) p.tcs_slip_threshold = as["tcs_slip_threshold"].as<float>();
        }
    } catch (const std::exception& e) {
        if (err_out) *err_out = std::string("Error parsing calibration YAML fields: ") + e.what();
        return false;
    }

    // Resolve .tir path relative to YAML directory if not absolute.
    std::filesystem::path tir_p(p.tir_file_path);
    if (tir_p.is_relative()) {
        std::filesystem::path base_dir = std::filesystem::path(yaml_path).parent_path();
        std::filesystem::path candidate = base_dir / tir_p;
        if (std::filesystem::exists(candidate)) {
            p.resolved_tir_path = candidate.string();
        } else {
            p.resolved_tir_path = candidate.empty() ? tir_p.string() : candidate.string();
        }
    } else {
        p.resolved_tir_path = tir_p.string();
    }

    *out = std::move(p);
    return true;
}

// ---------------------------------------------------------------------------
// CalibratedFourWheelModel
// ---------------------------------------------------------------------------

CalibratedFourWheelModel::CalibratedFourWheelModel(EntityId vehicle_id,
                                                   const VehicleCalibrationProfile& profile,
                                                   const PacejkaTirParams& tir_params,
                                                   const Transform3f& initial_pose,
                                                   float initial_speed_mps)
    : profile_(profile),
      tir_(tir_params),
      steer_actuator_(profile.steering_actuator),
      throttle_actuator_(profile.throttle_actuator),
      brake_actuator_(profile.brake_actuator) {
    state_.vehicle_id = vehicle_id;
    if (tir_.unloaded_radius_m > 0.1f) {
        profile_.wheel_radius_m = tir_.unloaded_radius_m;
    }

    ActuatorConfig sc = steer_actuator_.Config();
    sc.min_value = std::max(sc.min_value, -profile_.max_steering_wheel_rad);
    sc.max_value = std::min(sc.max_value, profile_.max_steering_wheel_rad);
    steer_actuator_.Configure(sc);

    InitializeEquilibrium(initial_pose, initial_speed_mps);
}

std::unique_ptr<CalibratedFourWheelModel> CalibratedFourWheelModel::CreateFromYaml(
    EntityId vehicle_id,
    const std::string& yaml_path,
    const Transform3f& initial_pose,
    float initial_speed_mps,
    std::string* err_out) {
    VehicleCalibrationProfile prof;
    if (!VehicleCalibrationProfile::LoadFromYaml(yaml_path, &prof, err_out)) {
        return nullptr;
    }
    if (prof.resolved_tir_path.empty() || !std::filesystem::exists(prof.resolved_tir_path)) {
        if (err_out) {
            *err_out = "Missing referenced .tir tire file: '" +
                       (prof.resolved_tir_path.empty() ? prof.tir_file_path : prof.resolved_tir_path) + "'";
        }
        return nullptr;
    }
    PacejkaTirParams tir;
    if (!TirTireParser::ParseFile(prof.resolved_tir_path, &tir, err_out)) {
        return nullptr;
    }
    return std::make_unique<CalibratedFourWheelModel>(
        vehicle_id, prof, tir, initial_pose, initial_speed_mps);
}

void CalibratedFourWheelModel::InitializeEquilibrium(const Transform3f& initial_pose,
                                                     float initial_speed_mps) {
    x_m_ = static_cast<double>(initial_pose.translation.x);
    y_m_ = static_cast<double>(initial_pose.translation.y);
    z_m_ = static_cast<double>(initial_pose.translation.z);
    base_z_m_ = z_m_;
    z_heave_m_ = 0.0;

    ExtractEulerZYX(initial_pose.rotation, roll_rad_, pitch_rad_, yaw_rad_);
    const Rotation3d rot_init = Rotation3d::FromEulerZYX(roll_rad_, pitch_rad_, yaw_rad_);

    vx_mps_ = static_cast<double>(initial_speed_mps);
    vy_mps_ = 0.0;
    vz_mps_ = 0.0;
    p_radps_ = 0.0;
    q_radps_ = 0.0;
    r_radps_ = 0.0;
    prev_fx_total_n_ = 0.0;
    prev_fy_front_n_ = 0.0;
    prev_fy_rear_n_ = 0.0;

    const double L = std::max(0.5, static_cast<double>(profile_.WheelbaseM()));
    const double a = static_cast<double>(profile_.cg_to_front_axle_m);
    const double b = static_cast<double>(profile_.cg_to_rear_axle_m);
    const double tf_half = 0.5 * static_cast<double>(profile_.track_front_m);
    const double tr_half = 0.5 * static_cast<double>(profile_.track_rear_m);
    const double m_s = static_cast<double>(profile_.sprung_mass_kg);

    // Static per-corner vertical loads (sprung share + unsprung corner weight).
    const float fz_front =
        static_cast<float>((0.5 * m_s * (b / L) + profile_.unsprung_mass_front_kg) * kGravity);
    const float fz_rear =
        static_cast<float>((0.5 * m_s * (a / L) + profile_.unsprung_mass_rear_kg) * kGravity);
    static_corner_load_n_ = {fz_front, fz_front, fz_rear, fz_rear};
    wheel_fz_n_ = static_corner_load_n_;

    const std::array<double, 4> wx = {a, a, -b, -b};
    const std::array<double, 4> wy = {tf_half, -tf_half, tr_half, -tr_half};
    const Vec3d v_world_init = rot_init.BodyToWorld(vx_mps_, vy_mps_, vz_mps_);

    for (int i = 0; i < 4; ++i) {
        double r_eff = std::max(
            0.1, static_cast<double>(ComputeEffectiveRollingRadiusM(tir_, static_corner_load_n_[i])));
        omega_radps_[i] = vx_mps_ / r_eff;
        const Vec3d corner_off = rot_init.BodyToWorld(wx[i], wy[i], 0.0);
        z_unsprung_m_[i] = z_m_ + corner_off.z;
        vz_unsprung_mps_[i] = v_world_init.z;
    }
    susp_travel_m_ = {0.0f, 0.0f, 0.0f, 0.0f};
    abs_pressure_scale_ = {1.0f, 1.0f, 1.0f, 1.0f};
    wheel_grounded_ = {true, true, true, true};

    state_.pose_enu = initial_pose;
    state_.velocity_enu = {
        static_cast<float>(v_world_init.x),
        static_cast<float>(v_world_init.y),
        static_cast<float>(v_world_init.z),
    };
    state_.body_velocity_mps = {static_cast<float>(vx_mps_), 0.0f, 0.0f};
    state_.speed_mps = static_cast<float>(std::abs(vx_mps_));
    state_.is_stationary = state_.speed_mps < 1e-3f;
    state_.actual_gear = GearRequest::kDrive;

    state_.wheels.resize(4);
    for (int i = 0; i < 4; ++i) {
        state_.wheels[i].axle_index = (i < 2) ? 0 : 1;
        state_.wheels[i].side = (i % 2 == 0) ? WheelSide::kLeft : WheelSide::kRight;
        state_.wheels[i].linear_speed_mps = static_cast<float>(vx_mps_);
        state_.wheels[i].angular_vel_radps = static_cast<float>(omega_radps_[i]);
        state_.wheels[i].tire_load_n = static_corner_load_n_[i];
        state_.wheels[i].slip_ratio = 0.0f;
        state_.wheels[i].suspension_travel_m = 0.0f;
        state_.wheels[i].grounded = true;
    }
}

void CalibratedFourWheelModel::SetGroundQueryCallback(GroundContactQueryFn cb) {
    ground_query_cb_ = std::move(cb);
}

void CalibratedFourWheelModel::CommitSolvedState(const Transform3f& pose,
                                                 const Vec3f& vel,
                                                 const Vec3f& ang_vel) {
    x_m_ = static_cast<double>(pose.translation.x);
    y_m_ = static_cast<double>(pose.translation.y);
    z_m_ = static_cast<double>(pose.translation.z);
    base_z_m_ = z_m_ - z_heave_m_;

    const Quatf q = pose.rotation.Normalized();
    ExtractEulerZYX(q, roll_rad_, pitch_rad_, yaw_rad_);
    const Rotation3d rot = Rotation3d::FromEulerZYX(roll_rad_, pitch_rad_, yaw_rad_);

    // Transform world-frame linear velocity and angular velocity into vehicle body frame (full 3D).
    const Vec3d v_body = rot.WorldToBody(vel.x, vel.y, vel.z);
    vx_mps_ = v_body.x;
    vy_mps_ = v_body.y;
    vz_mps_ = v_body.z;

    const Vec3d w_body = rot.WorldToBody(ang_vel.x, ang_vel.y, ang_vel.z);
    p_radps_ = w_body.x;
    q_radps_ = w_body.y;
    r_radps_ = w_body.z;

    // Re-anchor wheel unsprung world Z to match committed chassis pose + current suspension travel
    // so collision corrections do not induce artificial spring compression spikes.
    const double a = static_cast<double>(profile_.cg_to_front_axle_m);
    const double b = static_cast<double>(profile_.cg_to_rear_axle_m);
    const double tf_half = 0.5 * static_cast<double>(profile_.track_front_m);
    const double tr_half = 0.5 * static_cast<double>(profile_.track_rear_m);
    const std::array<double, 4> wx = {a, a, -b, -b};
    const std::array<double, 4> wy = {tf_half, -tf_half, tr_half, -tr_half};
    for (int i = 0; i < 4; ++i) {
        const Vec3d corner_off = rot.BodyToWorld(wx[i], wy[i], 0.0);
        z_unsprung_m_[i] = z_m_ + corner_off.z + static_cast<double>(susp_travel_m_[i]);
        const double vz_corner =
            static_cast<double>(vel.z) +
            (static_cast<double>(ang_vel.x) * corner_off.y -
             static_cast<double>(ang_vel.y) * corner_off.x);
        vz_unsprung_mps_[i] = vz_corner;
    }

    state_.pose_enu = pose;
    state_.pose_enu.rotation = q;
    state_.velocity_enu = vel;
    state_.body_velocity_mps = {
        static_cast<float>(vx_mps_), static_cast<float>(vy_mps_), static_cast<float>(vz_mps_)
    };
    state_.angular_velocity_radps = ang_vel;
    state_.speed_mps = static_cast<float>(
        std::sqrt(vx_mps_ * vx_mps_ + vy_mps_ * vy_mps_ + vz_mps_ * vz_mps_));
    state_.is_stationary = state_.speed_mps < 1e-2f;
}

ChassisCapabilityManifest CalibratedFourWheelModel::BuildChassisCapabilities(double rate_hz) const {
    return ChassisCapabilityManifest::ForCalibratedFourWheel(state_.vehicle_id, rate_hz);
}

void CalibratedFourWheelModel::SetRoadFrictionScale(float mu_scale) {
    road_mu_scale_ = std::clamp(mu_scale, 0.05f, 1.5f);
}

void CalibratedFourWheelModel::SetSurfaceState(const DynamicSurfaceState& surface) {
    if (surface.icing) {
        road_mu_scale_ = 0.25f;
    } else if (surface.snow_accumulation_mm > 2.0f) {
        road_mu_scale_ = 0.35f;
    } else {
        float w = std::clamp(surface.wetness, 0.0f, 1.0f);
        float water_pen = std::clamp(surface.water_film_thickness_mm * 0.05f, 0.0f, 0.25f);
        road_mu_scale_ = std::clamp(0.95f - 0.40f * w - water_pen, 0.25f, 1.0f);
    }
}

void CalibratedFourWheelModel::SetSubstepHz(double hz) {
    substep_hz_ = std::clamp(hz, 100.0, 2000.0);
}

void CalibratedFourWheelModel::SetWheelFault(size_t wheel_index, bool fault) {
    if (wheel_index < state_.wheels.size()) {
        state_.wheels[wheel_index].fault = fault;
    }
}

void CalibratedFourWheelModel::IntegrateSubstep(double dt,
                                                float steer_wheel_rad,
                                                float throttle_eff,
                                                float brake_eff,
                                                bool braking_requested) {
    const double m_s = static_cast<double>(profile_.sprung_mass_kg);
    const double m_total = static_cast<double>(profile_.TotalMassKg());
    const double a = static_cast<double>(profile_.cg_to_front_axle_m);
    const double b = static_cast<double>(profile_.cg_to_rear_axle_m);
    const double L = std::max(0.5, a + b);
    const double tf_half = 0.5 * static_cast<double>(profile_.track_front_m);
    const double tr_half = 0.5 * static_cast<double>(profile_.track_rear_m);
    const double h_cg = static_cast<double>(profile_.cg_height_m);
    const double I_w = std::max(0.1, static_cast<double>(profile_.wheel_inertia_kgm2));
    const double Ixx = std::max(50.0, static_cast<double>(profile_.ixx_kgm2));
    const double Iyy = std::max(100.0, static_cast<double>(profile_.iyy_kgm2));
    const double Izz = std::max(100.0, static_cast<double>(profile_.izz_kgm2));

    // Wheel mount coordinates in body frame (+x fwd, +y left): 0=FL, 1=FR, 2=RL, 3=RR.
    const std::array<double, 4> wx = {a, a, -b, -b};
    const std::array<double, 4> wy = {tf_half, -tf_half, tr_half, -tr_half};
    const std::array<double, 4> k_spring = {
        profile_.front_spring_stiffness_npm, profile_.front_spring_stiffness_npm,
        profile_.rear_spring_stiffness_npm, profile_.rear_spring_stiffness_npm
    };
    const std::array<double, 4> c_damper = {
        profile_.front_damper_nspm, profile_.front_damper_nspm,
        profile_.rear_damper_nspm, profile_.rear_damper_nspm
    };
    const std::array<double, 4> m_unsprung = {
        profile_.unsprung_mass_front_kg, profile_.unsprung_mass_front_kg,
        profile_.unsprung_mass_rear_kg, profile_.unsprung_mass_rear_kg
    };

    // 1. Ackermann steering LUT (FL / FR road wheel angles).
    float delta_fl = profile_.steering_wheel_to_left_wheel_rad.IsValid()
                         ? profile_.steering_wheel_to_left_wheel_rad.Evaluate(steer_wheel_rad)
                         : (steer_wheel_rad / profile_.steering_ratio);
    float delta_fr = profile_.steering_wheel_to_right_wheel_rad.IsValid()
                         ? profile_.steering_wheel_to_right_wheel_rad.Evaluate(steer_wheel_rad)
                         : (steer_wheel_rad / profile_.steering_ratio);
    wheel_steer_rad_ = {delta_fl, delta_fr, 0.0f, 0.0f};
    const float delta_avg = 0.5f * (delta_fl + delta_fr);

    // 1b. Query 3D ground height, surface normal, and surface friction per wheel using full 3D pose.
    const Rotation3d rot_now = Rotation3d::FromEulerZYX(roll_rad_, pitch_rad_, yaw_rad_);
    const Vec3d v_world_now = rot_now.BodyToWorld(vx_mps_, vy_mps_, vz_mps_);
    const Vec3d w_world_now = rot_now.BodyToWorld(p_radps_, q_radps_, r_radps_);

    std::array<Vec3d, 4> corner_off_world{};
    std::array<double, 4> z_ground_world{base_z_m_, base_z_m_, base_z_m_, base_z_m_};
    std::array<Vec3f, 4> wheel_ground_normal{
        Vec3f{0.0f, 0.0f, 1.0f}, Vec3f{0.0f, 0.0f, 1.0f},
        Vec3f{0.0f, 0.0f, 1.0f}, Vec3f{0.0f, 0.0f, 1.0f},
    };
    std::array<float, 4> wheel_mu{road_mu_scale_, road_mu_scale_, road_mu_scale_, road_mu_scale_};
    std::array<bool, 4> wheel_has_ground{true, true, true, true};
    Vec3f avg_ground_normal{0.0f, 0.0f, 0.0f};
    double ground_z_sum = 0.0;
    int grounded_normal_count = 0;

    for (int i = 0; i < 4; ++i) {
        corner_off_world[i] = rot_now.BodyToWorld(wx[i], wy[i], 0.0);
        if (ground_query_cb_) {
            const float w_world_x = static_cast<float>(x_m_ + corner_off_world[i].x);
            const float w_world_y = static_cast<float>(y_m_ + corner_off_world[i].y);
            const float w_world_z = static_cast<float>(z_m_ + corner_off_world[i].z);
            WheelGroundContact gc = ground_query_cb_({w_world_x, w_world_y, w_world_z});
            wheel_has_ground[i] = gc.hit;
            if (gc.hit) {
                z_ground_world[i] = static_cast<double>(gc.height_m);
                ground_z_sum += z_ground_world[i];
                if (gc.friction_scale >= 0.0f) {
                    wheel_mu[i] = std::clamp(gc.friction_scale, 0.05f, 2.0f);
                }
                Vec3f n = gc.normal_enu.Normalized();
                if (n.LengthSq() > 0.25f) {
                    wheel_ground_normal[i] = n;
                    avg_ground_normal = avg_ground_normal + n;
                    ++grounded_normal_count;
                }
            }
        }
    }
    if (grounded_normal_count > 0) {
        avg_ground_normal = avg_ground_normal.Normalized();
        base_z_m_ = ground_z_sum / static_cast<double>(grounded_normal_count);
    } else {
        avg_ground_normal = {0.0f, 0.0f, 1.0f};
    }

    // 2. Suspension & 4-wheel unsprung vertical DOFs -> exact dynamic Fz[i].
    // Positive compression s_i means wheel moves UP relative to sprung body corner.
    std::array<double, 4> z_corner_world{};
    std::array<double, 4> s_raw{};
    std::array<double, 4> s_comp{};
    std::array<double, 4> s_dot{};
    for (int i = 0; i < 4; ++i) {
        z_corner_world[i] = z_m_ + corner_off_world[i].z;
        const double vz_corner =
            v_world_now.z +
            (w_world_now.x * corner_off_world[i].y - w_world_now.y * corner_off_world[i].x);
        s_raw[i] = z_unsprung_m_[i] - z_corner_world[i];
        s_comp[i] = std::clamp(s_raw[i],
                               -static_cast<double>(profile_.max_suspension_droop_m),
                               static_cast<double>(profile_.max_suspension_compression_m));
        s_dot[i] = vz_unsprung_mps_[i] - vz_corner;
        susp_travel_m_[i] = static_cast<float>(s_comp[i]);
    }

    // Anti-roll bar (ARB) forces between left/right corners on front and rear axles.
    const double f_arb_front =
        static_cast<double>(profile_.front_arb_stiffness_npm) * (s_comp[0] - s_comp[1]);
    const double f_arb_rear =
        static_cast<double>(profile_.rear_arb_stiffness_npm) * (s_comp[2] - s_comp[3]);
    const std::array<double, 4> f_arb = {f_arb_front, -f_arb_front, f_arb_rear, -f_arb_rear};

    // Suspension force acting UPWARD on sprung body (delta around static equilibrium).
    std::array<double, 4> f_susp_delta{};
    // Aerodynamic downforce acts ONLY on sprung body heave (-f_aero_down) to avoid double counting!
    const double speed_sq = vx_mps_ * vx_mps_ + vy_mps_ * vy_mps_;
    const double f_aero_down =
        0.5 * profile_.air_density_kgm3 * profile_.frontal_area_m2 *
        profile_.downforce_coeff_cl * speed_sq;

    // Instantaneous geometric roll-center & pitch-center load transfer (through suspension links):
    //   Turning left (+Fy) loads outside right wheels (FR/RR) and unloads inside left (FL/RL).
    //   Accelerating (+Fx) loads rear wheels (RL/RR) and unloads front (FL/FR); braking reverses.
    const double dfz_roll_front =
        (static_cast<double>(profile_.roll_center_height_front_m) * prev_fy_front_n_) /
        std::max(0.5, static_cast<double>(profile_.track_front_m));
    const double dfz_roll_rear =
        (static_cast<double>(profile_.roll_center_height_rear_m) * prev_fy_rear_n_) /
        std::max(0.5, static_cast<double>(profile_.track_rear_m));
    const double dfz_pitch =
        (0.5 * static_cast<double>(profile_.pitch_center_height_m) * prev_fx_total_n_) / L;
    const std::array<double, 4> dfz_geom = {
        -dfz_roll_front - dfz_pitch,
        +dfz_roll_front - dfz_pitch,
        -dfz_roll_rear + dfz_pitch,
        +dfz_roll_rear + dfz_pitch,
    };

    const double k_tire = std::max(50000.0, static_cast<double>(tir_.vertical_stiffness_npm));
    const double c_tire = std::max(100.0, static_cast<double>(tir_.vertical_damping_nspm));

    for (int i = 0; i < 4; ++i) {
        // Bump-stop progressive stiffness near/beyond travel limits (uses unclamped s_raw).
        double f_bump = 0.0;
        if (s_raw[i] > 0.85 * profile_.max_suspension_compression_m) {
            f_bump = 5.0 * k_spring[i] * (s_raw[i] - 0.85 * profile_.max_suspension_compression_m);
        } else if (s_raw[i] < -0.85 * profile_.max_suspension_droop_m) {
            f_bump = 5.0 * k_spring[i] * (s_raw[i] + 0.85 * profile_.max_suspension_droop_m);
        }
        f_susp_delta[i] = k_spring[i] * s_comp[i] + c_damper[i] * s_dot[i] + f_arb[i] + f_bump;

        // Slope-aware tire contact load Fz_i: damp vertical velocity relative to the local
        // ground surface plane so climbing smooth hills/ramps does not induce spurious tire drag.
        const double tire_deflection_m = z_ground_world[i] - z_unsprung_m_[i];
        const double vwx_world =
            v_world_now.x + (w_world_now.y * corner_off_world[i].z - w_world_now.z * corner_off_world[i].y);
        const double vwy_world =
            v_world_now.y + (w_world_now.z * corner_off_world[i].x - w_world_now.x * corner_off_world[i].z);
        const double nz_safe = std::max(0.25, static_cast<double>(wheel_ground_normal[i].z));
        const double vz_ground_surface =
            -(static_cast<double>(wheel_ground_normal[i].x) * vwx_world +
              static_cast<double>(wheel_ground_normal[i].y) * vwy_world) / nz_safe;
        const double vz_tire_rel = vz_unsprung_mps_[i] - vz_ground_surface;

        double fz_raw = static_cast<double>(static_corner_load_n_[i]) + dfz_geom[i] +
                        k_tire * tire_deflection_m - c_tire * vz_tire_rel;
        if (wheel_has_ground[i] && fz_raw > 1.0) {
            wheel_grounded_[i] = true;
            wheel_fz_n_[i] = static_cast<float>(std::min(fz_raw, 30000.0));
        } else {
            wheel_grounded_[i] = false;
            wheel_fz_n_[i] = 0.0f;
        }

        // Integrate unsprung mass vertical DOF in absolute world Z, bounded only by physical
        // suspension travel relative to the sprung body corner (no +-0.5m world-altitude clip!).
        const double dfz_geom_eff = wheel_grounded_[i] ? dfz_geom[i] : 0.0;
        double f_net_u = (static_cast<double>(wheel_fz_n_[i]) -
                          static_cast<double>(static_corner_load_n_[i]) - dfz_geom_eff) -
                         f_susp_delta[i];
        double az_u = f_net_u / std::max(5.0, m_unsprung[i]);
        vz_unsprung_mps_[i] = ClampFiniteD(vz_unsprung_mps_[i] + az_u * dt, -50.0, 50.0);
        const double z_u_min = z_corner_world[i] - static_cast<double>(profile_.max_suspension_droop_m) - 0.25;
        const double z_u_max = z_corner_world[i] + static_cast<double>(profile_.max_suspension_compression_m) + 0.25;
        z_unsprung_m_[i] = ClampFiniteD(z_unsprung_m_[i] + vz_unsprung_mps_[i] * dt, z_u_min, z_u_max);
    }

    // 3. Compute drivetrain motor torque from 2D LUT (throttle x motor RPM) + TCS.
    double avg_driven_omega = 0.0;
    if (profile_.drivetrain == DrivetrainType::kFwd) {
        avg_driven_omega = 0.5 * (omega_radps_[0] + omega_radps_[1]);
    } else if (profile_.drivetrain == DrivetrainType::kRwd) {
        avg_driven_omega = 0.5 * (omega_radps_[2] + omega_radps_[3]);
    } else {
        avg_driven_omega = 0.25 * (omega_radps_[0] + omega_radps_[1] + omega_radps_[2] + omega_radps_[3]);
    }
    float motor_rpm = static_cast<float>(
        std::clamp(std::abs(avg_driven_omega) * profile_.final_drive_ratio * 60.0 / (2.0 * kPiD),
                   0.0, static_cast<double>(profile_.max_motor_rpm)));

    float motor_torque_nm = 0.0f;
    if (state_.actual_gear == GearRequest::kDrive || state_.actual_gear == GearRequest::kReverse) {
        if (!state_.parking_brake_engaged && throttle_eff > 0.0f) {
            motor_torque_nm = profile_.throttle_rpm_to_motor_torque_nm.IsValid()
                                  ? profile_.throttle_rpm_to_motor_torque_nm.Evaluate(throttle_eff, motor_rpm)
                                  : (throttle_eff * 400.0f);
        }
    }
    // Speed limiter taper near max speed
    if (state_.actual_gear == GearRequest::kDrive && vx_mps_ > profile_.max_speed_mps) {
        motor_torque_nm = 0.0f;
    } else if (state_.actual_gear == GearRequest::kReverse &&
               vx_mps_ < -profile_.max_reverse_speed_mps) {
        motor_torque_nm = 0.0f;
    }

    const float total_wheel_drive_nm =
        motor_torque_nm * profile_.final_drive_ratio * profile_.drivetrain_efficiency *
        (state_.actual_gear == GearRequest::kReverse ? -1.0f : 1.0f);

    std::array<float, 4> t_drive = {0.0f, 0.0f, 0.0f, 0.0f};
    if (profile_.drivetrain == DrivetrainType::kFwd) {
        t_drive[0] = t_drive[1] = 0.5f * total_wheel_drive_nm;
    } else if (profile_.drivetrain == DrivetrainType::kRwd) {
        t_drive[2] = t_drive[3] = 0.5f * total_wheel_drive_nm;
    } else {
        float f_split = std::clamp(profile_.awd_front_torque_split, 0.0f, 1.0f);
        t_drive[0] = t_drive[1] = 0.5f * f_split * total_wheel_drive_nm;
        t_drive[2] = t_drive[3] = 0.5f * (1.0f - f_split) * total_wheel_drive_nm;
    }

    // 4. Base hydraulic brake torque from 1D F/R LUTs + parking brake.
    float base_front_brake =
        profile_.brake_pedal_to_front_torque_nm.IsValid()
            ? profile_.brake_pedal_to_front_torque_nm.Evaluate(brake_eff)
            : (brake_eff * 2800.0f);
    float base_rear_brake =
        profile_.brake_pedal_to_rear_torque_nm.IsValid()
            ? profile_.brake_pedal_to_rear_torque_nm.Evaluate(brake_eff)
            : (brake_eff * 1500.0f);
    if (state_.parking_brake_engaged || state_.actual_gear == GearRequest::kPark) {
        base_rear_brake = std::max(base_rear_brake, profile_.parking_brake_torque_nm);
        if (state_.actual_gear == GearRequest::kPark) {
            base_front_brake = std::max(base_front_brake, 0.5f * profile_.parking_brake_torque_nm);
        }
    }
    std::array<float, 4> t_brake = {
        base_front_brake, base_front_brake, base_rear_brake, base_rear_brake
    };

    // 5. ESC (Electronic Stability Control): yaw-rate error deadband + differential braking.
    const double v_speed = std::hypot(vx_mps_, vy_mps_);
    const float avg_mu = 0.25f * (wheel_mu[0] + wheel_mu[1] + wheel_mu[2] + wheel_mu[3]);
    if (profile_.esc_enabled && v_speed > profile_.esc_min_speed_mps) {
        // Understeer-compensated target yaw rate clamped to available road friction.
        constexpr double kNominalUndersteerGrad = 0.0018;  // rad / (m/s^2)
        double r_ref = (vx_mps_ / (L * (1.0 + kNominalUndersteerGrad * vx_mps_ * vx_mps_))) *
                       static_cast<double>(delta_avg);
        double r_limit = 0.85 * static_cast<double>(avg_mu) * kGravity /
                         std::max(1.0, std::abs(vx_mps_));
        r_ref = std::clamp(r_ref, -r_limit, r_limit);
        double e_r = r_radps_ - r_ref;
        if (std::abs(e_r) > profile_.esc_yaw_rate_deadband_radps) {
            step_esc_active_ = true;
            float t_esc = static_cast<float>(std::clamp(
                static_cast<double>(profile_.esc_yaw_gain_nm_per_radps) *
                    (std::abs(e_r) - profile_.esc_yaw_rate_deadband_radps),
                0.0, static_cast<double>(profile_.esc_max_brake_torque_nm)));
            if (e_r > 0.0) {
                // Vehicle yawing too fast left (+z): brake front-right wheel (index 1) for -z torque.
                t_brake[1] += t_esc;
            } else {
                // Vehicle yawing too fast right (-z): brake front-left wheel (index 0) for +z torque.
                t_brake[0] += t_esc;
            }
        }
    }

    // 6. Per-wheel kinematics, slip ratio/angle, ABS/TCS modulation, Pacejka forces,
    //    and unconditionally-stable semi-implicit wheel-spin update.
    double fx_body_sum = 0.0;
    double fy_body_sum = 0.0;
    double fy_front_sum = 0.0;
    double fy_rear_sum = 0.0;
    double mz_yaw_sum = 0.0;
    double total_drive_applied = 0.0;
    double total_brake_applied = 0.0;

    const float camber_rad = static_cast<float>(roll_rad_);

    for (int i = 0; i < 4; ++i) {
        const double R_eff = std::max(
            0.1, static_cast<double>(ComputeEffectiveRollingRadiusM(tir_, wheel_fz_n_[i])));

        // Wheel hub velocity in body frame
        const double v_bx = vx_mps_ - r_radps_ * wy[i];
        const double v_by = vy_mps_ + r_radps_ * wx[i];

        // Rotate into wheel frame by steer angle delta_i
        const double cd = std::cos(static_cast<double>(wheel_steer_rad_[i]));
        const double sd = std::sin(static_cast<double>(wheel_steer_rad_[i]));
        const double v_wx = v_bx * cd + v_by * sd;
        const double v_wy = -v_bx * sd + v_by * cd;

        // Regularized slip ratio and slip angle
        const double v_slip_ref = std::max(std::abs(v_wx), 0.75);
        const double kappa_raw = (omega_radps_[i] * R_eff - v_wx) / v_slip_ref;
        const float kappa = ClampFinite(static_cast<float>(kappa_raw), -1.0f, 1.0f);

        // Smooth low-speed taper on slip angle to prevent static numerical jitter
        const double low_speed_blend = std::clamp(v_speed / 0.8, 0.0, 1.0);
        const float alpha = ClampFinite(
            static_cast<float>(low_speed_blend * std::atan2(v_wy, std::max(std::abs(v_wx), 0.5))),
            -1.45f, 1.45f);

        slip_ratio_[i] = kappa;
        slip_angle_rad_[i] = alpha;

        // TCS: cut excessive positive drive slip on driven wheels
        if (profile_.tcs_enabled && t_drive[i] > 1.0f && kappa > profile_.tcs_slip_threshold) {
            float tcs_scale = std::clamp(
                1.0f - 4.0f * (kappa - profile_.tcs_slip_threshold), 0.15f, 1.0f);
            t_drive[i] *= tcs_scale;
            step_tcs_active_ = true;
        }

        // ABS: modulate wheel brake torque when braking slip exceeds threshold
        if (profile_.abs_enabled && braking_requested && t_brake[i] > 10.0f &&
            v_speed > profile_.abs_min_speed_mps) {
            if (kappa < profile_.abs_slip_threshold) {
                // Dump hydraulic pressure rapidly to let wheel recover angular speed
                abs_pressure_scale_[i] = std::max(
                    profile_.abs_min_pressure_scale,
                    abs_pressure_scale_[i] - static_cast<float>(18.0 * dt));
                step_abs_active_ = true;
            } else if (kappa > profile_.abs_slip_release) {
                // Reapply pressure smoothly
                abs_pressure_scale_[i] = std::min(
                    1.0f, abs_pressure_scale_[i] + static_cast<float>(8.0 * dt));
                if (abs_pressure_scale_[i] < 0.95f) {
                    step_abs_active_ = true;
                }
            } else if (abs_pressure_scale_[i] < 0.95f) {
                step_abs_active_ = true;
            }
            t_brake[i] *= abs_pressure_scale_[i];
        } else {
            abs_pressure_scale_[i] = 1.0f;
        }

        wheel_brake_torque_nm_[i] = t_brake[i];
        total_drive_applied += std::abs(t_drive[i]);
        total_brake_applied += t_brake[i];

        // Evaluate Pacejka MF-Tyre combined-slip force (with camber & surface friction)
        PacejkaForceResult tire = EvaluatePacejkaCombined(
            tir_, wheel_fz_n_[i], kappa, alpha, wheel_mu[i],
            static_cast<float>(v_wx), camber_rad);
        wheel_aligning_mz_nm_[i] = tire.mz_nm;

        // Semi-implicit linearized wheel-spin update (unconditionally stable at low speed!):
        //   Linearize Fx(omega_new) ~= Fx(omega) + (dFx/domega) * (omega_new - omega)
        //   (I_w + dt * (R_eff * dFx/domega + c_visc)) * omega_new
        //       = I_w * omega + dt * (T_drive - R_eff * Fx + R_eff * (dFx/domega) * omega)
        //         - sgn(omega_new) * dt * T_brake
        double dFx_dk = 0.0;
        if (wheel_fz_n_[i] > 1.0f) {
            constexpr float kDk = 0.005f;
            const float k_hi = std::min(1.0f, kappa + kDk);
            const float k_lo = std::max(-1.0f, kappa - kDk);
            if (k_hi > k_lo + 1e-5f) {
                const auto tp_hi = EvaluatePacejkaCombined(
                    tir_, wheel_fz_n_[i], k_hi, alpha, wheel_mu[i],
                    static_cast<float>(v_wx), camber_rad);
                const auto tp_lo = EvaluatePacejkaCombined(
                    tir_, wheel_fz_n_[i], k_lo, alpha, wheel_mu[i],
                    static_cast<float>(v_wx), camber_rad);
                dFx_dk = std::max(
                    0.0, static_cast<double>(tp_hi.fx_n - tp_lo.fx_n) / static_cast<double>(k_hi - k_lo));
            }
        }
        const double dFx_domega = dFx_dk * (R_eff / v_slip_ref);
        const double k_damp = R_eff * dFx_domega;
        constexpr double c_visc = 0.15;
        const double denom = I_w + dt * (k_damp + c_visc);
        const double rhs =
            I_w * omega_radps_[i] +
            dt * (static_cast<double>(t_drive[i]) - static_cast<double>(tire.fx_n) * R_eff +
                  k_damp * omega_radps_[i]);

        // Exact Coulomb static/dynamic brake clamping (never accelerates wheel backward)
        const double max_brake_imp = static_cast<double>(t_brake[i]) * dt;
        double omega_next = 0.0;
        if (std::abs(rhs) <= max_brake_imp) {
            omega_next = 0.0;
        } else {
            omega_next = (rhs - (rhs > 0.0 ? max_brake_imp : -max_brake_imp)) / denom;
        }
        omega_next = ClampFiniteD(omega_next, -250.0, 250.0);

        // Implicit-consistent longitudinal tire force (eliminates low-speed chassis chatter)
        const double fx_max_cap = std::max(
            static_cast<double>(std::abs(tire.fx_n)),
            static_cast<double>(tire.effective_mu_x * wheel_fz_n_[i]));
        const double fx_tire_eff = std::clamp(
            static_cast<double>(tire.fx_n) + dFx_domega * (omega_next - omega_radps_[i]),
            -fx_max_cap, fx_max_cap);

        omega_radps_[i] = omega_next;
        wheel_cum_angle_rad_[i] += omega_radps_[i] * dt;

        // Rolling resistance opposes wheel hub motion
        double f_rr = 0.0;
        if (std::abs(v_wx) > 0.05) {
            f_rr = (v_wx > 0.0 ? -1.0 : 1.0) * static_cast<double>(tire.rolling_resistance_n);
        }

        // Transform wheel forces back into vehicle body frame
        const double fx_w = fx_tire_eff + f_rr;
        const double fy_w = static_cast<double>(tire.fy_n);
        const double fx_b = fx_w * cd - fy_w * sd;
        const double fy_b = fx_w * sd + fy_w * cd;

        fx_body_sum += fx_b;
        fy_body_sum += fy_b;
        if (i < 2) {
            fy_front_sum += fy_b;
        } else {
            fy_rear_sum += fy_b;
        }
        mz_yaw_sum += wx[i] * fy_b - wy[i] * fx_b + static_cast<double>(tire.mz_nm);
    }

    prev_fx_total_n_ = fx_body_sum;
    prev_fy_front_n_ = fy_front_sum;
    prev_fy_rear_n_ = fy_rear_sum;

    last_drive_torque_nm_ = static_cast<float>(total_drive_applied);
    last_brake_torque_nm_ = static_cast<float>(total_brake_applied);

    // 7. Aerodynamic drag opposing body velocity + terrain slope gravity projection
    const double f_aero_drag =
        0.5 * profile_.air_density_kgm3 * profile_.frontal_area_m2 *
        profile_.drag_coeff_cd * speed_sq;
    if (v_speed > 0.05) {
        fx_body_sum -= f_aero_drag * (vx_mps_ / v_speed);
        fy_body_sum -= f_aero_drag * (vy_mps_ / v_speed);
    }

    // Slope gravity force projected onto ground plane and transformed into full 3D body frame.
    const double gn_x = static_cast<double>(avg_ground_normal.x);
    const double gn_y = static_cast<double>(avg_ground_normal.y);
    const double gn_z = static_cast<double>(avg_ground_normal.z);
    const double g_tan_x_enu = kGravity * gn_z * gn_x;
    const double g_tan_y_enu = kGravity * gn_z * gn_y;
    const double g_tan_z_enu = -kGravity * (1.0 - gn_z * gn_z);
    const Vec3d g_tan_body = rot_now.WorldToBody(g_tan_x_enu, g_tan_y_enu, g_tan_z_enu);
    fx_body_sum += m_total * g_tan_body.x;
    fy_body_sum += m_total * g_tan_body.y;

    // 8. Integrate 6-DOF Sprung Body Equations
    // Heave, Roll (phi), Pitch (theta) coupled to dynamic longitudinal & lateral tire forces!
    double fz_susp_sum = 0.0;
    double mx_susp_sum = 0.0;
    double my_susp_sum = 0.0;
    for (int i = 0; i < 4; ++i) {
        fz_susp_sum += f_susp_delta[i];
        // r x F = (x_i, y_i, 0) x (0, 0, Fz_i) = (y_i * Fz_i, -x_i * Fz_i, 0)
        mx_susp_sum += wy[i] * f_susp_delta[i];
        my_susp_sum += -wx[i] * f_susp_delta[i];
    }

    // Moments from ground tire forces acting below CG:
    //   Roll lever arm = h_cg - h_roll_center:
    //     r x F = (0, 0, -h_roll_arm) x (0, Fy, 0) = (+h_roll_arm * Fy, 0, 0) -> positive roll (lean right) when turning left (+Fy)!
    //   Pitch lever arm = h_cg - h_pitch_center:
    //     r x F = (0, 0, -h_pitch_arm) x (Fx, 0, 0) = (0, -h_pitch_arm * Fx, 0) -> negative pitch (nose up / squat) when accelerating (+Fx), positive pitch (nose down / dive) when braking (-Fx)!
    const double h_rc_f = static_cast<double>(profile_.roll_center_height_front_m);
    const double h_rc_r = static_cast<double>(profile_.roll_center_height_rear_m);
    const double h_rc_avg = 0.5 * (h_rc_f + h_rc_r);
    const double h_roll_arm_f = std::max(0.1, h_cg - h_rc_f);
    const double h_roll_arm_r = std::max(0.1, h_cg - h_rc_r);
    const double h_roll_arm_avg = std::max(0.1, h_cg - h_rc_avg);
    const double h_pitch_arm = std::max(0.1, h_cg - static_cast<double>(profile_.pitch_center_height_m));

    const double mx_total = mx_susp_sum + h_roll_arm_f * prev_fy_front_n_ +
                            h_roll_arm_r * prev_fy_rear_n_ +
                            m_s * kGravity * h_roll_arm_avg * std::sin(roll_rad_);
    const double my_total = my_susp_sum - h_pitch_arm * prev_fx_total_n_ +
                            m_s * kGravity * h_pitch_arm * std::sin(pitch_rad_);

    // Full 3D body-frame Newton-Euler linear & angular equations with Coriolis terms.
    const double ax_lin = fx_body_sum / m_total;
    const double ay_lin = fy_body_sum / m_total;
    const double az_heave = (fz_susp_sum - f_aero_down) / m_s;
    ax_body_mps2_ = ax_lin;
    ay_body_mps2_ = ay_lin;
    az_body_mps2_ = az_heave;

    const double vx_dot = ax_lin + r_radps_ * vy_mps_ - q_radps_ * vz_mps_;
    const double vy_dot = ay_lin + p_radps_ * vz_mps_ - r_radps_ * vx_mps_;
    const double vz_dot = az_heave + q_radps_ * vx_mps_ - p_radps_ * vy_mps_;
    const double p_dot = mx_total / Ixx;
    const double q_dot = my_total / Iyy;
    const double r_dot = mz_yaw_sum / Izz;

    vx_mps_ = ClampFiniteD(vx_mps_ + vx_dot * dt, -200.0, 200.0);
    vy_mps_ = ClampFiniteD(vy_mps_ + vy_dot * dt, -100.0, 100.0);
    vz_mps_ = ClampFiniteD(vz_mps_ + vz_dot * dt, -50.0, 50.0);
    p_radps_ = ClampFiniteD(p_radps_ + p_dot * dt, -8.0, 8.0);
    q_radps_ = ClampFiniteD(q_radps_ + q_dot * dt, -8.0, 8.0);
    r_radps_ = ClampFiniteD(r_radps_ + r_dot * dt, -8.0, 8.0);

    // Clean full-stop hold when braking or in Park at near-zero velocity
    if ((braking_requested || state_.parking_brake_engaged ||
         state_.actual_gear == GearRequest::kPark) &&
        std::abs(vx_mps_) < 0.08 && std::abs(vy_mps_) < 0.08 && throttle_eff < 0.01f) {
        vx_mps_ = 0.0;
        vy_mps_ = 0.0;
        r_radps_ = 0.0;
        omega_radps_ = {0.0, 0.0, 0.0, 0.0};
    }

    // Exact ZYX Euler kinematic rates from body-frame (p, q, r), allowing steep ramps/banks up to +-45 deg.
    const double s_phi = std::sin(roll_rad_);
    const double c_phi = std::cos(roll_rad_);
    const double c_theta = std::max(0.25, std::cos(pitch_rad_));
    const double t_theta = std::sin(pitch_rad_) / c_theta;
    const double roll_dot = p_radps_ + (q_radps_ * s_phi + r_radps_ * c_phi) * t_theta;
    const double pitch_dot = q_radps_ * c_phi - r_radps_ * s_phi;
    const double yaw_dot = (q_radps_ * s_phi + r_radps_ * c_phi) / c_theta;

    const double roll_mid = ClampFiniteD(roll_rad_ + 0.5 * roll_dot * dt, -0.78, 0.78);
    const double pitch_mid = ClampFiniteD(pitch_rad_ + 0.5 * pitch_dot * dt, -0.78, 0.78);
    const double yaw_mid = yaw_rad_ + 0.5 * yaw_dot * dt;

    // Full 3D world ENU pose integration (supports arbitrary hills, ramps, overpasses).
    const Rotation3d rot_mid = Rotation3d::FromEulerZYX(roll_mid, pitch_mid, yaw_mid);
    const Vec3d v_enu = rot_mid.BodyToWorld(vx_mps_, vy_mps_, vz_mps_);

    x_m_ += v_enu.x * dt;
    y_m_ += v_enu.y * dt;
    z_m_ = ClampFiniteD(z_m_ + v_enu.z * dt, -1e5, 1e5);
    z_heave_m_ = z_m_ - base_z_m_;

    roll_rad_ = ClampFiniteD(roll_rad_ + roll_dot * dt, -0.78, 0.78);
    pitch_rad_ = ClampFiniteD(pitch_rad_ + pitch_dot * dt, -0.78, 0.78);
    yaw_rad_ += yaw_dot * dt;
    state_.odometer_m += std::sqrt(v_enu.x * v_enu.x + v_enu.y * v_enu.y + v_enu.z * v_enu.z) * dt;
}

MotionSegment CalibratedFourWheelModel::Step(RationalTime t_start,
                                             RationalTime t_end,
                                             const LatchedDomainValues& latched,
                                             VehicleControlManager* control_mgr) {
    const double dt = std::max(0.0, (t_end - t_start).ToSecondsDouble());
    const Transform3f pose_start = state_.pose_enu;
    const Vec3f vel_start = state_.velocity_enu;

    // 1. Gear shift interlock processing (independent of parking brake).
    if (latched.has_gear && latched.gear_audit_id != last_gear_audit_id_) {
        last_gear_audit_id_ = latched.gear_audit_id;
        GearRequest req = latched.gear;
        bool reject = false;
        std::string reject_msg;
        if (req == GearRequest::kPark && std::abs(vx_mps_) > profile_.gear_interlock_speed_mps) {
            reject = true;
            reject_msg = "Cannot shift into Park while moving";
        } else if (req == GearRequest::kReverse && vx_mps_ > profile_.gear_interlock_speed_mps) {
            reject = true;
            reject_msg = "Cannot shift into Reverse while moving forward";
        } else if (req == GearRequest::kDrive && vx_mps_ < -profile_.gear_interlock_speed_mps) {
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

    // 2. Parking brake
    if (latched.has_parking_brake) {
        state_.parking_brake_engaged = latched.parking_brake_engage;
    }

    // 3. Steering command latching -> steering wheel angle (rad) with optional rate limit override
    if (latched.has_lateral && latched.lateral_audit_id != last_lat_audit_id_) {
        last_lat_audit_id_ = latched.lateral_audit_id;
        float target_sw_rad = 0.0f;
        float sw_rate_limit = 0.0f;
        switch (latched.lateral_mode) {
            case LateralMode::kSteeringWheelAngleRad:
                target_sw_rad = latched.lateral_value;
                sw_rate_limit = latched.lateral_rate_limit;
                break;
            case LateralMode::kFrontWheelAngleRad:
                target_sw_rad = latched.lateral_value * profile_.steering_ratio;
                if (latched.lateral_rate_limit > 0.0f) {
                    sw_rate_limit = latched.lateral_rate_limit * profile_.steering_ratio;
                }
                break;
            case LateralMode::kCurvatureInvM:
                target_sw_rad =
                    std::atan(profile_.WheelbaseM() * latched.lateral_value) * profile_.steering_ratio;
                if (latched.lateral_rate_limit > 0.0f) {
                    sw_rate_limit =
                        latched.lateral_rate_limit * profile_.WheelbaseM() * profile_.steering_ratio;
                }
                break;
            case LateralMode::kNone:
                break;
        }
        steer_actuator_.SetCommand(target_sw_rad, latched.lateral_latch_time,
                                   latched.lateral_audit_id, sw_rate_limit);
        steer_shadow_.RecordSetCommand(steer_actuator_.Config(), target_sw_rad,
                                       latched.lateral_latch_time, latched.lateral_audit_id,
                                       sw_rate_limit);
    }

    // 4. Longitudinal command latching -> throttle [0,1] & brake [0,1]
    if (latched.link_loss_stop_active) {
        throttle_actuator_.SetCommand(0.0f, t_start, 0);
        throttle_shadow_.RecordSetCommand(throttle_actuator_.Config(), 0.0f, t_start, 0, 0.0f);
        brake_actuator_.SetCommand(0.75f, t_start, 0);
        brake_shadow_.RecordSetCommand(brake_actuator_.Config(), 0.75f, t_start, 0, 0.0f);
    } else if (latched.has_longitudinal && latched.longitudinal_audit_id != last_long_audit_id_) {
        last_long_audit_id_ = latched.longitudinal_audit_id;
        float cmd_throttle = 0.0f;
        float cmd_brake = 0.0f;
        if (latched.longitudinal_mode == LongitudinalMode::kThrottleBrakePedal) {
            cmd_throttle = std::clamp(latched.throttle, 0.0f, 1.0f);
            cmd_brake = std::clamp(latched.brake, 0.0f, 1.0f);
        } else if (latched.longitudinal_mode == LongitudinalMode::kTargetAccelMps2) {
            if (latched.target_accel_mps2 >= 0.0f) {
                cmd_throttle = std::clamp(latched.target_accel_mps2 / 6.0f, 0.0f, 1.0f);
            } else {
                cmd_brake = std::clamp(-latched.target_accel_mps2 / 9.5f, 0.0f, 1.0f);
            }
        }
        throttle_actuator_.SetCommand(cmd_throttle, latched.longitudinal_latch_time,
                                      latched.longitudinal_audit_id);
        throttle_shadow_.RecordSetCommand(throttle_actuator_.Config(), cmd_throttle,
                                          latched.longitudinal_latch_time,
                                          latched.longitudinal_audit_id, 0.0f);
        brake_actuator_.SetCommand(cmd_brake, latched.longitudinal_latch_time,
                                   latched.longitudinal_audit_id);
        brake_shadow_.RecordSetCommand(brake_actuator_.Config(), cmd_brake,
                                       latched.longitudinal_latch_time,
                                       latched.longitudinal_audit_id, 0.0f);
    }

    // Advance actuator channels to t_end
    const float sw_angle = steer_actuator_.Advance(t_end, dt, control_mgr);
    const float throttle_eff = std::clamp(throttle_actuator_.Advance(t_end, dt, control_mgr), 0.0f, 1.0f);
    const float brake_eff = std::clamp(brake_actuator_.Advance(t_end, dt, control_mgr), 0.0f, 1.0f);
    steer_shadow_.RecordAdvance(t_end);
    throttle_shadow_.RecordAdvance(t_end);
    brake_shadow_.RecordAdvance(t_end);
    const bool braking_requested =
        (brake_eff > 0.02f) || latched.link_loss_stop_active || state_.parking_brake_engaged;

    // 5. Substep 14-DOF integration at substep_hz_ (default 400 Hz)
    step_abs_active_ = false;
    step_esc_active_ = false;
    step_tcs_active_ = false;

    if (dt > 0.0) {
        int n_sub = std::max(1, static_cast<int>(std::ceil(dt * substep_hz_)));
        double sub_dt = dt / static_cast<double>(n_sub);
        for (int s = 0; s < n_sub; ++s) {
            IntegrateSubstep(sub_dt, sw_angle, throttle_eff, brake_eff, braking_requested);
        }
    }

    // 6. Populate ALL 7 VehicleChassisState groups for ChassisSensor & downstream consumers
    Transform3f pose_end;
    pose_end.translation = {
        static_cast<float>(x_m_),
        static_cast<float>(y_m_),
        static_cast<float>(z_m_),
    };
    pose_end.rotation = Quatf::FromEulerZYX(
        static_cast<float>(roll_rad_),
        static_cast<float>(pitch_rad_),
        static_cast<float>(yaw_rad_));

    // Full 3D body -> world ENU transforms for velocity, acceleration, and angular velocity.
    const Rotation3d rot_end = Rotation3d::FromEulerZYX(roll_rad_, pitch_rad_, yaw_rad_);
    const Vec3d v_enu_d = rot_end.BodyToWorld(vx_mps_, vy_mps_, vz_mps_);
    const Vec3d a_enu_d = rot_end.BodyToWorld(ax_body_mps2_, ay_body_mps2_, az_body_mps2_);
    const Vec3d w_enu_d = rot_end.BodyToWorld(p_radps_, q_radps_, r_radps_);

    Vec3f vel_end{
        static_cast<float>(v_enu_d.x),
        static_cast<float>(v_enu_d.y),
        static_cast<float>(v_enu_d.z),
    };
    Vec3f accel_enu{
        static_cast<float>(a_enu_d.x),
        static_cast<float>(a_enu_d.y),
        static_cast<float>(a_enu_d.z),
    };

    // Group 1: BodyMotion
    state_.sim_time = t_end;
    state_.pose_enu = pose_end;
    state_.velocity_enu = vel_end;
    state_.acceleration_enu = accel_enu;
    state_.body_velocity_mps = {
        static_cast<float>(vx_mps_), static_cast<float>(vy_mps_), static_cast<float>(vz_mps_)
    };
    state_.body_accel_mps2 = {
        static_cast<float>(ax_body_mps2_),
        static_cast<float>(ay_body_mps2_),
        static_cast<float>(az_body_mps2_),
    };
    state_.angular_velocity_radps = {
        static_cast<float>(w_enu_d.x),
        static_cast<float>(w_enu_d.y),
        static_cast<float>(w_enu_d.z),
    };
    state_.speed_mps = static_cast<float>(
        std::sqrt(vx_mps_ * vx_mps_ + vy_mps_ * vy_mps_ + vz_mps_ * vz_mps_));
    state_.is_stationary = state_.speed_mps < 1e-2f;

    // Group 2: Steering
    state_.steering_wheel_angle_rad = sw_angle;
    state_.steering_wheel_rate_radps = steer_actuator_.OutputRate();
    state_.front_axle_angle_rad = 0.5f * (wheel_steer_rad_[0] + wheel_steer_rad_[1]);
    state_.rear_axle_angle_rad = 0.0f;
    // Hand torque derived from front self-aligning torques / steering ratio
    state_.hand_torque_nm =
        -(wheel_aligning_mz_nm_[0] + wheel_aligning_mz_nm_[1]) /
        std::max(1.0f, profile_.steering_ratio);

    // Group 3: Wheels, Suspension & Contact
    float max_front_torque =
        std::max(1.0f, profile_.brake_pedal_to_front_torque_nm.IsValid()
                           ? profile_.brake_pedal_to_front_torque_nm.Evaluate(1.0f)
                           : 2900.0f);
    double cum_avg = 0.0;
    for (int i = 0; i < 4; ++i) {
        auto& w = state_.wheels[i];
        const float r_eff = ComputeEffectiveRollingRadiusM(tir_, wheel_fz_n_[i]);
        w.angular_vel_radps = static_cast<float>(omega_radps_[i]);
        w.linear_speed_mps = static_cast<float>(omega_radps_[i] * r_eff);
        w.cumulative_angle_rad = static_cast<float>(wheel_cum_angle_rad_[i]);
        w.steer_angle_rad = wheel_steer_rad_[i];
        w.tire_load_n = wheel_fz_n_[i];
        w.slip_ratio = slip_ratio_[i];
        w.suspension_travel_m = susp_travel_m_[i];
        w.brake_pressure_pa =
            std::clamp(wheel_brake_torque_nm_[i] / max_front_torque, 0.0f, 1.0f) *
            profile_.max_brake_pressure_pa;
        w.grounded = wheel_grounded_[i];
        cum_avg += wheel_cum_angle_rad_[i];
    }
    state_.cumulative_wheel_angle_rad = static_cast<float>(0.25 * cum_avg);

    // Group 4: Powertrain
    state_.throttle_pedal = throttle_eff;
    state_.drive_torque_nm = last_drive_torque_nm_;
    state_.regen_torque_nm = 0.0f;
    double avg_omega = 0.25 * (std::abs(omega_radps_[0]) + std::abs(omega_radps_[1]) +
                               std::abs(omega_radps_[2]) + std::abs(omega_radps_[3]));
    state_.motor_rpm = static_cast<float>(
        avg_omega * profile_.final_drive_ratio * 60.0 / (2.0 * kPiD));

    // Group 5: Braking & Parking
    state_.brake_pedal = brake_eff;
    state_.master_cylinder_pressure_pa = brake_eff * profile_.max_brake_pressure_pa;
    state_.brake_torque_nm = last_brake_torque_nm_;
    state_.abs_active = step_abs_active_;
    state_.esc_active = step_esc_active_;
    state_.tcs_active = step_tcs_active_;

    // Group 6: Body Lighting
    if (latched.has_lighting) {
        state_.commanded_lighting_mask = latched.lighting_mask;
    }
    uint32_t actual_lights = state_.commanded_lighting_mask & LightingMask::kAllDriverControllable;
    if (braking_requested || (-ax_body_mps2_ >= profile_.brake_light_decel_threshold_mps2)) {
        actual_lights |= LightingMask::kBrakeLight;
    }
    if (state_.actual_gear == GearRequest::kReverse) {
        actual_lights |= LightingMask::kReverseLight;
    }
    state_.actual_lighting_mask = actual_lights;

    // Group 7: Diagnostics
    state_.lateral_saturated = steer_actuator_.IsSaturated();
    state_.longitudinal_saturated =
        throttle_actuator_.IsSaturated() || brake_actuator_.IsSaturated();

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

// ---------------------------------------------------------------------------
// Complete Deterministic Checkpoint Export / Import (14-DOF + Actuators)
// ---------------------------------------------------------------------------

void CalibratedFourWheelModel::ActuatorShadow::RecordSetCommand(const ActuatorConfig& cfg,
                                                                float value,
                                                                RationalTime latch_time,
                                                                uint64_t audit_id,
                                                                float rate_limit_override) {
    if (cfg.bypass_for_external_dynamics) {
        delay_line.clear();
        has_active_cmd = true;
        active_cmd_value = value;
        active_cmd_rate_limit = 0.0f;
        return;
    }
    const int64_t delay_us = static_cast<int64_t>(std::llround(std::max(0.0, cfg.pure_delay_s) * 1e6));
    const RationalTime ready_t = latch_time + RationalTime::FromMicroseconds(delay_us);
    const float eff_override =
        (std::isfinite(rate_limit_override) && rate_limit_override > 0.0f) ? rate_limit_override : 0.0f;
    delay_line.push_back(ActuatorDelayedCmdSnapshot{
        latch_time, ready_t, value, audit_id, eff_override});
}

void CalibratedFourWheelModel::ActuatorShadow::RecordAdvance(RationalTime t_end) {
    size_t consumed = 0;
    while (consumed < delay_line.size() && delay_line[consumed].ready_time <= t_end) {
        has_active_cmd = true;
        active_cmd_value = delay_line[consumed].commanded_value;
        active_cmd_rate_limit = delay_line[consumed].rate_limit_override;
        ++consumed;
    }
    if (consumed > 0) {
        delay_line.erase(delay_line.begin(),
                         delay_line.begin() + static_cast<std::ptrdiff_t>(consumed));
    }
    has_last_advance_time = true;
    last_advance_time = t_end;
}

ActuatorChannelCheckpointState CalibratedFourWheelModel::ActuatorShadow::Export(
    const ActuatorChannel& ch) const {
    ActuatorChannelCheckpointState cp;
    cp.output = ch.Output();
    cp.output_rate = ch.OutputRate();
    cp.latest_command = ch.CommandedValue();
    cp.saturated = ch.IsSaturated();
    cp.has_active_cmd = has_active_cmd;
    cp.active_cmd_value = active_cmd_value;
    cp.active_cmd_rate_limit = active_cmd_rate_limit;
    cp.has_last_advance_time = has_last_advance_time;
    cp.last_advance_time = last_advance_time;
    cp.pending_delay_line = delay_line;
    return cp;
}

void CalibratedFourWheelModel::ActuatorShadow::Import(const ActuatorChannelCheckpointState& cp,
                                                      ActuatorChannel& ch,
                                                      RationalTime fallback_time) {
    ch.Reset(cp.output);
    const ActuatorConfig& cfg = ch.Config();
    const RationalTime anchor_t = cp.has_last_advance_time ? cp.last_advance_time : fallback_time;

    if (cp.has_active_cmd) {
        const int64_t delay_us =
            static_cast<int64_t>(std::llround(std::max(0.0, cfg.pure_delay_s) * 1e6));
        ch.SetCommand(cp.active_cmd_value,
                      anchor_t - RationalTime::FromMicroseconds(delay_us),
                      0,
                      cp.active_cmd_rate_limit);
        ch.Advance(anchor_t, 0.0, nullptr);
    } else if (cp.has_last_advance_time) {
        ch.Advance(anchor_t, 0.0, nullptr);
    }

    for (const auto& d : cp.pending_delay_line) {
        ch.SetCommand(d.commanded_value, d.latch_time, d.audit_id, d.rate_limit_override);
    }

    has_active_cmd = cp.has_active_cmd;
    active_cmd_value = cp.active_cmd_value;
    active_cmd_rate_limit = cp.active_cmd_rate_limit;
    has_last_advance_time = cp.has_last_advance_time;
    last_advance_time = cp.last_advance_time;
    delay_line = cp.pending_delay_line;
}

FourWheelCheckpointState CalibratedFourWheelModel::ExportCheckpointState() const {
    FourWheelCheckpointState cp;
    cp.vehicle_id = state_.vehicle_id;
    cp.sim_time = state_.sim_time;

    cp.x_m = x_m_;
    cp.y_m = y_m_;
    cp.z_m = z_m_;
    cp.base_z_m = base_z_m_;
    cp.z_heave_m = z_heave_m_;
    cp.roll_rad = roll_rad_;
    cp.pitch_rad = pitch_rad_;
    cp.yaw_rad = yaw_rad_;

    cp.vx_mps = vx_mps_;
    cp.vy_mps = vy_mps_;
    cp.vz_mps = vz_mps_;
    cp.p_radps = p_radps_;
    cp.q_radps = q_radps_;
    cp.r_radps = r_radps_;

    cp.ax_body_mps2 = ax_body_mps2_;
    cp.ay_body_mps2 = ay_body_mps2_;
    cp.az_body_mps2 = az_body_mps2_;

    cp.prev_fx_total_n = prev_fx_total_n_;
    cp.prev_fy_front_n = prev_fy_front_n_;
    cp.prev_fy_rear_n = prev_fy_rear_n_;

    cp.z_unsprung_m = z_unsprung_m_;
    cp.vz_unsprung_mps = vz_unsprung_mps_;
    cp.omega_radps = omega_radps_;
    cp.wheel_cum_angle_rad = wheel_cum_angle_rad_;

    cp.static_corner_load_n = static_corner_load_n_;
    cp.wheel_fz_n = wheel_fz_n_;
    cp.susp_travel_m = susp_travel_m_;
    cp.slip_ratio = slip_ratio_;
    cp.slip_angle_rad = slip_angle_rad_;
    cp.wheel_steer_rad = wheel_steer_rad_;
    cp.wheel_brake_torque_nm = wheel_brake_torque_nm_;
    cp.abs_pressure_scale = abs_pressure_scale_;
    cp.wheel_grounded = wheel_grounded_;
    cp.wheel_aligning_mz_nm = wheel_aligning_mz_nm_;
    for (size_t i = 0; i < 4 && i < state_.wheels.size(); ++i) {
        cp.wheel_fault[i] = state_.wheels[i].fault;
    }

    cp.road_mu_scale = road_mu_scale_;
    cp.substep_hz = substep_hz_;
    cp.last_drive_torque_nm = last_drive_torque_nm_;
    cp.last_brake_torque_nm = last_brake_torque_nm_;
    cp.step_abs_active = step_abs_active_;
    cp.step_esc_active = step_esc_active_;
    cp.step_tcs_active = step_tcs_active_;

    cp.last_lat_audit_id = last_lat_audit_id_;
    cp.last_long_audit_id = last_long_audit_id_;
    cp.last_gear_audit_id = last_gear_audit_id_;

    cp.steer_actuator = steer_shadow_.Export(steer_actuator_);
    cp.throttle_actuator = throttle_shadow_.Export(throttle_actuator_);
    cp.brake_actuator = brake_shadow_.Export(brake_actuator_);

    cp.odometer_m = state_.odometer_m;
    cp.actual_gear = state_.actual_gear;
    cp.shift_state = state_.shift_state;
    cp.parking_brake_engaged = state_.parking_brake_engaged;
    cp.commanded_lighting_mask = state_.commanded_lighting_mask;
    cp.actual_lighting_mask = state_.actual_lighting_mask;
    cp.fault_codes = state_.fault_codes;
    return cp;
}

bool CalibratedFourWheelModel::ImportCheckpointState(const FourWheelCheckpointState& cp) {
    if (!std::isfinite(cp.x_m) || !std::isfinite(cp.y_m) || !std::isfinite(cp.z_m) ||
        !std::isfinite(cp.vx_mps) || !std::isfinite(cp.vy_mps) || !std::isfinite(cp.vz_mps)) {
        return false;
    }

    x_m_ = cp.x_m;
    y_m_ = cp.y_m;
    z_m_ = cp.z_m;
    base_z_m_ = cp.base_z_m;
    z_heave_m_ = cp.z_heave_m;
    roll_rad_ = cp.roll_rad;
    pitch_rad_ = cp.pitch_rad;
    yaw_rad_ = cp.yaw_rad;

    vx_mps_ = cp.vx_mps;
    vy_mps_ = cp.vy_mps;
    vz_mps_ = cp.vz_mps;
    p_radps_ = cp.p_radps;
    q_radps_ = cp.q_radps;
    r_radps_ = cp.r_radps;

    ax_body_mps2_ = cp.ax_body_mps2;
    ay_body_mps2_ = cp.ay_body_mps2;
    az_body_mps2_ = cp.az_body_mps2;

    prev_fx_total_n_ = cp.prev_fx_total_n;
    prev_fy_front_n_ = cp.prev_fy_front_n;
    prev_fy_rear_n_ = cp.prev_fy_rear_n;

    z_unsprung_m_ = cp.z_unsprung_m;
    vz_unsprung_mps_ = cp.vz_unsprung_mps;
    omega_radps_ = cp.omega_radps;
    wheel_cum_angle_rad_ = cp.wheel_cum_angle_rad;

    static_corner_load_n_ = cp.static_corner_load_n;
    wheel_fz_n_ = cp.wheel_fz_n;
    susp_travel_m_ = cp.susp_travel_m;
    slip_ratio_ = cp.slip_ratio;
    slip_angle_rad_ = cp.slip_angle_rad;
    wheel_steer_rad_ = cp.wheel_steer_rad;
    wheel_brake_torque_nm_ = cp.wheel_brake_torque_nm;
    abs_pressure_scale_ = cp.abs_pressure_scale;
    wheel_grounded_ = cp.wheel_grounded;
    wheel_aligning_mz_nm_ = cp.wheel_aligning_mz_nm;

    road_mu_scale_ = std::clamp(cp.road_mu_scale, 0.05f, 1.5f);
    substep_hz_ = std::clamp(cp.substep_hz, 100.0, 2000.0);
    last_drive_torque_nm_ = cp.last_drive_torque_nm;
    last_brake_torque_nm_ = cp.last_brake_torque_nm;
    step_abs_active_ = cp.step_abs_active;
    step_esc_active_ = cp.step_esc_active;
    step_tcs_active_ = cp.step_tcs_active;

    last_lat_audit_id_ = cp.last_lat_audit_id;
    last_long_audit_id_ = cp.last_long_audit_id;
    last_gear_audit_id_ = cp.last_gear_audit_id;

    steer_shadow_.Import(cp.steer_actuator, steer_actuator_, cp.sim_time);
    throttle_shadow_.Import(cp.throttle_actuator, throttle_actuator_, cp.sim_time);
    brake_shadow_.Import(cp.brake_actuator, brake_actuator_, cp.sim_time);

    // Rebuild VehicleChassisState deterministically from restored internal states.
    if (cp.vehicle_id.IsValid()) {
        state_.vehicle_id = cp.vehicle_id;
    }
    state_.sim_time = cp.sim_time;
    state_.pose_enu.translation = {
        static_cast<float>(x_m_),
        static_cast<float>(y_m_),
        static_cast<float>(z_m_),
    };
    state_.pose_enu.rotation = Quatf::FromEulerZYX(
        static_cast<float>(roll_rad_),
        static_cast<float>(pitch_rad_),
        static_cast<float>(yaw_rad_));

    const Rotation3d rot_end = Rotation3d::FromEulerZYX(roll_rad_, pitch_rad_, yaw_rad_);
    const Vec3d v_enu_d = rot_end.BodyToWorld(vx_mps_, vy_mps_, vz_mps_);
    const Vec3d a_enu_d = rot_end.BodyToWorld(ax_body_mps2_, ay_body_mps2_, az_body_mps2_);
    const Vec3d w_enu_d = rot_end.BodyToWorld(p_radps_, q_radps_, r_radps_);

    state_.velocity_enu = {
        static_cast<float>(v_enu_d.x),
        static_cast<float>(v_enu_d.y),
        static_cast<float>(v_enu_d.z),
    };
    state_.acceleration_enu = {
        static_cast<float>(a_enu_d.x),
        static_cast<float>(a_enu_d.y),
        static_cast<float>(a_enu_d.z),
    };
    state_.body_velocity_mps = {
        static_cast<float>(vx_mps_), static_cast<float>(vy_mps_), static_cast<float>(vz_mps_)
    };
    state_.body_accel_mps2 = {
        static_cast<float>(ax_body_mps2_),
        static_cast<float>(ay_body_mps2_),
        static_cast<float>(az_body_mps2_),
    };
    state_.angular_velocity_radps = {
        static_cast<float>(w_enu_d.x),
        static_cast<float>(w_enu_d.y),
        static_cast<float>(w_enu_d.z),
    };
    state_.speed_mps = static_cast<float>(
        std::sqrt(vx_mps_ * vx_mps_ + vy_mps_ * vy_mps_ + vz_mps_ * vz_mps_));
    state_.is_stationary = state_.speed_mps < 1e-2f;
    state_.odometer_m = cp.odometer_m;

    state_.steering_wheel_angle_rad = cp.steer_actuator.output;
    state_.steering_wheel_rate_radps = cp.steer_actuator.output_rate;
    state_.front_axle_angle_rad = 0.5f * (wheel_steer_rad_[0] + wheel_steer_rad_[1]);
    state_.rear_axle_angle_rad = 0.0f;
    state_.hand_torque_nm =
        -(wheel_aligning_mz_nm_[0] + wheel_aligning_mz_nm_[1]) /
        std::max(1.0f, profile_.steering_ratio);

    state_.wheels.resize(4);
    float max_front_torque =
        std::max(1.0f, profile_.brake_pedal_to_front_torque_nm.IsValid()
                           ? profile_.brake_pedal_to_front_torque_nm.Evaluate(1.0f)
                           : 2900.0f);
    double cum_avg = 0.0;
    for (int i = 0; i < 4; ++i) {
        auto& w = state_.wheels[i];
        w.axle_index = (i < 2) ? 0 : 1;
        w.side = (i % 2 == 0) ? WheelSide::kLeft : WheelSide::kRight;
        const float r_eff = ComputeEffectiveRollingRadiusM(tir_, wheel_fz_n_[i]);
        w.angular_vel_radps = static_cast<float>(omega_radps_[i]);
        w.linear_speed_mps = static_cast<float>(omega_radps_[i] * r_eff);
        w.cumulative_angle_rad = static_cast<float>(wheel_cum_angle_rad_[i]);
        w.steer_angle_rad = wheel_steer_rad_[i];
        w.tire_load_n = wheel_fz_n_[i];
        w.slip_ratio = slip_ratio_[i];
        w.suspension_travel_m = susp_travel_m_[i];
        w.brake_pressure_pa =
            std::clamp(wheel_brake_torque_nm_[i] / max_front_torque, 0.0f, 1.0f) *
            profile_.max_brake_pressure_pa;
        w.grounded = wheel_grounded_[i];
        w.fault = cp.wheel_fault[i];
        cum_avg += wheel_cum_angle_rad_[i];
    }
    state_.cumulative_wheel_angle_rad = static_cast<float>(0.25 * cum_avg);

    state_.throttle_pedal = std::clamp(cp.throttle_actuator.output, 0.0f, 1.0f);
    state_.drive_torque_nm = last_drive_torque_nm_;
    state_.regen_torque_nm = 0.0f;
    double avg_omega = 0.25 * (std::abs(omega_radps_[0]) + std::abs(omega_radps_[1]) +
                               std::abs(omega_radps_[2]) + std::abs(omega_radps_[3]));
    state_.motor_rpm = static_cast<float>(
        avg_omega * profile_.final_drive_ratio * 60.0 / (2.0 * kPiD));

    state_.actual_gear = cp.actual_gear;
    state_.shift_state = cp.shift_state;
    state_.parking_brake_engaged = cp.parking_brake_engaged;

    state_.brake_pedal = std::clamp(cp.brake_actuator.output, 0.0f, 1.0f);
    state_.master_cylinder_pressure_pa = state_.brake_pedal * profile_.max_brake_pressure_pa;
    state_.brake_torque_nm = last_brake_torque_nm_;
    state_.abs_active = step_abs_active_;
    state_.esc_active = step_esc_active_;
    state_.tcs_active = step_tcs_active_;

    state_.commanded_lighting_mask = cp.commanded_lighting_mask;
    state_.actual_lighting_mask = cp.actual_lighting_mask;
    state_.lateral_saturated = cp.steer_actuator.saturated;
    state_.longitudinal_saturated =
        cp.throttle_actuator.saturated || cp.brake_actuator.saturated;
    state_.fault_codes = cp.fault_codes;
    return true;
}

}  // namespace gs
