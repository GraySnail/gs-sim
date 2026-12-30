#include "simulation/snapshot/world_checkpoint.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace gs {

namespace {

constexpr uint8_t kWorldCpMagic[4] = {'G', 'S', 'W', 'C'};
constexpr uint32_t kWorldCpBinaryVer = 1;

uint64_t Fnv1a64(const uint8_t* data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

void AppendLe32(std::vector<uint8_t>& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
}

void AppendLe64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
}

uint32_t ReadLe32(const uint8_t* p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(p[i]) << (i * 8);
    return v;
}

uint64_t ReadLe64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (i * 8);
    return v;
}

double SafeDouble(double v) { return std::isfinite(v) ? v : 0.0; }
float SafeFloat(float v) { return std::isfinite(v) ? v : 0.0f; }

nlohmann::json ToJson(RationalTime t) {
    return {{"n", t.num}, {"d", t.den}};
}
RationalTime RationalFromJson(const nlohmann::json& j) {
    if (!j.is_object()) return RationalTime(0, 1);
    return RationalTime(j.value("n", int64_t{0}), std::max<int64_t>(1, j.value("d", int64_t{1})));
}

nlohmann::json ToJson(EntityId e) {
    return {{"id", e.id}, {"gen", e.generation}};
}
EntityId EntityFromJson(const nlohmann::json& j) {
    if (!j.is_object()) return EntityId{};
    return EntityId{j.value("id", uint32_t{0}), j.value("gen", uint32_t{0})};
}

nlohmann::json ToJson(const Vec3f& v) {
    return nlohmann::json::array({SafeFloat(v.x), SafeFloat(v.y), SafeFloat(v.z)});
}
Vec3f Vec3fFromJson(const nlohmann::json& j) {
    if (!j.is_array() || j.size() != 3) return Vec3f{};
    return Vec3f{j[0].get<float>(), j[1].get<float>(), j[2].get<float>()};
}

nlohmann::json ToJson(const Vec3d& v) {
    return nlohmann::json::array({SafeDouble(v.x), SafeDouble(v.y), SafeDouble(v.z)});
}
Vec3d Vec3dFromJson(const nlohmann::json& j) {
    if (!j.is_array() || j.size() != 3) return Vec3d{};
    return Vec3d{j[0].get<double>(), j[1].get<double>(), j[2].get<double>()};
}

nlohmann::json ToJson(const Transform3f& tf) {
    return {
        {"p", ToJson(tf.translation)},
        {"q", nlohmann::json::array({SafeFloat(tf.rotation.x), SafeFloat(tf.rotation.y),
                                     SafeFloat(tf.rotation.z), SafeFloat(tf.rotation.w)})},
    };
}
Transform3f TransformFromJson(const nlohmann::json& j) {
    Transform3f tf = Transform3f::Identity();
    if (!j.is_object()) return tf;
    if (j.contains("p")) tf.translation = Vec3fFromJson(j["p"]);
    if (j.contains("q") && j["q"].is_array() && j["q"].size() == 4) {
        tf.rotation = Quatf{j["q"][0].get<float>(), j["q"][1].get<float>(),
                            j["q"][2].get<float>(), j["q"][3].get<float>()};
    }
    return tf;
}

template <typename T, size_t N>
nlohmann::json ArrayToJson(const std::array<T, N>& arr) {
    nlohmann::json out = nlohmann::json::array();
    for (size_t i = 0; i < N; ++i) {
        if constexpr (std::is_floating_point_v<T>) {
            out.push_back(std::isfinite(arr[i]) ? arr[i] : static_cast<T>(0));
        } else {
            out.push_back(arr[i]);
        }
    }
    return out;
}

template <typename T, size_t N>
std::array<T, N> ArrayFromJson(const nlohmann::json& j, T def_val = T{}) {
    std::array<T, N> out{};
    out.fill(def_val);
    if (!j.is_array()) return out;
    for (size_t i = 0; i < N && i < j.size(); ++i) {
        out[i] = j[i].get<T>();
    }
    return out;
}

// --- Actuator & FourWheelCheckpointState ---

nlohmann::json ToJson(const ActuatorChannelCheckpointState& a) {
    nlohmann::json dl = nlohmann::json::array();
    for (const auto& d : a.pending_delay_line) {
        dl.push_back({
            {"lt", ToJson(d.latch_time)},
            {"rt", ToJson(d.ready_time)},
            {"v", SafeFloat(d.commanded_value)},
            {"aid", d.audit_id},
            {"rlo", SafeFloat(d.rate_limit_override)},
        });
    }
    return {
        {"out", SafeFloat(a.output)},
        {"rate", SafeFloat(a.output_rate)},
        {"cmd", SafeFloat(a.latest_command)},
        {"sat", a.saturated},
        {"has_act", a.has_active_cmd},
        {"act_v", SafeFloat(a.active_cmd_value)},
        {"act_rl", SafeFloat(a.active_cmd_rate_limit)},
        {"has_lat", a.has_last_advance_time},
        {"lat", ToJson(a.last_advance_time)},
        {"dl", std::move(dl)},
    };
}

ActuatorChannelCheckpointState ActuatorFromJson(const nlohmann::json& j) {
    ActuatorChannelCheckpointState a;
    if (!j.is_object()) return a;
    a.output = j.value("out", 0.0f);
    a.output_rate = j.value("rate", 0.0f);
    a.latest_command = j.value("cmd", 0.0f);
    a.saturated = j.value("sat", false);
    a.has_active_cmd = j.value("has_act", false);
    a.active_cmd_value = j.value("act_v", 0.0f);
    a.active_cmd_rate_limit = j.value("act_rl", 0.0f);
    a.has_last_advance_time = j.value("has_lat", false);
    if (j.contains("lat")) a.last_advance_time = RationalFromJson(j["lat"]);
    if (j.contains("dl") && j["dl"].is_array()) {
        for (const auto& d : j["dl"]) {
            a.pending_delay_line.push_back(ActuatorDelayedCmdSnapshot{
                RationalFromJson(d.value("lt", nlohmann::json::object())),
                RationalFromJson(d.value("rt", nlohmann::json::object())),
                d.value("v", 0.0f),
                d.value("aid", uint64_t{0}),
                d.value("rlo", 0.0f),
            });
        }
    }
    return a;
}

nlohmann::json ToJson(const FourWheelCheckpointState& f) {
    return {
        {"vid", ToJson(f.vehicle_id)},
        {"sim_t", ToJson(f.sim_time)},
        {"x", SafeDouble(f.x_m)},
        {"y", SafeDouble(f.y_m)},
        {"z", SafeDouble(f.z_m)},
        {"base_z", SafeDouble(f.base_z_m)},
        {"heave", SafeDouble(f.z_heave_m)},
        {"roll", SafeDouble(f.roll_rad)},
        {"pitch", SafeDouble(f.pitch_rad)},
        {"yaw", SafeDouble(f.yaw_rad)},
        {"vx", SafeDouble(f.vx_mps)},
        {"vy", SafeDouble(f.vy_mps)},
        {"vz", SafeDouble(f.vz_mps)},
        {"p", SafeDouble(f.p_radps)},
        {"q", SafeDouble(f.q_radps)},
        {"r", SafeDouble(f.r_radps)},
        {"ax", SafeDouble(f.ax_body_mps2)},
        {"ay", SafeDouble(f.ay_body_mps2)},
        {"az", SafeDouble(f.az_body_mps2)},
        {"pfx", SafeDouble(f.prev_fx_total_n)},
        {"pfyf", SafeDouble(f.prev_fy_front_n)},
        {"pfyr", SafeDouble(f.prev_fy_rear_n)},
        {"zu", ArrayToJson(f.z_unsprung_m)},
        {"vzu", ArrayToJson(f.vz_unsprung_mps)},
        {"omega", ArrayToJson(f.omega_radps)},
        {"wcum", ArrayToJson(f.wheel_cum_angle_rad)},
        {"scl", ArrayToJson(f.static_corner_load_n)},
        {"wfz", ArrayToJson(f.wheel_fz_n)},
        {"susp", ArrayToJson(f.susp_travel_m)},
        {"slip", ArrayToJson(f.slip_ratio)},
        {"sanga", ArrayToJson(f.slip_angle_rad)},
        {"wstr", ArrayToJson(f.wheel_steer_rad)},
        {"wbrk", ArrayToJson(f.wheel_brake_torque_nm)},
        {"absp", ArrayToJson(f.abs_pressure_scale)},
        {"wgnd", ArrayToJson(f.wheel_grounded)},
        {"wmz", ArrayToJson(f.wheel_aligning_mz_nm)},
        {"wflt", ArrayToJson(f.wheel_fault)},
        {"mu", SafeFloat(f.road_mu_scale)},
        {"subhz", SafeDouble(f.substep_hz)},
        {"ldrv", SafeFloat(f.last_drive_torque_nm)},
        {"lbrk", SafeFloat(f.last_brake_torque_nm)},
        {"abs", f.step_abs_active},
        {"esc", f.step_esc_active},
        {"tcs", f.step_tcs_active},
        {"laid", f.last_lat_audit_id},
        {"loaid", f.last_long_audit_id},
        {"gaid", f.last_gear_audit_id},
        {"steer_act", ToJson(f.steer_actuator)},
        {"throt_act", ToJson(f.throttle_actuator)},
        {"brake_act", ToJson(f.brake_actuator)},
        {"odo", SafeDouble(f.odometer_m)},
        {"gear", static_cast<uint8_t>(f.actual_gear)},
        {"shift", static_cast<uint8_t>(f.shift_state)},
        {"pbrk", f.parking_brake_engaged},
        {"clight", f.commanded_lighting_mask},
        {"alight", f.actual_lighting_mask},
        {"faults", f.fault_codes},
    };
}

FourWheelCheckpointState FourWheelFromJson(const nlohmann::json& j) {
    FourWheelCheckpointState f;
    if (!j.is_object()) return f;
    f.vehicle_id = EntityFromJson(j.value("vid", nlohmann::json::object()));
    f.sim_time = RationalFromJson(j.value("sim_t", nlohmann::json::object()));
    f.x_m = j.value("x", 0.0);
    f.y_m = j.value("y", 0.0);
    f.z_m = j.value("z", 0.0);
    f.base_z_m = j.value("base_z", 0.0);
    f.z_heave_m = j.value("heave", 0.0);
    f.roll_rad = j.value("roll", 0.0);
    f.pitch_rad = j.value("pitch", 0.0);
    f.yaw_rad = j.value("yaw", 0.0);
    f.vx_mps = j.value("vx", 0.0);
    f.vy_mps = j.value("vy", 0.0);
    f.vz_mps = j.value("vz", 0.0);
    f.p_radps = j.value("p", 0.0);
    f.q_radps = j.value("q", 0.0);
    f.r_radps = j.value("r", 0.0);
    f.ax_body_mps2 = j.value("ax", 0.0);
    f.ay_body_mps2 = j.value("ay", 0.0);
    f.az_body_mps2 = j.value("az", 0.0);
    f.prev_fx_total_n = j.value("pfx", 0.0);
    f.prev_fy_front_n = j.value("pfyf", 0.0);
    f.prev_fy_rear_n = j.value("pfyr", 0.0);
    if (j.contains("zu")) f.z_unsprung_m = ArrayFromJson<double, 4>(j["zu"]);
    if (j.contains("vzu")) f.vz_unsprung_mps = ArrayFromJson<double, 4>(j["vzu"]);
    if (j.contains("omega")) f.omega_radps = ArrayFromJson<double, 4>(j["omega"]);
    if (j.contains("wcum")) f.wheel_cum_angle_rad = ArrayFromJson<double, 4>(j["wcum"]);
    if (j.contains("scl")) f.static_corner_load_n = ArrayFromJson<float, 4>(j["scl"]);
    if (j.contains("wfz")) f.wheel_fz_n = ArrayFromJson<float, 4>(j["wfz"]);
    if (j.contains("susp")) f.susp_travel_m = ArrayFromJson<float, 4>(j["susp"]);
    if (j.contains("slip")) f.slip_ratio = ArrayFromJson<float, 4>(j["slip"]);
    if (j.contains("sanga")) f.slip_angle_rad = ArrayFromJson<float, 4>(j["sanga"]);
    if (j.contains("wstr")) f.wheel_steer_rad = ArrayFromJson<float, 4>(j["wstr"]);
    if (j.contains("wbrk")) f.wheel_brake_torque_nm = ArrayFromJson<float, 4>(j["wbrk"]);
    if (j.contains("absp")) f.abs_pressure_scale = ArrayFromJson<float, 4>(j["absp"], 1.0f);
    if (j.contains("wgnd")) f.wheel_grounded = ArrayFromJson<bool, 4>(j["wgnd"], true);
    if (j.contains("wmz")) f.wheel_aligning_mz_nm = ArrayFromJson<float, 4>(j["wmz"]);
    if (j.contains("wflt")) f.wheel_fault = ArrayFromJson<bool, 4>(j["wflt"], false);
    f.road_mu_scale = j.value("mu", 0.95f);
    f.substep_hz = j.value("subhz", 400.0);
    f.last_drive_torque_nm = j.value("ldrv", 0.0f);
    f.last_brake_torque_nm = j.value("lbrk", 0.0f);
    f.step_abs_active = j.value("abs", false);
    f.step_esc_active = j.value("esc", false);
    f.step_tcs_active = j.value("tcs", false);
    f.last_lat_audit_id = j.value("laid", uint64_t{0});
    f.last_long_audit_id = j.value("loaid", uint64_t{0});
    f.last_gear_audit_id = j.value("gaid", uint64_t{0});
    if (j.contains("steer_act")) f.steer_actuator = ActuatorFromJson(j["steer_act"]);
    if (j.contains("throt_act")) f.throttle_actuator = ActuatorFromJson(j["throt_act"]);
    if (j.contains("brake_act")) f.brake_actuator = ActuatorFromJson(j["brake_act"]);
    f.odometer_m = j.value("odo", 0.0);
    f.actual_gear = static_cast<GearRequest>(j.value("gear", uint8_t{4}));
    f.shift_state = static_cast<GearShiftState>(j.value("shift", uint8_t{0}));
    f.parking_brake_engaged = j.value("pbrk", false);
    f.commanded_lighting_mask = j.value("clight", uint32_t{0});
    f.actual_lighting_mask = j.value("alight", uint32_t{0});
    if (j.contains("faults") && j["faults"].is_array()) {
        f.fault_codes = j["faults"].get<std::vector<std::string>>();
    }
    return f;
}

// --- Fmi2CheckpointState ---

nlohmann::json ToJson(const VehicleChassisState& s) {
    nlohmann::json wheels = nlohmann::json::array();
    for (const auto& w : s.wheels) {
        wheels.push_back({
            {"ax", w.axle_index},
            {"side", static_cast<uint8_t>(w.side)},
            {"v", SafeFloat(w.linear_speed_mps)},
            {"w", SafeFloat(w.angular_vel_radps)},
            {"cum", SafeFloat(w.cumulative_angle_rad)},
            {"str", SafeFloat(w.steer_angle_rad)},
            {"fz", SafeFloat(w.tire_load_n)},
            {"sr", SafeFloat(w.slip_ratio)},
            {"tp", SafeFloat(w.tire_pressure_pa)},
            {"st", SafeFloat(w.suspension_travel_m)},
            {"bp", SafeFloat(w.brake_pressure_pa)},
            {"gnd", w.grounded},
            {"flt", w.fault},
        });
    }
    return {
        {"vid", ToJson(s.vehicle_id)},
        {"t", ToJson(s.sim_time)},
        {"pose", ToJson(s.pose_enu)},
        {"vel", ToJson(s.velocity_enu)},
        {"acc", ToJson(s.acceleration_enu)},
        {"bvel", ToJson(s.body_velocity_mps)},
        {"bacc", ToJson(s.body_accel_mps2)},
        {"angv", ToJson(s.angular_velocity_radps)},
        {"spd", SafeFloat(s.speed_mps)},
        {"stat", s.is_stationary},
        {"odo", SafeDouble(s.odometer_m)},
        {"swa", SafeFloat(s.steering_wheel_angle_rad)},
        {"swr", SafeFloat(s.steering_wheel_rate_radps)},
        {"htq", SafeFloat(s.hand_torque_nm)},
        {"faa", SafeFloat(s.front_axle_angle_rad)},
        {"raa", SafeFloat(s.rear_axle_angle_rad)},
        {"wheels", std::move(wheels)},
        {"cwa", SafeFloat(s.cumulative_wheel_angle_rad)},
        {"thr", SafeFloat(s.throttle_pedal)},
        {"dtq", SafeFloat(s.drive_torque_nm)},
        {"rtq", SafeFloat(s.regen_torque_nm)},
        {"rpm", SafeFloat(s.motor_rpm)},
        {"gear", static_cast<uint8_t>(s.actual_gear)},
        {"shift", static_cast<uint8_t>(s.shift_state)},
        {"pt_ok", s.powertrain_available},
        {"brk", SafeFloat(s.brake_pedal)},
        {"mcp", SafeFloat(s.master_cylinder_pressure_pa)},
        {"btq", SafeFloat(s.brake_torque_nm)},
        {"pbrk", s.parking_brake_engaged},
        {"clight", s.commanded_lighting_mask},
        {"alight", s.actual_lighting_mask},
        {"faults", s.fault_codes},
    };
}

VehicleChassisState ChassisFromJson(const nlohmann::json& j) {
    VehicleChassisState s;
    if (!j.is_object()) return s;
    s.vehicle_id = EntityFromJson(j.value("vid", nlohmann::json::object()));
    s.sim_time = RationalFromJson(j.value("t", nlohmann::json::object()));
    if (j.contains("pose")) s.pose_enu = TransformFromJson(j["pose"]);
    if (j.contains("vel")) s.velocity_enu = Vec3fFromJson(j["vel"]);
    if (j.contains("acc")) s.acceleration_enu = Vec3fFromJson(j["acc"]);
    if (j.contains("bvel")) s.body_velocity_mps = Vec3fFromJson(j["bvel"]);
    if (j.contains("bacc")) s.body_accel_mps2 = Vec3fFromJson(j["bacc"]);
    if (j.contains("angv")) s.angular_velocity_radps = Vec3fFromJson(j["angv"]);
    s.speed_mps = j.value("spd", 0.0f);
    s.is_stationary = j.value("stat", true);
    s.odometer_m = j.value("odo", 0.0);
    s.steering_wheel_angle_rad = j.value("swa", 0.0f);
    s.steering_wheel_rate_radps = j.value("swr", 0.0f);
    s.hand_torque_nm = j.value("htq", 0.0f);
    s.front_axle_angle_rad = j.value("faa", 0.0f);
    s.rear_axle_angle_rad = j.value("raa", 0.0f);
    if (j.contains("wheels") && j["wheels"].is_array()) {
        for (const auto& wj : j["wheels"]) {
            WheelDynamicState w;
            w.axle_index = wj.value("ax", uint8_t{0});
            w.side = static_cast<WheelSide>(wj.value("side", uint8_t{0}));
            w.linear_speed_mps = wj.value("v", 0.0f);
            w.angular_vel_radps = wj.value("w", 0.0f);
            w.cumulative_angle_rad = wj.value("cum", 0.0f);
            w.steer_angle_rad = wj.value("str", 0.0f);
            w.tire_load_n = wj.value("fz", 3678.75f);
            w.slip_ratio = wj.value("sr", 0.0f);
            w.tire_pressure_pa = wj.value("tp", 240000.0f);
            w.suspension_travel_m = wj.value("st", 0.0f);
            w.brake_pressure_pa = wj.value("bp", 0.0f);
            w.grounded = wj.value("gnd", true);
            w.fault = wj.value("flt", false);
            s.wheels.push_back(w);
        }
    }
    s.cumulative_wheel_angle_rad = j.value("cwa", 0.0f);
    s.throttle_pedal = j.value("thr", 0.0f);
    s.drive_torque_nm = j.value("dtq", 0.0f);
    s.regen_torque_nm = j.value("rtq", 0.0f);
    s.motor_rpm = j.value("rpm", 0.0f);
    s.actual_gear = static_cast<GearRequest>(j.value("gear", uint8_t{4}));
    s.shift_state = static_cast<GearShiftState>(j.value("shift", uint8_t{0}));
    s.powertrain_available = j.value("pt_ok", true);
    s.brake_pedal = j.value("brk", 0.0f);
    s.master_cylinder_pressure_pa = j.value("mcp", 0.0f);
    s.brake_torque_nm = j.value("btq", 0.0f);
    s.parking_brake_engaged = j.value("pbrk", false);
    s.commanded_lighting_mask = j.value("clight", uint32_t{0});
    s.actual_lighting_mask = j.value("alight", uint32_t{0});
    if (j.contains("faults") && j["faults"].is_array()) {
        s.fault_codes = j["faults"].get<std::vector<std::string>>();
    }
    return s;
}

nlohmann::json ToJson(const Fmi2CheckpointState& f) {
    return {
        {"init", f.initialized},
        {"mu", SafeFloat(f.road_mu)},
        {"has_gc", f.has_last_ground_contact},
        {"gc_h", SafeFloat(f.last_ground_contact.height_m)},
        {"gc_n", ToJson(f.last_ground_contact.normal_enu)},
        {"gc_f", SafeFloat(f.last_ground_contact.friction_scale)},
        {"gc_hit", f.last_ground_contact.hit},
        {"sx", SafeFloat(f.last_ground_slope_x)},
        {"sy", SafeFloat(f.last_ground_slope_y)},
        {"raw_z", SafeDouble(f.last_fmu_raw_z)},
        {"faulted", f.fmu_faulted},
        {"fatal", f.fmu_fatal},
        {"status", static_cast<int>(f.last_status)},
        {"err", f.last_error},
        {"chassis", ToJson(f.chassis_state)},
        {"has_blob", f.has_fmu_state_blob},
        {"blob", f.fmu_state_blob},
    };
}

Fmi2CheckpointState Fmi2FromJson(const nlohmann::json& j) {
    Fmi2CheckpointState f;
    if (!j.is_object()) return f;
    f.initialized = j.value("init", false);
    f.road_mu = j.value("mu", 0.95f);
    f.has_last_ground_contact = j.value("has_gc", false);
    f.last_ground_contact.height_m = j.value("gc_h", 0.0f);
    if (j.contains("gc_n")) f.last_ground_contact.normal_enu = Vec3fFromJson(j["gc_n"]);
    f.last_ground_contact.friction_scale = j.value("gc_f", -1.0f);
    f.last_ground_contact.hit = j.value("gc_hit", true);
    f.last_ground_slope_x = j.value("sx", 0.0f);
    f.last_ground_slope_y = j.value("sy", 0.0f);
    f.last_fmu_raw_z = j.value("raw_z", 0.0);
    f.fmu_faulted = j.value("faulted", false);
    f.fmu_fatal = j.value("fatal", false);
    f.last_status = static_cast<fmi2Status>(j.value("status", 0));
    f.last_error = j.value("err", std::string());
    if (j.contains("chassis")) f.chassis_state = ChassisFromJson(j["chassis"]);
    f.has_fmu_state_blob = j.value("has_blob", false);
    if (j.contains("blob") && j["blob"].is_array()) {
        f.fmu_state_blob = j["blob"].get<std::vector<uint8_t>>();
    }
    return f;
}

// --- VehicleControlCheckpointState ---

nlohmann::json ToJson(const VehicleCommand& c) {
    return {
        {"rb", c.run_batch},
        {"vid", ToJson(c.vehicle_id)},
        {"src", c.source},
        {"agen", c.authority_generation},
        {"dgens", ArrayToJson(c.domain_authority_generations)},
        {"seq", c.seq},
        {"obs", c.associated_observation},
        {"req_t", ToJson(c.requested_effective_time)},
        {"val_t", ToJson(c.valid_until)},
        {"imm", c.immediate},
        {"mask", c.field_mask},
        {"lmode", static_cast<uint8_t>(c.lateral_mode)},
        {"lval", SafeFloat(c.lateral_value)},
        {"lrl", SafeFloat(c.lateral_rate_limit)},
        {"lomode", static_cast<uint8_t>(c.longitudinal_mode)},
        {"tacc", SafeFloat(c.target_accel_mps2)},
        {"thr", SafeFloat(c.throttle)},
        {"brk", SafeFloat(c.brake)},
        {"gear", static_cast<uint8_t>(c.gear)},
        {"pbrk", c.parking_brake_engage},
        {"lgt", c.lighting_mask},
    };
}

VehicleCommand VehicleCommandFromJson(const nlohmann::json& j) {
    VehicleCommand c;
    if (!j.is_object()) return c;
    c.run_batch = j.value("rb", RunBatchId{0});
    c.vehicle_id = EntityFromJson(j.value("vid", nlohmann::json::object()));
    c.source = j.value("src", std::string());
    c.authority_generation = j.value("agen", uint32_t{1});
    if (j.contains("dgens")) c.domain_authority_generations = ArrayFromJson<uint32_t, 5>(j["dgens"]);
    c.seq = j.value("seq", uint64_t{0});
    c.associated_observation = j.value("obs", uint64_t{0});
    c.requested_effective_time = RationalFromJson(j.value("req_t", nlohmann::json::object()));
    c.valid_until = RationalFromJson(j.value("val_t", nlohmann::json::object()));
    c.immediate = j.value("imm", false);
    c.field_mask = j.value("mask", uint32_t{0});
    c.lateral_mode = static_cast<LateralMode>(j.value("lmode", uint8_t{0}));
    c.lateral_value = j.value("lval", 0.0f);
    c.lateral_rate_limit = j.value("lrl", 0.0f);
    c.longitudinal_mode = static_cast<LongitudinalMode>(j.value("lomode", uint8_t{0}));
    c.target_accel_mps2 = j.value("tacc", 0.0f);
    c.throttle = j.value("thr", 0.0f);
    c.brake = j.value("brk", 0.0f);
    c.gear = static_cast<GearRequest>(j.value("gear", uint8_t{0}));
    c.parking_brake_engage = j.value("pbrk", false);
    c.lighting_mask = j.value("lgt", uint32_t{0});
    return c;
}

nlohmann::json ToJson(const QueuedCommandCheckpoint& q) {
    return {
        {"aid", q.audit_id},
        {"iseq", q.ingress_seq},
        {"rns", q.receive_monotonic_ns},
        {"hvu", q.has_valid_until},
        {"cmd", ToJson(q.cmd)},
    };
}

QueuedCommandCheckpoint QueuedCmdFromJson(const nlohmann::json& j) {
    QueuedCommandCheckpoint q;
    if (!j.is_object()) return q;
    q.audit_id = j.value("aid", uint64_t{0});
    q.ingress_seq = j.value("iseq", uint64_t{0});
    q.receive_monotonic_ns = j.value("rns", int64_t{0});
    q.has_valid_until = j.value("hvu", true);
    if (j.contains("cmd")) q.cmd = VehicleCommandFromJson(j["cmd"]);
    return q;
}

nlohmann::json ToJson(const VehicleControlCheckpointState& c) {
    nlohmann::json auths = nlohmann::json::array();
    for (const auto& a : c.authorities) {
        auths.push_back({
            {"dom", static_cast<uint8_t>(a.domain)},
            {"src", a.owner_source},
            {"gen", a.authority_generation},
            {"gt", ToJson(a.granted_at)},
            {"act", a.active},
            {"ll", a.link_lost},
            {"reauth", a.requires_reauthorization},
            {"llstop", a.link_loss_stop_triggered},
            {"llt", ToJson(a.link_lost_at)},
            {"lvct", ToJson(a.last_valid_command_time)},
        });
    }
    const auto& l = c.latched;
    nlohmann::json latched = {
        {"hlat", l.has_lateral},
        {"lmode", static_cast<uint8_t>(l.lateral_mode)},
        {"lval", SafeFloat(l.lateral_value)},
        {"lrl", SafeFloat(l.lateral_rate_limit)},
        {"lseq", l.lateral_seq},
        {"laid", l.lateral_audit_id},
        {"lt", ToJson(l.lateral_latch_time)},
        {"hlon", l.has_longitudinal},
        {"lomode", static_cast<uint8_t>(l.longitudinal_mode)},
        {"tacc", SafeFloat(l.target_accel_mps2)},
        {"thr", SafeFloat(l.throttle)},
        {"brk", SafeFloat(l.brake)},
        {"loseq", l.longitudinal_seq},
        {"loaid", l.longitudinal_audit_id},
        {"lot", ToJson(l.longitudinal_latch_time)},
        {"hgear", l.has_gear},
        {"gear", static_cast<uint8_t>(l.gear)},
        {"gseq", l.gear_seq},
        {"gaid", l.gear_audit_id},
        {"gt", ToJson(l.gear_latch_time)},
        {"hpbrk", l.has_parking_brake},
        {"pbrk", l.parking_brake_engage},
        {"pseq", l.parking_brake_seq},
        {"paid", l.parking_brake_audit_id},
        {"pt", ToJson(l.parking_brake_latch_time)},
        {"hlgt", l.has_lighting},
        {"lgt", l.lighting_mask},
        {"lgseq", l.lighting_seq},
        {"lgaid", l.lighting_audit_id},
        {"lgt_t", ToJson(l.lighting_latch_time)},
        {"llstop", l.link_loss_stop_active},
    };

    nlohmann::json seen = nlohmann::json::array();
    for (const auto& kv : c.seen_source_seq) {
        seen.push_back({{"s", kv.first}, {"q", kv.second}});
    }
    nlohmann::json pq = nlohmann::json::array();
    for (const auto& q : c.pending_queue) pq.push_back(ToJson(q));
    nlohmann::json s01 = nlohmann::json::array();
    for (const auto& q : c.stage01_candidates) s01.push_back(ToJson(q));

    nlohmann::json intra = nlohmann::json::array();
    for (const auto& r : c.intra_step_registrations) {
        intra.push_back({
            {"src", r.source},
            {"bt", ToJson(r.target_boundary_time)},
            {"mask", r.domain_mask},
            {"obs", r.associated_observation},
            {"dl", r.deadline_monotonic_ns},
        });
    }

    return {
        {"rb", c.run_batch},
        {"vid", ToJson(c.vehicle_id)},
        {"dead", c.vehicle_destroyed},
        {"auths", std::move(auths)},
        {"latched", std::move(latched)},
        {"naid", c.next_audit_id},
        {"niseq", c.next_ingress_seq},
        {"sfseq", c.sync_frozen_ingress_seq},
        {"sact", c.sync_step_active},
        {"seen", std::move(seen)},
        {"pq", std::move(pq)},
        {"s01", std::move(s01)},
        {"s01_t", ToJson(c.stage01_boundary_time)},
        {"s01_p", c.stage01_prepared},
        {"intra", std::move(intra)},
    };
}

VehicleControlCheckpointState VehicleControlFromJson(const nlohmann::json& j) {
    VehicleControlCheckpointState c;
    if (!j.is_object()) return c;
    c.run_batch = j.value("rb", RunBatchId{1});
    c.vehicle_id = EntityFromJson(j.value("vid", nlohmann::json::object()));
    c.vehicle_destroyed = j.value("dead", false);
    if (j.contains("auths") && j["auths"].is_array()) {
        for (size_t i = 0; i < 5 && i < j["auths"].size(); ++i) {
            const auto& aj = j["auths"][i];
            auto& a = c.authorities[i];
            a.domain = static_cast<ControlDomain>(aj.value("dom", static_cast<uint8_t>(i)));
            a.owner_source = aj.value("src", std::string());
            a.authority_generation = aj.value("gen", uint32_t{0});
            a.granted_at = RationalFromJson(aj.value("gt", nlohmann::json::object()));
            a.active = aj.value("act", false);
            a.link_lost = aj.value("ll", false);
            a.requires_reauthorization = aj.value("reauth", false);
            a.link_loss_stop_triggered = aj.value("llstop", false);
            a.link_lost_at = RationalFromJson(aj.value("llt", nlohmann::json::object()));
            a.last_valid_command_time = RationalFromJson(aj.value("lvct", nlohmann::json::object()));
        }
    }
    if (j.contains("latched") && j["latched"].is_object()) {
        const auto& lj = j["latched"];
        auto& l = c.latched;
        l.has_lateral = lj.value("hlat", false);
        l.lateral_mode = static_cast<LateralMode>(lj.value("lmode", uint8_t{0}));
        l.lateral_value = lj.value("lval", 0.0f);
        l.lateral_rate_limit = lj.value("lrl", 0.0f);
        l.lateral_seq = lj.value("lseq", uint64_t{0});
        l.lateral_audit_id = lj.value("laid", uint64_t{0});
        l.lateral_latch_time = RationalFromJson(lj.value("lt", nlohmann::json::object()));
        l.has_longitudinal = lj.value("hlon", false);
        l.longitudinal_mode = static_cast<LongitudinalMode>(lj.value("lomode", uint8_t{0}));
        l.target_accel_mps2 = lj.value("tacc", 0.0f);
        l.throttle = lj.value("thr", 0.0f);
        l.brake = lj.value("brk", 0.0f);
        l.longitudinal_seq = lj.value("loseq", uint64_t{0});
        l.longitudinal_audit_id = lj.value("loaid", uint64_t{0});
        l.longitudinal_latch_time = RationalFromJson(lj.value("lot", nlohmann::json::object()));
        l.has_gear = lj.value("hgear", false);
        l.gear = static_cast<GearRequest>(lj.value("gear", uint8_t{1}));
        l.gear_seq = lj.value("gseq", uint64_t{0});
        l.gear_audit_id = lj.value("gaid", uint64_t{0});
        l.gear_latch_time = RationalFromJson(lj.value("gt", nlohmann::json::object()));
        l.has_parking_brake = lj.value("hpbrk", false);
        l.parking_brake_engage = lj.value("pbrk", false);
        l.parking_brake_seq = lj.value("pseq", uint64_t{0});
        l.parking_brake_audit_id = lj.value("paid", uint64_t{0});
        l.parking_brake_latch_time = RationalFromJson(lj.value("pt", nlohmann::json::object()));
        l.has_lighting = lj.value("hlgt", false);
        l.lighting_mask = lj.value("lgt", uint32_t{0});
        l.lighting_seq = lj.value("lgseq", uint64_t{0});
        l.lighting_audit_id = lj.value("lgaid", uint64_t{0});
        l.lighting_latch_time = RationalFromJson(lj.value("lgt_t", nlohmann::json::object()));
        l.link_loss_stop_active = lj.value("llstop", false);
    }
    c.next_audit_id = j.value("naid", uint64_t{1});
    c.next_ingress_seq = j.value("niseq", uint64_t{1});
    c.sync_frozen_ingress_seq = j.value("sfseq", uint64_t{0});
    c.sync_step_active = j.value("sact", false);
    if (j.contains("seen") && j["seen"].is_array()) {
        for (const auto& s : j["seen"]) {
            c.seen_source_seq.emplace_back(s.value("s", std::string()), s.value("q", uint64_t{0}));
        }
    }
    if (j.contains("pq") && j["pq"].is_array()) {
        for (const auto& q : j["pq"]) c.pending_queue.push_back(QueuedCmdFromJson(q));
    }
    if (j.contains("s01") && j["s01"].is_array()) {
        for (const auto& q : j["s01"]) c.stage01_candidates.push_back(QueuedCmdFromJson(q));
    }
    c.stage01_boundary_time = RationalFromJson(j.value("s01_t", nlohmann::json::object()));
    c.stage01_prepared = j.value("s01_p", false);
    if (j.contains("intra") && j["intra"].is_array()) {
        for (const auto& rj : j["intra"]) {
            c.intra_step_registrations.push_back(IntraStepFeedbackSpec{
                rj.value("src", std::string()),
                RationalFromJson(rj.value("bt", nlohmann::json::object())),
                rj.value("mask", kAllControlDomainsMask),
                rj.value("obs", uint64_t{0}),
                rj.value("dl", int64_t{0}),
            });
        }
    }
    return c;
}

// --- ScenarioExecutorCheckpointState ---

nlohmann::json ToJson(const ScenarioExecutorCheckpointState& s) {
    nlohmann::json trigs = nlohmann::json::array();
    for (const auto& t : s.trigger_states) {
        nlohmann::json groups = nlohmann::json::array();
        for (const auto& g : t.group_conditions) {
            nlohmann::json conds = nlohmann::json::array();
            for (const auto& c : g) {
                conds.push_back({
                    {"fe", c.first_eval_flag},
                    {"lr", c.last_raw_value},
                    {"dp", c.delay_pending},
                    {"de", ToJson(c.delay_expire_time)},
                    {"ec", c.eval_count},
                    {"hct", c.has_cached_eval_time},
                    {"ct", ToJson(c.cached_eval_time)},
                    {"cr", c.cached_eval_result},
                });
            }
            groups.push_back(std::move(conds));
        }
        trigs.push_back({{"name", t.name}, {"fired", t.fired_once}, {"groups", std::move(groups)}});
    }
    nlohmann::json sb = nlohmann::json::object();
    for (const auto& kv : s.storyboard_states) {
        sb[kv.first] = static_cast<uint8_t>(kv.second);
    }
    nlohmann::json pc = nlohmann::json::array();
    for (const auto& p : s.pending_completions) {
        pc.push_back({{"el", p.element_name}, {"t", ToJson(p.complete_time)}});
    }
    return {
        {"mcd", s.max_cascade_depth},
        {"triggers", std::move(trigs)},
        {"sb", std::move(sb)},
        {"pc", std::move(pc)},
    };
}

ScenarioExecutorCheckpointState ScenarioExecutorFromJson(const nlohmann::json& j) {
    ScenarioExecutorCheckpointState s;
    if (!j.is_object()) return s;
    s.max_cascade_depth = j.value("mcd", uint32_t{32});
    if (j.contains("triggers") && j["triggers"].is_array()) {
        for (const auto& tj : j["triggers"]) {
            ScenarioTriggerCheckpoint tc;
            tc.name = tj.value("name", std::string());
            tc.fired_once = tj.value("fired", false);
            if (tj.contains("groups") && tj["groups"].is_array()) {
                for (const auto& gj : tj["groups"]) {
                    std::vector<ScenarioConditionCheckpoint> g;
                    if (gj.is_array()) {
                        for (const auto& cj : gj) {
                            g.push_back(ScenarioConditionCheckpoint{
                                cj.value("fe", true),
                                cj.value("lr", false),
                                cj.value("dp", false),
                                RationalFromJson(cj.value("de", nlohmann::json::object())),
                                cj.value("ec", uint64_t{0}),
                                cj.value("hct", false),
                                RationalFromJson(cj.value("ct", nlohmann::json::object())),
                                cj.value("cr", false),
                            });
                        }
                    }
                    tc.group_conditions.push_back(std::move(g));
                }
            }
            s.trigger_states.push_back(std::move(tc));
        }
    }
    if (j.contains("sb") && j["sb"].is_object()) {
        for (auto it = j["sb"].begin(); it != j["sb"].end(); ++it) {
            s.storyboard_states[it.key()] = static_cast<StoryboardElementState>(it.value().get<uint8_t>());
        }
    }
    if (j.contains("pc") && j["pc"].is_array()) {
        for (const auto& pj : j["pc"]) {
            s.pending_completions.push_back(PendingEventCompletionCheckpoint{
                pj.value("el", std::string()),
                RationalFromJson(pj.value("t", nlohmann::json::object())),
            });
        }
    }
    return s;
}

// --- NpcLodCheckpointState ---

nlohmann::json ToJson(const NpcLodCheckpointState& n) {
    nlohmann::json actors = nlohmann::json::array();
    for (const auto& a : n.actors) {
        actors.push_back({
            {"aid", ToJson(a.profile.actor_id)},
            {"base", SafeDouble(a.profile.base_rate_hz)},
            {"tiers", a.profile.allowed_tiers_hz},
            {"ttp", SafeDouble(a.profile.ttc_promote_s)},
            {"ttd", SafeDouble(a.profile.ttc_demote_s)},
            {"csp", SafeDouble(a.profile.closing_speed_promote_mps)},
            {"dp", SafeDouble(a.profile.distance_promote_m)},
            {"dd", SafeDouble(a.profile.distance_demote_m)},
            {"dwell", ToJson(a.profile.min_dwell_time)},
            {"lock", a.profile.locked_tier},
            {"park", a.profile.is_static_parked},
            {"reanch", a.profile.supports_handoff_reanchor},
            {"cur_hz", SafeDouble(a.current_rate_hz)},
            {"ltt", ToJson(a.last_transition_time)},
            {"ht", a.has_transitioned},
        });
    }
    return {
        {"fmin", SafeDouble(n.f_min_hz)},
        {"dt_en", n.distance_tiers.enabled},
        {"dt_cr", SafeDouble(n.distance_tiers.close_range_m)},
        {"dt_mr", SafeDouble(n.distance_tiers.mid_range_m)},
        {"dt_chz", SafeDouble(n.distance_tiers.close_min_hz)},
        {"dt_mhz", SafeDouble(n.distance_tiers.mid_min_hz)},
        {"dt_fhz", SafeDouble(n.distance_tiers.far_min_hz)},
        {"dt_hys", SafeDouble(n.distance_tiers.hysteresis_m)},
        {"cell", SafeFloat(n.spatial_cell_size_m)},
        {"mth", n.max_transition_history},
        {"ttr", n.total_transitions_recorded},
        {"actors", std::move(actors)},
    };
}

NpcLodCheckpointState NpcLodFromJson(const nlohmann::json& j) {
    NpcLodCheckpointState n;
    if (!j.is_object()) return n;
    n.f_min_hz = j.value("fmin", 10.0);
    n.distance_tiers.enabled = j.value("dt_en", true);
    n.distance_tiers.close_range_m = j.value("dt_cr", 40.0);
    n.distance_tiers.mid_range_m = j.value("dt_mr", 120.0);
    n.distance_tiers.close_min_hz = j.value("dt_chz", 40.0);
    n.distance_tiers.mid_min_hz = j.value("dt_mhz", 20.0);
    n.distance_tiers.far_min_hz = j.value("dt_fhz", 10.0);
    n.distance_tiers.hysteresis_m = j.value("dt_hys", 10.0);
    n.spatial_cell_size_m = j.value("cell", 45.0f);
    n.max_transition_history = j.value("mth", size_t{4096u});
    n.total_transitions_recorded = j.value("ttr", uint64_t{0});
    if (j.contains("actors") && j["actors"].is_array()) {
        for (const auto& aj : j["actors"]) {
            NpcLodActorCheckpoint a;
            a.profile.actor_id = EntityFromJson(aj.value("aid", nlohmann::json::object()));
            a.profile.base_rate_hz = aj.value("base", 40.0);
            if (aj.contains("tiers") && aj["tiers"].is_array()) {
                a.profile.allowed_tiers_hz = aj["tiers"].get<std::vector<double>>();
            }
            a.profile.ttc_promote_s = aj.value("ttp", 4.0);
            a.profile.ttc_demote_s = aj.value("ttd", 6.0);
            a.profile.closing_speed_promote_mps = aj.value("csp", 12.0);
            a.profile.distance_promote_m = aj.value("dp", 25.0);
            a.profile.distance_demote_m = aj.value("dd", 45.0);
            a.profile.min_dwell_time = RationalFromJson(aj.value("dwell", nlohmann::json::object()));
            a.profile.locked_tier = aj.value("lock", false);
            a.profile.is_static_parked = aj.value("park", false);
            a.profile.supports_handoff_reanchor = aj.value("reanch", true);
            a.current_rate_hz = aj.value("cur_hz", 40.0);
            a.last_transition_time = RationalFromJson(aj.value("ltt", nlohmann::json::object()));
            a.has_transitioned = aj.value("ht", false);
            n.actors.push_back(std::move(a));
        }
    }
    return n;
}

// --- TrafficManagerCheckpointState ---

nlohmann::json ToJson(const TrafficManagerCheckpointState& tm) {
    nlohmann::json actors = nlohmann::json::array();
    for (const auto& ac : tm.actors) {
        const auto& cfg = ac.config;
        const auto& st = ac.state;
        actors.push_back({
            {"cfg", {
                {"eid", ToJson(cfg.entity)},
                {"rid", cfg.road_id},
                {"lid", cfg.lane_id},
                {"s", SafeDouble(cfg.s_m)},
                {"lat", SafeDouble(cfg.lateral_offset_m)},
                {"v0_init", SafeDouble(cfg.initial_speed_mps)},
                {"len", SafeDouble(cfg.vehicle_length_m)},
                {"wid", SafeDouble(cfg.vehicle_width_m)},
                {"sig", cfg.respect_signals},
                {"junc", cfg.respect_junction_conflicts},
                {"slim", cfg.use_road_speed_limit},
                {"sscale", SafeDouble(cfg.speed_limit_scale)},
                {"idm", {
                    {"v0", SafeDouble(cfg.idm.desired_speed_mps)},
                    {"T", SafeDouble(cfg.idm.time_headway_s)},
                    {"s0", SafeDouble(cfg.idm.min_gap_m)},
                    {"a", SafeDouble(cfg.idm.max_accel_mps2)},
                    {"b", SafeDouble(cfg.idm.comfortable_decel_mps2)},
                    {"bmax", SafeDouble(cfg.idm.max_decel_mps2)},
                    {"delta", SafeDouble(cfg.idm.delta_exp)},
                }},
                {"mobil", {
                    {"en", cfg.mobil.enabled},
                    {"p", SafeDouble(cfg.mobil.politeness)},
                    {"bsafe", SafeDouble(cfg.mobil.safe_decel_mps2)},
                    {"ath", SafeDouble(cfg.mobil.accel_threshold_mps2)},
                    {"bias", SafeDouble(cfg.mobil.bias_right_mps2)},
                    {"dur", SafeDouble(cfg.mobil.lane_change_duration_s)},
                    {"cd", SafeDouble(cfg.mobil.cooldown_s)},
                    {"vmin", SafeDouble(cfg.mobil.min_speed_for_lc_mps)},
                }},
                {"route", cfg.route_road_ids},
            }},
            {"st", {
                {"eid", ToJson(st.entity)},
                {"rid", st.road_id},
                {"lsi", st.lane_section_index},
                {"lid", st.lane_id},
                {"s", SafeDouble(st.s_m)},
                {"lat", SafeDouble(st.lateral_offset_m)},
                {"spd", SafeDouble(st.speed_mps)},
                {"acc", SafeDouble(st.accel_mps2)},
                {"lc", st.lane_changing},
                {"slid", st.source_lane_id},
                {"tlid", st.target_lane_id},
                {"lcp", SafeDouble(st.lane_change_progress)},
                {"lcsl", SafeDouble(st.lane_change_start_lat_offset_m)},
                {"lcd", SafeDouble(st.lane_change_duration_s)},
                {"lccd", SafeDouble(st.lane_change_cooldown_s)},
                {"rcur", st.route_cursor},
                {"end", st.reached_road_end},
                {"wsig", st.waiting_at_signal},
                {"yjnc", st.yielding_at_junction},
                {"pose", ToJson(st.pose)},
                {"vel", ToJson(st.velocity)},
                {"avel", ToJson(st.acceleration)},
                {"angv", ToJson(st.angular_velocity)},
                {"lut", ToJson(st.last_update_time)},
            }},
            {"hms", ac.has_model_schedule},
            {"mp", ToJson(ac.model_period)},
            {"mlc", ToJson(ac.model_last_commit_time)},
            {"mnu", ToJson(ac.model_next_update_time)},
            {"mpu", ac.model_periodic_updates},
            {"mss", ac.model_split_steps},
        });
    }
    return {
        {"seed", tm.rng_seed},
        {"rstate", tm.rng_state},
        {"rcalls", tm.rng_calls},
        {"lst", ToJson(tm.last_step_time)},
        {"actors", std::move(actors)},
    };
}

TrafficManagerCheckpointState TrafficManagerFromJson(const nlohmann::json& j) {
    TrafficManagerCheckpointState tm;
    if (!j.is_object()) return tm;
    tm.rng_seed = j.value("seed", uint64_t{42});
    tm.rng_state = j.value("rstate", uint64_t{0});
    tm.rng_calls = j.value("rcalls", uint64_t{0});
    tm.last_step_time = RationalFromJson(j.value("lst", nlohmann::json::object()));
    if (j.contains("actors") && j["actors"].is_array()) {
        for (const auto& aj : j["actors"]) {
            TrafficActorCheckpoint ac;
            if (aj.contains("cfg") && aj["cfg"].is_object()) {
                const auto& cj = aj["cfg"];
                ac.config.entity = EntityFromJson(cj.value("eid", nlohmann::json::object()));
                ac.config.road_id = cj.value("rid", int64_t{0});
                ac.config.lane_id = cj.value("lid", int32_t{-1});
                ac.config.s_m = cj.value("s", 0.0);
                ac.config.lateral_offset_m = cj.value("lat", 0.0);
                ac.config.initial_speed_mps = cj.value("v0_init", 10.0);
                ac.config.vehicle_length_m = cj.value("len", 4.6);
                ac.config.vehicle_width_m = cj.value("wid", 1.9);
                ac.config.respect_signals = cj.value("sig", true);
                ac.config.respect_junction_conflicts = cj.value("junc", true);
                ac.config.use_road_speed_limit = cj.value("slim", true);
                ac.config.speed_limit_scale = cj.value("sscale", 1.0);
                if (cj.contains("idm") && cj["idm"].is_object()) {
                    const auto& ij = cj["idm"];
                    ac.config.idm.desired_speed_mps = ij.value("v0", 13.89);
                    ac.config.idm.time_headway_s = ij.value("T", 1.5);
                    ac.config.idm.min_gap_m = ij.value("s0", 2.5);
                    ac.config.idm.max_accel_mps2 = ij.value("a", 2.0);
                    ac.config.idm.comfortable_decel_mps2 = ij.value("b", 3.0);
                    ac.config.idm.max_decel_mps2 = ij.value("bmax", 8.0);
                    ac.config.idm.delta_exp = ij.value("delta", 4.0);
                }
                if (cj.contains("mobil") && cj["mobil"].is_object()) {
                    const auto& mj = cj["mobil"];
                    ac.config.mobil.enabled = mj.value("en", true);
                    ac.config.mobil.politeness = mj.value("p", 0.3);
                    ac.config.mobil.safe_decel_mps2 = mj.value("bsafe", 4.0);
                    ac.config.mobil.accel_threshold_mps2 = mj.value("ath", 0.35);
                    ac.config.mobil.bias_right_mps2 = mj.value("bias", 0.0);
                    ac.config.mobil.lane_change_duration_s = mj.value("dur", 2.5);
                    ac.config.mobil.cooldown_s = mj.value("cd", 4.0);
                    ac.config.mobil.min_speed_for_lc_mps = mj.value("vmin", 1.5);
                }
                if (cj.contains("route") && cj["route"].is_array()) {
                    ac.config.route_road_ids = cj["route"].get<std::vector<int64_t>>();
                }
            }
            if (aj.contains("st") && aj["st"].is_object()) {
                const auto& sj = aj["st"];
                ac.state.entity = EntityFromJson(sj.value("eid", nlohmann::json::object()));
                ac.state.road_id = sj.value("rid", int64_t{0});
                ac.state.lane_section_index = sj.value("lsi", int32_t{0});
                ac.state.lane_id = sj.value("lid", int32_t{-1});
                ac.state.s_m = sj.value("s", 0.0);
                ac.state.lateral_offset_m = sj.value("lat", 0.0);
                ac.state.speed_mps = sj.value("spd", 0.0);
                ac.state.accel_mps2 = sj.value("acc", 0.0);
                ac.state.lane_changing = sj.value("lc", false);
                ac.state.source_lane_id = sj.value("slid", int32_t{0});
                ac.state.target_lane_id = sj.value("tlid", int32_t{0});
                ac.state.lane_change_progress = sj.value("lcp", 0.0);
                ac.state.lane_change_start_lat_offset_m = sj.value("lcsl", 0.0);
                ac.state.lane_change_duration_s = sj.value("lcd", 2.5);
                ac.state.lane_change_cooldown_s = sj.value("lccd", 0.0);
                ac.state.route_cursor = sj.value("rcur", size_t{0});
                ac.state.reached_road_end = sj.value("end", false);
                ac.state.waiting_at_signal = sj.value("wsig", false);
                ac.state.yielding_at_junction = sj.value("yjnc", false);
                if (sj.contains("pose")) ac.state.pose = TransformFromJson(sj["pose"]);
                if (sj.contains("vel")) ac.state.velocity = Vec3fFromJson(sj["vel"]);
                if (sj.contains("avel")) ac.state.acceleration = Vec3fFromJson(sj["avel"]);
                if (sj.contains("angv")) ac.state.angular_velocity = Vec3fFromJson(sj["angv"]);
                ac.state.last_update_time = RationalFromJson(sj.value("lut", nlohmann::json::object()));
            }
            ac.has_model_schedule = aj.value("hms", false);
            ac.model_period = RationalFromJson(aj.value("mp", nlohmann::json::object()));
            ac.model_last_commit_time = RationalFromJson(aj.value("mlc", nlohmann::json::object()));
            ac.model_next_update_time = RationalFromJson(aj.value("mnu", nlohmann::json::object()));
            ac.model_periodic_updates = aj.value("mpu", uint64_t{0});
            ac.model_split_steps = aj.value("mss", uint64_t{0});
            tm.actors.push_back(std::move(ac));
        }
    }
    return tm;
}

// --- Parametric & Kinematic Motion Model Checkpoints ---

nlohmann::json ToJson(const ParametricMotionModelCheckpoint& pm) {
    nlohmann::json ls = nlohmann::json::array();
    for (const auto& s : pm.long_segments) {
        ls.push_back({{"t0", ToJson(s.t0)}, {"s0", SafeDouble(s.s0)},
                      {"v0", SafeDouble(s.v0)}, {"vt", SafeDouble(s.v_target)},
                      {"dur", SafeDouble(s.duration_s)}});
    }
    nlohmann::json lat = nlohmann::json::array();
    for (const auto& s : pm.lat_segments) {
        lat.push_back({{"t0", ToJson(s.t0)}, {"d0", SafeDouble(s.d0)},
                       {"dm", SafeDouble(s.delta_m)}, {"dur", SafeDouble(s.duration_s)}});
    }
    return {
        {"eid", ToJson(pm.entity)},
        {"bp", ToJson(pm.base_pos)},
        {"by", SafeDouble(pm.base_yaw)},
        {"ls", std::move(ls)},
        {"lat", std::move(lat)},
        {"p", ToJson(pm.period)},
        {"lc", ToJson(pm.last_commit_time)},
        {"nu", ToJson(pm.next_update_time)},
        {"pu", pm.periodic_updates},
        {"ss", pm.split_steps},
    };
}

ParametricMotionModelCheckpoint ParametricFromJson(const nlohmann::json& j) {
    ParametricMotionModelCheckpoint pm;
    if (!j.is_object()) return pm;
    pm.entity = EntityFromJson(j.value("eid", nlohmann::json::object()));
    if (j.contains("bp")) pm.base_pos = Vec3dFromJson(j["bp"]);
    pm.base_yaw = j.value("by", 0.0);
    if (j.contains("ls") && j["ls"].is_array()) {
        for (const auto& sj : j["ls"]) {
            pm.long_segments.push_back(ParametricLongSegmentCheckpoint{
                RationalFromJson(sj.value("t0", nlohmann::json::object())),
                sj.value("s0", 0.0), sj.value("v0", 0.0),
                sj.value("vt", 0.0), sj.value("dur", 0.0)});
        }
    }
    if (j.contains("lat") && j["lat"].is_array()) {
        for (const auto& sj : j["lat"]) {
            pm.lat_segments.push_back(ParametricLatSegmentCheckpoint{
                RationalFromJson(sj.value("t0", nlohmann::json::object())),
                sj.value("d0", 0.0), sj.value("dm", 0.0), sj.value("dur", 0.0)});
        }
    }
    pm.period = RationalFromJson(j.value("p", nlohmann::json::object()));
    pm.last_commit_time = RationalFromJson(j.value("lc", nlohmann::json::object()));
    pm.next_update_time = RationalFromJson(j.value("nu", nlohmann::json::object()));
    pm.periodic_updates = j.value("pu", uint64_t{0});
    pm.split_steps = j.value("ss", uint64_t{0});
    return pm;
}

nlohmann::json ToJson(const KinematicMotionModelCheckpoint& km) {
    return {
        {"eid", ToJson(km.entity)},
        {"pose", ToJson(km.pose)},
        {"yaw", SafeDouble(km.yaw_rad)},
        {"spd", SafeDouble(km.speed_mps)},
        {"tspd", SafeDouble(km.target_speed_mps)},
        {"lrem", SafeDouble(km.lateral_remaining_m)},
        {"lspd", SafeDouble(km.lateral_speed_mps)},
        {"vel", ToJson(km.velocity)},
        {"acc", ToJson(km.accel)},
        {"p", ToJson(km.period)},
        {"lc", ToJson(km.last_commit_time)},
        {"nu", ToJson(km.next_update_time)},
        {"nrg", ToJson(km.next_regular_grid_time)},
        {"ass", km.allow_split_step},
        {"pu", km.periodic_updates},
        {"ss", km.split_steps},
    };
}

KinematicMotionModelCheckpoint KinematicFromJson(const nlohmann::json& j) {
    KinematicMotionModelCheckpoint km;
    if (!j.is_object()) return km;
    km.entity = EntityFromJson(j.value("eid", nlohmann::json::object()));
    if (j.contains("pose")) km.pose = TransformFromJson(j["pose"]);
    km.yaw_rad = j.value("yaw", 0.0);
    km.speed_mps = j.value("spd", 0.0);
    km.target_speed_mps = j.value("tspd", 0.0);
    km.lateral_remaining_m = j.value("lrem", 0.0);
    km.lateral_speed_mps = j.value("lspd", 0.0);
    if (j.contains("vel")) km.velocity = Vec3fFromJson(j["vel"]);
    if (j.contains("acc")) km.accel = Vec3fFromJson(j["acc"]);
    km.period = RationalFromJson(j.value("p", nlohmann::json::object()));
    km.last_commit_time = RationalFromJson(j.value("lc", nlohmann::json::object()));
    km.next_update_time = RationalFromJson(j.value("nu", nlohmann::json::object()));
    km.next_regular_grid_time = RationalFromJson(j.value("nrg", nlohmann::json::object()));
    km.allow_split_step = j.value("ass", true);
    km.periodic_updates = j.value("pu", uint64_t{0});
    km.split_steps = j.value("ss", uint64_t{0});
    return km;
}

nlohmann::json ToJson(const DynamicSurfaceState& ws) {
    return {
        {"wet", SafeFloat(ws.wetness)},
        {"wf", SafeFloat(ws.water_film_thickness_mm)},
        {"cont", SafeFloat(ws.contaminants)},
        {"snow", SafeFloat(ws.snow_accumulation_mm)},
        {"temp", SafeFloat(ws.temperature_c)},
        {"ice", ws.icing},
        {"fog", SafeFloat(ws.fog_extinction_inv_m)},
        {"rain", SafeFloat(ws.rain_rate_mmph)},
    };
}

DynamicSurfaceState WeatherFromJson(const nlohmann::json& j) {
    DynamicSurfaceState ws;
    if (!j.is_object()) return ws;
    ws.wetness = j.value("wet", 0.0f);
    ws.water_film_thickness_mm = j.value("wf", 0.0f);
    ws.contaminants = j.value("cont", 0.0f);
    ws.snow_accumulation_mm = j.value("snow", 0.0f);
    ws.temperature_c = j.value("temp", 20.0f);
    ws.icing = j.value("ice", false);
    ws.fog_extinction_inv_m = j.value("fog", 0.0f);
    ws.rain_rate_mmph = j.value("rain", 0.0f);
    return ws;
}

nlohmann::json BuildCanonicalPayloadJson(const WorldCheckpoint& cp) {
    nlohmann::json j = {
        {"schema_version", cp.schema_version},
        {"run_batch", cp.run_batch},
        {"sim_time", ToJson(cp.sim_time)},
        {"state_version", cp.state_version},
        {"map_id", cp.map_id},
        {"road_version", cp.road_version},
    };
    if (cp.ego_four_wheel.has_value()) {
        j["ego_four_wheel"] = ToJson(*cp.ego_four_wheel);
    }
    if (cp.ego_fmi2.has_value()) {
        j["ego_fmi2"] = ToJson(*cp.ego_fmi2);
    }
    if (cp.ego_control.has_value()) {
        j["ego_control"] = ToJson(*cp.ego_control);
    }
    if (cp.scenario_executor.has_value()) {
        j["scenario_executor"] = ToJson(*cp.scenario_executor);
    }
    if (cp.npc_lod.has_value()) {
        j["npc_lod"] = ToJson(*cp.npc_lod);
    }
    if (cp.traffic_manager.has_value()) {
        j["traffic_manager"] = ToJson(*cp.traffic_manager);
    }
    if (!cp.parametric_models.empty()) {
        nlohmann::json arr = nlohmann::json::array();
        for (const auto& kv : cp.parametric_models) arr.push_back(ToJson(kv.second));
        j["parametric_models"] = std::move(arr);
    }
    if (!cp.kinematic_models.empty()) {
        nlohmann::json arr = nlohmann::json::array();
        for (const auto& kv : cp.kinematic_models) arr.push_back(ToJson(kv.second));
        j["kinematic_models"] = std::move(arr);
    }
    if (cp.weather_surface.has_value()) {
        j["weather_surface"] = ToJson(*cp.weather_surface);
    }
    if (!cp.scheduler_state.is_null()) {
        j["scheduler_state"] = cp.scheduler_state;
    }
    if (cp.legacy_fields.is_object() && !cp.legacy_fields.empty()) {
        j["legacy_fields"] = cp.legacy_fields;
    }
    return j;
}

}  // namespace

uint64_t WorldCheckpoint::ComputeDigest() const {
    const std::string canonical = BuildCanonicalPayloadJson(*this).dump();
    return Fnv1a64(reinterpret_cast<const uint8_t*>(canonical.data()), canonical.size());
}

nlohmann::json WorldCheckpoint::ToJsonObject() const {
    nlohmann::json j = BuildCanonicalPayloadJson(*this);
    const std::string canonical = j.dump();
    const uint64_t digest = Fnv1a64(reinterpret_cast<const uint8_t*>(canonical.data()), canonical.size());
    j["state_digest"] = digest;
    return j;
}

std::string WorldCheckpoint::ToJson() const {
    return ToJsonObject().dump(2);
}

std::optional<WorldCheckpoint> WorldCheckpoint::FromJsonObject(const nlohmann::json& j,
                                                               std::string* error_out) {
    try {
        if (!j.is_object()) {
            if (error_out) *error_out = "WorldCheckpoint JSON root must be an object";
            return std::nullopt;
        }
        WorldCheckpoint cp;
        cp.schema_version = j.value("schema_version", uint32_t{1});
        if (cp.schema_version != 1 && cp.schema_version != 2) {
            if (error_out) *error_out = "Unsupported WorldCheckpoint schema_version";
            return std::nullopt;
        }
        cp.run_batch = j.value("run_batch", RunBatchId{1});
        if (j.contains("sim_time")) cp.sim_time = RationalFromJson(j["sim_time"]);
        cp.state_version = j.value("state_version", uint64_t{0});
        cp.map_id = j.value("map_id", std::string());
        cp.road_version = j.value("road_version", uint32_t{1});

        if (j.contains("ego_four_wheel") && j["ego_four_wheel"].is_object()) {
            cp.ego_four_wheel = FourWheelFromJson(j["ego_four_wheel"]);
        }
        if (j.contains("ego_fmi2") && j["ego_fmi2"].is_object()) {
            cp.ego_fmi2 = Fmi2FromJson(j["ego_fmi2"]);
        }
        if (j.contains("ego_control") && j["ego_control"].is_object()) {
            cp.ego_control = VehicleControlFromJson(j["ego_control"]);
        }
        if (j.contains("scenario_executor") && j["scenario_executor"].is_object()) {
            cp.scenario_executor = ScenarioExecutorFromJson(j["scenario_executor"]);
        }
        if (j.contains("npc_lod") && j["npc_lod"].is_object()) {
            cp.npc_lod = NpcLodFromJson(j["npc_lod"]);
        }
        if (j.contains("traffic_manager") && j["traffic_manager"].is_object()) {
            cp.traffic_manager = TrafficManagerFromJson(j["traffic_manager"]);
        }
        if (j.contains("parametric_models") && j["parametric_models"].is_array()) {
            for (const auto& pj : j["parametric_models"]) {
                auto pm = ParametricFromJson(pj);
                if (pm.entity.IsValid()) cp.parametric_models[pm.entity] = std::move(pm);
            }
        }
        if (j.contains("kinematic_models") && j["kinematic_models"].is_array()) {
            for (const auto& kj : j["kinematic_models"]) {
                auto km = KinematicFromJson(kj);
                if (km.entity.IsValid()) cp.kinematic_models[km.entity] = std::move(km);
            }
        }
        if (j.contains("weather_surface") && j["weather_surface"].is_object()) {
            cp.weather_surface = WeatherFromJson(j["weather_surface"]);
        }
        if (j.contains("scheduler_state")) {
            cp.scheduler_state = j["scheduler_state"];
        }
        if (j.contains("legacy_fields") && j["legacy_fields"].is_object()) {
            cp.legacy_fields = j["legacy_fields"];
        }

        const uint64_t computed_digest = cp.ComputeDigest();
        if (j.contains("state_digest") && j["state_digest"].is_number_unsigned()) {
            const uint64_t stored_digest = j["state_digest"].get<uint64_t>();
            if (stored_digest != 0 && stored_digest != computed_digest) {
                if (error_out) *error_out = "WorldCheckpoint state_digest mismatch";
                return std::nullopt;
            }
            cp.state_digest = stored_digest;
        } else {
            cp.state_digest = computed_digest;
        }
        return cp;
    } catch (const std::exception& e) {
        if (error_out) *error_out = e.what();
        return std::nullopt;
    }
}

std::optional<WorldCheckpoint> WorldCheckpoint::FromJson(const std::string& json_str,
                                                         std::string* error_out) {
    try {
        nlohmann::json j = nlohmann::json::parse(json_str);
        return FromJsonObject(j, error_out);
    } catch (const std::exception& e) {
        if (error_out) *error_out = e.what();
        return std::nullopt;
    }
}

std::vector<uint8_t> WorldCheckpoint::ToBinary() const {
    const std::string payload = ToJsonObject().dump();
    std::vector<uint8_t> out;
    out.reserve(4 + 4 + 8 + payload.size() + 8);
    out.insert(out.end(), std::begin(kWorldCpMagic), std::end(kWorldCpMagic));
    AppendLe32(out, kWorldCpBinaryVer);
    AppendLe64(out, static_cast<uint64_t>(payload.size()));
    out.insert(out.end(), payload.begin(), payload.end());
    const uint64_t checksum =
        Fnv1a64(reinterpret_cast<const uint8_t*>(payload.data()), payload.size());
    AppendLe64(out, checksum);
    return out;
}

std::optional<WorldCheckpoint> WorldCheckpoint::FromBinary(const std::vector<uint8_t>& bytes,
                                                           std::string* error_out) {
    if (bytes.size() < 24) {
        if (error_out) *error_out = "WorldCheckpoint binary truncated";
        return std::nullopt;
    }
    if (std::memcmp(bytes.data(), kWorldCpMagic, 4) != 0) {
        if (error_out) *error_out = "Invalid WorldCheckpoint binary magic";
        return std::nullopt;
    }
    if (ReadLe32(bytes.data() + 4) != kWorldCpBinaryVer) {
        if (error_out) *error_out = "Unsupported WorldCheckpoint binary version";
        return std::nullopt;
    }
    const uint64_t payload_len = ReadLe64(bytes.data() + 8);
    if (bytes.size() != 16 + payload_len + 8) {
        if (error_out) *error_out = "WorldCheckpoint binary payload length mismatch";
        return std::nullopt;
    }
    const uint8_t* payload_ptr = bytes.data() + 16;
    const uint64_t expected_checksum = ReadLe64(payload_ptr + payload_len);
    const uint64_t actual_checksum = Fnv1a64(payload_ptr, static_cast<size_t>(payload_len));
    if (expected_checksum != actual_checksum) {
        if (error_out) *error_out = "WorldCheckpoint binary checksum mismatch";
        return std::nullopt;
    }
    std::string json_str(reinterpret_cast<const char*>(payload_ptr),
                         static_cast<size_t>(payload_len));
    return FromJson(json_str, error_out);
}

}  // namespace gs
