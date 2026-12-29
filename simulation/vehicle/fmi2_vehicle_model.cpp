#include "simulation/vehicle/fmi2_vehicle_model.hpp"

#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace fs = std::filesystem;

namespace gs {

namespace {

void Fmi2NoOpLogger(fmi2ComponentEnvironment /*env*/,
                    fmi2String /*instanceName*/,
                    fmi2Status /*status*/,
                    fmi2String /*category*/,
                    fmi2String /*message*/,
                    ...) {}

void* Fmi2Calloc(size_t nobj, size_t size) {
    return std::calloc(nobj, size);
}

void Fmi2Free(void* ptr) {
    std::free(ptr);
}

std::string ExtractXmlAttribute(const std::string& tag, const std::string& attr_name) {
    std::string pattern = attr_name + "=";
    size_t pos = 0;
    while ((pos = tag.find(pattern, pos)) != std::string::npos) {
        if (pos > 0 && !std::isspace(static_cast<unsigned char>(tag[pos - 1]))) {
            pos += pattern.size();
            continue;
        }
        size_t val_start = pos + pattern.size();
        if (val_start >= tag.size()) return {};
        char quote = tag[val_start];
        if (quote != '"' && quote != '\'') {
            pos = val_start;
            continue;
        }
        size_t val_end = tag.find(quote, val_start + 1);
        if (val_end == std::string::npos) return {};
        return tag.substr(val_start + 1, val_end - (val_start + 1));
    }
    return {};
}

bool ExtractZipArchive(const fs::path& zip_path, const fs::path& dst_dir, std::string* err_out) {
    // Use python3 stdlib zipfile (always available on Linux without extra dependencies).
    std::string cmd = "python3 -c \"import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])\" \"" +
                      zip_path.string() + "\" \"" + dst_dir.string() + "\" >/dev/null 2>&1";
    int rc = std::system(cmd.c_str());
    if (rc != 0) {
        if (err_out) *err_out = "Failed to extract .fmu archive: " + zip_path.string();
        return false;
    }
    return true;
}

template <typename FnPtr>
bool ResolveSymbol(void* handle,
                   const std::string& sym_name,
                   const std::string& prefix,
                   FnPtr* out,
                   std::string* err_out) {
    void* sym = nullptr;
    if (!prefix.empty()) {
        sym = ::dlsym(handle, (prefix + "_" + sym_name).c_str());
    }
    if (!sym) {
        sym = ::dlsym(handle, sym_name.c_str());
    }
    if (!sym) {
        if (err_out) *err_out = "Missing required FMI 2.0 symbol: " + sym_name;
        return false;
    }
    *out = reinterpret_cast<FnPtr>(sym);
    return true;
}

}  // namespace

bool Fmi2VehicleDynamicsModel::ParseModelDescriptionXml(const std::string& xml_content,
                                                        Fmi2ModelDescription* out,
                                                        std::string* err_out) {
    if (!out) {
        if (err_out) *err_out = "Null Fmi2ModelDescription pointer";
        return false;
    }

    Fmi2ModelDescription desc;
    size_t pos = 0;
    while (pos < xml_content.size()) {
        size_t lt = xml_content.find('<', pos);
        if (lt == std::string::npos) break;
        size_t gt = xml_content.find('>', lt + 1);
        if (gt == std::string::npos) break;

        std::string tag = xml_content.substr(lt + 1, gt - lt - 1);
        pos = gt + 1;

        if (tag.rfind("fmiModelDescription", 0) == 0) {
            desc.model_name = ExtractXmlAttribute(tag, "modelName");
            desc.guid = ExtractXmlAttribute(tag, "guid");
        } else if (tag.rfind("CoSimulation", 0) == 0) {
            std::string mi = ExtractXmlAttribute(tag, "modelIdentifier");
            if (!mi.empty()) desc.model_identifier = mi;
        } else if (tag.rfind("ScalarVariable", 0) == 0) {
            std::string name = ExtractXmlAttribute(tag, "name");
            std::string vr_str = ExtractXmlAttribute(tag, "valueReference");
            if (!name.empty() && !vr_str.empty()) {
                char* end_ptr = nullptr;
                unsigned long vr = std::strtoul(vr_str.c_str(), &end_ptr, 10);
                if (end_ptr != vr_str.c_str()) {
                    desc.name_to_vr[name] = static_cast<fmi2ValueReference>(vr);
                }
            }
        }
    }

    if (desc.model_name.empty() && desc.model_identifier.empty() && desc.name_to_vr.empty()) {
        if (err_out) *err_out = "Invalid or empty FMI 2.0 modelDescription.xml";
        return false;
    }

    *out = std::move(desc);
    return true;
}

Fmi2VehicleDynamicsModel::Fmi2VehicleDynamicsModel(EntityId vehicle_id,
                                                   const Fmi2VehicleConfig& config,
                                                   const Transform3f& initial_pose,
                                                   float initial_speed_mps)
    : config_(config),
      initial_pose_(initial_pose),
      initial_speed_mps_(initial_speed_mps) {
    state_.vehicle_id = vehicle_id;
    state_.pose_enu = initial_pose;
    Vec3f fwd = initial_pose.TransformDirection({1.0f, 0.0f, 0.0f}).Normalized();
    state_.velocity_enu = fwd * initial_speed_mps;
    state_.body_velocity_mps = {initial_speed_mps, 0.0f, 0.0f};
    state_.speed_mps = std::abs(initial_speed_mps);
    state_.is_stationary = state_.speed_mps < 1e-3f;
    state_.actual_gear = GearRequest::kDrive;

    state_.wheels.resize(4);
    float load = config_.mass_kg * 9.81f * 0.25f;
    float w0 = initial_speed_mps / std::max(0.1f, config_.wheel_radius_m);
    for (int i = 0; i < 4; ++i) {
        state_.wheels[i].axle_index = (i < 2) ? 0 : 1;
        state_.wheels[i].side = (i % 2 == 0) ? WheelSide::kLeft : WheelSide::kRight;
        state_.wheels[i].linear_speed_mps = initial_speed_mps;
        state_.wheels[i].angular_vel_radps = w0;
        state_.wheels[i].tire_load_n = load;
        state_.wheels[i].grounded = true;
    }
}

Fmi2VehicleDynamicsModel::~Fmi2VehicleDynamicsModel() {
    Shutdown();
}

bool Fmi2VehicleDynamicsModel::ResolveLibraryPath(std::string* so_path_out,
                                                  std::string* resource_uri_out,
                                                  std::string* err_out) {
    fs::path input_path(config_.fmu_or_so_path);
    if (!fs::exists(input_path)) {
        if (err_out) *err_out = "FMU or shared library path does not exist: " + config_.fmu_or_so_path;
        return false;
    }

    // Case 1: Direct Linux .so file
    if (fs::is_regular_file(input_path) && input_path.extension() == ".so") {
        *so_path_out = fs::canonical(input_path).string();
        *resource_uri_out = "file://" + fs::canonical(input_path.parent_path()).string();
        if (model_name_.empty()) {
            model_name_ = input_path.stem().string();
        }
        return true;
    }

    // Case 2: Zipped .fmu file -> extract to scoped temporary directory
    fs::path fmu_root = input_path;
    if (fs::is_regular_file(input_path)) {
        std::string tmpl = (fs::temp_directory_path() / "gs_fmu_XXXXXX").string();
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char* dir = ::mkdtemp(buf.data());
        if (!dir) {
            if (err_out) *err_out = "mkdtemp failed for .fmu extraction";
            return false;
        }
        temp_extract_dir_ = dir;
        fmu_root = fs::path(dir);
        if (!ExtractZipArchive(input_path, fmu_root, err_out)) {
            return false;
        }
    }

    // Case 3: Unpacked .fmu directory with modelDescription.xml + binaries/linux64/*.so
    fs::path xml_path = fmu_root / "modelDescription.xml";
    std::string model_id;
    if (fs::exists(xml_path)) {
        std::ifstream ifs(xml_path);
        std::ostringstream ss;
        ss << ifs.rdbuf();
        Fmi2ModelDescription desc;
        if (!ParseModelDescriptionXml(ss.str(), &desc, err_out)) {
            return false;
        }
        if (!desc.guid.empty()) config_.guid = desc.guid;
        if (!desc.model_name.empty()) model_name_ = desc.model_name;
        model_id = desc.model_identifier;

        auto map_vr = [&](const std::string& name, fmi2ValueReference* dst) {
            auto it = desc.name_to_vr.find(name);
            if (it != desc.name_to_vr.end()) *dst = it->second;
        };
        map_vr("throttle", &config_.vr_map.vr_throttle);
        map_vr("brake", &config_.vr_map.vr_brake);
        map_vr("steer_rad", &config_.vr_map.vr_steer_rad);
        map_vr("road_mu", &config_.vr_map.vr_road_mu);
        map_vr("x", &config_.vr_map.vr_x);
        map_vr("y", &config_.vr_map.vr_y);
        map_vr("z", &config_.vr_map.vr_z);
        map_vr("yaw", &config_.vr_map.vr_yaw);
        map_vr("pitch", &config_.vr_map.vr_pitch);
        map_vr("roll", &config_.vr_map.vr_roll);
        map_vr("vx", &config_.vr_map.vr_vx);
        map_vr("vy", &config_.vr_map.vr_vy);
        map_vr("yaw_rate", &config_.vr_map.vr_yaw_rate);
    }

    // Locate Linux x86_64 binary
    fs::path bin_dir = fmu_root / "binaries" / "linux64";
    if (!fs::exists(bin_dir)) {
        bin_dir = fmu_root / "binaries" / "x86_64-linux";
    }
    fs::path so_candidate;
    if (!model_id.empty()) {
        fs::path p1 = bin_dir / (model_id + ".so");
        fs::path p2 = bin_dir / ("lib" + model_id + ".so");
        if (fs::exists(p1)) so_candidate = p1;
        else if (fs::exists(p2)) so_candidate = p2;
    }
    if (so_candidate.empty() && fs::exists(bin_dir)) {
        for (const auto& entry : fs::directory_iterator(bin_dir)) {
            if (entry.is_regular_file() && entry.path().extension() == ".so") {
                so_candidate = entry.path();
                break;
            }
        }
    }
    if (so_candidate.empty()) {
        if (err_out) *err_out = "Unable to locate Linux x86_64 .so binary in FMU: " + fmu_root.string();
        return false;
    }

    *so_path_out = fs::canonical(so_candidate).string();
    *resource_uri_out = "file://" + fs::canonical(fmu_root).string() + "/resources";
    return true;
}

bool Fmi2VehicleDynamicsModel::Initialize(std::string* err_out) {
    if (initialized_) return true;

    std::string so_path;
    std::string resource_uri;
    if (!ResolveLibraryPath(&so_path, &resource_uri, err_out)) {
        return false;
    }

    dl_handle_ = ::dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!dl_handle_) {
        const char* dl_err = ::dlerror();
        if (err_out) {
            *err_out = "dlopen failed for '" + so_path + "': " + (dl_err ? dl_err : "unknown");
        }
        return false;
    }

    // Resolve standard FMI 2.0 Co-Simulation entry points
    const std::string prefix = "";
    if (!ResolveSymbol(dl_handle_, "fmi2Instantiate", prefix, &fn_instantiate_, err_out) ||
        !ResolveSymbol(dl_handle_, "fmi2SetupExperiment", prefix, &fn_setup_experiment_, err_out) ||
        !ResolveSymbol(dl_handle_, "fmi2EnterInitializationMode", prefix, &fn_enter_init_, err_out) ||
        !ResolveSymbol(dl_handle_, "fmi2ExitInitializationMode", prefix, &fn_exit_init_, err_out) ||
        !ResolveSymbol(dl_handle_, "fmi2SetReal", prefix, &fn_set_real_, err_out) ||
        !ResolveSymbol(dl_handle_, "fmi2GetReal", prefix, &fn_get_real_, err_out) ||
        !ResolveSymbol(dl_handle_, "fmi2DoStep", prefix, &fn_do_step_, err_out) ||
        !ResolveSymbol(dl_handle_, "fmi2Terminate", prefix, &fn_terminate_, err_out) ||
        !ResolveSymbol(dl_handle_, "fmi2FreeInstance", prefix, &fn_free_instance_, err_out)) {
        Shutdown();
        return false;
    }
    fn_reset_ = reinterpret_cast<fmi2ResetTYPE>(::dlsym(dl_handle_, "fmi2Reset"));

    callbacks_.logger = &Fmi2NoOpLogger;
    callbacks_.allocateMemory = &Fmi2Calloc;
    callbacks_.freeMemory = &Fmi2Free;
    callbacks_.stepFinished = nullptr;
    callbacks_.componentEnvironment = nullptr;

    component_ = fn_instantiate_(
        config_.instance_name.c_str(),
        fmi2CoSimulation,
        config_.guid.c_str(),
        resource_uri.c_str(),
        &callbacks_,
        fmi2False,
        fmi2False);
    if (!component_) {
        if (err_out) *err_out = "fmi2Instantiate returned nullptr";
        Shutdown();
        return false;
    }

    if (fn_setup_experiment_(component_, fmi2False, 0.0, config_.start_time_s, fmi2False, 0.0) !=
        fmi2OK) {
        if (err_out) *err_out = "fmi2SetupExperiment failed";
        Shutdown();
        return false;
    }

    if (fn_enter_init_(component_) != fmi2OK) {
        if (err_out) *err_out = "fmi2EnterInitializationMode failed";
        Shutdown();
        return false;
    }

    // Seed initial pose/speed and road friction into FMU during initialization mode.
    Vec3f fwd = initial_pose_.TransformDirection({1.0f, 0.0f, 0.0f});
    double init_yaw = std::atan2(static_cast<double>(fwd.y), static_cast<double>(fwd.x));
    const fmi2ValueReference init_vrs[6] = {
        config_.vr_map.vr_x,
        config_.vr_map.vr_y,
        config_.vr_map.vr_z,
        config_.vr_map.vr_yaw,
        config_.vr_map.vr_vx,
        config_.vr_map.vr_road_mu,
    };
    const fmi2Real init_vals[6] = {
        static_cast<fmi2Real>(initial_pose_.translation.x),
        static_cast<fmi2Real>(initial_pose_.translation.y),
        static_cast<fmi2Real>(initial_pose_.translation.z),
        init_yaw,
        static_cast<fmi2Real>(initial_speed_mps_),
        static_cast<fmi2Real>(road_mu_),
    };
    // Best-effort initial state seeding (some FMUs mark outputs read-only during init).
    (void)fn_set_real_(component_, init_vrs, 6, init_vals);

    if (fn_exit_init_(component_) != fmi2OK) {
        if (err_out) *err_out = "fmi2ExitInitializationMode failed";
        Shutdown();
        return false;
    }

    initialized_ = true;
    terminated_ = false;
    return true;
}

void Fmi2VehicleDynamicsModel::Shutdown() {
    if (component_) {
        if (initialized_ && !terminated_ && fn_terminate_) {
            (void)fn_terminate_(component_);
            terminated_ = true;
        }
        if (fn_free_instance_) {
            fn_free_instance_(component_);
        }
        component_ = nullptr;
    }
    initialized_ = false;
    if (dl_handle_) {
        ::dlclose(dl_handle_);
        dl_handle_ = nullptr;
    }
    if (!temp_extract_dir_.empty()) {
        std::error_code ec;
        fs::remove_all(temp_extract_dir_, ec);
        temp_extract_dir_.clear();
    }
}

MotionSegment Fmi2VehicleDynamicsModel::Step(RationalTime t_start,
                                             RationalTime t_end,
                                             const LatchedDomainValues& latched,
                                             VehicleControlManager* /*control_mgr*/) {
    const double t0 = t_start.ToSecondsDouble();
    const double dt = std::max(0.0, (t_end - t_start).ToSecondsDouble());
    const Transform3f pose_start = state_.pose_enu;
    const Vec3f vel_start = state_.velocity_enu;

    if (!initialized_ || !component_) {
        MotionSegment seg;
        seg.entity = state_.vehicle_id;
        seg.t_start = t_start;
        seg.t_end = t_end;
        seg.pose_start = pose_start;
        seg.pose_end = pose_start;
        seg.vel_start = vel_start;
        seg.vel_end = vel_start;
        return seg;
    }

    // 1. Translate LatchedDomainValues into standard FMI 2.0 real inputs.
    double throttle = 0.0;
    double brake = 0.0;
    double steer_rad = 0.0;

    if (latched.has_lateral) {
        switch (latched.lateral_mode) {
            case LateralMode::kFrontWheelAngleRad:
                steer_rad = latched.lateral_value;
                break;
            case LateralMode::kSteeringWheelAngleRad:
                steer_rad = latched.lateral_value / std::max(1.0f, config_.steering_ratio);
                break;
            case LateralMode::kCurvatureInvM:
                steer_rad = std::atan(2.8 * latched.lateral_value);
                break;
            case LateralMode::kNone:
                break;
        }
    }

    if (latched.link_loss_stop_active) {
        throttle = 0.0;
        brake = 0.75;
    } else if (latched.has_longitudinal) {
        if (latched.longitudinal_mode == LongitudinalMode::kThrottleBrakePedal) {
            throttle = std::clamp(static_cast<double>(latched.throttle), 0.0, 1.0);
            brake = std::clamp(static_cast<double>(latched.brake), 0.0, 1.0);
        } else if (latched.longitudinal_mode == LongitudinalMode::kTargetAccelMps2) {
            if (latched.target_accel_mps2 >= 0.0f) {
                throttle = std::clamp(static_cast<double>(latched.target_accel_mps2) / 5.0, 0.0, 1.0);
            } else {
                brake = std::clamp(-static_cast<double>(latched.target_accel_mps2) / 9.0, 0.0, 1.0);
            }
        }
    }

    const fmi2ValueReference in_vrs[4] = {
        config_.vr_map.vr_throttle,
        config_.vr_map.vr_brake,
        config_.vr_map.vr_steer_rad,
        config_.vr_map.vr_road_mu,
    };
    const fmi2Real in_vals[4] = {throttle, brake, steer_rad, static_cast<double>(road_mu_)};
    (void)fn_set_real_(component_, in_vrs, 4, in_vals);

    // 2. Step the FMU deterministically over exact [t0, t0 + dt].
    if (dt > 0.0) {
        (void)fn_do_step_(component_, t0, dt, fmi2True);
    }

    // 3. Read outputs from FMU.
    const fmi2ValueReference out_vrs[9] = {
        config_.vr_map.vr_x,
        config_.vr_map.vr_y,
        config_.vr_map.vr_z,
        config_.vr_map.vr_yaw,
        config_.vr_map.vr_pitch,
        config_.vr_map.vr_roll,
        config_.vr_map.vr_vx,
        config_.vr_map.vr_vy,
        config_.vr_map.vr_yaw_rate,
    };
    fmi2Real out_vals[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    (void)fn_get_real_(component_, out_vrs, 9, out_vals);

    const double x = out_vals[0];
    const double y = out_vals[1];
    const double z = out_vals[2];
    const double yaw = out_vals[3];
    const double pitch = out_vals[4];
    const double roll = out_vals[5];
    const double vx = out_vals[6];
    const double vy = out_vals[7];
    const double yaw_rate = out_vals[8];

    Transform3f pose_end;
    pose_end.translation = {static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)};
    pose_end.rotation = Quatf::FromEulerZYX(
        static_cast<float>(roll), static_cast<float>(pitch), static_cast<float>(yaw));

    const double cy = std::cos(yaw);
    const double sy = std::sin(yaw);
    Vec3f vel_end{
        static_cast<float>(vx * cy - vy * sy),
        static_cast<float>(vx * sy + vy * cy),
        0.0f,
    };
    Vec3f accel_enu = (dt > 1e-9) ? ((vel_end - vel_start) / static_cast<float>(dt)) : Vec3f{};

    state_.sim_time = t_end;
    state_.pose_enu = pose_end;
    state_.velocity_enu = vel_end;
    state_.acceleration_enu = accel_enu;
    state_.body_velocity_mps = {static_cast<float>(vx), static_cast<float>(vy), 0.0f};
    state_.body_accel_mps2 = {
        static_cast<float>(accel_enu.x * cy + accel_enu.y * sy),
        static_cast<float>(-accel_enu.x * sy + accel_enu.y * cy),
        0.0f,
    };
    state_.angular_velocity_radps = {0.0f, 0.0f, static_cast<float>(yaw_rate)};
    state_.speed_mps = static_cast<float>(std::hypot(vx, vy));
    state_.is_stationary = state_.speed_mps < 1e-3f;
    state_.odometer_m += std::hypot(vx, vy) * dt;

    state_.front_axle_angle_rad = static_cast<float>(steer_rad);
    state_.steering_wheel_angle_rad = static_cast<float>(steer_rad * config_.steering_ratio);
    state_.throttle_pedal = static_cast<float>(throttle);
    state_.brake_pedal = static_cast<float>(brake);

    float d_wheel = static_cast<float>((vx * dt) / std::max(0.1f, config_.wheel_radius_m));
    state_.cumulative_wheel_angle_rad += d_wheel;
    for (auto& w : state_.wheels) {
        w.linear_speed_mps = static_cast<float>(vx);
        w.angular_vel_radps = static_cast<float>(vx / std::max(0.1f, config_.wheel_radius_m));
        w.cumulative_angle_rad = state_.cumulative_wheel_angle_rad;
        w.steer_angle_rad = (w.axle_index == 0) ? static_cast<float>(steer_rad) : 0.0f;
    }

    if (latched.has_lighting) {
        state_.commanded_lighting_mask = latched.lighting_mask;
    }
    uint32_t actual_lights = state_.commanded_lighting_mask & LightingMask::kAllDriverControllable;
    if (brake > 0.05) actual_lights |= LightingMask::kBrakeLight;
    state_.actual_lighting_mask = actual_lights;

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

void Fmi2VehicleDynamicsModel::SetWheelFault(size_t wheel_index, bool fault) {
    if (wheel_index < state_.wheels.size()) {
        state_.wheels[wheel_index].fault = fault;
    }
}

}  // namespace gs
