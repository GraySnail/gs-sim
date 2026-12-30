#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "engine/core/math/geo_coord.hpp"
#include "engine/core/math/math_types.hpp"
#include "interfaces/network/wire_protocol.hpp"
#include "interfaces/viz/mcap_writer.hpp"

namespace gs {
namespace viz {

// ============================================================================
// Quaternion / Orientation Helpers & Ego Pose Tracker (Zero atan2(0,0) Snap)
// ============================================================================

inline double NormalizeAngleRad(double a) {
    while (a > kPiD) a -= 2.0 * kPiD;
    while (a <= -kPiD) a += 2.0 * kPiD;
    return a;
}

inline double ExtractYawFromQuat(double qx, double qy, double qz, double qw) {
    const double siny_cosp = 2.0 * (qw * qz + qx * qy);
    const double cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz);
    return std::atan2(siny_cosp, cosy_cosp);
}

// Compute a unit quaternion rotating local +X axis onto direction (dx, dy, dz).
inline std::array<double, 4> DirectionToArrowQuat(double dx, double dy, double dz) {
    const double len = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (len < 1e-9) {
        return {0.0, 0.0, 0.0, 1.0};
    }
    const double ux = dx / len;
    const double uy = dy / len;
    const double uz = dz / len;

    // Dot product with +X (1, 0, 0) is ux.
    if (ux > 0.999999) {
        return {0.0, 0.0, 0.0, 1.0};
    }
    if (ux < -0.999999) {
        // 180 deg rotation around +Z axis maps +X -> -X.
        return {0.0, 0.0, 1.0, 0.0};
    }
    // Cross(+X, u) = (0, -uz, uy), w = 1 + dot(+X, u) = 1 + ux.
    const double qx = 0.0;
    const double qy = -uz;
    const double qz = uy;
    const double qw = 1.0 + ux;
    const double norm = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
    return {qx / norm, qy / norm, qz / norm, qw / norm};
}

// Maintains true Ego 3D pose quaternion (map -> base_link) without snapping to 0 when
// stationary or flipping 180 deg when reversing.
class EgoPoseOrientationTracker {
public:
    void Reset() {
        qx_ = 0.0;
        qy_ = 0.0;
        qz_ = 0.0;
        qw_ = 1.0;
        yaw_rad_ = 0.0;
        has_valid_heading_ = false;
    }

    // Authoritative 3D quaternion update (e.g., from GroundTruth Ego box or full pose).
    void UpdateFromQuaternion(double qx, double qy, double qz, double qw) {
        const double n = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
        if (!std::isfinite(n) || n < 1e-6) {
            return;
        }
        qx_ = qx / n;
        qy_ = qy / n;
        qz_ = qz / n;
        qw_ = qw / n;
        yaw_rad_ = ExtractYawFromQuat(qx_, qy_, qz_, qw_);
        has_valid_heading_ = true;
    }

    // Authoritative Euler ZYX update (roll, pitch, yaw in radians).
    void UpdateFromEulerZYX(double roll_rad, double pitch_rad, double yaw_rad) {
        const Quatf q = Quatf::FromEulerZYX(static_cast<float>(roll_rad),
                                            static_cast<float>(pitch_rad),
                                            static_cast<float>(yaw_rad));
        qx_ = q.x;
        qy_ = q.y;
        qz_ = q.z;
        qw_ = q.w;
        yaw_rad_ = NormalizeAngleRad(yaw_rad);
        has_valid_heading_ = true;
    }

    // Fallback kinematic update when full 3D pose quaternion is unavailable.
    // Preserves last heading when stationary (speed <= 0.15 m/s) and handles reverse gear
    // or backward velocity without flipping heading by 180 degrees.
    void UpdateFromKinematics(double vx,
                              double vy,
                              double /*vz*/,
                              bool is_reversing,
                              double dt_s = 0.0,
                              bool has_gyro_z = false,
                              double gyro_z_radps = 0.0) {
        if (has_gyro_z && dt_s > 0.0 && std::isfinite(gyro_z_radps)) {
            yaw_rad_ = NormalizeAngleRad(yaw_rad_ + gyro_z_radps * dt_s);
            const Quatf q = Quatf::FromEulerZYX(0.0f, 0.0f, static_cast<float>(yaw_rad_));
            qx_ = q.x;
            qy_ = q.y;
            qz_ = q.z;
            qw_ = q.w;
            has_valid_heading_ = true;
            return;
        }

        const double speed_xy = std::hypot(vx, vy);
        if (speed_xy <= 0.15) {
            // Stationary / creeping: preserve last valid heading (never snap to 0!).
            return;
        }

        double heading = std::atan2(vy, vx);
        if (is_reversing) {
            heading = NormalizeAngleRad(heading + kPiD);
        } else if (has_valid_heading_) {
            // Detect reverse motion even when gear telemetry is unavailable.
            const double fwd_dot = std::cos(yaw_rad_) * vx + std::sin(yaw_rad_) * vy;
            if (fwd_dot < -0.5 * speed_xy) {
                heading = NormalizeAngleRad(heading + kPiD);
            }
        }

        yaw_rad_ = heading;
        const Quatf q = Quatf::FromEulerZYX(0.0f, 0.0f, static_cast<float>(yaw_rad_));
        qx_ = q.x;
        qy_ = q.y;
        qz_ = q.z;
        qw_ = q.w;
        has_valid_heading_ = true;
    }

    double Qx() const { return qx_; }
    double Qy() const { return qy_; }
    double Qz() const { return qz_; }
    double Qw() const { return qw_; }
    double YawRad() const { return yaw_rad_; }
    bool HasValidHeading() const { return has_valid_heading_; }

private:
    double qx_ = 0.0;
    double qy_ = 0.0;
    double qz_ = 0.0;
    double qw_ = 1.0;
    double yaw_rad_ = 0.0;
    bool has_valid_heading_ = false;
};

// ============================================================================
// Calibrated Sensor Extrinsics & CameraCalibration Registry
// ============================================================================

enum class VizSensorType : uint8_t {
    kUnknown = 0,
    kCamera = 1,
    kLidar = 2,
    kRadar = 3,
    kImu = 4,
    kGnss = 5,
};

struct SensorCalibrationInfo {
    std::string sensor_id;
    VizSensorType type = VizSensorType::kUnknown;
    std::string calibration_ref;
    std::string projection = "pinhole";  // "pinhole", "fisheye", "brown_conrady"

    // Mount extrinsics T_base_link_sensor (for cameras, optical frame: +X right, +Y down, +Z fwd).
    double tx = 0.0;
    double ty = 0.0;
    double tz = 0.0;
    double qx = 0.0;
    double qy = 0.0;
    double qz = 0.0;
    double qw = 1.0;
    bool has_explicit_extrinsics = false;

    // Reference intrinsics (scaled automatically if runtime render_scale changes width/height).
    uint32_t nominal_width = 1920u;
    uint32_t nominal_height = 1080u;
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    std::string distortion_model = "plumb_bob";
    std::vector<double> d = {0.0, 0.0, 0.0, 0.0, 0.0};
};

namespace detail {

inline std::string ToLowerCopy(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

inline std::string TrimCopy(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

inline std::string StripYamlCommentAndQuotes(const std::string& raw) {
    const size_t hash = raw.find('#');
    std::string s = TrimCopy(hash == std::string::npos ? raw : raw.substr(0, hash));
    if (s.size() >= 2u && ((s.front() == '"' && s.back() == '"') ||
                           (s.front() == '\'' && s.back() == '\''))) {
        s = s.substr(1u, s.size() - 2u);
    }
    return s;
}

inline void ApplyDefaultSensorCalibration(SensorCalibrationInfo* info) {
    if (!info) return;
    const std::string id_l = ToLowerCopy(info->sensor_id);
    const std::string cal_l = ToLowerCopy(info->calibration_ref);
    const std::string proj_l = ToLowerCopy(info->projection);

    if (info->type == VizSensorType::kCamera) {
        if (!info->has_explicit_extrinsics) {
            Transform3f mount{};
            if (cal_l.find("rear") != std::string::npos || id_l.find("rear") != std::string::npos) {
                mount = MakeForwardCameraExtrinsics({-2.05f, 0.0f, 1.25f}, kPiF, -0.05f, 0.0f);
            } else if (cal_l.find("left") != std::string::npos ||
                       id_l.find("left") != std::string::npos) {
                mount = MakeForwardCameraExtrinsics({0.3f, 0.95f, 1.35f}, 0.5f * kPiF, -0.08f, 0.0f);
            } else if (cal_l.find("right") != std::string::npos ||
                       id_l.find("right") != std::string::npos) {
                mount = MakeForwardCameraExtrinsics({0.3f, -0.95f, 1.35f}, -0.5f * kPiF, -0.08f, 0.0f);
            } else {
                mount = MakeForwardCameraExtrinsics({1.55f, 0.0f, 1.50f}, 0.0f, -0.03f, 0.0f);
            }
            info->tx = mount.translation.x;
            info->ty = mount.translation.y;
            info->tz = mount.translation.z;
            info->qx = mount.rotation.x;
            info->qy = mount.rotation.y;
            info->qz = mount.rotation.z;
            info->qw = mount.rotation.w;
        }

        const bool is_fisheye =
            (proj_l == "fisheye" || proj_l == "kannala_brandt" ||
             cal_l.find("fisheye") != std::string::npos ||
             id_l.find("fisheye") != std::string::npos);
        const bool is_brown =
            (proj_l == "brown_conrady" || proj_l == "brown");

        if (is_fisheye) {
            info->distortion_model = "equidistant";
            if (info->nominal_width == 0u) info->nominal_width = 1280u;
            if (info->nominal_height == 0u) info->nominal_height = 1080u;
            if (info->fx <= 0.0) info->fx = 325.0;
            if (info->fy <= 0.0) info->fy = 325.0;
            info->d = {-0.02, 0.004, 0.0, 0.0};
        } else if (is_brown) {
            info->distortion_model = "plumb_bob";
            if (info->nominal_width == 0u) info->nominal_width = 1920u;
            if (info->nominal_height == 0u) info->nominal_height = 1080u;
            if (info->fx <= 0.0) info->fx = 960.0;
            if (info->fy <= 0.0) info->fy = 960.0;
            info->d = {-0.05, 0.0, 0.0, 0.0, 0.0};
        } else {
            info->distortion_model = "plumb_bob";
            if (info->nominal_width == 0u) info->nominal_width = 1920u;
            if (info->nominal_height == 0u) info->nominal_height = 1080u;
            if (info->fx <= 0.0) info->fx = 960.0;
            if (info->fy <= 0.0) info->fy = 960.0;
            info->d = {0.0, 0.0, 0.0, 0.0, 0.0};
        }
    } else if (info->type == VizSensorType::kLidar) {
        if (!info->has_explicit_extrinsics) {
            if (id_l.find("front") != std::string::npos) {
                info->tx = 2.15; info->ty = 0.0; info->tz = 0.65;
            } else if (id_l.find("left") != std::string::npos) {
                info->tx = 0.4; info->ty = 0.95; info->tz = 1.45;
            } else if (id_l.find("right") != std::string::npos) {
                info->tx = 0.4; info->ty = -0.95; info->tz = 1.45;
            } else {
                // Roof LiDAR mount matching SimEngineApp::SetupSensors
                info->tx = 0.0; info->ty = 0.0; info->tz = 2.05;
            }
            info->qx = 0.0; info->qy = 0.0; info->qz = 0.0; info->qw = 1.0;
        }
    } else if (info->type == VizSensorType::kRadar) {
        if (!info->has_explicit_extrinsics) {
            if (id_l.find("rear") != std::string::npos) {
                const Quatf q = Quatf::FromEulerZYX(0.0f, 0.0f, kPiF);
                info->tx = -2.2; info->ty = 0.0; info->tz = 0.6;
                info->qx = q.x; info->qy = q.y; info->qz = q.z; info->qw = q.w;
            } else {
                // Front radar mount matching SimEngineApp::SetupSensors
                info->tx = 2.3; info->ty = 0.0; info->tz = 0.6;
                info->qx = 0.0; info->qy = 0.0; info->qz = 0.0; info->qw = 1.0;
            }
        }
    } else if (info->type == VizSensorType::kImu) {
        if (!info->has_explicit_extrinsics) {
            info->tx = 0.2; info->ty = 0.0; info->tz = 0.5;
            info->qx = 0.0; info->qy = 0.0; info->qz = 0.0; info->qw = 1.0;
        }
    } else if (info->type == VizSensorType::kGnss) {
        if (!info->has_explicit_extrinsics) {
            info->tx = 0.0; info->ty = 0.0; info->tz = 1.85;
            info->qx = 0.0; info->qy = 0.0; info->qz = 0.0; info->qw = 1.0;
        }
    }
}

}  // namespace detail

class SensorCalibrationRegistry {
public:
    void RegisterOrUpdate(const std::string& sensor_id,
                          VizSensorType type,
                          uint32_t width = 0,
                          uint32_t height = 0,
                          const std::string& calibration_ref = "",
                          const std::string& projection = "") {
        if (sensor_id.empty()) return;
        auto& entry = sensors_[sensor_id];
        entry.sensor_id = sensor_id;
        if (type != VizSensorType::kUnknown) {
            entry.type = type;
        }
        if (!calibration_ref.empty()) {
            entry.calibration_ref = calibration_ref;
        }
        if (!projection.empty()) {
            entry.projection = projection;
        }
        if (width > 0u && entry.nominal_width == 0u) {
            entry.nominal_width = width;
        }
        if (height > 0u && entry.nominal_height == 0u) {
            entry.nominal_height = height;
        }
        detail::ApplyDefaultSensorCalibration(&entry);
    }

    void SetExplicitExtrinsics(const std::string& sensor_id,
                               VizSensorType type,
                               double tx,
                               double ty,
                               double tz,
                               double qx,
                               double qy,
                               double qz,
                               double qw) {
        if (sensor_id.empty()) return;
        auto& entry = sensors_[sensor_id];
        entry.sensor_id = sensor_id;
        entry.type = type;
        entry.tx = tx;
        entry.ty = ty;
        entry.tz = tz;
        entry.qx = qx;
        entry.qy = qy;
        entry.qz = qz;
        entry.qw = qw;
        entry.has_explicit_extrinsics = true;
        detail::ApplyDefaultSensorCalibration(&entry);
    }

    // Best-effort lightweight YAML loader supporting run.yaml -> rig.yaml -> sensors.yaml
    // or a direct sensors.yaml path, with zero external YAML library dependencies.
    bool LoadFromConfigPath(const std::string& config_path) {
        if (config_path.empty()) return false;
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path p(config_path);
        if (!fs::is_regular_file(p, ec)) return false;

        auto read_key_from_yaml = [](const fs::path& file, const std::string& target_key) -> std::string {
            std::ifstream in(file);
            if (!in.is_open()) return {};
            std::string line;
            while (std::getline(in, line)) {
                const size_t colon = line.find(':');
                if (colon == std::string::npos) continue;
                const std::string k = detail::TrimCopy(line.substr(0, colon));
                if (k == target_key) {
                    return detail::StripYamlCommentAndQuotes(line.substr(colon + 1u));
                }
            }
            return {};
        };

        fs::path sensors_file = p;
        const std::string rig_rel = read_key_from_yaml(p, "rig_config");
        if (!rig_rel.empty()) {
            const fs::path rig_file = p.parent_path() / rig_rel;
            const std::string sens_rel = read_key_from_yaml(rig_file, "sensor_config");
            if (!sens_rel.empty()) {
                sensors_file = rig_file.parent_path() / sens_rel;
            }
        } else {
            const std::string sens_rel = read_key_from_yaml(p, "sensor_config");
            if (!sens_rel.empty()) {
                sensors_file = p.parent_path() / sens_rel;
            }
        }

        return LoadSensorsYaml(sensors_file.string());
    }

    bool LoadSensorsYaml(const std::string& sensors_yaml_path) {
        std::ifstream in(sensors_yaml_path);
        if (!in.is_open()) return false;

        bool in_sensors = false;
        std::string cur_id;
        SensorCalibrationInfo cur{};
        double mount_x = 0.0, mount_y = 0.0, mount_z = 0.0;
        double mount_roll = 0.0, mount_pitch = 0.0, mount_yaw = 0.0;
        bool has_mount = false;

        auto commit_current = [&]() {
            if (cur_id.empty()) return;
            cur.sensor_id = cur_id;
            if (has_mount) {
                if (cur.type == VizSensorType::kCamera) {
                    const Transform3f m = MakeForwardCameraExtrinsics(
                        {static_cast<float>(mount_x), static_cast<float>(mount_y),
                         static_cast<float>(mount_z)},
                        static_cast<float>(mount_yaw),
                        static_cast<float>(mount_pitch),
                        static_cast<float>(mount_roll));
                    cur.tx = m.translation.x;
                    cur.ty = m.translation.y;
                    cur.tz = m.translation.z;
                    cur.qx = m.rotation.x;
                    cur.qy = m.rotation.y;
                    cur.qz = m.rotation.z;
                    cur.qw = m.rotation.w;
                } else {
                    const Quatf q = Quatf::FromEulerZYX(
                        static_cast<float>(mount_roll),
                        static_cast<float>(mount_pitch),
                        static_cast<float>(mount_yaw));
                    cur.tx = mount_x;
                    cur.ty = mount_y;
                    cur.tz = mount_z;
                    cur.qx = q.x;
                    cur.qy = q.y;
                    cur.qz = q.z;
                    cur.qw = q.w;
                }
                cur.has_explicit_extrinsics = true;
            }
            detail::ApplyDefaultSensorCalibration(&cur);
            sensors_[cur_id] = cur;
        };

        std::string line;
        while (std::getline(in, line)) {
            const size_t hash = line.find('#');
            std::string clean = (hash == std::string::npos) ? line : line.substr(0, hash);
            if (detail::TrimCopy(clean).empty()) continue;

            size_t indent = 0;
            while (indent < clean.size() && clean[indent] == ' ') ++indent;
            const std::string trimmed = detail::TrimCopy(clean);

            if (indent == 0u) {
                if (trimmed == "sensors:") {
                    in_sensors = true;
                    continue;
                }
                if (in_sensors) {
                    commit_current();
                    cur_id.clear();
                    in_sensors = false;
                }
                continue;
            }
            if (!in_sensors) continue;

            const size_t colon = trimmed.find(':');
            if (colon == std::string::npos) continue;
            const std::string key = detail::TrimCopy(trimmed.substr(0, colon));
            const std::string val = detail::StripYamlCommentAndQuotes(trimmed.substr(colon + 1u));

            if (indent == 2u && val.empty()) {
                commit_current();
                cur_id = key;
                cur = SensorCalibrationInfo{};
                cur.sensor_id = cur_id;
                cur.nominal_width = 0u;
                cur.nominal_height = 0u;
                mount_x = mount_y = mount_z = 0.0;
                mount_roll = mount_pitch = mount_yaw = 0.0;
                has_mount = false;
            } else if (indent >= 4u && !cur_id.empty()) {
                const std::string kl = detail::ToLowerCopy(key);
                const std::string vl = detail::ToLowerCopy(val);
                if (kl == "type") {
                    if (vl == "camera") cur.type = VizSensorType::kCamera;
                    else if (vl == "lidar") cur.type = VizSensorType::kLidar;
                    else if (vl == "radar") cur.type = VizSensorType::kRadar;
                    else if (vl == "imu") cur.type = VizSensorType::kImu;
                    else if (vl == "gnss") cur.type = VizSensorType::kGnss;
                } else if (kl == "calibration") {
                    cur.calibration_ref = val;
                } else if (kl == "projection") {
                    cur.projection = vl;
                } else if (kl == "width") {
                    cur.nominal_width = static_cast<uint32_t>(std::max(0L, std::strtol(val.c_str(), nullptr, 10)));
                } else if (kl == "height") {
                    cur.nominal_height = static_cast<uint32_t>(std::max(0L, std::strtol(val.c_str(), nullptr, 10)));
                } else if (kl == "fx") {
                    cur.fx = std::strtod(val.c_str(), nullptr);
                } else if (kl == "fy") {
                    cur.fy = std::strtod(val.c_str(), nullptr);
                } else if (kl == "cx") {
                    cur.cx = std::strtod(val.c_str(), nullptr);
                } else if (kl == "cy") {
                    cur.cy = std::strtod(val.c_str(), nullptr);
                } else if (kl == "mount_x" || kl == "x") {
                    mount_x = std::strtod(val.c_str(), nullptr);
                    has_mount = true;
                } else if (kl == "mount_y" || kl == "y") {
                    mount_y = std::strtod(val.c_str(), nullptr);
                    has_mount = true;
                } else if (kl == "mount_z" || kl == "z") {
                    mount_z = std::strtod(val.c_str(), nullptr);
                    has_mount = true;
                } else if (kl == "mount_roll" || kl == "roll") {
                    mount_roll = std::strtod(val.c_str(), nullptr);
                    has_mount = true;
                } else if (kl == "mount_pitch" || kl == "pitch") {
                    mount_pitch = std::strtod(val.c_str(), nullptr);
                    has_mount = true;
                } else if (kl == "mount_yaw" || kl == "yaw") {
                    mount_yaw = std::strtod(val.c_str(), nullptr);
                    has_mount = true;
                }
            }
        }
        commit_current();
        return !sensors_.empty();
    }

    CameraCalibrationFrame BuildCameraCalibration(const std::string& sensor_id,
                                                  uint64_t ts_ns,
                                                  uint32_t actual_width,
                                                  uint32_t actual_height) const {
        SensorCalibrationInfo info{};
        auto it = sensors_.find(sensor_id);
        if (it != sensors_.end()) {
            info = it->second;
        } else {
            info.sensor_id = sensor_id;
            info.type = VizSensorType::kCamera;
            info.nominal_width = actual_width > 0u ? actual_width : 1920u;
            info.nominal_height = actual_height > 0u ? actual_height : 1080u;
            detail::ApplyDefaultSensorCalibration(&info);
        }

        const uint32_t w = actual_width > 0u ? actual_width : std::max(1u, info.nominal_width);
        const uint32_t h = actual_height > 0u ? actual_height : std::max(1u, info.nominal_height);
        const double sx = static_cast<double>(w) / static_cast<double>(std::max(1u, info.nominal_width));
        const double sy = static_cast<double>(h) / static_cast<double>(std::max(1u, info.nominal_height));

        const double fx = (info.fx > 0.0 ? info.fx : 960.0) * sx;
        const double fy = (info.fy > 0.0 ? info.fy : 960.0) * sy;
        const double cx = (info.cx > 0.0) ? (info.cx * sx) : (static_cast<double>(w) - 1.0) * 0.5;
        const double cy = (info.cy > 0.0) ? (info.cy * sy) : (static_cast<double>(h) - 1.0) * 0.5;

        CameraCalibrationFrame cal{};
        cal.timestamp_ns = ts_ns;
        cal.frame_id = sensor_id;
        cal.width = w;
        cal.height = h;
        cal.distortion_model = info.distortion_model;
        cal.d = info.d;
        cal.k = {fx, 0.0, cx,
                 0.0, fy, cy,
                 0.0, 0.0, 1.0};
        cal.r = {1.0, 0.0, 0.0,
                 0.0, 1.0, 0.0,
                 0.0, 0.0, 1.0};
        cal.p = {fx, 0.0, cx, 0.0,
                 0.0, fy, cy, 0.0,
                 0.0, 0.0, 1.0, 0.0};
        return cal;
    }

    FrameTransformsFrame BuildMultiSensorTfTree(uint64_t ts_ns,
                                                double ego_x,
                                                double ego_y,
                                                double ego_z,
                                                double ego_qx,
                                                double ego_qy,
                                                double ego_qz,
                                                double ego_qw) const {
        FrameTransformsFrame tf{};
        tf.timestamp_ns = ts_ns;

        // World/map root alias + true 3D Ego pose (map -> base_link) + legacy ego alias.
        tf.transforms.push_back({ts_ns, "world", "map", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0});
        tf.transforms.push_back({ts_ns, "map", "base_link", ego_x, ego_y, ego_z,
                                 ego_qx, ego_qy, ego_qz, ego_qw});
        tf.transforms.push_back({ts_ns, "base_link", "ego", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0});

        for (const auto& kv : sensors_) {
            const auto& s = kv.second;
            tf.transforms.push_back({ts_ns, "base_link", s.sensor_id,
                                     s.tx, s.ty, s.tz, s.qx, s.qy, s.qz, s.qw});
        }
        return tf;
    }

    const std::map<std::string, SensorCalibrationInfo>& Sensors() const { return sensors_; }

private:
    std::map<std::string, SensorCalibrationInfo> sensors_;
};

// ============================================================================
// Live 3D Ground Truth Bounding Boxes + Radar + IMU + GNSS Viz Builders
// ============================================================================

inline SceneColorRgba ColorForGtBox(const WireGroundTruthBox& b) {
    if (b.is_ego) {
        return {0.15, 0.78, 1.0, 0.92};  // Cyan: Ego
    }
    const std::string name_l = detail::ToLowerCopy(b.name);
    // SemanticClassId values (from engine/assets/mesh_asset.hpp):
    // 6 = TrafficSign, 7 = Vehicle, 8 = Pedestrian
    if (b.semantic_class_id == 8u || name_l.find("ped") != std::string::npos ||
        name_l.find("walk") != std::string::npos) {
        return {0.95, 0.25, 0.65, 0.92};  // Magenta: Pedestrian
    }
    if (name_l.find("cyclist") != std::string::npos || name_l.find("bike") != std::string::npos ||
        name_l.find("bicycle") != std::string::npos || name_l.find("moto") != std::string::npos ||
        (b.semantic_class_id == 7u && b.half_extent_y > 0.0f && b.half_extent_y < 0.55f)) {
        return {0.98, 0.85, 0.15, 0.92};  // Yellow: Cyclist / two-wheeler
    }
    if (b.semantic_class_id == 6u || name_l.find("sign") != std::string::npos) {
        return {0.25, 0.92, 0.35, 0.90};  // Lime: Traffic Sign
    }
    if (b.semantic_class_id == 7u || name_l.find("car") != std::string::npos ||
        name_l.find("sedan") != std::string::npos || name_l.find("suv") != std::string::npos ||
        name_l.find("truck") != std::string::npos || name_l.find("bus") != std::string::npos ||
        name_l.find("npc") != std::string::npos) {
        if (name_l.find("truck") != std::string::npos || name_l.find("bus") != std::string::npos ||
            b.half_extent_x > 2.8f) {
            return {0.65, 0.72, 0.86, 0.88};  // Slate Blue: Truck / Bus
        }
        return {0.95, 0.52, 0.18, 0.88};  // Orange: Car / SUV
    }
    return {0.75, 0.75, 0.78, 0.80};  // Gray: Other
}

inline SceneUpdateFrame BuildGroundTruthSceneUpdate(uint64_t ts_ns,
                                                    const WireGroundTruthPayload& gt,
                                                    const std::string& frame_id = "map") {
    SceneUpdateFrame scene{};
    scene.timestamp_ns = ts_ns;
    scene.frame_id = frame_id;
    scene.clear_previous = true;

    for (size_t i = 0; i < gt.boxes.size(); ++i) {
        const auto& b = gt.boxes[i];
        const std::string eid = b.is_ego
                                    ? std::string("gt_ego")
                                    : ("gt_" + std::to_string(b.entity.id) + "_" + std::to_string(i));
        const double speed = std::sqrt(static_cast<double>(b.vel_x) * b.vel_x +
                                       static_cast<double>(b.vel_y) * b.vel_y +
                                       static_cast<double>(b.vel_z) * b.vel_z);

        std::ostringstream lbl;
        if (b.is_ego) {
            lbl << "EGO";
        } else if (!b.name.empty()) {
            lbl << b.name << " #" << b.entity.id;
        } else {
            lbl << "Actor #" << b.entity.id;
        }
        if (speed > 0.2) {
            lbl << " (" << std::fixed << std::setprecision(1) << speed << " m/s)";
        }

        const SceneColorRgba col = ColorForGtBox(b);

        // Normalize quaternion defensively.
        double qx = b.rot_x, qy = b.rot_y, qz = b.rot_z, qw = b.rot_w;
        const double qn = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
        if (qn > 1e-6) {
            qx /= qn; qy /= qn; qz /= qn; qw /= qn;
        } else {
            qx = 0.0; qy = 0.0; qz = 0.0; qw = 1.0;
        }

        SceneBoxEntity box{};
        box.id = eid;
        box.label = lbl.str();
        box.x = b.pos_x;
        box.y = b.pos_y;
        box.z = b.pos_z;
        box.qx = qx;
        box.qy = qy;
        box.qz = qz;
        box.qw = qw;
        box.size_x = std::max(0.2, static_cast<double>(b.half_extent_x) * 2.0);
        box.size_y = std::max(0.2, static_cast<double>(b.half_extent_y) * 2.0);
        box.size_z = std::max(0.2, static_cast<double>(b.half_extent_z) * 2.0);
        box.color = col;
        scene.boxes.push_back(std::move(box));

        if (speed > 0.2) {
            const auto aq = DirectionToArrowQuat(b.vel_x, b.vel_y, b.vel_z);
            SceneArrowEntity arrow{};
            arrow.id = eid + "_vel";
            arrow.x = b.pos_x;
            arrow.y = b.pos_y;
            arrow.z = static_cast<double>(b.pos_z) + std::max(0.1, static_cast<double>(b.half_extent_z)) + 0.15;
            arrow.qx = aq[0];
            arrow.qy = aq[1];
            arrow.qz = aq[2];
            arrow.qw = aq[3];
            arrow.shaft_length = std::clamp(speed * 0.35, 0.5, 8.0);
            arrow.shaft_diameter = 0.12;
            arrow.head_length = 0.38;
            arrow.head_diameter = 0.26;
            arrow.color = col;
            scene.arrows.push_back(std::move(arrow));
        }
    }
    return scene;
}

struct RadarDetectionVizInput {
    float range_m = 0.0f;
    float azimuth_rad = 0.0f;
    float radial_velocity_mps = 0.0f;
    float intensity_db = 0.0f;
};

inline void BuildRadarSceneAndCloud(uint64_t ts_ns,
                                    const std::string& sensor_id,
                                    const std::vector<RadarDetectionVizInput>& detections,
                                    SceneUpdateFrame* scene_out,
                                    PointCloudFrame* cloud_out) {
    if (scene_out) {
        scene_out->timestamp_ns = ts_ns;
        scene_out->frame_id = sensor_id;
        scene_out->clear_previous = true;
        scene_out->boxes.clear();
        scene_out->spheres.clear();
        scene_out->arrows.clear();
        scene_out->trajectories.clear();
    }
    if (cloud_out) {
        cloud_out->timestamp_ns = ts_ns;
        cloud_out->frame_id = sensor_id;
        cloud_out->points.clear();
        cloud_out->points.reserve(detections.size());
    }

    for (size_t i = 0; i < detections.size(); ++i) {
        const auto& d = detections[i];
        const double ca = std::cos(static_cast<double>(d.azimuth_rad));
        const double sa = std::sin(static_cast<double>(d.azimuth_rad));
        const double x = static_cast<double>(d.range_m) * ca;
        const double y = static_cast<double>(d.range_m) * sa;
        const double z = 0.0;

        if (cloud_out) {
            cloud_out->points.push_back({static_cast<float>(x), static_cast<float>(y),
                                         static_cast<float>(z), d.intensity_db});
        }
        if (scene_out) {
            // Color-code by Doppler radial velocity: closing=red, receding=blue, static=amber.
            SceneColorRgba col{0.95, 0.80, 0.20, 0.92};
            if (d.radial_velocity_mps < -0.5f) {
                col = {0.98, 0.22, 0.22, 0.95};
            } else if (d.radial_velocity_mps > 0.5f) {
                col = {0.22, 0.65, 0.98, 0.95};
            }
            SceneSphereEntity sp{};
            sp.id = sensor_id + "_det_" + std::to_string(i);
            sp.x = x;
            sp.y = y;
            sp.z = z;
            sp.diameter = 0.45;
            sp.color = col;
            scene_out->spheres.push_back(std::move(sp));

            if (std::abs(d.radial_velocity_mps) > 0.25f) {
                const double vx = static_cast<double>(d.radial_velocity_mps) * ca;
                const double vy = static_cast<double>(d.radial_velocity_mps) * sa;
                const auto aq = DirectionToArrowQuat(vx, vy, 0.0);
                SceneArrowEntity ar{};
                ar.id = sensor_id + "_vel_" + std::to_string(i);
                ar.x = x;
                ar.y = y;
                ar.z = z;
                ar.qx = aq[0];
                ar.qy = aq[1];
                ar.qz = aq[2];
                ar.qw = aq[3];
                ar.shaft_length = std::clamp(std::abs(static_cast<double>(d.radial_velocity_mps)) * 0.3,
                                             0.4, 6.0);
                ar.shaft_diameter = 0.09;
                ar.head_length = 0.28;
                ar.head_diameter = 0.20;
                ar.color = col;
                scene_out->arrows.push_back(std::move(ar));
            }
        }
    }
}

inline ImuFrame BuildImuFrameFromWire(uint64_t ts_ns,
                                      const std::string& sensor_id,
                                      const WireImuPayload& wire) {
    ImuFrame f{};
    f.timestamp_ns = ts_ns;
    f.frame_id = sensor_id;
    f.accel_x = wire.accel_x;
    f.accel_y = wire.accel_y;
    f.accel_z = wire.accel_z;
    f.has_gyro = wire.has_gyro;
    f.gyro_x = wire.gyro_x;
    f.gyro_y = wire.gyro_y;
    f.gyro_z = wire.gyro_z;
    return f;
}

inline LocationFixFrame BuildLocationFixFromWire(uint64_t ts_ns,
                                                 const std::string& sensor_id,
                                                 const WireGnssPayload& wire) {
    LocationFixFrame f{};
    f.timestamp_ns = ts_ns;
    f.frame_id = sensor_id;
    f.latitude = wire.lat_deg;
    f.longitude = wire.lon_deg;
    f.altitude = wire.height_m;
    f.has_velocity_and_fix = wire.has_velocity_and_fix;
    f.vel_east_mps = wire.vel_east_mps;
    f.vel_north_mps = wire.vel_north_mps;
    f.vel_up_mps = wire.vel_up_mps;
    f.fix_status = wire.fix_status;
    f.valid = wire.has_velocity_and_fix ? wire.valid : true;

    if (!f.valid) {
        f.position_covariance_type = 0u;  // UNKNOWN
    } else {
        double var_xy = 2.25;  // 1.5m std default
        double var_z = 9.0;
        if (wire.fix_status >= 2u) {
            var_xy = 0.04;  // RTK/DGPS ~0.2m
            var_z = 0.16;
        }
        f.position_covariance = {var_xy, 0.0, 0.0,
                                 0.0, var_xy, 0.0,
                                 0.0, 0.0, var_z};
        f.position_covariance_type = 2u;  // DIAGONAL_KNOWN
    }
    return f;
}

}  // namespace viz
}  // namespace gs
