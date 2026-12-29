#pragma once

#include <cstdint>
#include <string>

#include "engine/core/math/math_types.hpp"
#include "engine/core/types/common_types.hpp"
#include "sensors/stream_registry.hpp"

namespace gs {

struct ImuConfig {
    std::string sensor_id = "imu";
    Transform3f mount_t_vehicle_sensor = Transform3f::Identity();  // Translation is lever arm in vehicle frame.
    Vec3f gravity_world{0.0f, 0.0f, -9.80665f};                    // World ENU (+z up => gravity is -z).
    Vec3f accel_bias{0.0f, 0.0f, 0.0f};
    Vec3f gyro_bias{0.0f, 0.0f, 0.0f};
    Vec3f accel_bias_drift_per_s{0.0f, 0.0f, 0.0f};
    Vec3f gyro_bias_drift_per_s{0.0f, 0.0f, 0.0f};
    float accel_noise_stddev = 0.02f;   // m/s^2
    float gyro_noise_stddev = 0.001f;   // rad/s
    float accel_quantization = 0.0f;    // 0 disables quantization
    float gyro_quantization = 0.0f;
};

struct ImuKinematicsInput {
    Transform3f vehicle_pose_world = Transform3f::Identity();  // T_W_V
    Vec3f vehicle_accel_world{};                               // Linear accel of vehicle origin in world ENU
    Vec3f vehicle_angular_vel_world{};                         // omega in world ENU (rad/s)
    Vec3f vehicle_angular_accel_world{};                       // alpha in world ENU (rad/s^2)
};

struct ImuMeasurement {
    SensorSampleHeader header{};
    Vec3f specific_force_sensor{};    // (a_mount - g) rotated into sensor frame (m/s^2)
    Vec3f angular_velocity_sensor{};  // omega rotated into sensor frame (rad/s)
    Vec3f mount_accel_world{};        // Total linear acceleration at IMU mount in world ENU
};

class ImuSensor {
public:
    explicit ImuSensor(ImuConfig config);

    const ImuConfig& Config() const { return config_; }

    ImuMeasurement Measure(const ImuKinematicsInput& kinematics,
                           const SensorSampleHeader& header,
                           uint64_t scenario_seed = 0,
                           FaultInjectionController* faults = nullptr);

private:
    ImuConfig config_;
    bool has_last_measurement_ = false;
    ImuMeasurement last_measurement_{};
};

}  // namespace gs
