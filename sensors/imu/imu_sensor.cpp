#include "sensors/imu/imu_sensor.hpp"

#include <cmath>

namespace gs {

namespace {

inline float Quantize(float val, float step) {
    if (step <= 0.0f) return val;
    return std::round(val / step) * step;
}

inline Vec3f QuantizeVec3(const Vec3f& v, float step) {
    if (step <= 0.0f) return v;
    return {Quantize(v.x, step), Quantize(v.y, step), Quantize(v.z, step)};
}

}  // namespace

ImuSensor::ImuSensor(ImuConfig config) : config_(std::move(config)) {}

ImuMeasurement ImuSensor::Measure(const ImuKinematicsInput& kinematics,
                                  const SensorSampleHeader& header,
                                  uint64_t scenario_seed,
                                  FaultInjectionController* faults) {
    bool realistic = (header.mode == MeasurementMode::kRealistic);

    if (realistic && faults != nullptr) {
        FaultSpec freeze_spec{};
        if (faults->HasActiveFault(config_.sensor_id, FaultStage::kOutput, FaultType::kFreeze,
                                   header.sample_time_end, &freeze_spec) &&
            has_last_measurement_) {
            faults->RecordInjection(freeze_spec, header.sample_time_end, header.sample_id,
                                    "imu_output_frozen");
            ImuMeasurement frozen = last_measurement_;
            frozen.header = header;
            return frozen;
        }
    }

    // Transform lever arm r from vehicle frame to world ENU.
    Vec3f r_world = kinematics.vehicle_pose_world.TransformDirection(
        config_.mount_t_vehicle_sensor.translation);

    // Mount point linear acceleration in world ENU:
    // a_mount = a_vehicle + alpha x r + omega x (omega x r)
    Vec3f tangential_accel = kinematics.vehicle_angular_accel_world.Cross(r_world);
    Vec3f centripetal_accel =
        kinematics.vehicle_angular_vel_world.Cross(
            kinematics.vehicle_angular_vel_world.Cross(r_world));
    Vec3f a_mount_world = kinematics.vehicle_accel_world + tangential_accel + centripetal_accel;

    // Specific force in world ENU: f_W = a_mount - g_W.
    Vec3f specific_force_world = a_mount_world - config_.gravity_world;

    // Rotate from world ENU into IMU sensor frame: R_S_W = (R_W_V * R_V_S)^T.
    Transform3f t_w_s = kinematics.vehicle_pose_world * config_.mount_t_vehicle_sensor;
    Quatf r_s_w = t_w_s.rotation.Normalized().Conjugate();

    Vec3f sf_sensor = r_s_w.Rotate(specific_force_world);
    Vec3f omega_sensor = r_s_w.Rotate(kinematics.vehicle_angular_vel_world);

    if (realistic) {
        float t_s = header.sample_time_end.ToSecondsFloat();
        sf_sensor += config_.accel_bias + config_.accel_bias_drift_per_s * t_s;
        omega_sensor += config_.gyro_bias + config_.gyro_bias_drift_per_s * t_s;

        if (faults != nullptr) {
            FaultSpec drift_spec{};
            if (faults->HasActiveFault(config_.sensor_id, FaultStage::kMeasurement,
                                       FaultType::kDrift, header.sample_time_end, &drift_spec)) {
                faults->RecordInjection(drift_spec, header.sample_time_end, header.sample_id,
                                        "imu_bias_drift_injected");
                sf_sensor += drift_spec.drift_rate;
                omega_sensor += Vec3f{drift_spec.scalar_drift, drift_spec.scalar_drift,
                                      drift_spec.scalar_drift};
            }
        }

        DeterministicRng rng = StreamRegistry::MakeSensorRng(
            scenario_seed, config_.sensor_id, header.mode, header.sequence, 0);
        if (config_.accel_noise_stddev > 0.0f) {
            sf_sensor.x += static_cast<float>(rng.NextGaussian(0.0, config_.accel_noise_stddev));
            sf_sensor.y += static_cast<float>(rng.NextGaussian(0.0, config_.accel_noise_stddev));
            sf_sensor.z += static_cast<float>(rng.NextGaussian(0.0, config_.accel_noise_stddev));
        }
        if (config_.gyro_noise_stddev > 0.0f) {
            omega_sensor.x += static_cast<float>(rng.NextGaussian(0.0, config_.gyro_noise_stddev));
            omega_sensor.y += static_cast<float>(rng.NextGaussian(0.0, config_.gyro_noise_stddev));
            omega_sensor.z += static_cast<float>(rng.NextGaussian(0.0, config_.gyro_noise_stddev));
        }

        sf_sensor = QuantizeVec3(sf_sensor, config_.accel_quantization);
        omega_sensor = QuantizeVec3(omega_sensor, config_.gyro_quantization);
    }

    ImuMeasurement out;
    out.header = header;
    out.specific_force_sensor = sf_sensor;
    out.angular_velocity_sensor = omega_sensor;
    out.mount_accel_world = a_mount_world;

    last_measurement_ = out;
    has_last_measurement_ = true;
    return out;
}

}  // namespace gs
