#include "sensors/gnss/gnss_sensor.hpp"

namespace gs {

GnssSensor::GnssSensor(GnssConfig config) : config_(std::move(config)) {}

GnssMeasurement GnssSensor::Measure(const GnssInputState& state,
                                    const SensorSampleHeader& header,
                                    uint64_t scenario_seed,
                                    FaultInjectionController* faults) {
    bool realistic = (header.mode == MeasurementMode::kRealistic);

    GnssMeasurement out;
    out.header = header;
    out.delivery_time = header.sample_time_end;

    if (!state.origin.has_georef) {
        out.fix_status = GnssFixStatus::kNoGeoref;
        out.valid = false;
        out.header.valid = false;
        out.header.invalid_reason = "missing_georef";
        return out;
    }

    if (realistic && faults != nullptr) {
        FaultSpec freeze_spec{};
        if (faults->HasActiveFault(config_.sensor_id, FaultStage::kOutput, FaultType::kFreeze,
                                   header.sample_time_end, &freeze_spec) &&
            has_last_measurement_) {
            faults->RecordInjection(freeze_spec, header.sample_time_end, header.sample_id,
                                    "gnss_output_frozen");
            GnssMeasurement frozen = last_measurement_;
            frozen.header = header;
            frozen.fix_status = GnssFixStatus::kFaultFreeze;
            return frozen;
        }

        FaultSpec lock_spec{};
        if (faults->HasActiveFault(config_.sensor_id, FaultStage::kMeasurement,
                                   FaultType::kLockLoss, header.sample_time_end, &lock_spec)) {
            faults->RecordInjection(lock_spec, header.sample_time_end, header.sample_id,
                                    "gnss_fault_lock_loss");
            out.fix_status = GnssFixStatus::kFaultLockLoss;
            out.valid = false;
            out.header.valid = false;
            out.header.invalid_reason = "fault_lock_loss";
            return out;
        }
    }

    if (realistic && config_.enable_tunnel_lock_loss && state.in_tunnel) {
        out.fix_status = GnssFixStatus::kTunnelLockLoss;
        out.valid = false;
        out.header.valid = false;
        out.header.invalid_reason = "tunnel_lock_loss";
        return out;
    }

    // Antenna lever arm rotated into world ENU.
    Vec3f r_world = state.vehicle_orientation_world.Normalized().Rotate(
        config_.antenna_lever_arm_vehicle);

    Vec3d antenna_enu{
        state.vehicle_enu_pos_m.x + static_cast<double>(r_world.x),
        state.vehicle_enu_pos_m.y + static_cast<double>(r_world.y),
        state.vehicle_enu_pos_m.z + static_cast<double>(r_world.z),
    };

    // Antenna velocity in world ENU: v_ant = v_vehicle + omega x r_world.
    Vec3f antenna_vel = state.vehicle_velocity_world + state.vehicle_angular_vel_world.Cross(r_world);

    if (realistic) {
        out.delivery_time = header.sample_time_end + config_.measurement_delay;

        if (faults != nullptr) {
            FaultSpec delay_spec{};
            if (faults->HasActiveFault(config_.sensor_id, FaultStage::kOutput, FaultType::kDelay,
                                       header.sample_time_end, &delay_spec)) {
                faults->RecordInjection(delay_spec, header.sample_time_end, header.sample_id,
                                        "gnss_delay_injected");
                out.delivery_time = out.delivery_time + delay_spec.delay_duration;
            }

            FaultSpec drift_spec{};
            if (faults->HasActiveFault(config_.sensor_id, FaultStage::kMeasurement,
                                       FaultType::kDrift, header.sample_time_end, &drift_spec)) {
                faults->RecordInjection(drift_spec, header.sample_time_end, header.sample_id,
                                        "gnss_position_drift_injected");
                antenna_enu.x += static_cast<double>(drift_spec.drift_rate.x);
                antenna_enu.y += static_cast<double>(drift_spec.drift_rate.y);
                antenna_enu.z += static_cast<double>(drift_spec.drift_rate.z);
            }
        }

        DeterministicRng rng = StreamRegistry::MakeSensorRng(
            scenario_seed, config_.sensor_id, header.mode, header.sequence, 0);
        if (config_.pos_noise_horizontal_m > 0.0f) {
            antenna_enu.x += rng.NextGaussian(0.0, config_.pos_noise_horizontal_m);
            antenna_enu.y += rng.NextGaussian(0.0, config_.pos_noise_horizontal_m);
        }
        if (config_.pos_noise_vertical_m > 0.0f) {
            antenna_enu.z += rng.NextGaussian(0.0, config_.pos_noise_vertical_m);
        }
        if (config_.vel_noise_mps > 0.0f) {
            antenna_vel.x += static_cast<float>(rng.NextGaussian(0.0, config_.vel_noise_mps));
            antenna_vel.y += static_cast<float>(rng.NextGaussian(0.0, config_.vel_noise_mps));
            antenna_vel.z += static_cast<float>(rng.NextGaussian(0.0, config_.vel_noise_mps));
        }
    }

    std::string geo_err;
    auto wgs_opt = EnuToWgs84(antenna_enu, state.origin, &geo_err);
    if (!wgs_opt.has_value()) {
        out.fix_status = GnssFixStatus::kNoGeoref;
        out.valid = false;
        out.header.valid = false;
        out.header.invalid_reason = geo_err;
        return out;
    }

    out.fix_status = GnssFixStatus::kFix3D;
    out.valid = true;
    out.header.valid = true;
    out.antenna_enu_m = antenna_enu;
    out.wgs84 = *wgs_opt;
    out.antenna_velocity_enu_mps = antenna_vel;

    last_measurement_ = out;
    has_last_measurement_ = true;
    return out;
}

}  // namespace gs
