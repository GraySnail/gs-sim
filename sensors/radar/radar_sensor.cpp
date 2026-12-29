#include "sensors/radar/radar_sensor.hpp"

#include <algorithm>
#include <cmath>

namespace gs {

RadarSensor::RadarSensor(RadarConfig config) : config_(std::move(config)) {}

RadarFrameOutput RadarSensor::Detect(const IWorldSnapshotView& snapshot,
                                     const ActorSnapshot& ego_actor,
                                     const IRaycastBackend* raycast,
                                     const IMaterialDatabase* materials,
                                     const SensorSampleHeader& header,
                                     uint64_t scenario_seed,
                                     FaultInjectionController* faults) {
    bool realistic = (header.mode == MeasurementMode::kRealistic);

    if (realistic && faults != nullptr) {
        FaultSpec freeze_spec{};
        if (faults->HasActiveFault(config_.sensor_id, FaultStage::kOutput, FaultType::kFreeze,
                                   header.sample_time_end, &freeze_spec) &&
            has_last_frame_) {
            faults->RecordInjection(freeze_spec, header.sample_time_end, header.sample_id,
                                    "radar_output_frozen");
            RadarFrameOutput frozen = last_frame_;
            frozen.header = header;
            return frozen;
        }
    }

    RadarFrameOutput out;
    out.header = header;

    Transform3f t_w_s = ego_actor.pose * config_.mount_t_vehicle_sensor;
    Quatf r_s_w = t_w_s.rotation.Normalized().Conjugate();

    // Sensor linear velocity in world ENU including lever arm: v_s = v_ego + omega x r_w.
    Vec3f lever_world = ego_actor.pose.TransformDirection(config_.mount_t_vehicle_sensor.translation);
    Vec3f sensor_vel_world = ego_actor.velocity + ego_actor.angular_velocity.Cross(lever_world);

    FaultSpec drop_spec{};
    bool has_drop_fault = false;
    if (realistic && faults != nullptr) {
        has_drop_fault = faults->HasActiveFault(config_.sensor_id, FaultStage::kMeasurement,
                                                FaultType::kBeamDrop, header.sample_time_end,
                                                &drop_spec);
    }

    float half_hfov = config_.horizontal_fov_rad * 0.5f;
    float half_vfov = config_.vertical_fov_rad * 0.5f;

    uint64_t det_idx = 0;
    for (const ActorSnapshot& actor : snapshot.Actors()) {
        if (!actor.valid) continue;
        if (actor.entity == ego_actor.entity) continue;

        Vec3f delta_world = actor.pose.translation - t_w_s.translation;
        float range = delta_world.Length();
        if (range < config_.min_range_m || range > config_.max_range_m) continue;

        Vec3f dir_world = delta_world / range;
        Vec3f delta_sensor = r_s_w.Rotate(delta_world);
        float horiz = std::hypot(delta_sensor.x, delta_sensor.y);
        float azimuth = std::atan2(delta_sensor.y, delta_sensor.x);
        float elevation = std::atan2(delta_sensor.z, horiz);

        if (std::abs(azimuth) > half_hfov || std::abs(elevation) > half_vfov) continue;

        // Geometric visibility occlusion test via raycast backend if provided.
        bool has_target_hit_normal = false;
        Vec3f target_hit_normal{};
        if (raycast != nullptr) {
            RayQuery rq;
            rq.origin = t_w_s.translation;
            rq.direction = dir_world;
            rq.t_min = 1e-2f;
            rq.t_max = range;
            rq.layer = RayProxyLayer::kRanging;
            rq.query_time = header.sample_time_end;
            RayHit hit = raycast->TraceRay(rq);
            float actor_radius = actor.half_extents.Length();
            if (hit.hit && hit.entity != actor.entity && hit.distance < range - actor_radius) {
                continue;  // Occluded by another object closer to sensor.
            }
            if (hit.hit && hit.entity == actor.entity && hit.normal.LengthSq() > 1e-8f) {
                has_target_hit_normal = true;
                target_hit_normal = hit.normal.Normalized();
            }
        }

        // Compute true incidence angle between the incident radar ray (-dir_world) and target's
        // oriented surface normal (from ray hit when available, else struck OBB face normal).
        float incidence_angle_rad = 0.0f;
        if (has_target_hit_normal) {
            float cos_inc = std::clamp(std::abs((-dir_world).Dot(target_hit_normal)), 0.0f, 1.0f);
            incidence_angle_rad = std::acos(cos_inc);
        } else {
            Vec3f inc_local = actor.pose.rotation.Normalized().Conjugate().Rotate(-dir_world);
            float hx = (actor.half_extents.x > 1e-4f) ? actor.half_extents.x : 1.0f;
            float hy = (actor.half_extents.y > 1e-4f) ? actor.half_extents.y : 1.0f;
            float hz = (actor.half_extents.z > 1e-4f) ? actor.half_extents.z : 1.0f;
            float sx = std::abs(inc_local.x) / hx;
            float sy = std::abs(inc_local.y) / hy;
            float sz = std::abs(inc_local.z) / hz;
            float cos_inc = std::abs(inc_local.x);
            if (sy >= sx && sy >= sz) {
                cos_inc = std::abs(inc_local.y);
            } else if (sz >= sx && sz >= sy) {
                cos_inc = std::abs(inc_local.z);
            }
            incidence_angle_rad = std::acos(std::clamp(cos_inc, 0.0f, 1.0f));
        }

        // Radial relative velocity: dot(v_target - v_sensor, u_sensor_to_target).
        // Negative when closing (approaching), positive when receding.
        Vec3f rel_vel_world = actor.velocity - sensor_vel_world;
        float radial_vel = rel_vel_world.Dot(dir_world);

        // RCS & two-way antenna angle response & 1/R^4 radar equation.
        float rcs_dbm2 = config_.default_rcs_dbm2;
        if (materials != nullptr && actor.material.IsValid()) {
            MaterialQuery mq;
            mq.domain = MaterialDomain::kRadar;
            mq.frequency_hz = config_.frequency_hz;
            mq.incidence_angle_rad = incidence_angle_rad;
            MaterialEvalResult eval =
                materials->Evaluate(actor.material, snapshot.EnvironmentState(), mq);
            if (eval.valid) {
                rcs_dbm2 = eval.radar_rcs_dbm2;
            }
        }

        float angle_resp = std::max(1e-3f, std::cos(azimuth) * std::cos(elevation));
        float angle_gain_db = 20.0f * std::log10(angle_resp);
        float range_loss_db = 40.0f * std::log10(std::max(1.0f, range));
        float intensity_db = config_.reference_tx_gain_db + rcs_dbm2 + angle_gain_db - range_loss_db;

        if (realistic) {
            DeterministicRng rng = StreamRegistry::MakeSensorRng(
                scenario_seed, config_.sensor_id, header.mode, header.sequence, det_idx++);
            if (has_drop_fault && rng.NextUniform01() < static_cast<double>(drop_spec.drop_probability)) {
                faults->RecordInjection(drop_spec, header.sample_time_end, header.sample_id,
                                        "radar_detection_dropped");
                continue;
            }
            if (config_.range_noise_stddev_m > 0.0f) {
                range += static_cast<float>(rng.NextGaussian(0.0, config_.range_noise_stddev_m));
            }
            if (config_.azimuth_noise_stddev_rad > 0.0f) {
                azimuth += static_cast<float>(rng.NextGaussian(0.0, config_.azimuth_noise_stddev_rad));
            }
            if (config_.radial_vel_noise_stddev_mps > 0.0f) {
                radial_vel +=
                    static_cast<float>(rng.NextGaussian(0.0, config_.radial_vel_noise_stddev_mps));
            }
            if (config_.intensity_noise_stddev_db > 0.0f) {
                intensity_db +=
                    static_cast<float>(rng.NextGaussian(0.0, config_.intensity_noise_stddev_db));
            }
        }

        if (intensity_db < config_.min_intensity_db) continue;

        RadarDetection det;
        det.range_m = std::max(config_.min_range_m, range);
        det.azimuth_rad = azimuth;
        det.elevation_rad = elevation;
        det.radial_velocity_mps = radial_vel;
        det.intensity_db = intensity_db;
        det.entity = actor.entity;
        out.detections.push_back(det);
    }

    last_frame_ = out;
    has_last_frame_ = true;
    return out;
}

}  // namespace gs
