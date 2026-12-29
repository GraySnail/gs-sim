#include "sensors/ultrasonic/uss_sensor.hpp"

#include <algorithm>
#include <cmath>

namespace gs {

float SpeedOfSoundMps(float temperature_c) {
    return 331.3f + 0.606f * temperature_c;
}

UssSensor::UssSensor(UssConfig config) : config_(std::move(config)) {}

float UssSensor::BeamGain(float az_rad, float el_rad) const {
    float sig_h = std::max(0.05f, config_.horizontal_fov_rad * 0.25f);
    float sig_v = std::max(0.05f, config_.vertical_fov_rad * 0.25f);
    float norm_h = az_rad / sig_h;
    float norm_v = el_rad / sig_v;
    return std::exp(-0.5f * (norm_h * norm_h + norm_v * norm_v));
}

UssMeasurement UssSensor::Measure(const Transform3f& vehicle_pose_world,
                                  const DynamicSurfaceState& env_state,
                                  const IRaycastBackend& raycast,
                                  const IMaterialDatabase* materials,
                                  const SensorSampleHeader& header,
                                  const std::vector<UssAdjacentProbe>& adjacent_probes,
                                  uint64_t scenario_seed,
                                  FaultInjectionController* faults) {
    bool realistic = (header.mode == MeasurementMode::kRealistic);

    if (realistic && faults != nullptr) {
        FaultSpec freeze_spec{};
        if (faults->HasActiveFault(config_.sensor_id, FaultStage::kOutput, FaultType::kFreeze,
                                   header.sample_time_end, &freeze_spec) &&
            has_last_measurement_) {
            faults->RecordInjection(freeze_spec, header.sample_time_end, header.sample_id,
                                    "uss_output_frozen");
            UssMeasurement frozen = last_measurement_;
            frozen.header = header;
            frozen.status = UssStatus::kFaultFreeze;
            return frozen;
        }
    }

    float c = SpeedOfSoundMps(env_state.temperature_c);
    UssMeasurement out;
    out.header = header;
    out.speed_of_sound_mps = c;
    out.wavelength_m = (config_.frequency_hz > 1.0f) ? (c / config_.frequency_hz) : 0.0f;

    Transform3f t_w_s = vehicle_pose_world * config_.mount_t_vehicle_sensor;
    Vec3f sensor_origin = t_w_s.translation;
    Vec3f sensor_forward = t_w_s.TransformDirection({1.0f, 0.0f, 0.0f}).Normalized();

    uint32_t nh = std::max(1u, config_.rays_horizontal);
    uint32_t nv = std::max(1u, config_.rays_vertical);
    float max_path_m = 2.0f * config_.max_range_m;

    for (uint32_t iv = 0; iv < nv; ++iv) {
        float fv = (nv > 1) ? (static_cast<float>(iv) / static_cast<float>(nv - 1) - 0.5f) : 0.0f;
        float el = fv * config_.vertical_fov_rad;
        for (uint32_t ih = 0; ih < nh; ++ih) {
            float fh = (nh > 1) ? (static_cast<float>(ih) / static_cast<float>(nh - 1) - 0.5f) : 0.0f;
            float az = fh * config_.horizontal_fov_rad;

            float g = BeamGain(az, el);
            float g_round_trip = g * g;

            float cos_el = std::cos(el);
            Vec3f dir_sensor{
                cos_el * std::cos(az),
                cos_el * std::sin(az),
                std::sin(el),
            };
            Vec3f dir_world = t_w_s.TransformDirection(dir_sensor).Normalized();

            RayQuery rq;
            rq.origin = sensor_origin;
            rq.direction = dir_world;
            rq.t_min = 1e-3f;
            rq.t_max = config_.max_range_m;
            rq.layer = RayProxyLayer::kRanging;
            rq.query_time = header.sample_time_end;

            RayHit hit1 = raycast.TraceRay(rq);
            if (!hit1.hit || hit1.distance <= 1e-4f) continue;

            Vec3f n1 = hit1.normal.Normalized();
            float cos_inc1 = std::max(0.0f, (-dir_world).Dot(n1));
            float inc1_rad = std::acos(std::clamp(cos_inc1, 0.0f, 1.0f));

            float refl1 = 0.85f;
            if (materials != nullptr && hit1.material.IsValid()) {
                MaterialQuery mq;
                mq.domain = MaterialDomain::kAcoustic;
                mq.frequency_hz = config_.frequency_hz;
                mq.incidence_angle_rad = inc1_rad;
                MaterialEvalResult eval = materials->Evaluate(hit1.material, env_state, mq);
                if (eval.valid) {
                    refl1 = std::clamp(eval.reflectance, 0.0f, 1.0f);
                }
            }

            // Monostatic direct echo (round-trip path L = 2 * d, ToF = L / c).
            float direct_path = 2.0f * hit1.distance;
            float direct_tof = direct_path / c;
            float direct_strength = g_round_trip * refl1 * cos_inc1 /
                                    std::max(1e-4f, hit1.distance * hit1.distance);
            if (direct_strength >= config_.detection_threshold) {
                out.candidates.push_back({direct_tof, direct_path, direct_strength, false, false});
            }

            // Optional 2-bounce multipath ray.
            if (config_.enable_multipath && hit1.distance < config_.max_range_m * 0.9f) {
                Vec3f refl_dir = (dir_world - n1 * (2.0f * dir_world.Dot(n1))).Normalized();
                RayQuery rq2;
                rq2.origin = hit1.position + n1 * 1e-3f;
                rq2.direction = refl_dir;
                rq2.t_min = 1e-3f;
                rq2.t_max = std::max(0.01f, max_path_m - hit1.distance);
                rq2.layer = RayProxyLayer::kRanging;
                rq2.query_time = header.sample_time_end;

                RayHit hit2 = raycast.TraceRay(rq2);
                if (hit2.hit && hit2.distance > 1e-3f) {
                    Vec3f delta_to_sensor = sensor_origin - hit2.position;
                    float d_back = delta_to_sensor.Length();
                    float total_path = hit1.distance + hit2.distance + d_back;
                    constexpr float kLosEps = 1e-3f;
                    if (d_back > 2.0f * kLosEps && total_path <= max_path_m) {
                        Vec3f n2 = hit2.normal.Normalized();
                        float cos_inc2 = std::max(0.0f, (-refl_dir).Dot(n2));
                        Vec3f to_sensor = delta_to_sensor / d_back;
                        float cos_ret = n2.Dot(to_sensor);
                        Vec3f refl_dir2 = (refl_dir - n2 * (2.0f * refl_dir.Dot(n2))).Normalized();
                        float spec_ret = refl_dir2.Dot(to_sensor);

                        // Require hit2 to face both the incoming bounce-1 ray and the sensor,
                        // and have a plausible reflection lobe returning toward the sensor.
                        if (cos_inc2 > 1e-3f && cos_ret > 1e-3f && spec_ret > 0.25f) {
                            // Verify unobstructed line-of-sight return path from hit2 back to sensor_origin.
                            Vec3f ret_origin = hit2.position + n2 * kLosEps;
                            Vec3f ret_delta = sensor_origin - ret_origin;
                            float ret_dist = ret_delta.Length();
                            bool return_occluded = false;
                            if (ret_dist > 2.0f * kLosEps) {
                                RayQuery rq_ret;
                                rq_ret.origin = ret_origin;
                                rq_ret.direction = ret_delta / ret_dist;
                                rq_ret.t_min = kLosEps;
                                rq_ret.t_max = ret_dist - kLosEps;
                                rq_ret.layer = RayProxyLayer::kRanging;
                                rq_ret.query_time = header.sample_time_end;
                                RayHit hit_ret = raycast.TraceRay(rq_ret);
                                return_occluded = hit_ret.hit;
                            }

                            if (!return_occluded) {
                                float refl2 = 0.85f;
                                if (materials != nullptr && hit2.material.IsValid()) {
                                    MaterialQuery mq2;
                                    mq2.domain = MaterialDomain::kAcoustic;
                                    mq2.frequency_hz = config_.frequency_hz;
                                    mq2.incidence_angle_rad = std::acos(std::clamp(cos_inc2, 0.0f, 1.0f));
                                    MaterialEvalResult eval2 =
                                        materials->Evaluate(hit2.material, env_state, mq2);
                                    if (eval2.valid) refl2 = std::clamp(eval2.reflectance, 0.0f, 1.0f);
                                }
                                Vec3f rx_vec = -to_sensor;
                                float rx_align = std::max(0.0f, sensor_forward.Dot(rx_vec));
                                float mp_strength =
                                    g * rx_align * refl1 * refl2 * cos_inc1 * cos_inc2 * cos_ret * spec_ret /
                                    std::max(1e-4f, (total_path * 0.5f) * (total_path * 0.5f));
                                if (mp_strength >= config_.detection_threshold) {
                                    out.candidates.push_back(
                                        {total_path / c, total_path, mp_strength, true, false});
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Adjacent-probe crosstalk (in realistic mode).
    if (realistic) {
        for (const auto& probe : adjacent_probes) {
            if (!probe.transmitting) continue;
            Vec3f delta = sensor_origin - probe.world_position;
            float dist = delta.Length();
            if (dist <= 1e-4f || dist > max_path_m) continue;

            float cross_tof = probe.tx_time_offset_s + dist / c;
            if (cross_tof < 0.0f || cross_tof > max_path_m / c) continue;

            float cross_strength = config_.crosstalk_coupling * probe.tx_power /
                                   std::max(0.05f, dist * dist);
            if (cross_strength >= config_.detection_threshold) {
                out.candidates.push_back({cross_tof, dist, cross_strength, false, true});
            }
        }
    }

    if (out.candidates.empty()) {
        out.status = UssStatus::kNoEcho;
        out.valid = false;
        out.range_m = 0.0f;
        out.header.valid = false;
        out.header.invalid_reason = "no_echo";
        last_measurement_ = out;
        has_last_measurement_ = true;
        return out;
    }

    // Sort candidates by earliest arrival time (first-echo detection).
    std::sort(out.candidates.begin(), out.candidates.end(),
              [](const UssEchoCandidate& a, const UssEchoCandidate& b) {
                  return a.tof_s < b.tof_s;
              });

    const UssEchoCandidate& first = out.candidates.front();
    float tof_acoustic = first.tof_s;

    if (realistic && config_.tof_noise_stddev_s > 0.0f) {
        DeterministicRng rng = StreamRegistry::MakeSensorRng(
            scenario_seed, config_.sensor_id, header.mode, header.sequence, 0);
        tof_acoustic += static_cast<float>(rng.NextGaussian(0.0, config_.tof_noise_stddev_s));
        tof_acoustic = std::max(0.0f, tof_acoustic);
    }

    // Monostatic range R = c * dt / 2 (after removing fixed device delay).
    float measured_range = 0.5f * c * tof_acoustic;
    float total_tof = tof_acoustic + config_.device_fixed_delay_s;

    // Ringing blind-zone check: NEVER clamp blind-zone echo to min_range_m as valid!
    if (measured_range < config_.min_range_m) {
        out.status = UssStatus::kBlindZoneRejected;
        out.valid = false;
        out.tof_s = total_tof;
        out.range_m = 0.0f;
        out.strength = first.strength;
        out.crosstalk_detected = first.is_crosstalk;
        out.header.valid = false;
        out.header.invalid_reason = "blind_zone_ringing";
        last_measurement_ = out;
        has_last_measurement_ = true;
        return out;
    }

    if (measured_range > config_.max_range_m) {
        out.status = UssStatus::kOutOfRange;
        out.valid = false;
        out.tof_s = total_tof;
        out.range_m = 0.0f;
        out.strength = first.strength;
        out.header.valid = false;
        out.header.invalid_reason = "out_of_range";
        last_measurement_ = out;
        has_last_measurement_ = true;
        return out;
    }

    out.status = UssStatus::kValid;
    out.valid = true;
    out.tof_s = total_tof;
    out.range_m = measured_range;
    out.strength = first.strength;
    out.crosstalk_detected = first.is_crosstalk;
    out.header.valid = true;

    last_measurement_ = out;
    has_last_measurement_ = true;
    return out;
}

}  // namespace gs
