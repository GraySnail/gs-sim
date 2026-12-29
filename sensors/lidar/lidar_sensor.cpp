#include "sensors/lidar/lidar_sensor.hpp"

#include <algorithm>
#include <cmath>

namespace gs {

namespace {

inline float NormalizeAngleDeg(float deg) {
    float r = std::fmod(deg, 360.0f);
    if (r < 0.0f) r += 360.0f;
    return r;
}

inline bool AzimuthInSpanDeg(float az_deg, float start_deg, float span_deg) {
    if (span_deg >= 360.0f - 1e-4f) return true;
    float a = NormalizeAngleDeg(az_deg);
    float s = NormalizeAngleDeg(start_deg);
    float diff = a - s;
    if (diff < 0.0f) diff += 360.0f;
    return diff >= -1e-5f && diff < span_deg - 1e-5f;
}

}  // namespace

float ComputeLidarDiffuseEchoEnergy(float system_k,
                                    float tx_energy,
                                    float reflectance,
                                    float cos_theta,
                                    float one_way_transmittance,
                                    float range_m) {
    if (range_m <= 1e-6f || reflectance <= 0.0f || cos_theta <= 0.0f ||
        one_way_transmittance <= 0.0f) {
        return 0.0f;
    }
    float c = std::clamp(cos_theta, 0.0f, 1.0f);
    float t_sq = one_way_transmittance * one_way_transmittance;
    return system_k * tx_energy * reflectance * c * t_sq / (range_m * range_m);
}

std::vector<LidarBeamSpec> MakeUniformLidarFiringTable(uint16_t num_rings,
                                                       uint32_t azimuth_steps,
                                                       float min_elev_deg,
                                                       float max_elev_deg,
                                                       float rotation_hz) {
    std::vector<LidarBeamSpec> table;
    if (num_rings == 0 || azimuth_steps == 0) return table;
    table.reserve(static_cast<size_t>(num_rings) * azimuth_steps);

    float period_s = (rotation_hz > 1e-6f) ? (1.0f / rotation_hz) : 0.1f;
    for (uint32_t a = 0; a < azimuth_steps; ++a) {
        float frac_az = static_cast<float>(a) / static_cast<float>(azimuth_steps);
        float az_rad = frac_az * 2.0f * kPiF;
        float t_off = frac_az * period_s;
        for (uint16_t r = 0; r < num_rings; ++r) {
            float frac_el = (num_rings > 1)
                                ? (static_cast<float>(r) / static_cast<float>(num_rings - 1))
                                : 0.5f;
            float el_deg = min_elev_deg + frac_el * (max_elev_deg - min_elev_deg);
            LidarBeamSpec spec;
            spec.ring_id = r;
            spec.azimuth_rad = az_rad;
            spec.elevation_rad = el_deg * kPiF / 180.0f;
            spec.time_offset_s = t_off;
            table.push_back(spec);
        }
    }
    return table;
}

LidarSensor::LidarSensor(LidarConfig config) : config_(std::move(config)) {}

void LidarSensor::ResetAccumulator() {
    accumulated_azimuth_deg_ = 0.0f;
    accumulated_points_.clear();
    accumulated_invalids_.clear();
}

void LidarSensor::TraceBeams(const std::vector<size_t>& beam_indices,
                             const Transform3f& vehicle_pose_world,
                             const DynamicSurfaceState& env_state,
                             const IRaycastBackend& raycast,
                             const IMaterialDatabase* materials,
                             const SensorSampleHeader& header,
                             uint64_t scenario_seed,
                             FaultInjectionController* faults,
                             std::vector<LidarPoint>& out_points,
                             std::vector<LidarBeamDiagnostic>& out_invalids) {
    Transform3f t_w_s = vehicle_pose_world * config_.mount_t_vehicle_sensor;
    bool realistic = (header.mode == MeasurementMode::kRealistic);

    FaultSpec drop_fault{};
    bool has_drop_fault = false;
    FaultSpec drift_fault{};
    bool has_drift_fault = false;
    if (realistic && faults != nullptr) {
        has_drop_fault = faults->HasActiveFault(config_.sensor_id, FaultStage::kMeasurement,
                                                FaultType::kBeamDrop, header.sample_time_end,
                                                &drop_fault);
        has_drift_fault = faults->HasActiveFault(config_.sensor_id, FaultStage::kMeasurement,
                                                 FaultType::kDrift, header.sample_time_end,
                                                 &drift_fault);
        if (has_drift_fault) {
            faults->RecordInjection(drift_fault, header.sample_time_end, header.sample_id,
                                    "lidar_range_drift");
        }
    }

    for (size_t idx : beam_indices) {
        const LidarBeamSpec& beam = config_.firing_table[idx];
        DeterministicRng rng = StreamRegistry::MakeSensorRng(
            scenario_seed, config_.sensor_id, header.mode, header.sequence,
            static_cast<uint64_t>(idx));

        if (has_drop_fault) {
            double u = rng.NextUniform01();
            if (u < static_cast<double>(drop_fault.drop_probability)) {
                faults->RecordInjection(drop_fault, header.sample_time_end, header.sample_id,
                                        "beam_dropped");
                out_invalids.push_back({static_cast<uint32_t>(idx),
                                        LidarInvalidReason::kFaultBeamDrop});
                continue;
            }
        }

        float cos_el = std::cos(beam.elevation_rad);
        Vec3f dir_sensor{
            cos_el * std::cos(beam.azimuth_rad),
            cos_el * std::sin(beam.azimuth_rad),
            std::sin(beam.elevation_rad),
        };
        dir_sensor = dir_sensor.Normalized();
        Vec3f dir_world = t_w_s.TransformDirection(dir_sensor).Normalized();

        RayQuery rq;
        rq.origin = t_w_s.translation;
        rq.direction = dir_world;
        rq.t_min = 1e-3f;
        rq.t_max = config_.max_range_m;
        rq.layer = RayProxyLayer::kRanging;
        rq.query_time = header.sample_time_start +
                        RationalTime::FromNanoseconds(
                            static_cast<int64_t>(beam.time_offset_s * 1e9));

        std::vector<RayHit> hits = raycast.TraceRayMultiHit(rq, config_.max_echoes_per_beam);
        if (hits.empty()) {
            out_invalids.push_back({static_cast<uint32_t>(idx), LidarInvalidReason::kNoHit});
            continue;
        }

        std::sort(hits.begin(), hits.end(),
                  [](const RayHit& a, const RayHit& b) { return a.distance < b.distance; });

        float cumulative_layer_t = 1.0f;
        uint8_t echo_count = 0;
        LidarInvalidReason last_reason = LidarInvalidReason::kNoHit;

        for (const RayHit& hit : hits) {
            if (!hit.hit) continue;
            if (hit.distance < config_.min_range_m || hit.distance > config_.max_range_m) {
                last_reason = LidarInvalidReason::kOutOfRange;
                if (!hit.is_transparent) break;
                continue;
            }

            Vec3f n_world = hit.normal.Normalized();
            float cos_theta = std::max(0.0f, (-dir_world).Dot(n_world));
            float incidence_rad = std::acos(std::clamp(cos_theta, 0.0f, 1.0f));

            MaterialEvalResult mat_eval;
            mat_eval.valid = true;
            mat_eval.reflectance = 0.5f;
            mat_eval.transmittance = hit.is_transparent ? 0.8f : 0.0f;

            if (materials != nullptr && hit.material.IsValid()) {
                MaterialQuery mq;
                mq.domain = MaterialDomain::kLidar;
                mq.wavelength_nm = config_.wavelength_nm;
                mq.incidence_angle_rad = incidence_rad;
                MaterialEvalResult queried = materials->Evaluate(hit.material, env_state, mq);
                if (queried.valid) {
                    mat_eval = queried;
                }
            }

            float rho_eff = std::max(0.0f, mat_eval.reflectance) +
                            std::max(0.0f, mat_eval.retro_reflection);

            float t_atm = (config_.fixed_one_way_transmittance >= 0.0f)
                              ? config_.fixed_one_way_transmittance
                              : std::exp(-std::max(0.0f, env_state.fog_extinction_inv_m) *
                                         hit.distance);
            float t_total = t_atm * cumulative_layer_t;

            if (rho_eff <= 0.0f) {
                last_reason = LidarInvalidReason::kZeroReflectance;
            } else {
                float rx_energy = ComputeLidarDiffuseEchoEnergy(
                    config_.system_constant_k, config_.tx_energy_j,
                    rho_eff, cos_theta, t_total, hit.distance);

                float measured_range = hit.distance;
                float measured_energy = rx_energy;

                if (realistic) {
                    if (config_.range_noise_stddev_m > 0.0f) {
                        measured_range += static_cast<float>(
                            rng.NextGaussian(0.0, config_.range_noise_stddev_m));
                    }
                    if (config_.intensity_noise_stddev > 0.0f) {
                        measured_energy += static_cast<float>(
                            rng.NextGaussian(0.0, config_.intensity_noise_stddev));
                    }
                    if (has_drift_fault) {
                        measured_range += drift_fault.scalar_drift;
                    }
                    measured_range = std::max(config_.min_range_m, measured_range);
                    measured_energy = std::max(0.0f, measured_energy);
                }

                if (measured_energy < config_.detection_threshold) {
                    last_reason = LidarInvalidReason::kBelowThreshold;
                } else {
                    LidarPoint pt;
                    pt.range_m = measured_range;
                    pt.position_sensor = dir_sensor * measured_range;
                    pt.rx_energy = measured_energy;
                    pt.saturated = (measured_energy >= config_.saturation_energy);
                    pt.intensity = std::min(measured_energy, config_.saturation_energy);
                    pt.ring_id = beam.ring_id;
                    pt.echo_index = echo_count;
                    pt.relative_time_s = beam.time_offset_s;
                    pt.hit_entity = hit.entity;
                    pt.material = hit.material;
                    out_points.push_back(pt);
                    ++echo_count;
                    if (echo_count >= config_.max_echoes_per_beam) break;
                }
            }

            if (hit.is_transparent || mat_eval.transmittance > 1e-4f) {
                cumulative_layer_t *= std::clamp(mat_eval.transmittance, 0.0f, 1.0f);
                if (cumulative_layer_t <= 1e-4f) break;
            } else {
                break;  // Opaque surface terminates ray.
            }
        }

        if (echo_count == 0) {
            out_invalids.push_back({static_cast<uint32_t>(idx), last_reason});
        }
    }
}

LidarScanOutput LidarSensor::CaptureFullScan(const Transform3f& vehicle_pose_world,
                                             const DynamicSurfaceState& env_state,
                                             const IRaycastBackend& raycast,
                                             const IMaterialDatabase* materials,
                                             const SensorSampleHeader& header,
                                             uint64_t scenario_seed,
                                             FaultInjectionController* faults) {
    if (header.mode == MeasurementMode::kRealistic && faults != nullptr) {
        FaultSpec freeze_spec{};
        if (faults->HasActiveFault(config_.sensor_id, FaultStage::kOutput, FaultType::kFreeze,
                                   header.sample_time_end, &freeze_spec) &&
            has_last_scan_) {
            faults->RecordInjection(freeze_spec, header.sample_time_end, header.sample_id,
                                    "lidar_output_frozen");
            LidarScanOutput frozen = last_scan_;
            frozen.header = header;  // Preserve original sample timestamp/header metadata.
            return frozen;
        }
    }

    std::vector<size_t> all_indices(config_.firing_table.size());
    for (size_t i = 0; i < all_indices.size(); ++i) all_indices[i] = i;

    LidarScanOutput out;
    out.header = header;
    out.complete = true;
    out.accumulated_azimuth_deg = config_.horizontal_fov_deg;
    TraceBeams(all_indices, vehicle_pose_world, env_state, raycast, materials,
               header, scenario_seed, faults, out.points, out.invalid_beams);

    last_scan_ = out;
    has_last_scan_ = true;
    return out;
}

LidarScanOutput LidarSensor::AccumulatePartialScan(float azimuth_start_deg,
                                                   float azimuth_span_deg,
                                                   const Transform3f& vehicle_pose_world,
                                                   const DynamicSurfaceState& env_state,
                                                   const IRaycastBackend& raycast,
                                                   const IMaterialDatabase* materials,
                                                   const SensorSampleHeader& header,
                                                   uint64_t scenario_seed,
                                                   FaultInjectionController* faults) {
    std::vector<size_t> slice_indices;
    for (size_t i = 0; i < config_.firing_table.size(); ++i) {
        float az_deg = config_.firing_table[i].azimuth_rad * 180.0f / kPiF;
        if (AzimuthInSpanDeg(az_deg, azimuth_start_deg, azimuth_span_deg)) {
            slice_indices.push_back(i);
        }
    }

    TraceBeams(slice_indices, vehicle_pose_world, env_state, raycast, materials,
               header, scenario_seed, faults, accumulated_points_, accumulated_invalids_);

    accumulated_azimuth_deg_ += std::max(0.0f, azimuth_span_deg);

    LidarScanOutput out;
    out.header = header;
    out.accumulated_azimuth_deg = accumulated_azimuth_deg_;

    if (accumulated_azimuth_deg_ >= config_.horizontal_fov_deg - 1e-3f) {
        out.complete = true;
        out.points = std::move(accumulated_points_);
        out.invalid_beams = std::move(accumulated_invalids_);
        ResetAccumulator();
        last_scan_ = out;
        has_last_scan_ = true;
    } else {
        out.complete = false;
    }
    return out;
}

}  // namespace gs
