#include "sensors/lidar/lidar_sensor.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <locale>
#include <sstream>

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

inline void BuildOrthonormalBasis(const Vec3f& n, Vec3f& t, Vec3f& b) {
    Vec3f up = (std::abs(n.z) < 0.999f) ? Vec3f{0.0f, 0.0f, 1.0f} : Vec3f{1.0f, 0.0f, 0.0f};
    t = up.Cross(n).Normalized();
    b = n.Cross(t).Normalized();
}

struct EchoCluster {
    float weighted_range_sum = 0.0f;
    float total_energy = 0.0f;
    float peak_sub_energy = -1.0f;
    float range_m = 0.0f;
    EntityId hit_entity{};
    MaterialHandle material{};
};

std::vector<EchoCluster> SelectEchoes(std::vector<EchoCluster> clusters,
                                      LidarEchoSelectionMode mode,
                                      uint32_t max_echoes) {
    if (clusters.empty() || max_echoes == 0) return {};

    std::sort(clusters.begin(), clusters.end(),
              [](const EchoCluster& a, const EchoCluster& b) { return a.range_m < b.range_m; });

    switch (mode) {
        case LidarEchoSelectionMode::kAllOrdered: {
            if (clusters.size() > max_echoes) clusters.resize(max_echoes);
            return clusters;
        }
        case LidarEchoSelectionMode::kStrongest: {
            auto best = std::max_element(
                clusters.begin(), clusters.end(),
                [](const EchoCluster& a, const EchoCluster& b) { return a.total_energy < b.total_energy; });
            return {*best};
        }
        case LidarEchoSelectionMode::kLast: {
            return {clusters.back()};
        }
        case LidarEchoSelectionMode::kDualStrongestLast: {
            size_t best_idx = 0;
            for (size_t i = 1; i < clusters.size(); ++i) {
                if (clusters[i].total_energy > clusters[best_idx].total_energy) {
                    best_idx = i;
                }
            }
            size_t last_idx = clusters.size() - 1;
            std::vector<EchoCluster> out;
            out.push_back(clusters[best_idx]);
            if (last_idx != best_idx && max_echoes >= 2) {
                out.push_back(clusters[last_idx]);
            }
            std::sort(out.begin(), out.end(),
                      [](const EchoCluster& a, const EchoCluster& b) { return a.range_m < b.range_m; });
            return out;
        }
    }
    return clusters;
}

}  // namespace

Transform3f InterpolatePose(const Transform3f& start, const Transform3f& end, float alpha) {
    float a = std::clamp(alpha, 0.0f, 1.0f);
    Transform3f out;
    out.translation = start.translation * (1.0f - a) + end.translation * a;
    out.rotation = Quatf::Slerp(start.rotation, end.rotation, a);
    return out;
}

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

float ResolveLidarScanPeriodSeconds(const LidarConfig& cfg) {
    constexpr float kDefaultScanPeriodS = 0.1f;
    const bool valid_scan_period =
        std::isfinite(cfg.scan_period_s) && cfg.scan_period_s > 1e-6f;
    const bool valid_rotation_hz =
        std::isfinite(cfg.rotation_hz) && cfg.rotation_hz > 1e-6f;
    if (valid_scan_period &&
        std::abs(cfg.scan_period_s - kDefaultScanPeriodS) > 1e-6f) {
        return cfg.scan_period_s;
    }
    if (valid_rotation_hz) {
        return 1.0f / cfg.rotation_hz;
    }
    return valid_scan_period ? cfg.scan_period_s : kDefaultScanPeriodS;
}

LidarSensor::LidarSensor(LidarConfig config) : config_(std::move(config)) {}

void LidarSensor::ResetAccumulator() {
    accumulated_azimuth_deg_ = 0.0f;
    accumulated_points_.clear();
    accumulated_invalids_.clear();
}

void LidarSensor::TraceBeams(const std::vector<size_t>& beam_indices,
                             const Transform3f& vehicle_pose_start,
                             const Transform3f& vehicle_pose_end,
                             bool use_motion_interp,
                             const DynamicSurfaceState& env_state,
                             const IRaycastBackend& raycast,
                             const IMaterialDatabase* materials,
                             const SensorSampleHeader& header,
                             uint64_t scenario_seed,
                             FaultInjectionController* faults,
                             std::vector<LidarPoint>& out_points,
                             std::vector<LidarBeamDiagnostic>& out_invalids) {
    Transform3f t_w_s_start = vehicle_pose_start * config_.mount_t_vehicle_sensor;
    Transform3f t_w_s_end = vehicle_pose_end * config_.mount_t_vehicle_sensor;
    Transform3f t_ref_inv = t_w_s_start.Inverse();
    bool realistic = (header.mode == MeasurementMode::kRealistic);

    const float scan_period_s = ResolveLidarScanPeriodSeconds(config_);
    const uint32_t sub_ray_count = (config_.sub_rays_per_beam >= 5u) ? 5u : 1u;
    const float sub_ray_weight = 1.0f / static_cast<float>(sub_ray_count);
    const float half_div_rad = 0.5f * std::max(0.0f, config_.beam_divergence_rad);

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

        float alpha = use_motion_interp ? std::clamp(beam.time_offset_s / scan_period_s, 0.0f, 1.0f)
                                        : 0.0f;
        Transform3f t_w_s = use_motion_interp ? InterpolatePose(t_w_s_start, t_w_s_end, alpha)
                                              : t_w_s_start;

        float cos_el = std::cos(beam.elevation_rad);
        Vec3f dir_sensor{
            cos_el * std::cos(beam.azimuth_rad),
            cos_el * std::sin(beam.azimuth_rad),
            std::sin(beam.elevation_rad),
        };
        dir_sensor = dir_sensor.Normalized();

        Vec3f basis_t{};
        Vec3f basis_b{};
        if (sub_ray_count > 1u && half_div_rad > 1e-6f) {
            BuildOrthonormalBasis(dir_sensor, basis_t, basis_b);
        }

        const uint32_t query_max_hits =
            (config_.echo_selection_mode == LidarEchoSelectionMode::kAllOrdered)
                ? config_.max_echoes_per_beam
                : std::max<uint32_t>(config_.max_echoes_per_beam, 4u);
        std::vector<EchoCluster> clusters;
        LidarInvalidReason last_reason = LidarInvalidReason::kNoHit;

        for (uint32_t sub = 0; sub < sub_ray_count; ++sub) {
            Vec3f sub_dir_sensor = dir_sensor;
            if (sub > 0u && half_div_rad > 1e-6f) {
                float phi = static_cast<float>(sub - 1u) * (2.0f * kPiF / static_cast<float>(sub_ray_count - 1u));
                sub_dir_sensor =
                    (dir_sensor * std::cos(half_div_rad) +
                     (basis_t * std::cos(phi) + basis_b * std::sin(phi)) * std::sin(half_div_rad))
                        .Normalized();
            }

            Vec3f dir_world = t_w_s.TransformDirection(sub_dir_sensor).Normalized();

            RayQuery rq;
            rq.origin = t_w_s.translation;
            rq.direction = dir_world;
            rq.t_min = 1e-3f;
            rq.t_max = config_.max_range_m;
            rq.layer = RayProxyLayer::kRanging;
            rq.instance_mask = static_cast<uint32_t>(config_.ranging_cull_mask);
            rq.query_time = header.sample_time_start +
                            RationalTime::FromNanoseconds(
                                static_cast<int64_t>(beam.time_offset_s * 1e9));

            std::vector<RayHit> hits = raycast.TraceRayMultiHit(rq, query_max_hits);
            if (hits.empty()) {
                continue;
            }

            std::sort(hits.begin(), hits.end(),
                      [](const RayHit& a, const RayHit& b) { return a.distance < b.distance; });

            float cumulative_layer_t = 1.0f;
            for (const RayHit& hit : hits) {
                if (!hit.hit) continue;
                if (hit.distance < config_.min_range_m || hit.distance > config_.max_range_m) {
                    if (last_reason == LidarInvalidReason::kNoHit) {
                        last_reason = LidarInvalidReason::kOutOfRange;
                    }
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
                    // Evaluate diffuse reflectance at normal incidence (0 rad) so MaterialDatabase's
                    // angular_falloff_vs_rad is not double-counted on top of ComputeLidarDiffuseEchoEnergy's
                    // Lambertian cos(theta) factor (matching GPU lidar_rt.comp and docs/sensor-system.md).
                    MaterialQuery mq;
                    mq.domain = MaterialDomain::kLidar;
                    mq.wavelength_nm = config_.wavelength_nm;
                    mq.incidence_angle_rad = 0.0f;
                    MaterialEvalResult queried = materials->Evaluate(hit.material, env_state, mq);
                    if (queried.valid) {
                        mat_eval = queried;
                        // Preserve directional retro-reflective lobe roll-off vs true incidence angle.
                        if (queried.retro_reflection > 0.0f && incidence_rad > 1e-4f) {
                            MaterialQuery mq_retro = mq;
                            mq_retro.incidence_angle_rad = incidence_rad;
                            MaterialEvalResult retro_eval =
                                materials->Evaluate(hit.material, env_state, mq_retro);
                            if (retro_eval.valid) {
                                mat_eval.retro_reflection = retro_eval.retro_reflection;
                            }
                        }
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
                                          rho_eff, cos_theta, t_total, hit.distance) *
                                      sub_ray_weight;

                    // Merge hits within pulse-width range bin across sub-rays.
                    float merge_tol = std::max(0.15f, hit.distance * 0.01f);
                    bool merged = false;
                    if (sub_ray_count > 1u) {
                        for (EchoCluster& cl : clusters) {
                            if (std::abs(cl.range_m - hit.distance) <= merge_tol) {
                                cl.weighted_range_sum += hit.distance * rx_energy;
                                cl.total_energy += rx_energy;
                                if (cl.total_energy > 0.0f) {
                                    cl.range_m = cl.weighted_range_sum / cl.total_energy;
                                }
                                if (rx_energy > cl.peak_sub_energy) {
                                    cl.peak_sub_energy = rx_energy;
                                    cl.hit_entity = hit.entity;
                                    cl.material = hit.material;
                                }
                                merged = true;
                                break;
                            }
                        }
                    }
                    if (!merged) {
                        EchoCluster cl;
                        cl.weighted_range_sum = hit.distance * rx_energy;
                        cl.total_energy = rx_energy;
                        cl.peak_sub_energy = rx_energy;
                        cl.range_m = hit.distance;
                        cl.hit_entity = hit.entity;
                        cl.material = hit.material;
                        clusters.push_back(cl);
                    }
                }

                if (hit.is_transparent || mat_eval.transmittance > 1e-4f) {
                    cumulative_layer_t *= std::clamp(mat_eval.transmittance, 0.0f, 1.0f);
                    if (cumulative_layer_t <= 1e-4f) break;
                } else {
                    break;  // Opaque surface terminates ray.
                }
            }
        }

        // Apply noise, threshold, and echo selection mode.
        std::vector<EchoCluster> valid_clusters;
        valid_clusters.reserve(clusters.size());
        for (EchoCluster& cl : clusters) {
            float measured_range = cl.range_m;
            float measured_energy = cl.total_energy;

            if (realistic) {
                if (config_.range_noise_stddev_m > 0.0f) {
                    measured_range += static_cast<float>(
                        rng.NextGaussian(0.0, config_.range_noise_stddev_m));
                }
                if (config_.intensity_noise_stddev > 0.0f) {
                    float noise_floor = config_.detection_threshold * 0.1f;
                    float sigma_energy =
                        std::max(noise_floor, config_.intensity_noise_stddev * measured_energy);
                    measured_energy += static_cast<float>(rng.NextGaussian(0.0, sigma_energy));
                }
                if (has_drift_fault) {
                    measured_range += drift_fault.scalar_drift;
                }
                measured_range = std::max(config_.min_range_m, measured_range);
                measured_energy = std::max(0.0f, measured_energy);
            }

            if (measured_energy < config_.detection_threshold) {
                last_reason = LidarInvalidReason::kBelowThreshold;
                continue;
            }
            cl.range_m = measured_range;
            cl.total_energy = measured_energy;
            valid_clusters.push_back(cl);
        }

        std::vector<EchoCluster> selected =
            SelectEchoes(std::move(valid_clusters), config_.echo_selection_mode,
                         config_.max_echoes_per_beam);

        Vec3f dir_world_center = t_w_s.TransformDirection(dir_sensor).Normalized();
        uint8_t echo_count = 0;
        for (const EchoCluster& cl : selected) {
            LidarPoint pt;
            pt.range_m = cl.range_m;
            if (use_motion_interp && config_.output_deskewed_points) {
                Vec3f hit_world = t_w_s.translation + dir_world_center * cl.range_m;
                pt.position_sensor = t_ref_inv.TransformPoint(hit_world);
            } else {
                pt.position_sensor = dir_sensor * cl.range_m;
            }
            pt.rx_energy = cl.total_energy;
            pt.saturated = (cl.total_energy >= config_.saturation_energy);
            pt.intensity = std::min(cl.total_energy, config_.saturation_energy);
            pt.ring_id = beam.ring_id;
            pt.echo_index = echo_count;
            pt.relative_time_s = beam.time_offset_s;
            pt.hit_entity = cl.hit_entity;
            pt.material = cl.material;
            out_points.push_back(pt);
            ++echo_count;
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
    return CaptureFullScanWithMotion(vehicle_pose_world, vehicle_pose_world, env_state, raycast,
                                     materials, header, scenario_seed, faults);
}

LidarScanOutput LidarSensor::CaptureFullScanWithMotion(const Transform3f& vehicle_pose_start,
                                                       const Transform3f& vehicle_pose_end,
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

    const bool poses_differ =
        (vehicle_pose_end.translation - vehicle_pose_start.translation).LengthSq() > 1e-12f ||
        std::abs(vehicle_pose_start.rotation.x * vehicle_pose_end.rotation.x +
                 vehicle_pose_start.rotation.y * vehicle_pose_end.rotation.y +
                 vehicle_pose_start.rotation.z * vehicle_pose_end.rotation.z +
                 vehicle_pose_start.rotation.w * vehicle_pose_end.rotation.w) < 1.0f - 1e-6f;
    const bool use_motion = config_.enable_motion_distortion && poses_differ;

    LidarScanOutput out;
    out.header = header;
    out.complete = true;
    out.accumulated_azimuth_deg = config_.horizontal_fov_deg;
    TraceBeams(all_indices, vehicle_pose_start, vehicle_pose_end, use_motion, env_state, raycast,
               materials, header, scenario_seed, faults, out.points, out.invalid_beams);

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

    TraceBeams(slice_indices, vehicle_pose_world, vehicle_pose_world, false, env_state, raycast,
               materials, header, scenario_seed, faults, accumulated_points_, accumulated_invalids_);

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

bool LidarSensor::SaveScanAsPcd(const std::string& path,
                                const LidarScanOutput& scan,
                                bool binary,
                                std::string* error_out) {
    if (path.empty()) {
        if (error_out) *error_out = "PCD output path is empty";
        return false;
    }

    // Filter out non-finite points BEFORE emitting header WIDTH/POINTS so header matches payload.
    std::vector<const LidarPoint*> valid_points;
    valid_points.reserve(scan.points.size());
    for (const LidarPoint& pt : scan.points) {
        if (std::isfinite(pt.position_sensor.x) &&
            std::isfinite(pt.position_sensor.y) &&
            std::isfinite(pt.position_sensor.z) &&
            std::isfinite(pt.intensity) &&
            std::isfinite(pt.relative_time_s)) {
            valid_points.push_back(&pt);
        }
    }

    std::error_code ec;
    std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path(), ec);
    }

    std::ios::openmode mode = std::ios::out | std::ios::trunc;
    if (binary) {
        mode |= std::ios::binary;
    }
    std::ofstream ofs(path, mode);
    if (!ofs.is_open()) {
        if (error_out) *error_out = "Failed to open PCD output file: " + path;
        return false;
    }
    ofs.imbue(std::locale::classic());

    const size_t n = valid_points.size();
    std::ostringstream hdr;
    hdr.imbue(std::locale::classic());
    hdr << "# .PCD v0.7 - Point Cloud Data file format\n";
    hdr << "VERSION 0.7\n";
    hdr << "FIELDS x y z intensity ring echo_index rel_time\n";
    hdr << "SIZE 4 4 4 4 2 1 4\n";
    hdr << "TYPE F F F F U U F\n";
    hdr << "COUNT 1 1 1 1 1 1 1\n";
    hdr << "WIDTH " << n << "\n";
    hdr << "HEIGHT 1\n";
    hdr << "VIEWPOINT 0 0 0 1 0 0 0\n";
    hdr << "POINTS " << n << "\n";
    hdr << "DATA " << (binary ? "binary" : "ascii") << "\n";

    const std::string hdr_str = hdr.str();
    ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    if (!ofs.good()) {
        if (error_out) *error_out = "I/O error while writing PCD header: " + path;
        return false;
    }

    if (binary) {
        for (const LidarPoint* pt_ptr : valid_points) {
            const LidarPoint& pt = *pt_ptr;
            const float vals[4] = {
                pt.position_sensor.x,
                pt.position_sensor.y,
                pt.position_sensor.z,
                pt.intensity,
            };
            const uint16_t ring = pt.ring_id;
            const uint8_t echo = pt.echo_index;
            const float rel_t = pt.relative_time_s;
            ofs.write(reinterpret_cast<const char*>(vals), sizeof(vals));
            ofs.write(reinterpret_cast<const char*>(&ring), sizeof(ring));
            ofs.write(reinterpret_cast<const char*>(&echo), sizeof(echo));
            ofs.write(reinterpret_cast<const char*>(&rel_t), sizeof(rel_t));
            if (!ofs.good()) {
                if (error_out) *error_out = "I/O error while writing binary PCD payload: " + path;
                return false;
            }
        }
    } else {
        ofs << std::fixed << std::setprecision(6);
        for (const LidarPoint* pt_ptr : valid_points) {
            const LidarPoint& pt = *pt_ptr;
            ofs << pt.position_sensor.x << ' '
                << pt.position_sensor.y << ' '
                << pt.position_sensor.z << ' '
                << pt.intensity << ' '
                << pt.ring_id << ' '
                << static_cast<uint32_t>(pt.echo_index) << ' '
                << pt.relative_time_s << '\n';
            if (!ofs.good()) {
                if (error_out) *error_out = "I/O error while writing ASCII PCD payload: " + path;
                return false;
            }
        }
    }

    ofs.flush();
    if (!ofs.good()) {
        if (error_out) *error_out = "I/O error while flushing PCD file: " + path;
        return false;
    }
    return true;
}

}  // namespace gs
