#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "engine/core/interfaces/sim_interfaces.hpp"
#include "engine/core/math/math_types.hpp"
#include "engine/core/types/common_types.hpp"
#include "sensors/stream_registry.hpp"

namespace gs {

struct LidarBeamSpec {
    uint16_t ring_id = 0;
    float azimuth_rad = 0.0f;    // In sensor frame: 0 = +x forward, +pi/2 = +y left.
    float elevation_rad = 0.0f;  // Positive upward (+z).
    float time_offset_s = 0.0f;  // Relative to scan start.
};

enum class LidarEchoSelectionMode : uint8_t {
    kAllOrdered = 0,
    kStrongest = 1,
    kLast = 2,
    kDualStrongestLast = 3,
};

struct LidarConfig {
    std::string sensor_id = "lidar";
    float wavelength_nm = 905.0f;  // 905 nm or 1550 nm
    float tx_energy_j = 1.0f;      // E_tx
    float system_constant_k = 1.0f; // K (aperture + receiver optical efficiency)
    float min_range_m = 0.2f;
    float max_range_m = 200.0f;
    float detection_threshold = 1e-5f;
    float saturation_energy = 10.0f;
    uint32_t max_echoes_per_beam = 2;
    float range_noise_stddev_m = 0.02f;
    float intensity_noise_stddev = 0.005f;
    float rotation_hz = 10.0f;
    float horizontal_fov_deg = 360.0f;
    // Optional explicit one-way atmospheric transmittance T(R) override if >= 0;
    // when < 0 (default), computes exp(-env.fog_extinction_inv_m * R).
    float fixed_one_way_transmittance = -1.0f;
    // Per-beam divergence, motion distortion, and echo selection settings.
    float beam_divergence_rad = 0.002f;  // Full-angle beam divergence (~2 mrad)
    uint32_t sub_rays_per_beam = 1;      // 1 = center ray; 5 = center + 4 circumferential cone sub-rays
    bool enable_motion_distortion = false;
    bool output_deskewed_points = false;
    float scan_period_s = 0.1f;          // Full scan duration in seconds (10 Hz default)
    LidarEchoSelectionMode echo_selection_mode = LidarEchoSelectionMode::kAllOrdered;
    uint8_t ranging_cull_mask = 0xFFu;   // Acceleration structure instance mask for ranging proxies
    Transform3f mount_t_vehicle_sensor = Transform3f::Identity();
    std::vector<LidarBeamSpec> firing_table;
};

enum class LidarInvalidReason : uint8_t {
    kValid = 0,
    kNoHit = 1,
    kOutOfRange = 2,
    kZeroReflectance = 3,
    kBelowThreshold = 4,
    kFaultBeamDrop = 5,
};

struct LidarPoint {
    Vec3f position_sensor{};  // Meters in sensor frame (x forward, y left, z up)
    float range_m = 0.0f;
    float rx_energy = 0.0f;
    float intensity = 0.0f;   // Clamped at saturation_energy
    bool saturated = false;
    uint16_t ring_id = 0;
    uint8_t echo_index = 0;   // 0 = first echo, 1 = second echo, ...
    float relative_time_s = 0.0f;
    EntityId hit_entity{};
    MaterialHandle material{};
};

struct LidarBeamDiagnostic {
    uint32_t beam_index = 0;
    LidarInvalidReason reason = LidarInvalidReason::kValid;
};

struct LidarScanOutput {
    SensorSampleHeader header{};
    bool complete = false;
    float accumulated_azimuth_deg = 0.0f;
    std::vector<LidarPoint> points;
    std::vector<LidarBeamDiagnostic> invalid_beams;
};

// Rigid pose interpolation (linear translation + shortest-arc quaternion SLERP).
Transform3f InterpolatePose(const Transform3f& start, const Transform3f& end, float alpha);

// Reference diffuse LiDAR echo model:
// E_rx = K * E_tx * rho(lambda) * max(0, cos(theta)) * T(R)^2 / R^2
float ComputeLidarDiffuseEchoEnergy(float system_k,
                                    float tx_energy,
                                    float reflectance,
                                    float cos_theta,
                                    float one_way_transmittance,
                                    float range_m);

// Generates a uniform rotating LiDAR firing table covering [0, 360) deg azimuth.
std::vector<LidarBeamSpec> MakeUniformLidarFiringTable(uint16_t num_rings,
                                                       uint32_t azimuth_steps,
                                                       float min_elev_deg,
                                                       float max_elev_deg,
                                                       float rotation_hz);

// Resolves effective scan period in seconds: honors an explicitly customized scan_period_s
// (different from the 0.1 s default), otherwise derives 1 / rotation_hz when rotation_hz > 0.
float ResolveLidarScanPeriodSeconds(const LidarConfig& cfg);

class LidarSensor {
public:
    explicit LidarSensor(LidarConfig config);

    const LidarConfig& Config() const { return config_; }

    // Evaluates all beams in config.firing_table for a full scan at a single pose.
    LidarScanOutput CaptureFullScan(const Transform3f& vehicle_pose_world,
                                    const DynamicSurfaceState& env_state,
                                    const IRaycastBackend& raycast,
                                    const IMaterialDatabase* materials,
                                    const SensorSampleHeader& header,
                                    uint64_t scenario_seed = 0,
                                    FaultInjectionController* faults = nullptr);

    // Evaluates all beams with per-beam pose interpolation between vehicle_pose_start and
    // vehicle_pose_end using alpha = clamp(beam.time_offset_s / scan_period_s, 0, 1).
    // Produces true rotating LiDAR motion skew when output_deskewed_points == false,
    // or motion-compensated (deskewed) points in scan-start sensor frame when true.
    LidarScanOutput CaptureFullScanWithMotion(const Transform3f& vehicle_pose_start,
                                              const Transform3f& vehicle_pose_end,
                                              const DynamicSurfaceState& env_state,
                                              const IRaycastBackend& raycast,
                                              const IMaterialDatabase* materials,
                                              const SensorSampleHeader& header,
                                              uint64_t scenario_seed = 0,
                                              FaultInjectionController* faults = nullptr);

    // Cross-step partial scan accumulator (e.g. 10 Hz LiDAR stepped at 30 Hz => 120 deg/step).
    // Returns complete=false while accumulating; on reaching horizontal_fov_deg returns complete=true
    // with the full accumulated scan and resets the accumulator for the next revolution.
    LidarScanOutput AccumulatePartialScan(float azimuth_start_deg,
                                          float azimuth_span_deg,
                                          const Transform3f& vehicle_pose_world,
                                          const DynamicSurfaceState& env_state,
                                          const IRaycastBackend& raycast,
                                          const IMaterialDatabase* materials,
                                          const SensorSampleHeader& header,
                                          uint64_t scenario_seed = 0,
                                          FaultInjectionController* faults = nullptr);

    void ResetAccumulator();

    // Exports a LiDAR scan to standard PCL .pcd v0.7 format (ASCII or binary)
    // with fields: x y z intensity ring echo_index rel_time.
    static bool SaveScanAsPcd(const std::string& path,
                              const LidarScanOutput& scan,
                              bool binary = false,
                              std::string* error_out = nullptr);

private:
    void TraceBeams(const std::vector<size_t>& beam_indices,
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
                    std::vector<LidarBeamDiagnostic>& out_invalids);

    LidarConfig config_;
    float accumulated_azimuth_deg_ = 0.0f;
    std::vector<LidarPoint> accumulated_points_;
    std::vector<LidarBeamDiagnostic> accumulated_invalids_;
    bool has_last_scan_ = false;
    LidarScanOutput last_scan_{};
};

}  // namespace gs
