#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "engine/core/interfaces/sim_interfaces.hpp"
#include "engine/core/math/math_types.hpp"
#include "engine/core/types/common_types.hpp"
#include "sensors/stream_registry.hpp"

namespace gs {

// Temperature-corrected speed of sound in dry air (m/s): c(T) = 331.3 + 0.606 * T_c.
// At ~19.3 C, c ~ 343.0 m/s.
float SpeedOfSoundMps(float temperature_c);

struct UssConfig {
    std::string sensor_id = "uss_fl";
    float frequency_hz = 40000.0f;  // 40 kHz (~8.58 mm wavelength at 343 m/s)
    float min_range_m = 0.25f;      // Ringing blind zone upper bound (meters)
    float max_range_m = 5.0f;
    float horizontal_fov_rad = 60.0f * kPiF / 180.0f;
    float vertical_fov_rad = 30.0f * kPiF / 180.0f;
    uint32_t rays_horizontal = 7;
    uint32_t rays_vertical = 3;
    float detection_threshold = 1e-4f;
    float device_fixed_delay_s = 0.0f;
    float tof_noise_stddev_s = 1.5e-5f;  // Realistic mode ToF noise
    float crosstalk_coupling = 0.15f;
    bool enable_multipath = true;
    Transform3f mount_t_vehicle_sensor = Transform3f::Identity();
};

struct UssAdjacentProbe {
    std::string probe_id;
    Vec3f world_position{};
    Vec3f world_direction{1.0f, 0.0f, 0.0f};
    bool transmitting = false;
    float tx_time_offset_s = 0.0f;
    float tx_power = 1.0f;
};

enum class UssStatus : uint8_t {
    kValid = 0,
    kNoEcho = 1,
    kBlindZoneRejected = 2,
    kOutOfRange = 3,
    kFaultFreeze = 4,
};

struct UssEchoCandidate {
    float tof_s = 0.0f;
    float path_length_m = 0.0f;
    float strength = 0.0f;
    bool is_multipath = false;
    bool is_crosstalk = false;
};

struct UssMeasurement {
    SensorSampleHeader header{};
    UssStatus status = UssStatus::kNoEcho;
    bool valid = false;
    float tof_s = 0.0f;                // Arrival time including device_fixed_delay_s
    float range_m = 0.0f;              // 0 when invalid/blind-zone; NEVER clamps to min_range_m
    float strength = 0.0f;
    float speed_of_sound_mps = 343.0f;
    float wavelength_m = 0.008575f;
    bool crosstalk_detected = false;
    std::vector<UssEchoCandidate> candidates;
};

class UssSensor {
public:
    explicit UssSensor(UssConfig config);

    const UssConfig& Config() const { return config_; }

    UssMeasurement Measure(const Transform3f& vehicle_pose_world,
                           const DynamicSurfaceState& env_state,
                           const IRaycastBackend& raycast,
                           const IMaterialDatabase* materials,
                           const SensorSampleHeader& header,
                           const std::vector<UssAdjacentProbe>& adjacent_probes = {},
                           uint64_t scenario_seed = 0,
                           FaultInjectionController* faults = nullptr);

private:
    float BeamGain(float az_rad, float el_rad) const;

    UssConfig config_;
    bool has_last_measurement_ = false;
    UssMeasurement last_measurement_{};
};

}  // namespace gs
