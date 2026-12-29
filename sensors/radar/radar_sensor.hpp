#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "engine/core/interfaces/sim_interfaces.hpp"
#include "engine/core/math/math_types.hpp"
#include "engine/core/types/common_types.hpp"
#include "sensors/stream_registry.hpp"

namespace gs {

struct RadarConfig {
    std::string sensor_id = "radar_front";
    float frequency_hz = 77.0e9f;
    float min_range_m = 0.5f;
    float max_range_m = 200.0f;
    float horizontal_fov_rad = 120.0f * kPiF / 180.0f;
    float vertical_fov_rad = 20.0f * kPiF / 180.0f;
    float reference_tx_gain_db = 40.0f;
    float default_rcs_dbm2 = 10.0f;
    float min_intensity_db = -60.0f;
    float range_noise_stddev_m = 0.1f;
    float azimuth_noise_stddev_rad = 0.005f;
    float radial_vel_noise_stddev_mps = 0.05f;
    float intensity_noise_stddev_db = 0.5f;
    Transform3f mount_t_vehicle_sensor = Transform3f::Identity();
};

struct RadarDetection {
    float range_m = 0.0f;
    float azimuth_rad = 0.0f;           // Sensor frame: +y left => positive azimuth.
    float elevation_rad = 0.0f;         // Sensor frame: +z up => positive elevation.
    float radial_velocity_mps = 0.0f;   // Negative when closing/approaching, positive when receding.
    float intensity_db = 0.0f;          // Combines RCS, angle response, and 1/R^4 attenuation.
    EntityId entity{};
};

struct RadarFrameOutput {
    SensorSampleHeader header{};
    std::vector<RadarDetection> detections;
};

class RadarSensor {
public:
    explicit RadarSensor(RadarConfig config);

    const RadarConfig& Config() const { return config_; }

    RadarFrameOutput Detect(const IWorldSnapshotView& snapshot,
                            const ActorSnapshot& ego_actor,
                            const IRaycastBackend* raycast,
                            const IMaterialDatabase* materials,
                            const SensorSampleHeader& header,
                            uint64_t scenario_seed = 0,
                            FaultInjectionController* faults = nullptr);

private:
    RadarConfig config_;
    bool has_last_frame_ = false;
    RadarFrameOutput last_frame_{};
};

}  // namespace gs
