#pragma once

#include <cstdint>
#include <string>

#include "engine/core/math/geo_coord.hpp"
#include "engine/core/math/math_types.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"
#include "sensors/stream_registry.hpp"

namespace gs {

struct GnssConfig {
    std::string sensor_id = "gnss";
    Vec3f antenna_lever_arm_vehicle{0.0f, 0.0f, 1.5f};  // Offset in vehicle frame (m)
    float pos_noise_horizontal_m = 0.5f;                // East/North 1-sigma (realistic)
    float pos_noise_vertical_m = 1.0f;                  // Up 1-sigma (realistic)
    float vel_noise_mps = 0.05f;                        // ENU velocity 1-sigma (realistic)
    RationalTime measurement_delay{};                   // Processing/receiver delay (realistic)
    bool enable_tunnel_lock_loss = true;
};

struct GnssInputState {
    EnuOrigin origin{};
    Vec3d vehicle_enu_pos_m{};  // Double-precision ENU position (e.g. ChunkedEnuPos::ToEnuDouble())
    Quatf vehicle_orientation_world = Quatf::Identity();
    Vec3f vehicle_velocity_world{};
    Vec3f vehicle_angular_vel_world{};
    bool in_tunnel = false;
};

enum class GnssFixStatus : uint8_t {
    kFix3D = 0,
    kNoGeoref = 1,
    kTunnelLockLoss = 2,
    kFaultLockLoss = 3,
    kFaultFreeze = 4,
};

struct GnssMeasurement {
    SensorSampleHeader header{};
    GnssFixStatus fix_status = GnssFixStatus::kFix3D;
    bool valid = false;
    Wgs84Coord wgs84{};                // Double precision (lon_deg, lat_deg, height_m)
    Vec3d antenna_enu_m{};             // Double precision antenna ENU
    Vec3f antenna_velocity_enu_mps{};  // v_vehicle + omega x r_world
    RationalTime delivery_time{};      // sample_time_end + delay
};

class GnssSensor {
public:
    explicit GnssSensor(GnssConfig config);

    const GnssConfig& Config() const { return config_; }

    GnssMeasurement Measure(const GnssInputState& state,
                            const SensorSampleHeader& header,
                            uint64_t scenario_seed = 0,
                            FaultInjectionController* faults = nullptr);

private:
    GnssConfig config_;
    bool has_last_measurement_ = false;
    GnssMeasurement last_measurement_{};
};

}  // namespace gs
