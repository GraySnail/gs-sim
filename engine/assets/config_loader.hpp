#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/assets/mesh_asset.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"

namespace gs {

// Structured validation diagnostic matching docs/operations.md.
struct ConfigDiagnostic {
    SimErrorCode code = SimErrorCode::kOk;
    std::string file;
    std::string field_path;
    std::string conflicting_value;
    std::vector<std::string> dependencies;
    std::string message;
};

enum class StateSamplingMode : uint8_t {
    kInterpolate = 0,
    kLatest = 1,
    kExtrapolate = 2,
    kAnalyticOnly = 3,
};

enum class OnUnavailablePolicy : uint8_t {
    kReportInvalid = 0,
    kHoldLast = 1,
    kError = 2,
};

enum class SensorType : uint8_t {
    kChassis = 0,
    kCamera = 1,
    kLidar = 2,
    kRadar = 3,
    kUltrasonic = 4,
    kImu = 5,
    kGnss = 6,
};

enum class CameraProjection : uint8_t {
    kPinhole = 0,
    kFisheye = 1,
    kBrownConrady = 2,
    kKannalaBrandt = 3,
    kFTheta = 4,
    kMei = 5,
    kLut = 6,
};

struct TimeConfig {
    SteppingMode mode = SteppingMode::kSynchronous;
    std::optional<RationalTime> step_period;
    bool tick_period_auto = false;
    std::optional<RationalTime> tick_period;
    CompletionLevel completion = CompletionLevel::kCallbackCompleted;
    int64_t step_timeout_ms = 5000;
    bool strict = false;
};

struct RunConfig {
    uint32_t schema_version = 1;
    std::string source_file;
    std::string engine_config_ref;
    std::string rig_config_ref;
    std::string resolved_engine_config;
    std::string resolved_rig_config;
    std::string use_case = "sil";  // "sil" or "hil"
    std::string scene;
    std::string resolved_scene;
    std::string map_package;
    std::string expected_map_version;  // Optional strict version assertion
    TimeConfig time{};
    uint64_t seed = 0;
    bool has_seed = false;
    bool strict_calibration = false;
};

struct StateSamplingGroupConfig {
    StateSamplingMode mode = StateSamplingMode::kInterpolate;
    bool has_mode = false;
    double max_horizon_ms = 0.0;
    bool has_max_horizon_ms = false;
    std::unordered_map<std::string, double> max_horizon_ms_by_role;
};

struct StateSamplingConfig {
    StateSamplingMode default_mode = StateSamplingMode::kInterpolate;
    std::string interpolation_position = "hermite";         // "linear", "hermite"
    std::string interpolation_orientation = "slerp";        // "slerp"
    std::string extrapolation_model = "constant_velocity";  // "constant_velocity", "constant_acceleration"
    double extrapolation_max_horizon_ms = 8.0;
    std::unordered_map<std::string, StateSamplingGroupConfig> groups;
    OnUnavailablePolicy on_unavailable = OnUnavailablePolicy::kReportInvalid;
};

struct EngineConfig {
    uint32_t schema_version = 1;
    std::string source_file;
    std::string time_representation = "rational";
    std::string logical_tick = "auto";
    bool collision_enabled = true;
    StateSamplingMode state_sampling_mode = StateSamplingMode::kInterpolate;
    OnUnavailablePolicy on_unavailable = OnUnavailablePolicy::kReportInvalid;
    StateSamplingConfig state_sampling{};
    std::string sensor_backend = "mock";  // "mock", "cpu", "vulkan"
    bool monitoring_enabled = true;
    std::string physics_backend = "jolt";
    double hil_compute_deadline_ms = 0.0;
    double hil_delivery_deadline_ms = 0.0;
    double hil_ack_deadline_ms = 0.0;
    double hil_control_deadline_ms = 0.0;
    bool map_streaming_enabled = true;
};

struct EgoConfig {
    std::string id;
    std::string model;
    double speed_mps = 0.0;
    bool has_speed_mps = false;
    double dynamics_hz = 0.0;
    int64_t dynamics_rate_num = 0;
    int64_t dynamics_rate_den = 1;
    bool provides_analytic_segments = true;
    std::string calibration_yaml;
    std::string tir_file;
    std::string fmu_file;
};

struct RigConfig {
    uint32_t schema_version = 1;
    std::string source_file;
    EgoConfig ego{};
    std::string sensor_config_ref;
    std::string resolved_sensor_config;
};

struct CameraSensorConfig {
    bool enable_rolling_shutter = false;
    double row_readout_time_s = 0.0;
    bool enable_auto_exposure = false;
    double exposure_ev = 0.0;
};

struct SensorConfig {
    std::string id;
    SensorType type = SensorType::kChassis;
    std::string calibration;
    double frequency_hz = 0.0;
    int64_t frequency_num = 0;
    int64_t frequency_den = 1;
    RationalTime phase{};
    MeasurementMode measurement = MeasurementMode::kIdeal;

    // Chassis-specific
    std::string fields;

    // Camera-specific
    CameraProjection projection = CameraProjection::kPinhole;
    int32_t width = 0;
    int32_t height = 0;
    PixelFormat pixel_format = PixelFormat::kRGB24;
    CameraSensorConfig camera{};
    bool enable_rolling_shutter = false;
    double row_readout_time_s = 0.0;
    bool enable_auto_exposure = false;
    double exposure_ev = 0.0;

    // LiDAR-specific
    double rotation_hz = 0.0;
    double horizontal_fov_deg = 360.0;
    std::string output;
};

struct SensorsConfig {
    uint32_t schema_version = 1;
    std::string source_file;
    std::vector<SensorConfig> sensors;
    std::unordered_map<std::string, size_t> id_to_index;

    const SensorConfig* Find(const std::string& id) const {
        auto it = id_to_index.find(id);
        return it == id_to_index.end() ? nullptr : &sensors[it->second];
    }
};

// Frozen, immutable-by-contract runtime configuration snapshot produced before Ready.
struct EffectiveConfig {
    bool frozen = false;
    uint32_t config_version = 1;
    std::string config_hash;
    RunConfig run{};
    EngineConfig engine{};
    RigConfig rig{};
    SensorsConfig sensors{};
    MapPackageManifest map_package{};

    bool IsFrozen() const { return frozen; }
    const SensorConfig* FindSensor(const std::string& sensor_id) const {
        return sensors.Find(sensor_id);
    }
};

struct ConfigLoadOptions {
    bool validate_map_package = true;
    bool allow_candidate_map = true;
};

struct ConfigLoadResult {
    bool ok = false;
    EffectiveConfig config{};
    std::vector<ConfigDiagnostic> diagnostics;

    bool HasError(SimErrorCode code) const {
        for (const auto& d : diagnostics) {
            if (d.code == code) return true;
        }
        return false;
    }
};

// Deterministically recompute EffectiveConfig::config_hash from all effective fields
// (useful when callers apply runtime overrides before freezing).
std::string RecomputeConfigHash(EffectiveConfig& cfg);

// Load and cross-module validate the 4-file YAML hierarchy starting from run.yaml.
// Resolves relative references from the declaring file, enforces single source of truth
// (frequency_hz & phase_s only in sensors.yaml), checks all 6 mandatory negative cases
// plus map package integrity, and freezes an EffectiveConfig on success.
ConfigLoadResult LoadEffectiveConfig(const std::string& run_yaml_path,
                                     const ConfigLoadOptions& options = {});

}  // namespace gs
