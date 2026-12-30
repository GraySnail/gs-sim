#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "engine/core/interfaces/sim_interfaces.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"
#include "simulation/control/vehicle_control.hpp"
#include "simulation/scenario/scenario_executor.hpp"
#include "simulation/scenario/traffic_manager.hpp"
#include "simulation/vehicle/fmi2_vehicle_model.hpp"
#include "simulation/vehicle/four_wheel_dynamics.hpp"

namespace gs {

// Unified, deterministic world-state checkpoint carrying all simulation subsystems
// (14-DOF Ego dynamics, FMI 2.0 FMU state, VehicleControlManager authorities/latches,
// ScenarioExecutor triggers/completions, NpcLodManager, TrafficManager Frenet/IDM/MOBIL/RNG,
// active scenario motion models, weather surface, optional scheduler state, and legacy fields)
// with canonical FNV-1a 64-bit state digest verification.
struct WorldCheckpoint {
    uint32_t schema_version = 2;
    RunBatchId run_batch = 1;
    RationalTime sim_time{0, 1};
    uint64_t state_version = 0;
    std::string map_id;
    uint32_t road_version = 1;

    std::optional<FourWheelCheckpointState> ego_four_wheel;
    std::optional<Fmi2CheckpointState> ego_fmi2;
    std::optional<VehicleControlCheckpointState> ego_control;
    std::optional<ScenarioExecutorCheckpointState> scenario_executor;
    std::optional<NpcLodCheckpointState> npc_lod;
    std::optional<TrafficManagerCheckpointState> traffic_manager;
    std::map<EntityId, ParametricMotionModelCheckpoint> parametric_models;
    std::map<EntityId, KinematicMotionModelCheckpoint> kinematic_models;
    std::optional<DynamicSurfaceState> weather_surface;

    // Optional opaque scheduler JSON payload (keeps sim_world decoupled from sim_runtime).
    nlohmann::json scheduler_state = nlohmann::json();
    // Backward-compatible container for any legacy SimEngineApp world_state_blob fields.
    nlohmann::json legacy_fields = nlohmann::json::object();

    // Deterministic FNV-1a 64-bit state digest (auto-populated during ToJsonObject/ToBinary).
    uint64_t state_digest = 0;

    // Compute canonical 64-bit FNV-1a digest over all checkpoint state (excluding state_digest).
    uint64_t ComputeDigest() const;

    nlohmann::json ToJsonObject() const;
    std::string ToJson() const;
    static std::optional<WorldCheckpoint> FromJsonObject(const nlohmann::json& j,
                                                         std::string* error_out = nullptr);
    static std::optional<WorldCheckpoint> FromJson(const std::string& json_str,
                                                   std::string* error_out = nullptr);

    // Binary envelope ("GSWC" + version + payload length + canonical JSON + FNV-1a 64-bit checksum).
    std::vector<uint8_t> ToBinary() const;
    static std::optional<WorldCheckpoint> FromBinary(const std::vector<uint8_t>& bytes,
                                                     std::string* error_out = nullptr);
};

}  // namespace gs
