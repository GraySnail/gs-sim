#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "engine/core/interfaces/sim_interfaces.hpp"
#include "engine/core/math/math_types.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"

namespace gs {

enum class WeatherPreset : uint8_t {
    kClear = 0,
    kOvercast = 1,
    kRain = 2,
    kFog = 3,
    kSnow = 4,
    kNight = 5,
};

struct EnvironmentLightingState {
    float sun_elevation_rad = 0.75f;
    float sun_azimuth_rad = 2.1f;
    float sun_illuminance_lux = 80000.0f;
    float ambient_illuminance_lux = 12000.0f;
    float cloud_cover = 0.1f;   // [0, 1]
    bool is_night = false;
};

struct SurfaceRegionOverride {
    uint32_t region_id = 0;
    std::string name;
    Aabb3f bounds{};
    int32_t priority = 0;
    DynamicSurfaceState state{};
    bool active = true;
    // Optional active time window [start_time, end_time]; unset bounds mean unbounded.
    std::optional<RationalTime> start_time;
    std::optional<RationalTime> end_time;
};

struct SurfaceStateKeyframe {
    RationalTime effective_time{};
    DynamicSurfaceState state{};
};

// Manages global weather + per-region + per-instance DynamicSurfaceState.
// Never mutates shared PhysicalMaterialRecord templates in MaterialDatabase.
class WeatherSystem {
public:
    WeatherSystem();

    void ApplyPreset(WeatherPreset preset, RationalTime effective_time = {});
    void SetGlobalSurfaceState(const DynamicSurfaceState& state, RationalTime effective_time = {});
    void ScheduleGlobalSurfaceState(RationalTime effective_time, const DynamicSurfaceState& state);
    void ClearGlobalSurfaceSchedule();
    void SetLightingState(const EnvironmentLightingState& lighting, RationalTime effective_time = {});

    const DynamicSurfaceState& GlobalSurfaceState() const { return global_surface_; }
    const EnvironmentLightingState& LightingState() const { return lighting_; }
    WeatherPreset CurrentPreset() const { return preset_; }
    uint64_t WeatherVersion() const { return version_; }
    RationalTime LastChangeTime() const { return last_change_time_; }

    // Per-instance dynamic surface override (highest precedence).
    void SetEntitySurfaceOverride(EntityId entity, const DynamicSurfaceState& state);
    bool ClearEntitySurfaceOverride(EntityId entity);
    bool HasEntitySurfaceOverride(EntityId entity) const;

    // Per-region spatial surface override (e.g., wet puddle, icy bridge, dry tunnel).
    void SetRegionOverride(const SurfaceRegionOverride& region);
    bool RemoveRegionOverride(uint32_t region_id);
    std::vector<SurfaceRegionOverride> Regions() const;

    // Resolve effective DynamicSurfaceState for an entity at a world position and time.
    // Precedence: entity override > highest-priority active containing region > scheduled/global state.
    DynamicSurfaceState QuerySurfaceState(EntityId entity,
                                          const Vec3f& world_pos,
                                          RationalTime query_time = {}) const;

    // Query spatial + temporal surface state (no entity override).
    DynamicSurfaceState QuerySurfaceStateAt(const Vec3f& world_pos,
                                            RationalTime query_time = {}) const;

    // Atmospheric transmittance T(R) = exp(-extinction * R) for LiDAR / optical attenuation.
    // Kept strictly separate from MaterialDatabase surface evaluation to prevent double counting.
    float AtmosphericTransmittance(float range_m,
                                   const std::optional<Vec3f>& world_pos = std::nullopt,
                                   RationalTime query_time = {}) const;

    void Reset();

private:
    DynamicSurfaceState EvaluateGlobalSurfaceAt(RationalTime query_time) const;

    WeatherPreset preset_ = WeatherPreset::kClear;
    DynamicSurfaceState global_surface_{};
    std::vector<SurfaceStateKeyframe> global_timeline_;
    EnvironmentLightingState lighting_{};
    uint64_t version_ = 1;
    RationalTime last_change_time_{};

    std::map<EntityId, DynamicSurfaceState> entity_overrides_;
    std::map<uint32_t, SurfaceRegionOverride> region_overrides_;
};

}  // namespace gs
