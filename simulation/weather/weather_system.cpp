#include "simulation/weather/weather_system.hpp"

#include <algorithm>
#include <cmath>

namespace gs {

namespace {

bool PointInAabb(const Vec3f& p, const Aabb3f& b) {
    if (!b.IsValid()) return false;
    return p.x >= b.min.x && p.x <= b.max.x &&
           p.y >= b.min.y && p.y <= b.max.y &&
           p.z >= b.min.z && p.z <= b.max.z;
}

DynamicSurfaceState ClampSurfaceState(DynamicSurfaceState s) {
    s.water_film_thickness_mm = std::max(0.0f, s.water_film_thickness_mm);
    s.wetness = std::clamp(s.wetness, 0.0f, 1.0f);
    s.contaminants = std::clamp(s.contaminants, 0.0f, 1.0f);
    s.snow_accumulation_mm = std::max(0.0f, s.snow_accumulation_mm);
    s.fog_extinction_inv_m = std::max(0.0f, s.fog_extinction_inv_m);
    s.rain_rate_mmph = std::max(0.0f, s.rain_rate_mmph);
    return s;
}

}  // namespace

WeatherSystem::WeatherSystem() {
    ApplyPreset(WeatherPreset::kClear, RationalTime(0, 1));
}

void WeatherSystem::ApplyPreset(WeatherPreset preset, RationalTime effective_time) {
    preset_ = preset;
    last_change_time_ = effective_time;
    ++version_;

    global_surface_ = DynamicSurfaceState{};
    lighting_ = EnvironmentLightingState{};

    switch (preset) {
        case WeatherPreset::kClear:
            global_surface_.temperature_c = 20.0f;
            global_surface_.fog_extinction_inv_m = 0.0001f;
            lighting_.sun_elevation_rad = 0.78f;
            lighting_.sun_illuminance_lux = 85000.0f;
            lighting_.ambient_illuminance_lux = 12000.0f;
            lighting_.cloud_cover = 0.05f;
            lighting_.is_night = false;
            break;
        case WeatherPreset::kOvercast:
            global_surface_.temperature_c = 16.0f;
            global_surface_.fog_extinction_inv_m = 0.0005f;
            lighting_.sun_elevation_rad = 0.60f;
            lighting_.sun_illuminance_lux = 15000.0f;
            lighting_.ambient_illuminance_lux = 18000.0f;
            lighting_.cloud_cover = 0.90f;
            lighting_.is_night = false;
            break;
        case WeatherPreset::kRain:
            global_surface_.water_film_thickness_mm = 1.2f;
            global_surface_.wetness = 0.85f;
            global_surface_.rain_rate_mmph = 15.0f;
            global_surface_.fog_extinction_inv_m = 0.003f;
            global_surface_.temperature_c = 12.0f;
            lighting_.sun_elevation_rad = 0.50f;
            lighting_.sun_illuminance_lux = 8000.0f;
            lighting_.ambient_illuminance_lux = 9000.0f;
            lighting_.cloud_cover = 0.95f;
            lighting_.is_night = false;
            break;
        case WeatherPreset::kFog:
            global_surface_.wetness = 0.25f;
            global_surface_.water_film_thickness_mm = 0.1f;
            global_surface_.fog_extinction_inv_m = 0.03f;  // ~100 m visibility
            global_surface_.temperature_c = 10.0f;
            lighting_.sun_elevation_rad = 0.45f;
            lighting_.sun_illuminance_lux = 10000.0f;
            lighting_.ambient_illuminance_lux = 10000.0f;
            lighting_.cloud_cover = 0.80f;
            lighting_.is_night = false;
            break;
        case WeatherPreset::kSnow:
            global_surface_.snow_accumulation_mm = 25.0f;
            global_surface_.wetness = 0.4f;
            global_surface_.temperature_c = -3.0f;
            global_surface_.icing = true;
            global_surface_.fog_extinction_inv_m = 0.006f;
            lighting_.sun_elevation_rad = 0.40f;
            lighting_.sun_illuminance_lux = 12000.0f;
            lighting_.ambient_illuminance_lux = 14000.0f;
            lighting_.cloud_cover = 0.90f;
            lighting_.is_night = false;
            break;
        case WeatherPreset::kNight:
            global_surface_.temperature_c = 14.0f;
            global_surface_.fog_extinction_inv_m = 0.0002f;
            lighting_.sun_elevation_rad = -0.35f;
            lighting_.sun_illuminance_lux = 0.0f;
            lighting_.ambient_illuminance_lux = 0.5f;
            lighting_.cloud_cover = 0.15f;
            lighting_.is_night = true;
            break;
    }
}

void WeatherSystem::SetGlobalSurfaceState(const DynamicSurfaceState& state,
                                          RationalTime effective_time) {
    global_surface_ = ClampSurfaceState(state);
    last_change_time_ = effective_time;
    ++version_;
}

void WeatherSystem::ScheduleGlobalSurfaceState(RationalTime effective_time,
                                               const DynamicSurfaceState& state) {
    DynamicSurfaceState cleaned = ClampSurfaceState(state);
    for (auto& kf : global_timeline_) {
        if (kf.effective_time == effective_time) {
            kf.state = cleaned;
            ++version_;
            return;
        }
    }
    global_timeline_.push_back(SurfaceStateKeyframe{effective_time, cleaned});
    std::sort(global_timeline_.begin(), global_timeline_.end(),
              [](const SurfaceStateKeyframe& a, const SurfaceStateKeyframe& b) {
                  return a.effective_time < b.effective_time;
              });
    ++version_;
}

void WeatherSystem::ClearGlobalSurfaceSchedule() {
    global_timeline_.clear();
    ++version_;
}

void WeatherSystem::SetLightingState(const EnvironmentLightingState& lighting,
                                     RationalTime effective_time) {
    lighting_ = lighting;
    last_change_time_ = effective_time;
    ++version_;
}

void WeatherSystem::SetEntitySurfaceOverride(EntityId entity, const DynamicSurfaceState& state) {
    if (!entity.IsValid()) return;
    entity_overrides_[entity] = ClampSurfaceState(state);
    ++version_;
}

bool WeatherSystem::ClearEntitySurfaceOverride(EntityId entity) {
    auto it = entity_overrides_.find(entity);
    if (it == entity_overrides_.end()) return false;
    entity_overrides_.erase(it);
    ++version_;
    return true;
}

bool WeatherSystem::HasEntitySurfaceOverride(EntityId entity) const {
    return entity_overrides_.find(entity) != entity_overrides_.end();
}

void WeatherSystem::SetRegionOverride(const SurfaceRegionOverride& region) {
    SurfaceRegionOverride cleaned = region;
    cleaned.state = ClampSurfaceState(region.state);
    region_overrides_[region.region_id] = std::move(cleaned);
    ++version_;
}

bool WeatherSystem::RemoveRegionOverride(uint32_t region_id) {
    auto it = region_overrides_.find(region_id);
    if (it == region_overrides_.end()) return false;
    region_overrides_.erase(it);
    ++version_;
    return true;
}

std::vector<SurfaceRegionOverride> WeatherSystem::Regions() const {
    std::vector<SurfaceRegionOverride> out;
    out.reserve(region_overrides_.size());
    for (const auto& kv : region_overrides_) {
        out.push_back(kv.second);
    }
    return out;
}

DynamicSurfaceState WeatherSystem::EvaluateGlobalSurfaceAt(RationalTime query_time) const {
    if (global_timeline_.empty() || query_time < global_timeline_.front().effective_time) {
        return global_surface_;
    }
    if (query_time >= global_timeline_.back().effective_time) {
        return global_timeline_.back().state;
    }
    for (size_t i = 0; i + 1 < global_timeline_.size(); ++i) {
        const auto& a = global_timeline_[i];
        const auto& b = global_timeline_[i + 1];
        if (query_time >= a.effective_time && query_time <= b.effective_time) {
            double span = (b.effective_time - a.effective_time).ToSecondsDouble();
            float alpha = (span > 1e-12)
                              ? static_cast<float>(std::clamp(
                                    (query_time - a.effective_time).ToSecondsDouble() / span,
                                    0.0, 1.0))
                              : 1.0f;
            auto lerp = [alpha](float x0, float x1) { return x0 + (x1 - x0) * alpha; };
            DynamicSurfaceState s;
            s.water_film_thickness_mm =
                lerp(a.state.water_film_thickness_mm, b.state.water_film_thickness_mm);
            s.wetness = lerp(a.state.wetness, b.state.wetness);
            s.contaminants = lerp(a.state.contaminants, b.state.contaminants);
            s.snow_accumulation_mm =
                lerp(a.state.snow_accumulation_mm, b.state.snow_accumulation_mm);
            s.fog_extinction_inv_m =
                lerp(a.state.fog_extinction_inv_m, b.state.fog_extinction_inv_m);
            s.rain_rate_mmph = lerp(a.state.rain_rate_mmph, b.state.rain_rate_mmph);
            s.temperature_c = lerp(a.state.temperature_c, b.state.temperature_c);
            s.icing = (alpha < 0.5f) ? a.state.icing : b.state.icing;
            return ClampSurfaceState(s);
        }
    }
    return global_surface_;
}

DynamicSurfaceState WeatherSystem::QuerySurfaceState(EntityId entity,
                                                     const Vec3f& world_pos,
                                                     RationalTime query_time) const {
    if (entity.IsValid()) {
        auto it = entity_overrides_.find(entity);
        if (it != entity_overrides_.end()) {
            return it->second;
        }
    }
    return QuerySurfaceStateAt(world_pos, query_time);
}

DynamicSurfaceState WeatherSystem::QuerySurfaceStateAt(const Vec3f& world_pos,
                                                       RationalTime query_time) const {
    const SurfaceRegionOverride* best = nullptr;
    for (const auto& kv : region_overrides_) {
        const auto& r = kv.second;
        if (!r.active) continue;
        if (r.start_time.has_value() && query_time < *r.start_time) continue;
        if (r.end_time.has_value() && query_time > *r.end_time) continue;
        if (!PointInAabb(world_pos, r.bounds)) continue;
        if (!best || r.priority > best->priority ||
            (r.priority == best->priority && r.region_id < best->region_id)) {
            best = &r;
        }
    }
    return best ? best->state : EvaluateGlobalSurfaceAt(query_time);
}

float WeatherSystem::AtmosphericTransmittance(float range_m,
                                              const std::optional<Vec3f>& world_pos,
                                              RationalTime query_time) const {
    if (range_m <= 0.0f) return 1.0f;
    DynamicSurfaceState s = world_pos.has_value() ? QuerySurfaceStateAt(*world_pos, query_time)
                                                  : EvaluateGlobalSurfaceAt(query_time);
    // Rain adds additional scattering extinction beyond fog.
    float rain_ext = s.rain_rate_mmph > 0.0f ? 0.0005f * std::pow(s.rain_rate_mmph, 0.63f) : 0.0f;
    float total_ext = std::max(0.0f, s.fog_extinction_inv_m + rain_ext);
    return std::exp(-total_ext * range_m);
}

void WeatherSystem::Reset() {
    entity_overrides_.clear();
    region_overrides_.clear();
    global_timeline_.clear();
    ApplyPreset(WeatherPreset::kClear, RationalTime(0, 1));
    version_ = 1;
}

}  // namespace gs
