#include "engine/renderer/lighting/lighting_system.hpp"

#include <algorithm>
#include <cmath>

namespace gs {

LightingSystem::LightingSystem() {
    // rendering-architecture.md: 3-tier DDGI cascade radii 15 / 50 / 150 m, spacings 1 / 3 / 8 m.
    cascades_[0] = {0, 15.0f, 1.0f, 1, {0, 0, 0}, false, 0, 0};
    cascades_[1] = {1, 50.0f, 3.0f, 2, {0, 0, 0}, false, 0, 0};
    cascades_[2] = {2, 150.0f, 8.0f, 4, {0, 0, 0}, false, 0, 0};
    base_lighting_.sun_dir = Vec3f{0.45f, 0.30f, 0.84f}.Normalized();
}

void LightingSystem::UpdateDdgiCascades(const Vec3f& ego_pos_world, uint64_t frame_index) {
    for (auto& c : cascades_) {
        Vec3f snapped{
            std::round(ego_pos_world.x / c.probe_spacing_m) * c.probe_spacing_m,
            std::round(ego_pos_world.y / c.probe_spacing_m) * c.probe_spacing_m,
            std::round(ego_pos_world.z / c.probe_spacing_m) * c.probe_spacing_m,
        };

        if (!c.valid) {
            c.snapped_center_world = snapped;
            c.valid = true;
            c.last_updated_frame = frame_index;
            uint32_t dim = static_cast<uint32_t>(std::ceil((2.0f * c.radius_m) / c.probe_spacing_m));
            c.invalidated_probe_count = dim * dim;
            continue;
        }

        Vec3f delta = snapped - c.snapped_center_world;
        float shift_m = delta.Length();
        bool due_update = (frame_index % c.update_interval_frames == 0);
        if (shift_m >= c.probe_spacing_m * 0.5f || due_update) {
            uint32_t shifted_cells = static_cast<uint32_t>(std::round(shift_m / c.probe_spacing_m));
            uint32_t dim = static_cast<uint32_t>(std::ceil((2.0f * c.radius_m) / c.probe_spacing_m));
            c.invalidated_probe_count = std::min(dim * dim, shifted_cells * dim);
            c.snapped_center_world = snapped;
            c.last_updated_frame = frame_index;
        } else {
            c.invalidated_probe_count = 0;
        }
    }
}

void LightingSystem::InvalidateAllCascades() {
    for (auto& c : cascades_) {
        c.valid = false;
        c.invalidated_probe_count = 0;
    }
}

ReflectionBlendWeights LightingSystem::SelectReflectionWeights(const ReflectionSelectionInput& in) const {
    ReflectionBlendWeights w{};
    w.env_probe_weight = 1.0f;
    w.ssr_weight = 0.0f;
    w.rt_weight = 0.0f;
    w.primary_tier = ReflectionTier::kEnvProbe;

    // Very rough surfaces fall back directly to shared Environment Probe.
    if (in.roughness > 0.75f) {
        return w;
    }

    // Priority surfaces (car paint, glass, wet road) within RT range use 1-bounce Hardware RT
    // with EnvProbe fallback (never adding SSR on top of RT!).
    if (in.rt_available && in.rt_budget_available && in.is_priority_surface &&
        in.distance_m <= in.rt_max_distance_m) {
        float fade = 1.0f;
        float fade_start = in.rt_max_distance_m * 0.8f;
        if (in.distance_m > fade_start) {
            fade = std::clamp(
                (in.rt_max_distance_m - in.distance_m) / std::max(in.rt_max_distance_m - fade_start, 1e-3f),
                0.0f, 1.0f);
        }
        w.rt_weight = fade;
        w.ssr_weight = 0.0f;
        w.env_probe_weight = 1.0f - fade;
        w.primary_tier = (fade >= 0.5f) ? ReflectionTier::kHardwareRayTraced
                                        : ReflectionTier::kEnvProbe;
        return w;
    }

    // Medium-gloss non-RT surfaces may blend SSR by hit confidence with EnvProbe fallback
    // (never summing RT + SSR + EnvProbe!).
    if (in.ssr_enabled && in.ssr_confidence > 0.0f) {
        float c = std::clamp(in.ssr_confidence, 0.0f, 1.0f);
        w.ssr_weight = c;
        w.rt_weight = 0.0f;
        w.env_probe_weight = 1.0f - c;
        w.primary_tier = (c >= 0.5f) ? ReflectionTier::kScreenSpace
                                     : ReflectionTier::kEnvProbe;
        return w;
    }

    return w;
}

SceneLightingUniforms LightingSystem::EvaluateSceneLighting(const DynamicSurfaceState& env_state) const {
    SceneLightingUniforms u = base_lighting_;
    u.sun_dir = u.sun_dir.Normalized();
    // Overcast/rain slightly softens direct sun irradiance while keeping physical energy positive.
    float rain_factor = std::clamp(env_state.rain_rate_mmph / 50.0f, 0.0f, 0.7f);
    u.sun_irradiance *= (1.0f - 0.45f * rain_factor);
    return u;
}

}  // namespace gs
