#pragma once

#include <array>
#include <cstdint>

#include "engine/core/interfaces/sim_interfaces.hpp"
#include "engine/core/math/math_types.hpp"

namespace gs {

// 3-tier DDGI diffuse indirect probe cascade metadata (rendering-architecture.md: 15/50/150m, 1/3/8m).
struct DdgiCascadeLevel {
    uint32_t tier_index = 0;
    float radius_m = 15.0f;
    float probe_spacing_m = 1.0f;
    uint32_t update_interval_frames = 1;
    Vec3f snapped_center_world{};
    bool valid = false;
    uint64_t last_updated_frame = 0;
    uint32_t invalidated_probe_count = 0;
};

// 3-tier energy-conserving reflection selector (EnvProbe / optional SSR / 1-bounce RT).
enum class ReflectionTier : uint8_t {
    kEnvProbe = 0,
    kScreenSpace = 1,
    kHardwareRayTraced = 2,
};

struct ReflectionSelectionInput {
    float roughness = 0.5f;
    float ssr_confidence = 0.0f;  // [0, 1] screen-space hit confidence
    bool ssr_enabled = false;
    bool rt_available = false;
    bool rt_budget_available = false;
    bool is_priority_surface = false;  // Car paint, glass, or wet road puddles
    float distance_m = 10.0f;
    float rt_max_distance_m = 80.0f;
};

struct ReflectionBlendWeights {
    float env_probe_weight = 1.0f;
    float ssr_weight = 0.0f;
    float rt_weight = 0.0f;
    ReflectionTier primary_tier = ReflectionTier::kEnvProbe;

    float TotalWeight() const { return env_probe_weight + ssr_weight + rt_weight; }
};

struct SceneLightingUniforms {
    Vec3f sun_dir{0.4f, 0.3f, 0.866f};  // Normalized direction TO sun (ENU Z-up)
    float sun_irradiance = 3.2f;
    Vec3f sun_color{1.0f, 0.96f, 0.90f};
    Vec3f sky_color{0.35f, 0.58f, 0.92f};
    Vec3f ground_color{0.18f, 0.17f, 0.16f};
};

class LightingSystem {
public:
    LightingSystem();

    // Updates the 3-tier DDGI cascade grid centers around ego (snapped to probe_spacing_m).
    // Preserves overlapping probes on smooth translation; marks newly entered probes for update.
    void UpdateDdgiCascades(const Vec3f& ego_pos_world, uint64_t frame_index);
    void InvalidateAllCascades();

    const std::array<DdgiCascadeLevel, 3>& Cascades() const { return cascades_; }

    // Energy-conserving reflection selector: guarantees env + ssr + rt == 1.0 and NEVER sums all 3.
    ReflectionBlendWeights SelectReflectionWeights(const ReflectionSelectionInput& in) const;

    SceneLightingUniforms EvaluateSceneLighting(const DynamicSurfaceState& env_state) const;
    void SetBaseLighting(const SceneLightingUniforms& base) { base_lighting_ = base; }
    const SceneLightingUniforms& BaseLighting() const { return base_lighting_; }

private:
    std::array<DdgiCascadeLevel, 3> cascades_{};
    SceneLightingUniforms base_lighting_{};
};

}  // namespace gs
