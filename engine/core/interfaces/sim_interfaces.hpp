#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "engine/core/math/geo_coord.hpp"
#include "engine/core/math/math_types.hpp"
#include "engine/core/types/common_types.hpp"

namespace gs {

// Dynamic environmental surface state owned by World System (never mutates shared material templates).
struct DynamicSurfaceState {
    float water_film_thickness_mm = 0.0f;
    float wetness = 0.0f;           // [0, 1]
    float contaminants = 0.0f;      // [0, 1] dust/dirt
    float snow_accumulation_mm = 0.0f;
    float temperature_c = 20.0f;
    bool icing = false;
    float fog_extinction_inv_m = 0.0f;
    float rain_rate_mmph = 0.0f;
};

struct ActorSnapshot {
    EntityId entity{};
    std::string name;
    uint32_t mesh_id = 0;
    MaterialHandle material{};
    uint32_t semantic_class_id = 0;
    Transform3f pose{};
    Vec3f velocity{};
    Vec3f acceleration{};
    Vec3f angular_velocity{};
    Vec3f half_extents{2.25f, 0.95f, 0.75f};
    float steering_angle_rad = 0.0f;
    float cumulative_wheel_angle_rad = 0.0f;
    uint32_t lighting_mask = 0;
    bool is_ego = false;
    bool is_static = false;
    bool valid = true;
};

// Read-only immutable world snapshot interface consumed by GPU scene and sensors.
class IWorldSnapshotView {
public:
    virtual ~IWorldSnapshotView() = default;
    virtual RunBatchId RunBatch() const = 0;
    virtual uint64_t SnapshotId() const = 0;
    virtual RationalTime SampleTime() const = 0;
    virtual uint64_t StateVersion() const = 0;
    virtual uint32_t MaterialVersion() const = 0;
    virtual const EnuOrigin& Origin() const = 0;
    virtual ChunkedEnuPos LocalChunkOrigin() const { return ChunkedEnuPos{}; }
    virtual const DynamicSurfaceState& EnvironmentState() const = 0;
    virtual const std::vector<ActorSnapshot>& Actors() const = 0;
    virtual std::optional<ActorSnapshot> FindActor(EntityId id) const = 0;
};

enum class RayProxyLayer : uint8_t {
    kVisual = 0,
    kReflection = 1,
    kShadow = 2,
    kRanging = 3,
};

struct RayQuery {
    Vec3f origin{};
    Vec3f direction{};  // unit vector
    float t_min = 1e-3f;
    float t_max = 200.0f;
    RayProxyLayer layer = RayProxyLayer::kRanging;
    uint32_t instance_mask = 0xFFFFFFFFu;
    RationalTime query_time{};
};

struct RayHit {
    bool hit = false;
    EntityId entity{};
    uint32_t primitive_id = 0;
    uint32_t part_id = 0;
    MaterialHandle material{};
    uint32_t semantic_class_id = 0;
    float distance = 0.0f;
    Vec3f position{};
    Vec3f normal{};
    Vec2f uv{};
    bool is_transparent = false;
};

// Abstract raycast backend implemented by GPU RT / CPU BVH / mock test backend.
class IRaycastBackend {
public:
    virtual ~IRaycastBackend() = default;
    virtual RayHit TraceRay(const RayQuery& query) const = 0;
    virtual std::vector<RayHit> TraceRayMultiHit(const RayQuery& query, uint32_t max_hits) const {
        if (max_hits == 0) return {};
        RayHit h = TraceRay(query);
        if (!h.hit) return {};
        return {h};
    }
};

struct MaterialQuery {
    MaterialDomain domain = MaterialDomain::kOptical;
    float wavelength_nm = 905.0f;       // LiDAR: 905 or 1550 nm
    float frequency_hz = 40000.0f;      // Acoustic: 40 kHz; Radar: 77e9 Hz
    float incidence_angle_rad = 0.0f;   // Angle to surface normal [0, pi/2]
    float path_length_m = 0.0f;         // For homogeneous glass absorption
    bool strict_calibration = false;    // Reject approximate materials if true
};

struct MaterialEvalResult {
    bool valid = false;
    bool is_approximate = false;
    std::string error;

    // Optical
    Vec3f base_color{0.5f, 0.5f, 0.5f};
    float metallic = 0.0f;
    float roughness = 0.5f;
    float clearcoat = 0.0f;
    float clearcoat_roughness = 0.1f;
    float ior = 1.5f;
    float transmission = 0.0f;
    float absorption = 0.0f;

    // LiDAR / Acoustic / Radar energy ratios (passive: R + T + A <= 1)
    float reflectance = 0.0f;
    float transmittance = 0.0f;
    float absorptance = 0.0f;
    float retro_reflection = 0.0f;
    float radar_rcs_dbm2 = 0.0f;

    // Contact
    float static_friction = 0.8f;
    float dynamic_friction = 0.7f;
    float restitution = 0.1f;
};

// Read-only versioned material evaluation contract implemented by sim_assets.
class IMaterialDatabase {
public:
    virtual ~IMaterialDatabase() = default;
    virtual MaterialEvalResult Evaluate(MaterialHandle handle,
                                        const DynamicSurfaceState& surface_state,
                                        const MaterialQuery& query) const = 0;
};

}  // namespace gs
