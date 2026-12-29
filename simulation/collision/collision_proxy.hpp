#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <utility>
#include <vector>

#include "engine/core/math/math_types.hpp"
#include "engine/core/types/common_types.hpp"

namespace gs {

// Standard collision layer bitflags separating tire-ground from vehicle body impact,
// static geometry, pedestrians, and query-only trigger zones.
namespace CollisionLayer {
constexpr uint32_t kNone = 0u;
constexpr uint32_t kVehicleBody = 1u << 0;
constexpr uint32_t kTireGround = 1u << 1;
constexpr uint32_t kPedestrian = 1u << 2;
constexpr uint32_t kStaticWorld = 1u << 3;
constexpr uint32_t kRoadSurface = 1u << 4;
constexpr uint32_t kTriggerZone = 1u << 5;
constexpr uint32_t kBicycle = 1u << 6;
constexpr uint32_t kAll = 0xFFFFFFFFu;
}  // namespace CollisionLayer

enum class ShapeType : uint8_t {
    kObb = 0,
    kCapsule = 1,
    kSphere = 2,
    kStaticMesh = 3,
    kTriggerZone = 4,
};

struct Triangle3f {
    Vec3f v0{};
    Vec3f v1{};
    Vec3f v2{};

    Vec3f Normal() const {
        return (v1 - v0).Cross(v2 - v0).Normalized();
    }

    Aabb3f ComputeAabb() const {
        Aabb3f box;
        box.Expand(v0);
        box.Expand(v1);
        box.Expand(v2);
        return box;
    }
};

// Unique identifier for a collision proxy part on a specific entity generation.
struct ProxyKey {
    EntityId entity{};
    uint32_t part_id = 0;

    bool IsValid() const { return entity.IsValid(); }

    bool operator==(const ProxyKey& o) const {
        return entity == o.entity && part_id == o.part_id;
    }
    bool operator!=(const ProxyKey& o) const { return !(*this == o); }
    bool operator<(const ProxyKey& o) const {
        if (entity != o.entity) return entity < o.entity;
        return part_id < o.part_id;
    }
    bool operator<=(const ProxyKey& o) const { return !(o < *this); }
};

struct ProxyKeyHash {
    size_t operator()(const ProxyKey& k) const noexcept {
        uint64_t h = (static_cast<uint64_t>(k.entity.id) << 32) | k.entity.generation;
        h ^= static_cast<uint64_t>(k.part_id) * 0x9e3779b97f4a7c15ULL;
        h ^= (h >> 33);
        h *= 0xff51afd7ed558ccdULL;
        h ^= (h >> 33);
        return static_cast<size_t>(h);
    }
};

// Canonical ordered pair of entities (a <= b).
struct EntityPairKey {
    EntityId a{};
    EntityId b{};

    static EntityPairKey Make(EntityId e0, EntityId e1) {
        if (e1 < e0) return {e1, e0};
        return {e0, e1};
    }

    bool operator==(const EntityPairKey& o) const { return a == o.a && b == o.b; }
    bool operator!=(const EntityPairKey& o) const { return !(*this == o); }
    bool operator<(const EntityPairKey& o) const {
        if (a != o.a) return a < o.a;
        return b < o.b;
    }
};

// Canonical ordered pair of collision proxies (a <= b).
struct ProxyPairKey {
    ProxyKey a{};
    ProxyKey b{};

    static ProxyPairKey Make(const ProxyKey& k0, const ProxyKey& k1) {
        if (k1 < k0) return {k1, k0};
        return {k0, k1};
    }

    bool operator==(const ProxyPairKey& o) const { return a == o.a && b == o.b; }
    bool operator!=(const ProxyPairKey& o) const { return !(*this == o); }
    bool operator<(const ProxyPairKey& o) const {
        if (a != o.a) return a < o.a;
        return b < o.b;
    }
};

struct CollisionProxy {
    EntityId entity{};
    uint32_t part_id = 0;
    Transform3f local_transform = Transform3f::Identity();
    uint32_t shape_version = 1;
    uint32_t collision_layer = CollisionLayer::kVehicleBody;
    uint32_t collision_mask = CollisionLayer::kAll;
    MaterialHandle material{};

    ShapeType shape_type = ShapeType::kObb;
    Vec3f half_extents{0.5f, 0.5f, 0.5f};      // For kObb and kTriggerZone
    float radius = 0.5f;                       // For kSphere and kCapsule
    float half_height = 0.5f;                  // For kCapsule (segment half-length along local Z)
    std::vector<Triangle3f> static_triangles;  // For kStaticMesh (in proxy local frame)

    bool is_static = false;
    bool is_scripted_kinematic = false;        // True for scripted/kinematic bodies that resist OneWayResponse impulses
    bool movable = true;                       // Role flag: true for dynamic movable bodies, false for static/scripted
    float mass = 1500.0f;
    float inv_mass = 1.0f / 1500.0f;
    Vec3f inertia{600.0f, 2500.0f, 2800.0f};   // Principal inertia (Ix, Iy, Iz)

    ProxyKey Key() const { return {entity, part_id}; }

    void SetMass(float m) {
        mass = m;
        if (is_static || m <= 0.0f) {
            inv_mass = 0.0f;
        } else {
            inv_mass = 1.0f / m;
        }
    }

    void SetStatic(bool s) {
        is_static = s;
        movable = !s && !is_scripted_kinematic;
        if (s) {
            inv_mass = 0.0f;
        } else if (mass > 0.0f) {
            inv_mass = 1.0f / mass;
        }
    }

    void SetScriptedKinematic(bool scripted) {
        is_scripted_kinematic = scripted;
        movable = !is_static && !scripted;
    }

    // True if this proxy represents a physically movable dynamic body (not static, scripted kinematic, or trigger).
    bool IsMovable() const {
        return movable && !is_static && !is_scripted_kinematic &&
               shape_type != ShapeType::kTriggerZone;
    }

    // Effective inverse mass accounting for static flag and mass/inv_mass consistency.
    float EffectiveInvMass() const;
    // Effective inverse principal inertia in local frame.
    Vec3f EffectiveInvInertia() const;

    // Conservative bounding sphere radius around the proxy's local origin.
    float MaxLocalBoundingRadius() const;
    // Conservative bounding sphere radius around the owning entity's origin.
    float MaxEntityBoundingRadius() const;

    // World-space AABB for a given entity world transform.
    Aabb3f ComputeWorldAabb(const Transform3f& entity_world_pose) const;
};

// 4-mode collision interaction policy matrix (Ignore, DetectOnly, OneWayResponse, TwoWayResponse).
class CollisionPairMatrix {
public:
    CollisionPairMatrix();

    void ResetDefaults();

    // Configure symmetric policy for a pair of single-bit layers (or layer masks).
    void SetLayerPolicy(uint32_t layer_a, uint32_t layer_b, CollisionPolicy policy);

    // Configure symmetric override for a specific entity pair (generation-aware).
    void SetEntityPairPolicy(EntityId a, EntityId b, CollisionPolicy policy);
    void ClearEntityPairPolicy(EntityId a, EntityId b);

    // Cap the maximum response mode for a specific entity (e.g., scripted NPC = kDetectOnly).
    void SetEntityMaxPolicy(EntityId entity, CollisionPolicy max_policy);
    void ClearEntityMaxPolicy(EntityId entity);

    // Clean up overrides when an entity is destroyed.
    void RemoveEntityOverrides(EntityId entity);

    // Resolve final interaction policy between two proxies.
    // Culls intra-rigid-body pairs (a.entity == b.entity), enforces layer/mask separation,
    // and guarantees trigger zones never receive impulse responses.
    CollisionPolicy ResolvePolicy(const CollisionProxy& a, const CollisionProxy& b) const;

    static bool IsTriggerPair(const CollisionProxy& a, const CollisionProxy& b) {
        return a.shape_type == ShapeType::kTriggerZone ||
               b.shape_type == ShapeType::kTriggerZone;
    }

private:
    static constexpr uint32_t kNumLayerBits = 32;
    // Layer policy table indexed by [bit_a][bit_b]; std::nullopt means unspecified.
    std::optional<CollisionPolicy> layer_policies_[kNumLayerBits][kNumLayerBits];
    std::map<EntityPairKey, CollisionPolicy> entity_pair_overrides_;
    std::map<EntityId, CollisionPolicy> entity_max_policy_;
};

// Authoritative registry of active collision proxies indexed deterministically by ProxyKey.
class CollisionProxyRegistry {
public:
    CollisionProxyRegistry() = default;

    void RegisterOrUpdateProxy(const CollisionProxy& proxy);
    bool UnregisterProxy(const ProxyKey& key);
    // Removes all proxies belonging to the exact (id, generation) entity.
    size_t UnregisterEntity(EntityId entity);
    void Clear();

    const CollisionProxy* FindProxy(const ProxyKey& key) const;
    std::vector<const CollisionProxy*> FindProxiesForEntity(EntityId entity) const;

    // Deterministic sorted map of all registered proxies.
    const std::map<ProxyKey, CollisionProxy>& AllProxies() const { return proxies_; }
    size_t Size() const { return proxies_.size(); }

    CollisionPairMatrix& PairMatrix() { return pair_matrix_; }
    const CollisionPairMatrix& PairMatrix() const { return pair_matrix_; }

private:
    std::map<ProxyKey, CollisionProxy> proxies_;
    CollisionPairMatrix pair_matrix_;
};

}  // namespace gs
