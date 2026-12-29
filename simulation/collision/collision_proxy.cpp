#include "simulation/collision/collision_proxy.hpp"

#include <algorithm>
#include <cmath>

namespace gs {

namespace {

constexpr float kDefaultMass = 1500.0f;
constexpr float kDefaultInvMass = 1.0f / kDefaultMass;

CollisionPolicy MinPolicy(CollisionPolicy a, CollisionPolicy b) {
    return static_cast<uint8_t>(a) < static_cast<uint8_t>(b) ? a : b;
}

CollisionPolicy MaxPolicy(CollisionPolicy a, CollisionPolicy b) {
    return static_cast<uint8_t>(a) > static_cast<uint8_t>(b) ? a : b;
}

}  // namespace

float CollisionProxy::EffectiveInvMass() const {
    if (is_static || shape_type == ShapeType::kTriggerZone) {
        return 0.0f;
    }
    if (inv_mass == 0.0f) {
        return 0.0f;
    }
    // If caller changed mass from default without updating inv_mass, derive inv_mass from mass.
    if (mass > 0.0f &&
        std::abs(inv_mass - kDefaultInvMass) < 1e-7f &&
        std::abs(mass - kDefaultMass) > 1e-3f) {
        return 1.0f / mass;
    }
    if (inv_mass > 0.0f) {
        return inv_mass;
    }
    return mass > 0.0f ? (1.0f / mass) : 0.0f;
}

Vec3f CollisionProxy::EffectiveInvInertia() const {
    if (is_static || shape_type == ShapeType::kTriggerZone || EffectiveInvMass() == 0.0f) {
        return {0.0f, 0.0f, 0.0f};
    }
    return {
        inertia.x > 1e-6f ? (1.0f / inertia.x) : 0.0f,
        inertia.y > 1e-6f ? (1.0f / inertia.y) : 0.0f,
        inertia.z > 1e-6f ? (1.0f / inertia.z) : 0.0f,
    };
}

float CollisionProxy::MaxLocalBoundingRadius() const {
    switch (shape_type) {
        case ShapeType::kObb:
        case ShapeType::kTriggerZone:
            return half_extents.Length();
        case ShapeType::kSphere:
            return std::max(0.0f, radius);
        case ShapeType::kCapsule:
            return std::max(0.0f, half_height) + std::max(0.0f, radius);
        case ShapeType::kStaticMesh: {
            float max_r2 = 0.0f;
            for (const auto& tri : static_triangles) {
                max_r2 = std::max(max_r2, tri.v0.LengthSq());
                max_r2 = std::max(max_r2, tri.v1.LengthSq());
                max_r2 = std::max(max_r2, tri.v2.LengthSq());
            }
            return std::sqrt(max_r2);
        }
    }
    return 0.0f;
}

float CollisionProxy::MaxEntityBoundingRadius() const {
    return local_transform.translation.Length() + MaxLocalBoundingRadius();
}

Aabb3f CollisionProxy::ComputeWorldAabb(const Transform3f& entity_world_pose) const {
    Transform3f world = entity_world_pose * local_transform;
    Aabb3f box;

    switch (shape_type) {
        case ShapeType::kObb:
        case ShapeType::kTriggerZone: {
            // World axes of OBB: columns of rotation matrix.
            Vec3f ax = world.TransformDirection({1.0f, 0.0f, 0.0f});
            Vec3f ay = world.TransformDirection({0.0f, 1.0f, 0.0f});
            Vec3f az = world.TransformDirection({0.0f, 0.0f, 1.0f});
            Vec3f ext{
                std::abs(ax.x) * half_extents.x + std::abs(ay.x) * half_extents.y + std::abs(az.x) * half_extents.z,
                std::abs(ax.y) * half_extents.x + std::abs(ay.y) * half_extents.y + std::abs(az.y) * half_extents.z,
                std::abs(ax.z) * half_extents.x + std::abs(ay.z) * half_extents.y + std::abs(az.z) * half_extents.z,
            };
            box.min = world.translation - ext;
            box.max = world.translation + ext;
            return box;
        }
        case ShapeType::kSphere: {
            float r = std::max(0.0f, radius);
            box.min = world.translation - Vec3f{r, r, r};
            box.max = world.translation + Vec3f{r, r, r};
            return box;
        }
        case ShapeType::kCapsule: {
            float hh = std::max(0.0f, half_height);
            float r = std::max(0.0f, radius);
            Vec3f axis = world.TransformDirection({0.0f, 0.0f, 1.0f}) * hh;
            Vec3f p0 = world.translation - axis;
            Vec3f p1 = world.translation + axis;
            box.Expand(p0);
            box.Expand(p1);
            box.ExpandMargin(r);
            return box;
        }
        case ShapeType::kStaticMesh: {
            if (static_triangles.empty()) {
                box.Expand(world.translation);
                return box;
            }
            for (const auto& tri : static_triangles) {
                box.Expand(world.TransformPoint(tri.v0));
                box.Expand(world.TransformPoint(tri.v1));
                box.Expand(world.TransformPoint(tri.v2));
            }
            return box;
        }
    }
    return box;
}

CollisionPairMatrix::CollisionPairMatrix() {
    ResetDefaults();
}

void CollisionPairMatrix::ResetDefaults() {
    for (uint32_t i = 0; i < kNumLayerBits; ++i) {
        for (uint32_t j = 0; j < kNumLayerBits; ++j) {
            layer_policies_[i][j] = std::nullopt;
        }
    }
    entity_pair_overrides_.clear();
    entity_max_policy_.clear();

    // Tire-ground layer is strictly isolated from vehicle body impact layers.
    SetLayerPolicy(CollisionLayer::kTireGround, CollisionLayer::kRoadSurface, CollisionPolicy::kOneWayResponse);
    SetLayerPolicy(CollisionLayer::kTireGround, CollisionLayer::kVehicleBody, CollisionPolicy::kIgnore);
    SetLayerPolicy(CollisionLayer::kTireGround, CollisionLayer::kStaticWorld, CollisionPolicy::kIgnore);
    SetLayerPolicy(CollisionLayer::kTireGround, CollisionLayer::kPedestrian, CollisionPolicy::kIgnore);
    SetLayerPolicy(CollisionLayer::kTireGround, CollisionLayer::kBicycle, CollisionPolicy::kIgnore);
    SetLayerPolicy(CollisionLayer::kTireGround, CollisionLayer::kTireGround, CollisionPolicy::kIgnore);
    SetLayerPolicy(CollisionLayer::kTireGround, CollisionLayer::kTriggerZone, CollisionPolicy::kIgnore);

    // Road surface does not trigger vehicle body collision accidents by default.
    SetLayerPolicy(CollisionLayer::kRoadSurface, CollisionLayer::kVehicleBody, CollisionPolicy::kIgnore);
    SetLayerPolicy(CollisionLayer::kRoadSurface, CollisionLayer::kStaticWorld, CollisionPolicy::kIgnore);
    SetLayerPolicy(CollisionLayer::kRoadSurface, CollisionLayer::kRoadSurface, CollisionPolicy::kIgnore);

    // Static world vs static world ignored.
    SetLayerPolicy(CollisionLayer::kStaticWorld, CollisionLayer::kStaticWorld, CollisionPolicy::kIgnore);

    // Dynamic body impact layers vs static world: OneWayResponse.
    SetLayerPolicy(CollisionLayer::kVehicleBody, CollisionLayer::kStaticWorld, CollisionPolicy::kOneWayResponse);
    SetLayerPolicy(CollisionLayer::kPedestrian, CollisionLayer::kStaticWorld, CollisionPolicy::kOneWayResponse);
    SetLayerPolicy(CollisionLayer::kBicycle, CollisionLayer::kStaticWorld, CollisionPolicy::kOneWayResponse);

    // Dynamic body vs dynamic body: TwoWayResponse.
    SetLayerPolicy(CollisionLayer::kVehicleBody, CollisionLayer::kVehicleBody, CollisionPolicy::kTwoWayResponse);
    SetLayerPolicy(CollisionLayer::kVehicleBody, CollisionLayer::kPedestrian, CollisionPolicy::kTwoWayResponse);
    SetLayerPolicy(CollisionLayer::kVehicleBody, CollisionLayer::kBicycle, CollisionPolicy::kTwoWayResponse);
    SetLayerPolicy(CollisionLayer::kPedestrian, CollisionLayer::kPedestrian, CollisionPolicy::kTwoWayResponse);
    SetLayerPolicy(CollisionLayer::kPedestrian, CollisionLayer::kBicycle, CollisionPolicy::kTwoWayResponse);
    SetLayerPolicy(CollisionLayer::kBicycle, CollisionLayer::kBicycle, CollisionPolicy::kTwoWayResponse);

    // Trigger zones: DetectOnly with dynamic entities, Ignore with static/trigger/tire.
    SetLayerPolicy(CollisionLayer::kTriggerZone, CollisionLayer::kVehicleBody, CollisionPolicy::kDetectOnly);
    SetLayerPolicy(CollisionLayer::kTriggerZone, CollisionLayer::kPedestrian, CollisionPolicy::kDetectOnly);
    SetLayerPolicy(CollisionLayer::kTriggerZone, CollisionLayer::kBicycle, CollisionPolicy::kDetectOnly);
    SetLayerPolicy(CollisionLayer::kTriggerZone, CollisionLayer::kStaticWorld, CollisionPolicy::kIgnore);
    SetLayerPolicy(CollisionLayer::kTriggerZone, CollisionLayer::kRoadSurface, CollisionPolicy::kIgnore);
    SetLayerPolicy(CollisionLayer::kTriggerZone, CollisionLayer::kTriggerZone, CollisionPolicy::kIgnore);
}

void CollisionPairMatrix::SetLayerPolicy(uint32_t layer_a, uint32_t layer_b, CollisionPolicy policy) {
    for (uint32_t i = 0; i < kNumLayerBits; ++i) {
        if ((layer_a & (1u << i)) == 0) continue;
        for (uint32_t j = 0; j < kNumLayerBits; ++j) {
            if ((layer_b & (1u << j)) == 0) continue;
            layer_policies_[i][j] = policy;
            layer_policies_[j][i] = policy;
        }
    }
}

void CollisionPairMatrix::SetEntityPairPolicy(EntityId a, EntityId b, CollisionPolicy policy) {
    entity_pair_overrides_[EntityPairKey::Make(a, b)] = policy;
}

void CollisionPairMatrix::ClearEntityPairPolicy(EntityId a, EntityId b) {
    entity_pair_overrides_.erase(EntityPairKey::Make(a, b));
}

void CollisionPairMatrix::SetEntityMaxPolicy(EntityId entity, CollisionPolicy max_policy) {
    entity_max_policy_[entity] = max_policy;
}

void CollisionPairMatrix::ClearEntityMaxPolicy(EntityId entity) {
    entity_max_policy_.erase(entity);
}

void CollisionPairMatrix::RemoveEntityOverrides(EntityId entity) {
    entity_max_policy_.erase(entity);
    for (auto it = entity_pair_overrides_.begin(); it != entity_pair_overrides_.end();) {
        if (it->first.a == entity || it->first.b == entity) {
            it = entity_pair_overrides_.erase(it);
        } else {
            ++it;
        }
    }
}

CollisionPolicy CollisionPairMatrix::ResolvePolicy(const CollisionProxy& a,
                                                   const CollisionProxy& b) const {
    // 1. Reject invalid entities and cull intra-rigid-body pairs.
    if (!a.entity.IsValid() || !b.entity.IsValid() || a.entity == b.entity) {
        return CollisionPolicy::kIgnore;
    }

    // 2. Layer/mask bitfield gate.
    if ((a.collision_layer & b.collision_mask) == 0u ||
        (b.collision_layer & a.collision_mask) == 0u) {
        return CollisionPolicy::kIgnore;
    }

    // 3. Static-vs-static pairs (unless one is a trigger? triggers with static are ignored anyway).
    if (a.is_static && b.is_static) {
        return CollisionPolicy::kIgnore;
    }

    // 4. Entity-pair override takes precedence over layer matrix.
    CollisionPolicy policy = CollisionPolicy::kIgnore;
    auto ep_it = entity_pair_overrides_.find(EntityPairKey::Make(a.entity, b.entity));
    if (ep_it != entity_pair_overrides_.end()) {
        policy = ep_it->second;
    } else {
        // Consult layer policy matrix for all set bits in a.collision_layer x b.collision_layer.
        bool found_rule = false;
        CollisionPolicy best = CollisionPolicy::kIgnore;
        for (uint32_t i = 0; i < kNumLayerBits; ++i) {
            if ((a.collision_layer & (1u << i)) == 0u) continue;
            for (uint32_t j = 0; j < kNumLayerBits; ++j) {
                if ((b.collision_layer & (1u << j)) == 0u) continue;
                if (layer_policies_[i][j].has_value()) {
                    if (!found_rule) {
                        best = *layer_policies_[i][j];
                        found_rule = true;
                    } else {
                        best = MaxPolicy(best, *layer_policies_[i][j]);
                    }
                }
            }
        }
        if (found_rule) {
            policy = best;
        } else {
            // Fallback for custom layers not explicitly configured in matrix.
            if (IsTriggerPair(a, b)) {
                policy = CollisionPolicy::kDetectOnly;
            } else if (a.is_static || b.is_static) {
                policy = CollisionPolicy::kOneWayResponse;
            } else {
                policy = CollisionPolicy::kTwoWayResponse;
            }
        }
    }

    if (policy == CollisionPolicy::kIgnore) {
        return CollisionPolicy::kIgnore;
    }

    // 5. Hard safety invariants:
    // Trigger zones NEVER produce impulse responses (emit enter/exit only).
    if (IsTriggerPair(a, b)) {
        policy = MinPolicy(policy, CollisionPolicy::kDetectOnly);
    }

    // If either body is static or scripted/non-movable, downgrade TwoWayResponse -> OneWayResponse.
    if ((a.is_static || b.is_static || !a.IsMovable() || !b.IsMovable()) &&
        policy == CollisionPolicy::kTwoWayResponse) {
        policy = CollisionPolicy::kOneWayResponse;
    }

    // Apply per-entity max policy caps (e.g., DetectOnly scripted entities).
    auto cap_a = entity_max_policy_.find(a.entity);
    if (cap_a != entity_max_policy_.end()) {
        policy = MinPolicy(policy, cap_a->second);
    }
    auto cap_b = entity_max_policy_.find(b.entity);
    if (cap_b != entity_max_policy_.end()) {
        policy = MinPolicy(policy, cap_b->second);
    }

    return policy;
}

void CollisionProxyRegistry::RegisterOrUpdateProxy(const CollisionProxy& proxy) {
    if (!proxy.entity.IsValid()) return;
    proxies_[proxy.Key()] = proxy;
}

bool CollisionProxyRegistry::UnregisterProxy(const ProxyKey& key) {
    return proxies_.erase(key) > 0;
}

size_t CollisionProxyRegistry::UnregisterEntity(EntityId entity) {
    size_t removed = 0;
    for (auto it = proxies_.begin(); it != proxies_.end();) {
        if (it->first.entity == entity) {
            it = proxies_.erase(it);
            ++removed;
        } else {
            ++it;
        }
    }
    pair_matrix_.RemoveEntityOverrides(entity);
    return removed;
}

void CollisionProxyRegistry::Clear() {
    proxies_.clear();
    pair_matrix_.ResetDefaults();
}

const CollisionProxy* CollisionProxyRegistry::FindProxy(const ProxyKey& key) const {
    auto it = proxies_.find(key);
    return it == proxies_.end() ? nullptr : &it->second;
}

std::vector<const CollisionProxy*> CollisionProxyRegistry::FindProxiesForEntity(EntityId entity) const {
    std::vector<const CollisionProxy*> result;
    ProxyKey lower{entity, 0};
    for (auto it = proxies_.lower_bound(lower); it != proxies_.end() && it->first.entity == entity; ++it) {
        result.push_back(&it->second);
    }
    return result;
}

}  // namespace gs
