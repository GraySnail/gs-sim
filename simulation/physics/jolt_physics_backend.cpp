#include "simulation/physics/jolt_physics_backend.hpp"

// Jolt.h MUST always be included first before any other Jolt header.
#include <Jolt/Jolt.h>
#include <Jolt/RegisterTypes.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyLock.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/CollideShape.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Collision/CollisionDispatch.h>
#include <Jolt/Physics/Collision/ContactListener.h>
#include <Jolt/Physics/Collision/EstimateCollisionResponse.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/CompoundShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>
#include <Jolt/Physics/Collision/ShapeCast.h>
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/Physics/PhysicsSystem.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <unordered_map>
#include <unordered_set>

#include "simulation/collision/narrowphase_ccd.hpp"

namespace gs {

namespace {

// Thread-safe one-time Jolt global runtime registration.
void EnsureJoltInitialized() {
    static std::once_flag init_flag;
    std::call_once(init_flag, []() {
        JPH::RegisterDefaultAllocator();
        if (JPH::Factory::sInstance == nullptr) {
            JPH::Factory::sInstance = new JPH::Factory();
        }
        JPH::RegisterTypes();
    });
}

namespace JoltLayers {
static constexpr JPH::ObjectLayer kNonMoving = 0;
static constexpr JPH::ObjectLayer kMoving = 1;
static constexpr JPH::ObjectLayer kNumLayers = 2;
}  // namespace JoltLayers

namespace JoltBroadPhaseLayers {
static constexpr JPH::BroadPhaseLayer kNonMoving(0);
static constexpr JPH::BroadPhaseLayer kMoving(1);
static constexpr JPH::uint kNumLayers = 2;
}  // namespace JoltBroadPhaseLayers

class ObjectLayerPairFilterImpl final : public JPH::ObjectLayerPairFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer inObject1, JPH::ObjectLayer inObject2) const override {
        switch (inObject1) {
            case JoltLayers::kNonMoving:
                return inObject2 == JoltLayers::kMoving;
            case JoltLayers::kMoving:
                return true;
            default:
                return false;
        }
    }
};

class BPLayerInterfaceImpl final : public JPH::BroadPhaseLayerInterface {
public:
    BPLayerInterfaceImpl() {
        object_to_broadphase_[JoltLayers::kNonMoving] = JoltBroadPhaseLayers::kNonMoving;
        object_to_broadphase_[JoltLayers::kMoving] = JoltBroadPhaseLayers::kMoving;
    }

    JPH::uint GetNumBroadPhaseLayers() const override {
        return JoltBroadPhaseLayers::kNumLayers;
    }

    JPH::BroadPhaseLayer GetBroadPhaseLayer(JPH::ObjectLayer inLayer) const override {
        return object_to_broadphase_[inLayer];
    }

#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char* GetBroadPhaseLayerName(JPH::BroadPhaseLayer inLayer) const override {
        switch (static_cast<JPH::BroadPhaseLayer::Type>(inLayer)) {
            case static_cast<JPH::BroadPhaseLayer::Type>(JoltBroadPhaseLayers::kNonMoving):
                return "NON_MOVING";
            case static_cast<JPH::BroadPhaseLayer::Type>(JoltBroadPhaseLayers::kMoving):
                return "MOVING";
            default:
                return "UNKNOWN";
        }
    }
#endif

private:
    JPH::BroadPhaseLayer object_to_broadphase_[JoltLayers::kNumLayers];
};

class ObjectVsBroadPhaseLayerFilterImpl final : public JPH::ObjectVsBroadPhaseLayerFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer inLayer1,
                       JPH::BroadPhaseLayer inLayer2) const override {
        switch (inLayer1) {
            case JoltLayers::kNonMoving:
                return inLayer2 == JoltBroadPhaseLayers::kMoving;
            case JoltLayers::kMoving:
                return true;
            default:
                return false;
        }
    }
};

inline JPH::Vec3 ToJoltVec3(const Vec3f& v) {
    return JPH::Vec3(v.x, v.y, v.z);
}

inline Vec3f FromJoltVec3(JPH::Vec3Arg v) {
    return Vec3f{v.GetX(), v.GetY(), v.GetZ()};
}

inline JPH::Quat ToJoltQuat(const Quatf& q) {
    Quatf n = q.Normalized();
    return JPH::Quat(n.x, n.y, n.z, n.w);
}

inline Quatf FromJoltQuat(JPH::QuatArg q) {
    return Quatf{q.GetX(), q.GetY(), q.GetZ(), q.GetW()}.Normalized();
}

inline uint64_t PackEntityId(EntityId e) {
    return (static_cast<uint64_t>(e.id) << 32) | static_cast<uint64_t>(e.generation);
}

inline EntityId UnpackEntityId(uint64_t packed) {
    return EntityId{static_cast<uint32_t>(packed >> 32),
                    static_cast<uint32_t>(packed & 0xFFFFFFFFu)};
}

struct ProxyRecord {
    CollisionProxy proxy{};
    Transform3f world_pose = Transform3f::Identity();
};

struct EntityBodyRecord {
    JPH::BodyID body_id{};
    JPH::RefConst<JPH::Shape> shape{};
    Transform3f world_pose = Transform3f::Identity();
    uint32_t single_part_id = 0;
    bool is_compound = false;
    bool is_static_body = false;
    bool all_triggers = false;
    float total_mass = 1500.0f;
};

struct ContactMaterialProps {
    float restitution = 0.2f;
    float friction = 0.6f;
};

ContactMaterialProps ResolveMaterialProps(const SolverConfig& cfg,
                                          IMaterialDatabase* mat_db,
                                          MaterialHandle mat_a,
                                          MaterialHandle mat_b,
                                          const DynamicSurfaceState& surface) {
    ContactMaterialProps out{cfg.default_restitution, cfg.default_dynamic_friction};
    if (!mat_db) {
        if (surface.icing) {
            out.friction = std::min(out.friction, 0.22f);
        } else if (surface.wetness > 0.0f) {
            out.friction *= (1.0f - 0.35f * std::clamp(surface.wetness, 0.0f, 1.0f));
        }
        return out;
    }

    MaterialQuery q;
    q.domain = MaterialDomain::kContact;
    bool have_a = mat_a.IsValid();
    bool have_b = mat_b.IsValid();
    MaterialEvalResult ea = have_a ? mat_db->Evaluate(mat_a, surface, q) : MaterialEvalResult{};
    MaterialEvalResult eb = have_b ? mat_db->Evaluate(mat_b, surface, q) : MaterialEvalResult{};

    if (ea.valid && eb.valid) {
        out.restitution = std::max(ea.restitution, eb.restitution);
        out.friction = std::sqrt(std::max(0.0f, ea.dynamic_friction * eb.dynamic_friction));
    } else if (ea.valid) {
        out.restitution = ea.restitution;
        out.friction = ea.dynamic_friction;
    } else if (eb.valid) {
        out.restitution = eb.restitution;
        out.friction = eb.dynamic_friction;
    }
    return out;
}

// Build primitive Jolt shape WITHOUT applying proxy.local_transform (used for CompoundShape children).
JPH::RefConst<JPH::Shape> BuildJoltBaseShape(const CollisionProxy& proxy) {
    JPH::RefConst<JPH::Shape> base_shape;

    switch (proxy.shape_type) {
        case ShapeType::kObb:
        case ShapeType::kTriggerZone: {
            float hx = std::max(proxy.half_extents.x, 1e-3f);
            float hy = std::max(proxy.half_extents.y, 1e-3f);
            float hz = std::max(proxy.half_extents.z, 1e-3f);
            float min_half = std::min({hx, hy, hz});
            float convex_r = std::min(0.01f, 0.25f * min_half);
            JPH::BoxShapeSettings settings(JPH::Vec3(hx, hy, hz), convex_r);
            auto res = settings.Create();
            if (res.IsValid()) {
                base_shape = res.Get();
            }
            break;
        }
        case ShapeType::kSphere: {
            float r = std::max(proxy.radius, 1e-3f);
            JPH::SphereShapeSettings settings(r);
            auto res = settings.Create();
            if (res.IsValid()) {
                base_shape = res.Get();
            }
            break;
        }
        case ShapeType::kCapsule: {
            float r = std::max(proxy.radius, 1e-3f);
            float hh = std::max(proxy.half_height, 1e-4f);
            JPH::CapsuleShapeSettings cap_settings(hh, r);
            auto cap_res = cap_settings.Create();
            if (cap_res.IsValid()) {
                // gs::CollisionProxy capsules are aligned along local +Z, whereas Jolt's
                // CapsuleShape is aligned along local +Y. Rotate +90 deg around X to align Y -> Z.
                JPH::Quat rot_y_to_z =
                    JPH::Quat::sRotation(JPH::Vec3::sAxisX(), 0.5f * JPH::JPH_PI);
                JPH::RotatedTranslatedShapeSettings rt_settings(
                    JPH::Vec3::sZero(), rot_y_to_z, cap_res.Get());
                auto rt_res = rt_settings.Create();
                if (rt_res.IsValid()) {
                    base_shape = rt_res.Get();
                } else {
                    base_shape = cap_res.Get();
                }
            }
            break;
        }
        case ShapeType::kStaticMesh: {
            if (!proxy.static_triangles.empty()) {
                JPH::TriangleList tris;
                tris.reserve(proxy.static_triangles.size());
                auto is_finite_v = [](const Vec3f& v) {
                    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
                };
                for (uint32_t i = 0; i < proxy.static_triangles.size(); ++i) {
                    const auto& t = proxy.static_triangles[i];
                    if (!is_finite_v(t.v0) || !is_finite_v(t.v1) || !is_finite_v(t.v2)) {
                        continue;
                    }
                    const Vec3f cross = (t.v1 - t.v0).Cross(t.v2 - t.v0);
                    if (cross.LengthSq() < 1e-12f) {
                        continue;
                    }
                    tris.push_back(JPH::Triangle(
                        JPH::Float3(t.v0.x, t.v0.y, t.v0.z),
                        JPH::Float3(t.v1.x, t.v1.y, t.v1.z),
                        JPH::Float3(t.v2.x, t.v2.y, t.v2.z),
                        0u,
                        i));
                }
                if (!tris.empty()) {
                    JPH::MeshShapeSettings settings(tris);
                    settings.mPerTriangleUserData = true;
                    auto res = settings.Create();
                    if (res.IsValid()) {
                        base_shape = res.Get();
                    }
                }
            }
            if (!base_shape) {
                JPH::BoxShapeSettings fallback(JPH::Vec3(0.05f, 0.05f, 0.05f), 0.005f);
                auto res = fallback.Create();
                if (res.IsValid()) {
                    base_shape = res.Get();
                }
            }
            break;
        }
    }

    if (!base_shape) {
        JPH::BoxShapeSettings fallback(JPH::Vec3(0.5f, 0.5f, 0.5f), 0.01f);
        base_shape = fallback.Create().Get();
    }
    return base_shape;
}

// Build single-proxy Jolt shape, wrapping non-identity local_transform when not kStaticMesh.
JPH::RefConst<JPH::Shape> BuildJoltSingleShape(const CollisionProxy& proxy) {
    JPH::RefConst<JPH::Shape> base_shape = BuildJoltBaseShape(proxy);

    const Vec3f& lt = proxy.local_transform.translation;
    const Quatf lq = proxy.local_transform.rotation.Normalized();
    bool has_offset = lt.LengthSq() > 1e-12f || std::abs(lq.w) < 0.999999f;
    if (has_offset && proxy.shape_type != ShapeType::kStaticMesh) {
        JPH::RotatedTranslatedShapeSettings rt(ToJoltVec3(lt), ToJoltQuat(lq), base_shape);
        auto res = rt.Create();
        if (res.IsValid()) {
            return res.Get();
        }
    }
    return base_shape;
}

class IgnoreBodySetFilter final : public JPH::BodyFilter {
public:
    explicit IgnoreBodySetFilter(const std::unordered_set<uint32_t>& ignored)
        : ignored_(ignored) {}

    bool ShouldCollide(const JPH::BodyID& inBodyID) const override {
        return ignored_.find(inBodyID.GetIndexAndSequenceNumber()) == ignored_.end();
    }
    bool ShouldCollideLocked(const JPH::Body& inBody) const override {
        return ignored_.find(inBody.GetID().GetIndexAndSequenceNumber()) == ignored_.end();
    }

private:
    const std::unordered_set<uint32_t>& ignored_;
};

// Runtime evaluation helper for a MotionSegment over its clamped [eff_start, eff_end] window.
struct SegmentRuntime {
    const MotionSegment* seg = nullptr;
    RationalTime eff_end_rt{};
    double seg_t0 = 0.0;
    double seg_t1 = 0.0;
    double eff_start = 0.0;
    double eff_end = 0.0;
    bool has_accel = false;
    bool use_kinematic_only = false;
    bool activated = false;
    bool captured = false;

    Transform3f captured_pose{};
    Vec3f captured_vel{};
    Vec3f captured_ang_vel{};

    Transform3f EvalPose(double t_s) const {
        if (seg->is_breakpoint) {
            return seg->pose_end;
        }
        if (use_kinematic_only) {
            double elapsed = std::max(0.0, t_s - seg_t0);
            float ef = static_cast<float>(elapsed);
            Transform3f out = seg->pose_start;
            out.translation = seg->pose_start.translation +
                              seg->vel_start * ef +
                              seg->accel * (0.5f * ef * ef);
            float omega_mag = seg->angular_vel.Length();
            if (omega_mag > 1e-6f && elapsed > 1e-9) {
                Quatf dq = Quatf::FromAxisAngle(seg->angular_vel / omega_mag, omega_mag * ef);
                out.rotation = (dq * seg->pose_start.rotation).Normalized();
            }
            return out;
        }
        return EvaluateMotionSegmentPose(*seg, t_s);
    }

    Vec3f EvalVel(double t_s) const {
        if (seg->is_breakpoint) {
            return seg->vel_end;
        }
        if (use_kinematic_only) {
            double elapsed = std::max(0.0, t_s - seg_t0);
            return seg->vel_start + seg->accel * static_cast<float>(elapsed);
        }
        return EvaluateMotionSegmentVelocity(*seg, t_s);
    }

    Vec3f EvalAngularVel() const {
        if (seg->is_breakpoint) {
            return seg->angular_vel;
        }
        if (use_kinematic_only) {
            return seg->angular_vel;
        }
        return EvaluateMotionSegmentAngularVelocity(*seg);
    }
};

Aabb3f ComputeShapeSweptWorldAabb(const JPH::Shape* shape,
                                  const Transform3f& pose0,
                                  const Transform3f& pose1,
                                  float extra_margin) {
    JPH::Mat44 m0 = JPH::Mat44::sRotationTranslation(ToJoltQuat(pose0.rotation),
                                                     ToJoltVec3(pose0.translation));
    JPH::Mat44 m1 = JPH::Mat44::sRotationTranslation(ToJoltQuat(pose1.rotation),
                                                     ToJoltVec3(pose1.translation));
    JPH::AABox b0 = shape->GetWorldSpaceBounds(m0.PreTranslated(shape->GetCenterOfMass()),
                                               JPH::Vec3::sReplicate(1.0f));
    JPH::AABox b1 = shape->GetWorldSpaceBounds(m1.PreTranslated(shape->GetCenterOfMass()),
                                               JPH::Vec3::sReplicate(1.0f));
    Aabb3f out;
    out.Expand(FromJoltVec3(b0.mMin));
    out.Expand(FromJoltVec3(b0.mMax));
    out.Expand(FromJoltVec3(b1.mMin));
    out.Expand(FromJoltVec3(b1.mMax));
    if (extra_margin > 0.0f) {
        out.ExpandMargin(extra_margin);
    }
    return out;
}

struct DynamicSweptEntry {
    size_t runtime_idx = 0;
    const EntityBodyRecord* body = nullptr;
    Aabb3f swept_aabb{};
};

// Deterministic O(N log N) Sweep-and-Prune (SAP) broadphase over precomputed dynamic swept AABBs.
// Eliminates O(N^2) all-pairs loops while returning canonical (i < j) overlapping pairs.
std::vector<std::pair<size_t, size_t>> CollectOverlappingDynamicPairs(
    const std::vector<DynamicSweptEntry>& entries) {
    std::vector<std::pair<size_t, size_t>> pairs;
    const size_t n = entries.size();
    if (n < 2u) return pairs;

    // Select principal spatial axis with largest center variance for tight interval pruning.
    double mean[3] = {0.0, 0.0, 0.0};
    for (const auto& e : entries) {
        Vec3f c = e.swept_aabb.Center();
        mean[0] += c.x;
        mean[1] += c.y;
        mean[2] += c.z;
    }
    const double inv_n = 1.0 / static_cast<double>(n);
    mean[0] *= inv_n;
    mean[1] *= inv_n;
    mean[2] *= inv_n;

    double var[3] = {0.0, 0.0, 0.0};
    for (const auto& e : entries) {
        Vec3f c = e.swept_aabb.Center();
        const double dx = c.x - mean[0];
        const double dy = c.y - mean[1];
        const double dz = c.z - mean[2];
        var[0] += dx * dx;
        var[1] += dy * dy;
        var[2] += dz * dz;
    }
    int axis = 0;
    if (var[1] > var[axis]) axis = 1;
    if (var[2] > var[axis]) axis = 2;

    auto axis_min = [axis](const Aabb3f& b) {
        return axis == 0 ? b.min.x : (axis == 1 ? b.min.y : b.min.z);
    };
    auto axis_max = [axis](const Aabb3f& b) {
        return axis == 0 ? b.max.x : (axis == 1 ? b.max.y : b.max.z);
    };

    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const float ma = axis_min(entries[a].swept_aabb);
        const float mb = axis_min(entries[b].swept_aabb);
        if (ma != mb) return ma < mb;
        return entries[a].runtime_idx < entries[b].runtime_idx;
    });

    for (size_t si = 0; si < n; ++si) {
        const size_t ia = order[si];
        const Aabb3f& ba = entries[ia].swept_aabb;
        const float max_a = axis_max(ba);
        for (size_t sj = si + 1u; sj < n; ++sj) {
            const size_t ib = order[sj];
            const Aabb3f& bb = entries[ib].swept_aabb;
            if (axis_min(bb) > max_a) {
                break;
            }
            if (ba.Intersects(bb)) {
                size_t lo = entries[ia].runtime_idx;
                size_t hi = entries[ib].runtime_idx;
                if (hi < lo) std::swap(lo, hi);
                pairs.emplace_back(lo, hi);
            }
        }
    }

    std::sort(pairs.begin(), pairs.end());
    return pairs;
}

}  // namespace

struct JoltPhysicsBackend::Impl {
    // Deterministic contact listener collecting and deduplicating observations during Jolt Update.
    class DeterministicContactListener final : public JPH::ContactListener {
    public:
        explicit DeterministicContactListener(Impl* owner) : owner_(owner) {}

        void BeginStep(double step_t_start_s,
                       const DynamicSurfaceState& surface_state,
                       const std::map<ProxyPairKey, double>& precomputed_tois,
                       const std::set<EntityId>& segmented_entities) {
            current_substep_t_start_s_ = step_t_start_s;
            surface_state_ = surface_state;
            precomputed_tois_ = &precomputed_tois;
            segmented_entities_ = &segmented_entities;
            active_slice_entities_ = nullptr;
            dedup_observations_.clear();
            colliding_entities_.clear();
        }

        void SetSubstepSlice(double substep_t_start_s,
                             const std::set<EntityId>* active_slice_entities) {
            current_substep_t_start_s_ = substep_t_start_s;
            active_slice_entities_ = active_slice_entities;
        }

        JPH::ValidateResult OnContactValidate(
            const JPH::Body& inBody1,
            const JPH::Body& inBody2,
            JPH::RVec3Arg /*inBaseOffset*/,
            const JPH::CollideShapeResult& inCollisionResult) override {
            EntityId eid1 = UnpackEntityId(inBody1.GetUserData());
            EntityId eid2 = UnpackEntityId(inBody2.GetUserData());

            // Gate inactive multi-rate segmented bodies outside their [eff_start, eff_end] slice.
            if (segmented_entities_ && active_slice_entities_) {
                if (segmented_entities_->count(eid1) > 0 && active_slice_entities_->count(eid1) == 0) {
                    return JPH::ValidateResult::RejectAllContactsForThisBodyPair;
                }
                if (segmented_entities_->count(eid2) > 0 && active_slice_entities_->count(eid2) == 0) {
                    return JPH::ValidateResult::RejectAllContactsForThisBodyPair;
                }
            }

            const EntityBodyRecord* eb1 = owner_->FindEntityBody(eid1);
            const EntityBodyRecord* eb2 = owner_->FindEntityBody(eid2);
            const bool any_compound = (eb1 && eb1->is_compound) || (eb2 && eb2->is_compound);

            const ProxyRecord* rec1 =
                owner_->ResolveProxy(eid1, inBody1.GetShape(), inCollisionResult.mSubShapeID1);
            const ProxyRecord* rec2 =
                owner_->ResolveProxy(eid2, inBody2.GetShape(), inCollisionResult.mSubShapeID2);
            if (!rec1 || !rec2) {
                return any_compound ? JPH::ValidateResult::RejectContact
                                    : JPH::ValidateResult::RejectAllContactsForThisBodyPair;
            }
            CollisionPolicy pol =
                owner_->pair_matrix_.ResolvePolicy(rec1->proxy, rec2->proxy);
            if (pol == CollisionPolicy::kIgnore) {
                return any_compound ? JPH::ValidateResult::RejectContact
                                    : JPH::ValidateResult::RejectAllContactsForThisBodyPair;
            }
            return any_compound ? JPH::ValidateResult::AcceptContact
                                : JPH::ValidateResult::AcceptAllContactsForThisBodyPair;
        }

        void OnContactAdded(const JPH::Body& inBody1,
                            const JPH::Body& inBody2,
                            const JPH::ContactManifold& inManifold,
                            JPH::ContactSettings& ioSettings) override {
            RecordContact(inBody1, inBody2, inManifold, ioSettings);
        }

        void OnContactPersisted(const JPH::Body& inBody1,
                                const JPH::Body& inBody2,
                                const JPH::ContactManifold& inManifold,
                                JPH::ContactSettings& ioSettings) override {
            RecordContact(inBody1, inBody2, inManifold, ioSettings);
        }

        std::vector<RawContactObservation> DeduplicatedObservations() const {
            std::vector<RawContactObservation> out;
            out.reserve(dedup_observations_.size());
            for (const auto& kv : dedup_observations_) {
                out.push_back(kv.second);
            }
            return out;
        }

        const std::set<EntityId>& CollidingEntities() const { return colliding_entities_; }

    private:
        void RecordContact(const JPH::Body& inBody1,
                           const JPH::Body& inBody2,
                           const JPH::ContactManifold& inManifold,
                           JPH::ContactSettings& ioSettings) {
            EntityId eid1 = UnpackEntityId(inBody1.GetUserData());
            EntityId eid2 = UnpackEntityId(inBody2.GetUserData());

            if (segmented_entities_ && active_slice_entities_) {
                if ((segmented_entities_->count(eid1) > 0 && active_slice_entities_->count(eid1) == 0) ||
                    (segmented_entities_->count(eid2) > 0 && active_slice_entities_->count(eid2) == 0)) {
                    ioSettings.mIsSensor = true;
                    return;
                }
            }

            const ProxyRecord* rec1 =
                owner_->ResolveProxy(eid1, inBody1.GetShape(), inManifold.mSubShapeID1);
            const ProxyRecord* rec2 =
                owner_->ResolveProxy(eid2, inBody2.GetShape(), inManifold.mSubShapeID2);
            if (!rec1 || !rec2) return;

            CollisionPolicy pol =
                owner_->pair_matrix_.ResolvePolicy(rec1->proxy, rec2->proxy);
            if (pol == CollisionPolicy::kIgnore) {
                ioSettings.mIsSensor = true;
                return;
            }

            ContactMaterialProps mat = ResolveMaterialProps(
                owner_->config_, owner_->material_db_,
                rec1->proxy.material, rec2->proxy.material, surface_state_);
            ioSettings.mCombinedFriction = mat.friction;
            ioSettings.mCombinedRestitution = mat.restitution;

            const bool is_detect_only =
                (pol == CollisionPolicy::kDetectOnly) ||
                CollisionPairMatrix::IsTriggerPair(rec1->proxy, rec2->proxy);
            bool both_immovable = false;
            if (is_detect_only) {
                ioSettings.mIsSensor = true;
            } else if (pol == CollisionPolicy::kOneWayResponse) {
                const bool m1 = !rec1->proxy.is_static && rec1->proxy.IsMovable();
                const bool m2 = !rec2->proxy.is_static && rec2->proxy.IsMovable();
                if (m1 && !m2) {
                    ioSettings.mInvMassScale2 = 0.0f;
                    ioSettings.mInvInertiaScale2 = 0.0f;
                } else if (!m1 && m2) {
                    ioSettings.mInvMassScale1 = 0.0f;
                    ioSettings.mInvInertiaScale1 = 0.0f;
                } else if (!m1 && !m2) {
                    // Static vs scripted kinematic or scripted kinematic vs scripted kinematic:
                    // zero both inverse mass/inertia scales and mark sensor so Jolt solver and
                    // LinearCast CCD never deflect or stop scripted kinematic trajectories.
                    ioSettings.mInvMassScale1 = 0.0f;
                    ioSettings.mInvInertiaScale1 = 0.0f;
                    ioSettings.mInvMassScale2 = 0.0f;
                    ioSettings.mInvInertiaScale2 = 0.0f;
                    ioSettings.mIsSensor = true;
                    both_immovable = true;
                } else {
                    // Both movable dynamic under explicit OneWayResponse: heavier body resists,
                    // lighter yields; on equal mass, break ties canonically by ProxyKey order
                    // (smaller ProxyKey movable, larger ProxyKey resists, matching local_solver).
                    if (std::abs(rec1->proxy.mass - rec2->proxy.mass) > 1e-3f) {
                        if (rec1->proxy.mass > rec2->proxy.mass) {
                            ioSettings.mInvMassScale1 = 0.0f;
                            ioSettings.mInvInertiaScale1 = 0.0f;
                        } else {
                            ioSettings.mInvMassScale2 = 0.0f;
                            ioSettings.mInvInertiaScale2 = 0.0f;
                        }
                    } else if (rec1->proxy.Key() < rec2->proxy.Key()) {
                        ioSettings.mInvMassScale2 = 0.0f;
                        ioSettings.mInvInertiaScale2 = 0.0f;
                    } else {
                        ioSettings.mInvMassScale1 = 0.0f;
                        ioSettings.mInvInertiaScale1 = 0.0f;
                    }
                }
            }

            RawContactObservation obs;
            obs.proxy_a = rec1->proxy.Key();
            obs.proxy_b = rec2->proxy.Key();
            obs.material_a = rec1->proxy.material;
            obs.material_b = rec2->proxy.material;

            JPH::RVec3 cp = inManifold.mRelativeContactPointsOn1.empty()
                                ? inManifold.mBaseOffset
                                : inManifold.GetWorldSpaceContactPointOn1(0);
            obs.contact_point = FromJoltVec3(cp);
            // Jolt mWorldSpaceNormal points from body 1 to body 2 (moves body 2 out of body 1).
            obs.normal_a_to_b = FromJoltVec3(inManifold.mWorldSpaceNormal).Normalized();

            Vec3f v1 = FromJoltVec3(inBody1.GetLinearVelocity());
            Vec3f v2 = FromJoltVec3(inBody2.GetLinearVelocity());
            obs.relative_normal_vel = (v2 - v1).Dot(obs.normal_a_to_b);

            ProxyPairKey pk = ProxyPairKey::Make(obs.proxy_a, obs.proxy_b);
            if (precomputed_tois_) {
                auto it = precomputed_tois_->find(pk);
                if (it != precomputed_tois_->end()) {
                    obs.toi_s = it->second;
                    obs.ccd_exact = true;
                } else {
                    obs.toi_s = current_substep_t_start_s_;
                    obs.ccd_exact = false;
                }
            } else {
                obs.toi_s = current_substep_t_start_s_;
                obs.ccd_exact = false;
            }

            if (!is_detect_only) {
                if (both_immovable) {
                    obs.impulse_ns = 0.0f;
                } else {
                    JPH::CollisionEstimationResult est;
                    JPH::EstimateCollisionResponse(
                        inBody1, inBody2, inManifold, est,
                        ioSettings.mCombinedFriction,
                        ioSettings.mCombinedRestitution,
                        owner_->config_.restitution_velocity_threshold_mps,
                        10);
                    float total_impulse = 0.0f;
                    for (const auto& imp : est.mImpulses) {
                        total_impulse += std::abs(imp.mContactImpulse);
                    }
                    if (total_impulse <= 1e-6f) {
                        // Fallback analytic normal impulse estimate when speculative/zero-penetration.
                        float vn = (v1 - v2).Dot(obs.normal_a_to_b);
                        float inv_m = (ioSettings.mInvMassScale1 > 0.0f ? rec1->proxy.EffectiveInvMass() : 0.0f) +
                                      (ioSettings.mInvMassScale2 > 0.0f ? rec2->proxy.EffectiveInvMass() : 0.0f);
                        if (vn > 0.0f && inv_m > 0.0f) {
                            total_impulse = (1.0f + ioSettings.mCombinedRestitution) * vn / inv_m;
                        }
                    }
                    obs.impulse_ns = total_impulse;
                    if (!rec1->proxy.is_static && ioSettings.mInvMassScale1 > 0.0f) {
                        colliding_entities_.insert(rec1->proxy.entity);
                    }
                    if (!rec2->proxy.is_static && ioSettings.mInvMassScale2 > 0.0f) {
                        colliding_entities_.insert(rec2->proxy.entity);
                    }
                }
            }

            // Canonicalize direction to match pk (pk.a -> pk.b) before deduplicating across substeps.
            if (obs.proxy_b < obs.proxy_a) {
                std::swap(obs.proxy_a, obs.proxy_b);
                std::swap(obs.material_a, obs.material_b);
                obs.normal_a_to_b = -obs.normal_a_to_b;
            }

            auto dit = dedup_observations_.find(pk);
            if (dit == dedup_observations_.end()) {
                dedup_observations_[pk] = obs;
            } else {
                RawContactObservation& existing = dit->second;
                if (obs.ccd_exact && !existing.ccd_exact) {
                    existing.toi_s = obs.toi_s;
                    existing.ccd_exact = true;
                } else if (obs.ccd_exact == existing.ccd_exact) {
                    existing.toi_s = std::min(existing.toi_s, obs.toi_s);
                }
                if (obs.impulse_ns.has_value()) {
                    float prev_imp = existing.impulse_ns.value_or(0.0f);
                    if (*obs.impulse_ns > prev_imp) {
                        if (prev_imp <= 1e-6f) {
                            existing.contact_point = obs.contact_point;
                            existing.normal_a_to_b = obs.normal_a_to_b;
                            existing.relative_normal_vel = obs.relative_normal_vel;
                        }
                        existing.impulse_ns = *obs.impulse_ns;
                    } else if (!existing.impulse_ns.has_value()) {
                        existing.impulse_ns = *obs.impulse_ns;
                    }
                }
            }
        }

        Impl* owner_ = nullptr;
        double current_substep_t_start_s_ = 0.0;
        DynamicSurfaceState surface_state_{};
        const std::map<ProxyPairKey, double>* precomputed_tois_ = nullptr;
        const std::set<EntityId>* segmented_entities_ = nullptr;
        const std::set<EntityId>* active_slice_entities_ = nullptr;
        std::map<ProxyPairKey, RawContactObservation> dedup_observations_;
        std::set<EntityId> colliding_entities_;
    };

    Impl(const SolverConfig& config, IMaterialDatabase* material_db)
        : config_(config),
          material_db_(material_db),
          temp_allocator_(16 * 1024 * 1024),
          job_system_(JPH::cMaxPhysicsJobs, JPH::cMaxPhysicsBarriers, 0),
          contact_listener_(this) {
        EnsureJoltInitialized();
        InitPhysicsSystem();
    }

    ~Impl() {
        DestroyAllJoltBodies();
    }

    void InitPhysicsSystem() {
        constexpr JPH::uint kMaxBodies = 16384;
        constexpr JPH::uint kNumBodyMutexes = 0;  // Default
        constexpr JPH::uint kMaxBodyPairs = 65536;
        constexpr JPH::uint kMaxContactConstraints = 16384;

        physics_system_ = std::make_unique<JPH::PhysicsSystem>();
        physics_system_->Init(kMaxBodies, kNumBodyMutexes, kMaxBodyPairs,
                              kMaxContactConstraints,
                              bp_layer_interface_,
                              object_vs_bp_filter_,
                              object_layer_pair_filter_);
        physics_system_->SetGravity(JPH::Vec3::sZero());
        physics_system_->SetContactListener(&contact_listener_);

        JPH::PhysicsSettings settings = physics_system_->GetPhysicsSettings();
        settings.mLinearCastThreshold = 0.25f;
        settings.mLinearCastMaxPenetration = 0.1f;
        settings.mNumVelocitySteps = std::max<JPH::uint>(10u, config_.solver_iterations);
        settings.mNumPositionSteps = 2u;
        settings.mMinVelocityForRestitution = config_.restitution_velocity_threshold_mps;
        settings.mPenetrationSlop = std::max(1e-4f, config_.penetration_slop_m);
        settings.mSpeculativeContactDistance = 0.01f;
        settings.mAllowSleeping = false;
        physics_system_->SetPhysicsSettings(settings);
        initial_sync_pending_ = true;
        static_broadphase_dirty_ = false;
    }

    void DestroyAllJoltBodies() {
        if (!physics_system_) return;
        JPH::BodyInterface& bi = physics_system_->GetBodyInterfaceNoLock();
        for (auto& kv : entity_bodies_) {
            if (!kv.second.body_id.IsInvalid()) {
                if (bi.IsAdded(kv.second.body_id)) {
                    bi.RemoveBody(kv.second.body_id);
                }
                bi.DestroyBody(kv.second.body_id);
                kv.second.body_id = JPH::BodyID();
            }
        }
        entity_bodies_.clear();
        body_id_to_entity_.clear();
        dirty_entities_.clear();
    }

    // Incrementally synchronizes only dirty entities via BodyInterface::CreateBody / AddBody /
    // RemoveBody / DestroyBody in strictly canonical EntityId order (preserving bit-identical
    // determinism without O(N) full-world rebuilds on every spawn/despawn).
    // Caller MUST hold mutex_.
    void EnsureBodiesSyncedLocked() const {
        if (dirty_entities_.empty()) return;
        auto* self = const_cast<Impl*>(this);
        self->SyncDirtyEntitiesLocked();
    }

    void SyncDirtyEntitiesLocked() {
        if (dirty_entities_.empty() || !physics_system_) return;
        JPH::BodyInterface& bi = physics_system_->GetBodyInterfaceNoLock();

        for (const EntityId& eid : dirty_entities_) {
            // 1. Remove & destroy any existing Jolt body for this entity.
            auto old_it = entity_bodies_.find(eid);
            if (old_it != entity_bodies_.end()) {
                if (old_it->second.is_static_body) {
                    static_broadphase_dirty_ = true;
                }
                JPH::BodyID old_id = old_it->second.body_id;
                if (!old_id.IsInvalid()) {
                    body_id_to_entity_.erase(old_id.GetIndexAndSequenceNumber());
                    if (bi.IsAdded(old_id)) {
                        bi.RemoveBody(old_id);
                    }
                    bi.DestroyBody(old_id);
                }
                entity_bodies_.erase(old_it);
            }

            // 2. Collect all remaining proxies for this entity in canonical part_id order.
            std::vector<const ProxyRecord*> ent_proxies;
            ProxyKey lower{eid, 0u};
            for (auto pit = proxies_.lower_bound(lower);
                 pit != proxies_.end() && pit->first.entity == eid;
                 ++pit) {
                ent_proxies.push_back(&pit->second);
            }
            if (ent_proxies.empty()) {
                continue;
            }

            // 3. Determine aggregate rigid-body properties (static vs dynamic, compound vs single).
            bool any_static_mesh = false;
            bool all_static = true;
            bool all_triggers = true;
            float total_mass = 0.0f;
            for (const ProxyRecord* pr : ent_proxies) {
                if (pr->proxy.shape_type == ShapeType::kStaticMesh) {
                    any_static_mesh = true;
                }
                if (!pr->proxy.is_static && pr->proxy.shape_type != ShapeType::kStaticMesh) {
                    all_static = false;
                    if (pr->proxy.shape_type != ShapeType::kTriggerZone) {
                        total_mass += std::max(0.01f, pr->proxy.mass);
                    }
                }
                if (pr->proxy.shape_type != ShapeType::kTriggerZone) {
                    all_triggers = false;
                }
            }
            const bool is_static_body = all_static || any_static_mesh;
            if (total_mass <= 0.0f) {
                total_mass = std::max(0.01f, ent_proxies.front()->proxy.mass);
            }

            EntityBodyRecord eb{};
            eb.is_static_body = is_static_body;
            eb.all_triggers = all_triggers;
            eb.total_mass = total_mass;
            eb.single_part_id = ent_proxies.front()->proxy.part_id;
            eb.world_pose = ent_proxies.front()->world_pose;

            Transform3f body_pose = eb.world_pose;
            if (ent_proxies.size() == 1u) {
                const ProxyRecord* pr = ent_proxies.front();
                eb.shape = BuildJoltSingleShape(pr->proxy);
                eb.is_compound = false;
                if (pr->proxy.shape_type == ShapeType::kStaticMesh) {
                    body_pose = pr->world_pose * pr->proxy.local_transform;
                }
            } else {
                Transform3f inv_base = eb.world_pose.Inverse();
                JPH::StaticCompoundShapeSettings compound_settings;
                for (const ProxyRecord* pr : ent_proxies) {
                    JPH::RefConst<JPH::Shape> sub_shape = BuildJoltBaseShape(pr->proxy);
                    Transform3f rel_tf = inv_base * pr->world_pose * pr->proxy.local_transform;
                    compound_settings.AddShape(
                        ToJoltVec3(rel_tf.translation),
                        ToJoltQuat(rel_tf.rotation),
                        sub_shape.GetPtr(),
                        pr->proxy.part_id);
                }
                auto cres = compound_settings.Create(temp_allocator_);
                if (cres.IsValid()) {
                    eb.shape = cres.Get();
                    eb.is_compound = true;
                } else {
                    eb.shape = BuildJoltSingleShape(ent_proxies.front()->proxy);
                    eb.is_compound = false;
                }
            }

            JPH::EMotionType motion_type =
                is_static_body ? JPH::EMotionType::Static : JPH::EMotionType::Dynamic;
            JPH::ObjectLayer obj_layer =
                is_static_body ? JoltLayers::kNonMoving : JoltLayers::kMoving;

            JPH::BodyCreationSettings bcs(
                eb.shape,
                ToJoltVec3(body_pose.translation),
                ToJoltQuat(body_pose.rotation),
                motion_type,
                obj_layer);
            bcs.mUserData = PackEntityId(eid);
            bcs.mAllowSleeping = false;
            bcs.mGravityFactor = 0.0f;
            bcs.mLinearDamping = 0.0f;
            bcs.mAngularDamping = 0.0f;
            bcs.mFriction = config_.default_dynamic_friction;
            bcs.mRestitution = config_.default_restitution;
            bcs.mIsSensor = all_triggers;

            if (!is_static_body) {
                bcs.mMotionQuality = JPH::EMotionQuality::LinearCast;
                bcs.mMaxLinearVelocity = 1000.0f;
                bcs.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
                bcs.mMassPropertiesOverride.mMass = std::max(0.01f, total_mass);
            }

            JPH::Body* body = bi.CreateBody(bcs);
            if (body) {
                eb.body_id = body->GetID();
                bi.AddBody(eb.body_id,
                           is_static_body ? JPH::EActivation::DontActivate
                                          : JPH::EActivation::Activate);
                body_id_to_entity_[eb.body_id.GetIndexAndSequenceNumber()] = eid;
                if (is_static_body) {
                    static_broadphase_dirty_ = true;
                }
                entity_bodies_[eid] = std::move(eb);
            }
        }

        if ((initial_sync_pending_ || static_broadphase_dirty_) && !entity_bodies_.empty()) {
            physics_system_->OptimizeBroadPhase();
            initial_sync_pending_ = false;
            static_broadphase_dirty_ = false;
        }
        dirty_entities_.clear();
    }

    const EntityBodyRecord* FindEntityBody(EntityId eid) const {
        auto it = entity_bodies_.find(eid);
        return it != entity_bodies_.end() ? &it->second : nullptr;
    }

    std::optional<EntityId> FindEntityByBodyId(JPH::BodyID id) const {
        auto it = body_id_to_entity_.find(id.GetIndexAndSequenceNumber());
        if (it == body_id_to_entity_.end()) return std::nullopt;
        return it->second;
    }

    const ProxyRecord* ResolveProxy(EntityId eid,
                                    const JPH::Shape* shape,
                                    JPH::SubShapeID sub_id) const {
        auto ebit = entity_bodies_.find(eid);
        if (ebit == entity_bodies_.end()) return nullptr;
        const EntityBodyRecord& eb = ebit->second;
        uint32_t part_id = eb.single_part_id;
        if (eb.is_compound && shape && shape->GetType() == JPH::EShapeType::Compound) {
            const auto* compound = static_cast<const JPH::CompoundShape*>(shape);
            if (compound->IsSubShapeIDValid(sub_id)) {
                JPH::SubShapeID rem;
                JPH::uint32 sub_idx = compound->GetSubShapeIndexFromID(sub_id, rem);
                part_id = compound->GetCompoundUserData(sub_idx);
            }
        }
        auto pit = proxies_.find(ProxyKey{eid, part_id});
        if (pit != proxies_.end()) {
            return &pit->second;
        }
        auto fallback = proxies_.find(ProxyKey{eid, eb.single_part_id});
        return fallback != proxies_.end() ? &fallback->second : nullptr;
    }

    // Set Jolt body origin pose & linear/angular velocity (converting origin velocity to COM velocity).
    static void SetBodyPoseAndVelocity(JPH::BodyInterface& bi,
                                       const EntityBodyRecord& eb,
                                       const Transform3f& pose,
                                       const Vec3f& vel_origin,
                                       const Vec3f& ang_vel) {
        JPH::Quat jrot = ToJoltQuat(pose.rotation);
        bi.SetPositionAndRotation(
            eb.body_id,
            ToJoltVec3(pose.translation),
            jrot,
            JPH::EActivation::Activate);
        JPH::Vec3 jv = ToJoltVec3(vel_origin);
        JPH::Vec3 jw = ToJoltVec3(ang_vel);
        if (eb.shape) {
            JPH::Vec3 com = eb.shape->GetCenterOfMass();
            if (!com.IsNearZero()) {
                jv += jw.Cross(jrot * com);
            }
        }
        bi.SetLinearAndAngularVelocity(eb.body_id, jv, jw);
        bi.SetMotionQuality(eb.body_id, JPH::EMotionQuality::LinearCast);
    }

    static void SetBodyLinearVelocityFromOrigin(JPH::BodyInterface& bi,
                                                const EntityBodyRecord& eb,
                                                const Vec3f& vel_origin) {
        JPH::Quat jrot = bi.GetRotation(eb.body_id);
        JPH::Vec3 jw = bi.GetAngularVelocity(eb.body_id);
        JPH::Vec3 jv = ToJoltVec3(vel_origin);
        if (eb.shape) {
            JPH::Vec3 com = eb.shape->GetCenterOfMass();
            if (!com.IsNearZero()) {
                jv += jw.Cross(jrot * com);
            }
        }
        bi.SetLinearVelocity(eb.body_id, jv);
    }

    static void ReadBodyPoseAndVelocity(const JPH::BodyInterface& bi,
                                        const EntityBodyRecord& eb,
                                        Transform3f& out_pose,
                                        Vec3f& out_vel_origin,
                                        Vec3f& out_ang_vel) {
        JPH::RVec3 pos;
        JPH::Quat rot;
        bi.GetPositionAndRotation(eb.body_id, pos, rot);
        JPH::Vec3 jv = bi.GetLinearVelocity(eb.body_id);
        JPH::Vec3 jw = bi.GetAngularVelocity(eb.body_id);
        if (eb.shape) {
            JPH::Vec3 com = eb.shape->GetCenterOfMass();
            if (!com.IsNearZero()) {
                jv -= jw.Cross(rot * com);
            }
        }
        out_pose.translation = FromJoltVec3(pos);
        out_pose.rotation = FromJoltQuat(rot);
        out_vel_origin = FromJoltVec3(jv);
        out_ang_vel = FromJoltVec3(jw);
    }

    SimErrorCode ValidateExternalTimeControl(RunBatchId run_batch,
                                             const std::vector<MotionSegment>& segments,
                                             RationalTime commit_time,
                                             std::string* err_out) const {
        if (has_last_commit_ && run_batch == last_run_batch_ && commit_time < last_commit_time_) {
            if (err_out) {
                *err_out = "Non-monotonic commit_time within run_batch (" +
                           commit_time.ToString() + " < " + last_commit_time_.ToString() + ")";
            }
            return SimErrorCode::kTimeModeConflict;
        }
        for (const auto& seg : segments) {
            if (!seg.entity.IsValid()) {
                if (err_out) *err_out = "MotionSegment has invalid EntityId";
                return SimErrorCode::kInvalidArgument;
            }
            if (seg.t_end < seg.t_start) {
                if (err_out) {
                    *err_out = "MotionSegment has inverted time interval [" +
                               seg.t_start.ToString() + ", " + seg.t_end.ToString() + "]";
                }
                return SimErrorCode::kTimeModeConflict;
            }
        }
        return SimErrorCode::kOk;
    }

    struct JoltInitGuard {
        JoltInitGuard() { EnsureJoltInitialized(); }
    };

    SolverConfig config_{};
    IMaterialDatabase* material_db_ = nullptr;

    // Must be constructed BEFORE temp_allocator_ and job_system_ so JPH::RegisterDefaultAllocator()
    // is active prior to any Jolt heap allocation.
    JoltInitGuard jolt_init_guard_{};
    JPH::TempAllocatorImpl temp_allocator_;
    JPH::JobSystemThreadPool job_system_;
    BPLayerInterfaceImpl bp_layer_interface_;
    ObjectVsBroadPhaseLayerFilterImpl object_vs_bp_filter_;
    ObjectLayerPairFilterImpl object_layer_pair_filter_;
    DeterministicContactListener contact_listener_;
    std::unique_ptr<JPH::PhysicsSystem> physics_system_;

    mutable std::mutex mutex_;
    std::map<ProxyKey, ProxyRecord> proxies_;
    std::map<EntityId, EntityBodyRecord> entity_bodies_;
    std::unordered_map<uint32_t, EntityId> body_id_to_entity_;
    mutable std::set<EntityId> dirty_entities_;
    bool initial_sync_pending_ = true;
    bool static_broadphase_dirty_ = false;

    CollisionPairMatrix pair_matrix_;
    CollisionEventManager event_manager_;

    bool has_last_commit_ = false;
    RunBatchId last_run_batch_ = 0;
    RationalTime last_commit_time_{};
};

// ---------------------------------------------------------------------------
// JoltPhysicsBackend public API
// ---------------------------------------------------------------------------

JoltPhysicsBackend::JoltPhysicsBackend(const SolverConfig& config,
                                       IMaterialDatabase* material_db)
    : impl_(std::make_unique<Impl>(config, material_db)) {}

JoltPhysicsBackend::~JoltPhysicsBackend() = default;

PhysicsBackendCapabilities JoltPhysicsBackend::GetCapabilities() const {
    return DescribePhysicsBackend(BackendKind::kJoltAdapter);
}

SimErrorCode JoltPhysicsBackend::RegisterProxy(const CollisionProxy& proxy,
                                               const Transform3f& static_world_pose) {
    if (!proxy.entity.IsValid()) {
        return SimErrorCode::kInvalidArgument;
    }
    std::lock_guard<std::mutex> lock(impl_->mutex_);
    ProxyRecord rec;
    rec.proxy = proxy;
    rec.world_pose = static_world_pose;
    impl_->proxies_[proxy.Key()] = std::move(rec);
    impl_->dirty_entities_.insert(proxy.entity);
    return SimErrorCode::kOk;
}

bool JoltPhysicsBackend::UnregisterProxy(const ProxyKey& key) {
    std::lock_guard<std::mutex> lock(impl_->mutex_);
    auto it = impl_->proxies_.find(key);
    if (it == impl_->proxies_.end()) return false;
    impl_->proxies_.erase(it);
    impl_->dirty_entities_.insert(key.entity);
    return true;
}

std::vector<CollisionEvent> JoltPhysicsBackend::DestroyEntity(RunBatchId run_batch,
                                                              EntityId entity,
                                                              RationalTime commit_time) {
    std::lock_guard<std::mutex> lock(impl_->mutex_);
    bool erased_any = false;
    ProxyKey lower{entity, 0u};
    for (auto it = impl_->proxies_.lower_bound(lower);
         it != impl_->proxies_.end() && it->first.entity == entity;) {
        it = impl_->proxies_.erase(it);
        erased_any = true;
    }
    if (erased_any || impl_->entity_bodies_.count(entity) > 0) {
        impl_->dirty_entities_.insert(entity);
    }
    impl_->pair_matrix_.RemoveEntityOverrides(entity);
    return impl_->event_manager_.NotifyEntityDestroyed(run_batch, entity, commit_time);
}

void JoltPhysicsBackend::SetLayerPolicy(uint32_t layer_a,
                                        uint32_t layer_b,
                                        CollisionPolicy policy) {
    std::lock_guard<std::mutex> lock(impl_->mutex_);
    impl_->pair_matrix_.SetLayerPolicy(layer_a, layer_b, policy);
}

void JoltPhysicsBackend::SetEntityPairPolicy(EntityId a, EntityId b, CollisionPolicy policy) {
    std::lock_guard<std::mutex> lock(impl_->mutex_);
    impl_->pair_matrix_.SetEntityPairPolicy(a, b, policy);
}

void JoltPhysicsBackend::SetEntityMaxPolicy(EntityId entity, CollisionPolicy max_policy) {
    std::lock_guard<std::mutex> lock(impl_->mutex_);
    impl_->pair_matrix_.SetEntityMaxPolicy(entity, max_policy);
}

ReCheckSchedule JoltPhysicsBackend::QueryEarliestRecheck(
    const std::vector<MotionSegment>& segments) const {
    std::lock_guard<std::mutex> lock(impl_->mutex_);
    ReCheckSchedule out;
    impl_->EnsureBodiesSyncedLocked();

    std::vector<MotionSegment> sorted_segs = segments;
    std::sort(sorted_segs.begin(), sorted_segs.end(),
              [](const MotionSegment& a, const MotionSegment& b) {
                  return a.entity < b.entity;
              });

    std::vector<SegmentRuntime> runtimes;
    runtimes.reserve(sorted_segs.size());
    std::unordered_set<uint32_t> segmented_body_ids;
    for (const auto& seg : sorted_segs) {
        const EntityBodyRecord* eb = impl_->FindEntityBody(seg.entity);
        if (!eb || eb->is_static_body || !eb->shape || eb->body_id.IsInvalid()) continue;
        SegmentRuntime rt;
        rt.seg = &seg;
        rt.eff_end_rt = seg.t_end;
        rt.seg_t0 = seg.t_start.ToSecondsDouble();
        rt.seg_t1 = seg.t_end.ToSecondsDouble();
        rt.eff_start = rt.seg_t0;
        rt.eff_end = rt.seg_t1;
        rt.has_accel = seg.accel.LengthSq() > 1e-10f;
        bool has_disp = (seg.pose_end.translation - seg.pose_start.translation).LengthSq() > 1e-12f;
        rt.use_kinematic_only =
            (!seg.has_analytic_eval && !has_disp &&
             (seg.vel_start.LengthSq() > 1e-12f || rt.has_accel));
        runtimes.push_back(rt);
        segmented_body_ids.insert(eb->body_id.GetIndexAndSequenceNumber());
    }

    JPH::ShapeCastSettings cast_settings;
    cast_settings.mBackFaceModeTriangles = JPH::EBackFaceMode::CollideWithBackFaces;
    cast_settings.mBackFaceModeConvex = JPH::EBackFaceMode::CollideWithBackFaces;
    cast_settings.mReturnDeepestPoint = true;

    double earliest_toi = std::numeric_limits<double>::infinity();
    std::set<CandidatePair> candidates;

    // Pass 1: Sweep each segmented dynamic body against static world & non-segmented bodies
    // via Jolt's native BroadPhase + NarrowPhaseQuery.
    const bool has_non_seg_bodies = (impl_->entity_bodies_.size() > segmented_body_ids.size());
    if (has_non_seg_bodies) {
        IgnoreBodySetFilter non_seg_filter(segmented_body_ids);
        for (const auto& rt : runtimes) {
            const double dt = rt.eff_end - rt.eff_start;
            if (dt <= 0.0 || rt.seg->is_breakpoint) continue;
            const EntityBodyRecord* eb = impl_->FindEntityBody(rt.seg->entity);
            if (!eb || !eb->shape) continue;

            Transform3f p0 = rt.EvalPose(rt.eff_start);
            Transform3f p1 = rt.EvalPose(rt.eff_end);
            Vec3f disp = p1.translation - p0.translation;
            if (disp.LengthSq() < 1e-12f) continue;

            JPH::RMat44 start_mat = JPH::RMat44::sRotationTranslation(
                ToJoltQuat(p0.rotation), ToJoltVec3(p0.translation));
            JPH::RShapeCast shape_cast = JPH::RShapeCast::sFromWorldTransform(
                eb->shape.GetPtr(), JPH::Vec3::sReplicate(1.0f), start_mat, ToJoltVec3(disp));

            JPH::AllHitCollisionCollector<JPH::CastShapeCollector> collector;
            impl_->physics_system_->GetNarrowPhaseQuery().CastShape(
                shape_cast, cast_settings, JPH::RVec3::sZero(), collector,
                {}, {}, non_seg_filter);

            for (const auto& hit : collector.mHits) {
                auto other_eid = impl_->FindEntityByBodyId(hit.mBodyID2);
                if (!other_eid.has_value()) continue;
                const EntityBodyRecord* other_eb = impl_->FindEntityBody(*other_eid);
                if (!other_eb) continue;
                const ProxyRecord* rec_a =
                    impl_->ResolveProxy(rt.seg->entity, eb->shape.GetPtr(), hit.mSubShapeID1);
                const ProxyRecord* rec_b =
                    impl_->ResolveProxy(*other_eid, other_eb->shape.GetPtr(), hit.mSubShapeID2);
                if (!rec_a || !rec_b) continue;
                CollisionPolicy pol = impl_->pair_matrix_.ResolvePolicy(rec_a->proxy, rec_b->proxy);
                if (pol == CollisionPolicy::kIgnore) continue;
                double toi = rt.eff_start +
                             static_cast<double>(std::clamp(hit.mFraction, 0.0f, 1.0f)) * dt;
                earliest_toi = std::min(earliest_toi, toi);
                candidates.insert(CandidatePair::MakeCanonical(rec_a->proxy.Key(), rec_b->proxy.Key(), pol));
            }
        }
    }

    // Pass 2: Dynamic-vs-dynamic relative swept TOI using O(N log N) Sweep-and-Prune broadphase
    // over full-interval swept AABBs (zero O(N^2) all-pairs loop).
    if (runtimes.size() >= 2u) {
        std::vector<DynamicSweptEntry> dyn_entries;
        dyn_entries.reserve(runtimes.size());
        for (size_t i = 0; i < runtimes.size(); ++i) {
            const auto& rt = runtimes[i];
            if (rt.seg->is_breakpoint) continue;
            const EntityBodyRecord* eb = impl_->FindEntityBody(rt.seg->entity);
            if (!eb || !eb->shape) continue;
            const double dt_full = std::max(0.0, rt.eff_end - rt.eff_start);
            Transform3f p0 = rt.EvalPose(rt.eff_start);
            Transform3f p1 = rt.EvalPose(rt.eff_end);
            float margin = rt.has_accel ? 0.125f * rt.seg->accel.Length() *
                                              static_cast<float>(dt_full * dt_full)
                                        : 0.0f;
            dyn_entries.push_back(DynamicSweptEntry{
                i, eb, ComputeShapeSweptWorldAabb(eb->shape.GetPtr(), p0, p1, margin)});
        }

        const auto overlap_pairs = CollectOverlappingDynamicPairs(dyn_entries);
        for (const auto& [i, j] : overlap_pairs) {
            const auto& rta = runtimes[i];
            const auto& rtb = runtimes[j];
            const EntityBodyRecord* eba = impl_->FindEntityBody(rta.seg->entity);
            const EntityBodyRecord* ebb = impl_->FindEntityBody(rtb.seg->entity);
            if (!eba || !eba->shape || !ebb || !ebb->shape) continue;

            double t_ov0 = std::max(rta.eff_start, rtb.eff_start);
            double t_ov1 = std::min(rta.eff_end, rtb.eff_end);
            double dt_ov = t_ov1 - t_ov0;
            if (dt_ov < 0.0) continue;

            Transform3f pa0 = rta.EvalPose(t_ov0);
            Transform3f pa1 = rta.EvalPose(t_ov1);
            Transform3f pb0 = rtb.EvalPose(t_ov0);
            Transform3f pb1 = rtb.EvalPose(t_ov1);

            float margin_a = rta.has_accel ? 0.125f * rta.seg->accel.Length() *
                                                 static_cast<float>(dt_ov * dt_ov)
                                           : 0.0f;
            float margin_b = rtb.has_accel ? 0.125f * rtb.seg->accel.Length() *
                                                 static_cast<float>(dt_ov * dt_ov)
                                           : 0.0f;
            Aabb3f swept_a = ComputeShapeSweptWorldAabb(eba->shape.GetPtr(), pa0, pa1, margin_a);
            Aabb3f swept_b = ComputeShapeSweptWorldAabb(ebb->shape.GetPtr(), pb0, pb1, margin_b);
            if (!swept_a.Intersects(swept_b)) continue;

            Vec3f rel_disp = (pa1.translation - pa0.translation) -
                             (pb1.translation - pb0.translation);
            JPH::Mat44 world_a = JPH::Mat44::sRotationTranslation(
                ToJoltQuat(pa0.rotation), ToJoltVec3(pa0.translation));
            JPH::Mat44 world_b = JPH::Mat44::sRotationTranslation(
                ToJoltQuat(pb0.rotation), ToJoltVec3(pb0.translation));
            JPH::Mat44 com_b = world_b.PreTranslated(ebb->shape->GetCenterOfMass());

            JPH::ShapeCast rel_cast = JPH::ShapeCast::sFromWorldTransform(
                eba->shape.GetPtr(), JPH::Vec3::sReplicate(1.0f), world_a, ToJoltVec3(rel_disp));
            JPH::AllHitCollisionCollector<JPH::CastShapeCollector> rel_coll;
            JPH::CollisionDispatch::sCastShapeVsShapeWorldSpace(
                rel_cast, cast_settings, ebb->shape.GetPtr(), JPH::Vec3::sReplicate(1.0f),
                JPH::ShapeFilter(), com_b, JPH::SubShapeIDCreator(), JPH::SubShapeIDCreator(),
                rel_coll);

            for (const auto& rh : rel_coll.mHits) {
                const ProxyRecord* rec_a =
                    impl_->ResolveProxy(rta.seg->entity, eba->shape.GetPtr(), rh.mSubShapeID1);
                const ProxyRecord* rec_b =
                    impl_->ResolveProxy(rtb.seg->entity, ebb->shape.GetPtr(), rh.mSubShapeID2);
                if (!rec_a || !rec_b) continue;
                CollisionPolicy pol = impl_->pair_matrix_.ResolvePolicy(rec_a->proxy, rec_b->proxy);
                if (pol == CollisionPolicy::kIgnore) continue;
                double toi = t_ov0 +
                             static_cast<double>(std::clamp(rh.mFraction, 0.0f, 1.0f)) * dt_ov;
                earliest_toi = std::min(earliest_toi, toi);
                candidates.insert(
                    CandidatePair::MakeCanonical(rec_a->proxy.Key(), rec_b->proxy.Key(), pol));
            }
        }
    }

    if (std::isfinite(earliest_toi)) {
        out.has_recheck = true;
        out.earliest_conservative_toi_s = earliest_toi;
        out.earliest_recheck_time =
            RationalTime::FromMicroseconds(static_cast<int64_t>(std::llround(earliest_toi * 1e6)));
        out.candidate_pairs.assign(candidates.begin(), candidates.end());
    }
    return out;
}

SolveResult JoltPhysicsBackend::StepInterval(RunBatchId run_batch,
                                             const std::vector<MotionSegment>& segments,
                                             RationalTime commit_time,
                                             const DynamicSurfaceState& surface_state) {
    return SolveContacts(run_batch, segments, commit_time, surface_state);
}

SolveResult JoltPhysicsBackend::SolveContacts(RunBatchId run_batch,
                                              const std::vector<MotionSegment>& segments,
                                              RationalTime commit_time,
                                              const DynamicSurfaceState& surface_state) {
    std::lock_guard<std::mutex> lock(impl_->mutex_);
    SolveResult result;
    std::string err_msg;
    SimErrorCode tc =
        impl_->ValidateExternalTimeControl(run_batch, segments, commit_time, &err_msg);
    if (tc != SimErrorCode::kOk) {
        result.status = tc;
        result.error = err_msg;
        return result;
    }

    impl_->EnsureBodiesSyncedLocked();

    // Sort segments canonically by EntityId so Jolt sees identical state setup order across runs.
    std::vector<MotionSegment> sorted_segs = segments;
    std::sort(sorted_segs.begin(), sorted_segs.end(),
              [](const MotionSegment& a, const MotionSegment& b) {
                  return a.entity < b.entity;
              });

    if (sorted_segs.empty()) {
        impl_->has_last_commit_ = true;
        impl_->last_run_batch_ = run_batch;
        impl_->last_commit_time_ = commit_time;
        return result;
    }

    // Build per-entity runtime windows clamped to commit_time so slower multi-rate segments
    // do not over-advance faster entities past their individual [t_start, t_end] intervals.
    std::vector<SegmentRuntime> runtimes;
    runtimes.reserve(sorted_segs.size());
    std::set<EntityId> segmented_entities;
    std::unordered_set<uint32_t> segmented_body_ids;
    std::vector<double> breakpoints;
    breakpoints.reserve(sorted_segs.size() * 2u);

    for (const auto& seg : sorted_segs) {
        SegmentRuntime rt;
        rt.seg = &seg;
        rt.eff_end_rt = (seg.t_start <= commit_time && commit_time < seg.t_end)
                            ? commit_time
                            : seg.t_end;
        rt.seg_t0 = seg.t_start.ToSecondsDouble();
        rt.seg_t1 = seg.t_end.ToSecondsDouble();
        rt.eff_start = rt.seg_t0;
        rt.eff_end = rt.eff_end_rt.ToSecondsDouble();
        rt.has_accel = seg.accel.LengthSq() > 1e-10f;
        bool has_disp = (seg.pose_end.translation - seg.pose_start.translation).LengthSq() > 1e-12f;
        rt.use_kinematic_only =
            (!seg.has_analytic_eval && !has_disp &&
             (seg.vel_start.LengthSq() > 1e-12f || rt.has_accel));

        breakpoints.push_back(rt.eff_start);
        breakpoints.push_back(rt.eff_end);

        segmented_entities.insert(seg.entity);
        if (const EntityBodyRecord* eb = impl_->FindEntityBody(seg.entity)) {
            if (!eb->is_static_body && !eb->body_id.IsInvalid()) {
                segmented_body_ids.insert(eb->body_id.GetIndexAndSequenceNumber());
            }
        }
        runtimes.push_back(rt);
    }

    // Deduplicate and sort slice breakpoints.
    std::sort(breakpoints.begin(), breakpoints.end());
    std::vector<double> unique_bp;
    unique_bp.reserve(breakpoints.size());
    for (double t : breakpoints) {
        if (unique_bp.empty() || t - unique_bp.back() > 1e-9) {
            unique_bp.push_back(t);
        }
    }
    const double global_t_start = unique_bp.front();

    JPH::BodyInterface& bi = impl_->physics_system_->GetBodyInterfaceNoLock();

    // Place every segmented dynamic body at its starting pose initially (zero velocity until its
    // active slice begins).
    for (auto& rt : runtimes) {
        auto ebit = impl_->entity_bodies_.find(rt.seg->entity);
        if (ebit == impl_->entity_bodies_.end()) continue;
        EntityBodyRecord& eb = ebit->second;
        if (eb.is_static_body || eb.body_id.IsInvalid()) continue;

        Transform3f init_pose = rt.EvalPose(rt.eff_start);
        eb.world_pose = init_pose;
        Impl::SetBodyPoseAndVelocity(bi, eb, init_pose, Vec3f{}, Vec3f{});
    }

    // Precompute exact continuous swept TOIs:
    //   Pass 1: Jolt NarrowPhaseQuery::CastShape vs static/mesh & non-segmented bodies.
    //   Pass 2: O(N log N) SAP swept-AABB broadphase + relative Jolt CastShape for dynamic pairs.
    std::map<ProxyPairKey, double> exact_toi_map;
    std::vector<RawContactObservation> detect_only_swept_obs;
    uint32_t ccd_queries = 0;

    JPH::ShapeCastSettings cast_settings;
    cast_settings.mBackFaceModeTriangles = JPH::EBackFaceMode::CollideWithBackFaces;
    cast_settings.mBackFaceModeConvex = JPH::EBackFaceMode::CollideWithBackFaces;
    cast_settings.mReturnDeepestPoint = true;

    const bool has_non_seg_bodies = (impl_->entity_bodies_.size() > segmented_body_ids.size());
    if (has_non_seg_bodies) {
        IgnoreBodySetFilter non_seg_filter(segmented_body_ids);
        for (const auto& rt : runtimes) {
            const double eff_dt = rt.eff_end - rt.eff_start;
            if (eff_dt <= 0.0 || rt.seg->is_breakpoint) continue;
            const EntityBodyRecord* eb = impl_->FindEntityBody(rt.seg->entity);
            if (!eb || eb->is_static_body || !eb->shape || eb->body_id.IsInvalid()) continue;

            Transform3f p0 = rt.EvalPose(rt.eff_start);
            Transform3f p1 = rt.EvalPose(rt.eff_end);
            Vec3f disp = p1.translation - p0.translation;
            if (disp.LengthSq() < 1e-12f) continue;

            JPH::RMat44 start_mat = JPH::RMat44::sRotationTranslation(
                ToJoltQuat(p0.rotation), ToJoltVec3(p0.translation));
            JPH::RShapeCast shape_cast = JPH::RShapeCast::sFromWorldTransform(
                eb->shape.GetPtr(), JPH::Vec3::sReplicate(1.0f), start_mat, ToJoltVec3(disp));

            JPH::AllHitCollisionCollector<JPH::CastShapeCollector> collector;
            impl_->physics_system_->GetNarrowPhaseQuery().CastShape(
                shape_cast, cast_settings, JPH::RVec3::sZero(), collector,
                {}, {}, non_seg_filter);
            ++ccd_queries;

            Vec3f v_avg = disp / static_cast<float>(eff_dt);
            for (const auto& hit : collector.mHits) {
                auto other_eid = impl_->FindEntityByBodyId(hit.mBodyID2);
                if (!other_eid.has_value()) continue;
                const EntityBodyRecord* other_eb = impl_->FindEntityBody(*other_eid);
                if (!other_eb) continue;
                const ProxyRecord* rec_a =
                    impl_->ResolveProxy(rt.seg->entity, eb->shape.GetPtr(), hit.mSubShapeID1);
                const ProxyRecord* rec_b =
                    impl_->ResolveProxy(*other_eid, other_eb->shape.GetPtr(), hit.mSubShapeID2);
                if (!rec_a || !rec_b) continue;
                CollisionPolicy pol = impl_->pair_matrix_.ResolvePolicy(rec_a->proxy, rec_b->proxy);
                if (pol == CollisionPolicy::kIgnore) continue;

                double toi_s = rt.eff_start +
                               static_cast<double>(std::clamp(hit.mFraction, 0.0f, 1.0f)) * eff_dt;
                ProxyPairKey pk = ProxyPairKey::Make(rec_a->proxy.Key(), rec_b->proxy.Key());
                auto eit = exact_toi_map.find(pk);
                if (eit == exact_toi_map.end() || toi_s < eit->second) {
                    exact_toi_map[pk] = toi_s;
                }

                if (pol == CollisionPolicy::kDetectOnly ||
                    CollisionPairMatrix::IsTriggerPair(rec_a->proxy, rec_b->proxy)) {
                    RawContactObservation obs;
                    obs.proxy_a = rec_a->proxy.Key();
                    obs.proxy_b = rec_b->proxy.Key();
                    obs.contact_point = FromJoltVec3(hit.mContactPointOn1);
                    obs.normal_a_to_b = FromJoltVec3(hit.mPenetrationAxis).Normalized();
                    obs.relative_normal_vel = (-v_avg).Dot(obs.normal_a_to_b);
                    obs.material_a = rec_a->proxy.material;
                    obs.material_b = rec_b->proxy.material;
                    obs.toi_s = toi_s;
                    obs.ccd_exact = true;
                    obs.is_pass_through = true;
                    detect_only_swept_obs.push_back(obs);
                }
            }
        }
    }

    // Pass 2: O(N log N) SAP swept-AABB broadphase + Jolt relative CastShape for overlapping dynamic pairs.
    if (runtimes.size() >= 2u) {
        std::vector<DynamicSweptEntry> dyn_entries;
        dyn_entries.reserve(runtimes.size());
        for (size_t i = 0; i < runtimes.size(); ++i) {
            const auto& rt = runtimes[i];
            if (rt.seg->is_breakpoint) continue;
            const EntityBodyRecord* eb = impl_->FindEntityBody(rt.seg->entity);
            if (!eb || eb->is_static_body || !eb->shape || eb->body_id.IsInvalid()) continue;
            const double dt_full = std::max(0.0, rt.eff_end - rt.eff_start);
            Transform3f p0 = rt.EvalPose(rt.eff_start);
            Transform3f p1 = rt.EvalPose(rt.eff_end);
            float margin = rt.has_accel ? 0.125f * rt.seg->accel.Length() *
                                              static_cast<float>(dt_full * dt_full)
                                        : 0.0f;
            dyn_entries.push_back(DynamicSweptEntry{
                i, eb, ComputeShapeSweptWorldAabb(eb->shape.GetPtr(), p0, p1, margin)});
        }

        const auto overlap_pairs = CollectOverlappingDynamicPairs(dyn_entries);
        for (const auto& [i, j] : overlap_pairs) {
            const auto& rta = runtimes[i];
            const auto& rtb = runtimes[j];
            const EntityBodyRecord* eba = impl_->FindEntityBody(rta.seg->entity);
            const EntityBodyRecord* ebb = impl_->FindEntityBody(rtb.seg->entity);
            if (!eba || !eba->shape || !ebb || !ebb->shape) continue;

            double t_ov0 = std::max(rta.eff_start, rtb.eff_start);
            double t_ov1 = std::min(rta.eff_end, rtb.eff_end);
            double dt_ov = t_ov1 - t_ov0;
            if (dt_ov <= 0.0) continue;

            Transform3f pa0 = rta.EvalPose(t_ov0);
            Transform3f pa1 = rta.EvalPose(t_ov1);
            Transform3f pb0 = rtb.EvalPose(t_ov0);
            Transform3f pb1 = rtb.EvalPose(t_ov1);

            float margin_a = rta.has_accel ? 0.125f * rta.seg->accel.Length() *
                                                 static_cast<float>(dt_ov * dt_ov)
                                           : 0.0f;
            float margin_b = rtb.has_accel ? 0.125f * rtb.seg->accel.Length() *
                                                 static_cast<float>(dt_ov * dt_ov)
                                           : 0.0f;
            Aabb3f swept_a = ComputeShapeSweptWorldAabb(eba->shape.GetPtr(), pa0, pa1, margin_a);
            Aabb3f swept_b = ComputeShapeSweptWorldAabb(ebb->shape.GetPtr(), pb0, pb1, margin_b);
            if (!swept_a.Intersects(swept_b)) continue;

            Vec3f disp_a = pa1.translation - pa0.translation;
            Vec3f disp_b = pb1.translation - pb0.translation;
            Vec3f rel_disp = disp_a - disp_b;

            JPH::Mat44 world_a = JPH::Mat44::sRotationTranslation(
                ToJoltQuat(pa0.rotation), ToJoltVec3(pa0.translation));
            JPH::Mat44 world_b = JPH::Mat44::sRotationTranslation(
                ToJoltQuat(pb0.rotation), ToJoltVec3(pb0.translation));
            JPH::Mat44 com_b = world_b.PreTranslated(ebb->shape->GetCenterOfMass());

            JPH::ShapeCast rel_cast = JPH::ShapeCast::sFromWorldTransform(
                eba->shape.GetPtr(), JPH::Vec3::sReplicate(1.0f), world_a, ToJoltVec3(rel_disp));
            JPH::AllHitCollisionCollector<JPH::CastShapeCollector> rel_coll;
            JPH::CollisionDispatch::sCastShapeVsShapeWorldSpace(
                rel_cast, cast_settings, ebb->shape.GetPtr(), JPH::Vec3::sReplicate(1.0f),
                JPH::ShapeFilter(), com_b, JPH::SubShapeIDCreator(), JPH::SubShapeIDCreator(),
                rel_coll);
            ++ccd_queries;

            Vec3f va_avg = disp_a / static_cast<float>(dt_ov);
            Vec3f vb_avg = disp_b / static_cast<float>(dt_ov);
            for (const auto& rh : rel_coll.mHits) {
                const ProxyRecord* rec_a =
                    impl_->ResolveProxy(rta.seg->entity, eba->shape.GetPtr(), rh.mSubShapeID1);
                const ProxyRecord* rec_b =
                    impl_->ResolveProxy(rtb.seg->entity, ebb->shape.GetPtr(), rh.mSubShapeID2);
                if (!rec_a || !rec_b) continue;
                CollisionPolicy pol = impl_->pair_matrix_.ResolvePolicy(rec_a->proxy, rec_b->proxy);
                if (pol == CollisionPolicy::kIgnore) continue;

                const float f = std::clamp(rh.mFraction, 0.0f, 1.0f);
                double toi_s = t_ov0 + static_cast<double>(f) * dt_ov;
                ProxyPairKey pk = ProxyPairKey::Make(rec_a->proxy.Key(), rec_b->proxy.Key());
                auto eit = exact_toi_map.find(pk);
                if (eit == exact_toi_map.end() || toi_s < eit->second) {
                    exact_toi_map[pk] = toi_s;
                }

                if (pol == CollisionPolicy::kDetectOnly ||
                    CollisionPairMatrix::IsTriggerPair(rec_a->proxy, rec_b->proxy)) {
                    RawContactObservation obs;
                    obs.proxy_a = rec_a->proxy.Key();
                    obs.proxy_b = rec_b->proxy.Key();
                    // Relative shape cast holds B at pb0 while sweeping A by (disp_a - disp_b);
                    // shift contact point by +disp_b * f to transform into world space at toi_s.
                    obs.contact_point = FromJoltVec3(rh.mContactPointOn1) + disp_b * f;
                    obs.normal_a_to_b = FromJoltVec3(rh.mPenetrationAxis).Normalized();
                    obs.relative_normal_vel = (vb_avg - va_avg).Dot(obs.normal_a_to_b);
                    obs.material_a = rec_a->proxy.material;
                    obs.material_b = rec_b->proxy.material;
                    obs.toi_s = toi_s;
                    obs.ccd_exact = true;
                    obs.is_pass_through = true;
                    detect_only_swept_obs.push_back(obs);
                }
            }
        }
    }

    // Step Jolt PhysicsSystem deterministically slice-by-slice across unique multi-rate breakpoints
    // (0 worker threads, CROSS_PLATFORM_DETERMINISTIC).
    impl_->contact_listener_.BeginStep(global_t_start, surface_state, exact_toi_map, segmented_entities);
    uint32_t total_substeps = 0;

    if (unique_bp.size() >= 2u) {
        const double total_span = unique_bp.back() - unique_bp.front();
        const int max_total_steps = 64;
        for (size_t si = 0; si + 1u < unique_bp.size(); ++si) {
            const double slice_t0 = unique_bp[si];
            const double slice_t1 = unique_bp[si + 1u];
            const double slice_dt = slice_t1 - slice_t0;
            if (slice_dt <= 1e-12) continue;

            std::set<EntityId> active_slice_entities;
            for (auto& rt : runtimes) {
                auto ebit = impl_->entity_bodies_.find(rt.seg->entity);
                if (ebit == impl_->entity_bodies_.end()) continue;
                EntityBodyRecord& eb = ebit->second;
                if (eb.is_static_body || eb.body_id.IsInvalid()) continue;

                bool active_now = !rt.seg->is_breakpoint &&
                                  (rt.eff_start <= slice_t0 + 1e-9) &&
                                  (rt.eff_end >= slice_t1 - 1e-9);
                if (active_now) {
                    active_slice_entities.insert(rt.seg->entity);
                    if (!rt.activated) {
                        Transform3f p_start = rt.EvalPose(slice_t0);
                        Vec3f v_start = rt.EvalVel(slice_t0);
                        Vec3f w_start = rt.EvalAngularVel();
                        Impl::SetBodyPoseAndVelocity(bi, eb, p_start, v_start, w_start);
                        rt.activated = true;
                    }
                } else {
                    bi.SetLinearAndAngularVelocity(eb.body_id, JPH::Vec3::sZero(), JPH::Vec3::sZero());
                }
            }

            if (active_slice_entities.empty()) continue;

            int proportional_cap = std::max(
                1, static_cast<int>(std::ceil(max_total_steps * (slice_dt / std::max(1e-9, total_span)))));
            int desired_steps = static_cast<int>(std::ceil(slice_dt * 120.0));
            int slice_steps = std::clamp(desired_steps, 1, proportional_cap);
            const double sub_dt_d = slice_dt / static_cast<double>(slice_steps);
            const float sub_dt_f = static_cast<float>(sub_dt_d);

            for (int s = 0; s < slice_steps; ++s) {
                const double sub_t0 = slice_t0 + static_cast<double>(s) * sub_dt_d;
                const double sub_t1 = sub_t0 + sub_dt_d;
                impl_->contact_listener_.SetSubstepSlice(sub_t0, &active_slice_entities);

                // For active accelerating / analytic segments that have not collided yet,
                // apply exact substep average velocity so Jolt integrates curved/accelerating
                // motion accurately and has accurate impact velocity at TOI.
                const auto& collided_so_far = impl_->contact_listener_.CollidingEntities();
                for (const auto& rt : runtimes) {
                    if (active_slice_entities.count(rt.seg->entity) == 0) continue;
                    if (!rt.has_accel && !rt.seg->has_analytic_eval) continue;
                    if (collided_so_far.count(rt.seg->entity) > 0) continue;

                    const EntityBodyRecord* eb = impl_->FindEntityBody(rt.seg->entity);
                    if (!eb || eb->is_static_body || eb->body_id.IsInvalid()) continue;

                    Transform3f ps0 = rt.EvalPose(sub_t0);
                    Transform3f ps1 = rt.EvalPose(sub_t1);
                    Vec3f v_sub = (ps1.translation - ps0.translation) / sub_dt_f;
                    Impl::SetBodyLinearVelocityFromOrigin(bi, *eb, v_sub);
                }

                impl_->physics_system_->Update(
                    sub_dt_f, 1, &impl_->temp_allocator_, &impl_->job_system_);
                ++total_substeps;
            }

            // Capture final Jolt states for entities whose effective interval ended at slice_t1,
            // and freeze them so subsequent slices never advance them further.
            for (auto& rt : runtimes) {
                if (rt.captured || active_slice_entities.count(rt.seg->entity) == 0) continue;
                if (rt.eff_end <= slice_t1 + 1e-9) {
                    const EntityBodyRecord* eb = impl_->FindEntityBody(rt.seg->entity);
                    if (eb && !eb->is_static_body && !eb->body_id.IsInvalid()) {
                        Impl::ReadBodyPoseAndVelocity(
                            bi, *eb, rt.captured_pose, rt.captured_vel, rt.captured_ang_vel);
                        bi.SetLinearAndAngularVelocity(
                            eb->body_id, JPH::Vec3::sZero(), JPH::Vec3::sZero());
                    }
                    rt.captured = true;
                }
            }
        }
    }
    if (total_substeps == 0) {
        total_substeps = 1;
    }

    // Combine deduplicated listener observations with any swept DetectOnly observations.
    std::vector<RawContactObservation> all_obs = impl_->contact_listener_.DeduplicatedObservations();
    std::map<ProxyPairKey, size_t> recorded_pair_index;
    for (size_t i = 0; i < all_obs.size(); ++i) {
        recorded_pair_index[ProxyPairKey::Make(all_obs[i].proxy_a, all_obs[i].proxy_b)] = i;
    }
    for (const auto& d_obs : detect_only_swept_obs) {
        ProxyPairKey pk = ProxyPairKey::Make(d_obs.proxy_a, d_obs.proxy_b);
        auto rit = recorded_pair_index.find(pk);
        if (rit == recorded_pair_index.end()) {
            recorded_pair_index[pk] = all_obs.size();
            all_obs.push_back(d_obs);
        } else {
            RawContactObservation& existing = all_obs[rit->second];
            if (!existing.impulse_ns.has_value() && d_obs.ccd_exact) {
                existing.contact_point = d_obs.contact_point;
                existing.toi_s = std::min(existing.toi_s, d_obs.toi_s);
                existing.ccd_exact = true;
            }
        }
    }

    // Deterministically sort raw observations by canonical (ProxyPairKey, toi_s).
    std::sort(all_obs.begin(), all_obs.end(),
              [](const RawContactObservation& lhs, const RawContactObservation& rhs) {
                  ProxyPairKey lk = ProxyPairKey::Make(lhs.proxy_a, lhs.proxy_b);
                  ProxyPairKey rk = ProxyPairKey::Make(rhs.proxy_a, rhs.proxy_b);
                  if (lk != rk) return lk < rk;
                  return lhs.toi_s < rhs.toi_s;
              });

    result.events = impl_->event_manager_.ProcessStepContacts(run_batch, commit_time, all_obs);
    result.total_substeps = total_substeps;
    result.total_ccd_queries = ccd_queries;
    result.total_narrowphase_checks = static_cast<uint32_t>(all_obs.size());

    // Build candidate ProposedEntityState list (strictly sorted by EntityId for single-owner commit).
    const auto& colliding_entities = impl_->contact_listener_.CollidingEntities();
    result.proposed_states.reserve(runtimes.size());
    for (const auto& rt : runtimes) {
        const MotionSegment& seg = *rt.seg;
        ProposedEntityState ps;
        ps.entity = seg.entity;
        ps.time = rt.eff_end_rt;

        auto ebit = impl_->entity_bodies_.find(seg.entity);
        EntityBodyRecord* eb = (ebit != impl_->entity_bodies_.end() &&
                                !ebit->second.is_static_body &&
                                !ebit->second.body_id.IsInvalid())
                                   ? &ebit->second
                                   : nullptr;

        const bool had_collision = (colliding_entities.count(seg.entity) > 0);
        const Vec3f expected_vel_end = rt.EvalVel(rt.eff_end);

        if (eb) {
            if (!had_collision &&
                (seg.is_breakpoint || rt.has_accel || seg.has_analytic_eval || rt.use_kinematic_only ||
                 (rt.eff_end <= rt.eff_start + 1e-12))) {
                // Collision-free accelerating / analytic / breakpoint / zero-dt body:
                // commit exact segment endpoint pose & velocity and sync Jolt body pose.
                ps.pose = rt.EvalPose(rt.eff_end);
                ps.velocity = expected_vel_end;
                ps.angular_velocity = rt.EvalAngularVel();
                ps.has_velocity_discontinuity = false;
                Impl::SetBodyPoseAndVelocity(bi, *eb, ps.pose, ps.velocity, ps.angular_velocity);
            } else if (rt.captured) {
                ps.pose = rt.captured_pose;
                ps.velocity = rt.captured_vel;
                ps.angular_velocity = rt.captured_ang_vel;
                ps.has_velocity_discontinuity =
                    had_collision || ((ps.velocity - expected_vel_end).Length() > 1e-3f);
                // Keep Jolt body at its captured final pose/velocity for subsequent queries.
                Impl::SetBodyPoseAndVelocity(bi, *eb, ps.pose, ps.velocity, ps.angular_velocity);
            } else {
                Impl::ReadBodyPoseAndVelocity(bi, *eb, ps.pose, ps.velocity, ps.angular_velocity);
                ps.has_velocity_discontinuity =
                    had_collision || ((ps.velocity - expected_vel_end).Length() > 1e-3f);
            }

            eb->world_pose = ps.pose;
            ProxyKey lower{seg.entity, 0u};
            for (auto pit = impl_->proxies_.lower_bound(lower);
                 pit != impl_->proxies_.end() && pit->first.entity == seg.entity;
                 ++pit) {
                pit->second.world_pose = ps.pose;
            }
        } else {
            ps.pose = rt.EvalPose(rt.eff_end);
            ps.velocity = expected_vel_end;
            ps.angular_velocity = rt.EvalAngularVel();
            ps.has_velocity_discontinuity = false;
        }

        ps.post_impact_segment = seg;
        ps.post_impact_segment.t_end = rt.eff_end_rt;
        ps.post_impact_segment.pose_end = ps.pose;
        ps.post_impact_segment.vel_end = ps.velocity;
        ps.post_impact_segment.angular_vel = ps.angular_velocity;
        ps.post_impact_segment.is_breakpoint = seg.is_breakpoint;
        ps.post_impact_segment.has_velocity_discontinuity = ps.has_velocity_discontinuity;
        result.proposed_states.push_back(std::move(ps));
    }

    impl_->has_last_commit_ = true;
    impl_->last_run_batch_ = run_batch;
    impl_->last_commit_time_ = commit_time;
    result.status = SimErrorCode::kOk;
    return result;
}

void JoltPhysicsBackend::Reset() {
    std::lock_guard<std::mutex> lock(impl_->mutex_);
    impl_->DestroyAllJoltBodies();
    impl_->proxies_.clear();
    impl_->pair_matrix_.ResetDefaults();
    impl_->event_manager_.Clear();
    impl_->InitPhysicsSystem();
    impl_->has_last_commit_ = false;
    impl_->last_run_batch_ = 0;
    impl_->last_commit_time_ = RationalTime{};
}

DeterminismCheckReport JoltPhysicsBackend::VerifyDeterminism(
    RunBatchId run_batch,
    const std::vector<CollisionProxy>& proxies,
    const std::vector<Transform3f>& static_poses,
    const std::vector<MotionSegment>& segments,
    RationalTime commit_time,
    const DeterminismBenchmarkConfig& bench_cfg,
    const DynamicSurfaceState& surface_state) const {
    DeterminismCheckReport report;
    uint32_t runs = std::max<uint32_t>(2u, bench_cfg.num_runs);
    if (!static_poses.empty() && static_poses.size() != proxies.size()) {
        report.status = SimErrorCode::kInvalidArgument;
        report.diagnostic = "static_poses size must be empty or match proxies size";
        return report;
    }

    SolverConfig cfg_copy{};
    IMaterialDatabase* mat_db = nullptr;
    {
        std::lock_guard<std::mutex> lock(impl_->mutex_);
        cfg_copy = impl_->config_;
        mat_db = impl_->material_db_;
    }

    std::vector<SolveResult> results;
    results.reserve(runs);

    for (uint32_t r = 0; r < runs; ++r) {
        JoltPhysicsBackend trial(cfg_copy, mat_db);

        std::vector<size_t> proxy_order(proxies.size());
        for (size_t i = 0; i < proxies.size(); ++i) proxy_order[i] = i;
        if (bench_cfg.shuffle_proxy_insertion_order && proxies.size() > 1) {
            if (r % 2 == 1) {
                std::reverse(proxy_order.begin(), proxy_order.end());
            } else if (r > 0) {
                std::rotate(proxy_order.begin(),
                            proxy_order.begin() +
                                static_cast<std::ptrdiff_t>(r % proxy_order.size()),
                            proxy_order.end());
            }
        }

        for (size_t idx : proxy_order) {
            Transform3f sp = static_poses.empty() ? Transform3f::Identity() : static_poses[idx];
            SimErrorCode reg_err = trial.RegisterProxy(proxies[idx], sp);
            if (reg_err != SimErrorCode::kOk) {
                report.status = reg_err;
                report.diagnostic = "Proxy registration failed during Jolt determinism benchmark";
                return report;
            }
        }

        std::vector<MotionSegment> trial_segments = segments;
        if (bench_cfg.shuffle_segment_order && trial_segments.size() > 1) {
            if (r % 2 == 1) {
                std::reverse(trial_segments.begin(), trial_segments.end());
            } else if (r > 0) {
                std::rotate(trial_segments.begin(),
                            trial_segments.begin() +
                                static_cast<std::ptrdiff_t>(r % trial_segments.size()),
                            trial_segments.end());
            }
        }

        SolveResult res = trial.StepInterval(run_batch, trial_segments, commit_time, surface_state);
        if (res.status != SimErrorCode::kOk) {
            report.status = res.status;
            report.diagnostic =
                "Jolt StepInterval failed on run " + std::to_string(r) + ": " + res.error;
            return report;
        }
        report.run_digests.push_back(ComputeSolveResultDigest(res));
        results.push_back(std::move(res));
    }

    const SolveResult& ref = results[0];
    report.runs_compared = runs;
    report.reference_digest = report.run_digests[0];
    report.event_count = ref.events.size();
    report.proposed_state_count = ref.proposed_states.size();

    bool all_match = true;
    for (uint32_t r = 1; r < runs; ++r) {
        const SolveResult& cur = results[r];
        if (report.run_digests[r] != report.reference_digest) {
            all_match = false;
        }
        if (cur.proposed_states.size() != ref.proposed_states.size() ||
            cur.events.size() != ref.events.size()) {
            all_match = false;
            continue;
        }
        for (size_t i = 0; i < ref.proposed_states.size(); ++i) {
            Vec3f dp =
                cur.proposed_states[i].pose.translation - ref.proposed_states[i].pose.translation;
            Vec3f dv = cur.proposed_states[i].velocity - ref.proposed_states[i].velocity;
            report.max_position_diff_m = std::max<double>(report.max_position_diff_m, dp.Length());
            report.max_velocity_diff_mps =
                std::max<double>(report.max_velocity_diff_mps, dv.Length());
        }
        for (size_t i = 0; i < ref.events.size(); ++i) {
            double dt_toi = std::abs(cur.events[i].toi_s - ref.events[i].toi_s);
            report.max_toi_diff_s = std::max(report.max_toi_diff_s, dt_toi);
        }
    }

    report.deterministic = all_match;
    report.status = SimErrorCode::kOk;
    report.diagnostic = all_match
                            ? "Bit-identical Jolt deterministic replay verified across all runs"
                            : "Jolt determinism mismatch detected across benchmark runs";
    return report;
}

RayHit JoltPhysicsBackend::TraceRay(const RayQuery& query) const {
    auto hits = TraceRayMultiHit(query, 1u);
    if (hits.empty()) {
        return RayHit{};
    }
    return hits.front();
}

std::vector<RayHit> JoltPhysicsBackend::TraceRayMultiHit(const RayQuery& query,
                                                         uint32_t max_hits) const {
    std::vector<RayHit> out;
    if (max_hits == 0) return out;

    Vec3f dir = query.direction.Normalized();
    if (dir.LengthSq() < 1e-12f || query.t_max <= query.t_min) {
        return out;
    }

    std::lock_guard<std::mutex> lock(impl_->mutex_);
    impl_->EnsureBodiesSyncedLocked();

    float ray_len = query.t_max - query.t_min;
    Vec3f start_pt = query.origin + dir * query.t_min;
    JPH::RRayCast ray(ToJoltVec3(start_pt), ToJoltVec3(dir * ray_len));

    JPH::RayCastSettings settings;
    settings.mBackFaceModeTriangles = JPH::EBackFaceMode::CollideWithBackFaces;
    settings.mBackFaceModeConvex = JPH::EBackFaceMode::IgnoreBackFaces;
    settings.mTreatConvexAsSolid = true;

    JPH::AllHitCollisionCollector<JPH::CastRayCollector> collector;
    impl_->physics_system_->GetNarrowPhaseQuery().CastRay(ray, settings, collector);
    if (!collector.HadHit()) return out;

    struct RawHit {
        float fraction = 0.0f;
        ProxyKey key{};
        JPH::RayCastResult raw{};
    };
    std::vector<RawHit> raw_hits;
    raw_hits.reserve(collector.mHits.size());

    for (const auto& h : collector.mHits) {
        if (!std::isfinite(h.mFraction)) continue;
        auto eid_opt = impl_->FindEntityByBodyId(h.mBodyID);
        if (!eid_opt.has_value()) continue;
        const EntityBodyRecord* eb = impl_->FindEntityBody(*eid_opt);
        if (!eb) continue;
        const ProxyRecord* rec = impl_->ResolveProxy(*eid_opt, eb->shape.GetPtr(), h.mSubShapeID2);
        if (!rec) continue;
        if ((rec->proxy.collision_layer & query.instance_mask) == 0u) continue;
        raw_hits.push_back({h.mFraction, rec->proxy.Key(), h});
    }

    // Strict weak ordering: exact fraction comparison, tie-breaking by canonical ProxyKey and SubShapeID.
    std::sort(raw_hits.begin(), raw_hits.end(), [](const RawHit& a, const RawHit& b) {
        if (a.fraction != b.fraction) {
            return a.fraction < b.fraction;
        }
        if (a.key != b.key) {
            return a.key < b.key;
        }
        return a.raw.mSubShapeID2.GetValue() < b.raw.mSubShapeID2.GetValue();
    });

    const auto& lock_iface = impl_->physics_system_->GetBodyLockInterface();
    for (const auto& rh : raw_hits) {
        if (out.size() >= max_hits) break;
        const ProxyRecord* rec = nullptr;
        auto pit = impl_->proxies_.find(rh.key);
        if (pit != impl_->proxies_.end()) {
            rec = &pit->second;
        }
        if (!rec) continue;

        JPH::BodyLockRead body_lock(lock_iface, rh.raw.mBodyID);
        if (!body_lock.Succeeded()) continue;
        const JPH::Body& body = body_lock.GetBody();

        JPH::RVec3 hit_pos = ray.GetPointOnRay(rh.raw.mFraction);
        JPH::Vec3 normal = body.GetWorldSpaceSurfaceNormal(rh.raw.mSubShapeID2, hit_pos);

        RayHit hit;
        hit.hit = true;
        hit.entity = rec->proxy.entity;
        hit.part_id = rec->proxy.part_id;
        hit.material = rec->proxy.material;
        hit.distance = query.t_min + rh.raw.mFraction * ray_len;
        hit.position = FromJoltVec3(hit_pos);
        hit.normal = FromJoltVec3(normal).Normalized();

        // Guard JPH::MeshShape downcast via GetLeafShape + GetSubType() == Mesh so empty
        // kStaticMesh proxies backed by a fallback BoxShape never trigger type-confusion UB.
        const JPH::Shape* body_shape = body.GetShape();
        if (body_shape) {
            JPH::SubShapeID leaf_rem;
            const JPH::Shape* leaf = body_shape->GetLeafShape(rh.raw.mSubShapeID2, leaf_rem);
            if (leaf && leaf->GetSubType() == JPH::EShapeSubType::Mesh) {
                const auto* mesh_shape = static_cast<const JPH::MeshShape*>(leaf);
                hit.primitive_id = mesh_shape->GetTriangleUserData(leaf_rem);
            }
        }
        out.push_back(hit);
    }

    return out;
}

void JoltPhysicsBackend::FlushPendingChanges() {
    std::lock_guard<std::mutex> lock(impl_->mutex_);
    impl_->EnsureBodiesSyncedLocked();
}

size_t JoltPhysicsBackend::RegisteredProxyCount() const {
    std::lock_guard<std::mutex> lock(impl_->mutex_);
    return impl_->proxies_.size();
}

}  // namespace gs
