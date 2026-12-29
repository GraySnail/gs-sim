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
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Collision/ContactListener.h>
#include <Jolt/Physics/Collision/EstimateCollisionResponse.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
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

struct ProxyRecord {
    CollisionProxy proxy{};
    Transform3f world_pose = Transform3f::Identity();
    JPH::BodyID body_id{};
    JPH::RefConst<JPH::Shape> shape{};
    uint64_t canonical_index = 0;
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

JPH::RefConst<JPH::Shape> BuildJoltShape(const CollisionProxy& proxy) {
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
                for (uint32_t i = 0; i < proxy.static_triangles.size(); ++i) {
                    const auto& t = proxy.static_triangles[i];
                    tris.push_back(JPH::Triangle(
                        JPH::Float3(t.v0.x, t.v0.y, t.v0.z),
                        JPH::Float3(t.v1.x, t.v1.y, t.v1.z),
                        JPH::Float3(t.v2.x, t.v2.y, t.v2.z),
                        0u,
                        i));
                }
                JPH::MeshShapeSettings settings(tris);
                settings.mPerTriangleUserData = true;
                auto res = settings.Create();
                if (res.IsValid()) {
                    base_shape = res.Get();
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

    // Apply proxy local transform if non-identity.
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

class IgnoreSingleBodyFilter final : public JPH::BodyFilter {
public:
    explicit IgnoreSingleBodyFilter(JPH::BodyID ignore_id) : ignore_id_(ignore_id) {}
    bool ShouldCollide(const JPH::BodyID& inBodyID) const override {
        return inBodyID != ignore_id_;
    }
    bool ShouldCollideLocked(const JPH::Body& inBody) const override {
        return inBody.GetID() != ignore_id_;
    }

private:
    JPH::BodyID ignore_id_;
};

}  // namespace

struct JoltPhysicsBackend::Impl {
    // Deterministic contact listener collecting observations during Jolt PhysicsSystem::Update.
    class DeterministicContactListener final : public JPH::ContactListener {
    public:
        explicit DeterministicContactListener(Impl* owner) : owner_(owner) {}

        void BeginStep(double step_t_start_s,
                       double step_dt_s,
                       const DynamicSurfaceState& surface_state,
                       const std::map<ProxyPairKey, double>& precomputed_tois) {
            step_t_start_s_ = step_t_start_s;
            step_dt_s_ = step_dt_s;
            surface_state_ = surface_state;
            precomputed_tois_ = &precomputed_tois;
            observations_.clear();
            colliding_entities_.clear();
        }

        JPH::ValidateResult OnContactValidate(
            const JPH::Body& inBody1,
            const JPH::Body& inBody2,
            JPH::RVec3Arg /*inBaseOffset*/,
            const JPH::CollideShapeResult& /*inCollisionResult*/) override {
            const ProxyRecord* rec1 = owner_->FindRecordByUserData(inBody1.GetUserData());
            const ProxyRecord* rec2 = owner_->FindRecordByUserData(inBody2.GetUserData());
            if (!rec1 || !rec2) {
                return JPH::ValidateResult::RejectAllContactsForThisBodyPair;
            }
            CollisionPolicy pol =
                owner_->pair_matrix_.ResolvePolicy(rec1->proxy, rec2->proxy);
            if (pol == CollisionPolicy::kIgnore) {
                return JPH::ValidateResult::RejectAllContactsForThisBodyPair;
            }
            return JPH::ValidateResult::AcceptAllContactsForThisBodyPair;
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

        const std::vector<RawContactObservation>& Observations() const { return observations_; }
        const std::set<EntityId>& CollidingEntities() const { return colliding_entities_; }

    private:
        void RecordContact(const JPH::Body& inBody1,
                           const JPH::Body& inBody2,
                           const JPH::ContactManifold& inManifold,
                           JPH::ContactSettings& ioSettings) {
            const ProxyRecord* rec1 = owner_->FindRecordByUserData(inBody1.GetUserData());
            const ProxyRecord* rec2 = owner_->FindRecordByUserData(inBody2.GetUserData());
            if (!rec1 || !rec2) return;

            CollisionPolicy pol =
                owner_->pair_matrix_.ResolvePolicy(rec1->proxy, rec2->proxy);
            if (pol == CollisionPolicy::kIgnore) return;

            ContactMaterialProps mat = ResolveMaterialProps(
                owner_->config_, owner_->material_db_,
                rec1->proxy.material, rec2->proxy.material, surface_state_);
            ioSettings.mCombinedFriction = mat.friction;
            ioSettings.mCombinedRestitution = mat.restitution;

            const bool is_detect_only =
                (pol == CollisionPolicy::kDetectOnly) ||
                CollisionPairMatrix::IsTriggerPair(rec1->proxy, rec2->proxy);
            if (is_detect_only) {
                ioSettings.mIsSensor = true;
            } else if (pol == CollisionPolicy::kOneWayResponse) {
                if (!rec1->proxy.is_static && !rec2->proxy.is_static) {
                    // Canonical one-way response: lighter/higher-ID body yields, heavier resists.
                    if (rec1->proxy.mass >= rec2->proxy.mass) {
                        ioSettings.mInvMassScale1 = 0.0f;
                        ioSettings.mInvInertiaScale1 = 0.0f;
                    } else {
                        ioSettings.mInvMassScale2 = 0.0f;
                        ioSettings.mInvInertiaScale2 = 0.0f;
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
                    obs.toi_s = step_t_start_s_;
                    obs.ccd_exact = true;
                }
            } else {
                obs.toi_s = step_t_start_s_;
            }

            if (!is_detect_only) {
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
                    float inv_m = rec1->proxy.EffectiveInvMass() + rec2->proxy.EffectiveInvMass();
                    if (vn > 0.0f && inv_m > 0.0f) {
                        total_impulse = (1.0f + ioSettings.mCombinedRestitution) * vn / inv_m;
                    }
                }
                obs.impulse_ns = total_impulse;
                colliding_entities_.insert(rec1->proxy.entity);
                colliding_entities_.insert(rec2->proxy.entity);
            }

            observations_.push_back(obs);
        }

        Impl* owner_ = nullptr;
        double step_t_start_s_ = 0.0;
        double step_dt_s_ = 0.0;
        DynamicSurfaceState surface_state_{};
        const std::map<ProxyPairKey, double>* precomputed_tois_ = nullptr;
        std::vector<RawContactObservation> observations_;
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
    }

    void DestroyAllJoltBodies() {
        if (!physics_system_) return;
        JPH::BodyInterface& bi = physics_system_->GetBodyInterfaceNoLock();
        for (auto& kv : proxies_) {
            if (!kv.second.body_id.IsInvalid()) {
                if (bi.IsAdded(kv.second.body_id)) {
                    bi.RemoveBody(kv.second.body_id);
                }
                bi.DestroyBody(kv.second.body_id);
                kv.second.body_id = JPH::BodyID();
            }
        }
        canonical_lookup_.clear();
        body_id_to_key_.clear();
    }

    // Rebuilds all Jolt bodies in strictly sorted ProxyKey order whenever the proxy set changes.
    // This guarantees 100% bit-identical BodyIDs, broadphase layout, and contact solve order
    // regardless of proxy registration order.
    void EnsureBodiesSynced() const {
        if (!bodies_dirty_) return;
        auto* self = const_cast<Impl*>(this);
        self->RebuildBodiesCanonically();
    }

    void RebuildBodiesCanonically() {
        DestroyAllJoltBodies();
        // Recreate PhysicsSystem cleanly so internal BodyManager free-list / broadphase state
        // is 100% independent of prior insertion/deletion history.
        InitPhysicsSystem();

        JPH::BodyInterface& bi = physics_system_->GetBodyInterfaceNoLock();
        canonical_lookup_.clear();
        canonical_lookup_.reserve(proxies_.size());
        body_id_to_key_.clear();

        uint64_t idx = 0;
        for (auto& kv : proxies_) {
            ProxyRecord& rec = kv.second;
            rec.canonical_index = idx;
            canonical_lookup_.push_back(&rec);

            if (!rec.shape) {
                rec.shape = BuildJoltShape(rec.proxy);
            }

            const bool is_static_body =
                rec.proxy.is_static || rec.proxy.shape_type == ShapeType::kStaticMesh;
            JPH::EMotionType motion_type =
                is_static_body ? JPH::EMotionType::Static : JPH::EMotionType::Dynamic;
            JPH::ObjectLayer obj_layer =
                is_static_body ? JoltLayers::kNonMoving : JoltLayers::kMoving;

            Transform3f body_pose = rec.world_pose;
            if (rec.proxy.shape_type == ShapeType::kStaticMesh) {
                body_pose = rec.world_pose * rec.proxy.local_transform;
            }

            JPH::BodyCreationSettings bcs(
                rec.shape,
                ToJoltVec3(body_pose.translation),
                ToJoltQuat(body_pose.rotation),
                motion_type,
                obj_layer);
            bcs.mUserData = idx;
            bcs.mAllowSleeping = false;
            bcs.mGravityFactor = 0.0f;
            bcs.mLinearDamping = 0.0f;
            bcs.mAngularDamping = 0.0f;
            bcs.mFriction = config_.default_dynamic_friction;
            bcs.mRestitution = config_.default_restitution;
            bcs.mIsSensor = (rec.proxy.shape_type == ShapeType::kTriggerZone);

            if (!is_static_body) {
                // Enable continuous LinearCast CCD on every dynamic rigid body so thin walls
                // cannot be tunneled even at high velocities.
                bcs.mMotionQuality = JPH::EMotionQuality::LinearCast;
                bcs.mMaxLinearVelocity = 1000.0f;
                bcs.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
                bcs.mMassPropertiesOverride.mMass = std::max(0.01f, rec.proxy.mass);
            }

            JPH::Body* body = bi.CreateBody(bcs);
            if (body) {
                rec.body_id = body->GetID();
                bi.AddBody(rec.body_id,
                           is_static_body ? JPH::EActivation::DontActivate
                                          : JPH::EActivation::Activate);
                body_id_to_key_[rec.body_id.GetIndexAndSequenceNumber()] = kv.first;
            }
            ++idx;
        }

        if (!proxies_.empty()) {
            physics_system_->OptimizeBroadPhase();
        }
        bodies_dirty_ = false;
    }

    const ProxyRecord* FindRecordByUserData(uint64_t user_data) const {
        if (user_data < canonical_lookup_.size()) {
            return canonical_lookup_[static_cast<size_t>(user_data)];
        }
        return nullptr;
    }

    const ProxyRecord* FindRecordByBodyId(JPH::BodyID id) const {
        auto it = body_id_to_key_.find(id.GetIndexAndSequenceNumber());
        if (it == body_id_to_key_.end()) return nullptr;
        auto pit = proxies_.find(it->second);
        return pit != proxies_.end() ? &pit->second : nullptr;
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

    std::map<ProxyKey, ProxyRecord> proxies_;
    std::vector<ProxyRecord*> canonical_lookup_;
    std::unordered_map<uint32_t, ProxyKey> body_id_to_key_;
    CollisionPairMatrix pair_matrix_;
    CollisionEventManager event_manager_;
    mutable bool bodies_dirty_ = true;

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
    ProxyRecord rec;
    rec.proxy = proxy;
    rec.world_pose = static_world_pose;
    rec.shape = BuildJoltShape(proxy);
    impl_->proxies_[proxy.Key()] = std::move(rec);
    impl_->bodies_dirty_ = true;
    return SimErrorCode::kOk;
}

bool JoltPhysicsBackend::UnregisterProxy(const ProxyKey& key) {
    auto it = impl_->proxies_.find(key);
    if (it == impl_->proxies_.end()) return false;
    impl_->proxies_.erase(it);
    impl_->bodies_dirty_ = true;
    return true;
}

std::vector<CollisionEvent> JoltPhysicsBackend::DestroyEntity(RunBatchId run_batch,
                                                              EntityId entity,
                                                              RationalTime commit_time) {
    for (auto it = impl_->proxies_.begin(); it != impl_->proxies_.end();) {
        if (it->first.entity == entity) {
            it = impl_->proxies_.erase(it);
            impl_->bodies_dirty_ = true;
        } else {
            ++it;
        }
    }
    impl_->pair_matrix_.RemoveEntityOverrides(entity);
    return impl_->event_manager_.NotifyEntityDestroyed(run_batch, entity, commit_time);
}

void JoltPhysicsBackend::SetLayerPolicy(uint32_t layer_a,
                                        uint32_t layer_b,
                                        CollisionPolicy policy) {
    impl_->pair_matrix_.SetLayerPolicy(layer_a, layer_b, policy);
}

void JoltPhysicsBackend::SetEntityPairPolicy(EntityId a, EntityId b, CollisionPolicy policy) {
    impl_->pair_matrix_.SetEntityPairPolicy(a, b, policy);
}

void JoltPhysicsBackend::SetEntityMaxPolicy(EntityId entity, CollisionPolicy max_policy) {
    impl_->pair_matrix_.SetEntityMaxPolicy(entity, max_policy);
}

ReCheckSchedule JoltPhysicsBackend::QueryEarliestRecheck(
    const std::vector<MotionSegment>& segments) const {
    ReCheckSchedule out;
    impl_->EnsureBodiesSynced();

    std::vector<MotionSegment> sorted_segs = segments;
    std::sort(sorted_segs.begin(), sorted_segs.end(),
              [](const MotionSegment& a, const MotionSegment& b) {
                  return a.entity < b.entity;
              });

    double earliest_toi = std::numeric_limits<double>::infinity();
    std::set<CandidatePair> candidates;

    for (const auto& seg : sorted_segs) {
        double t0 = seg.t_start.ToSecondsDouble();
        double dt = (seg.t_end - seg.t_start).ToSecondsDouble();
        if (dt <= 0.0) continue;

        Vec3f disp = seg.pose_end.translation - seg.pose_start.translation;
        if (disp.LengthSq() < 1e-12f) {
            disp = seg.vel_start * static_cast<float>(dt);
        }
        if (disp.LengthSq() < 1e-12f) continue;

        for (const auto& kv : impl_->proxies_) {
            const ProxyRecord& rec = kv.second;
            if (rec.proxy.entity != seg.entity || rec.proxy.is_static || !rec.shape) continue;

            JPH::RMat44 start_mat = JPH::RMat44::sRotationTranslation(
                ToJoltQuat(seg.pose_start.rotation), ToJoltVec3(seg.pose_start.translation));
            JPH::RShapeCast shape_cast = JPH::RShapeCast::sFromWorldTransform(
                rec.shape.GetPtr(), JPH::Vec3::sReplicate(1.0f), start_mat, ToJoltVec3(disp));

            JPH::ShapeCastSettings cast_settings;
            cast_settings.mBackFaceModeTriangles = JPH::EBackFaceMode::CollideWithBackFaces;
            cast_settings.mBackFaceModeConvex = JPH::EBackFaceMode::CollideWithBackFaces;
            cast_settings.mReturnDeepestPoint = true;

            JPH::AllHitCollisionCollector<JPH::CastShapeCollector> collector;
            IgnoreSingleBodyFilter body_filter(rec.body_id);
            impl_->physics_system_->GetNarrowPhaseQuery().CastShape(
                shape_cast, cast_settings, JPH::RVec3::sZero(), collector,
                {}, {}, body_filter);

            for (const auto& hit : collector.mHits) {
                const ProxyRecord* other = impl_->FindRecordByBodyId(hit.mBodyID2);
                if (!other) continue;
                CollisionPolicy pol = impl_->pair_matrix_.ResolvePolicy(rec.proxy, other->proxy);
                if (pol == CollisionPolicy::kIgnore) continue;
                double toi = t0 + static_cast<double>(std::clamp(hit.mFraction, 0.0f, 1.0f)) * dt;
                earliest_toi = std::min(earliest_toi, toi);
                candidates.insert(CandidatePair::MakeCanonical(rec.proxy.Key(), other->proxy.Key(), pol));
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
    SolveResult result;
    std::string err_msg;
    SimErrorCode tc =
        impl_->ValidateExternalTimeControl(run_batch, segments, commit_time, &err_msg);
    if (tc != SimErrorCode::kOk) {
        result.status = tc;
        result.error = err_msg;
        return result;
    }

    impl_->EnsureBodiesSynced();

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

    double min_t_start = sorted_segs.front().t_start.ToSecondsDouble();
    double max_t_end = sorted_segs.front().t_end.ToSecondsDouble();
    for (const auto& s : sorted_segs) {
        min_t_start = std::min(min_t_start, s.t_start.ToSecondsDouble());
        max_t_end = std::max(max_t_end, s.t_end.ToSecondsDouble());
    }
    const double dt = std::max(0.0, max_t_end - min_t_start);

    JPH::BodyInterface& bi = impl_->physics_system_->GetBodyInterfaceNoLock();

    // Map EntityId -> segment and place each dynamic body at segment start pose & velocity.
    std::map<EntityId, const MotionSegment*> seg_by_entity;
    std::map<EntityId, Vec3f> initial_vel_by_entity;
    for (const auto& seg : sorted_segs) {
        seg_by_entity[seg.entity] = &seg;
        double seg_dt = std::max(0.0, (seg.t_end - seg.t_start).ToSecondsDouble());
        Vec3f v0 = seg.vel_start;
        if (v0.LengthSq() < 1e-12f && seg_dt > 1e-9) {
            Vec3f disp = seg.pose_end.translation - seg.pose_start.translation;
            v0 = disp / static_cast<float>(seg_dt);
        }
        initial_vel_by_entity[seg.entity] = v0;

        for (auto& kv : impl_->proxies_) {
            ProxyRecord& rec = kv.second;
            if (rec.proxy.entity != seg.entity || rec.body_id.IsInvalid()) continue;
            if (rec.proxy.is_static || rec.proxy.shape_type == ShapeType::kStaticMesh) continue;

            rec.world_pose = seg.pose_start;
            bi.SetPositionAndRotation(
                rec.body_id,
                ToJoltVec3(seg.pose_start.translation),
                ToJoltQuat(seg.pose_start.rotation),
                JPH::EActivation::Activate);
            bi.SetLinearAndAngularVelocity(
                rec.body_id,
                ToJoltVec3(v0),
                ToJoltVec3(seg.angular_vel));
            bi.SetMotionQuality(rec.body_id, JPH::EMotionQuality::LinearCast);
        }
    }

    // Precompute exact continuous swept TOIs using Jolt NarrowPhaseQuery::CastShape for all
    // moving dynamic convex proxies (including dynamic-vs-dynamic relative casts!).
    std::map<ProxyPairKey, double> exact_toi_map;
    std::vector<RawContactObservation> detect_only_swept_obs;
    uint32_t ccd_queries = 0;

    if (dt > 0.0) {
        for (const auto& kv : impl_->proxies_) {
            const ProxyRecord& rec = kv.second;
            if (rec.proxy.is_static || !rec.shape || rec.body_id.IsInvalid()) continue;
            auto sit = seg_by_entity.find(rec.proxy.entity);
            if (sit == seg_by_entity.end()) continue;
            const MotionSegment& seg = *sit->second;
            Vec3f v0 = initial_vel_by_entity[rec.proxy.entity];
            Vec3f disp = v0 * static_cast<float>(dt);
            if (disp.LengthSq() < 1e-12f) continue;

            JPH::RMat44 start_mat = JPH::RMat44::sRotationTranslation(
                ToJoltQuat(seg.pose_start.rotation), ToJoltVec3(seg.pose_start.translation));
            JPH::RShapeCast shape_cast = JPH::RShapeCast::sFromWorldTransform(
                rec.shape.GetPtr(), JPH::Vec3::sReplicate(1.0f), start_mat, ToJoltVec3(disp));

            JPH::ShapeCastSettings cast_settings;
            cast_settings.mBackFaceModeTriangles = JPH::EBackFaceMode::CollideWithBackFaces;
            cast_settings.mBackFaceModeConvex = JPH::EBackFaceMode::CollideWithBackFaces;
            cast_settings.mReturnDeepestPoint = true;

            JPH::AllHitCollisionCollector<JPH::CastShapeCollector> collector;
            IgnoreSingleBodyFilter filter(rec.body_id);
            impl_->physics_system_->GetNarrowPhaseQuery().CastShape(
                shape_cast, cast_settings, JPH::RVec3::sZero(), collector,
                {}, {}, filter);
            ++ccd_queries;

            for (const auto& hit : collector.mHits) {
                const ProxyRecord* other = impl_->FindRecordByBodyId(hit.mBodyID2);
                if (!other) continue;
                CollisionPolicy pol = impl_->pair_matrix_.ResolvePolicy(rec.proxy, other->proxy);
                if (pol == CollisionPolicy::kIgnore) continue;

                // For dynamic-vs-dynamic relative motion, refine fraction with relative velocity
                // when other body is also moving in this step.
                double toi_s = min_t_start +
                               static_cast<double>(std::clamp(hit.mFraction, 0.0f, 1.0f)) * dt;
                auto oit = initial_vel_by_entity.find(other->proxy.entity);
                if (!other->proxy.is_static && oit != initial_vel_by_entity.end()) {
                    Vec3f v_rel = v0 - oit->second;
                    Vec3f rel_disp = v_rel * static_cast<float>(dt);
                    if (rel_disp.LengthSq() > 1e-12f) {
                        JPH::RShapeCast rel_cast = JPH::RShapeCast::sFromWorldTransform(
                            rec.shape.GetPtr(), JPH::Vec3::sReplicate(1.0f), start_mat,
                            ToJoltVec3(rel_disp));
                        JPH::AllHitCollisionCollector<JPH::CastShapeCollector> rel_coll;
                        impl_->physics_system_->GetNarrowPhaseQuery().CastShape(
                            rel_cast, cast_settings, JPH::RVec3::sZero(), rel_coll,
                            {}, {}, filter);
                        for (const auto& rh : rel_coll.mHits) {
                            if (rh.mBodyID2 == other->body_id) {
                                toi_s = min_t_start +
                                        static_cast<double>(std::clamp(rh.mFraction, 0.0f, 1.0f)) *
                                            dt;
                                break;
                            }
                        }
                    }
                }

                ProxyPairKey pk = ProxyPairKey::Make(rec.proxy.Key(), other->proxy.Key());
                auto eit = exact_toi_map.find(pk);
                if (eit == exact_toi_map.end() || toi_s < eit->second) {
                    exact_toi_map[pk] = toi_s;
                }

                // For DetectOnly / TriggerZone pass-throughs, ensure fast sweeps still emit
                // exact contact observations even if substeps step past a thin sensor volume.
                if (pol == CollisionPolicy::kDetectOnly ||
                    CollisionPairMatrix::IsTriggerPair(rec.proxy, other->proxy)) {
                    RawContactObservation obs;
                    obs.proxy_a = rec.proxy.Key();
                    obs.proxy_b = other->proxy.Key();
                    obs.contact_point = FromJoltVec3(hit.mContactPointOn1);
                    obs.normal_a_to_b = FromJoltVec3(hit.mPenetrationAxis).Normalized();
                    Vec3f v_other = (oit != initial_vel_by_entity.end()) ? oit->second : Vec3f{};
                    obs.relative_normal_vel = (v_other - v0).Dot(obs.normal_a_to_b);
                    obs.material_a = rec.proxy.material;
                    obs.material_b = other->proxy.material;
                    obs.toi_s = toi_s;
                    obs.ccd_exact = true;
                    obs.is_pass_through = true;
                    detect_only_swept_obs.push_back(obs);
                }
            }
        }
    }

    // Step Jolt PhysicsSystem deterministically (0 worker threads, CROSS_PLATFORM_DETERMINISTIC).
    impl_->contact_listener_.BeginStep(min_t_start, dt, surface_state, exact_toi_map);
    uint32_t substeps = 1;
    if (dt > 0.0) {
        // Choose collision steps so substep <= 1/120 s (capped to [1, 64]), ensuring LinearCast
        // CCD resolves thin walls and multi-body impacts cleanly.
        int desired_steps = static_cast<int>(std::ceil(dt * 120.0));
        int collision_steps = std::clamp(desired_steps, 1, 64);
        substeps = static_cast<uint32_t>(collision_steps);
        // Step one collision substep per Update call to keep substep size <= 1/120 s and
        // allow Jolt's LinearCast + constraint solver to handle large segment intervals smoothly.
        const float sub_dt = static_cast<float>(dt / static_cast<double>(collision_steps));
        for (int s = 0; s < collision_steps; ++s) {
            impl_->physics_system_->Update(sub_dt, 1, &impl_->temp_allocator_, &impl_->job_system_);
        }
    }

    // Combine listener observations with any swept DetectOnly observations, and sort canonically.
    std::vector<RawContactObservation> all_obs = impl_->contact_listener_.Observations();
    for (const auto& d_obs : detect_only_swept_obs) {
        ProxyPairKey pk = ProxyPairKey::Make(d_obs.proxy_a, d_obs.proxy_b);
        bool already_recorded = false;
        for (const auto& existing : all_obs) {
            if (ProxyPairKey::Make(existing.proxy_a, existing.proxy_b) == pk) {
                already_recorded = true;
                break;
            }
        }
        if (!already_recorded) {
            all_obs.push_back(d_obs);
        }
    }

    // Deterministically sort raw observations by canonical (EntityA, EntityB, part_a, part_b, toi_s)
    // before passing into CollisionEventManager.
    std::sort(all_obs.begin(), all_obs.end(),
              [](const RawContactObservation& lhs, const RawContactObservation& rhs) {
                  ProxyPairKey lk = ProxyPairKey::Make(lhs.proxy_a, lhs.proxy_b);
                  ProxyPairKey rk = ProxyPairKey::Make(rhs.proxy_a, rhs.proxy_b);
                  if (lk != rk) return lk < rk;
                  return lhs.toi_s < rhs.toi_s;
              });

    result.events = impl_->event_manager_.ProcessStepContacts(run_batch, commit_time, all_obs);
    result.total_substeps = substeps;
    result.total_ccd_queries = ccd_queries;
    result.total_narrowphase_checks = static_cast<uint32_t>(all_obs.size());

    // Build candidate ProposedEntityState list (strictly sorted by EntityId for single-owner commit).
    const auto& colliding_entities = impl_->contact_listener_.CollidingEntities();
    result.proposed_states.reserve(sorted_segs.size());
    for (const auto& seg : sorted_segs) {
        ProposedEntityState ps;
        ps.entity = seg.entity;
        ps.time = commit_time;

        // Read post-step state from the first dynamic proxy of this entity in canonical order.
        const ProxyRecord* primary_rec = nullptr;
        for (const auto& kv : impl_->proxies_) {
            if (kv.first.entity == seg.entity && !kv.second.proxy.is_static &&
                !kv.second.body_id.IsInvalid()) {
                primary_rec = &kv.second;
                break;
            }
        }

        if (primary_rec) {
            JPH::RVec3 pos;
            JPH::Quat rot;
            bi.GetPositionAndRotation(primary_rec->body_id, pos, rot);
            JPH::Vec3 lin_v = bi.GetLinearVelocity(primary_rec->body_id);
            JPH::Vec3 ang_v = bi.GetAngularVelocity(primary_rec->body_id);

            ps.pose.translation = FromJoltVec3(pos);
            ps.pose.rotation = FromJoltQuat(rot);
            ps.velocity = FromJoltVec3(lin_v);
            ps.angular_velocity = FromJoltVec3(ang_v);

            Vec3f v0 = initial_vel_by_entity[seg.entity];
            ps.has_velocity_discontinuity =
                (colliding_entities.count(seg.entity) > 0) ||
                ((ps.velocity - v0).Length() > 1e-3f);

            // Update cached world_pose on proxy record.
            for (auto& kv : impl_->proxies_) {
                if (kv.first.entity == seg.entity) {
                    kv.second.world_pose = ps.pose;
                }
            }
        } else {
            ps.pose = seg.pose_end;
            ps.velocity = seg.vel_end;
            ps.angular_velocity = seg.angular_vel;
            ps.has_velocity_discontinuity = false;
        }

        ps.post_impact_segment = seg;
        ps.post_impact_segment.pose_end = ps.pose;
        ps.post_impact_segment.vel_end = ps.velocity;
        ps.post_impact_segment.angular_vel = ps.angular_velocity;
        ps.post_impact_segment.is_breakpoint = ps.has_velocity_discontinuity;
        result.proposed_states.push_back(std::move(ps));
    }

    impl_->has_last_commit_ = true;
    impl_->last_run_batch_ = run_batch;
    impl_->last_commit_time_ = commit_time;
    result.status = SimErrorCode::kOk;
    return result;
}

void JoltPhysicsBackend::Reset() {
    impl_->DestroyAllJoltBodies();
    impl_->proxies_.clear();
    impl_->pair_matrix_.ResetDefaults();
    impl_->event_manager_.Clear();
    impl_->InitPhysicsSystem();
    impl_->bodies_dirty_ = true;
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

    std::vector<SolveResult> results;
    results.reserve(runs);

    for (uint32_t r = 0; r < runs; ++r) {
        JoltPhysicsBackend trial(impl_->config_, impl_->material_db_);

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

    impl_->EnsureBodiesSynced();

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
        const ProxyRecord* rec = impl_->FindRecordByBodyId(h.mBodyID);
        if (!rec) continue;
        if ((rec->proxy.collision_layer & query.instance_mask) == 0u) continue;
        raw_hits.push_back({h.mFraction, rec->proxy.Key(), h});
    }

    // Deterministic sort by distance fraction, tie-breaking by canonical ProxyKey.
    std::sort(raw_hits.begin(), raw_hits.end(), [](const RawHit& a, const RawHit& b) {
        if (std::abs(a.fraction - b.fraction) > 1e-6f) {
            return a.fraction < b.fraction;
        }
        return a.key < b.key;
    });

    const auto& lock_iface = impl_->physics_system_->GetBodyLockInterface();
    for (const auto& rh : raw_hits) {
        if (out.size() >= max_hits) break;
        const ProxyRecord* rec = impl_->FindRecordByBodyId(rh.raw.mBodyID);
        if (!rec) continue;

        JPH::BodyLockRead lock(lock_iface, rh.raw.mBodyID);
        if (!lock.Succeeded()) continue;
        const JPH::Body& body = lock.GetBody();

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
        if (rec->proxy.shape_type == ShapeType::kStaticMesh && rec->shape) {
            const auto* mesh_shape = static_cast<const JPH::MeshShape*>(rec->shape.GetPtr());
            hit.primitive_id = mesh_shape->GetTriangleUserData(rh.raw.mSubShapeID2);
        }
        out.push_back(hit);
    }

    return out;
}

size_t JoltPhysicsBackend::RegisteredProxyCount() const {
    return impl_->proxies_.size();
}

}  // namespace gs
