#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "engine/core/interfaces/sim_interfaces.hpp"
#include "engine/core/math/math_types.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"
#include "simulation/collision/collision_proxy.hpp"
#include "simulation/physics/local_solver.hpp"
#include "simulation/physics/physics_backend_adapter.hpp"

namespace gs {

// Production Jolt Physics v5.2.0 deterministic rigid-body collision & raycast backend.
// Implements both IPhysicsBackend (single-owner candidate commits, external RationalTime
// control, LinearCast CCD, bidirectional impulse response, canonical deterministic replay)
// and IRaycastBackend (NarrowPhaseQuery TraceRay / TraceRayMultiHit).
//
// All Jolt headers and symbols are strictly isolated behind the Pimpl boundary so no JPH::
// types or macros ever leak into downstream simulation targets or the public C ABI.
class JoltPhysicsBackend final : public IPhysicsBackend, public IRaycastBackend {
public:
    explicit JoltPhysicsBackend(const SolverConfig& config = {},
                                IMaterialDatabase* material_db = nullptr);
    ~JoltPhysicsBackend() override;

    JoltPhysicsBackend(const JoltPhysicsBackend&) = delete;
    JoltPhysicsBackend& operator=(const JoltPhysicsBackend&) = delete;

    BackendKind Kind() const override { return BackendKind::kJoltAdapter; }
    PhysicsBackendCapabilities GetCapabilities() const override;

    SimErrorCode RegisterProxy(
        const CollisionProxy& proxy,
        const Transform3f& static_world_pose = Transform3f::Identity()) override;
    bool UnregisterProxy(const ProxyKey& key) override;
    std::vector<CollisionEvent> DestroyEntity(RunBatchId run_batch,
                                              EntityId entity,
                                              RationalTime commit_time) override;

    void SetLayerPolicy(uint32_t layer_a, uint32_t layer_b, CollisionPolicy policy) override;
    void SetEntityPairPolicy(EntityId a, EntityId b, CollisionPolicy policy) override;
    void SetEntityMaxPolicy(EntityId entity, CollisionPolicy max_policy) override;

    ReCheckSchedule QueryEarliestRecheck(
        const std::vector<MotionSegment>& segments) const override;

    SolveResult StepInterval(RunBatchId run_batch,
                             const std::vector<MotionSegment>& segments,
                             RationalTime commit_time,
                             const DynamicSurfaceState& surface_state = {}) override;

    SolveResult SolveContacts(RunBatchId run_batch,
                              const std::vector<MotionSegment>& segments,
                              RationalTime commit_time,
                              const DynamicSurfaceState& surface_state = {}) override;

    void Reset() override;

    DeterminismCheckReport VerifyDeterminism(
        RunBatchId run_batch,
        const std::vector<CollisionProxy>& proxies,
        const std::vector<Transform3f>& static_poses,
        const std::vector<MotionSegment>& segments,
        RationalTime commit_time,
        const DeterminismBenchmarkConfig& bench_cfg = {},
        const DynamicSurfaceState& surface_state = {}) const override;

    // IRaycastBackend implementation backed directly by Jolt NarrowPhaseQuery.
    RayHit TraceRay(const RayQuery& query) const override;
    std::vector<RayHit> TraceRayMultiHit(const RayQuery& query,
                                         uint32_t max_hits) const override;

    // Synchronize any queued RegisterProxy/UnregisterProxy updates into Jolt and run
    // batched OptimizeBroadPhase() when static/mesh colliders changed.
    void FlushPendingChanges();

    size_t RegisteredProxyCount() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace gs
