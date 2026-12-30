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

namespace gs {

enum class BackendKind : uint8_t {
    kGsNative = 0,
    kJoltAdapter = 1,
    kPhysxAdapter = 2,
};

const char* BackendKindToString(BackendKind kind);

struct PhysicsBackendCapabilities {
    BackendKind kind = BackendKind::kJoltAdapter;
    std::string backend_name;
    std::string backend_version;
    bool available_on_host = true;
    bool supports_ccd_toi = true;
    bool supports_ccd = true;
    bool supports_deterministic_replay = true;
    bool deterministic_replay = true;
    bool supports_bidirectional_response = true;
    bool enforces_single_owner_commit = true;
    bool supports_external_time_control = true;
    bool supports_multi_rate_segments = true;
};

struct DeterminismBenchmarkConfig {
    uint32_t num_runs = 3;
    bool shuffle_proxy_insertion_order = true;
    bool shuffle_segment_order = true;
};

struct DeterminismCheckReport {
    bool deterministic = false;
    SimErrorCode status = SimErrorCode::kOk;
    uint32_t runs_compared = 0;
    uint64_t reference_digest = 0;
    std::vector<uint64_t> run_digests;
    size_t event_count = 0;
    size_t proposed_state_count = 0;
    double max_position_diff_m = 0.0;
    double max_velocity_diff_mps = 0.0;
    double max_toi_diff_s = 0.0;
    std::string diagnostic;
};

// Strict C++17 pluggable physics backend boundary (per docs/physics-system.md).
// Isolates external physics engines (Jolt Physics / PhysX) behind two non-negotiable invariants:
//   1. Single-owner authoritative commits: backend NEVER mutates external world storage directly;
//      it returns candidate SolveResults (ProposedEntityStates + CollisionEvents) for Stage 04 commit.
//   2. External time control: backend NEVER runs an internal wall-clock accumulator; every step
//      executes deterministically over the exact caller-supplied RationalTime interval.
class IPhysicsBackend {
public:
    virtual ~IPhysicsBackend() = default;

    virtual BackendKind Kind() const = 0;
    virtual PhysicsBackendCapabilities GetCapabilities() const = 0;

    virtual SimErrorCode RegisterProxy(
        const CollisionProxy& proxy,
        const Transform3f& static_world_pose = Transform3f::Identity()) = 0;

    virtual bool UnregisterProxy(const ProxyKey& key) = 0;

    virtual std::vector<CollisionEvent> DestroyEntity(RunBatchId run_batch,
                                                      EntityId entity,
                                                      RationalTime commit_time) = 0;

    virtual void SetLayerPolicy(uint32_t layer_a, uint32_t layer_b, CollisionPolicy policy) = 0;
    virtual void SetEntityPairPolicy(EntityId a, EntityId b, CollisionPolicy policy) = 0;
    virtual void SetEntityMaxPolicy(EntityId entity, CollisionPolicy max_policy) = 0;

    // Conservative earliest TOI query for scheduler re-check registration.
    virtual ReCheckSchedule QueryEarliestRecheck(
        const std::vector<MotionSegment>& segments) const = 0;

    // Advance & solve contacts across caller-controlled [t_start, t_end] motion segments up to
    // commit_time, returning candidate states & events for single-owner Stage 04 commit.
    virtual SolveResult StepInterval(RunBatchId run_batch,
                                     const std::vector<MotionSegment>& segments,
                                     RationalTime commit_time,
                                     const DynamicSurfaceState& surface_state = {}) = 0;

    // Direct contact-solving entry point (enforces identical single-owner & external-time contract).
    virtual SolveResult SolveContacts(RunBatchId run_batch,
                                      const std::vector<MotionSegment>& segments,
                                      RationalTime commit_time,
                                      const DynamicSurfaceState& surface_state = {}) = 0;

    virtual void Reset() = 0;

    // Cross-run determinism & insertion-order invariance verification benchmark.
    virtual DeterminismCheckReport VerifyDeterminism(
        RunBatchId run_batch,
        const std::vector<CollisionProxy>& proxies,
        const std::vector<Transform3f>& static_poses,
        const std::vector<MotionSegment>& segments,
        RationalTime commit_time,
        const DeterminismBenchmarkConfig& bench_cfg = {},
        const DynamicSurfaceState& surface_state = {}) const = 0;
};

// Canonical FNV-1a 64-bit digest over a SolveResult (proposed states + collision events).
uint64_t ComputeSolveResultDigest(const SolveResult& result);

// Deprecated legacy native gs-sim physics backend retained temporarily for Wave 2A transition.
// Use JoltPhysicsBackend (BackendKind::kJoltAdapter) instead.
class [[deprecated("GsNativePhysicsBackend is deprecated; use JoltPhysicsBackend (BackendKind::kJoltAdapter) instead.")]]
GsNativePhysicsBackend final : public IPhysicsBackend {
public:
    explicit GsNativePhysicsBackend(const SolverConfig& config = {},
                                    IMaterialDatabase* material_db = nullptr);

    BackendKind Kind() const override { return BackendKind::kGsNative; }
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

    CollisionSystem& NativeSystem() { return system_; }
    const CollisionSystem& NativeSystem() const { return system_; }

private:
    SimErrorCode ValidateExternalTimeControl(RunBatchId run_batch,
                                             const std::vector<MotionSegment>& segments,
                                             RationalTime commit_time,
                                             std::string* err_out) const;

    SolverConfig config_{};
    IMaterialDatabase* material_db_ = nullptr;
    CollisionSystem system_;
    bool has_last_commit_ = false;
    RunBatchId last_run_batch_ = 0;
    RationalTime last_commit_time_{};
};

// Query capabilities for any BackendKind (including Jolt Physics v5.2.0 & PhysX descriptors).
PhysicsBackendCapabilities DescribePhysicsBackend(BackendKind kind);
PhysicsBackendCapabilities QueryPhysicsBackendCapabilities(BackendKind kind);

// Factory for constructing a physics backend.
// - BackendKind::kJoltAdapter returns the unified deterministic JoltPhysicsBackend (v5.2.0).
// - BackendKind::kGsNative remains available for legacy compatibility.
// - BackendKind::kPhysxAdapter returns nullptr with err_out = kHardwareCapabilityMissing.
std::unique_ptr<IPhysicsBackend> CreatePhysicsBackend(BackendKind kind,
                                                      const SolverConfig& config = {},
                                                      IMaterialDatabase* material_db = nullptr,
                                                      SimErrorCode* err_out = nullptr);

}  // namespace gs
