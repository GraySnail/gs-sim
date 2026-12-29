#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "engine/core/interfaces/sim_interfaces.hpp"
#include "engine/core/math/math_types.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"
#include "simulation/collision/broadphase.hpp"
#include "simulation/collision/collision_proxy.hpp"
#include "simulation/collision/narrowphase_ccd.hpp"

namespace gs {

struct SolverConfig {
    CcdConfig ccd{};
    double toi_batch_tolerance_s = 1e-5;
    uint32_t max_substeps = 32;
    uint32_t max_zero_time_iterations = 8;
    uint32_t solver_iterations = 16;
    float default_restitution = 0.2f;
    float default_static_friction = 0.8f;
    float default_dynamic_friction = 0.6f;
    float restitution_velocity_threshold_mps = 0.05f;
    float penetration_slop_m = 1e-4f;
    float position_correction_factor = 0.8f;
    float broadphase_cell_size_m = 8.0f;
    float static_chunk_size_m = kDefaultEnuTileSizeM;
};

// Candidate state proposed by the local solver for single-owner authoritative commit.
// External world storage is NEVER mutated directly by CollisionSystem.
struct ProposedEntityState {
    EntityId entity{};
    RationalTime time{};
    Transform3f pose{};
    Vec3f velocity{};
    Vec3f angular_velocity{};
    bool has_velocity_discontinuity = false;
    MotionSegment post_impact_segment{};
};

struct SolverIslandSummary {
    uint32_t island_id = 0;
    std::vector<EntityId> entities;  // Deterministically sorted by EntityId
    double toi_s = 0.0;
    uint32_t iterations = 0;
    uint32_t contact_count = 0;
};

struct ReCheckSchedule {
    bool has_recheck = false;
    double earliest_conservative_toi_s = 0.0;
    RationalTime earliest_recheck_time{};
    std::vector<CandidatePair> candidate_pairs;
    SimErrorCode status = SimErrorCode::kOk;
    std::string error;
};

struct SolveResult {
    SimErrorCode status = SimErrorCode::kOk;
    std::string error;
    std::vector<ProposedEntityState> proposed_states;  // Sorted by EntityId
    std::vector<CollisionEvent> events;                // Deterministic canonical order
    std::vector<SolverIslandSummary> islands;
    uint32_t total_substeps = 0;
    uint32_t total_ccd_queries = 0;
    uint32_t total_narrowphase_checks = 0;
    uint32_t zero_time_iterations = 0;
    bool hit_zero_time_cap = false;
};

// Raw detected contact record fed into CollisionEventManager for lifecycle aggregation.
struct RawContactObservation {
    ProxyKey proxy_a{};
    ProxyKey proxy_b{};
    Vec3f contact_point{};
    Vec3f normal_a_to_b{};  // Convention: proxy_a -> proxy_b
    float relative_normal_vel = 0.0f;
    MaterialHandle material_a{};
    MaterialHandle material_b{};
    double toi_s = 0.0;
    double exit_time_s = 0.0;
    bool has_exit_time = false;
    bool ccd_exact = true;
    bool is_pass_through = false;  // DetectOnly entry + exit within a single step
    std::optional<float> impulse_ns;
};

// Manages Begin/Stay/End collision event lifecycle with multi-part aggregation to object-pair,
// canonical A -> B normal ordering, deduplication, and entity-destruction cleanup.
class CollisionEventManager {
public:
    CollisionEventManager() = default;

    // Process all raw part-pair contacts observed during a step and emit deterministic
    // Begin / Stay / End CollisionEvents aggregated at the object-pair level.
    std::vector<CollisionEvent> ProcessStepContacts(
        RunBatchId run_batch,
        RationalTime commit_time,
        const std::vector<RawContactObservation>& observations);

    // Close all active contacts involving `entity` (exact id + generation) and emit End events.
    std::vector<CollisionEvent> NotifyEntityDestroyed(
        RunBatchId run_batch,
        EntityId entity,
        RationalTime commit_time);

    // Query currently active object-level contacts.
    bool IsPairActive(EntityId a, EntityId b) const;
    std::vector<EntityPairKey> ActiveEntityPairs() const;
    void Clear();

private:
    struct ActiveObjectContact {
        uint64_t contact_seq = 0;
        std::set<std::pair<uint32_t, uint32_t>> active_part_pairs;
        CollisionEvent last_event{};
    };

    struct EventDedupKey {
        RunBatchId run_batch = 0;
        EntityPairKey pair{};
        uint64_t contact_seq = 0;
        CollisionPhase phase = CollisionPhase::kBegin;

        bool operator<(const EventDedupKey& o) const {
            if (run_batch != o.run_batch) return run_batch < o.run_batch;
            if (pair != o.pair) return pair < o.pair;
            if (contact_seq != o.contact_seq) return contact_seq < o.contact_seq;
            return static_cast<uint8_t>(phase) < static_cast<uint8_t>(o.phase);
        }
    };

    static RawContactObservation CanonicalizeObservation(const RawContactObservation& obs);

    uint64_t next_contact_seq_ = 1;
    std::map<EntityPairKey, ActiveObjectContact> active_contacts_;
};

// Top-level deterministic collision detection & local physics island solver.
// Computes candidate SolveResults without mutating external world storage (single-owner commit).
class CollisionSystem {
public:
    explicit CollisionSystem(const SolverConfig& config = {},
                             IMaterialDatabase* material_db = nullptr);

    void SetMaterialDatabase(IMaterialDatabase* material_db) { material_db_ = material_db; }
    const SolverConfig& Config() const { return config_; }
    SolverConfig& MutableConfig() { return config_; }

    // Proxy registration & lifecycle.
    void RegisterProxy(const CollisionProxy& proxy,
                       const Transform3f& static_world_pose = Transform3f::Identity());
    bool UnregisterProxy(const ProxyKey& key);

    // Destroy an entity generation: removes all its proxies/segments/caches and emits End events
    // for any currently active contacts.
    std::vector<CollisionEvent> DestroyEntity(RunBatchId run_batch,
                                              EntityId entity,
                                              RationalTime commit_time);

    // Motion segment registration (invalidates stale re-check prediction cache for seg.entity).
    void RegisterMotionSegment(const MotionSegment& segment);
    void ClearMotionSegments();

    // Direct access to underlying subsystems for configuration (pair matrix, static chunks, etc.).
    CollisionProxyRegistry& Registry() { return registry_; }
    const CollisionProxyRegistry& Registry() const { return registry_; }
    ChunkedStaticBvh& StaticBvh() { return static_bvh_; }
    const ChunkedStaticBvh& StaticBvh() const { return static_bvh_; }
    const CollisionEventManager& EventManager() const { return event_manager_; }
    CollisionEventManager& EventManager() { return event_manager_; }

    // Compute earliest conservative TOI across segments for main scheduler re-check registration.
    ReCheckSchedule ComputeEarliestRecheck(const std::vector<MotionSegment>& segments) const;
    ReCheckSchedule ComputeEarliestRecheck() const;

    // Teleport landing-pose check only (never sweeps along jump trajectory).
    SolveResult CheckTeleportLanding(RunBatchId run_batch,
                                     EntityId entity,
                                     const Transform3f& landing_pose,
                                     RationalTime commit_time,
                                     const std::vector<MotionSegment>& other_segments = {},
                                     const DynamicSurfaceState& surface_state = {});

    // Run deterministic multi-rate broadphase, time-aligned narrowphase/CCD, local solver islands,
    // and event aggregation. Returns candidate SolveResult for single-owner commit.
    SolveResult StepSolve(RunBatchId run_batch,
                          const std::vector<MotionSegment>& segments,
                          RationalTime commit_time,
                          const DynamicSurfaceState& surface_state = {});
    SolveResult StepSolve(RunBatchId run_batch,
                          RationalTime commit_time,
                          const DynamicSurfaceState& surface_state = {});

    void Reset();

private:
    struct ContactMaterialProps {
        float restitution = 0.2f;
        float friction = 0.6f;
    };

    ContactMaterialProps ResolveContactMaterial(MaterialHandle mat_a,
                                                MaterialHandle mat_b,
                                                const DynamicSurfaceState& surface) const;

    SolverConfig config_{};
    IMaterialDatabase* material_db_ = nullptr;
    CollisionProxyRegistry registry_;
    ChunkedStaticBvh static_bvh_;
    DynamicSpatialHash dynamic_hash_;
    CollisionEventManager event_manager_;
    struct PersistentContactImpulse {
        float normal_impulse = 0.0f;
        Vec3f normal_a_to_b{};
        bool is_resting = false;
    };

    std::map<EntityId, MotionSegment> registered_segments_;
    std::map<ProxyPairKey, double> checked_until_cache_;
    std::map<ProxyPairKey, PersistentContactImpulse> persistent_impulse_cache_;
};

}  // namespace gs
