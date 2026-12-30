#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/core/interfaces/sim_interfaces.hpp"
#include "engine/core/math/geo_coord.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"
#include "simulation/sampling/state_sampling_service.hpp"
#include "simulation/snapshot/world_checkpoint.hpp"

namespace gs {

struct WorldSnapshotData {
    RunBatchId run_batch = 1;
    RationalTime sample_time{};
    uint64_t state_version = 0;
    uint32_t material_version = 1;
    uint32_t policy_version = 1;
    EnuOrigin origin{};
    DynamicSurfaceState environment_state{};
    std::vector<ActorSnapshot> actors;
    std::vector<EntityId> invalid_actors;
    bool complete = true;
    ChunkedEnuPos local_chunk_origin{};
};

// Read-only immutable world snapshot implementing gs::IWorldSnapshotView.
class WorldSnapshot final : public IWorldSnapshotView {
public:
    WorldSnapshot() = default;

    RunBatchId RunBatch() const override { return data_.run_batch; }
    uint64_t SnapshotId() const override { return snapshot_id_; }
    RationalTime SampleTime() const override { return data_.sample_time; }
    uint64_t StateVersion() const override { return data_.state_version; }
    uint32_t MaterialVersion() const override { return data_.material_version; }
    const EnuOrigin& Origin() const override { return data_.origin; }
    ChunkedEnuPos LocalChunkOrigin() const override { return data_.local_chunk_origin; }
    const DynamicSurfaceState& EnvironmentState() const override { return data_.environment_state; }
    const std::vector<ActorSnapshot>& Actors() const override { return data_.actors; }
    std::optional<ActorSnapshot> FindActor(EntityId id) const override;

    uint32_t SlotIndex() const { return slot_index_; }
    uint32_t SlotGeneration() const { return slot_generation_; }
    uint32_t PolicyVersion() const { return data_.policy_version; }
    bool IsComplete() const { return data_.complete; }
    const std::vector<EntityId>& InvalidActors() const { return data_.invalid_actors; }

private:
    friend class WorldSnapshotPool;

    void Initialize(uint64_t snapshot_id,
                    uint32_t slot_index,
                    uint32_t slot_generation,
                    WorldSnapshotData data);

    uint64_t snapshot_id_ = 0;
    uint32_t slot_index_ = 0;
    uint32_t slot_generation_ = 0;
    WorldSnapshotData data_{};
    std::unordered_map<uint64_t, size_t> entity_index_;
};

struct SnapshotBuildResult {
    SimErrorCode status = SimErrorCode::kOk;
    std::string error;
    bool waiting_for_future = false;
    std::shared_ptr<const WorldSnapshot> snapshot;
};

struct SnapshotSlotStats {
    size_t capacity = 0;
    size_t free_slots = 0;
    size_t in_use_slots = 0;
    size_t awaiting_gpu_slots = 0;
    uint64_t total_published = 0;
    uint64_t total_reclaimed = 0;
};

// Bounded immutable world snapshot pool with generation tracking, CPU refcount +
// GPU completion coordinated slot reclamation, and deduplicated snapshot sharing.
class WorldSnapshotPool {
public:
    explicit WorldSnapshotPool(size_t capacity = 16);
    ~WorldSnapshotPool();

    WorldSnapshotPool(const WorldSnapshotPool&) = delete;
    WorldSnapshotPool& operator=(const WorldSnapshotPool&) = delete;

    // Publish a fully-built immutable snapshot. Returns nullptr if pool is exhausted.
    std::shared_ptr<const WorldSnapshot> Publish(WorldSnapshotData data,
                                                 bool requires_gpu_completion = false,
                                                 SimErrorCode* error_out = nullptr);

    // Build and publish from StateSamplingService. Refuses to publish half-built snapshots
    // when any actor is WaitingForFutureState. Eliminates FindShared -> Publish TOCTOU races.
    SnapshotBuildResult BuildAndPublish(const StateSamplingService& sampling,
                                        const std::vector<EntityId>& actor_ids,
                                        RationalTime sample_time,
                                        const StateSamplePolicy& policy,
                                        const EnuOrigin& origin,
                                        const DynamicSurfaceState& env_state,
                                        uint32_t material_version = 1,
                                        bool requires_gpu_completion = false,
                                        ChunkedEnuPos local_chunk_origin = {});

    // Acquire an additional CPU read-only reference to an active published snapshot.
    // Returns nullptr if snapshot_id was already reclaimed or expected_slot_generation mismatches.
    std::shared_ptr<const WorldSnapshot> Acquire(uint64_t snapshot_id,
                                                 uint32_t expected_slot_generation = 0);

    // Find an active published snapshot matching (run_batch, sample_time, state_version,
    // policy_version) and optionally material_version and actor_ids.
    std::shared_ptr<const WorldSnapshot> FindShared(
        RunBatchId run_batch,
        RationalTime sample_time,
        uint64_t state_version,
        uint32_t policy_version,
        std::optional<uint32_t> material_version = std::nullopt,
        const std::vector<EntityId>* actor_ids = nullptr);

    // Signal that GPU work referencing snapshot_id has completed.
    // If all CPU references have also been released, reclaims the slot immediately.
    bool MarkGpuComplete(uint64_t snapshot_id);

    // Retire all active/leaked/GPU-pending slots cleanly on Reset/Reload while keeping any
    // still-held old shared_ptrs memory-safe in their retired ControlBlock.
    size_t RetireAllForReset();
    void Reset() { RetireAllForReset(); }

    // Inspect slot state for diagnostics and testing.
    bool IsSnapshotActive(uint64_t snapshot_id, uint32_t expected_slot_generation = 0) const;
    bool IsSlotReclaimed(uint32_t slot_index, uint32_t generation) const;
    SnapshotSlotStats Stats() const;

private:
    struct ControlBlock {
        struct Slot {
            WorldSnapshot snapshot;
            uint32_t generation = 0;
            uint64_t active_snapshot_id = 0;
            bool in_use = false;
            uint32_t cpu_refcount = 0;
            bool gpu_in_flight = false;
        };

        mutable std::mutex mutex;
        bool retired = false;
        std::vector<Slot> slots;
        std::unordered_map<uint64_t, uint32_t> id_to_slot;
        uint64_t next_snapshot_id = 1;
        uint64_t total_published = 0;
        uint64_t total_reclaimed = 0;

        void TryReclaimSlotLocked(uint32_t slot_index);
        std::shared_ptr<const WorldSnapshot> MakeHandleLocked(
            const std::shared_ptr<ControlBlock>& self, uint32_t slot_index);
        std::shared_ptr<const WorldSnapshot> FindSharedLocked(
            const std::shared_ptr<ControlBlock>& self,
            RunBatchId run_batch,
            RationalTime sample_time,
            uint64_t state_version,
            uint32_t policy_version,
            std::optional<uint32_t> material_version,
            const std::vector<EntityId>* actor_ids,
            const ChunkedEnuPos* local_chunk_origin,
            bool promote_gpu_in_flight = false);
        std::shared_ptr<const WorldSnapshot> PublishLocked(
            const std::shared_ptr<ControlBlock>& self,
            WorldSnapshotData data,
            bool requires_gpu_completion,
            SimErrorCode* error_out);
    };

    std::shared_ptr<ControlBlock> GetCtrl() const;

    mutable std::mutex ctrl_mu_;
    std::shared_ptr<ControlBlock> ctrl_;
};

}  // namespace gs
