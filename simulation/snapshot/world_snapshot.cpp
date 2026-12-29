#include "simulation/snapshot/world_snapshot.hpp"

#include <algorithm>

namespace gs {

namespace {

uint64_t PackEntityKey(EntityId id) {
    return (static_cast<uint64_t>(id.id) << 32) | static_cast<uint64_t>(id.generation);
}

}  // namespace

void WorldSnapshot::Initialize(uint64_t snapshot_id,
                               uint32_t slot_index,
                               uint32_t slot_generation,
                               WorldSnapshotData data) {
    snapshot_id_ = snapshot_id;
    slot_index_ = slot_index;
    slot_generation_ = slot_generation;
    data_ = std::move(data);
    entity_index_.clear();
    entity_index_.reserve(data_.actors.size());
    for (size_t i = 0; i < data_.actors.size(); ++i) {
        entity_index_[PackEntityKey(data_.actors[i].entity)] = i;
    }
}

std::optional<ActorSnapshot> WorldSnapshot::FindActor(EntityId id) const {
    if (!id.IsValid()) return std::nullopt;
    auto it = entity_index_.find(PackEntityKey(id));
    if (it == entity_index_.end()) return std::nullopt;
    return data_.actors[it->second];
}

void WorldSnapshotPool::ControlBlock::TryReclaimSlotLocked(uint32_t slot_index) {
    Slot& slot = slots[slot_index];
    if (!slot.in_use) return;
    if (slot.cpu_refcount == 0 && !slot.gpu_in_flight) {
        id_to_slot.erase(slot.active_snapshot_id);
        slot.active_snapshot_id = 0;
        slot.in_use = false;
        ++total_reclaimed;
    }
}

std::shared_ptr<const WorldSnapshot> WorldSnapshotPool::ControlBlock::MakeHandleLocked(
    const std::shared_ptr<ControlBlock>& self, uint32_t slot_index) {
    Slot& slot = slots[slot_index];
    slot.cpu_refcount += 1;
    uint32_t captured_gen = slot.generation;
    const WorldSnapshot* raw_ptr = &slot.snapshot;

    // Custom deleter keeps ControlBlock alive safely even if pool is destroyed before handle.
    return std::shared_ptr<const WorldSnapshot>(
        raw_ptr, [self, slot_index, captured_gen](const WorldSnapshot*) {
            std::lock_guard<std::mutex> lock(self->mutex);
            Slot& s = self->slots[slot_index];
            if (s.in_use && s.generation == captured_gen && s.cpu_refcount > 0) {
                s.cpu_refcount -= 1;
                self->TryReclaimSlotLocked(slot_index);
            }
        });
}

WorldSnapshotPool::WorldSnapshotPool(size_t capacity)
    : ctrl_(std::make_shared<ControlBlock>()) {
    ctrl_->slots.resize(std::max<size_t>(1, capacity));
}

WorldSnapshotPool::~WorldSnapshotPool() = default;

std::shared_ptr<const WorldSnapshot> WorldSnapshotPool::Publish(WorldSnapshotData data,
                                                                bool requires_gpu_completion,
                                                                SimErrorCode* error_out) {
    std::lock_guard<std::mutex> lock(ctrl_->mutex);

    uint32_t chosen_slot = static_cast<uint32_t>(ctrl_->slots.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(ctrl_->slots.size()); ++i) {
        if (!ctrl_->slots[i].in_use) {
            chosen_slot = i;
            break;
        }
    }

    if (chosen_slot == static_cast<uint32_t>(ctrl_->slots.size())) {
        if (error_out) *error_out = SimErrorCode::kBufferPoolExhausted;
        return nullptr;
    }

    auto& slot = ctrl_->slots[chosen_slot];
    slot.generation += 1;
    uint64_t new_id = ctrl_->next_snapshot_id++;
    slot.active_snapshot_id = new_id;
    slot.in_use = true;
    slot.cpu_refcount = 0;
    slot.gpu_in_flight = requires_gpu_completion;

    slot.snapshot.Initialize(new_id, chosen_slot, slot.generation, std::move(data));
    ctrl_->id_to_slot[new_id] = chosen_slot;
    ++ctrl_->total_published;

    if (error_out) *error_out = SimErrorCode::kOk;
    return ctrl_->MakeHandleLocked(ctrl_, chosen_slot);
}

SnapshotBuildResult WorldSnapshotPool::BuildAndPublish(const StateSamplingService& sampling,
                                                       const std::vector<EntityId>& actor_ids,
                                                       RationalTime sample_time,
                                                       const StateSamplePolicy& policy,
                                                       const EnuOrigin& origin,
                                                       const DynamicSurfaceState& env_state,
                                                       uint32_t material_version,
                                                       bool requires_gpu_completion) {
    SnapshotBuildResult result;

    // Reuse an already-published compatible snapshot if one is live.
    auto shared = FindShared(sampling.RunBatch(), sample_time,
                             sampling.HistoryVersion(), policy.policy_version);
    if (shared) {
        result.status = SimErrorCode::kOk;
        result.snapshot = std::move(shared);
        return result;
    }

    SampleBatchResult batch = sampling.SampleBatch(actor_ids, sample_time, policy);
    if (batch.any_waiting_for_future) {
        result.status = SimErrorCode::kInputNotReady;
        result.waiting_for_future = true;
        result.error = "Missing interpolation endpoint; snapshot deferred until future state commits";
        return result;
    }

    WorldSnapshotData data;
    data.run_batch = batch.run_batch;
    data.sample_time = sample_time;
    data.state_version = batch.history_version;
    data.material_version = material_version;
    data.policy_version = policy.policy_version;
    data.origin = origin;
    data.environment_state = env_state;
    data.complete = true;

    for (const auto& s : batch.samples) {
        if (!s.IsAvailable()) {
            data.invalid_actors.push_back(s.entity);
            if (policy.on_unavailable == OnUnavailablePolicy::kError) {
                result.status = SimErrorCode::kInvalidState;
                result.error = "Unavailable actor state under strict error policy: " + s.failure_reason;
                return result;
            }
            ActorSnapshot invalid_actor;
            invalid_actor.entity = s.entity;
            invalid_actor.valid = false;
            data.actors.push_back(std::move(invalid_actor));
            data.complete = false;
            continue;
        }

        ActorSnapshot a;
        a.entity = s.entity;
        a.name = s.discrete_state.name;
        a.mesh_id = s.discrete_state.mesh_id;
        a.material = s.discrete_state.material;
        a.semantic_class_id = s.discrete_state.semantic_class_id;
        a.pose = s.pose;
        a.velocity = s.velocity;
        a.acceleration = s.acceleration;
        a.angular_velocity = s.angular_velocity;
        a.half_extents = s.discrete_state.half_extents;
        a.steering_angle_rad = s.steering_angle_rad;
        a.cumulative_wheel_angle_rad = s.cumulative_wheel_angle_rad;
        a.lighting_mask = s.discrete_state.lighting_mask;
        a.is_ego = s.discrete_state.is_ego;
        a.is_static = s.discrete_state.is_static;
        a.valid = true;
        data.actors.push_back(std::move(a));
    }

    SimErrorCode pub_err = SimErrorCode::kOk;
    result.snapshot = Publish(std::move(data), requires_gpu_completion, &pub_err);
    result.status = pub_err;
    if (!result.snapshot) {
        result.error = "Snapshot pool exhausted";
    }
    return result;
}

std::shared_ptr<const WorldSnapshot> WorldSnapshotPool::Acquire(uint64_t snapshot_id,
                                                                uint32_t expected_slot_generation) {
    std::lock_guard<std::mutex> lock(ctrl_->mutex);
    auto it = ctrl_->id_to_slot.find(snapshot_id);
    if (it == ctrl_->id_to_slot.end()) return nullptr;
    uint32_t slot_idx = it->second;
    const auto& slot = ctrl_->slots[slot_idx];
    if (!slot.in_use || slot.active_snapshot_id != snapshot_id) return nullptr;
    if (expected_slot_generation != 0 && slot.generation != expected_slot_generation) {
        return nullptr;
    }
    return ctrl_->MakeHandleLocked(ctrl_, slot_idx);
}

std::shared_ptr<const WorldSnapshot> WorldSnapshotPool::FindShared(RunBatchId run_batch,
                                                                   RationalTime sample_time,
                                                                   uint64_t state_version,
                                                                   uint32_t policy_version) {
    std::lock_guard<std::mutex> lock(ctrl_->mutex);
    for (uint32_t i = 0; i < static_cast<uint32_t>(ctrl_->slots.size()); ++i) {
        const auto& slot = ctrl_->slots[i];
        if (!slot.in_use) continue;
        const auto& snap = slot.snapshot;
        if (snap.RunBatch() == run_batch &&
            snap.SampleTime() == sample_time &&
            snap.StateVersion() == state_version &&
            snap.PolicyVersion() == policy_version) {
            return ctrl_->MakeHandleLocked(ctrl_, i);
        }
    }
    return nullptr;
}

bool WorldSnapshotPool::MarkGpuComplete(uint64_t snapshot_id) {
    std::lock_guard<std::mutex> lock(ctrl_->mutex);
    auto it = ctrl_->id_to_slot.find(snapshot_id);
    if (it == ctrl_->id_to_slot.end()) return false;
    uint32_t slot_idx = it->second;
    auto& slot = ctrl_->slots[slot_idx];
    if (!slot.in_use || slot.active_snapshot_id != snapshot_id) return false;
    slot.gpu_in_flight = false;
    ctrl_->TryReclaimSlotLocked(slot_idx);
    return true;
}

bool WorldSnapshotPool::IsSnapshotActive(uint64_t snapshot_id,
                                         uint32_t expected_slot_generation) const {
    std::lock_guard<std::mutex> lock(ctrl_->mutex);
    auto it = ctrl_->id_to_slot.find(snapshot_id);
    if (it == ctrl_->id_to_slot.end()) return false;
    const auto& slot = ctrl_->slots[it->second];
    if (!slot.in_use || slot.active_snapshot_id != snapshot_id) return false;
    if (expected_slot_generation != 0 && slot.generation != expected_slot_generation) return false;
    return true;
}

bool WorldSnapshotPool::IsSlotReclaimed(uint32_t slot_index, uint32_t generation) const {
    std::lock_guard<std::mutex> lock(ctrl_->mutex);
    if (slot_index >= ctrl_->slots.size()) return true;
    const auto& slot = ctrl_->slots[slot_index];
    if (!slot.in_use) return true;
    return slot.generation != generation;
}

SnapshotSlotStats WorldSnapshotPool::Stats() const {
    std::lock_guard<std::mutex> lock(ctrl_->mutex);
    SnapshotSlotStats st;
    st.capacity = ctrl_->slots.size();
    st.total_published = ctrl_->total_published;
    st.total_reclaimed = ctrl_->total_reclaimed;
    for (const auto& slot : ctrl_->slots) {
        if (!slot.in_use) {
            ++st.free_slots;
        } else {
            ++st.in_use_slots;
            if (slot.cpu_refcount == 0 && slot.gpu_in_flight) {
                ++st.awaiting_gpu_slots;
            }
        }
    }
    return st;
}

}  // namespace gs
