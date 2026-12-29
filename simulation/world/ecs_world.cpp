#include "simulation/world/ecs_world.hpp"

#include <algorithm>

namespace gs {

EcsWorld::EcsWorld(uint32_t deferred_recycle_commits)
    : deferred_recycle_commits_(deferred_recycle_commits) {
    // Reserve slot 0 as permanently invalid sentinel.
    slots_.push_back(EntitySlot{0, false});
}

uint64_t EcsWorld::QueueSpawn(const EntitySpawnSpec& spec) {
    PendingCommand cmd;
    cmd.type = CommandType::kSpawn;
    cmd.request_id = next_request_id_++;
    cmd.spawn_spec = spec;
    pending_commands_.push_back(std::move(cmd));
    return cmd.request_id;
}

void EcsWorld::QueueDestroy(EntityId entity) {
    PendingCommand cmd;
    cmd.type = CommandType::kDestroy;
    cmd.entity = entity;
    pending_commands_.push_back(std::move(cmd));
}

void EcsWorld::QueueTeleport(EntityId entity, const Transform3f& new_pose,
                             std::optional<Vec3f> new_velocity) {
    PendingCommand cmd;
    cmd.type = CommandType::kTeleport;
    cmd.entity = entity;
    cmd.teleport_pose = new_pose;
    cmd.teleport_velocity = new_velocity;
    pending_commands_.push_back(std::move(cmd));
}

void EcsWorld::FlushReadyRecycledSlots() {
    while (!pending_recycle_.empty() &&
           pending_recycle_.front().ready_at_commit_seq <= commit_seq_) {
        free_slots_.push_back(pending_recycle_.front().slot_id);
        pending_recycle_.pop_front();
    }
}

EntityId EcsWorld::AllocateEntity() {
    uint32_t slot_id = 0;
    if (!free_slots_.empty()) {
        slot_id = free_slots_.front();
        free_slots_.pop_front();
        slots_[slot_id].generation += 1;
        slots_[slot_id].alive = true;
    } else {
        slot_id = static_cast<uint32_t>(slots_.size());
        slots_.push_back(EntitySlot{1, true});
    }
    ++alive_count_;
    return EntityId{slot_id, slots_[slot_id].generation};
}

bool EcsWorld::DestroyEntityImmediate(EntityId entity) {
    if (!IsAlive(entity)) return false;

    slots_[entity.id].alive = false;
    --alive_count_;

    transforms_.Remove(entity);
    dynamics_.Remove(entity);
    controllers_.Remove(entity);
    collisions_.Remove(entity);
    meshes_.Remove(entity);
    materials_.Remove(entity);
    semantics_.Remove(entity);
    sensor_mounts_.Remove(entity);

    // Defer slot reuse so same-step commands never alias the destroyed slot.
    pending_recycle_.push_back(PendingRecycle{
        entity.id, commit_seq_ + static_cast<uint64_t>(deferred_recycle_commits_)});
    return true;
}

Stage08CommitReport EcsWorld::CommitStructuralChanges(ExecutionPhase current_phase,
                                                      RationalTime commit_time) {
    Stage08CommitReport report;
    report.commit_time = commit_time;

    if (current_phase != ExecutionPhase::k08_StructuralChanges) {
        report.status = SimErrorCode::kInvalidState;
        report.error = "Structural changes can only be committed during Stage 08 (k08_StructuralChanges)";
        return report;
    }

    ++commit_seq_;
    // Make slots whose deferred-recycle wait has elapsed available for this commit.
    FlushReadyRecycledSlots();

    std::vector<PendingCommand> commands = std::move(pending_commands_);
    pending_commands_.clear();

    bool any_change = false;

    for (const auto& cmd : commands) {
        switch (cmd.type) {
            case CommandType::kSpawn: {
                EntityId id = AllocateEntity();
                const auto& spec = cmd.spawn_spec;
                if (spec.transform) transforms_.Emplace(id, *spec.transform);
                if (spec.dynamics) dynamics_.Emplace(id, *spec.dynamics);
                if (spec.controller) controllers_.Emplace(id, *spec.controller);
                if (spec.collision) collisions_.Emplace(id, *spec.collision);
                if (spec.mesh) meshes_.Emplace(id, *spec.mesh);
                if (spec.material) materials_.Emplace(id, *spec.material);
                if (spec.semantic) semantics_.Emplace(id, *spec.semantic);
                if (spec.sensor_mount) sensor_mounts_.Emplace(id, *spec.sensor_mount);
                report.spawned.push_back(SpawnedEntityRecord{cmd.request_id, id});
                any_change = true;
                break;
            }
            case CommandType::kDestroy: {
                if (DestroyEntityImmediate(cmd.entity)) {
                    report.destroyed.push_back(cmd.entity);
                    any_change = true;
                }
                break;
            }
            case CommandType::kTeleport: {
                if (!IsAlive(cmd.entity)) break;
                TransformComponent* tf = transforms_.Get(cmd.entity);
                if (!tf) {
                    tf = &transforms_.Emplace(cmd.entity, TransformComponent{});
                }
                Transform3f old_pose = tf->pose;
                tf->pose = cmd.teleport_pose;
                bool vel_reset = false;
                if (cmd.teleport_velocity.has_value()) {
                    if (DynamicsComponent* dyn = dynamics_.Get(cmd.entity)) {
                        dyn->velocity = *cmd.teleport_velocity;
                        dyn->acceleration = Vec3f{};
                        vel_reset = true;
                    }
                }
                report.teleported.push_back(
                    TeleportedEntityRecord{cmd.entity, old_pose, cmd.teleport_pose, vel_reset});
                any_change = true;
                break;
            }
        }
    }

    if (any_change) {
        ++state_version_;
    }
    report.new_state_version = state_version_;
    return report;
}

bool EcsWorld::IsAlive(EntityId entity) const {
    if (!entity.IsValid() || entity.id >= slots_.size()) return false;
    const EntitySlot& slot = slots_[entity.id];
    return slot.alive && slot.generation == entity.generation;
}

uint32_t EcsWorld::CurrentGeneration(uint32_t slot_id) const {
    if (slot_id == 0 || slot_id >= slots_.size()) return 0;
    return slots_[slot_id].generation;
}

std::vector<EntityId> EcsWorld::AllAliveEntities() const {
    std::vector<EntityId> result;
    result.reserve(alive_count_);
    for (uint32_t i = 1; i < static_cast<uint32_t>(slots_.size()); ++i) {
        if (slots_[i].alive) {
            result.push_back(EntityId{i, slots_[i].generation});
        }
    }
    return result;
}

bool EcsWorld::UnloadMesh(EntityId entity) {
    if (!IsAlive(entity)) return false;
    return meshes_.Remove(entity);
}

bool EcsWorld::AttachMesh(EntityId entity, const MeshComponent& mesh) {
    if (!IsAlive(entity)) return false;
    meshes_.Emplace(entity, mesh);
    return true;
}

std::vector<EntityId> EcsWorld::QueryRenderables() const {
    return IntersectPools(transforms_, meshes_);
}

std::vector<EntityId> EcsWorld::QuerySteppable() const {
    return IntersectPools(dynamics_, controllers_);
}

std::vector<EntityId> EcsWorld::QueryDynamicBodies() const {
    return IntersectPools(transforms_, dynamics_);
}

std::vector<EntityId> EcsWorld::QueryColliders() const {
    return IntersectPools(transforms_, collisions_);
}

void EcsWorld::Reset() {
    commit_seq_ = 0;
    state_version_ = 0;
    next_request_id_ = 1;
    alive_count_ = 0;
    slots_.clear();
    slots_.push_back(EntitySlot{0, false});
    free_slots_.clear();
    pending_recycle_.clear();
    pending_commands_.clear();
    transforms_.Clear();
    dynamics_.Clear();
    controllers_.Clear();
    collisions_.Clear();
    meshes_.Clear();
    materials_.Clear();
    semantics_.Clear();
    sensor_mounts_.Clear();
}

}  // namespace gs
