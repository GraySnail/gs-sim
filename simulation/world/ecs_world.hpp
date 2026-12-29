#pragma once

#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/core/math/math_types.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"
#include "simulation/collision/collision_proxy.hpp"

namespace gs {

// ---------------------------------------------------------------------------
// Core ECS Components
// ---------------------------------------------------------------------------

struct TransformComponent {
    Transform3f pose = Transform3f::Identity();
    Vec3f scale{1.0f, 1.0f, 1.0f};
};

struct DynamicsComponent {
    Vec3f velocity{};
    Vec3f acceleration{};
    Vec3f angular_velocity{};
    float mass_kg = 1500.0f;
    float steering_angle_rad = 0.0f;
    float cumulative_wheel_angle_rad = 0.0f;
    bool is_static = false;
    bool is_ego = false;
};

struct ControllerComponent {
    std::string controller_type = "none";
    std::string active_source;
    uint32_t authority_generation = 1;
    uint32_t lighting_mask = 0;
    GearRequest gear = GearRequest::kPark;
    bool parking_brake_engaged = false;
    bool enabled = true;
};

struct CollisionComponent {
    Vec3f half_extents{2.25f, 0.95f, 0.75f};
    uint32_t collision_layer = CollisionLayer::kVehicleBody;
    uint32_t collision_mask = CollisionLayer::kAll;
    CollisionPolicy default_policy = CollisionPolicy::kTwoWayResponse;
    bool enabled = true;
};

struct MeshComponent {
    uint32_t mesh_id = 0;
    uint32_t lod_level = 0;
    bool visible = true;
};

struct MaterialComponent {
    MaterialHandle material{};
};

struct SemanticComponent {
    uint32_t semantic_class_id = 0;
    std::string name;
    std::string role;
};

struct SensorMountSpec {
    std::string sensor_id;
    std::string frame_name;
    Transform3f t_entity_sensor = Transform3f::Identity();
};

struct SensorMountComponent {
    std::vector<SensorMountSpec> mounts;
};

// ---------------------------------------------------------------------------
// Compact, Generation-Safe Component Pool
// ---------------------------------------------------------------------------

template <typename T>
class ComponentPool {
public:
    bool Has(EntityId id) const {
        if (!id.IsValid() || id.id >= slot_to_dense_.size()) return false;
        uint32_t dense_idx = slot_to_dense_[id.id];
        if (dense_idx == kInvalidIndex) return false;
        return entities_[dense_idx] == id;
    }

    T* Get(EntityId id) {
        if (!id.IsValid() || id.id >= slot_to_dense_.size()) return nullptr;
        uint32_t dense_idx = slot_to_dense_[id.id];
        if (dense_idx == kInvalidIndex || entities_[dense_idx] != id) return nullptr;
        return &data_[dense_idx];
    }

    const T* Get(EntityId id) const {
        if (!id.IsValid() || id.id >= slot_to_dense_.size()) return nullptr;
        uint32_t dense_idx = slot_to_dense_[id.id];
        if (dense_idx == kInvalidIndex || entities_[dense_idx] != id) return nullptr;
        return &data_[dense_idx];
    }

    T& Emplace(EntityId id, T value) {
        if (id.id >= slot_to_dense_.size()) {
            slot_to_dense_.resize(static_cast<size_t>(id.id) + 1, kInvalidIndex);
        }
        uint32_t dense_idx = slot_to_dense_[id.id];
        if (dense_idx != kInvalidIndex) {
            entities_[dense_idx] = id;
            data_[dense_idx] = std::move(value);
            return data_[dense_idx];
        }
        uint32_t new_idx = static_cast<uint32_t>(data_.size());
        slot_to_dense_[id.id] = new_idx;
        entities_.push_back(id);
        data_.push_back(std::move(value));
        return data_.back();
    }

    bool Remove(EntityId id) {
        if (!id.IsValid() || id.id >= slot_to_dense_.size()) return false;
        uint32_t dense_idx = slot_to_dense_[id.id];
        if (dense_idx == kInvalidIndex || entities_[dense_idx] != id) return false;

        uint32_t last_idx = static_cast<uint32_t>(data_.size() - 1);
        if (dense_idx != last_idx) {
            entities_[dense_idx] = entities_[last_idx];
            data_[dense_idx] = std::move(data_[last_idx]);
            slot_to_dense_[entities_[dense_idx].id] = dense_idx;
        }
        entities_.pop_back();
        data_.pop_back();
        slot_to_dense_[id.id] = kInvalidIndex;
        return true;
    }

    void Clear() {
        slot_to_dense_.clear();
        entities_.clear();
        data_.clear();
    }

    size_t Size() const { return data_.size(); }
    const std::vector<EntityId>& Entities() const { return entities_; }
    const std::vector<T>& Data() const { return data_; }
    std::vector<T>& MutableData() { return data_; }

private:
    static constexpr uint32_t kInvalidIndex = 0xFFFFFFFFu;
    std::vector<uint32_t> slot_to_dense_;
    std::vector<EntityId> entities_;
    std::vector<T> data_;
};

// ---------------------------------------------------------------------------
// Structural Command Buffer (Committed Strictly at Stage 08)
// ---------------------------------------------------------------------------

struct EntitySpawnSpec {
    std::optional<TransformComponent> transform;
    std::optional<DynamicsComponent> dynamics;
    std::optional<ControllerComponent> controller;
    std::optional<CollisionComponent> collision;
    std::optional<MeshComponent> mesh;
    std::optional<MaterialComponent> material;
    std::optional<SemanticComponent> semantic;
    std::optional<SensorMountComponent> sensor_mount;
};

struct SpawnedEntityRecord {
    uint64_t request_id = 0;
    EntityId entity{};
};

struct TeleportedEntityRecord {
    EntityId entity{};
    Transform3f old_pose{};
    Transform3f new_pose{};
    bool velocity_reset = false;
};

struct Stage08CommitReport {
    SimErrorCode status = SimErrorCode::kOk;
    std::string error;
    RationalTime commit_time{};
    uint64_t new_state_version = 0;
    std::vector<SpawnedEntityRecord> spawned;
    std::vector<EntityId> destroyed;
    std::vector<TeleportedEntityRecord> teleported;
};

// ---------------------------------------------------------------------------
// EcsWorld
// ---------------------------------------------------------------------------

class EcsWorld {
public:
    explicit EcsWorld(uint32_t deferred_recycle_commits = 1);

    // Queue structural changes (applied only when CommitStage08 is invoked at k08_StructuralChanges).
    uint64_t QueueSpawn(const EntitySpawnSpec& spec);
    void QueueDestroy(EntityId entity);
    void QueueTeleport(EntityId entity, const Transform3f& new_pose,
                       std::optional<Vec3f> new_velocity = std::nullopt);

    size_t PendingCommandCount() const { return pending_commands_.size(); }
    void ClearPendingCommands() { pending_commands_.clear(); }

    // Commit all queued structural changes strictly at Stage 08.
    Stage08CommitReport CommitStructuralChanges(ExecutionPhase current_phase,
                                                RationalTime commit_time);

    // Direct entity liveness & metadata queries.
    bool IsAlive(EntityId entity) const;
    uint32_t CurrentGeneration(uint32_t slot_id) const;
    size_t AliveEntityCount() const { return alive_count_; }
    uint64_t StateVersion() const { return state_version_; }
    std::vector<EntityId> AllAliveEntities() const;

    // Component pools (read/write access for simulation subsystems).
    ComponentPool<TransformComponent>& Transforms() { return transforms_; }
    const ComponentPool<TransformComponent>& Transforms() const { return transforms_; }

    ComponentPool<DynamicsComponent>& Dynamics() { return dynamics_; }
    const ComponentPool<DynamicsComponent>& Dynamics() const { return dynamics_; }

    ComponentPool<ControllerComponent>& Controllers() { return controllers_; }
    const ComponentPool<ControllerComponent>& Controllers() const { return controllers_; }

    ComponentPool<CollisionComponent>& Collisions() { return collisions_; }
    const ComponentPool<CollisionComponent>& Collisions() const { return collisions_; }

    ComponentPool<MeshComponent>& Meshes() { return meshes_; }
    const ComponentPool<MeshComponent>& Meshes() const { return meshes_; }

    ComponentPool<MaterialComponent>& Materials() { return materials_; }
    const ComponentPool<MaterialComponent>& Materials() const { return materials_; }

    ComponentPool<SemanticComponent>& Semantics() { return semantics_; }
    const ComponentPool<SemanticComponent>& Semantics() const { return semantics_; }

    ComponentPool<SensorMountComponent>& SensorMounts() { return sensor_mounts_; }
    const ComponentPool<SensorMountComponent>& SensorMounts() const { return sensor_mounts_; }

    // Component attachment/removal helpers (e.g., unloading Mesh does not affect Dynamics/Controller).
    bool UnloadMesh(EntityId entity);
    bool AttachMesh(EntityId entity, const MeshComponent& mesh);

    // Deterministic query intersection helpers (returned sorted by EntityId).
    std::vector<EntityId> QueryRenderables() const;      // Transform + Mesh (visible or all)
    std::vector<EntityId> QuerySteppable() const;        // Dynamics + Controller
    std::vector<EntityId> QueryDynamicBodies() const;    // Transform + Dynamics
    std::vector<EntityId> QueryColliders() const;        // Transform + Collision

    // Generic 2-pool intersection returning deterministically sorted EntityIds.
    template <typename PoolA, typename PoolB>
    std::vector<EntityId> IntersectPools(const PoolA& a, const PoolB& b) const {
        std::vector<EntityId> result;
        const bool a_smaller = a.Size() <= b.Size();
        const auto& driver = a_smaller ? a.Entities() : b.Entities();
        result.reserve(driver.size());
        for (const EntityId& id : driver) {
            if (!IsAlive(id)) continue;
            if (a_smaller ? b.Has(id) : a.Has(id)) {
                result.push_back(id);
            }
        }
        std::sort(result.begin(), result.end());
        return result;
    }

    void Reset();

private:
    enum class CommandType : uint8_t {
        kSpawn = 0,
        kDestroy = 1,
        kTeleport = 2,
    };

    struct PendingCommand {
        CommandType type = CommandType::kSpawn;
        uint64_t request_id = 0;
        EntityId entity{};
        EntitySpawnSpec spawn_spec{};
        Transform3f teleport_pose{};
        std::optional<Vec3f> teleport_velocity;
    };

    struct EntitySlot {
        uint32_t generation = 0;
        bool alive = false;
    };

    struct PendingRecycle {
        uint32_t slot_id = 0;
        uint64_t ready_at_commit_seq = 0;
    };

    EntityId AllocateEntity();
    bool DestroyEntityImmediate(EntityId entity);
    void FlushReadyRecycledSlots();

    uint32_t deferred_recycle_commits_ = 1;
    uint64_t commit_seq_ = 0;
    uint64_t state_version_ = 0;
    uint64_t next_request_id_ = 1;
    size_t alive_count_ = 0;

    // 1-indexed slots (slot 0 unused so EntityId{0, *} is always invalid).
    std::vector<EntitySlot> slots_;
    std::deque<uint32_t> free_slots_;
    std::deque<PendingRecycle> pending_recycle_;
    std::vector<PendingCommand> pending_commands_;

    ComponentPool<TransformComponent> transforms_;
    ComponentPool<DynamicsComponent> dynamics_;
    ComponentPool<ControllerComponent> controllers_;
    ComponentPool<CollisionComponent> collisions_;
    ComponentPool<MeshComponent> meshes_;
    ComponentPool<MaterialComponent> materials_;
    ComponentPool<SemanticComponent> semantics_;
    ComponentPool<SensorMountComponent> sensor_mounts_;
};

}  // namespace gs
