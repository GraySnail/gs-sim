#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/assets/mesh_asset.hpp"
#include "engine/core/interfaces/sim_interfaces.hpp"
#include "engine/core/math/math_types.hpp"
#include "engine/core/types/common_types.hpp"
#include "engine/materials/material_database.hpp"
#include "engine/rhi/vulkan/vulkan_context.hpp"
#include "sensors/camera/distortion/ray_lut.hpp"
#include "sensors/camera/isp/pixel_format.hpp"
#include "sensors/camera/models/camera_models.hpp"

namespace gs {

// ---------------------------------------------------------------------------
// std430 GPU Buffer Layouts (verified against GLSL shaders)
// ---------------------------------------------------------------------------

struct alignas(16) GpuInstanceData {
    std::array<float, 16> model{};
    std::array<float, 16> prev_model{};
    std::array<uint32_t, 4> ids{};  // [entity_id, material_index, material_id, semantic_class_id]
};
static_assert(sizeof(GpuInstanceData) == 144, "GpuInstanceData std430 size mismatch");

struct alignas(16) GpuFisheyeObb {
    std::array<float, 16> world_to_local{};
    std::array<float, 16> local_to_world{};
    std::array<float, 4> local_min{};
    std::array<float, 4> local_max{};
    std::array<uint32_t, 4> ids{};  // [entity_id, material_index, material_id, semantic_class_id]
};
static_assert(sizeof(GpuFisheyeObb) == 176, "GpuFisheyeObb std430 size mismatch");

struct alignas(16) GpuMaterialData {
    std::array<float, 4> base_color_metallic{};  // rgb = base_color, w = metallic
    std::array<float, 4> roughness_clearcoat{};  // x = roughness, y = clearcoat, z = cc_rough, w = cc_ior
    std::array<float, 4> glass_params{};         // x = ior, y = transmission, z = absorption_inv_m, w = thickness_m
    std::array<float, 4> emissive_category{};    // rgb = emissive, w = float(category)
};
static_assert(sizeof(GpuMaterialData) == 64, "GpuMaterialData std430 size mismatch");

// ---------------------------------------------------------------------------
// MeshTable
// ---------------------------------------------------------------------------

struct MeshLodRange {
    uint32_t lod_level = 0;
    float max_screen_error_px = 1.0f;
    uint32_t index_offset = 0;
    uint32_t index_count = 0;
    int32_t vertex_offset = 0;
    uint32_t vertex_count = 0;
    uint32_t triangle_count = 0;
};

struct GpuMeshEntry {
    uint32_t mesh_id = 0;
    uint32_t version = 0;
    std::string asset_id;
    Aabb3f local_bounds{};
    std::vector<MeshLodRange> lod_ranges;
    std::vector<MeshVertex> vertices;
    std::vector<uint32_t> indices;
    VulkanBuffer vertex_buffer{};
    VulkanBuffer index_buffer{};
    uint64_t upload_count = 0;
    uint64_t blas_handle = 0;
};

class MeshTable {
public:
    bool RegisterOrUpdateMesh(const MeshAsset& asset,
                              VulkanContext* vk = nullptr,
                              std::string* error_out = nullptr);
    bool UploadPendingToGpu(VulkanContext& vk, std::string* error_out = nullptr);
    const GpuMeshEntry* Find(uint32_t mesh_id) const;
    uint64_t UploadCount(uint32_t mesh_id) const;
    size_t Count() const { return entries_.size(); }
    void DestroyGpuResources(VulkanContext& vk);

private:
    bool UploadEntry(GpuMeshEntry& entry, VulkanContext& vk, std::string* error_out);

    std::unordered_map<uint32_t, GpuMeshEntry> entries_;
    uint64_t next_blas_handle_ = 1;
};

// ---------------------------------------------------------------------------
// InstanceTable (stable EntityId + generation, dirty ranges, delayed reclaim)
// ---------------------------------------------------------------------------

namespace VisibilityCategory {
constexpr uint32_t kPrimary = 1u << 0;
constexpr uint32_t kShadow = 1u << 1;
constexpr uint32_t kReflection = 1u << 2;
constexpr uint32_t kRanging = 1u << 3;
constexpr uint32_t kAll = 0xFu;
}  // namespace VisibilityCategory

struct SceneInstanceRecord {
    uint32_t slot_index = 0;
    EntityId entity{};
    uint32_t mesh_id = 0;
    Transform3f transform{};
    Transform3f prev_transform{};
    bool has_prev_transform = false;
    Vec3f half_extents{1.0f, 1.0f, 1.0f};
    Aabb3f local_bounds{};
    Aabb3f world_bounds{};
    uint32_t semantic_class_id = 0;
    MaterialHandle material{};
    uint32_t material_table_index = 0;
    uint32_t visibility_mask = VisibilityCategory::kAll;
    bool alive = false;
    uint64_t retire_after_frame = 0;
};

struct DirtyRange {
    uint32_t start_slot = 0;
    uint32_t count = 0;
};

class InstanceTable {
public:
    explicit InstanceTable(uint64_t reclaim_delay_frames = 2)
        : reclaim_delay_frames_(reclaim_delay_frames) {}

    uint32_t UpsertInstance(const ActorSnapshot& actor,
                            const MeshTable& meshes,
                            uint32_t material_table_index,
                            uint32_t visibility_mask = VisibilityCategory::kAll);

    bool RemoveInstance(EntityId entity, uint64_t current_frame);
    uint32_t FlushReclamations(uint64_t completed_frame);

    void SyncFromSnapshot(const IWorldSnapshotView& snapshot,
                          uint64_t frame_index,
                          const MeshTable& meshes,
                          const class MaterialTable& materials);

    const SceneInstanceRecord* FindActive(EntityId entity) const;
    const SceneInstanceRecord* FindHistorical(EntityId entity) const;
    const std::vector<SceneInstanceRecord>& Slots() const { return slots_; }
    std::vector<uint32_t> ActiveSlotIndices() const;
    size_t ActiveCount() const { return active_entity_to_slot_.size(); }
    size_t PendingReclaimCount() const { return pending_reclaim_.size(); }

    std::vector<DirtyRange> ConsumeDirtyRanges();
    void Clear();

private:
    struct EntityIdHash {
        size_t operator()(const EntityId& e) const {
            return (static_cast<size_t>(e.id) << 32) ^ static_cast<size_t>(e.generation);
        }
    };

    static Aabb3f ComputeWorldBounds(const Aabb3f& local_bounds, const Transform3f& pose);
    void MarkSlotDirty(uint32_t slot);

    uint64_t reclaim_delay_frames_ = 2;
    std::vector<SceneInstanceRecord> slots_;
    std::vector<uint32_t> free_slots_;
    std::vector<std::pair<uint32_t, uint64_t>> pending_reclaim_;  // (slot_index, retire_after_frame)
    std::unordered_map<EntityId, uint32_t, EntityIdHash> active_entity_to_slot_;
    std::unordered_map<EntityId, SceneInstanceRecord, EntityIdHash> historical_records_;
    std::vector<bool> dirty_flags_;
};

// ---------------------------------------------------------------------------
// MaterialTable (versioned GPU optical parameters)
// ---------------------------------------------------------------------------

class MaterialTable {
public:
    MaterialTable();

    uint32_t RegisterMaterial(MaterialHandle handle,
                              const OpticalMaterialParams& params,
                              MaterialCategory category = MaterialCategory::kBuilding);

    void SyncFromDatabase(const MaterialDatabase& db,
                          const std::vector<MaterialHandle>& handles,
                          const DynamicSurfaceState& surface_state,
                          uint32_t table_version);

    uint32_t FindIndex(MaterialHandle handle) const;
    const std::vector<GpuMaterialData>& Entries() const { return current_entries_; }
    uint32_t CurrentVersion() const { return current_version_; }
    const std::vector<GpuMaterialData>* ResolveVersion(uint32_t version) const;
    bool ConsumeDirty();

private:
    struct HandleHash {
        size_t operator()(const MaterialHandle& h) const {
            return (static_cast<size_t>(h.material_id) << 32) ^ static_cast<size_t>(h.version);
        }
    };
    struct HandleEq {
        bool operator()(const MaterialHandle& a, const MaterialHandle& b) const {
            return a.material_id == b.material_id && a.version == b.version;
        }
    };

    uint32_t current_version_ = 1;
    std::vector<GpuMaterialData> current_entries_;
    std::unordered_map<MaterialHandle, uint32_t, HandleHash, HandleEq> handle_to_index_;
    std::unordered_map<uint32_t, std::vector<GpuMaterialData>> versioned_snapshots_;
    bool dirty_ = true;
};

// ---------------------------------------------------------------------------
// ViewTable (extrinsics, projection / ray LUT, per-view isolated temporal key)
// ---------------------------------------------------------------------------

enum class CameraProjectionKind : uint8_t {
    kPerspective = 0,
    kFisheye = 1,
};

struct ViewHistoryKey {
    RunBatchId run_batch = 1;
    std::string camera_id;
    uint32_t calibration_version = 1;
    uint32_t width = 0;
    uint32_t height = 0;

    bool operator==(const ViewHistoryKey& o) const {
        return run_batch == o.run_batch &&
               camera_id == o.camera_id &&
               calibration_version == o.calibration_version &&
               width == o.width &&
               height == o.height;
    }
};

struct ViewHistoryKeyHash {
    size_t operator()(const ViewHistoryKey& k) const {
        size_t h = std::hash<uint64_t>{}(k.run_batch);
        h ^= std::hash<std::string>{}(k.camera_id) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<uint32_t>{}(k.calibration_version) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<uint32_t>{}(k.width) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<uint32_t>{}(k.height) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

struct ViewDescriptor {
    uint32_t view_index = 0;
    std::string camera_id;
    RunBatchId run_batch = 1;
    uint32_t calibration_version = 1;
    CameraProjectionKind projection_kind = CameraProjectionKind::kPerspective;

    // Extrinsics: T_world_cam (transforms camera optical frame points/dirs into world ENU).
    Transform3f t_world_cam{};
    Transform3f prev_t_world_cam{};
    bool has_prev_pose = false;

    CameraIntrinsics intrinsics{320, 180, 240.0f, 240.0f, 159.5f, 89.5f, 0.0f};
    float z_near = 0.2f;
    float z_far = 500.0f;
    float max_fov_rad = 190.0f * kPiF / 180.0f;  // Used by fisheye culling & raycast

    // Optional precomputed FP32 camera-frame RayDirectionLut (required for fisheye rendering).
    std::shared_ptr<const RayDirectionLut> ray_lut;

    RationalTime sample_time{};
    PixelFormat output_format = PixelFormat::kRGB24;
    IspParams isp_params{};

    Mat4f ViewMatrix() const { return t_world_cam.Inverse().ToMatrix(); }
    Mat4f PrevViewMatrix() const { return prev_t_world_cam.Inverse().ToMatrix(); }
    Mat4f ProjMatrix() const {
        return Mat4f::PerspectiveVulkan(
            intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy,
            static_cast<float>(intrinsics.width), static_cast<float>(intrinsics.height),
            z_near, z_far);
    }
    ViewHistoryKey HistoryKey() const {
        return {run_batch, camera_id, calibration_version, intrinsics.width, intrinsics.height};
    }
};

class ViewTable {
public:
    void UpdateViews(std::vector<ViewDescriptor> views);
    void CommitCurrentPosesAsHistory();
    void InvalidateHistory(const std::string& camera_id = "");
    void ShiftHistoryOrigin(const Vec3f& delta_origin_m);

    const std::vector<ViewDescriptor>& Views() const { return views_; }
    size_t Count() const { return views_.size(); }

private:
    std::vector<ViewDescriptor> views_;
    std::unordered_map<ViewHistoryKey, Transform3f, ViewHistoryKeyHash> prev_poses_;
};

// ---------------------------------------------------------------------------
// GpuScene aggregate (owns tables + Vulkan SSBO mirrors)
// ---------------------------------------------------------------------------

class GpuScene {
public:
    MeshTable& Meshes() { return meshes_; }
    const MeshTable& Meshes() const { return meshes_; }

    InstanceTable& Instances() { return instances_; }
    const InstanceTable& Instances() const { return instances_; }

    MaterialTable& Materials() { return materials_; }
    const MaterialTable& Materials() const { return materials_; }

    ViewTable& Views() { return views_; }
    const ViewTable& Views() const { return views_; }

    bool UploadToGpu(VulkanContext& vk, std::string* error_out = nullptr);
    void DestroyGpuResources(VulkanContext& vk);

    const VulkanBuffer& InstanceBuffer() const { return instance_ssbo_; }
    const VulkanBuffer& FisheyeObbBuffer() const { return fisheye_obb_ssbo_; }
    const VulkanBuffer& MaterialBuffer() const { return material_ssbo_; }
    uint32_t ActiveFisheyeObbCount() const { return active_fisheye_obb_count_; }

private:
    MeshTable meshes_;
    InstanceTable instances_;
    MaterialTable materials_;
    ViewTable views_;

    VulkanBuffer instance_ssbo_{};
    VulkanBuffer fisheye_obb_ssbo_{};
    VulkanBuffer material_ssbo_{};
    uint32_t active_fisheye_obb_count_ = 0;
};

}  // namespace gs
