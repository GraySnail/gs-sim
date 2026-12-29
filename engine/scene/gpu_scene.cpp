#include "engine/scene/gpu_scene.hpp"

#include <algorithm>
#include <cstring>
#include <unordered_set>

namespace gs {

// ---------------------------------------------------------------------------
// MeshTable
// ---------------------------------------------------------------------------

bool MeshTable::RegisterOrUpdateMesh(const MeshAsset& asset,
                                     VulkanContext* vk,
                                     std::string* error_out) {
    if (asset.mesh_id == 0) {
        if (error_out) *error_out = "MeshAsset has invalid mesh_id == 0";
        return false;
    }

    auto it = entries_.find(asset.mesh_id);
    if (it != entries_.end() && it->second.version == asset.version &&
        it->second.upload_count > 0) {
        // Already registered and uploaded at this exact version — do NOT re-upload static mesh!
        return true;
    }

    GpuMeshEntry entry{};
    if (it != entries_.end()) {
        // Destroy stale GPU buffers if updating to a newer version.
        if (vk != nullptr) {
            vk->DestroyBuffer(it->second.vertex_buffer);
            vk->DestroyBuffer(it->second.index_buffer);
        }
        entry.upload_count = it->second.upload_count;
        entry.blas_handle = it->second.blas_handle;
    } else {
        entry.blas_handle = next_blas_handle_++;
    }

    entry.mesh_id = asset.mesh_id;
    entry.version = asset.version;
    entry.asset_id = asset.asset_id;
    entry.local_bounds = {};

    if (!asset.visual_lods.empty()) {
        for (const auto& lod : asset.visual_lods) {
            MeshLodRange range{};
            range.lod_level = lod.lod_level;
            range.max_screen_error_px = lod.max_screen_error_px;
            range.vertex_offset = static_cast<int32_t>(entry.vertices.size());
            range.vertex_count = static_cast<uint32_t>(lod.geometry.vertices.size());
            range.index_offset = static_cast<uint32_t>(entry.indices.size());
            range.index_count = static_cast<uint32_t>(lod.geometry.indices.size());
            range.triangle_count = static_cast<uint32_t>(lod.geometry.TriangleCount());

            entry.vertices.insert(entry.vertices.end(),
                                  lod.geometry.vertices.begin(),
                                  lod.geometry.vertices.end());
            entry.indices.insert(entry.indices.end(),
                                 lod.geometry.indices.begin(),
                                 lod.geometry.indices.end());
            entry.lod_ranges.push_back(range);

            if (lod.geometry.bounds.IsValid()) {
                entry.local_bounds.Expand(lod.geometry.bounds);
            } else {
                for (const auto& v : lod.geometry.vertices) {
                    entry.local_bounds.Expand(v.position);
                }
            }
        }
    } else if (!asset.ranging_proxy.vertices.empty()) {
        MeshLodRange range{};
        range.lod_level = 0;
        range.max_screen_error_px = 1.0f;
        range.vertex_offset = 0;
        range.vertex_count = static_cast<uint32_t>(asset.ranging_proxy.vertices.size());
        range.index_offset = 0;
        range.index_count = static_cast<uint32_t>(asset.ranging_proxy.indices.size());
        range.triangle_count = static_cast<uint32_t>(asset.ranging_proxy.TriangleCount());
        entry.vertices = asset.ranging_proxy.vertices;
        entry.indices = asset.ranging_proxy.indices;
        entry.lod_ranges.push_back(range);
        entry.local_bounds = asset.ranging_proxy.bounds;
    } else {
        if (error_out) *error_out = "MeshAsset has no visual LODs or geometry";
        return false;
    }

    if (!entry.local_bounds.IsValid()) {
        for (const auto& v : entry.vertices) {
            entry.local_bounds.Expand(v.position);
        }
    }

    if (vk != nullptr && vk->IsInitialized()) {
        if (!UploadEntry(entry, *vk, error_out)) {
            return false;
        }
    }

    entries_[asset.mesh_id] = std::move(entry);
    return true;
}

bool MeshTable::UploadEntry(GpuMeshEntry& entry, VulkanContext& vk, std::string* error_out) {
    if (entry.vertices.empty() || entry.indices.empty()) {
        if (error_out) *error_out = "Cannot upload empty mesh geometry";
        return false;
    }

    VkDeviceSize vb_bytes = entry.vertices.size() * sizeof(MeshVertex);
    VkDeviceSize ib_bytes = entry.indices.size() * sizeof(uint32_t);

    if (!vk.CreateBuffer(vb_bytes,
                         VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         VramCategory::kMeshes,
                         entry.vertex_buffer,
                         error_out)) {
        return false;
    }
    std::memcpy(entry.vertex_buffer.mapped, entry.vertices.data(), vb_bytes);

    if (!vk.CreateBuffer(ib_bytes,
                         VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         VramCategory::kMeshes,
                         entry.index_buffer,
                         error_out)) {
        vk.DestroyBuffer(entry.vertex_buffer);
        return false;
    }
    std::memcpy(entry.index_buffer.mapped, entry.indices.data(), ib_bytes);

    entry.upload_count++;
    return true;
}

bool MeshTable::UploadPendingToGpu(VulkanContext& vk, std::string* error_out) {
    for (auto& kv : entries_) {
        auto& entry = kv.second;
        if (!entry.vertex_buffer.IsValid() || !entry.index_buffer.IsValid()) {
            if (!UploadEntry(entry, vk, error_out)) {
                return false;
            }
        }
    }
    return true;
}

const GpuMeshEntry* MeshTable::Find(uint32_t mesh_id) const {
    auto it = entries_.find(mesh_id);
    return it == entries_.end() ? nullptr : &it->second;
}

uint64_t MeshTable::UploadCount(uint32_t mesh_id) const {
    auto it = entries_.find(mesh_id);
    return it == entries_.end() ? 0 : it->second.upload_count;
}

void MeshTable::DestroyGpuResources(VulkanContext& vk) {
    for (auto& kv : entries_) {
        vk.DestroyBuffer(kv.second.vertex_buffer);
        vk.DestroyBuffer(kv.second.index_buffer);
    }
}

// ---------------------------------------------------------------------------
// InstanceTable
// ---------------------------------------------------------------------------

Aabb3f InstanceTable::ComputeWorldBounds(const Aabb3f& local_bounds, const Transform3f& pose) {
    Aabb3f world{};
    if (!local_bounds.IsValid()) {
        world.Expand(pose.translation);
        return world;
    }
    const Vec3f& mn = local_bounds.min;
    const Vec3f& mx = local_bounds.max;
    std::array<Vec3f, 8> corners = {
        Vec3f{mn.x, mn.y, mn.z}, Vec3f{mx.x, mn.y, mn.z},
        Vec3f{mn.x, mx.y, mn.z}, Vec3f{mx.x, mx.y, mn.z},
        Vec3f{mn.x, mn.y, mx.z}, Vec3f{mx.x, mn.y, mx.z},
        Vec3f{mn.x, mx.y, mx.z}, Vec3f{mx.x, mx.y, mx.z},
    };
    for (const auto& c : corners) {
        world.Expand(pose.TransformPoint(c));
    }
    return world;
}

void InstanceTable::MarkSlotDirty(uint32_t slot) {
    if (slot >= dirty_flags_.size()) {
        dirty_flags_.resize(slot + 1, false);
    }
    dirty_flags_[slot] = true;
}

uint32_t InstanceTable::UpsertInstance(const ActorSnapshot& actor,
                                       const MeshTable& meshes,
                                       uint32_t material_table_index,
                                       uint32_t visibility_mask) {
    Aabb3f local_bounds{};
    if (const GpuMeshEntry* mesh = meshes.Find(actor.mesh_id)) {
        local_bounds = mesh->local_bounds;
    }
    if (!local_bounds.IsValid()) {
        local_bounds.min = -actor.half_extents;
        local_bounds.max = actor.half_extents;
    }

    auto it = active_entity_to_slot_.find(actor.entity);
    uint32_t slot = 0;
    if (it != active_entity_to_slot_.end()) {
        slot = it->second;
        auto& rec = slots_[slot];
        rec.prev_transform = rec.transform;
        rec.has_prev_transform = true;
        rec.mesh_id = actor.mesh_id;
        rec.transform = actor.pose;
        rec.half_extents = actor.half_extents;
        rec.local_bounds = local_bounds;
        rec.world_bounds = ComputeWorldBounds(local_bounds, actor.pose);
        rec.semantic_class_id = actor.semantic_class_id;
        rec.material = actor.material;
        rec.material_table_index = material_table_index;
        rec.visibility_mask = visibility_mask;
        rec.alive = true;
        historical_records_[actor.entity] = rec;
        MarkSlotDirty(slot);
        return slot;
    }

    if (!free_slots_.empty()) {
        slot = free_slots_.back();
        free_slots_.pop_back();
    } else {
        slot = static_cast<uint32_t>(slots_.size());
        slots_.emplace_back();
    }

    SceneInstanceRecord rec{};
    rec.slot_index = slot;
    rec.entity = actor.entity;
    rec.mesh_id = actor.mesh_id;
    rec.transform = actor.pose;
    rec.prev_transform = actor.pose;
    rec.has_prev_transform = false;
    rec.half_extents = actor.half_extents;
    rec.local_bounds = local_bounds;
    rec.world_bounds = ComputeWorldBounds(local_bounds, actor.pose);
    rec.semantic_class_id = actor.semantic_class_id;
    rec.material = actor.material;
    rec.material_table_index = material_table_index;
    rec.visibility_mask = visibility_mask;
    rec.alive = true;

    slots_[slot] = rec;
    active_entity_to_slot_[actor.entity] = slot;
    historical_records_[actor.entity] = rec;
    MarkSlotDirty(slot);
    return slot;
}

bool InstanceTable::RemoveInstance(EntityId entity, uint64_t current_frame) {
    auto it = active_entity_to_slot_.find(entity);
    if (it == active_entity_to_slot_.end()) {
        return false;
    }
    uint32_t slot = it->second;
    active_entity_to_slot_.erase(it);

    auto& rec = slots_[slot];
    rec.alive = false;
    rec.retire_after_frame = current_frame + reclaim_delay_frames_;
    // Preserve last known record in historical_records_ for generation-safe replay lookups.
    historical_records_[entity] = rec;
    pending_reclaim_.emplace_back(slot, rec.retire_after_frame);
    MarkSlotDirty(slot);
    return true;
}

uint32_t InstanceTable::FlushReclamations(uint64_t completed_frame) {
    uint32_t reclaimed = 0;
    auto it = pending_reclaim_.begin();
    while (it != pending_reclaim_.end()) {
        if (completed_frame >= it->second) {
            free_slots_.push_back(it->first);
            it = pending_reclaim_.erase(it);
            ++reclaimed;
        } else {
            ++it;
        }
    }
    return reclaimed;
}

void InstanceTable::SyncFromSnapshot(const IWorldSnapshotView& snapshot,
                                     uint64_t frame_index,
                                     const MeshTable& meshes,
                                     const MaterialTable& materials) {
    FlushReclamations(frame_index);

    std::unordered_set<EntityId, EntityIdHash> present;
    for (const auto& actor : snapshot.Actors()) {
        if (!actor.valid || !actor.entity.IsValid()) continue;
        present.insert(actor.entity);
        uint32_t mat_idx = materials.FindIndex(actor.material);
        UpsertInstance(actor, meshes, mat_idx, VisibilityCategory::kAll);
    }

    // Retire instances that disappeared from the authoritative snapshot.
    std::vector<EntityId> to_remove;
    for (const auto& kv : active_entity_to_slot_) {
        if (present.find(kv.first) == present.end()) {
            to_remove.push_back(kv.first);
        }
    }
    for (const auto& eid : to_remove) {
        RemoveInstance(eid, frame_index);
    }
}

const SceneInstanceRecord* InstanceTable::FindActive(EntityId entity) const {
    auto it = active_entity_to_slot_.find(entity);
    if (it == active_entity_to_slot_.end()) return nullptr;
    return &slots_[it->second];
}

const SceneInstanceRecord* InstanceTable::FindHistorical(EntityId entity) const {
    auto it = historical_records_.find(entity);
    if (it == historical_records_.end()) return nullptr;
    return &it->second;
}

std::vector<uint32_t> InstanceTable::ActiveSlotIndices() const {
    std::vector<uint32_t> out;
    out.reserve(active_entity_to_slot_.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(slots_.size()); ++i) {
        if (slots_[i].alive) {
            out.push_back(i);
        }
    }
    return out;
}

std::vector<DirtyRange> InstanceTable::ConsumeDirtyRanges() {
    std::vector<DirtyRange> ranges;
    uint32_t n = static_cast<uint32_t>(dirty_flags_.size());
    uint32_t i = 0;
    while (i < n) {
        if (!dirty_flags_[i]) {
            ++i;
            continue;
        }
        uint32_t start = i;
        while (i < n && dirty_flags_[i]) {
            dirty_flags_[i] = false;
            ++i;
        }
        ranges.push_back({start, i - start});
    }
    return ranges;
}

void InstanceTable::Clear() {
    slots_.clear();
    free_slots_.clear();
    pending_reclaim_.clear();
    active_entity_to_slot_.clear();
    historical_records_.clear();
    dirty_flags_.clear();
}

// ---------------------------------------------------------------------------
// MaterialTable
// ---------------------------------------------------------------------------

MaterialTable::MaterialTable() {
    // Index 0 is a safe default neutral gray matte fallback material.
    GpuMaterialData fallback{};
    fallback.base_color_metallic = {0.5f, 0.5f, 0.5f, 0.0f};
    fallback.roughness_clearcoat = {0.6f, 0.0f, 0.1f, 1.5f};
    fallback.glass_params = {1.5f, 0.0f, 0.0f, 0.005f};
    fallback.emissive_category = {0.0f, 0.0f, 0.0f, 0.0f};
    current_entries_.push_back(fallback);
    versioned_snapshots_[current_version_] = current_entries_;
    dirty_ = true;
}

uint32_t MaterialTable::RegisterMaterial(MaterialHandle handle,
                                         const OpticalMaterialParams& params,
                                         MaterialCategory category) {
    GpuMaterialData gpu{};
    gpu.base_color_metallic = {params.base_color.x, params.base_color.y, params.base_color.z,
                               params.metallic};
    gpu.roughness_clearcoat = {params.roughness, params.clearcoat, params.clearcoat_roughness,
                               params.clearcoat_ior};
    gpu.glass_params = {params.ior, params.transmission, params.absorption_coeff_inv_m,
                        params.thickness_m > 0.0f ? params.thickness_m : 0.005f};
    gpu.emissive_category = {params.emissive.x, params.emissive.y, params.emissive.z,
                             static_cast<float>(static_cast<uint8_t>(category))};

    auto it = handle_to_index_.find(handle);
    if (it != handle_to_index_.end()) {
        current_entries_[it->second] = gpu;
        versioned_snapshots_[current_version_] = current_entries_;
        dirty_ = true;
        return it->second;
    }

    uint32_t idx = static_cast<uint32_t>(current_entries_.size());
    current_entries_.push_back(gpu);
    handle_to_index_[handle] = idx;
    versioned_snapshots_[current_version_] = current_entries_;
    dirty_ = true;
    return idx;
}

void MaterialTable::SyncFromDatabase(const MaterialDatabase& db,
                                     const std::vector<MaterialHandle>& handles,
                                     const DynamicSurfaceState& surface_state,
                                     uint32_t table_version) {
    current_version_ = std::max(table_version, 1u);
    MaterialQuery opt_query{};
    opt_query.domain = MaterialDomain::kOptical;
    opt_query.incidence_angle_rad = 0.0f;
    for (const auto& h : handles) {
        if (!h.IsValid()) continue;
        auto resolved = db.Resolve(h, MaterialDomain::kOptical);
        if (resolved.valid && resolved.record != nullptr) {
            OpticalMaterialParams effective = resolved.record->optical;
            MaterialEvalResult eval = db.Evaluate(h, surface_state, opt_query);
            if (eval.valid) {
                effective.base_color = eval.base_color;
                effective.metallic = eval.metallic;
                effective.roughness = eval.roughness;
                effective.clearcoat = eval.clearcoat;
                effective.clearcoat_roughness = eval.clearcoat_roughness;
                effective.ior = eval.ior;
                effective.transmission = eval.transmission;
            }
            RegisterMaterial(h, effective, resolved.header.category);
        }
    }
    versioned_snapshots_[current_version_] = current_entries_;
}

uint32_t MaterialTable::FindIndex(MaterialHandle handle) const {
    auto it = handle_to_index_.find(handle);
    if (it != handle_to_index_.end()) return it->second;
    // Fallback: match by material_id with latest registered handle if exact version absent.
    for (const auto& kv : handle_to_index_) {
        if (kv.first.material_id == handle.material_id) {
            return kv.second;
        }
    }
    return 0;  // Default neutral material.
}

const std::vector<GpuMaterialData>* MaterialTable::ResolveVersion(uint32_t version) const {
    auto it = versioned_snapshots_.find(version);
    return it == versioned_snapshots_.end() ? nullptr : &it->second;
}

bool MaterialTable::ConsumeDirty() {
    bool was = dirty_;
    dirty_ = false;
    return was;
}

// ---------------------------------------------------------------------------
// ViewTable
// ---------------------------------------------------------------------------

void ViewTable::UpdateViews(std::vector<ViewDescriptor> views) {
    views_ = std::move(views);
    for (uint32_t i = 0; i < static_cast<uint32_t>(views_.size()); ++i) {
        views_[i].view_index = i;
        auto key = views_[i].HistoryKey();
        auto it = prev_poses_.find(key);
        if (it != prev_poses_.end()) {
            views_[i].prev_t_world_cam = it->second;
            views_[i].has_prev_pose = true;
        } else {
            views_[i].prev_t_world_cam = views_[i].t_world_cam;
            views_[i].has_prev_pose = false;
        }
    }
}

void ViewTable::CommitCurrentPosesAsHistory() {
    for (const auto& v : views_) {
        prev_poses_[v.HistoryKey()] = v.t_world_cam;
    }
}

void ViewTable::InvalidateHistory(const std::string& camera_id) {
    if (camera_id.empty()) {
        prev_poses_.clear();
        for (auto& v : views_) {
            v.has_prev_pose = false;
            v.prev_t_world_cam = v.t_world_cam;
        }
        return;
    }
    for (auto it = prev_poses_.begin(); it != prev_poses_.end();) {
        if (it->first.camera_id == camera_id) {
            it = prev_poses_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto& v : views_) {
        if (v.camera_id == camera_id) {
            v.has_prev_pose = false;
            v.prev_t_world_cam = v.t_world_cam;
        }
    }
}

void ViewTable::ShiftHistoryOrigin(const Vec3f& delta_origin_m) {
    for (auto& kv : prev_poses_) {
        kv.second.translation -= delta_origin_m;
    }
    for (auto& v : views_) {
        if (v.has_prev_pose) {
            v.prev_t_world_cam.translation -= delta_origin_m;
        }
    }
}

// ---------------------------------------------------------------------------
// GpuScene upload
// ---------------------------------------------------------------------------

bool GpuScene::UploadToGpu(VulkanContext& vk, std::string* error_out) {
    if (!meshes_.UploadPendingToGpu(vk, error_out)) {
        return false;
    }

    // 1. Instance SSBO (slot-indexed so gl_InstanceIndex == firstInstance == slot_index).
    const auto& slots = instances_.Slots();
    const std::vector<DirtyRange> dirty_ranges = instances_.ConsumeDirtyRanges();
    size_t slot_count = std::max<size_t>(slots.size(), 1);
    VkDeviceSize inst_bytes = slot_count * sizeof(GpuInstanceData);

    bool full_inst_upload = (!instance_ssbo_.IsValid() || instance_ssbo_.size < inst_bytes);
    if (full_inst_upload) {
        if (!vk.CreateBuffer(inst_bytes,
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                             VramCategory::kOther,
                             instance_ssbo_,
                             error_out)) {
            return false;
        }
    }

    auto write_slot = [&](size_t i, GpuInstanceData* dst) {
        if (i >= slots.size()) {
            dst[i] = GpuInstanceData{};
            return;
        }
        const auto& rec = slots[i];
        Mat4f curr_m = rec.transform.ToMatrix();
        Mat4f prev_m = rec.has_prev_transform ? rec.prev_transform.ToMatrix() : curr_m;
        dst[i].model = curr_m.m;
        dst[i].prev_model = prev_m.m;
        dst[i].ids = {rec.entity.id, rec.material_table_index,
                      rec.material.material_id, rec.semantic_class_id};
    };

    auto* inst_dst = static_cast<GpuInstanceData*>(instance_ssbo_.mapped);
    if (full_inst_upload) {
        for (size_t i = 0; i < slot_count; ++i) {
            write_slot(i, inst_dst);
        }
    } else {
        // Partial dirty-range update: write only modified instance slots!
        for (const auto& dr : dirty_ranges) {
            const uint32_t end = std::min<uint32_t>(dr.start_slot + dr.count,
                                                    static_cast<uint32_t>(slots.size()));
            for (uint32_t i = dr.start_slot; i < end; ++i) {
                write_slot(i, inst_dst);
            }
        }
    }

    if (full_inst_upload || !dirty_ranges.empty() || !fisheye_obb_ssbo_.IsValid() ||
        (slots.empty() && active_fisheye_obb_count_ > 0)) {
        std::vector<GpuFisheyeObb> obb_data;
        obb_data.reserve(slot_count);
        for (size_t i = 0; i < slots.size(); ++i) {
            const auto& rec = slots[i];
            if (rec.alive && (rec.visibility_mask & VisibilityCategory::kPrimary)) {
                GpuFisheyeObb obb{};
                Mat4f l2w = rec.transform.ToMatrix();
                Mat4f w2l = rec.transform.Inverse().ToMatrix();
                obb.world_to_local = w2l.m;
                obb.local_to_world = l2w.m;
                Vec3f mn = rec.local_bounds.min;
                Vec3f mx = rec.local_bounds.max;
                // Ensure ultra-thin planar surfaces (e.g., road quads) have finite downward OBB slab thickness
                // while keeping the top surface at its exact world elevation.
                if (mx.x - mn.x < 0.02f) mn.x = mx.x - 0.02f;
                if (mx.y - mn.y < 0.02f) mn.y = mx.y - 0.02f;
                if (mx.z - mn.z < 0.05f) mn.z = mx.z - 0.05f;
                obb.local_min = {mn.x, mn.y, mn.z, 0.0f};
                obb.local_max = {mx.x, mx.y, mx.z, 0.0f};
                obb.ids = {rec.entity.id, rec.material_table_index,
                           rec.material.material_id, rec.semantic_class_id};
                obb_data.push_back(obb);
            }
        }

        active_fisheye_obb_count_ = static_cast<uint32_t>(obb_data.size());
        if (obb_data.empty()) {
            obb_data.emplace_back();  // Non-zero SSBO size required by Vulkan.
        }

        VkDeviceSize obb_bytes = obb_data.size() * sizeof(GpuFisheyeObb);
        if (!fisheye_obb_ssbo_.IsValid() || fisheye_obb_ssbo_.size < obb_bytes) {
            if (!vk.CreateBuffer(obb_bytes,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                 VramCategory::kRtAs,
                                 fisheye_obb_ssbo_,
                                 error_out)) {
                return false;
            }
        }
        std::memcpy(fisheye_obb_ssbo_.mapped, obb_data.data(), obb_bytes);
    }

    // 2. Material SSBO (upload only when dirty or buffer resized).
    const auto& mats = materials_.Entries();
    VkDeviceSize mat_bytes = mats.size() * sizeof(GpuMaterialData);
    const bool mat_dirty = materials_.ConsumeDirty();
    if (!material_ssbo_.IsValid() || material_ssbo_.size < mat_bytes) {
        if (!vk.CreateBuffer(mat_bytes,
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                             VramCategory::kOther,
                             material_ssbo_,
                             error_out)) {
            return false;
        }
        std::memcpy(material_ssbo_.mapped, mats.data(), mat_bytes);
    } else if (mat_dirty) {
        std::memcpy(material_ssbo_.mapped, mats.data(), mat_bytes);
    }
    return true;
}

void GpuScene::DestroyGpuResources(VulkanContext& vk) {
    vk.DestroyBuffer(instance_ssbo_);
    vk.DestroyBuffer(fisheye_obb_ssbo_);
    vk.DestroyBuffer(material_ssbo_);
    meshes_.DestroyGpuResources(vk);
}

}  // namespace gs
