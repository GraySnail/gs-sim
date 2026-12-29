#include "engine/renderer/visibility/multi_view_culler.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace gs {

namespace {

Aabb3f TransformBoundsToCamera(const Aabb3f& world_bounds, const Transform3f& t_cam_world) {
    const Vec3f& mn = world_bounds.min;
    const Vec3f& mx = world_bounds.max;
    std::array<Vec3f, 8> corners = {
        Vec3f{mn.x, mn.y, mn.z}, Vec3f{mx.x, mn.y, mn.z},
        Vec3f{mn.x, mx.y, mn.z}, Vec3f{mx.x, mx.y, mn.z},
        Vec3f{mn.x, mn.y, mx.z}, Vec3f{mx.x, mn.y, mx.z},
        Vec3f{mn.x, mx.y, mx.z}, Vec3f{mx.x, mx.y, mx.z},
    };
    Aabb3f cam_aabb{};
    for (const auto& c : corners) {
        cam_aabb.Expand(t_cam_world.TransformPoint(c));
    }
    return cam_aabb;
}

}  // namespace

bool MultiViewCuller::TestPerspectiveFrustum(const Aabb3f& world_bounds,
                                             const ViewDescriptor& view,
                                             float margin_m) {
    if (!world_bounds.IsValid()) return false;

    Transform3f t_cam_world = view.t_world_cam.Inverse();
    Aabb3f cam_box = TransformBoundsToCamera(world_bounds, t_cam_world);
    cam_box.ExpandMargin(margin_m);

    // Camera optical frame: +z forward, x right, y down.
    if (cam_box.max.z < view.z_near) return false;
    if (cam_box.min.z > view.z_far) return false;

    // Conservative frustum half-slopes at the furthest visible z of the box.
    float z_test = std::min(std::max(cam_box.max.z, view.z_near), view.z_far);
    float w = static_cast<float>(std::max(view.intrinsics.width, 1u));
    float h = static_cast<float>(std::max(view.intrinsics.height, 1u));
    float fx = std::max(view.intrinsics.fx, 1e-3f);
    float fy = std::max(view.intrinsics.fy, 1e-3f);

    float min_x_at_z = -((view.intrinsics.cx + 1.0f) / fx) * z_test;
    float max_x_at_z = ((w - view.intrinsics.cx + 1.0f) / fx) * z_test;
    float min_y_at_z = -((view.intrinsics.cy + 1.0f) / fy) * z_test;
    float max_y_at_z = ((h - view.intrinsics.cy + 1.0f) / fy) * z_test;

    // If the box straddles the near plane (min.z <= 0), remain conservative unless strictly outside.
    if (cam_box.min.z <= 0.0f) {
        return true;
    }

    // Check against frustum rays at nearest z as well for tight horizontal/vertical bounds.
    float z_min_clamped = std::max(cam_box.min.z, view.z_near);
    float left_bound = std::min(min_x_at_z, -((view.intrinsics.cx + 1.0f) / fx) * z_min_clamped);
    float right_bound = std::max(max_x_at_z, ((w - view.intrinsics.cx + 1.0f) / fx) * z_min_clamped);
    float top_bound = std::min(min_y_at_z, -((view.intrinsics.cy + 1.0f) / fy) * z_min_clamped);
    float bottom_bound = std::max(max_y_at_z, ((h - view.intrinsics.cy + 1.0f) / fy) * z_min_clamped);

    if (cam_box.max.x < left_bound || cam_box.min.x > right_bound) return false;
    if (cam_box.max.y < top_bound || cam_box.min.y > bottom_bound) return false;

    return true;
}

bool MultiViewCuller::TestFisheyeRayCone(const Aabb3f& world_bounds,
                                         const ViewDescriptor& view,
                                         float margin_m) {
    if (!world_bounds.IsValid()) return false;

    Transform3f t_cam_world = view.t_world_cam.Inverse();
    Vec3f center_world = world_bounds.Center();
    float radius = world_bounds.HalfExtents().Length() + margin_m;

    Vec3f center_cam = t_cam_world.TransformPoint(center_world);
    float dist = center_cam.Length();

    // Camera inside conservative bounding sphere -> always visible.
    if (dist <= radius + view.z_near) return true;
    if (dist - radius > view.z_far) return false;

    // Determine effective half-FOV cone from max_fov_rad (supports >= 190 deg including z <= 0!).
    float half_fov = std::clamp(view.max_fov_rad * 0.5f, 0.05f, kPiF);
    if (view.ray_lut != nullptr && view.ray_lut->key.max_fov_rad > 0.0f) {
        half_fov = std::max(half_fov, std::clamp(view.ray_lut->key.max_fov_rad * 0.5f, 0.05f, kPiF));
    }

    // Angle from camera optical axis (+z) to bounding sphere center, minus angular radius.
    float radial = std::hypot(center_cam.x, center_cam.y);
    float theta_center = std::atan2(radial, center_cam.z);  // [0, pi], handles z <= 0 cleanly!
    float angular_radius = std::asin(std::clamp(radius / dist, 0.0f, 1.0f));
    float theta_nearest = std::max(0.0f, theta_center - angular_radius);

    return theta_nearest <= half_fov;
}

SelectedLodRecord MultiViewCuller::SelectLod(const SceneInstanceRecord& inst,
                                             const GpuMeshEntry& mesh,
                                             const ViewDescriptor& view,
                                             const MultiViewCullConfig& config) {
    SelectedLodRecord rec{};
    rec.slot_index = inst.slot_index;
    rec.entity = inst.entity;
    rec.view_index = view.view_index;
    rec.lod_level = 0;
    rec.conservative_fallback = !config.history_depth_valid;

    if (mesh.lod_ranges.empty()) {
        return rec;
    }

    Vec3f center_world = inst.world_bounds.Center();
    float radius = std::max(inst.world_bounds.HalfExtents().Length(), 0.25f);
    float dist = std::max((center_world - view.t_world_cam.translation).Length(), 0.25f);
    float focal = std::max(view.intrinsics.fx, 1.0f);

    // Approximate geometric screen-space error scaling with inverse distance.
    // Higher projected_size_px -> needs finer LOD (smaller lod_level).
    float projected_size_px = (radius / dist) * focal;
    float base_error_px = std::max(0.1f, 80.0f / std::max(projected_size_px, 1.0f));
    rec.projected_error_px = base_error_px;

    // Conservative fallback when history depth is invalid: prefer finest LOD (LOD0).
    if (!config.history_depth_valid) {
        rec.lod_level = 0;
        prev_lod_by_view_entity_[{view.view_index, inst.entity.id, inst.entity.generation}] = 0;
        return rec;
    }

    uint32_t chosen_idx = 0;
    for (uint32_t i = 0; i < static_cast<uint32_t>(mesh.lod_ranges.size()); ++i) {
        if (base_error_px >= mesh.lod_ranges[i].max_screen_error_px * 0.5f) {
            chosen_idx = i;
        }
    }

    // Apply LOD hysteresis relative to previous frame's selection for this (view, entity).
    ViewEntityKey key{view.view_index, inst.entity.id, inst.entity.generation};
    auto it = prev_lod_by_view_entity_.find(key);
    if (it != prev_lod_by_view_entity_.end()) {
        uint32_t prev_idx = std::min(it->second, static_cast<uint32_t>(mesh.lod_ranges.size() - 1));
        if (chosen_idx != prev_idx) {
            float threshold = mesh.lod_ranges[prev_idx].max_screen_error_px * 0.5f;
            float band = std::max(threshold * config.lod_hysteresis_ratio, 0.1f);
            if (chosen_idx > prev_idx && base_error_px < threshold + band) {
                chosen_idx = prev_idx;
            } else if (chosen_idx < prev_idx && base_error_px > threshold - band) {
                chosen_idx = prev_idx;
            }
        }
    }

    prev_lod_by_view_entity_[key] = chosen_idx;
    rec.lod_level = mesh.lod_ranges[chosen_idx].lod_level;
    return rec;
}

MultiViewCullOutput MultiViewCuller::Cull(const InstanceTable& instances,
                                          const MeshTable& meshes,
                                          const std::vector<ViewDescriptor>& views,
                                          const MultiViewCullConfig& config) {
    MultiViewCullOutput out{};
    out.ok = true;

    const auto& slots = instances.Slots();
    const uint32_t num_slots = static_cast<uint32_t>(slots.size());
    const uint32_t num_views = static_cast<uint32_t>(views.size());
    out.per_view_lists.resize(num_views);
    for (uint32_t v = 0; v < num_views; ++v) {
        out.per_view_lists[v].view_index = v;
    }

    if (num_views == 0 || num_slots == 0) {
        return out;
    }

    // 1. Batch views in chunks of 32 and build 32-bit cameraMask per instance.
    const uint32_t num_batches = (num_views + 31u) / 32u;
    out.batches.resize(num_batches);

    std::vector<bool> instance_visible_union(num_slots, false);
    std::vector<uint32_t> per_view_counts(num_views, 0);

    for (uint32_t b = 0; b < num_batches; ++b) {
        uint32_t v_start = b * 32u;
        uint32_t v_count = std::min(32u, num_views - v_start);
        auto& batch = out.batches[b];
        batch.batch_index = b;
        batch.view_offset = v_start;
        batch.view_count = v_count;
        batch.instance_camera_masks.assign(num_slots, 0u);

        for (uint32_t s = 0; s < num_slots; ++s) {
            const auto& inst = slots[s];
            if (!inst.alive || !(inst.visibility_mask & VisibilityCategory::kPrimary)) {
                continue;
            }
            if (meshes.Find(inst.mesh_id) == nullptr) {
                continue;
            }

            uint32_t mask = 0u;
            for (uint32_t bit = 0; bit < v_count; ++bit) {
                uint32_t v_idx = v_start + bit;
                const auto& view = views[v_idx];
                bool visible = false;
                if (!config.history_depth_valid && view.projection_kind == CameraProjectionKind::kPerspective) {
                    // Conservative margin boost when history depth is invalid.
                    visible = TestPerspectiveFrustum(inst.world_bounds, view,
                                                     config.conservative_margin_m * 2.0f);
                } else if (view.projection_kind == CameraProjectionKind::kPerspective) {
                    visible = TestPerspectiveFrustum(inst.world_bounds, view,
                                                     config.conservative_margin_m);
                } else {
                    visible = TestFisheyeRayCone(inst.world_bounds, view,
                                                 config.conservative_margin_m);
                }

                if (visible) {
                    mask |= (1u << bit);
                    per_view_counts[v_idx]++;
                    instance_visible_union[s] = true;
                }
            }
            batch.instance_camera_masks[s] = mask;
        }
    }

    for (bool vis : instance_visible_union) {
        if (vis) out.total_visible_instances_union++;
    }

    // 2. Explicit overflow detection BEFORE compaction (NEVER silently truncate!).
    for (uint32_t v = 0; v < num_views; ++v) {
        if (per_view_counts[v] > config.max_draws_per_view) {
            out.overflows.push_back({v, per_view_counts[v], config.max_draws_per_view});
            out.ok = false;
        }
    }
    if (!out.ok) {
        return out;
    }

    // 3. Exclusive prefix sum across views to allocate contiguous compacted indirect draw buffer.
    uint32_t total_draws = 0;
    std::vector<uint32_t> view_offsets(num_views, 0);
    for (uint32_t v = 0; v < num_views; ++v) {
        view_offsets[v] = total_draws;
        out.per_view_lists[v].draw_offset = total_draws;
        out.per_view_lists[v].draw_count = per_view_counts[v];
        total_draws += per_view_counts[v];
    }

    out.indirect_commands.resize(total_draws);
    out.command_mesh_ids.resize(total_draws, 0u);
    out.command_view_indices.resize(total_draws, 0u);
    out.total_draw_calls = total_draws;

    std::vector<uint32_t> write_cursor = view_offsets;

    // 4. Expand visible bits from 32-bit masks -> LOD selection -> compacted VkDrawIndexedIndirectCommand.
    for (uint32_t b = 0; b < num_batches; ++b) {
        const auto& batch = out.batches[b];
        for (uint32_t s = 0; s < num_slots; ++s) {
            uint32_t mask = batch.instance_camera_masks[s];
            if (mask == 0u) continue;

            const auto& inst = slots[s];
            const GpuMeshEntry* mesh = meshes.Find(inst.mesh_id);
            if (!mesh || mesh->lod_ranges.empty()) continue;

            while (mask != 0u) {
                uint32_t bit = static_cast<uint32_t>(__builtin_ctz(mask));
                mask &= (mask - 1u);

                uint32_t v_idx = batch.view_offset + bit;
                SelectedLodRecord lod_rec = SelectLod(inst, *mesh, views[v_idx], config);
                out.lod_selections.push_back(lod_rec);

                const MeshLodRange* chosen_range = &mesh->lod_ranges[0];
                for (const auto& r : mesh->lod_ranges) {
                    if (r.lod_level == lod_rec.lod_level) {
                        chosen_range = &r;
                        break;
                    }
                }

                uint32_t dst = write_cursor[v_idx]++;
                VkDrawIndexedIndirectCommand cmd{};
                cmd.indexCount = chosen_range->index_count;
                cmd.instanceCount = 1u;
                cmd.firstIndex = chosen_range->index_offset;
                cmd.vertexOffset = chosen_range->vertex_offset;
                cmd.firstInstance = inst.slot_index;

                out.indirect_commands[dst] = cmd;
                out.command_mesh_ids[dst] = inst.mesh_id;
                out.command_view_indices[dst] = v_idx;
                out.per_view_lists[v_idx].total_triangles += chosen_range->triangle_count;
                out.total_triangles += chosen_range->triangle_count;
            }
        }
    }

    return out;
}

}  // namespace gs
