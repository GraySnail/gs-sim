#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "engine/scene/gpu_scene.hpp"

namespace gs {

struct CullBatchResult {
    uint32_t batch_index = 0;
    uint32_t view_offset = 0;
    uint32_t view_count = 0;
    // Indexed by instance slot_index; bit `v` (0..31) is 1 iff visible in view (view_offset + v).
    std::vector<uint32_t> instance_camera_masks;
};

struct IndirectDrawOverflow {
    uint32_t view_index = 0;
    uint32_t required_count = 0;
    uint32_t capacity = 0;
};

struct SelectedLodRecord {
    uint32_t slot_index = 0;
    EntityId entity{};
    uint32_t view_index = 0;
    uint32_t lod_level = 0;
    float projected_error_px = 0.0f;
    bool conservative_fallback = false;
};

struct ViewIndirectDrawList {
    uint32_t view_index = 0;
    uint32_t draw_offset = 0;
    uint32_t draw_count = 0;
    uint32_t total_triangles = 0;
};

struct MultiViewCullConfig {
    uint32_t max_draws_per_view = 4096;
    float lod_hysteresis_ratio = 0.15f;
    bool history_depth_valid = true;
    float conservative_margin_m = 0.25f;
};

struct MultiViewCullOutput {
    bool ok = true;
    std::vector<CullBatchResult> batches;
    std::vector<VkDrawIndexedIndirectCommand> indirect_commands;
    // Parallel to indirect_commands: mesh_id and view_index for each draw command.
    std::vector<uint32_t> command_mesh_ids;
    std::vector<uint32_t> command_view_indices;
    std::vector<ViewIndirectDrawList> per_view_lists;
    std::vector<SelectedLodRecord> lod_selections;
    std::vector<IndirectDrawOverflow> overflows;

    uint64_t total_visible_instances_union = 0;
    uint64_t total_draw_calls = 0;
    uint64_t total_triangles = 0;

    uint32_t GetCameraMask(uint32_t batch_index, uint32_t slot_index) const {
        if (batch_index >= batches.size()) return 0u;
        const auto& masks = batches[batch_index].instance_camera_masks;
        if (slot_index >= masks.size()) return 0u;
        return masks[slot_index];
    }
};

class MultiViewCuller {
public:
    MultiViewCullOutput Cull(const InstanceTable& instances,
                             const MeshTable& meshes,
                             const std::vector<ViewDescriptor>& views,
                             const MultiViewCullConfig& config = {});

    void ClearLodHistory() { prev_lod_by_view_entity_.clear(); }

    // Exposed conservative visibility tests for direct testing & diagnostics.
    static bool TestPerspectiveFrustum(const Aabb3f& world_bounds,
                                       const ViewDescriptor& view,
                                       float margin_m = 0.25f);
    static bool TestFisheyeRayCone(const Aabb3f& world_bounds,
                                   const ViewDescriptor& view,
                                   float margin_m = 0.25f);

private:
    struct ViewEntityKey {
        uint32_t view_index = 0;
        uint32_t entity_id = 0;
        uint32_t entity_gen = 0;

        bool operator==(const ViewEntityKey& o) const {
            return view_index == o.view_index &&
                   entity_id == o.entity_id &&
                   entity_gen == o.entity_gen;
        }
    };
    struct ViewEntityKeyHash {
        size_t operator()(const ViewEntityKey& k) const {
            size_t h = std::hash<uint32_t>{}(k.view_index);
            h ^= std::hash<uint32_t>{}(k.entity_id) + 0x9e3779b9 + (h << 6) + (h >> 2);
            h ^= std::hash<uint32_t>{}(k.entity_gen) + 0x9e3779b9 + (h << 6) + (h >> 2);
            return h;
        }
    };

    SelectedLodRecord SelectLod(const SceneInstanceRecord& inst,
                                const GpuMeshEntry& mesh,
                                const ViewDescriptor& view,
                                const MultiViewCullConfig& config);

    std::unordered_map<ViewEntityKey, uint32_t, ViewEntityKeyHash> prev_lod_by_view_entity_;
};

}  // namespace gs
