#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "engine/assets/mesh_asset.hpp"
#include "engine/core/interfaces/sim_interfaces.hpp"

namespace gs {

enum class TransparentLabelRule : uint8_t {
    kFirstInterface = 0,  // Labels & depth come from the first hit (e.g. glass window surface).
    kThroughGlass = 1,    // Labels & depth come from the first opaque hit behind transparent glass.
};

struct RayInstanceProxySet {
    EntityId entity{};
    uint32_t mesh_id = 0;
    Transform3f pose{};
    Transform3f inv_pose{};
    MaterialHandle material{};
    uint32_t semantic_class_id = 0;
    uint32_t instance_mask = 0xFFFFFFFFu;
    bool is_transparent = false;
    uint32_t active_visual_lod = 0;

    // Independent geometry proxies per RayProxyLayer (Visual LOD changes NEVER alter Ranging proxy!).
    std::vector<MeshLod> visual_lods;
    MeshGeometry reflection_proxy;
    MeshGeometry shadow_proxy;
    MeshGeometry ranging_proxy;
};

// Implements gs::IRaycastBackend with independent Visual, Reflection, Shadow, and Ranging proxy layers
// and exact multi-hit transparent surface support.
class SceneRaycastBackend final : public IRaycastBackend {
public:
    // Registers an instance using a MeshAsset (populates visual_lods, reflection, shadow, ranging).
    void UpsertFromMeshAsset(EntityId entity,
                             const MeshAsset& asset,
                             const Transform3f& pose,
                             MaterialHandle material,
                             uint32_t semantic_class_id,
                             bool is_transparent = false,
                             uint32_t instance_mask = 0xFFFFFFFFu);

    // Registers an instance with fully custom per-layer geometries.
    void UpsertCustom(RayInstanceProxySet proxy_set);

    bool RemoveInstance(EntityId entity);
    void Clear();

    // Switches active Visual LOD (e.g. 0..4) — guaranteed NOT to affect Ranging/Shadow/Reflection layers!
    bool SetVisualLod(EntityId entity, uint32_t lod_level);
    uint32_t GetVisualLod(EntityId entity) const;

    // Updates instance pose across all layers.
    bool SetInstancePose(EntityId entity, const Transform3f& pose);

    // IRaycastBackend overrides.
    RayHit TraceRay(const RayQuery& query) const override;
    std::vector<RayHit> TraceRayMultiHit(const RayQuery& query, uint32_t max_hits) const override;

    // Transparent-aware single-hit query guaranteeing depth and label come from the exact same hit.
    RayHit TraceWithTransparentRule(const RayQuery& query,
                                    TransparentLabelRule rule,
                                    uint32_t max_candidates = 8) const;

    size_t InstanceCount() const { return instances_.size(); }

private:
    const MeshGeometry* SelectLayerGeometry(const RayInstanceProxySet& inst,
                                            RayProxyLayer layer) const;
    static bool IntersectAabb(const Vec3f& ro, const Vec3f& rd, const Aabb3f& box,
                              float t_min, float t_max);
    static bool IntersectTriangleMT(const Vec3f& ro, const Vec3f& rd,
                                    const Vec3f& v0, const Vec3f& v1, const Vec3f& v2,
                                    float t_min, float t_max,
                                    float& out_t, float& out_u, float& out_v);

    std::vector<RayInstanceProxySet> instances_;
};

}  // namespace gs
