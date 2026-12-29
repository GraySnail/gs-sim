#include "engine/renderer/raytracing/rt_backend.hpp"

#include <algorithm>
#include <cmath>

namespace gs {

void SceneRaycastBackend::UpsertFromMeshAsset(EntityId entity,
                                              const MeshAsset& asset,
                                              const Transform3f& pose,
                                              MaterialHandle material,
                                              uint32_t semantic_class_id,
                                              bool is_transparent,
                                              uint32_t instance_mask) {
    RayInstanceProxySet ps{};
    ps.entity = entity;
    ps.mesh_id = asset.mesh_id;
    ps.pose = pose;
    ps.inv_pose = pose.Inverse();
    ps.material = material;
    ps.semantic_class_id = semantic_class_id;
    ps.instance_mask = instance_mask;
    ps.is_transparent = is_transparent;
    ps.active_visual_lod = 0;

    ps.visual_lods = asset.visual_lods;
    for (auto& lod : ps.visual_lods) {
        if (!lod.geometry.bounds.IsValid()) {
            lod.geometry.RecomputeBounds();
        }
    }

    if (!asset.visual_lods.empty()) {
        ps.reflection_proxy = asset.visual_lods.front().geometry;
    } else {
        ps.reflection_proxy = asset.ranging_proxy;
    }
    if (!ps.reflection_proxy.bounds.IsValid()) ps.reflection_proxy.RecomputeBounds();

    ps.shadow_proxy = !asset.collision_proxy.vertices.empty() ? asset.collision_proxy
                                                              : ps.reflection_proxy;
    if (!ps.shadow_proxy.bounds.IsValid()) ps.shadow_proxy.RecomputeBounds();

    ps.ranging_proxy = !asset.ranging_proxy.vertices.empty() ? asset.ranging_proxy
                                                             : ps.reflection_proxy;
    if (!ps.ranging_proxy.bounds.IsValid()) ps.ranging_proxy.RecomputeBounds();

    UpsertCustom(std::move(ps));
}

void SceneRaycastBackend::UpsertCustom(RayInstanceProxySet proxy_set) {
    proxy_set.inv_pose = proxy_set.pose.Inverse();
    for (auto& lod : proxy_set.visual_lods) {
        if (!lod.geometry.bounds.IsValid()) lod.geometry.RecomputeBounds();
    }
    if (!proxy_set.reflection_proxy.bounds.IsValid() && !proxy_set.reflection_proxy.vertices.empty()) {
        proxy_set.reflection_proxy.RecomputeBounds();
    }
    if (!proxy_set.shadow_proxy.bounds.IsValid() && !proxy_set.shadow_proxy.vertices.empty()) {
        proxy_set.shadow_proxy.RecomputeBounds();
    }
    if (!proxy_set.ranging_proxy.bounds.IsValid() && !proxy_set.ranging_proxy.vertices.empty()) {
        proxy_set.ranging_proxy.RecomputeBounds();
    }

    for (auto& existing : instances_) {
        if (existing.entity == proxy_set.entity) {
            existing = std::move(proxy_set);
            return;
        }
    }
    instances_.push_back(std::move(proxy_set));
}

bool SceneRaycastBackend::RemoveInstance(EntityId entity) {
    for (auto it = instances_.begin(); it != instances_.end(); ++it) {
        if (it->entity == entity) {
            instances_.erase(it);
            return true;
        }
    }
    return false;
}

void SceneRaycastBackend::Clear() {
    instances_.clear();
}

bool SceneRaycastBackend::SetVisualLod(EntityId entity, uint32_t lod_level) {
    for (auto& inst : instances_) {
        if (inst.entity == entity) {
            inst.active_visual_lod = lod_level;
            return true;
        }
    }
    return false;
}

uint32_t SceneRaycastBackend::GetVisualLod(EntityId entity) const {
    for (const auto& inst : instances_) {
        if (inst.entity == entity) {
            return inst.active_visual_lod;
        }
    }
    return 0;
}

bool SceneRaycastBackend::SetInstancePose(EntityId entity, const Transform3f& pose) {
    for (auto& inst : instances_) {
        if (inst.entity == entity) {
            inst.pose = pose;
            inst.inv_pose = pose.Inverse();
            return true;
        }
    }
    return false;
}

const MeshGeometry* SceneRaycastBackend::SelectLayerGeometry(const RayInstanceProxySet& inst,
                                                             RayProxyLayer layer) const {
    switch (layer) {
        case RayProxyLayer::kVisual: {
            if (inst.visual_lods.empty()) return &inst.ranging_proxy;
            // Match exact active_visual_lod or nearest available LOD.
            const MeshGeometry* best = &inst.visual_lods.back().geometry;
            for (const auto& lod : inst.visual_lods) {
                if (lod.lod_level == inst.active_visual_lod) {
                    return &lod.geometry;
                }
            }
            if (inst.active_visual_lod < inst.visual_lods.size()) {
                return &inst.visual_lods[inst.active_visual_lod].geometry;
            }
            return best;
        }
        case RayProxyLayer::kReflection:
            return &inst.reflection_proxy;
        case RayProxyLayer::kShadow:
            return &inst.shadow_proxy;
        case RayProxyLayer::kRanging:
            // Strictly independent of active_visual_lod!
            return &inst.ranging_proxy;
    }
    return &inst.ranging_proxy;
}

bool SceneRaycastBackend::IntersectAabb(const Vec3f& ro, const Vec3f& rd, const Aabb3f& box,
                                        float t_min, float t_max) {
    if (!box.IsValid()) return true;
    float t0 = t_min;
    float t1 = t_max;
    const float o[3] = {ro.x, ro.y, ro.z};
    const float d[3] = {rd.x, rd.y, rd.z};
    const float mn[3] = {box.min.x, box.min.y, box.min.z};
    const float mx[3] = {box.max.x, box.max.y, box.max.z};

    for (int i = 0; i < 3; ++i) {
        if (std::abs(d[i]) < 1e-8f) {
            if (o[i] < mn[i] || o[i] > mx[i]) return false;
        } else {
            float inv_d = 1.0f / d[i];
            float a = (mn[i] - o[i]) * inv_d;
            float b = (mx[i] - o[i]) * inv_d;
            if (a > b) std::swap(a, b);
            t0 = std::max(t0, a);
            t1 = std::min(t1, b);
            if (t0 > t1) return false;
        }
    }
    return true;
}

bool SceneRaycastBackend::IntersectTriangleMT(const Vec3f& ro, const Vec3f& rd,
                                              const Vec3f& v0, const Vec3f& v1, const Vec3f& v2,
                                              float t_min, float t_max,
                                              float& out_t, float& out_u, float& out_v) {
    constexpr float kEps = 1e-7f;
    Vec3f e1 = v1 - v0;
    Vec3f e2 = v2 - v0;
    Vec3f pvec = rd.Cross(e2);
    float det = e1.Dot(pvec);
    if (std::abs(det) < kEps) return false;

    float inv_det = 1.0f / det;
    Vec3f tvec = ro - v0;
    float u = tvec.Dot(pvec) * inv_det;
    if (u < -1e-6f || u > 1.0f + 1e-6f) return false;

    Vec3f qvec = tvec.Cross(e1);
    float v = rd.Dot(qvec) * inv_det;
    if (v < -1e-6f || (u + v) > 1.0f + 1e-6f) return false;

    float t = e2.Dot(qvec) * inv_det;
    if (t < t_min || t > t_max) return false;

    out_t = t;
    out_u = std::clamp(u, 0.0f, 1.0f);
    out_v = std::clamp(v, 0.0f, 1.0f);
    return true;
}

std::vector<RayHit> SceneRaycastBackend::TraceRayMultiHit(const RayQuery& query,
                                                          uint32_t max_hits) const {
    std::vector<RayHit> hits;
    if (max_hits == 0 || query.t_max <= query.t_min) {
        return hits;
    }

    Vec3f rd_world = query.direction.Normalized();
    if (rd_world.LengthSq() < 1e-12f) {
        return hits;
    }

    for (const auto& inst : instances_) {
        if ((inst.instance_mask & query.instance_mask) == 0u) {
            continue;
        }
        const MeshGeometry* geom = SelectLayerGeometry(inst, query.layer);
        if (!geom || geom->indices.size() < 3) {
            continue;
        }

        Vec3f ro_local = inst.inv_pose.TransformPoint(query.origin);
        Vec3f rd_local = inst.inv_pose.TransformDirection(rd_world);

        if (!IntersectAabb(ro_local, rd_local, geom->bounds, query.t_min, query.t_max)) {
            continue;
        }

        const size_t tri_count = geom->indices.size() / 3;
        for (size_t tri = 0; tri < tri_count; ++tri) {
            uint32_t i0 = geom->indices[tri * 3 + 0];
            uint32_t i1 = geom->indices[tri * 3 + 1];
            uint32_t i2 = geom->indices[tri * 3 + 2];
            if (i0 >= geom->vertices.size() || i1 >= geom->vertices.size() ||
                i2 >= geom->vertices.size()) {
                continue;
            }
            const auto& v0 = geom->vertices[i0];
            const auto& v1 = geom->vertices[i1];
            const auto& v2 = geom->vertices[i2];

            float t = 0.0f, bu = 0.0f, bv = 0.0f;
            if (IntersectTriangleMT(ro_local, rd_local,
                                    v0.position, v1.position, v2.position,
                                    query.t_min, query.t_max, t, bu, bv)) {
                float bw = std::max(0.0f, 1.0f - bu - bv);
                Vec3f n_local = (v0.normal * bw + v1.normal * bu + v2.normal * bv).Normalized();
                if (n_local.LengthSq() < 1e-6f) {
                    n_local = (v1.position - v0.position).Cross(v2.position - v0.position).Normalized();
                }
                Vec2f uv = v0.uv * bw + v1.uv * bu + v2.uv * bv;

                RayHit h{};
                h.hit = true;
                h.entity = inst.entity;
                h.primitive_id = static_cast<uint32_t>(tri);
                h.part_id = 0;
                h.material = inst.material;
                h.semantic_class_id = inst.semantic_class_id;
                h.distance = t;
                h.position = query.origin + rd_world * t;
                h.normal = inst.pose.TransformDirection(n_local).Normalized();
                h.uv = uv;
                h.is_transparent = inst.is_transparent;

                if (tri < geom->primitive_mappings.size()) {
                    const auto& pm = geom->primitive_mappings[tri];
                    h.part_id = pm.part_id;
                    if (pm.material_id != 0 && !h.material.IsValid()) {
                        h.material = {pm.material_id, 1};
                    }
                    if (pm.semantic_class_id != 0 && h.semantic_class_id == 0) {
                        h.semantic_class_id = pm.semantic_class_id;
                    }
                }
                hits.push_back(h);
            }
        }
    }

    std::sort(hits.begin(), hits.end(), [](const RayHit& a, const RayHit& b) {
        if (a.distance != b.distance) return a.distance < b.distance;
        return a.entity < b.entity;
    });

    if (hits.size() > max_hits) {
        hits.resize(max_hits);
    }
    return hits;
}

RayHit SceneRaycastBackend::TraceRay(const RayQuery& query) const {
    auto hits = TraceRayMultiHit(query, 1);
    if (hits.empty()) {
        return {};
    }
    return hits.front();
}

RayHit SceneRaycastBackend::TraceWithTransparentRule(const RayQuery& query,
                                                     TransparentLabelRule rule,
                                                     uint32_t max_candidates) const {
    auto hits = TraceRayMultiHit(query, std::max(max_candidates, 1u));
    if (hits.empty()) return {};

    if (rule == TransparentLabelRule::kFirstInterface) {
        return hits.front();
    }

    // kThroughGlass: return first opaque hit behind transparent surfaces.
    for (const auto& h : hits) {
        if (!h.is_transparent) {
            return h;
        }
    }
    // If only transparent surfaces were hit, return the first interface hit.
    return hits.front();
}

}  // namespace gs
