#include "simulation/collision/broadphase.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>

namespace gs {

namespace {

float QuatAngleDeltaRad(const Quatf& a_in, const Quatf& b_in) {
    Quatf a = a_in.Normalized();
    Quatf b = b_in.Normalized();
    float dot = std::abs(a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w);
    dot = std::clamp(dot, 0.0f, 1.0f);
    return 2.0f * std::acos(dot);
}

Transform3f EvalSegmentPoseQuick(const MotionSegment& seg, float u) {
    float h = (seg.t_end - seg.t_start).ToSecondsFloat();
    Vec3f pos;
    if (h <= 1e-9f) {
        pos = seg.pose_end.translation;
    } else if (seg.has_analytic_eval) {
        pos = HermitePosition(seg.pose_start.translation, seg.vel_start,
                              seg.pose_end.translation, seg.vel_end, h, u);
    } else if (seg.accel.LengthSq() > 1e-10f) {
        // Exact quadratic curve passing through pose_start at u=0 and pose_end at u=1 with accel.
        pos = seg.pose_start.translation * (1.0f - u) +
              seg.pose_end.translation * u -
              seg.accel * (0.5f * h * h * u * (1.0f - u));
    } else {
        pos = seg.pose_start.translation + (seg.pose_end.translation - seg.pose_start.translation) * u;
    }
    Quatf rot = Quatf::Slerp(seg.pose_start.rotation, seg.pose_end.rotation, u);
    return {pos, rot};
}

}  // namespace

SweptAabbInfo ComputeConservativeSweptAabb(const CollisionProxy& proxy,
                                           const MotionSegment& seg,
                                           float extra_margin_m) {
    SweptAabbInfo info{};
    const float margin = std::max(0.0f, extra_margin_m);

    // Teleport / spawn discontinuity: check ONLY the landing pose, never the jump path.
    if (seg.is_breakpoint) {
        info.aabb = proxy.ComputeWorldAabb(seg.pose_end);
        if (margin > 0.0f) info.aabb.ExpandMargin(margin);
        info.is_pure_translation = true;
        info.is_teleport_landing_only = true;
        return info;
    }

    const Aabb3f aabb_start = proxy.ComputeWorldAabb(seg.pose_start);
    const Aabb3f aabb_end = proxy.ComputeWorldAabb(seg.pose_end);
    Aabb3f swept = aabb_start;
    swept.Expand(aabb_end);

    const float dt = std::max(0.0f, (seg.t_end - seg.t_start).ToSecondsFloat());
    const float angle_delta = QuatAngleDeltaRad(seg.pose_start.rotation, seg.pose_end.rotation);
    const float omega_mag = seg.angular_vel.Length();
    const bool is_rotating = (angle_delta > 1e-5f) || (omega_mag * dt > 1e-5f);

    // Compute conservative acceleration / curvature deviation from the linear chord.
    float accel_err = 0.0f;
    if (dt > 1e-9f) {
        const float accel_mag = seg.accel.Length();
        if (accel_mag > 1e-6f) {
            // Maximum deviation of a quadratic curve 0.5*a*t^2 from its chord over [0, dt] is (1/8)|a|dt^2.
            accel_err += 0.125f * accel_mag * dt * dt;
        }
        const Vec3f v_chord = (seg.pose_end.translation - seg.pose_start.translation) / dt;
        const bool has_vel_variation =
            seg.has_analytic_eval || (seg.vel_end - seg.vel_start).Length() > 1e-4f;
        if (has_vel_variation) {
            // Hermite deviation bound from linear chord: <= (dt / 4) * max(|v0 - v_chord|, |v1 - v_chord|)
            // Using sum for strict conservatism.
            float dev0 = (seg.vel_start - v_chord).Length();
            float dev1 = (seg.vel_end - v_chord).Length();
            float hermite_bound = 0.25f * dt * (dev0 + dev1);
            accel_err = std::max(accel_err, hermite_bound);
        }
    }

    const bool is_accelerating = accel_err > 1e-6f;
    info.is_pure_translation = (!is_rotating && !is_accelerating);
    info.accel_error_bound_m = accel_err;

    if (is_rotating) {
        // Conservative envelope around the swept entity center trajectory expanded by
        // max_rotation_radius + accel_error_bound.
        const float rot_radius = proxy.MaxEntityBoundingRadius();
        info.rotation_radius_m = rot_radius;

        Aabb3f center_box;
        center_box.Expand(seg.pose_start.translation);
        center_box.Expand(seg.pose_end.translation);
        center_box.ExpandMargin(rot_radius + accel_err);
        swept.Expand(center_box);
    } else if (is_accelerating) {
        swept.ExpandMargin(accel_err);
    }

    if (margin > 0.0f) {
        swept.ExpandMargin(margin);
    }
    info.aabb = swept;
    return info;
}

Aabb3f ComputeSubdividedSweptAabb(const CollisionProxy& proxy,
                                  const MotionSegment& seg,
                                  uint32_t subdivisions,
                                  float extra_margin_m) {
    if (seg.is_breakpoint) {
        Aabb3f box = proxy.ComputeWorldAabb(seg.pose_end);
        if (extra_margin_m > 0.0f) box.ExpandMargin(extra_margin_m);
        return box;
    }

    uint32_t steps = std::max<uint32_t>(1u, subdivisions);
    Aabb3f total;
    const float dt = std::max(0.0f, (seg.t_end - seg.t_start).ToSecondsFloat());
    const float sub_dt = dt / static_cast<float>(steps);
    const float angle_step = QuatAngleDeltaRad(seg.pose_start.rotation, seg.pose_end.rotation) /
                             static_cast<float>(steps);
    const float rot_sagitta =
        proxy.MaxEntityBoundingRadius() * (1.0f - std::cos(std::min(angle_step * 0.5f, kPiF * 0.5f)));
    const float accel_err = 0.125f * seg.accel.Length() * sub_dt * sub_dt;
    const float pad = rot_sagitta + accel_err + std::max(0.0f, extra_margin_m);

    for (uint32_t i = 0; i <= steps; ++i) {
        float u = static_cast<float>(i) / static_cast<float>(steps);
        Transform3f pose = EvalSegmentPoseQuick(seg, u);
        total.Expand(proxy.ComputeWorldAabb(pose));
    }
    if (pad > 0.0f) {
        total.ExpandMargin(pad);
    }
    return total;
}

// ------------------------- ChunkedStaticBvh -------------------------

ChunkedStaticBvh::ChunkedStaticBvh(float tile_size_m)
    : tile_size_m_(tile_size_m > 1e-3f ? tile_size_m : kDefaultEnuTileSizeM) {}

ChunkCoord ChunkedStaticBvh::WorldToChunk(float x, float y) const {
    return {
        static_cast<int32_t>(std::floor(static_cast<double>(x) / static_cast<double>(tile_size_m_))),
        static_cast<int32_t>(std::floor(static_cast<double>(y) / static_cast<double>(tile_size_m_))),
    };
}

void ChunkedStaticBvh::RegisterLoadedChunk(ChunkCoord chunk) {
    loaded_chunks_.insert(chunk);
}

void ChunkedStaticBvh::UnloadChunk(ChunkCoord chunk) {
    loaded_chunks_.erase(chunk);
    auto it = chunks_.find(chunk);
    if (it != chunks_.end()) {
        // Remove chunk references from proxy records.
        for (const auto& kv : it->second.proxy_aabbs) {
            auto rec_it = proxy_records_.find(kv.first);
            if (rec_it != proxy_records_.end()) {
                auto& chs = rec_it->second.chunks;
                chs.erase(std::remove(chs.begin(), chs.end(), chunk), chs.end());
            }
        }
        chunks_.erase(it);
    }
}

bool ChunkedStaticBvh::IsChunkLoaded(ChunkCoord chunk) const {
    return loaded_chunks_.find(chunk) != loaded_chunks_.end();
}

void ChunkedStaticBvh::InsertStaticProxy(const CollisionProxy& proxy, const Transform3f& world_pose) {
    const ProxyKey key = proxy.Key();
    RemoveStaticProxy(key);

    const Aabb3f world_aabb = proxy.ComputeWorldAabb(world_pose);
    if (!world_aabb.IsValid()) return;

    const ChunkCoord c_min = WorldToChunk(world_aabb.min.x, world_aabb.min.y);
    const ChunkCoord c_max = WorldToChunk(world_aabb.max.x, world_aabb.max.y);

    StaticProxyRecord rec;
    rec.world_pose = world_pose;
    rec.world_aabb = world_aabb;

    for (int32_t cx = c_min.x; cx <= c_max.x; ++cx) {
        for (int32_t cy = c_min.y; cy <= c_max.y; ++cy) {
            ChunkCoord cc{cx, cy};
            loaded_chunks_.insert(cc);
            ChunkData& cd = chunks_[cc];
            cd.proxy_aabbs[key] = world_aabb;
            cd.dirty = true;
            rec.chunks.push_back(cc);
        }
    }
    proxy_records_[key] = std::move(rec);
}

void ChunkedStaticBvh::RemoveStaticProxy(const ProxyKey& key) {
    auto it = proxy_records_.find(key);
    if (it == proxy_records_.end()) return;
    for (const ChunkCoord& cc : it->second.chunks) {
        auto cit = chunks_.find(cc);
        if (cit != chunks_.end()) {
            cit->second.proxy_aabbs.erase(key);
            cit->second.dirty = true;
        }
    }
    proxy_records_.erase(it);
}

void ChunkedStaticBvh::RemoveStaticEntity(EntityId entity) {
    std::vector<ProxyKey> to_remove;
    for (const auto& kv : proxy_records_) {
        if (kv.first.entity == entity) {
            to_remove.push_back(kv.first);
        }
    }
    for (const auto& k : to_remove) {
        RemoveStaticProxy(k);
    }
}

void ChunkedStaticBvh::Clear() {
    loaded_chunks_.clear();
    chunks_.clear();
    proxy_records_.clear();
}

int32_t ChunkedStaticBvh::BuildBvhNode(std::vector<BvhEntry>& entries,
                                       std::vector<BvhNode>& nodes,
                                       uint32_t start,
                                       uint32_t count) {
    const int32_t node_idx = static_cast<int32_t>(nodes.size());
    nodes.push_back({});

    Aabb3f bounds;
    Aabb3f centroid_bounds;
    for (uint32_t i = start; i < start + count; ++i) {
        bounds.Expand(entries[i].aabb);
        centroid_bounds.Expand(entries[i].aabb.Center());
    }
    nodes[node_idx].bounds = bounds;

    constexpr uint32_t kLeafMaxEntries = 4;
    if (count <= kLeafMaxEntries) {
        nodes[node_idx].first_entry = start;
        nodes[node_idx].entry_count = count;
        return node_idx;
    }

    Vec3f ext = centroid_bounds.max - centroid_bounds.min;
    int axis = 0;
    if (ext.y > ext.x && ext.y >= ext.z) axis = 1;
    else if (ext.z > ext.x && ext.z > ext.y) axis = 2;

    uint32_t mid = start + count / 2;
    auto axis_val = [axis](const BvhEntry& e) -> float {
        Vec3f c = e.aabb.Center();
        return axis == 0 ? c.x : (axis == 1 ? c.y : c.z);
    };

    std::nth_element(entries.begin() + start,
                     entries.begin() + mid,
                     entries.begin() + start + count,
                     [&](const BvhEntry& lhs, const BvhEntry& rhs) {
                         float lv = axis_val(lhs);
                         float rv = axis_val(rhs);
                         if (lv != rv) return lv < rv;
                         return lhs.key < rhs.key;
                     });

    int32_t left = BuildBvhNode(entries, nodes, start, mid - start);
    int32_t right = BuildBvhNode(entries, nodes, mid, start + count - mid);
    nodes[node_idx].left = left;
    nodes[node_idx].right = right;
    return node_idx;
}

void ChunkedStaticBvh::RebuildChunk(ChunkData& chunk) const {
    chunk.entries.clear();
    chunk.nodes.clear();
    chunk.entries.reserve(chunk.proxy_aabbs.size());
    for (const auto& kv : chunk.proxy_aabbs) {
        chunk.entries.push_back({kv.first, kv.second});
    }
    if (!chunk.entries.empty()) {
        chunk.nodes.reserve(chunk.entries.size() * 2);
        BuildBvhNode(chunk.entries, chunk.nodes, 0, static_cast<uint32_t>(chunk.entries.size()));
    }
    chunk.dirty = false;
}

void ChunkedStaticBvh::RebuildDirtyChunks() {
    for (auto& kv : chunks_) {
        if (kv.second.dirty) {
            RebuildChunk(kv.second);
        }
    }
}

void ChunkedStaticBvh::QueryBvhNode(const ChunkData& chunk,
                                    int32_t node_idx,
                                    const Aabb3f& query_aabb,
                                    std::vector<ProxyKey>& out_keys) {
    if (node_idx < 0 || static_cast<size_t>(node_idx) >= chunk.nodes.size()) return;
    const BvhNode& node = chunk.nodes[node_idx];
    if (!node.bounds.Intersects(query_aabb)) return;

    if (node.IsLeaf()) {
        for (uint32_t i = node.first_entry; i < node.first_entry + node.entry_count; ++i) {
            if (chunk.entries[i].aabb.Intersects(query_aabb)) {
                out_keys.push_back(chunk.entries[i].key);
            }
        }
        return;
    }
    QueryBvhNode(chunk, node.left, query_aabb, out_keys);
    QueryBvhNode(chunk, node.right, query_aabb, out_keys);
}

bool ChunkedStaticBvh::QueryAabb(const Aabb3f& query_aabb,
                                 std::vector<ProxyKey>& out_keys,
                                 BroadphaseError* error_out) const {
    out_keys.clear();
    if (!query_aabb.IsValid()) {
        if (error_out) *error_out = {};
        return true;
    }

    const ChunkCoord c_min = WorldToChunk(query_aabb.min.x, query_aabb.min.y);
    const ChunkCoord c_max = WorldToChunk(query_aabb.max.x, query_aabb.max.y);

    std::vector<ChunkCoord> missing;
    for (int32_t cx = c_min.x; cx <= c_max.x; ++cx) {
        for (int32_t cy = c_min.y; cy <= c_max.y; ++cy) {
            ChunkCoord cc{cx, cy};
            if (require_chunk_coverage_ && !IsChunkLoaded(cc)) {
                missing.push_back(cc);
                continue;
            }
            auto it = chunks_.find(cc);
            if (it == chunks_.end()) continue;
            if (it->second.dirty) {
                RebuildChunk(it->second);
            }
            if (!it->second.nodes.empty()) {
                QueryBvhNode(it->second, 0, query_aabb, out_keys);
            }
        }
    }

    // Deduplicate cross-chunk proxies by (entity.id, entity.generation, part_id) deterministically.
    std::sort(out_keys.begin(), out_keys.end());
    out_keys.erase(std::unique(out_keys.begin(), out_keys.end()), out_keys.end());

    if (!missing.empty()) {
        if (error_out) {
            error_out->code = SimErrorCode::kMapAssetMissing;
            error_out->missing_chunks = missing;
            std::ostringstream oss;
            oss << "Missing static collision chunk(s):";
            for (const auto& mc : missing) {
                oss << " (" << mc.x << "," << mc.y << ")";
            }
            error_out->message = oss.str();
        }
        return false;
    }

    if (error_out) *error_out = {};
    return true;
}

std::optional<Transform3f> ChunkedStaticBvh::FindStaticPose(const ProxyKey& key) const {
    auto it = proxy_records_.find(key);
    if (it == proxy_records_.end()) return std::nullopt;
    return it->second.world_pose;
}

std::optional<Aabb3f> ChunkedStaticBvh::FindStaticAabb(const ProxyKey& key) const {
    auto it = proxy_records_.find(key);
    if (it == proxy_records_.end()) return std::nullopt;
    return it->second.world_aabb;
}

// ------------------------- DynamicSpatialHash -------------------------

DynamicSpatialHash::DynamicSpatialHash(float cell_size_m)
    : cell_size_m_(cell_size_m > 1e-3f ? cell_size_m : 8.0f) {}

int32_t DynamicSpatialHash::ToCell(float v) const {
    return static_cast<int32_t>(std::floor(static_cast<double>(v) / static_cast<double>(cell_size_m_)));
}

void DynamicSpatialHash::Clear() {
    entries_.clear();
    grid_.clear();
    proxy_cells_.clear();
    overflow_proxies_.clear();
}

void DynamicSpatialHash::UnlinkCells(const ProxyKey& key) {
    auto pit = proxy_cells_.find(key);
    if (pit != proxy_cells_.end()) {
        for (const CellCoord& c : pit->second) {
            auto git = grid_.find(c);
            if (git != grid_.end()) {
                auto& vec = git->second;
                vec.erase(std::remove(vec.begin(), vec.end(), key), vec.end());
                if (vec.empty()) {
                    grid_.erase(git);
                }
            }
        }
        proxy_cells_.erase(pit);
    }
    overflow_proxies_.erase(
        std::remove(overflow_proxies_.begin(), overflow_proxies_.end(), key),
        overflow_proxies_.end());
}

void DynamicSpatialHash::InsertOrUpdate(const ProxyKey& key, const Aabb3f& swept_aabb) {
    if (!swept_aabb.IsValid()) return;
    UnlinkCells(key);
    entries_[key] = swept_aabb;

    const int32_t min_x = ToCell(swept_aabb.min.x);
    const int32_t max_x = ToCell(swept_aabb.max.x);
    const int32_t min_y = ToCell(swept_aabb.min.y);
    const int32_t max_y = ToCell(swept_aabb.max.y);
    const int32_t min_z = ToCell(swept_aabb.min.z);
    const int32_t max_z = ToCell(swept_aabb.max.z);

    const int64_t nx = static_cast<int64_t>(max_x) - min_x + 1;
    const int64_t ny = static_cast<int64_t>(max_y) - min_y + 1;
    const int64_t nz = static_cast<int64_t>(max_z) - min_z + 1;

    if (nx > kMaxCellsPerProxy || ny > kMaxCellsPerProxy || nz > kMaxCellsPerProxy ||
        (nx * ny * nz) > kMaxCellsPerProxy) {
        overflow_proxies_.push_back(key);
        return;
    }

    auto& cells = proxy_cells_[key];
    cells.reserve(static_cast<size_t>(nx * ny * nz));
    for (int32_t x = min_x; x <= max_x; ++x) {
        for (int32_t y = min_y; y <= max_y; ++y) {
            for (int32_t z = min_z; z <= max_z; ++z) {
                CellCoord cc{x, y, z};
                grid_[cc].push_back(key);
                cells.push_back(cc);
            }
        }
    }
}

void DynamicSpatialHash::Remove(const ProxyKey& key) {
    UnlinkCells(key);
    entries_.erase(key);
}

void DynamicSpatialHash::QueryAabb(const Aabb3f& query_aabb, std::vector<ProxyKey>& out_keys) const {
    out_keys.clear();
    if (!query_aabb.IsValid()) return;

    const int32_t min_x = ToCell(query_aabb.min.x);
    const int32_t max_x = ToCell(query_aabb.max.x);
    const int32_t min_y = ToCell(query_aabb.min.y);
    const int32_t max_y = ToCell(query_aabb.max.y);
    const int32_t min_z = ToCell(query_aabb.min.z);
    const int32_t max_z = ToCell(query_aabb.max.z);

    const int64_t nx = static_cast<int64_t>(max_x) - min_x + 1;
    const int64_t ny = static_cast<int64_t>(max_y) - min_y + 1;
    const int64_t nz = static_cast<int64_t>(max_z) - min_z + 1;

    if (nx > kMaxCellsPerProxy || ny > kMaxCellsPerProxy || nz > kMaxCellsPerProxy ||
        (nx * ny * nz) > kMaxCellsPerProxy) {
        for (const auto& kv : entries_) {
            if (kv.second.Intersects(query_aabb)) {
                out_keys.push_back(kv.first);
            }
        }
    } else {
        for (int32_t x = min_x; x <= max_x; ++x) {
            for (int32_t y = min_y; y <= max_y; ++y) {
                for (int32_t z = min_z; z <= max_z; ++z) {
                    auto git = grid_.find(CellCoord{x, y, z});
                    if (git == grid_.end()) continue;
                    for (const ProxyKey& k : git->second) {
                        auto eit = entries_.find(k);
                        if (eit != entries_.end() && eit->second.Intersects(query_aabb)) {
                            out_keys.push_back(k);
                        }
                    }
                }
            }
        }
        for (const ProxyKey& k : overflow_proxies_) {
            auto eit = entries_.find(k);
            if (eit != entries_.end() && eit->second.Intersects(query_aabb)) {
                out_keys.push_back(k);
            }
        }
    }

    std::sort(out_keys.begin(), out_keys.end());
    out_keys.erase(std::unique(out_keys.begin(), out_keys.end()), out_keys.end());
}

std::optional<Aabb3f> DynamicSpatialHash::FindSweptAabb(const ProxyKey& key) const {
    auto it = entries_.find(key);
    if (it == entries_.end()) return std::nullopt;
    return it->second;
}

// ------------------------- Pair Generation -------------------------

bool GenerateBroadphasePairs(const CollisionProxyRegistry& registry,
                             const DynamicSpatialHash& dynamic_hash,
                             const ChunkedStaticBvh& static_bvh,
                             std::vector<CandidatePair>& out_pairs,
                             BroadphaseError* error_out) {
    out_pairs.clear();
    if (error_out) *error_out = {};

    std::vector<ProxyKey> dyn_hits;
    std::vector<ProxyKey> static_hits;

    for (const auto& kv : dynamic_hash.AllEntries()) {
        const ProxyKey& key_a = kv.first;
        const Aabb3f& aabb_a = kv.second;
        const CollisionProxy* proxy_a = registry.FindProxy(key_a);
        if (!proxy_a) continue;

        // Dynamic vs Dynamic
        dynamic_hash.QueryAabb(aabb_a, dyn_hits);
        for (const ProxyKey& key_b : dyn_hits) {
            if (key_b <= key_a) continue;  // Only emit canonical (a < b) once.
            const CollisionProxy* proxy_b = registry.FindProxy(key_b);
            if (!proxy_b) continue;
            CollisionPolicy pol = registry.PairMatrix().ResolvePolicy(*proxy_a, *proxy_b);
            if (pol == CollisionPolicy::kIgnore) continue;
            out_pairs.push_back(CandidatePair::MakeCanonical(key_a, key_b, pol));
        }

        // Dynamic vs Static (ChunkedStaticBvh with missing-chunk validation)
        BroadphaseError static_err;
        if (!static_bvh.QueryAabb(aabb_a, static_hits, &static_err)) {
            if (error_out) *error_out = static_err;
            return false;
        }
        for (const ProxyKey& key_b : static_hits) {
            const CollisionProxy* proxy_b = registry.FindProxy(key_b);
            if (!proxy_b) continue;
            CollisionPolicy pol = registry.PairMatrix().ResolvePolicy(*proxy_a, *proxy_b);
            if (pol == CollisionPolicy::kIgnore) continue;
            out_pairs.push_back(CandidatePair::MakeCanonical(key_a, key_b, pol));
        }
    }

    // Final deterministic canonical sort & dedup.
    std::sort(out_pairs.begin(), out_pairs.end());
    out_pairs.erase(std::unique(out_pairs.begin(), out_pairs.end()), out_pairs.end());
    return true;
}

}  // namespace gs
