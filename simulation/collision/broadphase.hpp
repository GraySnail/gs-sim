#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/core/math/geo_coord.hpp"
#include "engine/core/math/math_types.hpp"
#include "engine/core/types/common_types.hpp"
#include "simulation/collision/collision_proxy.hpp"

namespace gs {

struct ChunkCoord {
    int32_t x = 0;
    int32_t y = 0;

    bool operator==(const ChunkCoord& o) const { return x == o.x && y == o.y; }
    bool operator!=(const ChunkCoord& o) const { return !(*this == o); }
    bool operator<(const ChunkCoord& o) const {
        return x != o.x ? x < o.x : y < o.y;
    }
};

struct BroadphaseError {
    SimErrorCode code = SimErrorCode::kOk;
    std::string message;
    std::vector<ChunkCoord> missing_chunks;

    bool Ok() const { return code == SimErrorCode::kOk; }
};

struct SweptAabbInfo {
    Aabb3f aabb{};
    bool is_pure_translation = true;
    bool is_teleport_landing_only = false;
    float rotation_radius_m = 0.0f;
    float accel_error_bound_m = 0.0f;
};

struct CandidatePair {
    ProxyKey a{};
    ProxyKey b{};
    CollisionPolicy policy = CollisionPolicy::kIgnore;

    static CandidatePair MakeCanonical(const ProxyKey& k0, const ProxyKey& k1, CollisionPolicy p) {
        if (k1 < k0) {
            return {k1, k0, p};
        }
        return {k0, k1, p};
    }

    bool operator==(const CandidatePair& o) const {
        return a == o.a && b == o.b;
    }
    bool operator<(const CandidatePair& o) const {
        if (a != o.a) return a < o.a;
        return b < o.b;
    }
};

// Build conservative swept AABB over a MotionSegment.
// - Pure constant-orientation linear translation: exact union of start and end world AABBs.
// - Rotating or accelerating: expands conservatively by max_rotation_radius + accel_error_bound.
// - Breakpoint/teleport segment (seg.is_breakpoint): landing-pose AABB only (no swept volume).
SweptAabbInfo ComputeConservativeSweptAabb(const CollisionProxy& proxy,
                                           const MotionSegment& seg,
                                           float extra_margin_m = 0.0f);

// Local subdivision fallback swept AABB when motion bounds are unreliable or strongly curved.
Aabb3f ComputeSubdividedSweptAabb(const CollisionProxy& proxy,
                                  const MotionSegment& seg,
                                  uint32_t subdivisions,
                                  float extra_margin_m = 0.0f);

// 256 m tile-chunked Static BVH with cross-chunk deduplication by (entity, part_id)
// and explicit missing-chunk validation.
class ChunkedStaticBvh {
public:
    explicit ChunkedStaticBvh(float tile_size_m = kDefaultEnuTileSizeM);

    float TileSizeM() const { return tile_size_m_; }
    ChunkCoord WorldToChunk(float x, float y) const;

    // Chunk residency tracking for missing-chunk validation.
    void RegisterLoadedChunk(ChunkCoord chunk);
    void UnloadChunk(ChunkCoord chunk);
    bool IsChunkLoaded(ChunkCoord chunk) const;
    void SetRequireChunkCoverage(bool require) { require_chunk_coverage_ = require; }
    bool RequireChunkCoverage() const { return require_chunk_coverage_; }

    // Insert/update a static proxy across every 256 m chunk overlapped by its world AABB.
    // Automatically registers overlapped chunks as loaded.
    void InsertStaticProxy(const CollisionProxy& proxy, const Transform3f& world_pose);
    void RemoveStaticProxy(const ProxyKey& key);
    void RemoveStaticEntity(EntityId entity);
    void Clear();

    // Rebuild BVH trees for any modified chunks.
    void RebuildDirtyChunks();

    // Query static proxies intersecting query_aabb.
    // Deduplicates cross-chunk proxies by ProxyKey and sorts deterministically.
    // Returns false and populates error_out (SimErrorCode::kMapAssetMissing) if
    // RequireChunkCoverage() is true and any overlapped chunk is unloaded.
    bool QueryAabb(const Aabb3f& query_aabb,
                   std::vector<ProxyKey>& out_keys,
                   BroadphaseError* error_out = nullptr) const;

    std::optional<Transform3f> FindStaticPose(const ProxyKey& key) const;
    std::optional<Aabb3f> FindStaticAabb(const ProxyKey& key) const;
    size_t ProxyCount() const { return proxy_records_.size(); }
    size_t LoadedChunkCount() const { return loaded_chunks_.size(); }

private:
    struct BvhEntry {
        ProxyKey key{};
        Aabb3f aabb{};
    };

    struct BvhNode {
        Aabb3f bounds{};
        int32_t left = -1;
        int32_t right = -1;
        uint32_t first_entry = 0;
        uint32_t entry_count = 0;
        bool IsLeaf() const { return entry_count > 0; }
    };

    struct ChunkData {
        std::map<ProxyKey, Aabb3f> proxy_aabbs;
        std::vector<BvhEntry> entries;
        std::vector<BvhNode> nodes;
        bool dirty = false;
    };

    struct StaticProxyRecord {
        Transform3f world_pose{};
        Aabb3f world_aabb{};
        std::vector<ChunkCoord> chunks;
    };

    static int32_t BuildBvhNode(std::vector<BvhEntry>& entries,
                                std::vector<BvhNode>& nodes,
                                uint32_t start,
                                uint32_t count);
    static void QueryBvhNode(const ChunkData& chunk,
                             int32_t node_idx,
                             const Aabb3f& query_aabb,
                             std::vector<ProxyKey>& out_keys);
    void RebuildChunk(ChunkData& chunk) const;

    float tile_size_m_ = kDefaultEnuTileSizeM;
    bool require_chunk_coverage_ = false;
    std::set<ChunkCoord> loaded_chunks_;
    mutable std::map<ChunkCoord, ChunkData> chunks_;
    std::map<ProxyKey, StaticProxyRecord> proxy_records_;
};

// Uniform 3D spatial hash for moving dynamic proxies' swept AABBs.
class DynamicSpatialHash {
public:
    explicit DynamicSpatialHash(float cell_size_m = 8.0f);

    float CellSizeM() const { return cell_size_m_; }

    void Clear();
    void InsertOrUpdate(const ProxyKey& key, const Aabb3f& swept_aabb);
    void Remove(const ProxyKey& key);

    // Query dynamic proxies whose swept AABB intersects query_aabb.
    // Returns deduplicated, deterministically sorted ProxyKeys.
    void QueryAabb(const Aabb3f& query_aabb, std::vector<ProxyKey>& out_keys) const;

    std::optional<Aabb3f> FindSweptAabb(const ProxyKey& key) const;
    const std::map<ProxyKey, Aabb3f>& AllEntries() const { return entries_; }
    size_t Size() const { return entries_.size(); }

private:
    struct CellCoord {
        int32_t x = 0;
        int32_t y = 0;
        int32_t z = 0;
        bool operator==(const CellCoord& o) const {
            return x == o.x && y == o.y && z == o.z;
        }
    };

    struct CellCoordHash {
        size_t operator()(const CellCoord& c) const noexcept {
            uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(c.x)) * 73856093ULL;
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(c.y)) * 19349663ULL;
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(c.z)) * 83492791ULL;
            return static_cast<size_t>(h);
        }
    };

    static constexpr int64_t kMaxCellsPerProxy = 128;

    int32_t ToCell(float v) const;
    void UnlinkCells(const ProxyKey& key);

    float cell_size_m_ = 8.0f;
    std::map<ProxyKey, Aabb3f> entries_;
    std::unordered_map<CellCoord, std::vector<ProxyKey>, CellCoordHash> grid_;
    std::unordered_map<ProxyKey, std::vector<CellCoord>, ProxyKeyHash> proxy_cells_;
    std::vector<ProxyKey> overflow_proxies_;
};

// Generate canonicalized, deduplicated, deterministically sorted broadphase candidate pairs
// across dynamic-dynamic (DynamicSpatialHash) and dynamic-static (ChunkedStaticBvh) proxies.
bool GenerateBroadphasePairs(const CollisionProxyRegistry& registry,
                             const DynamicSpatialHash& dynamic_hash,
                             const ChunkedStaticBvh& static_bvh,
                             std::vector<CandidatePair>& out_pairs,
                             BroadphaseError* error_out = nullptr);

}  // namespace gs
