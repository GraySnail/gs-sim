#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "engine/assets/mesh_asset.hpp"
#include "engine/core/math/geo_coord.hpp"
#include "engine/core/math/math_types.hpp"

namespace gs {

struct ChunkId {
    int32_t tile_x = 0;
    int32_t tile_y = 0;

    bool operator==(const ChunkId& o) const {
        return tile_x == o.tile_x && tile_y == o.tile_y;
    }
    bool operator!=(const ChunkId& o) const { return !(*this == o); }
    bool operator<(const ChunkId& o) const {
        return tile_x != o.tile_x ? tile_x < o.tile_x : tile_y < o.tile_y;
    }

    std::string ToString() const {
        return "tile_" + std::to_string(tile_x) + "_" + std::to_string(tile_y);
    }
};

// 5 residency distance tiers matching docs/rendering-architecture.md.
enum class ResidencyTier : uint8_t {
    kCore = 0,      // 0 - 100 m: near-field geometry & full sensor proxies
    kActive = 1,    // 100 - 300 m: medium detail, key silhouettes preserved
    kPreload = 2,   // 300 - 800 m: async read, decompress, upload
    kFarHlod = 3,   // 800 - 2000 m: HLOD and low-detail silhouette
    kRelease = 4,   // > 2000 m (+ hysteresis): release visual resources when unreferenced
};

// Explicit chunk streaming lifecycle state machine.
enum class ChunkResidencyState : uint8_t {
    kUnloaded = 0,
    kRequested = 1,
    kCpuReady = 2,
    kGpuReady = 3,
    kPublished = 4,
    kRetired = 5,
};

struct StreamingConfig {
    float core_radius_m = 100.0f;
    float active_radius_m = 300.0f;
    float preload_radius_m = 800.0f;
    float far_hlod_radius_m = 2000.0f;
    float hysteresis_m = 25.0f;
    float default_lookahead_s = 5.0f;
    float tile_size_m = kDefaultEnuTileSizeM;
    // When true, tiles within core/active range that are absent from the map manifest
    // generate explicit MissingChunkError reports instead of being silently ignored.
    bool report_missing_grid_chunks = false;
};

struct StreamingViewpoint {
    Vec3d position{};             // ENU meters
    Vec3f velocity_mps{};         // ENU m/s
    float lookahead_s = 5.0f;     // Prefetch lookahead horizon in seconds
    float extra_sensor_range_m = 0.0f;
    std::vector<Vec3d> route_waypoints;  // Optional planned route ahead of position
};

struct MissingChunkError {
    std::string map_version;
    ChunkId chunk_id{};
    ResidencyTier required_tier = ResidencyTier::kCore;
    std::string message;
};

struct ChunkRecord {
    ChunkId id{};
    std::string chunk_name;
    std::string map_version;
    Aabb3f bounds{};
    ChunkResidencyState state = ChunkResidencyState::kUnloaded;
    ResidencyTier current_tier = ResidencyTier::kRelease;
    ResidencyTier target_tier = ResidencyTier::kRelease;
    float last_distance_m = 1e9f;
    uint64_t request_generation = 0;
    uint64_t published_snapshot_version = 0;
    uint32_t in_flight_refs = 0;
    bool present_in_manifest = true;
};

struct StreamingUpdateReport {
    std::vector<ChunkId> newly_requested;
    std::vector<ChunkId> cancelled_prefetches;
    std::vector<ChunkId> newly_retired;
    std::vector<ChunkId> unloaded_chunks;
    std::vector<MissingChunkError> missing_chunks;
};

struct StreamingStats {
    size_t total_manifest_chunks = 0;
    size_t unloaded_count = 0;
    size_t requested_count = 0;
    size_t cpu_ready_count = 0;
    size_t gpu_ready_count = 0;
    size_t published_count = 0;
    size_t retired_count = 0;
    uint64_t total_cancelled_prefetches = 0;
    uint64_t total_missing_chunk_errors = 0;
};

class ChunkStreamer {
public:
    explicit ChunkStreamer(StreamingConfig config = {});

    // Bind streamer to a published map package (single version only; resets prior state).
    void LoadManifest(const MapPackageManifest& manifest);

    // Manually register a chunk entry (useful for unit tests or incremental manifests).
    void RegisterChunk(const ChunkId& id, const Aabb3f& bounds, const std::string& name = "");

    // Declare that a chunk must exist in the current map (for explicit missing-chunk validation).
    std::optional<MissingChunkError> RequireChunk(const ChunkId& id,
                                                  ResidencyTier required_tier = ResidencyTier::kCore);

    // Pure distance -> tier classification with optional hysteresis relative to prior tier.
    ResidencyTier ClassifyDistance(float distance_m,
                                   ResidencyTier previous_tier = ResidencyTier::kRelease) const;

    // Velocity lookahead distance: speed_mps * lookahead_s (e.g. 120 km/h * 5 s = 166.67 m).
    static float ComputeLookaheadDistance(float speed_mps, float lookahead_s);

    // Evaluate all viewpoints (with velocity/route lookahead), schedule requests, cancel stale
    // prefetches, retire out-of-range chunks, and emit explicit missing-chunk errors.
    StreamingUpdateReport Update(const std::vector<StreamingViewpoint>& viewpoints,
                                 uint64_t current_snapshot_version = 0);

    // State machine transitions: Requested -> CpuReady -> GpuReady -> Published -> Retired.
    bool MarkCpuReady(const ChunkId& id, uint64_t expected_generation = 0);
    bool MarkGpuReady(const ChunkId& id, uint64_t expected_generation = 0);

    // Explicit failure notification when I/O or manifest verification fails for a requested chunk.
    // Never falls back to procedural generation; records explicit (map_version, chunk_id) error.
    MissingChunkError ReportChunkLoadFailure(const ChunkId& id, const std::string& reason);

    // Publish all GpuReady chunks at an explicit snapshot version boundary, and finalize
    // unloading of Retired chunks with zero in-flight references.
    std::vector<ChunkId> CommitSnapshotBoundary(uint64_t snapshot_version);

    // In-flight snapshot reference counting for safe deferred unloading of Retired chunks.
    bool AcquireChunkRef(const ChunkId& id);
    bool ReleaseChunkRef(const ChunkId& id);

    std::optional<ChunkRecord> GetChunk(const ChunkId& id) const;
    const std::string& MapVersion() const { return map_version_; }
    const StreamingConfig& Config() const { return config_; }
    StreamingStats GetStats() const;
    const std::vector<MissingChunkError>& MissingErrors() const { return missing_errors_; }

private:
    float ComputeEffectiveDistanceToChunk(const Aabb3f& bounds,
                                          const std::vector<StreamingViewpoint>& viewpoints) const;

    StreamingConfig config_{};
    std::string map_version_;
    uint64_t next_request_gen_ = 1;
    uint64_t total_cancelled_prefetches_ = 0;
    std::map<ChunkId, ChunkRecord> chunks_;
    std::vector<MissingChunkError> missing_errors_;
};

}  // namespace gs
