#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "engine/assets/mesh_asset.hpp"
#include "engine/core/math/math_types.hpp"
#include "engine/streaming/chunk_streamer.hpp"

namespace gs {

// Pure-CPU, zero-GPU triangle mesh payload for registering static map chunk colliders
// in JoltPhysicsBackend (both gs_sim_server and gs_sim_nogpu).
struct StaticMeshData {
    std::vector<Vec3f> vertices;
    std::vector<uint32_t> indices;  // Triangle list (multiple of 3)
    Aabb3f bounds{};

    size_t TriangleCount() const { return indices.size() / 3u; }
    bool Empty() const { return vertices.empty() || indices.size() < 3u; }

    static StaticMeshData FromMeshGeometry(const MeshGeometry& geom);
};

enum class ColliderOpKind : uint8_t {
    kRegister = 0,
    kUnregister = 1,
};

// Pending add/remove operation emitted by CollisionChunkStreamer for Wave 2A / SimEngineApp
// to register or unregister Jolt kStaticMesh proxies on the simulation thread.
struct PendingColliderOp {
    ColliderOpKind kind = ColliderOpKind::kRegister;
    ChunkId chunk_id{};
    std::string chunk_name;
    uint32_t proxy_id = 0;
    uint64_t request_generation = 0;
    StaticMeshData mesh;
};

struct CollisionStreamingConfig {
    StreamingConfig streaming{};
    uint32_t proxy_id_base = 200000u;
    bool allow_candidate_maps = true;
    // When a chunk manifest entry omits collision_path, fall back to visual_path if present.
    bool fallback_to_visual_path = true;
    // When loading builtin/straight_road_v1, synthesize builtin road collision geometry off-thread.
    bool generate_builtin_road_mesh = true;
};

struct CollisionStreamingStats {
    size_t manifest_chunks = 0;
    size_t pending_loads = 0;
    size_t active_colliders = 0;
    uint64_t total_loaded = 0;
    uint64_t total_evicted = 0;
    uint64_t total_cancelled = 0;
    uint64_t total_failed = 0;
};

using ColliderOpCallback = std::function<void(const PendingColliderOp&)>;

// GPU-independent, asynchronous map collision chunk streamer.
// Consumes ChunkStreamer tile load/evict events (either internally via Update/UpdateForEgo
// or externally via NotifyChunksRequested/NotifyChunksEvicted), loads GLB/glTF collision
// meshes on a dedicated background worker thread, and exposes lock-minimal PollReady() +
// DrainPendingColliderOps() so simulation ticks never stall on disk I/O or mesh parsing.
class CollisionChunkStreamer {
public:
    explicit CollisionChunkStreamer(CollisionStreamingConfig config = {});
    ~CollisionChunkStreamer();

    CollisionChunkStreamer(const CollisionChunkStreamer&) = delete;
    CollisionChunkStreamer& operator=(const CollisionChunkStreamer&) = delete;

    // Load and bind a standalone map.json package (or builtin/straight_road_v1).
    bool LoadMapPackage(const std::string& map_package_ref,
                        const std::string& base_dir = "",
                        const std::string& expected_map_version = "",
                        std::string* error_out = nullptr);

    // Bind directly to an already-loaded MapPackageManifest (useful for shared manifest
    // pipelines or unit tests).
    bool LoadManifest(const MapPackageManifest& manifest, std::string* error_out = nullptr);

    // Clear resident colliders (emitting kUnregister ops for active chunks) and reset streamer.
    void Reset();

    // Stop the background loader thread cleanly (also invoked by destructor).
    void Shutdown();

    // Optional callback invoked by DispatchPendingColliderOps().
    void SetColliderOpCallback(ColliderOpCallback cb);

    // Non-blocking main-thread update: drives internal ChunkStreamer, schedules background
    // loads for newly requested chunks, cancels stale prefetches, emits unregister ops for
    // evicted chunks, and non-blockingly polls completed background loads.
    StreamingUpdateReport Update(const std::vector<StreamingViewpoint>& viewpoints,
                                 uint64_t snapshot_version = 0);

    // Convenience single-ego update with velocity lookahead.
    StreamingUpdateReport UpdateForEgo(const Vec3d& ego_pos_enu,
                                       const Vec3f& ego_vel_mps,
                                       uint64_t snapshot_version = 0,
                                       float lookahead_s = 5.0f);

    // External bridge hooks: allow an external ChunkStreamer / MapStreamingSceneBridge to
    // push newly published/requested and newly evicted tile events directly.
    void NotifyChunksRequested(const std::vector<ChunkId>& chunk_ids);
    void NotifyChunksEvicted(const std::vector<ChunkId>& chunk_ids);

    // Non-blocking poll of completed background mesh loads. Never waits on disk I/O.
    // Returns the number of newly completed jobs processed on this call.
    size_t PollReady(uint64_t snapshot_version = 0);

    // Drain all pending kRegister / kUnregister collider operations in deterministic order.
    std::vector<PendingColliderOp> DrainPendingColliderOps();

    // Drain pending collider operations and invoke the registered ColliderOpCallback for each.
    size_t DispatchPendingColliderOps();

    // Wait until all currently queued/in-flight background jobs have finished (for tests/tools).
    // Returns true if idle before timeout_ms, false on timeout.
    bool WaitForPendingLoads(uint32_t timeout_ms = 5000);

    bool IsMapLoaded() const { return map_loaded_; }
    const MapPackageManifest& Manifest() const { return manifest_; }
    const ChunkStreamer& Streamer() const { return streamer_; }
    CollisionStreamingStats Stats() const;
    bool HasActiveCollider(const ChunkId& id) const;
    std::optional<uint32_t> ProxyIdForChunk(const ChunkId& id) const;
    std::vector<ChunkId> ActiveColliderChunks() const;

private:
    struct ChunkCollisionSpec {
        ChunkId id{};
        std::string chunk_name;
        uint32_t proxy_id = 0;
        std::string collision_path;
        std::string visual_path;
        std::string sha256;
        Aabb3f bounds{};
        bool is_builtin = false;
    };

    struct LoadJob {
        ChunkId id{};
        uint64_t generation = 0;
        uint64_t session_id = 0;
        ChunkCollisionSpec spec;
        std::string root_directory;
        bool fallback_to_visual_path = true;
        bool generate_builtin_road_mesh = true;
    };

    struct CompletedLoad {
        ChunkId id{};
        uint64_t generation = 0;
        uint64_t session_id = 0;
        uint32_t proxy_id = 0;
        std::string chunk_name;
        bool ok = false;
        std::string error;
        StaticMeshData mesh;
    };

    void EnsureWorkerStarted();
    void WorkerLoop();
    static CompletedLoad ExecuteLoadJob(const LoadJob& job);
    void EnqueueLoadLocked(const ChunkCollisionSpec& spec, uint64_t generation);
    void EmitUnregisterIfActive(const ChunkId& id);

    CollisionStreamingConfig config_{};
    ChunkStreamer streamer_;
    MapPackageManifest manifest_{};
    bool map_loaded_ = false;
    uint64_t session_id_ = 1;
    uint64_t external_gen_counter_ = 1;

    std::map<ChunkId, ChunkCollisionSpec> chunk_specs_;
    std::map<ChunkId, uint64_t> in_flight_generations_;
    std::map<ChunkId, uint32_t> active_colliders_;
    std::vector<PendingColliderOp> pending_ops_;
    ColliderOpCallback collider_op_cb_;

    CollisionStreamingStats stats_{};

    mutable std::mutex queue_mutex_;
    std::condition_variable job_cv_;
    std::condition_variable idle_cv_;
    std::deque<LoadJob> job_queue_;
    std::vector<CompletedLoad> completed_queue_;
    size_t active_worker_jobs_ = 0;
    bool stop_requested_ = false;
    bool worker_started_ = false;
    std::thread worker_thread_;
};

}  // namespace gs
