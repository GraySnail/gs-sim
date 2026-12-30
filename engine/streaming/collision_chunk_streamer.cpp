#include "engine/streaming/collision_chunk_streamer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <utility>

namespace fs = std::filesystem;

namespace gs {

StaticMeshData StaticMeshData::FromMeshGeometry(const MeshGeometry& geom) {
    StaticMeshData out;
    out.vertices.reserve(geom.vertices.size());
    for (const auto& v : geom.vertices) {
        out.vertices.push_back(v.position);
        out.bounds.Expand(v.position);
    }
    const size_t usable_indices = (geom.indices.size() / 3u) * 3u;
    out.indices.assign(geom.indices.begin(),
                       geom.indices.begin() + static_cast<std::ptrdiff_t>(usable_indices));
    if (!out.bounds.IsValid() && geom.bounds.IsValid()) {
        out.bounds = geom.bounds;
    }
    return out;
}

CollisionChunkStreamer::CollisionChunkStreamer(CollisionStreamingConfig config)
    : config_(config), streamer_(config.streaming) {}

CollisionChunkStreamer::~CollisionChunkStreamer() {
    Shutdown();
}

void CollisionChunkStreamer::EnsureWorkerStarted() {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    if (!worker_started_) {
        stop_requested_ = false;
        worker_started_ = true;
        worker_thread_ = std::thread(&CollisionChunkStreamer::WorkerLoop, this);
    }
}

void CollisionChunkStreamer::Shutdown() {
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (!worker_started_) {
            return;
        }
        stop_requested_ = true;
        job_queue_.clear();
    }
    job_cv_.notify_all();
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        worker_started_ = false;
        completed_queue_.clear();
        active_worker_jobs_ = 0;
    }
}

bool CollisionChunkStreamer::LoadMapPackage(const std::string& map_package_ref,
                                            const std::string& base_dir,
                                            const std::string& expected_map_version,
                                            std::string* error_out) {
    MapLoadResult load_res = gs::LoadMapPackage(
        map_package_ref, base_dir, expected_map_version, config_.allow_candidate_maps);
    if (!load_res.ok) {
        if (error_out) {
            *error_out = load_res.message;
        }
        return false;
    }
    return LoadManifest(load_res.manifest, error_out);
}

bool CollisionChunkStreamer::LoadManifest(const MapPackageManifest& manifest,
                                          std::string* /*error_out*/) {
    // Emit unregister ops for any active colliders from a previous map before replacing state.
    for (const auto& kv : active_colliders_) {
        PendingColliderOp op;
        op.kind = ColliderOpKind::kUnregister;
        op.chunk_id = kv.first;
        op.proxy_id = kv.second;
        auto sit = chunk_specs_.find(kv.first);
        if (sit != chunk_specs_.end()) {
            op.chunk_name = sit->second.chunk_name;
        } else {
            op.chunk_name = kv.first.ToString();
        }
        pending_ops_.push_back(std::move(op));
        ++stats_.total_evicted;
    }
    active_colliders_.clear();
    in_flight_generations_.clear();
    chunk_specs_.clear();

    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        ++session_id_;
        job_queue_.clear();
        completed_queue_.clear();
    }

    manifest_ = manifest;

    // Sort chunks deterministically by (tile_x, tile_y) so proxy IDs are stable across runs.
    std::vector<MapChunkManifestEntry> sorted_chunks = manifest_.chunks;
    std::sort(sorted_chunks.begin(), sorted_chunks.end(),
              [](const MapChunkManifestEntry& a, const MapChunkManifestEntry& b) {
                  return a.tile_x != b.tile_x ? a.tile_x < b.tile_x : a.tile_y < b.tile_y;
              });

    for (size_t i = 0; i < sorted_chunks.size(); ++i) {
        const auto& ce = sorted_chunks[i];
        ChunkCollisionSpec spec;
        spec.id = ChunkId{ce.tile_x, ce.tile_y};
        spec.chunk_name = ce.chunk_id.empty() ? spec.id.ToString() : ce.chunk_id;
        spec.proxy_id = config_.proxy_id_base + static_cast<uint32_t>(i);
        spec.collision_path = ce.collision_path;
        spec.visual_path = ce.visual_path;
        spec.sha256 = ce.sha256;
        spec.bounds = ce.bounds;
        spec.is_builtin = manifest_.is_builtin;
        chunk_specs_[spec.id] = std::move(spec);
    }

    streamer_.LoadManifest(manifest_);
    map_loaded_ = true;
    stats_.manifest_chunks = chunk_specs_.size();
    stats_.pending_loads = 0;
    stats_.active_colliders = 0;
    EnsureWorkerStarted();
    return true;
}

void CollisionChunkStreamer::Reset() {
    for (const auto& kv : active_colliders_) {
        PendingColliderOp op;
        op.kind = ColliderOpKind::kUnregister;
        op.chunk_id = kv.first;
        op.proxy_id = kv.second;
        auto sit = chunk_specs_.find(kv.first);
        op.chunk_name = (sit != chunk_specs_.end()) ? sit->second.chunk_name : kv.first.ToString();
        pending_ops_.push_back(std::move(op));
        ++stats_.total_evicted;
    }
    active_colliders_.clear();
    in_flight_generations_.clear();

    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        ++session_id_;
        job_queue_.clear();
        completed_queue_.clear();
    }

    if (map_loaded_) {
        streamer_.LoadManifest(manifest_);
    }
    stats_.pending_loads = 0;
    stats_.active_colliders = 0;
}

void CollisionChunkStreamer::SetColliderOpCallback(ColliderOpCallback cb) {
    collider_op_cb_ = std::move(cb);
}

void CollisionChunkStreamer::EnqueueLoadLocked(const ChunkCollisionSpec& spec, uint64_t generation) {
    LoadJob job;
    job.id = spec.id;
    job.generation = generation;
    job.session_id = session_id_;
    job.spec = spec;
    job.root_directory = manifest_.root_directory;
    job.fallback_to_visual_path = config_.fallback_to_visual_path;
    job.generate_builtin_road_mesh = config_.generate_builtin_road_mesh;
    job_queue_.push_back(std::move(job));
}

void CollisionChunkStreamer::EmitUnregisterIfActive(const ChunkId& id) {
    auto ait = active_colliders_.find(id);
    if (ait == active_colliders_.end()) {
        return;
    }
    PendingColliderOp op;
    op.kind = ColliderOpKind::kUnregister;
    op.chunk_id = id;
    op.proxy_id = ait->second;
    auto sit = chunk_specs_.find(id);
    op.chunk_name = (sit != chunk_specs_.end()) ? sit->second.chunk_name : id.ToString();
    pending_ops_.push_back(std::move(op));
    active_colliders_.erase(ait);
    ++stats_.total_evicted;
}

StreamingUpdateReport CollisionChunkStreamer::Update(
    const std::vector<StreamingViewpoint>& viewpoints,
    uint64_t snapshot_version) {
    StreamingUpdateReport report;
    if (!map_loaded_) {
        return report;
    }

    EnsureWorkerStarted();
    report = streamer_.Update(viewpoints, snapshot_version);

    // 1. Cancel any in-flight jobs whose prefetches were cancelled by ChunkStreamer.
    for (const ChunkId& cid : report.cancelled_prefetches) {
        if (in_flight_generations_.erase(cid) > 0) {
            ++stats_.total_cancelled;
        }
    }

    // 2. Emit kUnregister ops for chunks evicted/unloaded out of range.
    for (const ChunkId& cid : report.unloaded_chunks) {
        in_flight_generations_.erase(cid);
        EmitUnregisterIfActive(cid);
    }

    // 3. Queue background loads for newly requested chunks without blocking.
    bool pushed_any = false;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        for (const ChunkId& cid : report.newly_requested) {
            auto sit = chunk_specs_.find(cid);
            if (sit == chunk_specs_.end()) continue;
            auto rec = streamer_.GetChunk(cid);
            uint64_t gen = rec ? rec->request_generation : ++external_gen_counter_;
            in_flight_generations_[cid] = gen;
            EnqueueLoadLocked(sit->second, gen);
            pushed_any = true;
        }
    }
    if (pushed_any) {
        job_cv_.notify_one();
    }

    // 4. Non-blockingly harvest any background loads that already finished.
    PollReady(snapshot_version);
    return report;
}

StreamingUpdateReport CollisionChunkStreamer::UpdateForEgo(const Vec3d& ego_pos_enu,
                                                           const Vec3f& ego_vel_mps,
                                                           uint64_t snapshot_version,
                                                           float lookahead_s) {
    StreamingViewpoint vp;
    vp.position = ego_pos_enu;
    vp.velocity_mps = ego_vel_mps;
    vp.lookahead_s = lookahead_s;
    return Update({vp}, snapshot_version);
}

void CollisionChunkStreamer::NotifyChunksRequested(const std::vector<ChunkId>& chunk_ids) {
    if (!map_loaded_ || chunk_ids.empty()) {
        return;
    }
    EnsureWorkerStarted();

    bool pushed_any = false;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        for (const ChunkId& cid : chunk_ids) {
            if (active_colliders_.count(cid) > 0 || in_flight_generations_.count(cid) > 0) {
                continue;
            }
            auto sit = chunk_specs_.find(cid);
            if (sit == chunk_specs_.end()) continue;
            uint64_t gen = ++external_gen_counter_;
            in_flight_generations_[cid] = gen;
            EnqueueLoadLocked(sit->second, gen);
            pushed_any = true;
        }
    }
    if (pushed_any) {
        job_cv_.notify_one();
    }
    stats_.pending_loads = in_flight_generations_.size();
}

void CollisionChunkStreamer::NotifyChunksEvicted(const std::vector<ChunkId>& chunk_ids) {
    for (const ChunkId& cid : chunk_ids) {
        if (in_flight_generations_.erase(cid) > 0) {
            ++stats_.total_cancelled;
        }
        EmitUnregisterIfActive(cid);
    }
    stats_.pending_loads = in_flight_generations_.size();
    stats_.active_colliders = active_colliders_.size();
}

size_t CollisionChunkStreamer::PollReady(uint64_t snapshot_version) {
    std::vector<CompletedLoad> ready;
    uint64_t cur_session = 0;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        cur_session = session_id_;
        if (!completed_queue_.empty()) {
            ready.swap(completed_queue_);
        }
    }

    size_t processed = 0;
    // Sort by canonical ChunkId so collider registration order is deterministic even if
    // multiple background loads completed between ticks.
    std::sort(ready.begin(), ready.end(), [](const CompletedLoad& a, const CompletedLoad& b) {
        if (a.id != b.id) return a.id < b.id;
        return a.generation < b.generation;
    });

    for (auto& item : ready) {
        if (item.session_id != cur_session) {
            continue;
        }
        auto fit = in_flight_generations_.find(item.id);
        if (fit == in_flight_generations_.end() || fit->second != item.generation) {
            // Stale / cancelled prefetch completion: discard safely.
            continue;
        }
        in_flight_generations_.erase(fit);
        ++processed;

        if (!item.ok || item.mesh.Empty()) {
            ++stats_.total_failed;
            streamer_.ReportChunkLoadFailure(
                item.id, item.error.empty() ? "Empty collision mesh" : item.error);
            continue;
        }

        // Advance ChunkStreamer state machine if driven via Update().
        auto rec = streamer_.GetChunk(item.id);
        if (rec && rec->state == ChunkResidencyState::kRequested &&
            rec->request_generation == item.generation) {
            streamer_.MarkCpuReady(item.id, item.generation);
            streamer_.MarkGpuReady(item.id, item.generation);
        }

        active_colliders_[item.id] = item.proxy_id;
        ++stats_.total_loaded;

        PendingColliderOp op;
        op.kind = ColliderOpKind::kRegister;
        op.chunk_id = item.id;
        op.chunk_name = std::move(item.chunk_name);
        op.proxy_id = item.proxy_id;
        op.request_generation = item.generation;
        op.mesh = std::move(item.mesh);
        pending_ops_.push_back(std::move(op));
    }

    if (processed > 0) {
        streamer_.CommitSnapshotBoundary(snapshot_version);
    }

    stats_.pending_loads = in_flight_generations_.size();
    stats_.active_colliders = active_colliders_.size();
    return processed;
}

std::vector<PendingColliderOp> CollisionChunkStreamer::DrainPendingColliderOps() {
    std::vector<PendingColliderOp> out;
    out.swap(pending_ops_);
    return out;
}

size_t CollisionChunkStreamer::DispatchPendingColliderOps() {
    auto ops = DrainPendingColliderOps();
    if (collider_op_cb_) {
        for (const auto& op : ops) {
            collider_op_cb_(op);
        }
    }
    return ops.size();
}

bool CollisionChunkStreamer::WaitForPendingLoads(uint32_t timeout_ms) {
    std::unique_lock<std::mutex> lock(queue_mutex_);
    return idle_cv_.wait_for(
        lock, std::chrono::milliseconds(timeout_ms),
        [this]() { return job_queue_.empty() && active_worker_jobs_ == 0; });
}

CollisionStreamingStats CollisionChunkStreamer::Stats() const {
    return stats_;
}

bool CollisionChunkStreamer::HasActiveCollider(const ChunkId& id) const {
    return active_colliders_.find(id) != active_colliders_.end();
}

std::optional<uint32_t> CollisionChunkStreamer::ProxyIdForChunk(const ChunkId& id) const {
    auto it = chunk_specs_.find(id);
    if (it == chunk_specs_.end()) return std::nullopt;
    return it->second.proxy_id;
}

std::vector<ChunkId> CollisionChunkStreamer::ActiveColliderChunks() const {
    std::vector<ChunkId> out;
    out.reserve(active_colliders_.size());
    for (const auto& kv : active_colliders_) {
        out.push_back(kv.first);
    }
    return out;
}

void CollisionChunkStreamer::WorkerLoop() {
    for (;;) {
        LoadJob job;
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            job_cv_.wait(lock, [this]() { return stop_requested_ || !job_queue_.empty(); });
            if (stop_requested_) {
                return;
            }
            job = std::move(job_queue_.front());
            job_queue_.pop_front();
            ++active_worker_jobs_;
        }

        CompletedLoad result = ExecuteLoadJob(job);

        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            if (active_worker_jobs_ > 0) {
                --active_worker_jobs_;
            }
            if (!stop_requested_ && result.session_id == session_id_) {
                completed_queue_.push_back(std::move(result));
            }
            if (job_queue_.empty() && active_worker_jobs_ == 0) {
                idle_cv_.notify_all();
            }
        }
    }
}

CollisionChunkStreamer::CompletedLoad CollisionChunkStreamer::ExecuteLoadJob(const LoadJob& job) {
    CompletedLoad out;
    out.id = job.id;
    out.generation = job.generation;
    out.session_id = job.session_id;
    out.proxy_id = job.spec.proxy_id;
    out.chunk_name = job.spec.chunk_name;

    // 1. Built-in straight road fallback (no external disk files).
    if (job.spec.is_builtin && job.spec.collision_path.empty() && job.spec.visual_path.empty()) {
        if (!job.generate_builtin_road_mesh) {
            out.ok = false;
            out.error = "Builtin collision mesh generation disabled";
            return out;
        }
        float len = 100.0f;
        float wid = 14.0f;
        Vec3f center{0.0f, 0.0f, 0.0f};
        if (job.spec.bounds.IsValid()) {
            len = std::max(10.0f, job.spec.bounds.max.x - job.spec.bounds.min.x);
            wid = std::max(6.0f, job.spec.bounds.max.y - job.spec.bounds.min.y);
            center = job.spec.bounds.Center();
            center.z = job.spec.bounds.min.z;
        }
        MeshAsset road = MeshAssetLibrary::BuildRoadSegmentMesh(len, wid);
        const MeshGeometry& geom =
            !road.collision_proxy.vertices.empty()
                ? road.collision_proxy
                : (!road.visual_lods.empty() ? road.visual_lods.front().geometry : MeshGeometry{});
        StaticMeshData data = StaticMeshData::FromMeshGeometry(geom);
        for (auto& v : data.vertices) {
            v += center;
        }
        data.bounds = Aabb3f{};
        for (const auto& v : data.vertices) {
            data.bounds.Expand(v);
        }
        out.mesh = std::move(data);
        out.ok = !out.mesh.Empty();
        if (!out.ok) {
            out.error = "Failed to synthesize builtin road collision geometry";
        }
        return out;
    }

    // 2. Select collision_path (or visual_path fallback when configured).
    std::string rel_path = job.spec.collision_path;
    if (rel_path.empty() && job.fallback_to_visual_path) {
        rel_path = job.spec.visual_path;
    }
    if (rel_path.empty()) {
        out.ok = false;
        out.error = "Chunk manifest entry has no collision_path";
        return out;
    }

    std::string resolved_path;
    std::string path_err;
    if (!job.root_directory.empty()) {
        if (!IsRelativePathSafeWithinRoot(job.root_directory, rel_path, &resolved_path, &path_err)) {
            out.ok = false;
            out.error = path_err;
            return out;
        }
    } else {
        std::error_code ec;
        if (!fs::exists(rel_path, ec) || ec) {
            out.ok = false;
            out.error = "Collision mesh file does not exist: " + rel_path;
            return out;
        }
        resolved_path = rel_path;
    }

    // 3. Load glTF 2.0 / GLB mesh off-thread using pure-CPU sim_assets loader.
    std::string load_err;
    auto asset_opt = LoadGltfOrGlbMesh(
        resolved_path, AssetCategory::kRoadSegment, /*convert_yup_to_enu_zup=*/true, &load_err);
    if (!asset_opt.has_value()) {
        out.ok = false;
        out.error = load_err.empty() ? ("Failed to parse collision mesh: " + resolved_path)
                                     : load_err;
        return out;
    }

    const MeshAsset& asset = *asset_opt;
    const MeshGeometry* src_geom = nullptr;
    if (!asset.collision_proxy.vertices.empty() && asset.collision_proxy.indices.size() >= 3u) {
        src_geom = &asset.collision_proxy;
    } else if (!asset.visual_lods.empty() &&
               !asset.visual_lods.front().geometry.vertices.empty() &&
               asset.visual_lods.front().geometry.indices.size() >= 3u) {
        src_geom = &asset.visual_lods.front().geometry;
    }

    if (!src_geom) {
        out.ok = false;
        out.error = "Loaded collision asset contains zero triangles: " + resolved_path;
        return out;
    }

    out.mesh = StaticMeshData::FromMeshGeometry(*src_geom);
    out.ok = !out.mesh.Empty();
    if (!out.ok) {
        out.error = "Collision mesh produced zero triangles: " + resolved_path;
    }
    return out;
}

}  // namespace gs
