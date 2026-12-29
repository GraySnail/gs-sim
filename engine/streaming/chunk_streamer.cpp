#include "engine/streaming/chunk_streamer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>

namespace gs {

namespace {

float DistancePoint2dToAabb(double px, double py, const Aabb3f& b) {
    double cx = std::clamp(px, static_cast<double>(b.min.x), static_cast<double>(b.max.x));
    double cy = std::clamp(py, static_cast<double>(b.min.y), static_cast<double>(b.max.y));
    double dx = px - cx;
    double dy = py - cy;
    return static_cast<float>(std::sqrt(dx * dx + dy * dy));
}

// Minimum 2D distance from line segment [a, b] to AABB by sampling critical points and midpoint refinement.
float DistanceSegment2dToAabb(const Vec3d& a, const Vec3d& b, const Aabb3f& box) {
    double dx = b.x - a.x;
    double dy = b.y - a.y;
    double seg_len = std::hypot(dx, dy);
    if (seg_len < 1e-6) {
        return DistancePoint2dToAabb(a.x, a.y, box);
    }

    // Coarse samples + closest point to AABB center projected onto segment.
    double center_x = 0.5 * (static_cast<double>(box.min.x) + static_cast<double>(box.max.x));
    double center_y = 0.5 * (static_cast<double>(box.min.y) + static_cast<double>(box.max.y));
    double t_proj = ((center_x - a.x) * dx + (center_y - a.y) * dy) / (seg_len * seg_len);
    t_proj = std::clamp(t_proj, 0.0, 1.0);

    float best = std::min(DistancePoint2dToAabb(a.x, a.y, box),
                          DistancePoint2dToAabb(b.x, b.y, box));
    best = std::min(best, DistancePoint2dToAabb(a.x + t_proj * dx, a.y + t_proj * dy, box));

    // Also evaluate intersections with box edges (x = min.x, max.x, y = min.y, max.y).
    auto try_t = [&](double t) {
        if (t >= 0.0 && t <= 1.0) {
            best = std::min(best, DistancePoint2dToAabb(a.x + t * dx, a.y + t * dy, box));
        }
    };
    if (std::abs(dx) > 1e-9) {
        try_t((static_cast<double>(box.min.x) - a.x) / dx);
        try_t((static_cast<double>(box.max.x) - a.x) / dx);
    }
    if (std::abs(dy) > 1e-9) {
        try_t((static_cast<double>(box.min.y) - a.y) / dy);
        try_t((static_cast<double>(box.max.y) - a.y) / dy);
    }
    return best;
}

}  // namespace

ChunkStreamer::ChunkStreamer(StreamingConfig config) : config_(config) {}

void ChunkStreamer::LoadManifest(const MapPackageManifest& manifest) {
    chunks_.clear();
    missing_errors_.clear();
    map_version_ = manifest.map_version;
    if (manifest.tile_size_m > 0.0f) {
        config_.tile_size_m = manifest.tile_size_m;
    }

    for (const auto& entry : manifest.chunks) {
        ChunkId id{entry.tile_x, entry.tile_y};
        ChunkRecord rec;
        rec.id = id;
        rec.chunk_name = entry.chunk_id.empty() ? id.ToString() : entry.chunk_id;
        rec.map_version = map_version_;
        rec.bounds = entry.bounds;
        if (!rec.bounds.IsValid()) {
            float ts = config_.tile_size_m;
            rec.bounds.min = {static_cast<float>(id.tile_x) * ts,
                              static_cast<float>(id.tile_y) * ts, -10.0f};
            rec.bounds.max = {static_cast<float>(id.tile_x + 1) * ts,
                              static_cast<float>(id.tile_y + 1) * ts, 50.0f};
        }
        rec.present_in_manifest = true;
        chunks_[id] = std::move(rec);
    }
}

void ChunkStreamer::RegisterChunk(const ChunkId& id, const Aabb3f& bounds,
                                  const std::string& name) {
    ChunkRecord rec;
    rec.id = id;
    rec.chunk_name = name.empty() ? id.ToString() : name;
    rec.map_version = map_version_.empty() ? "v1" : map_version_;
    rec.bounds = bounds;
    rec.present_in_manifest = true;
    chunks_[id] = std::move(rec);
}

std::optional<MissingChunkError> ChunkStreamer::RequireChunk(const ChunkId& id,
                                                             ResidencyTier required_tier) {
    auto it = chunks_.find(id);
    if (it != chunks_.end() && it->second.present_in_manifest) {
        return std::nullopt;
    }
    MissingChunkError err;
    err.map_version = map_version_;
    err.chunk_id = id;
    err.required_tier = required_tier;
    err.message = "Missing required map chunk " + id.ToString() +
                  " in map_version '" + map_version_ +
                  "' (fallback runtime mesh generation is disabled)";
    missing_errors_.push_back(err);
    return err;
}

float ChunkStreamer::ComputeLookaheadDistance(float speed_mps, float lookahead_s) {
    if (!std::isfinite(speed_mps) || !std::isfinite(lookahead_s) ||
        speed_mps <= 0.0f || lookahead_s <= 0.0f) {
        return 0.0f;
    }
    return speed_mps * lookahead_s;
}

ResidencyTier ChunkStreamer::ClassifyDistance(float distance_m,
                                              ResidencyTier previous_tier) const {
    // Raw (promotion) tier without hysteresis
    ResidencyTier raw = ResidencyTier::kRelease;
    if (distance_m <= config_.core_radius_m) {
        raw = ResidencyTier::kCore;
    } else if (distance_m <= config_.active_radius_m) {
        raw = ResidencyTier::kActive;
    } else if (distance_m <= config_.preload_radius_m) {
        raw = ResidencyTier::kPreload;
    } else if (distance_m <= config_.far_hlod_radius_m) {
        raw = ResidencyTier::kFarHlod;
    } else {
        raw = ResidencyTier::kRelease;
    }

    // Immediate promotion (smaller enum value = higher residency detail)
    if (static_cast<uint8_t>(raw) <= static_cast<uint8_t>(previous_tier)) {
        return raw;
    }

    // Demotion applies hysteresis margin so chunks near boundaries do not oscillate.
    const float h = std::max(0.0f, config_.hysteresis_m);
    switch (previous_tier) {
        case ResidencyTier::kCore:
            if (distance_m <= config_.core_radius_m + h) return ResidencyTier::kCore;
            break;
        case ResidencyTier::kActive:
            if (distance_m <= config_.active_radius_m + h) return ResidencyTier::kActive;
            break;
        case ResidencyTier::kPreload:
            if (distance_m <= config_.preload_radius_m + h) return ResidencyTier::kPreload;
            break;
        case ResidencyTier::kFarHlod:
            if (distance_m <= config_.far_hlod_radius_m + h) return ResidencyTier::kFarHlod;
            break;
        case ResidencyTier::kRelease:
            return ResidencyTier::kRelease;
    }

    // Re-evaluate against hysteretic thresholds for multi-tier jumps
    if (distance_m <= config_.active_radius_m + h &&
        static_cast<uint8_t>(previous_tier) <= static_cast<uint8_t>(ResidencyTier::kActive)) {
        return ResidencyTier::kActive;
    }
    if (distance_m <= config_.preload_radius_m + h &&
        static_cast<uint8_t>(previous_tier) <= static_cast<uint8_t>(ResidencyTier::kPreload)) {
        return ResidencyTier::kPreload;
    }
    if (distance_m <= config_.far_hlod_radius_m + h &&
        static_cast<uint8_t>(previous_tier) <= static_cast<uint8_t>(ResidencyTier::kFarHlod)) {
        return ResidencyTier::kFarHlod;
    }
    return raw;
}

float ChunkStreamer::ComputeEffectiveDistanceToChunk(
    const Aabb3f& bounds, const std::vector<StreamingViewpoint>& viewpoints) const {
    float min_dist = std::numeric_limits<float>::max();

    for (const auto& vp : viewpoints) {
        // 1) Distance to current viewpoint position
        float d_pos = DistancePoint2dToAabb(vp.position.x, vp.position.y, bounds);
        d_pos = std::max(0.0f, d_pos - std::max(0.0f, vp.extra_sensor_range_m));
        min_dist = std::min(min_dist, d_pos);

        // 2) Velocity / route lookahead corridor
        float speed = std::hypot(vp.velocity_mps.x, vp.velocity_mps.y);
        float lookahead_s = vp.lookahead_s > 0.0f ? vp.lookahead_s : config_.default_lookahead_s;
        float lookahead_dist = ComputeLookaheadDistance(speed, lookahead_s);

        if (!vp.route_waypoints.empty() && lookahead_dist > 0.0f) {
            Vec3d prev = vp.position;
            double remaining = static_cast<double>(lookahead_dist);
            for (const auto& wp : vp.route_waypoints) {
                if (remaining <= 0.0) break;
                double seg = std::hypot(wp.x - prev.x, wp.y - prev.y);
                if (seg <= 1e-6) continue;
                Vec3d end_pt = wp;
                if (seg > remaining) {
                    double frac = remaining / seg;
                    end_pt = {prev.x + (wp.x - prev.x) * frac,
                              prev.y + (wp.y - prev.y) * frac,
                              prev.z + (wp.z - prev.z) * frac};
                    remaining = 0.0;
                } else {
                    remaining -= seg;
                }
                float d_seg = DistanceSegment2dToAabb(prev, end_pt, bounds);
                min_dist = std::min(min_dist, d_seg);
                prev = end_pt;
            }
        } else if (lookahead_dist > 0.0f) {
            Vec3d pred{
                vp.position.x + static_cast<double>(vp.velocity_mps.x) * static_cast<double>(lookahead_s),
                vp.position.y + static_cast<double>(vp.velocity_mps.y) * static_cast<double>(lookahead_s),
                vp.position.z + static_cast<double>(vp.velocity_mps.z) * static_cast<double>(lookahead_s),
            };
            float d_seg = DistanceSegment2dToAabb(vp.position, pred, bounds);
            min_dist = std::min(min_dist, d_seg);
        }
    }

    return min_dist;
}

StreamingUpdateReport ChunkStreamer::Update(const std::vector<StreamingViewpoint>& viewpoints,
                                            uint64_t /*current_snapshot_version*/) {
    StreamingUpdateReport report;

    for (auto& kv : chunks_) {
        ChunkRecord& rec = kv.second;
        float dist = ComputeEffectiveDistanceToChunk(rec.bounds, viewpoints);
        rec.last_distance_m = dist;
        rec.target_tier = ClassifyDistance(dist, rec.current_tier);

        if (rec.target_tier != ResidencyTier::kRelease) {
            // Chunk should be resident or prefetched.
            rec.current_tier = rec.target_tier;
            if (rec.state == ChunkResidencyState::kUnloaded) {
                rec.state = ChunkResidencyState::kRequested;
                rec.request_generation = next_request_gen_++;
                report.newly_requested.push_back(rec.id);
            } else if (rec.state == ChunkResidencyState::kRetired) {
                // Re-entered range before final unload; re-request cleanly.
                rec.state = ChunkResidencyState::kRequested;
                rec.request_generation = next_request_gen_++;
                report.newly_requested.push_back(rec.id);
            }
        } else {
            // Chunk moved past Far HLOD + hysteresis -> Release / Cancel stale prefetch.
            rec.current_tier = ResidencyTier::kRelease;
            if (rec.state == ChunkResidencyState::kRequested ||
                rec.state == ChunkResidencyState::kCpuReady ||
                rec.state == ChunkResidencyState::kGpuReady) {
                // Cancel stale prefetch before publishing.
                rec.state = ChunkResidencyState::kUnloaded;
                rec.request_generation = 0;
                ++total_cancelled_prefetches_;
                report.cancelled_prefetches.push_back(rec.id);
            } else if (rec.state == ChunkResidencyState::kPublished) {
                rec.state = ChunkResidencyState::kRetired;
                report.newly_retired.push_back(rec.id);
                if (rec.in_flight_refs == 0) {
                    rec.state = ChunkResidencyState::kUnloaded;
                    report.unloaded_chunks.push_back(rec.id);
                }
            } else if (rec.state == ChunkResidencyState::kRetired && rec.in_flight_refs == 0) {
                rec.state = ChunkResidencyState::kUnloaded;
                report.unloaded_chunks.push_back(rec.id);
            }
        }
    }

    // Optional grid-completeness check: report any tile in core radius missing from manifest.
    if (config_.report_missing_grid_chunks && config_.tile_size_m > 0.0f) {
        std::set<ChunkId> checked;
        for (const auto& vp : viewpoints) {
            auto center_tile = ChunkedEnuPos::FromEnuDouble(vp.position, config_.tile_size_m);
            ChunkId cid{center_tile.tile_x, center_tile.tile_y};
            if (checked.insert(cid).second && chunks_.find(cid) == chunks_.end()) {
                auto err = RequireChunk(cid, ResidencyTier::kCore);
                if (err) {
                    report.missing_chunks.push_back(*err);
                }
            }
        }
    }

    return report;
}

bool ChunkStreamer::MarkCpuReady(const ChunkId& id, uint64_t expected_generation) {
    auto it = chunks_.find(id);
    if (it == chunks_.end()) return false;
    ChunkRecord& rec = it->second;
    if (rec.state != ChunkResidencyState::kRequested) return false;
    if (expected_generation != 0 && rec.request_generation != expected_generation) {
        return false;  // Stale / cancelled prefetch completion ignored.
    }
    rec.state = ChunkResidencyState::kCpuReady;
    return true;
}

bool ChunkStreamer::MarkGpuReady(const ChunkId& id, uint64_t expected_generation) {
    auto it = chunks_.find(id);
    if (it == chunks_.end()) return false;
    ChunkRecord& rec = it->second;
    if (rec.state != ChunkResidencyState::kCpuReady) return false;
    if (expected_generation != 0 && rec.request_generation != expected_generation) {
        return false;
    }
    rec.state = ChunkResidencyState::kGpuReady;
    return true;
}

MissingChunkError ChunkStreamer::ReportChunkLoadFailure(const ChunkId& id,
                                                        const std::string& reason) {
    ResidencyTier req_tier = ResidencyTier::kCore;
    auto it = chunks_.find(id);
    if (it != chunks_.end()) {
        req_tier = it->second.target_tier;
        it->second.state = ChunkResidencyState::kUnloaded;
        it->second.request_generation = 0;
    }
    MissingChunkError err;
    err.map_version = map_version_;
    err.chunk_id = id;
    err.required_tier = req_tier;
    err.message = "Chunk load failed for " + id.ToString() +
                  " (map_version='" + map_version_ + "'): " + reason +
                  " (no procedural fallback generated)";
    missing_errors_.push_back(err);
    return err;
}

std::vector<ChunkId> ChunkStreamer::CommitSnapshotBoundary(uint64_t snapshot_version) {
    std::vector<ChunkId> published_now;
    for (auto& kv : chunks_) {
        ChunkRecord& rec = kv.second;
        if (rec.state == ChunkResidencyState::kGpuReady) {
            rec.state = ChunkResidencyState::kPublished;
            rec.published_snapshot_version = snapshot_version;
            published_now.push_back(rec.id);
        } else if (rec.state == ChunkResidencyState::kRetired && rec.in_flight_refs == 0) {
            rec.state = ChunkResidencyState::kUnloaded;
        }
    }
    return published_now;
}

bool ChunkStreamer::AcquireChunkRef(const ChunkId& id) {
    auto it = chunks_.find(id);
    if (it == chunks_.end()) return false;
    if (it->second.state != ChunkResidencyState::kPublished &&
        it->second.state != ChunkResidencyState::kRetired) {
        return false;
    }
    ++it->second.in_flight_refs;
    return true;
}

bool ChunkStreamer::ReleaseChunkRef(const ChunkId& id) {
    auto it = chunks_.find(id);
    if (it == chunks_.end() || it->second.in_flight_refs == 0) return false;
    --it->second.in_flight_refs;
    if (it->second.state == ChunkResidencyState::kRetired && it->second.in_flight_refs == 0) {
        it->second.state = ChunkResidencyState::kUnloaded;
    }
    return true;
}

std::optional<ChunkRecord> ChunkStreamer::GetChunk(const ChunkId& id) const {
    auto it = chunks_.find(id);
    if (it == chunks_.end()) return std::nullopt;
    return it->second;
}

StreamingStats ChunkStreamer::GetStats() const {
    StreamingStats st;
    st.total_manifest_chunks = chunks_.size();
    st.total_cancelled_prefetches = total_cancelled_prefetches_;
    st.total_missing_chunk_errors = missing_errors_.size();
    for (const auto& kv : chunks_) {
        switch (kv.second.state) {
            case ChunkResidencyState::kUnloaded: ++st.unloaded_count; break;
            case ChunkResidencyState::kRequested: ++st.requested_count; break;
            case ChunkResidencyState::kCpuReady: ++st.cpu_ready_count; break;
            case ChunkResidencyState::kGpuReady: ++st.gpu_ready_count; break;
            case ChunkResidencyState::kPublished: ++st.published_count; break;
            case ChunkResidencyState::kRetired: ++st.retired_count; break;
        }
    }
    return st;
}

}  // namespace gs
