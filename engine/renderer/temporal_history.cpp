#include "engine/renderer/temporal_history.hpp"

namespace gs {

const char* TemporalResetEventToString(TemporalResetEvent ev) {
    switch (ev) {
        case TemporalResetEvent::kSceneReset: return "SceneReset";
        case TemporalResetEvent::kEgoTeleport: return "EgoTeleport";
        case TemporalResetEvent::kCalibrationOrResolutionChange: return "CalibrationOrResolutionChange";
        case TemporalResetEvent::kAbruptWeatherChange: return "AbruptWeatherChange";
        case TemporalResetEvent::kRollbackRestore: return "RollbackRestore";
        case TemporalResetEvent::kSensorReenableOrGpuMigrate: return "SensorReenableOrGpuMigrate";
        case TemporalResetEvent::kChunkOriginShift: return "ChunkOriginShift";
    }
    return "Unknown";
}

ViewTemporalHistory& TemporalHistoryManager::GetOrCreateViewHistory(const ViewHistoryKey& key) {
    auto it = view_histories_.find(key);
    if (it != view_histories_.end()) {
        return it->second;
    }
    ViewTemporalHistory hist{};
    hist.key = key;
    hist.world_generation = world_generation_;
    auto [ins, _] = view_histories_.emplace(key, hist);
    return ins->second;
}

const ViewTemporalHistory* TemporalHistoryManager::FindViewHistory(const ViewHistoryKey& key) const {
    auto it = view_histories_.find(key);
    return it == view_histories_.end() ? nullptr : &it->second;
}

void TemporalHistoryManager::RecordValidFrame(const ViewHistoryKey& key,
                                              const Transform3f& camera_pose_world) {
    auto& h = GetOrCreateViewHistory(key);
    h.world_generation = world_generation_;
    h.valid_frame_count++;
    h.denoise_valid = true;
    h.taa_valid = true;
    h.exposure_valid = true;
    h.motion_vector_valid = (h.valid_frame_count >= 2);
    h.reflection_valid = true;
    h.ray_lut_needs_rebuild = false;
    h.needs_warmup_frame = false;
    h.last_camera_pose_world = camera_pose_world;
}

void TemporalHistoryManager::RecordValidSharedLightingFrame() {
    shared_history_.world_generation = world_generation_;
    shared_history_.valid_frame_count++;
    shared_history_.ddgi_probes_valid = true;
    shared_history_.env_probes_valid = true;
    shared_history_.needs_warmup_frame = false;
}

void TemporalHistoryManager::HandleEvent(const TemporalResetRequest& req, ViewTable* view_table) {
    switch (req.event) {
        case TemporalResetEvent::kSceneReset: {
            world_generation_++;
            shared_history_.world_generation = world_generation_;
            shared_history_.valid_frame_count = 0;
            shared_history_.ddgi_probes_valid = false;
            shared_history_.env_probes_valid = false;
            shared_history_.needs_warmup_frame = true;

            for (auto& kv : view_histories_) {
                auto& h = kv.second;
                h.world_generation = world_generation_;
                h.valid_frame_count = 0;
                h.denoise_valid = false;
                h.taa_valid = false;
                h.exposure_valid = false;
                h.motion_vector_valid = false;
                h.reflection_valid = false;
                h.needs_warmup_frame = true;
            }
            if (view_table) view_table->InvalidateHistory();
            break;
        }

        case TemporalResetEvent::kEgoTeleport: {
            // Clear reprojection histories and invalidate first-frame motion vectors.
            for (auto& kv : view_histories_) {
                if (!MatchesTarget(kv.first, req.target_camera_id)) continue;
                auto& h = kv.second;
                h.valid_frame_count = 0;
                h.denoise_valid = false;
                h.taa_valid = false;
                h.motion_vector_valid = false;
                h.reflection_valid = false;
                h.needs_warmup_frame = true;
            }
            shared_history_.ddgi_probes_valid = false;
            if (view_table) view_table->InvalidateHistory(req.target_camera_id);
            break;
        }

        case TemporalResetEvent::kCalibrationOrResolutionChange: {
            for (auto& kv : view_histories_) {
                if (!MatchesTarget(kv.first, req.target_camera_id)) continue;
                auto& h = kv.second;
                h.valid_frame_count = 0;
                h.denoise_valid = false;
                h.taa_valid = false;
                h.exposure_valid = false;
                h.motion_vector_valid = false;
                h.reflection_valid = false;
                h.ray_lut_needs_rebuild = req.projection_params_changed;
                h.needs_warmup_frame = true;
            }
            if (view_table) view_table->InvalidateHistory(req.target_camera_id);
            break;
        }

        case TemporalResetEvent::kAbruptWeatherChange: {
            // Invalidate lighting, reflection, exposure, and denoise; preserve unchanged geometry/motion!
            shared_history_.ddgi_probes_valid = false;
            shared_history_.env_probes_valid = false;
            shared_history_.needs_warmup_frame = true;

            for (auto& kv : view_histories_) {
                if (!MatchesTarget(kv.first, req.target_camera_id)) continue;
                auto& h = kv.second;
                h.denoise_valid = false;
                h.exposure_valid = false;
                h.reflection_valid = false;
                // Geometry & motion vectors remain valid across lighting-only changes.
            }
            break;
        }

        case TemporalResetEvent::kRollbackRestore: {
            if (req.checkpoint_compatible) {
                // Compatible checkpoint: preserve/restore histories cleanly.
                shared_history_.needs_warmup_frame = false;
                for (auto& kv : view_histories_) {
                    kv.second.needs_warmup_frame = false;
                }
            } else {
                world_generation_++;
                shared_history_.world_generation = world_generation_;
                shared_history_.valid_frame_count = 0;
                shared_history_.ddgi_probes_valid = false;
                shared_history_.env_probes_valid = false;
                shared_history_.needs_warmup_frame = true;
                for (auto& kv : view_histories_) {
                    auto& h = kv.second;
                    h.world_generation = world_generation_;
                    h.valid_frame_count = 0;
                    h.denoise_valid = false;
                    h.taa_valid = false;
                    h.exposure_valid = false;
                    h.motion_vector_valid = false;
                    h.reflection_valid = false;
                    h.needs_warmup_frame = true;
                }
                if (view_table) view_table->InvalidateHistory();
            }
            break;
        }

        case TemporalResetEvent::kSensorReenableOrGpuMigrate: {
            for (auto& kv : view_histories_) {
                if (!MatchesTarget(kv.first, req.target_camera_id)) continue;
                auto& h = kv.second;
                h.valid_frame_count = 0;
                h.denoise_valid = false;
                h.taa_valid = false;
                h.exposure_valid = false;
                h.motion_vector_valid = false;
                h.reflection_valid = false;
                h.needs_warmup_frame = true;
            }
            if (req.is_gpu_migration) {
                shared_history_.ddgi_probes_valid = false;
                shared_history_.env_probes_valid = false;
                shared_history_.needs_warmup_frame = true;
            }
            if (view_table) view_table->InvalidateHistory(req.target_camera_id);
            break;
        }

        case TemporalResetEvent::kChunkOriginShift: {
            // Pure ENU chunk origin shift: MUST reproject cleanly WITHOUT clearing ANY history!
            for (auto& kv : view_histories_) {
                auto& h = kv.second;
                h.last_camera_pose_world.translation -= req.origin_shift_delta_m;
                h.origin_tile_x = req.new_tile_x;
                h.origin_tile_y = req.new_tile_y;
            }
            if (view_table) {
                view_table->ShiftHistoryOrigin(req.origin_shift_delta_m);
            }
            break;
        }
    }
}

}  // namespace gs
