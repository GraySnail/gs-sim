#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/core/math/math_types.hpp"
#include "engine/scene/gpu_scene.hpp"

namespace gs {

enum class TemporalResetEvent : uint8_t {
    kSceneReset = 0,
    kEgoTeleport = 1,
    kCalibrationOrResolutionChange = 2,
    kAbruptWeatherChange = 3,
    kRollbackRestore = 4,
    kSensorReenableOrGpuMigrate = 5,
    kChunkOriginShift = 6,  // Pure ENU chunk origin shift: MUST reproject cleanly WITHOUT clearing history!
};

const char* TemporalResetEventToString(TemporalResetEvent ev);

struct ViewTemporalHistory {
    ViewHistoryKey key{};
    uint64_t world_generation = 1;
    uint64_t valid_frame_count = 0;

    bool denoise_valid = false;
    bool taa_valid = false;
    bool exposure_valid = false;
    bool motion_vector_valid = false;
    bool reflection_valid = false;
    bool ray_lut_needs_rebuild = false;
    bool needs_warmup_frame = false;

    Transform3f last_camera_pose_world{};
    int32_t origin_tile_x = 0;
    int32_t origin_tile_y = 0;
};

struct SharedLightingHistory {
    uint64_t world_generation = 1;
    uint64_t valid_frame_count = 0;
    bool ddgi_probes_valid = false;
    bool env_probes_valid = false;
    bool needs_warmup_frame = false;
};

struct TemporalResetRequest {
    TemporalResetEvent event = TemporalResetEvent::kSceneReset;
    std::string target_camera_id;  // Empty applies to all views
    bool projection_params_changed = false;
    bool checkpoint_compatible = false;
    bool is_gpu_migration = false;
    Vec3f origin_shift_delta_m{};  // (new_origin - old_origin) in meters for kChunkOriginShift
    int32_t new_tile_x = 0;
    int32_t new_tile_y = 0;
};

class TemporalHistoryManager {
public:
    ViewTemporalHistory& GetOrCreateViewHistory(const ViewHistoryKey& key);
    const ViewTemporalHistory* FindViewHistory(const ViewHistoryKey& key) const;

    // Marks a frame as validly accumulated for the view & shared lighting.
    void RecordValidFrame(const ViewHistoryKey& key, const Transform3f& camera_pose_world);
    void RecordValidSharedLightingFrame();

    // Handles all 6 reset events + ENU chunk origin shift without clearing history.
    void HandleEvent(const TemporalResetRequest& req, ViewTable* view_table = nullptr);

    const SharedLightingHistory& SharedHistory() const { return shared_history_; }
    uint64_t WorldGeneration() const { return world_generation_; }
    size_t ViewCount() const { return view_histories_.size(); }

private:
    bool MatchesTarget(const ViewHistoryKey& key, const std::string& target_camera_id) const {
        return target_camera_id.empty() || key.camera_id == target_camera_id;
    }

    uint64_t world_generation_ = 1;
    SharedLightingHistory shared_history_{};
    std::unordered_map<ViewHistoryKey, ViewTemporalHistory, ViewHistoryKeyHash> view_histories_;
};

}  // namespace gs
