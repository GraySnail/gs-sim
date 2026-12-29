#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "engine/core/interfaces/sim_interfaces.hpp"
#include "engine/core/math/math_types.hpp"
#include "engine/core/types/common_types.hpp"
#include "sensors/camera/models/camera_models.hpp"
#include "sensors/stream_registry.hpp"

namespace gs {

struct BoundingBox3D {
    EntityId entity{};
    std::string name;
    uint32_t semantic_class_id = 0;
    Transform3f pose_world{};
    Vec3f half_extents{};
    Vec3f velocity_world{};
    Vec3f acceleration_world{};
    Vec3f angular_velocity_world{};
    bool is_ego = false;
    bool is_static = false;
    bool occluded = false;

    // Returns the 8 oriented corners in world ENU.
    std::array<Vec3f, 8> CornersWorld() const;
};

struct GroundTruthChannelDescriptor {
    StreamOutputKind kind = StreamOutputKind::kGroundTruth;
    uint32_t stream_id = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    std::string coordinate_frame = "world_enu";
    std::string unit = "meters";
    bool isolated_from_noisy_streams = true;
};

struct GroundTruthLabelBuffers {
    uint32_t width = 0;
    uint32_t height = 0;
    // Ray distance in meters (0.0f for sky/miss or invalid pixel).
    std::vector<float> ray_depth_m;
    // Discrete semantic class ID per pixel (never linearly interpolated).
    std::vector<uint32_t> semantic_ids;
    // Discrete entity instance ID per pixel (never linearly interpolated).
    std::vector<uint32_t> instance_ids;
    // Validity mask per pixel (1 = valid camera ray, 0 = outside valid imaging domain).
    std::vector<uint8_t> valid_mask;
};

struct GroundTruthFrame {
    SensorSampleHeader header{};
    uint64_t snapshot_id = 0;
    uint64_t state_version = 0;
    uint32_t origin_version = 0;
    std::vector<BoundingBox3D> boxes;
    std::vector<GroundTruthChannelDescriptor> channels;
    bool isolated_from_noisy_streams = true;
};

// Ground truth extractor strictly separated from noisy realistic sensor streams.
class GroundTruthExtractor {
public:
    // Registers privileged ground truth streams (e.g. boxes, depth, semantic, instance)
    // in StreamRegistry with privileged_ground_truth = true.
    static uint32_t RegisterGroundTruthStream(StreamRegistry& registry,
                                              const std::string& sensor_id,
                                              StreamOutputKind kind,
                                              const std::string& layout_desc,
                                              std::string* error_out = nullptr);

    // Extracts exact 3D bounding boxes, actor poses, and velocities from an immutable world snapshot.
    GroundTruthFrame Extract(const IWorldSnapshotView& snapshot,
                             const SensorSampleHeader& header,
                             bool include_ego = true,
                             const std::vector<GroundTruthChannelDescriptor>& channels = {}) const;

    // Renders exact discrete depth (ray distance in meters), semantic ID, and instance ID buffers
    // for any ICameraModel using IRaycastBackend (no filtering, no tonemapping).
    GroundTruthLabelBuffers RenderLabels(const ICameraModel& camera_model,
                                         uint32_t width,
                                         uint32_t height,
                                         const Transform3f& t_world_cam,
                                         const IRaycastBackend& raycast,
                                         float max_depth_m = 500.0f) const;
};

}  // namespace gs
