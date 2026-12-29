#include "sensors/ground_truth.hpp"

namespace gs {

std::array<Vec3f, 8> BoundingBox3D::CornersWorld() const {
    const float sx[2] = {-half_extents.x, half_extents.x};
    const float sy[2] = {-half_extents.y, half_extents.y};
    const float sz[2] = {-half_extents.z, half_extents.z};

    std::array<Vec3f, 8> corners{};
    size_t idx = 0;
    for (int ix = 0; ix < 2; ++ix) {
        for (int iy = 0; iy < 2; ++iy) {
            for (int iz = 0; iz < 2; ++iz) {
                corners[idx++] = pose_world.TransformPoint({sx[ix], sy[iy], sz[iz]});
            }
        }
    }
    return corners;
}

uint32_t GroundTruthExtractor::RegisterGroundTruthStream(StreamRegistry& registry,
                                                         const std::string& sensor_id,
                                                         StreamOutputKind kind,
                                                         const std::string& layout_desc,
                                                         std::string* error_out) {
    StreamDescriptor desc;
    desc.sensor_id = sensor_id;
    desc.mode = MeasurementMode::kIdeal;
    desc.output_kind = kind;
    desc.layout_desc = layout_desc;
    desc.privileged_ground_truth = true;
    return registry.RegisterStream(std::move(desc), error_out);
}

GroundTruthFrame GroundTruthExtractor::Extract(
    const IWorldSnapshotView& snapshot,
    const SensorSampleHeader& header,
    bool include_ego,
    const std::vector<GroundTruthChannelDescriptor>& channels) const {
    GroundTruthFrame frame;
    frame.header = header;
    frame.header.mode = MeasurementMode::kIdeal;
    frame.snapshot_id = snapshot.SnapshotId();
    frame.state_version = snapshot.StateVersion();
    frame.origin_version = snapshot.Origin().origin_version;
    frame.channels = channels;
    frame.isolated_from_noisy_streams = true;

    const auto& actors = snapshot.Actors();
    frame.boxes.reserve(actors.size());
    for (const ActorSnapshot& actor : actors) {
        if (!actor.valid) continue;
        if (!include_ego && actor.is_ego) continue;

        BoundingBox3D box;
        box.entity = actor.entity;
        box.name = actor.name;
        box.semantic_class_id = actor.semantic_class_id;
        box.pose_world = actor.pose;
        box.half_extents = actor.half_extents;
        box.velocity_world = actor.velocity;
        box.acceleration_world = actor.acceleration;
        box.angular_velocity_world = actor.angular_velocity;
        box.is_ego = actor.is_ego;
        box.is_static = actor.is_static;
        frame.boxes.push_back(std::move(box));
    }

    return frame;
}

GroundTruthLabelBuffers GroundTruthExtractor::RenderLabels(const ICameraModel& camera_model,
                                                           uint32_t width,
                                                           uint32_t height,
                                                           const Transform3f& t_world_cam,
                                                           const IRaycastBackend& raycast,
                                                           float max_depth_m) const {
    GroundTruthLabelBuffers out;
    out.width = width;
    out.height = height;
    size_t count = static_cast<size_t>(width) * height;
    out.ray_depth_m.assign(count, 0.0f);
    out.semantic_ids.assign(count, 0u);
    out.instance_ids.assign(count, 0u);
    out.valid_mask.assign(count, 0u);

    for (uint32_t v = 0; v < height; ++v) {
        for (uint32_t u = 0; u < width; ++u) {
            size_t idx = static_cast<size_t>(v) * width + u;
            Vec3f ray_cam{};
            if (!camera_model.Unproject({static_cast<float>(u), static_cast<float>(v)}, ray_cam)) {
                continue;
            }
            out.valid_mask[idx] = 1u;
            RayQuery rq;
            rq.origin = t_world_cam.translation;
            rq.direction = t_world_cam.TransformDirection(ray_cam).Normalized();
            rq.t_min = 1e-3f;
            rq.t_max = max_depth_m;
            rq.layer = RayProxyLayer::kVisual;
            RayHit hit = raycast.TraceRay(rq);
            if (hit.hit) {
                out.ray_depth_m[idx] = hit.distance;
                out.semantic_ids[idx] = hit.semantic_class_id;
                out.instance_ids[idx] = hit.entity.id;
            }
        }
    }
    return out;
}

}  // namespace gs
