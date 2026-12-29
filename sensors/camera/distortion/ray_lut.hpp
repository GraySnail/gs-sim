#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "engine/core/math/math_types.hpp"
#include "sensors/camera/models/camera_models.hpp"

namespace gs {

// Cache key for camera-frame FP32 ray direction LUTs.
// Intentionally excludes camera extrinsics so pose/mount changes never rebuild the LUT.
struct RayLutKey {
    CameraModelType model_type = CameraModelType::kPinhole;
    uint32_t width = 0;
    uint32_t height = 0;
    float fx = 0.0f;
    float fy = 0.0f;
    float cx = 0.0f;
    float cy = 0.0f;
    std::array<float, 10> coeffs{};  // Model distortion/polynomial coefficients.
    int32_t crop_x = 0;
    int32_t crop_y = 0;
    int32_t crop_w = 0;
    int32_t crop_h = 0;
    float scale_x = 1.0f;
    float scale_y = 1.0f;
    float pixel_center = 0.0f;  // 0.0 for integer pixel centers (0,0); 0.5 for half-pixel.
    uint32_t mask_version = 1;
    float valid_radius_px = 0.0f;
    float max_fov_rad = 0.0f;

    bool operator==(const RayLutKey& o) const;

    static RayLutKey FromPinhole(const PinholeCameraModel& model,
                                 uint32_t mask_version = 1,
                                 float pixel_center = 0.0f);
    static RayLutKey FromBrownConrady(const BrownConradyCameraModel& model,
                                      uint32_t mask_version = 1,
                                      float pixel_center = 0.0f);
    static RayLutKey FromOpenCvFisheye(const OpenCvFisheyeCameraModel& model,
                                       uint32_t mask_version = 1,
                                       float pixel_center = 0.0f);
    static RayLutKey FromKannalaBrandt(const KannalaBrandtCameraModel& model,
                                       uint32_t mask_version = 1,
                                       float pixel_center = 0.0f);
};

struct RayLutKeyHash {
    size_t operator()(const RayLutKey& k) const;
};

// Precomputed RGBA32F camera-frame unit ray table: Vec4f{dx, dy, dz, valid (1.0f or 0.0f)}.
struct RayDirectionLut {
    RayLutKey key{};
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<Vec4f> rays;  // Row-major [v * width + u]
    uint64_t valid_pixel_count = 0;

    size_t MemoryBytes() const { return rays.size() * sizeof(Vec4f); }

    Vec4f Sample(uint32_t u, uint32_t v) const {
        if (u >= width || v >= height) return {0.0f, 0.0f, 0.0f, 0.0f};
        return rays[static_cast<size_t>(v) * width + u];
    }

    // Applies camera-to-world extrinsics on demand without rebuilding the camera-frame LUT.
    bool SampleWorldRay(uint32_t u, uint32_t v, const Transform3f& t_world_cam,
                        Vec3f& out_origin_world, Vec3f& out_dir_world) const {
        Vec4f entry = Sample(u, v);
        if (entry.w < 0.5f) return false;
        out_origin_world = t_world_cam.translation;
        out_dir_world = t_world_cam.TransformDirection({entry.x, entry.y, entry.z}).Normalized();
        return true;
    }
};

struct RayLutValidationStats {
    uint64_t tested_pixels = 0;
    uint64_t valid_pixels = 0;
    uint64_t invalid_pixels = 0;
    double max_angular_error_rad = 0.0;
    double p99_angular_error_rad = 0.0;
    double max_reprojection_error_px = 0.0;
    double p99_reprojection_error_px = 0.0;
};

// Thread-safe cache for camera-frame GPU ray direction LUTs.
class RayLutCache {
public:
    std::shared_ptr<const RayDirectionLut> GetOrBuild(const RayLutKey& key,
                                                      const ICameraModel& model);

    uint64_t BuildCount() const;
    uint64_t CacheHitCount() const;
    size_t EntryCount() const;
    void Clear();

private:
    static RayDirectionLut BuildLut(const RayLutKey& key, const ICameraModel& model);

    mutable std::mutex mu_;
    std::unordered_map<RayLutKey, std::shared_ptr<const RayDirectionLut>, RayLutKeyHash> cache_;
    uint64_t build_count_ = 0;
    uint64_t cache_hit_count_ = 0;
};

// Computes exact angular error atan2(|d_ref x d_gpu|, dot(d_ref, d_gpu)) after normalizing both rays.
double ComputeRayAngularErrorRad(const Vec3f& d_ref, const Vec3f& d_gpu);

// Validates a RayDirectionLut against CPU reference Unproject/Project (max and P99 angular + pixel error).
RayLutValidationStats ValidateRayLut(const RayDirectionLut& lut,
                                     const ICameraModel& ref_model,
                                     uint32_t sample_stride = 1);

}  // namespace gs
