#include "sensors/camera/distortion/ray_lut.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace gs {

namespace {

inline uint32_t FloatToNormalizedBits(float f) {
    if (f == 0.0f) f = 0.0f;  // Canonicalize -0.0f to +0.0f.
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    return bits;
}

inline void HashCombine(size_t& seed, uint64_t val) {
    val += 0x9e3779b97f4a7c15ULL;
    val = (val ^ (val >> 30)) * 0xbf58476d1ce4e5b9ULL;
    val = (val ^ (val >> 27)) * 0x94d049bb133111ebULL;
    val ^= (val >> 31);
    seed ^= static_cast<size_t>(val) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
}

inline double Percentile99(std::vector<double>& vals) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    size_t idx = static_cast<size_t>(std::ceil(0.99 * static_cast<double>(vals.size())));
    if (idx == 0) idx = 1;
    if (idx > vals.size()) idx = vals.size();
    return vals[idx - 1];
}

inline Vec2f PixelForLutCoord(const RayLutKey& key, uint32_t u, uint32_t v) {
    float sx = (key.scale_x > 1e-6f) ? key.scale_x : 1.0f;
    float sy = (key.scale_y > 1e-6f) ? key.scale_y : 1.0f;
    float px = (static_cast<float>(u) + key.pixel_center) / sx + static_cast<float>(key.crop_x);
    float py = (static_cast<float>(v) + key.pixel_center) / sy + static_cast<float>(key.crop_y);
    return {px, py};
}

}  // namespace

bool RayLutKey::operator==(const RayLutKey& o) const {
    if (model_type != o.model_type || width != o.width || height != o.height ||
        crop_x != o.crop_x || crop_y != o.crop_y || crop_w != o.crop_w || crop_h != o.crop_h ||
        mask_version != o.mask_version) {
        return false;
    }
    if (FloatToNormalizedBits(fx) != FloatToNormalizedBits(o.fx) ||
        FloatToNormalizedBits(fy) != FloatToNormalizedBits(o.fy) ||
        FloatToNormalizedBits(cx) != FloatToNormalizedBits(o.cx) ||
        FloatToNormalizedBits(cy) != FloatToNormalizedBits(o.cy) ||
        FloatToNormalizedBits(scale_x) != FloatToNormalizedBits(o.scale_x) ||
        FloatToNormalizedBits(scale_y) != FloatToNormalizedBits(o.scale_y) ||
        FloatToNormalizedBits(pixel_center) != FloatToNormalizedBits(o.pixel_center) ||
        FloatToNormalizedBits(valid_radius_px) != FloatToNormalizedBits(o.valid_radius_px) ||
        FloatToNormalizedBits(max_fov_rad) != FloatToNormalizedBits(o.max_fov_rad)) {
        return false;
    }
    for (size_t i = 0; i < coeffs.size(); ++i) {
        if (FloatToNormalizedBits(coeffs[i]) != FloatToNormalizedBits(o.coeffs[i])) return false;
    }
    return true;
}

size_t RayLutKeyHash::operator()(const RayLutKey& k) const {
    size_t h = 0;
    HashCombine(h, static_cast<uint64_t>(k.model_type));
    HashCombine(h, k.width);
    HashCombine(h, k.height);
    HashCombine(h, FloatToNormalizedBits(k.fx));
    HashCombine(h, FloatToNormalizedBits(k.fy));
    HashCombine(h, FloatToNormalizedBits(k.cx));
    HashCombine(h, FloatToNormalizedBits(k.cy));
    for (float c : k.coeffs) HashCombine(h, FloatToNormalizedBits(c));
    HashCombine(h, static_cast<uint32_t>(k.crop_x));
    HashCombine(h, static_cast<uint32_t>(k.crop_y));
    HashCombine(h, static_cast<uint32_t>(k.crop_w));
    HashCombine(h, static_cast<uint32_t>(k.crop_h));
    HashCombine(h, FloatToNormalizedBits(k.scale_x));
    HashCombine(h, FloatToNormalizedBits(k.scale_y));
    HashCombine(h, FloatToNormalizedBits(k.pixel_center));
    HashCombine(h, k.mask_version);
    HashCombine(h, FloatToNormalizedBits(k.valid_radius_px));
    HashCombine(h, FloatToNormalizedBits(k.max_fov_rad));
    return h;
}

RayLutKey RayLutKey::FromPinhole(const PinholeCameraModel& model,
                                 uint32_t mask_version,
                                 float pixel_center) {
    const auto& in = model.Intrinsics();
    RayLutKey k;
    k.model_type = CameraModelType::kPinhole;
    k.width = in.width;
    k.height = in.height;
    k.fx = in.fx;
    k.fy = in.fy;
    k.cx = in.cx;
    k.cy = in.cy;
    k.valid_radius_px = in.valid_radius_px;
    k.pixel_center = pixel_center;
    k.mask_version = mask_version;
    return k;
}

RayLutKey RayLutKey::FromBrownConrady(const BrownConradyCameraModel& model,
                                      uint32_t mask_version,
                                      float pixel_center) {
    const auto& p = model.Params();
    RayLutKey k;
    k.model_type = CameraModelType::kBrownConrady;
    k.width = p.intrinsics.width;
    k.height = p.intrinsics.height;
    k.fx = p.intrinsics.fx;
    k.fy = p.intrinsics.fy;
    k.cx = p.intrinsics.cx;
    k.cy = p.intrinsics.cy;
    k.valid_radius_px = p.intrinsics.valid_radius_px;
    k.coeffs = {p.k1, p.k2, p.k3, p.k4, p.k5, p.k6, p.p1, p.p2, 0.0f, 0.0f};
    k.pixel_center = pixel_center;
    k.mask_version = mask_version;
    return k;
}

RayLutKey RayLutKey::FromOpenCvFisheye(const OpenCvFisheyeCameraModel& model,
                                       uint32_t mask_version,
                                       float pixel_center) {
    const auto& p = model.Params();
    RayLutKey k;
    k.model_type = CameraModelType::kOpenCvFisheye;
    k.width = p.intrinsics.width;
    k.height = p.intrinsics.height;
    k.fx = p.intrinsics.fx;
    k.fy = p.intrinsics.fy;
    k.cx = p.intrinsics.cx;
    k.cy = p.intrinsics.cy;
    k.valid_radius_px = p.intrinsics.valid_radius_px;
    k.max_fov_rad = p.max_fov_rad;
    k.coeffs = {p.k1, p.k2, p.k3, p.k4, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    k.pixel_center = pixel_center;
    k.mask_version = mask_version;
    return k;
}

RayLutKey RayLutKey::FromKannalaBrandt(const KannalaBrandtCameraModel& model,
                                       uint32_t mask_version,
                                       float pixel_center) {
    const auto& p = model.Params();
    RayLutKey k;
    k.model_type = CameraModelType::kKannalaBrandt;
    k.width = p.intrinsics.width;
    k.height = p.intrinsics.height;
    k.fx = p.intrinsics.fx;
    k.fy = p.intrinsics.fy;
    k.cx = p.intrinsics.cx;
    k.cy = p.intrinsics.cy;
    k.valid_radius_px = p.intrinsics.valid_radius_px;
    k.max_fov_rad = p.max_fov_rad;
    k.coeffs = {p.k0, p.k1, p.k2, p.k3, p.k4, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    k.pixel_center = pixel_center;
    k.mask_version = mask_version;
    return k;
}

RayDirectionLut RayLutCache::BuildLut(const RayLutKey& key, const ICameraModel& model) {
    RayDirectionLut lut;
    lut.key = key;
    lut.width = key.width;
    lut.height = key.height;
    lut.rays.resize(static_cast<size_t>(key.width) * key.height, {0.0f, 0.0f, 0.0f, 0.0f});

    uint64_t valid_count = 0;
    for (uint32_t v = 0; v < key.height; ++v) {
        for (uint32_t u = 0; u < key.width; ++u) {
            Vec2f px = PixelForLutCoord(key, u, v);
            Vec3f ray{};
            if (model.Unproject(px, ray)) {
                ray = ray.Normalized();
                lut.rays[static_cast<size_t>(v) * key.width + u] = {ray.x, ray.y, ray.z, 1.0f};
                ++valid_count;
            }
        }
    }
    lut.valid_pixel_count = valid_count;
    return lut;
}

std::shared_ptr<const RayDirectionLut> RayLutCache::GetOrBuild(const RayLutKey& key,
                                                               const ICameraModel& model) {
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = cache_.find(key);
        if (it != cache_.end()) {
            ++cache_hit_count_;
            return it->second;
        }
    }

    auto built = std::make_shared<const RayDirectionLut>(BuildLut(key, model));

    std::lock_guard<std::mutex> lock(mu_);
    auto [it, inserted] = cache_.emplace(key, built);
    if (inserted) {
        ++build_count_;
    } else {
        ++cache_hit_count_;
    }
    return it->second;
}

uint64_t RayLutCache::BuildCount() const {
    std::lock_guard<std::mutex> lock(mu_);
    return build_count_;
}

uint64_t RayLutCache::CacheHitCount() const {
    std::lock_guard<std::mutex> lock(mu_);
    return cache_hit_count_;
}

size_t RayLutCache::EntryCount() const {
    std::lock_guard<std::mutex> lock(mu_);
    return cache_.size();
}

void RayLutCache::Clear() {
    std::lock_guard<std::mutex> lock(mu_);
    cache_.clear();
}

double ComputeRayAngularErrorRad(const Vec3f& d_ref, const Vec3f& d_gpu) {
    double rx = d_ref.x, ry = d_ref.y, rz = d_ref.z;
    double gx = d_gpu.x, gy = d_gpu.y, gz = d_gpu.z;
    double rn = std::sqrt(rx * rx + ry * ry + rz * rz);
    double gn = std::sqrt(gx * gx + gy * gy + gz * gz);
    if (rn <= 1e-12 || gn <= 1e-12) return kPiD;
    rx /= rn; ry /= rn; rz /= rn;
    gx /= gn; gy /= gn; gz /= gn;

    double cx = ry * gz - rz * gy;
    double cy = rz * gx - rx * gz;
    double cz = rx * gy - ry * gx;
    double cross_norm = std::sqrt(cx * cx + cy * cy + cz * cz);
    double dot = rx * gx + ry * gy + rz * gz;
    return std::atan2(cross_norm, dot);
}

RayLutValidationStats ValidateRayLut(const RayDirectionLut& lut,
                                     const ICameraModel& ref_model,
                                     uint32_t sample_stride) {
    if (sample_stride == 0) sample_stride = 1;
    RayLutValidationStats stats;
    std::vector<double> angular_errors;
    std::vector<double> reproj_errors;

    for (uint32_t v = 0; v < lut.height; v += sample_stride) {
        for (uint32_t u = 0; u < lut.width; u += sample_stride) {
            ++stats.tested_pixels;
            Vec4f entry = lut.Sample(u, v);
            Vec2f px = PixelForLutCoord(lut.key, u, v);
            Vec3f ref_ray{};
            bool ref_ok = ref_model.Unproject(px, ref_ray);
            bool lut_ok = entry.w >= 0.5f;

            if (!lut_ok && !ref_ok) {
                ++stats.invalid_pixels;
                continue;
            }
            if (lut_ok != ref_ok) {
                angular_errors.push_back(kPiD);
                reproj_errors.push_back(1e6);
                continue;
            }

            ++stats.valid_pixels;
            Vec3f gpu_ray{entry.x, entry.y, entry.z};
            double ang_err = ComputeRayAngularErrorRad(ref_ray, gpu_ray);
            angular_errors.push_back(ang_err);

            Vec2f reproj{};
            if (ref_model.Project(gpu_ray, reproj)) {
                double px_err = std::hypot(static_cast<double>(reproj.x - px.x),
                                           static_cast<double>(reproj.y - px.y));
                reproj_errors.push_back(px_err);
            } else {
                reproj_errors.push_back(1e6);
            }
        }
    }

    if (!angular_errors.empty()) {
        stats.p99_angular_error_rad = Percentile99(angular_errors);
        stats.max_angular_error_rad = angular_errors.back();
    }
    if (!reproj_errors.empty()) {
        stats.p99_reprojection_error_px = Percentile99(reproj_errors);
        stats.max_reprojection_error_px = reproj_errors.back();
    }
    return stats;
}

}  // namespace gs
