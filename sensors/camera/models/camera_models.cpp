#include "sensors/camera/models/camera_models.hpp"

#include <algorithm>
#include <cmath>

namespace gs {

namespace {

inline bool IsFiniteVec3(const Vec3f& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

inline bool IsFiniteVec2(const Vec2f& v) {
    return std::isfinite(v.x) && std::isfinite(v.y);
}

inline bool HasValidIntrinsics(const CameraIntrinsics& in) {
    return std::isfinite(in.fx) && std::isfinite(in.fy) &&
           std::isfinite(in.cx) && std::isfinite(in.cy) &&
           in.fx > 0.0f && in.fy > 0.0f;
}

inline bool WithinValidCircle(const CameraIntrinsics& in, double u, double v) {
    if (in.valid_radius_px <= 0.0f) return true;
    double du = u - static_cast<double>(in.cx);
    double dv = v - static_cast<double>(in.cy);
    double r = std::hypot(du, dv);
    return r <= static_cast<double>(in.valid_radius_px) + 1e-6;
}

// Safeguarded Newton-Raphson + bisection solver for a strictly monotonically increasing
// odd polynomial f(theta) = target on [0, theta_max].
template <typename EvalFn, typename DerivFn>
bool SolveMonotonicTheta(double target,
                         double theta_max,
                         double target_max,
                         uint32_t max_iterations,
                         double tol,
                         EvalFn&& eval_fn,
                         DerivFn&& deriv_fn,
                         double& theta_out) {
    if (!std::isfinite(target) || target < 0.0 || target > target_max + 1e-9) {
        return false;
    }
    if (target == 0.0) {
        theta_out = 0.0;
        return true;
    }
    double clamped_target = std::min(target, target_max);
    double lo = 0.0;
    double hi = theta_max;
    double theta = std::clamp(clamped_target, lo, hi);

    for (uint32_t iter = 0; iter < max_iterations; ++iter) {
        double f = eval_fn(theta) - clamped_target;
        if (std::abs(f) <= tol) {
            theta_out = theta;
            return true;
        }
        if (f < 0.0) {
            lo = theta;
        } else {
            hi = theta;
        }
        double df = deriv_fn(theta);
        double next_theta = 0.5 * (lo + hi);
        if (df > 1e-9) {
            double newton = theta - f / df;
            if (newton > lo && newton < hi) {
                next_theta = newton;
            }
        }
        if (std::abs(next_theta - theta) <= tol * 0.1 && std::abs(f) <= tol * 10.0) {
            theta_out = next_theta;
            return true;
        }
        theta = next_theta;
    }

    double final_err = std::abs(eval_fn(theta) - clamped_target);
    if (final_err <= tol * 10.0) {
        theta_out = theta;
        return true;
    }
    return false;
}

}  // namespace

const char* CameraModelTypeToString(CameraModelType type) {
    switch (type) {
        case CameraModelType::kPinhole: return "pinhole";
        case CameraModelType::kBrownConrady: return "brown_conrady";
        case CameraModelType::kOpenCvFisheye: return "opencv_fisheye";
        case CameraModelType::kKannalaBrandt: return "kannala_brandt";
        case CameraModelType::kFTheta: return "f_theta";
        case CameraModelType::kMeiUnified: return "mei_unified";
        case CameraModelType::kVendorLut: return "vendor_lut";
    }
    return "unknown";
}

// ============================================================================
// PinholeCameraModel
// ============================================================================

PinholeCameraModel::PinholeCameraModel(const CameraIntrinsics& intrinsics)
    : intrinsics_(intrinsics) {}

bool PinholeCameraModel::Project(const Vec3f& point, Vec2f& pixel) const {
    if (!HasValidIntrinsics(intrinsics_) || !IsFiniteVec3(point)) return false;
    if (point.LengthSq() <= 1e-12f) return false;
    if (point.z <= 1e-6f) return false;

    double inv_z = 1.0 / static_cast<double>(point.z);
    double u = static_cast<double>(point.x) * inv_z * static_cast<double>(intrinsics_.fx) +
               static_cast<double>(intrinsics_.cx);
    double v = static_cast<double>(point.y) * inv_z * static_cast<double>(intrinsics_.fy) +
               static_cast<double>(intrinsics_.cy);
    if (!std::isfinite(u) || !std::isfinite(v)) return false;
    if (!WithinValidCircle(intrinsics_, u, v)) return false;

    pixel = {static_cast<float>(u), static_cast<float>(v)};
    return true;
}

bool PinholeCameraModel::Unproject(const Vec2f& pixel, Vec3f& unitRay) const {
    if (!HasValidIntrinsics(intrinsics_) || !IsFiniteVec2(pixel)) return false;
    if (!WithinValidCircle(intrinsics_, pixel.x, pixel.y)) return false;

    double x = (static_cast<double>(pixel.x) - static_cast<double>(intrinsics_.cx)) /
               static_cast<double>(intrinsics_.fx);
    double y = (static_cast<double>(pixel.y) - static_cast<double>(intrinsics_.cy)) /
               static_cast<double>(intrinsics_.fy);
    double norm = std::sqrt(x * x + y * y + 1.0);
    if (!std::isfinite(norm) || norm <= 1e-12) return false;

    unitRay = {
        static_cast<float>(x / norm),
        static_cast<float>(y / norm),
        static_cast<float>(1.0 / norm),
    };
    return true;
}

// ============================================================================
// BrownConradyCameraModel
// ============================================================================

BrownConradyCameraModel::BrownConradyCameraModel(const BrownConradyParams& params)
    : params_(params) {}

bool BrownConradyCameraModel::DistortAndJacobian(double x, double y,
                                                 double& xd, double& yd,
                                                 double& j00, double& j01,
                                                 double& j10, double& j11) const {
    double r2 = x * x + y * y;
    if (!std::isfinite(r2) || r2 > static_cast<double>(params_.max_r2)) return false;

    double r4 = r2 * r2;
    double r6 = r4 * r2;
    double k1 = params_.k1, k2 = params_.k2, k3 = params_.k3;
    double k4 = params_.k4, k5 = params_.k5, k6 = params_.k6;
    double p1 = params_.p1, p2 = params_.p2;

    double num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
    double den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6;
    if (std::abs(den) < 1e-8) return false;

    double radial = num / den;
    double dnum_dr2 = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4;
    double dden_dr2 = k4 + 2.0 * k5 * r2 + 3.0 * k6 * r4;
    double dradial_dr2 = (dnum_dr2 * den - num * dden_dr2) / (den * den);

    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;

    j00 = radial + 2.0 * x * x * dradial_dr2 + 2.0 * p1 * y + 6.0 * p2 * x;
    j01 = 2.0 * x * y * dradial_dr2 + 2.0 * p1 * x + 2.0 * p2 * y;
    j10 = 2.0 * x * y * dradial_dr2 + 2.0 * p1 * x + 2.0 * p2 * y;
    j11 = radial + 2.0 * y * y * dradial_dr2 + 6.0 * p1 * y + 2.0 * p2 * x;

    return std::isfinite(xd) && std::isfinite(yd) &&
           std::isfinite(j00) && std::isfinite(j01) &&
           std::isfinite(j10) && std::isfinite(j11);
}

bool BrownConradyCameraModel::Project(const Vec3f& point, Vec2f& pixel) const {
    if (!HasValidIntrinsics(params_.intrinsics) || !IsFiniteVec3(point)) return false;
    if (point.LengthSq() <= 1e-12f) return false;
    if (point.z <= 1e-6f) return false;

    double x = static_cast<double>(point.x) / static_cast<double>(point.z);
    double y = static_cast<double>(point.y) / static_cast<double>(point.z);

    double xd = 0.0, yd = 0.0;
    double j00 = 0.0, j01 = 0.0, j10 = 0.0, j11 = 0.0;
    if (!DistortAndJacobian(x, y, xd, yd, j00, j01, j10, j11)) return false;

    // Reject non-invertible / fold-back distortion zone.
    double det = j00 * j11 - j01 * j10;
    if (det <= 1e-6) return false;

    double u = xd * static_cast<double>(params_.intrinsics.fx) +
               static_cast<double>(params_.intrinsics.cx);
    double v = yd * static_cast<double>(params_.intrinsics.fy) +
               static_cast<double>(params_.intrinsics.cy);
    if (!std::isfinite(u) || !std::isfinite(v)) return false;
    if (!WithinValidCircle(params_.intrinsics, u, v)) return false;

    pixel = {static_cast<float>(u), static_cast<float>(v)};
    return true;
}

bool BrownConradyCameraModel::Unproject(const Vec2f& pixel, Vec3f& unitRay) const {
    if (!HasValidIntrinsics(params_.intrinsics) || !IsFiniteVec2(pixel)) return false;
    if (!WithinValidCircle(params_.intrinsics, pixel.x, pixel.y)) return false;

    double target_xd = (static_cast<double>(pixel.x) - static_cast<double>(params_.intrinsics.cx)) /
                       static_cast<double>(params_.intrinsics.fx);
    double target_yd = (static_cast<double>(pixel.y) - static_cast<double>(params_.intrinsics.cy)) /
                       static_cast<double>(params_.intrinsics.fy);
    if (!std::isfinite(target_xd) || !std::isfinite(target_yd)) return false;

    double x = target_xd;
    double y = target_yd;
    double tol = std::max(static_cast<double>(params_.convergence_tol), 1e-12);
    bool converged = false;

    for (uint32_t iter = 0; iter < params_.max_iterations; ++iter) {
        double xd = 0.0, yd = 0.0;
        double j00 = 0.0, j01 = 0.0, j10 = 0.0, j11 = 0.0;
        if (!DistortAndJacobian(x, y, xd, yd, j00, j01, j10, j11)) return false;

        double ex = xd - target_xd;
        double ey = yd - target_yd;
        double err = std::hypot(ex, ey);

        double det = j00 * j11 - j01 * j10;
        if (det <= 1e-6) {
            return false;  // Entered non-invertible fold-back region.
        }

        if (err <= tol) {
            converged = true;
            break;
        }

        double dx = (j11 * ex - j01 * ey) / det;
        double dy = (-j10 * ex + j00 * ey) / det;
        // Damped step to prevent overshooting into fold-back regions.
        double step_norm = std::hypot(dx, dy);
        if (step_norm > 1.0) {
            dx /= step_norm;
            dy /= step_norm;
        }
        x -= dx;
        y -= dy;

        if (!std::isfinite(x) || !std::isfinite(y) ||
            (x * x + y * y) > static_cast<double>(params_.max_r2)) {
            return false;
        }
    }

    if (!converged) {
        // Final check after last iteration update.
        double xd = 0.0, yd = 0.0;
        double j00 = 0.0, j01 = 0.0, j10 = 0.0, j11 = 0.0;
        if (!DistortAndJacobian(x, y, xd, yd, j00, j01, j10, j11)) return false;
        double det = j00 * j11 - j01 * j10;
        if (det <= 1e-6) return false;
        if (std::hypot(xd - target_xd, yd - target_yd) > tol) return false;
    }

    double norm = std::sqrt(x * x + y * y + 1.0);
    if (!std::isfinite(norm) || norm <= 1e-12) return false;
    unitRay = {
        static_cast<float>(x / norm),
        static_cast<float>(y / norm),
        static_cast<float>(1.0 / norm),
    };
    return true;
}

// ============================================================================
// OpenCvFisheyeCameraModel
// ============================================================================

OpenCvFisheyeCameraModel::OpenCvFisheyeCameraModel(const OpenCvFisheyeParams& params)
    : params_(params) {
    ComputeMonotonicDomain();
}

double OpenCvFisheyeCameraModel::EvalThetaD(double theta) const {
    double t2 = theta * theta;
    double t4 = t2 * t2;
    double t6 = t4 * t2;
    double t8 = t4 * t4;
    return theta * (1.0 + params_.k1 * t2 + params_.k2 * t4 + params_.k3 * t6 + params_.k4 * t8);
}

double OpenCvFisheyeCameraModel::EvalThetaDDeriv(double theta) const {
    double t2 = theta * theta;
    double t4 = t2 * t2;
    double t6 = t4 * t2;
    double t8 = t4 * t4;
    return 1.0 + 3.0 * params_.k1 * t2 + 5.0 * params_.k2 * t4 +
           7.0 * params_.k3 * t6 + 9.0 * params_.k4 * t8;
}

void OpenCvFisheyeCameraModel::ComputeMonotonicDomain() {
    double half_fov_limit = std::clamp(static_cast<double>(params_.max_fov_rad) * 0.5,
                                       1e-4, kPiD - 1e-4);
    constexpr int kSteps = 2048;
    double prev_t = 0.0;
    double valid_max = half_fov_limit;

    for (int i = 1; i <= kSteps; ++i) {
        double t = half_fov_limit * (static_cast<double>(i) / static_cast<double>(kSteps));
        if (EvalThetaDDeriv(t) <= 1e-6) {
            // Refine critical point via bisection on [prev_t, t].
            double lo = prev_t;
            double hi = t;
            for (int b = 0; b < 40; ++b) {
                double mid = 0.5 * (lo + hi);
                if (EvalThetaDDeriv(mid) > 1e-6) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            valid_max = lo;
            break;
        }
        prev_t = t;
    }

    theta_max_valid_ = valid_max;
    theta_d_max_ = EvalThetaD(theta_max_valid_);
}

bool OpenCvFisheyeCameraModel::Project(const Vec3f& point, Vec2f& pixel) const {
    if (!HasValidIntrinsics(params_.intrinsics) || !IsFiniteVec3(point)) return false;
    double px = static_cast<double>(point.x);
    double py = static_cast<double>(point.y);
    double pz = static_cast<double>(point.z);
    double norm2 = px * px + py * py + pz * pz;
    if (norm2 <= 1e-12) return false;

    double r_xy = std::hypot(px, py);
    // Note: atan2(r_xy, pz) handles z > 0, z == 0, AND z < 0 (FOV >= 180 deg) without clipping!
    double theta = std::atan2(r_xy, pz);
    if (theta > theta_max_valid_ + 1e-9) return false;

    double xd = 0.0;
    double yd = 0.0;
    if (r_xy > 1e-12) {
        double theta_d = EvalThetaD(theta);
        double scale = theta_d / r_xy;
        xd = scale * px;
        yd = scale * py;
    } else if (pz < 0.0) {
        // Directly behind camera (theta == pi) is undefined azimuthally and outside < 360 deg FOV.
        return false;
    }

    double u = xd * static_cast<double>(params_.intrinsics.fx) +
               static_cast<double>(params_.intrinsics.cx);
    double v = yd * static_cast<double>(params_.intrinsics.fy) +
               static_cast<double>(params_.intrinsics.cy);
    if (!std::isfinite(u) || !std::isfinite(v)) return false;
    if (!WithinValidCircle(params_.intrinsics, u, v)) return false;

    pixel = {static_cast<float>(u), static_cast<float>(v)};
    return true;
}

bool OpenCvFisheyeCameraModel::Unproject(const Vec2f& pixel, Vec3f& unitRay) const {
    if (!HasValidIntrinsics(params_.intrinsics) || !IsFiniteVec2(pixel)) return false;
    if (!WithinValidCircle(params_.intrinsics, pixel.x, pixel.y)) return false;

    double mx = (static_cast<double>(pixel.x) - static_cast<double>(params_.intrinsics.cx)) /
                static_cast<double>(params_.intrinsics.fx);
    double my = (static_cast<double>(pixel.y) - static_cast<double>(params_.intrinsics.cy)) /
                static_cast<double>(params_.intrinsics.fy);
    double theta_d = std::hypot(mx, my);
    if (!std::isfinite(theta_d)) return false;
    if (theta_d < 1e-12) {
        unitRay = {0.0f, 0.0f, 1.0f};
        return true;
    }

    double theta = 0.0;
    double tol = std::max(static_cast<double>(params_.convergence_tol), 1e-12);
    if (!SolveMonotonicTheta(theta_d, theta_max_valid_, theta_d_max_,
                             params_.max_iterations, tol,
                             [this](double t) { return EvalThetaD(t); },
                             [this](double t) { return EvalThetaDDeriv(t); },
                             theta)) {
        return false;
    }

    double sin_t = std::sin(theta);
    double cos_t = std::cos(theta);
    double rx = (mx / theta_d) * sin_t;
    double ry = (my / theta_d) * sin_t;
    double rz = cos_t;
    double n = std::sqrt(rx * rx + ry * ry + rz * rz);
    if (!std::isfinite(n) || n <= 1e-12) return false;

    unitRay = {
        static_cast<float>(rx / n),
        static_cast<float>(ry / n),
        static_cast<float>(rz / n),
    };
    return true;
}

// ============================================================================
// KannalaBrandtCameraModel
// ============================================================================

KannalaBrandtCameraModel::KannalaBrandtCameraModel(const KannalaBrandtParams& params)
    : params_(params) {
    ComputeMonotonicDomain();
}

double KannalaBrandtCameraModel::EvalRadius(double theta) const {
    double t2 = theta * theta;
    double t3 = t2 * theta;
    double t5 = t3 * t2;
    double t7 = t5 * t2;
    double t9 = t7 * t2;
    return static_cast<double>(params_.k0) * theta +
           static_cast<double>(params_.k1) * t3 +
           static_cast<double>(params_.k2) * t5 +
           static_cast<double>(params_.k3) * t7 +
           static_cast<double>(params_.k4) * t9;
}

double KannalaBrandtCameraModel::EvalRadiusDeriv(double theta) const {
    double t2 = theta * theta;
    double t4 = t2 * t2;
    double t6 = t4 * t2;
    double t8 = t4 * t4;
    return static_cast<double>(params_.k0) +
           3.0 * static_cast<double>(params_.k1) * t2 +
           5.0 * static_cast<double>(params_.k2) * t4 +
           7.0 * static_cast<double>(params_.k3) * t6 +
           9.0 * static_cast<double>(params_.k4) * t8;
}

void KannalaBrandtCameraModel::ComputeMonotonicDomain() {
    if (params_.k0 <= 1e-6f) {
        theta_max_valid_ = 0.0;
        r_max_ = 0.0;
        return;
    }
    double half_fov_limit = std::clamp(static_cast<double>(params_.max_fov_rad) * 0.5,
                                       1e-4, kPiD - 1e-4);
    constexpr int kSteps = 2048;
    double prev_t = 0.0;
    double valid_max = half_fov_limit;

    for (int i = 1; i <= kSteps; ++i) {
        double t = half_fov_limit * (static_cast<double>(i) / static_cast<double>(kSteps));
        if (EvalRadiusDeriv(t) <= 1e-6) {
            double lo = prev_t;
            double hi = t;
            for (int b = 0; b < 40; ++b) {
                double mid = 0.5 * (lo + hi);
                if (EvalRadiusDeriv(mid) > 1e-6) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            valid_max = lo;
            break;
        }
        prev_t = t;
    }

    theta_max_valid_ = valid_max;
    r_max_ = EvalRadius(theta_max_valid_);
}

bool KannalaBrandtCameraModel::Project(const Vec3f& point, Vec2f& pixel) const {
    if (!HasValidIntrinsics(params_.intrinsics) || !IsFiniteVec3(point)) return false;
    if (theta_max_valid_ <= 0.0) return false;

    double px = static_cast<double>(point.x);
    double py = static_cast<double>(point.y);
    double pz = static_cast<double>(point.z);
    if (px * px + py * py + pz * pz <= 1e-12) return false;

    double r_xy = std::hypot(px, py);
    double theta = std::atan2(r_xy, pz);
    if (theta > theta_max_valid_ + 1e-9) return false;

    double xd = 0.0;
    double yd = 0.0;
    if (r_xy > 1e-12) {
        double r_theta = EvalRadius(theta);
        double scale = r_theta / r_xy;
        xd = scale * px;
        yd = scale * py;
    } else if (pz < 0.0) {
        return false;
    }

    double u = xd * static_cast<double>(params_.intrinsics.fx) +
               static_cast<double>(params_.intrinsics.cx);
    double v = yd * static_cast<double>(params_.intrinsics.fy) +
               static_cast<double>(params_.intrinsics.cy);
    if (!std::isfinite(u) || !std::isfinite(v)) return false;
    if (!WithinValidCircle(params_.intrinsics, u, v)) return false;

    pixel = {static_cast<float>(u), static_cast<float>(v)};
    return true;
}

bool KannalaBrandtCameraModel::Unproject(const Vec2f& pixel, Vec3f& unitRay) const {
    if (!HasValidIntrinsics(params_.intrinsics) || !IsFiniteVec2(pixel)) return false;
    if (theta_max_valid_ <= 0.0) return false;
    if (!WithinValidCircle(params_.intrinsics, pixel.x, pixel.y)) return false;

    double mx = (static_cast<double>(pixel.x) - static_cast<double>(params_.intrinsics.cx)) /
                static_cast<double>(params_.intrinsics.fx);
    double my = (static_cast<double>(pixel.y) - static_cast<double>(params_.intrinsics.cy)) /
                static_cast<double>(params_.intrinsics.fy);
    double r = std::hypot(mx, my);
    if (!std::isfinite(r)) return false;
    if (r < 1e-12) {
        unitRay = {0.0f, 0.0f, 1.0f};
        return true;
    }

    double theta = 0.0;
    double tol = std::max(static_cast<double>(params_.convergence_tol), 1e-12);
    if (!SolveMonotonicTheta(r, theta_max_valid_, r_max_,
                             params_.max_iterations, tol,
                             [this](double t) { return EvalRadius(t); },
                             [this](double t) { return EvalRadiusDeriv(t); },
                             theta)) {
        return false;
    }

    double sin_t = std::sin(theta);
    double cos_t = std::cos(theta);
    double rx = (mx / r) * sin_t;
    double ry = (my / r) * sin_t;
    double rz = cos_t;
    double n = std::sqrt(rx * rx + ry * ry + rz * rz);
    if (!std::isfinite(n) || n <= 1e-12) return false;

    unitRay = {
        static_cast<float>(rx / n),
        static_cast<float>(ry / n),
        static_cast<float>(rz / n),
    };
    return true;
}

}  // namespace gs
