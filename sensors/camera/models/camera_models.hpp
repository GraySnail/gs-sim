#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "engine/core/math/math_types.hpp"

namespace gs {

enum class CameraModelType : uint8_t {
    kPinhole = 0,
    kBrownConrady = 1,
    kOpenCvFisheye = 2,
    kKannalaBrandt = 3,
    kFTheta = 4,
    kMeiUnified = 5,
    kVendorLut = 6,
};

const char* CameraModelTypeToString(CameraModelType type);

struct CameraIntrinsics {
    uint32_t width = 1920;
    uint32_t height = 1080;
    float fx = 960.0f;
    float fy = 960.0f;
    float cx = 959.5f;
    float cy = 539.5f;
    float valid_radius_px = 0.0f;  // 0 disables circular imaging mask; > 0 enforces hypot(u-cx, v-cy) <= R.
};

// Camera math model interface (camera optical frame: x right, y down, z forward, meters;
// pixel coordinates: u right, v down, top-left pixel center at (0, 0)).
class ICameraModel {
public:
    virtual ~ICameraModel() = default;
    virtual CameraModelType Type() const = 0;
    virtual bool Project(const Vec3f& point, Vec2f& pixel) const = 0;
    virtual bool Unproject(const Vec2f& pixel, Vec3f& unitRay) const = 0;
};

// 1. Ideal Pinhole model: z > 0, u = (x/z)*fx + cx, v = (y/z)*fy + cy.
class PinholeCameraModel final : public ICameraModel {
public:
    explicit PinholeCameraModel(const CameraIntrinsics& intrinsics);

    CameraModelType Type() const override { return CameraModelType::kPinhole; }
    const CameraIntrinsics& Intrinsics() const { return intrinsics_; }

    bool Project(const Vec3f& point, Vec2f& pixel) const override;
    bool Unproject(const Vec2f& pixel, Vec3f& unitRay) const override;

private:
    CameraIntrinsics intrinsics_;
};

// 2. Brown-Conrady rational radial (k1..k6) + tangential (p1, p2) distortion model.
struct BrownConradyParams {
    CameraIntrinsics intrinsics{};
    float k1 = 0.0f;
    float k2 = 0.0f;
    float k3 = 0.0f;
    float k4 = 0.0f;
    float k5 = 0.0f;
    float k6 = 0.0f;
    float p1 = 0.0f;
    float p2 = 0.0f;
    uint32_t max_iterations = 30;
    float convergence_tol = 1e-7f;
    float max_r2 = 64.0f;  // Bound on normalized r^2 to reject divergent/non-invertible zones.
};

class BrownConradyCameraModel final : public ICameraModel {
public:
    explicit BrownConradyCameraModel(const BrownConradyParams& params);

    CameraModelType Type() const override { return CameraModelType::kBrownConrady; }
    const BrownConradyParams& Params() const { return params_; }

    bool Project(const Vec3f& point, Vec2f& pixel) const override;
    bool Unproject(const Vec2f& pixel, Vec3f& unitRay) const override;

private:
    BrownConradyParams params_;

    bool DistortAndJacobian(double x, double y,
                            double& xd, double& yd,
                            double& j00, double& j01,
                            double& j10, double& j11) const;
};

// 3. OpenCV Fisheye equidistant model:
//    theta_d = theta * (1 + k1*theta^2 + k2*theta^4 + k3*theta^6 + k4*theta^8)
//    Supports FOV >= 180 deg (does NOT clip z <= 0); verifies monotonic domain.
struct OpenCvFisheyeParams {
    CameraIntrinsics intrinsics{1280, 1080, 320.0f, 320.0f, 639.5f, 539.5f, 0.0f};
    float k1 = 0.0f;
    float k2 = 0.0f;
    float k3 = 0.0f;
    float k4 = 0.0f;
    float max_fov_rad = 220.0f * kPiF / 180.0f;  // Full FOV limit (half-angle <= pi - eps).
    uint32_t max_iterations = 30;
    float convergence_tol = 1e-7f;
};

class OpenCvFisheyeCameraModel final : public ICameraModel {
public:
    explicit OpenCvFisheyeCameraModel(const OpenCvFisheyeParams& params);

    CameraModelType Type() const override { return CameraModelType::kOpenCvFisheye; }
    const OpenCvFisheyeParams& Params() const { return params_; }
    double MaxMonotonicThetaRad() const { return theta_max_valid_; }
    double MaxValidThetaD() const { return theta_d_max_; }

    bool Project(const Vec3f& point, Vec2f& pixel) const override;
    bool Unproject(const Vec2f& pixel, Vec3f& unitRay) const override;

private:
    OpenCvFisheyeParams params_;
    double theta_max_valid_ = 0.0;
    double theta_d_max_ = 0.0;

    double EvalThetaD(double theta) const;
    double EvalThetaDDeriv(double theta) const;
    void ComputeMonotonicDomain();
};

// 4. Kannala-Brandt generic odd-degree polynomial fisheye model:
//    r(theta) = k0*theta + k1*theta^3 + k2*theta^5 + k3*theta^7 + k4*theta^9
//    (k0 defaults to 1.0f for normalized focal length fx/fy; supports FOV >= 180 deg).
struct KannalaBrandtParams {
    CameraIntrinsics intrinsics{1280, 1080, 320.0f, 320.0f, 639.5f, 539.5f, 0.0f};
    float k0 = 1.0f;
    float k1 = 0.0f;
    float k2 = 0.0f;
    float k3 = 0.0f;
    float k4 = 0.0f;
    float max_fov_rad = 220.0f * kPiF / 180.0f;
    uint32_t max_iterations = 30;
    float convergence_tol = 1e-7f;
};

class KannalaBrandtCameraModel final : public ICameraModel {
public:
    explicit KannalaBrandtCameraModel(const KannalaBrandtParams& params);

    CameraModelType Type() const override { return CameraModelType::kKannalaBrandt; }
    const KannalaBrandtParams& Params() const { return params_; }
    double MaxMonotonicThetaRad() const { return theta_max_valid_; }
    double MaxValidRadius() const { return r_max_; }

    bool Project(const Vec3f& point, Vec2f& pixel) const override;
    bool Unproject(const Vec2f& pixel, Vec3f& unitRay) const override;

private:
    KannalaBrandtParams params_;
    double theta_max_valid_ = 0.0;
    double r_max_ = 0.0;

    double EvalRadius(double theta) const;
    double EvalRadiusDeriv(double theta) const;
    void ComputeMonotonicDomain();
};

}  // namespace gs
