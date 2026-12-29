#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace gs {

constexpr float kPiF = 3.14159265358979323846f;
constexpr double kPiD = 3.14159265358979323846;

struct Vec2f {
    float x = 0.0f;
    float y = 0.0f;

    Vec2f operator+(const Vec2f& r) const { return {x + r.x, y + r.y}; }
    Vec2f operator-(const Vec2f& r) const { return {x - r.x, y - r.y}; }
    Vec2f operator*(float s) const { return {x * s, y * s}; }
};

struct Vec3f {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    Vec3f operator+(const Vec3f& r) const { return {x + r.x, y + r.y, z + r.z}; }
    Vec3f operator-(const Vec3f& r) const { return {x - r.x, y - r.y, z - r.z}; }
    Vec3f operator-() const { return {-x, -y, -z}; }
    Vec3f operator*(float s) const { return {x * s, y * s, z * s}; }
    Vec3f operator/(float s) const { return {x / s, y / s, z / s}; }
    Vec3f& operator+=(const Vec3f& r) { x += r.x; y += r.y; z += r.z; return *this; }
    Vec3f& operator-=(const Vec3f& r) { x -= r.x; y -= r.y; z -= r.z; return *this; }

    float Dot(const Vec3f& r) const { return x * r.x + y * r.y + z * r.z; }
    Vec3f Cross(const Vec3f& r) const {
        return {y * r.z - z * r.y, z * r.x - x * r.z, x * r.y - y * r.x};
    }
    float LengthSq() const { return x * x + y * y + z * z; }
    float Length() const { return std::sqrt(LengthSq()); }
    Vec3f Normalized() const {
        float l = Length();
        return l > 1e-12f ? (*this / l) : Vec3f{0.0f, 0.0f, 0.0f};
    }
};

inline Vec3f operator*(float s, const Vec3f& v) { return v * s; }

struct Vec3d {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    Vec3d operator+(const Vec3d& r) const { return {x + r.x, y + r.y, z + r.z}; }
    Vec3d operator-(const Vec3d& r) const { return {x - r.x, y - r.y, z - r.z}; }
    Vec3d operator*(double s) const { return {x * s, y * s, z * s}; }
    double Dot(const Vec3d& r) const { return x * r.x + y * r.y + z * r.z; }
    double Length() const { return std::sqrt(x * x + y * y + z * z); }
};

struct Vec4f {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;
};

// Unit quaternion stored as (x, y, z, w); active right-handed rotation.
struct Quatf {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 1.0f;

    static Quatf Identity() { return {0.0f, 0.0f, 0.0f, 1.0f}; }

    Quatf Normalized() const {
        float l = std::sqrt(x * x + y * y + z * z + w * w);
        if (l < 1e-12f) return Identity();
        return {x / l, y / l, z / l, w / l};
    }

    Quatf Conjugate() const { return {-x, -y, -z, w}; }

    Quatf operator*(const Quatf& q) const {
        return {
            w * q.x + x * q.w + y * q.z - z * q.y,
            w * q.y - x * q.z + y * q.w + z * q.x,
            w * q.z + x * q.y - y * q.x + z * q.w,
            w * q.w - x * q.x - y * q.y - z * q.z,
        };
    }

    Vec3f Rotate(const Vec3f& v) const {
        Vec3f u{x, y, z};
        Vec3f t = 2.0f * u.Cross(v);
        return v + w * t + u.Cross(t);
    }

    // Spec: Euler composition Rz(yaw) * Ry(pitch) * Rx(roll), angles in radians.
    // Yaw = 0 faces East (+x), positive yaw turns toward North (+y).
    static Quatf FromEulerZYX(float roll, float pitch, float yaw) {
        float cr = std::cos(roll * 0.5f), sr = std::sin(roll * 0.5f);
        float cp = std::cos(pitch * 0.5f), sp = std::sin(pitch * 0.5f);
        float cy = std::cos(yaw * 0.5f), sy = std::sin(yaw * 0.5f);
        Quatf q{
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        };
        return q.Normalized();
    }

    static Quatf FromAxisAngle(const Vec3f& axis, float angle_rad) {
        Vec3f a = axis.Normalized();
        float s = std::sin(angle_rad * 0.5f);
        float c = std::cos(angle_rad * 0.5f);
        return Quatf{a.x * s, a.y * s, a.z * s, c}.Normalized();
    }

    // Shortest-arc SLERP (flips sign if dot < 0).
    static Quatf Slerp(const Quatf& a_in, const Quatf& b_in, float u) {
        Quatf a = a_in.Normalized();
        Quatf b = b_in.Normalized();
        float dot = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        if (dot < 0.0f) {
            dot = -dot;
            b = {-b.x, -b.y, -b.z, -b.w};
        }
        dot = std::clamp(dot, -1.0f, 1.0f);
        if (dot > 0.9995f) {
            return Quatf{
                a.x + u * (b.x - a.x),
                a.y + u * (b.y - a.y),
                a.z + u * (b.z - a.z),
                a.w + u * (b.w - a.w),
            }.Normalized();
        }
        float theta_0 = std::acos(dot);
        float theta = theta_0 * u;
        float sin_theta = std::sin(theta);
        float sin_theta_0 = std::sin(theta_0);
        float s0 = std::cos(theta) - dot * sin_theta / sin_theta_0;
        float s1 = sin_theta / sin_theta_0;
        return Quatf{
            s0 * a.x + s1 * b.x,
            s0 * a.y + s1 * b.y,
            s0 * a.z + s1 * b.z,
            s0 * a.w + s1 * b.w,
        }.Normalized();
    }
};

// Column-major 4x4 matrix (m[col * 4 + row]), operating on column vectors.
struct Mat4f {
    std::array<float, 16> m{};

    static Mat4f Identity() {
        Mat4f r;
        r.m = {1, 0, 0, 0,
               0, 1, 0, 0,
               0, 0, 1, 0,
               0, 0, 0, 1};
        return r;
    }

    float& At(int row, int col) { return m[static_cast<size_t>(col * 4 + row)]; }
    float At(int row, int col) const { return m[static_cast<size_t>(col * 4 + row)]; }

    Mat4f operator*(const Mat4f& rhs) const {
        Mat4f out;
        for (int c = 0; c < 4; ++c) {
            for (int r = 0; r < 4; ++r) {
                float sum = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    sum += At(r, k) * rhs.At(k, c);
                }
                out.At(r, c) = sum;
            }
        }
        return out;
    }

    Vec4f operator*(const Vec4f& v) const {
        return {
            At(0, 0) * v.x + At(0, 1) * v.y + At(0, 2) * v.z + At(0, 3) * v.w,
            At(1, 0) * v.x + At(1, 1) * v.y + At(1, 2) * v.z + At(1, 3) * v.w,
            At(2, 0) * v.x + At(2, 1) * v.y + At(2, 2) * v.z + At(2, 3) * v.w,
            At(3, 0) * v.x + At(3, 1) * v.y + At(3, 2) * v.z + At(3, 3) * v.w,
        };
    }

    static Mat4f PerspectiveVulkan(float fx, float fy, float cx, float cy,
                                   float width, float height, float znear, float zfar) {
        // Maps camera optical frame (x right, y down, z forward) to Vulkan NDC
        // (x in [-1, 1] right, y in [-1, 1] down, z in [0, 1]).
        Mat4f p{};
        p.At(0, 0) = 2.0f * fx / width;
        p.At(0, 2) = (2.0f * (cx + 0.5f) / width) - 1.0f;
        p.At(1, 1) = 2.0f * fy / height;
        p.At(1, 2) = (2.0f * (cy + 0.5f) / height) - 1.0f;
        p.At(2, 2) = zfar / (zfar - znear);
        p.At(2, 3) = -(zfar * znear) / (zfar - znear);
        p.At(3, 2) = 1.0f;
        return p;
    }
};

// Rigid transform T_A_B: transforms points/directions from frame B into frame A.
struct Transform3f {
    Vec3f translation{};
    Quatf rotation = Quatf::Identity();

    static Transform3f Identity() { return {}; }

    Vec3f TransformPoint(const Vec3f& p) const {
        return rotation.Rotate(p) + translation;
    }

    Vec3f TransformDirection(const Vec3f& d) const {
        return rotation.Rotate(d);
    }

    // Rigid inverse: R^T * (p - t)
    Transform3f Inverse() const {
        Quatf inv_r = rotation.Normalized().Conjugate();
        Vec3f inv_t = inv_r.Rotate(-translation);
        return {inv_t, inv_r};
    }

    // Composition T_A_C = T_A_B * T_B_C
    Transform3f operator*(const Transform3f& rhs) const {
        return {
            translation + rotation.Rotate(rhs.translation),
            (rotation * rhs.rotation).Normalized(),
        };
    }

    Mat4f ToMatrix() const {
        Quatf q = rotation.Normalized();
        float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
        float xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
        float wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;

        Mat4f mat = Mat4f::Identity();
        mat.At(0, 0) = 1.0f - 2.0f * (yy + zz);
        mat.At(1, 0) = 2.0f * (xy + wz);
        mat.At(2, 0) = 2.0f * (xz - wy);

        mat.At(0, 1) = 2.0f * (xy - wz);
        mat.At(1, 1) = 1.0f - 2.0f * (xx + zz);
        mat.At(2, 1) = 2.0f * (yz + wx);

        mat.At(0, 2) = 2.0f * (xz + wy);
        mat.At(1, 2) = 2.0f * (yz - wx);
        mat.At(2, 2) = 1.0f - 2.0f * (xx + yy);

        mat.At(0, 3) = translation.x;
        mat.At(1, 3) = translation.y;
        mat.At(2, 3) = translation.z;
        return mat;
    }
};

struct Aabb3f {
    Vec3f min{1e30f, 1e30f, 1e30f};
    Vec3f max{-1e30f, -1e30f, -1e30f};

    bool IsValid() const {
        return min.x <= max.x && min.y <= max.y && min.z <= max.z;
    }

    void Expand(const Vec3f& p) {
        min.x = std::min(min.x, p.x);
        min.y = std::min(min.y, p.y);
        min.z = std::min(min.z, p.z);
        max.x = std::max(max.x, p.x);
        max.y = std::max(max.y, p.y);
        max.z = std::max(max.z, p.z);
    }

    void Expand(const Aabb3f& b) {
        if (!b.IsValid()) return;
        Expand(b.min);
        Expand(b.max);
    }

    void ExpandMargin(float m) {
        min -= Vec3f{m, m, m};
        max += Vec3f{m, m, m};
    }

    bool Intersects(const Aabb3f& o) const {
        return (min.x <= o.max.x && max.x >= o.min.x) &&
               (min.y <= o.max.y && max.y >= o.min.y) &&
               (min.z <= o.max.z && max.z >= o.min.z);
    }

    Vec3f Center() const { return (min + max) * 0.5f; }
    Vec3f HalfExtents() const { return (max - min) * 0.5f; }
};

// Cubic Hermite position interpolation on u in [0, 1], interval h = t1 - t0 > 0.
inline Vec3f HermitePosition(const Vec3f& p0, const Vec3f& v0,
                             const Vec3f& p1, const Vec3f& v1,
                             float h, float u) {
    float u2 = u * u;
    float u3 = u2 * u;
    float h00 = 2.0f * u3 - 3.0f * u2 + 1.0f;
    float h10 = u3 - 2.0f * u2 + u;
    float h01 = -2.0f * u3 + 3.0f * u2;
    float h11 = u3 - u2;
    return h00 * p0 + (h10 * h) * v0 + h01 * p1 + (h11 * h) * v1;
}

inline Vec3f HermiteVelocity(const Vec3f& p0, const Vec3f& v0,
                             const Vec3f& p1, const Vec3f& v1,
                             float h, float u) {
    if (h <= 1e-12f) return v0;
    float u2 = u * u;
    float dh00 = (6.0f * u2 - 6.0f * u) / h;
    float dh10 = 3.0f * u2 - 4.0f * u + 1.0f;
    float dh01 = (-6.0f * u2 + 6.0f * u) / h;
    float dh11 = 3.0f * u2 - 2.0f * u;
    return dh00 * p0 + dh10 * v0 + dh01 * p1 + dh11 * v1;
}

}  // namespace gs
