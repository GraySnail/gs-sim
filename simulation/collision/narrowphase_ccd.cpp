#include "simulation/collision/narrowphase_ccd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>

namespace gs {

namespace {

constexpr float kEps = 1e-6f;
constexpr double kEpsD = 1e-12;

ContactResult SwapContactResult(const ContactResult& r) {
    ContactResult out = r;
    out.normal_a_to_b = -r.normal_a_to_b;
    out.closest_point_a = r.closest_point_b;
    out.closest_point_b = r.closest_point_a;
    return out;
}

float QuatAngleDeltaRad(const Quatf& a_in, const Quatf& b_in) {
    Quatf a = a_in.Normalized();
    Quatf b = b_in.Normalized();
    float dot = std::abs(a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w);
    dot = std::clamp(dot, 0.0f, 1.0f);
    return 2.0f * std::acos(dot);
}

bool IsConstantOrientationLinear(const MotionSegment& seg) {
    if (seg.is_breakpoint) return false;
    float dt = std::max(0.0f, (seg.t_end - seg.t_start).ToSecondsFloat());
    if (QuatAngleDeltaRad(seg.pose_start.rotation, seg.pose_end.rotation) > 1e-5f) {
        return false;
    }
    if (seg.angular_vel.Length() * dt > 1e-5f) {
        return false;
    }
    if (seg.accel.Length() * dt * dt > 1e-6f) {
        return false;
    }
    if (seg.has_analytic_eval && dt > 1e-9f) {
        Vec3f v_chord = (seg.pose_end.translation - seg.pose_start.translation) / dt;
        if ((seg.vel_start - v_chord).Length() > 1e-4f ||
            (seg.vel_end - v_chord).Length() > 1e-4f) {
            return false;
        }
    }
    return true;
}

bool IsObbLike(ShapeType t) {
    return t == ShapeType::kObb || t == ShapeType::kTriggerZone;
}

Vec3f ClampToAabb(const Vec3f& p, const Vec3f& half_ext) {
    return {
        std::clamp(p.x, -half_ext.x, half_ext.x),
        std::clamp(p.y, -half_ext.y, half_ext.y),
        std::clamp(p.z, -half_ext.z, half_ext.z),
    };
}

// Closest points between 3D segments P0-P1 and Q0-Q1 (Ericson, RTCD 5.1.9).
void ClosestPointsSegmentSegment(const Vec3f& p0, const Vec3f& p1,
                                 const Vec3f& q0, const Vec3f& q1,
                                 Vec3f& out_p, Vec3f& out_q) {
    Vec3f d1 = p1 - p0;
    Vec3f d2 = q1 - q0;
    Vec3f r = p0 - q0;
    float a = d1.Dot(d1);
    float e = d2.Dot(d2);
    float f = d2.Dot(r);

    float s = 0.0f;
    float t = 0.0f;

    if (a <= 1e-12f && e <= 1e-12f) {
        out_p = p0;
        out_q = q0;
        return;
    }
    if (a <= 1e-12f) {
        s = 0.0f;
        t = std::clamp(f / e, 0.0f, 1.0f);
    } else {
        float c = d1.Dot(r);
        if (e <= 1e-12f) {
            t = 0.0f;
            s = std::clamp(-c / a, 0.0f, 1.0f);
        } else {
            float b = d1.Dot(d2);
            float denom = a * e - b * b;
            if (denom > 1e-12f) {
                s = std::clamp((b * f - c * e) / denom, 0.0f, 1.0f);
            } else {
                s = 0.0f;
            }
            t = (b * s + f) / e;
            if (t < 0.0f) {
                t = 0.0f;
                s = std::clamp(-c / a, 0.0f, 1.0f);
            } else if (t > 1.0f) {
                t = 1.0f;
                s = std::clamp((b - c) / a, 0.0f, 1.0f);
            }
        }
    }

    out_p = p0 + d1 * s;
    out_q = q0 + d2 * t;
}

// Closest point on triangle (a, b, c) to point p (Ericson, RTCD 5.1.5).
Vec3f ClosestPointOnTriangle(const Vec3f& p, const Vec3f& a, const Vec3f& b, const Vec3f& c) {
    Vec3f ab = b - a;
    Vec3f ac = c - a;
    Vec3f ap = p - a;
    float d1 = ab.Dot(ap);
    float d2 = ac.Dot(ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return a;

    Vec3f bp = p - b;
    float d3 = ab.Dot(bp);
    float d4 = ac.Dot(bp);
    if (d3 >= 0.0f && d4 <= d3) return b;

    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float v = d1 / (d1 - d3);
        return a + ab * v;
    }

    Vec3f cp = p - c;
    float d5 = ab.Dot(cp);
    float d6 = ac.Dot(cp);
    if (d6 >= 0.0f && d5 <= d6) return c;

    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float w = d2 / (d2 - d6);
        return a + ac * w;
    }

    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }

    float denom = 1.0f / (va + vb + vc);
    float v = vb * denom;
    float w = vc * denom;
    return a + ab * v + ac * w;
}

// Exact globally optimal closest points between segment (p0, p1) and axis-aligned box [-e, +e].
void ClosestPointsSegmentAabb(const Vec3f& p0, const Vec3f& p1, const Vec3f& e,
                              Vec3f& out_seg_pt, Vec3f& out_box_pt) {
    Vec3f d = p1 - p0;
    float p0_arr[3] = {p0.x, p0.y, p0.z};
    float d_arr[3] = {d.x, d.y, d.z};
    float e_arr[3] = {e.x, e.y, e.z};

    // Collect breakpoints in [0, 1] where the segment crosses any of the 6 box planes.
    std::array<float, 8> splits{};
    size_t n_splits = 0;
    splits[n_splits++] = 0.0f;
    splits[n_splits++] = 1.0f;
    for (int k = 0; k < 3; ++k) {
        if (std::abs(d_arr[k]) > 1e-12f) {
            float s_neg = (-e_arr[k] - p0_arr[k]) / d_arr[k];
            float s_pos = (e_arr[k] - p0_arr[k]) / d_arr[k];
            if (s_neg > 0.0f && s_neg < 1.0f) splits[n_splits++] = s_neg;
            if (s_pos > 0.0f && s_pos < 1.0f) splits[n_splits++] = s_pos;
        }
    }
    std::sort(splits.begin(), splits.begin() + n_splits);

    float best_d2 = std::numeric_limits<float>::max();
    auto eval_candidate = [&](float s) {
        s = std::clamp(s, 0.0f, 1.0f);
        Vec3f sp = p0 + d * s;
        Vec3f bp = ClampToAabb(sp, e);
        float d2 = (sp - bp).LengthSq();
        if (d2 < best_d2) {
            best_d2 = d2;
            out_seg_pt = sp;
            out_box_pt = bp;
        }
    };

    eval_candidate(0.0f);
    eval_candidate(1.0f);

    // On each sub-interval, the clamped coordinates are constant, so squared distance is
    // a single exact quadratic A*s^2 + 2*B*s + C.
    for (size_t i = 0; i + 1 < n_splits; ++i) {
        float s0 = splits[i];
        float s1 = splits[i + 1];
        if (s1 - s0 < 1e-9f) continue;
        float smid = 0.5f * (s0 + s1);
        float A = 0.0f;
        float B = 0.0f;
        for (int k = 0; k < 3; ++k) {
            float vmid = p0_arr[k] + d_arr[k] * smid;
            if (vmid < -e_arr[k]) {
                float offset = p0_arr[k] + e_arr[k];
                A += d_arr[k] * d_arr[k];
                B += d_arr[k] * offset;
            } else if (vmid > e_arr[k]) {
                float offset = p0_arr[k] - e_arr[k];
                A += d_arr[k] * d_arr[k];
                B += d_arr[k] * offset;
            }
        }
        eval_candidate(s0);
        eval_candidate(s1);
        if (A > 1e-12f) {
            float s_opt = std::clamp(-B / A, s0, s1);
            eval_candidate(s_opt);
        } else {
            eval_candidate(smid);
        }
    }
}

// ------------------------- 3D GJK Distance for Convex Primitives -------------------------

struct ConvexSupportShape {
    enum class Kind : uint8_t { kObb, kSphere, kCapsule, kTriangle } kind = Kind::kObb;
    Transform3f world{};
    Vec3f half_extents{};
    float radius = 0.0f;
    float half_height = 0.0f;
    Triangle3f tri{};

    Vec3f Support(const Vec3f& dir_world) const {
        switch (kind) {
            case Kind::kObb: {
                Vec3f dir_local = world.rotation.Conjugate().Rotate(dir_world);
                Vec3f p_local{
                    dir_local.x >= 0.0f ? half_extents.x : -half_extents.x,
                    dir_local.y >= 0.0f ? half_extents.y : -half_extents.y,
                    dir_local.z >= 0.0f ? half_extents.z : -half_extents.z,
                };
                return world.TransformPoint(p_local);
            }
            case Kind::kSphere: {
                float l = dir_world.Length();
                if (l < 1e-12f) return world.translation;
                return world.translation + dir_world * (radius / l);
            }
            case Kind::kCapsule: {
                Vec3f axis = world.TransformDirection({0.0f, 0.0f, 1.0f});
                Vec3f seg_pt = world.translation +
                               axis * (dir_world.Dot(axis) >= 0.0f ? half_height : -half_height);
                float l = dir_world.Length();
                if (l < 1e-12f) return seg_pt;
                return seg_pt + dir_world * (radius / l);
            }
            case Kind::kTriangle: {
                float d0 = tri.v0.Dot(dir_world);
                float d1 = tri.v1.Dot(dir_world);
                float d2 = tri.v2.Dot(dir_world);
                if (d0 >= d1 && d0 >= d2) return tri.v0;
                if (d1 >= d2) return tri.v1;
                return tri.v2;
            }
        }
        return world.translation;
    }

    Vec3f Center() const {
        if (kind == Kind::kTriangle) {
            return (tri.v0 + tri.v1 + tri.v2) * (1.0f / 3.0f);
        }
        return world.translation;
    }
};

struct GjkVertex {
    Vec3f w{};  // a - b
    Vec3f a{};
    Vec3f b{};
};

struct GjkDistanceResult {
    bool separated = false;
    float distance = 0.0f;
    Vec3f closest_a{};
    Vec3f closest_b{};
};

// Reduce simplex (1..4 vertices) to the sub-simplex closest to the origin,
// returning the closest point v on the Minkowski difference and updating barycentric weights.
Vec3f ReduceSimplexClosestToOrigin(std::array<GjkVertex, 4>& s, int& count,
                                   std::array<float, 4>& weights) {
    if (count == 1) {
        weights = {1.0f, 0.0f, 0.0f, 0.0f};
        return s[0].w;
    }
    if (count == 2) {
        Vec3f a = s[0].w;
        Vec3f b = s[1].w;
        Vec3f ab = b - a;
        float ab2 = ab.LengthSq();
        if (ab2 < 1e-14f) {
            count = 1;
            weights = {1.0f, 0.0f, 0.0f, 0.0f};
            return a;
        }
        float t = std::clamp(-a.Dot(ab) / ab2, 0.0f, 1.0f);
        if (t <= 0.0f) {
            count = 1;
            weights = {1.0f, 0.0f, 0.0f, 0.0f};
            return a;
        }
        if (t >= 1.0f) {
            s[0] = s[1];
            count = 1;
            weights = {1.0f, 0.0f, 0.0f, 0.0f};
            return b;
        }
        weights = {1.0f - t, t, 0.0f, 0.0f};
        return a + ab * t;
    }
    if (count == 3) {
        Vec3f a = s[0].w;
        Vec3f b = s[1].w;
        Vec3f c = s[2].w;
        Vec3f ab = b - a;
        Vec3f ac = c - a;
        Vec3f ao = -a;
        float d1 = ab.Dot(ao);
        float d2 = ac.Dot(ao);
        if (d1 <= 0.0f && d2 <= 0.0f) {
            count = 1;
            weights = {1.0f, 0.0f, 0.0f, 0.0f};
            return a;
        }
        Vec3f bo = -b;
        float d3 = ab.Dot(bo);
        float d4 = ac.Dot(bo);
        if (d3 >= 0.0f && d4 <= d3) {
            s[0] = s[1];
            count = 1;
            weights = {1.0f, 0.0f, 0.0f, 0.0f};
            return b;
        }
        float vc = d1 * d4 - d3 * d2;
        if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
            float v = d1 / (d1 - d3);
            count = 2;
            weights = {1.0f - v, v, 0.0f, 0.0f};
            return a + ab * v;
        }
        Vec3f co = -c;
        float d5 = ab.Dot(co);
        float d6 = ac.Dot(co);
        if (d6 >= 0.0f && d5 <= d6) {
            s[0] = s[2];
            count = 1;
            weights = {1.0f, 0.0f, 0.0f, 0.0f};
            return c;
        }
        float vb = d5 * d2 - d1 * d6;
        if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
            float w = d2 / (d2 - d6);
            s[1] = s[2];
            count = 2;
            weights = {1.0f - w, w, 0.0f, 0.0f};
            return a + ac * w;
        }
        float va = d3 * d6 - d5 * d4;
        if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
            float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
            s[0] = s[1];
            s[1] = s[2];
            count = 2;
            weights = {1.0f - w, w, 0.0f, 0.0f};
            return b + (c - b) * w;
        }
        float denom = va + vb + vc;
        if (std::abs(denom) < 1e-14f) {
            count = 1;
            weights = {1.0f, 0.0f, 0.0f, 0.0f};
            return a;
        }
        float u = va / denom;
        float v = vb / denom;
        float w = vc / denom;
        weights = {u, v, w, 0.0f};
        return a * u + b * v + c * w;
    }

    // Tetrahedron (count == 4): check if origin is inside, else test the 4 triangular faces.
    Vec3f a = s[0].w, b = s[1].w, c = s[2].w, d = s[3].w;
    auto point_outside_plane = [](const Vec3f& p, const Vec3f& q, const Vec3f& r, const Vec3f& ref) {
        Vec3f n = (q - p).Cross(r - p);
        float sign_o = (-p).Dot(n);
        float sign_ref = (ref - p).Dot(n);
        if (sign_ref * sign_ref < 1e-16f) return true;  // Degenerate tetrahedron
        return (sign_o * sign_ref) < 0.0f;
    };

    bool out_abc = point_outside_plane(a, b, c, d);
    bool out_acd = point_outside_plane(a, c, d, b);
    bool out_adb = point_outside_plane(a, d, b, c);
    bool out_bdc = point_outside_plane(b, d, c, a);

    if (!out_abc && !out_acd && !out_adb && !out_bdc) {
        // Origin inside tetrahedron -> overlapping.
        weights = {0.25f, 0.25f, 0.25f, 0.25f};
        return {0.0f, 0.0f, 0.0f};
    }

    float best_d2 = std::numeric_limits<float>::max();
    std::array<GjkVertex, 4> best_s{};
    int best_count = 1;
    std::array<float, 4> best_w{};
    Vec3f best_v{};

    auto test_face = [&](int i0, int i1, int i2) {
        std::array<GjkVertex, 4> sub = {s[i0], s[i1], s[i2], {}};
        int sub_count = 3;
        std::array<float, 4> sub_w{};
        Vec3f v = ReduceSimplexClosestToOrigin(sub, sub_count, sub_w);
        float d2 = v.LengthSq();
        if (d2 < best_d2) {
            best_d2 = d2;
            best_s = sub;
            best_count = sub_count;
            best_w = sub_w;
            best_v = v;
        }
    };

    if (out_abc) test_face(0, 1, 2);
    if (out_acd) test_face(0, 2, 3);
    if (out_adb) test_face(0, 3, 1);
    if (out_bdc) test_face(1, 3, 2);

    s = best_s;
    count = best_count;
    weights = best_w;
    return best_v;
}

GjkDistanceResult ComputeGjkDistance(const ConvexSupportShape& a, const ConvexSupportShape& b) {
    GjkDistanceResult res{};
    Vec3f dir = b.Center() - a.Center();
    if (dir.LengthSq() < 1e-12f) {
        dir = {1.0f, 0.0f, 0.0f};
    }

    auto support_pair = [&](const Vec3f& d) -> GjkVertex {
        Vec3f sa = a.Support(d);
        Vec3f sb = b.Support(-d);
        return {sa - sb, sa, sb};
    };

    std::array<GjkVertex, 4> simplex{};
    std::array<float, 4> weights{1.0f, 0.0f, 0.0f, 0.0f};
    simplex[0] = support_pair(dir);
    int count = 1;
    Vec3f v = simplex[0].w;

    for (int iter = 0; iter < 32; ++iter) {
        float v2 = v.LengthSq();
        if (v2 < 1e-12f) {
            res.separated = false;
            res.distance = 0.0f;
            return res;
        }
        GjkVertex w = support_pair(-v);
        // Check termination: no closer point in direction -v.
        float vw = v.Dot(w.w);
        if (v2 - vw <= 1e-6f * std::max(1.0f, v2)) {
            break;
        }
        // Check duplicate vertex.
        bool dup = false;
        for (int i = 0; i < count; ++i) {
            if ((simplex[i].w - w.w).LengthSq() < 1e-12f) {
                dup = true;
                break;
            }
        }
        if (dup) break;

        if (count < 4) {
            simplex[count++] = w;
        } else {
            simplex[3] = w;
        }
        v = ReduceSimplexClosestToOrigin(simplex, count, weights);
    }

    float dist = v.Length();
    if (dist <= 1e-6f) {
        res.separated = false;
        res.distance = 0.0f;
        return res;
    }

    Vec3f ca{};
    Vec3f cb{};
    for (int i = 0; i < count; ++i) {
        ca += simplex[i].a * weights[i];
        cb += simplex[i].b * weights[i];
    }
    res.separated = true;
    res.distance = dist;
    res.closest_a = ca;
    res.closest_b = cb;
    return res;
}

// Compute the centroid of all OBB vertices maximally supporting along dir_world (within tol).
Vec3f ObbSupportFaceCentroid(const Transform3f& obb_world, const Vec3f& half, const Vec3f& dir_world) {
    Vec3f dir_local = obb_world.rotation.Conjugate().Rotate(dir_world);
    float max_proj = std::abs(dir_local.x) * half.x +
                     std::abs(dir_local.y) * half.y +
                     std::abs(dir_local.z) * half.z;
    Vec3f sum{};
    int count = 0;
    for (int sx : {-1, 1}) {
        for (int sy : {-1, 1}) {
            for (int sz : {-1, 1}) {
                Vec3f corner{sx * half.x, sy * half.y, sz * half.z};
                float proj = corner.Dot(dir_local);
                if (proj >= max_proj - 1e-4f) {
                    sum += corner;
                    ++count;
                }
            }
        }
    }
    Vec3f local_avg = count > 0 ? (sum / static_cast<float>(count)) : Vec3f{};
    return obb_world.TransformPoint(local_avg);
}

// Get the supporting edge segment of an OBB along dir_world parallel to axis_idx (0, 1, or 2).
void ObbSupportEdge(const Transform3f& obb_world, const Vec3f& half,
                    const Vec3f& dir_world, int axis_idx,
                    Vec3f& out_p0, Vec3f& out_p1) {
    Vec3f dir_local = obb_world.rotation.Conjugate().Rotate(dir_world);
    float signs[3] = {
        dir_local.x >= 0.0f ? half.x : -half.x,
        dir_local.y >= 0.0f ? half.y : -half.y,
        dir_local.z >= 0.0f ? half.z : -half.z,
    };
    float h[3] = {half.x, half.y, half.z};
    float c0[3] = {signs[0], signs[1], signs[2]};
    float c1[3] = {signs[0], signs[1], signs[2]};
    c0[axis_idx] = -h[axis_idx];
    c1[axis_idx] = +h[axis_idx];
    out_p0 = obb_world.TransformPoint({c0[0], c0[1], c0[2]});
    out_p1 = obb_world.TransformPoint({c1[0], c1[1], c1[2]});
}

// ------------------------- Analytic Translating OBB CCD -------------------------

CcdResult SolveAnalyticTranslatingObbCcd(const CollisionProxy& proxy_a,
                                         const MotionSegment& seg_a,
                                         const CollisionProxy& proxy_b,
                                         const MotionSegment& seg_b,
                                         double t0,
                                         double t1) {
    CcdResult res{};
    res.ccd_exact = true;
    res.iterations = 1;

    const double dt = t1 - t0;
    const Transform3f pose_a0 = EvaluateMotionSegmentPose(seg_a, t0) * proxy_a.local_transform;
    const Transform3f pose_b0 = EvaluateMotionSegmentPose(seg_b, t0) * proxy_b.local_transform;
    const Transform3f pose_a1 = EvaluateMotionSegmentPose(seg_a, t1) * proxy_a.local_transform;
    const Transform3f pose_b1 = EvaluateMotionSegmentPose(seg_b, t1) * proxy_b.local_transform;

    // If dt == 0, do discrete check at t0.
    if (dt <= kEpsD) {
        ContactResult c = TestObbVsObb(pose_a0, proxy_a.half_extents, pose_b0, proxy_b.half_extents);
        res.contact = c;
        if (c.colliding) {
            res.status = CcdStatus::kInitialOverlap;
            res.toi_s = t0;
            res.exit_time_s = t0;
            res.has_exit_time = true;
        } else {
            res.status = CcdStatus::kSeparated;
        }
        return res;
    }

    // Constant world-space velocities over [t0, t1] in double precision.
    Vec3d c_a0{pose_a0.translation.x, pose_a0.translation.y, pose_a0.translation.z};
    Vec3d c_b0{pose_b0.translation.x, pose_b0.translation.y, pose_b0.translation.z};
    Vec3d c_a1{pose_a1.translation.x, pose_a1.translation.y, pose_a1.translation.z};
    Vec3d c_b1{pose_b1.translation.x, pose_b1.translation.y, pose_b1.translation.z};

    Vec3d v_a = (c_a1 - c_a0) * (1.0 / dt);
    Vec3d v_b = (c_b1 - c_b0) * (1.0 / dt);
    Vec3d d0 = c_b0 - c_a0;
    Vec3d v_rel = v_b - v_a;

    // Build 15 SAT axes in double precision.
    auto to_d = [](const Vec3f& v) -> Vec3d { return {v.x, v.y, v.z}; };
    auto cross_d = [](const Vec3d& u, const Vec3d& v) -> Vec3d {
        return {u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x};
    };

    std::array<Vec3d, 3> ua = {
        to_d(pose_a0.TransformDirection({1, 0, 0})),
        to_d(pose_a0.TransformDirection({0, 1, 0})),
        to_d(pose_a0.TransformDirection({0, 0, 1})),
    };
    std::array<Vec3d, 3> ub = {
        to_d(pose_b0.TransformDirection({1, 0, 0})),
        to_d(pose_b0.TransformDirection({0, 1, 0})),
        to_d(pose_b0.TransformDirection({0, 0, 1})),
    };
    double ea[3] = {proxy_a.half_extents.x, proxy_a.half_extents.y, proxy_a.half_extents.z};
    double eb[3] = {proxy_b.half_extents.x, proxy_b.half_extents.y, proxy_b.half_extents.z};

    std::array<Vec3d, 15> axes{};
    for (int i = 0; i < 3; ++i) axes[i] = ua[i];
    for (int i = 0; i < 3; ++i) axes[3 + i] = ub[i];
    int idx = 6;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            axes[idx++] = cross_d(ua[i], ub[j]);
        }
    }

    double tau_enter = -std::numeric_limits<double>::infinity();
    double tau_exit = std::numeric_limits<double>::infinity();
    Vec3d enter_axis{1.0, 0.0, 0.0};
    bool has_enter_axis = false;

    for (int k = 0; k < 15; ++k) {
        double len = axes[k].Length();
        if (len < 1e-10) continue;
        Vec3d L = axes[k] * (1.0 / len);

        double ra = std::abs(L.Dot(ua[0])) * ea[0] +
                    std::abs(L.Dot(ua[1])) * ea[1] +
                    std::abs(L.Dot(ua[2])) * ea[2];
        double rb = std::abs(L.Dot(ub[0])) * eb[0] +
                    std::abs(L.Dot(ub[1])) * eb[1] +
                    std::abs(L.Dot(ub[2])) * eb[2];
        double R = ra + rb;

        double s0 = d0.Dot(L);
        double w = v_rel.Dot(L);

        if (std::abs(w) < 1e-12) {
            if (std::abs(s0) > R + 1e-12) {
                res.status = CcdStatus::kSeparated;
                return res;
            }
            // Overlaps for all tau on this axis.
            continue;
        }

        double t_low = (-R - s0) / w;
        double t_high = (R - s0) / w;
        if (t_low > t_high) std::swap(t_low, t_high);

        if (t_low > tau_enter) {
            tau_enter = t_low;
            enter_axis = L;
            has_enter_axis = true;
        }
        if (t_high < tau_exit) {
            tau_exit = t_high;
        }
        if (tau_enter > tau_exit + 1e-12) {
            res.status = CcdStatus::kSeparated;
            return res;
        }
    }

    // Check overlap with [0, dt].
    if (tau_exit < -1e-12 || tau_enter > dt + 1e-12) {
        res.status = CcdStatus::kSeparated;
        return res;
    }

    // Check initial overlap at t0.
    ContactResult c0 = TestObbVsObb(pose_a0, proxy_a.half_extents, pose_b0, proxy_b.half_extents);
    if (tau_exit <= 1e-9 && c0.penetration_depth <= 1e-4f) {
        // Grazing / touching boundary at t0 and immediately moving apart -> separated.
        res.status = CcdStatus::kSeparated;
        return res;
    }
    if (tau_enter <= 1e-12 && c0.colliding) {
        res.status = CcdStatus::kInitialOverlap;
        res.toi_s = t0;
        if (std::isfinite(tau_exit)) {
            res.exit_time_s = t0 + std::clamp(tau_exit, 0.0, dt);
            res.has_exit_time = true;
        }
        res.contact = c0;
        return res;
    }

    // Pure swept hit in [0, dt].
    double clamped_enter = std::clamp(tau_enter, 0.0, dt);
    res.status = CcdStatus::kHit;
    res.toi_s = t0 + clamped_enter;
    if (std::isfinite(tau_exit)) {
        res.exit_time_s = t0 + std::clamp(tau_exit, clamped_enter, dt);
        res.has_exit_time = true;
    }

    // Compute exact contact point and A -> B normal at TOI.
    Transform3f pose_a_toi = EvaluateMotionSegmentPose(seg_a, res.toi_s) * proxy_a.local_transform;
    Transform3f pose_b_toi = EvaluateMotionSegmentPose(seg_b, res.toi_s) * proxy_b.local_transform;
    Vec3d d_toi = d0 + v_rel * clamped_enter;

    Vec3f normal{1.0f, 0.0f, 0.0f};
    if (has_enter_axis) {
        if (enter_axis.Dot(d_toi) < 0.0) {
            enter_axis = enter_axis * -1.0;
        }
        normal = {static_cast<float>(enter_axis.x),
                  static_cast<float>(enter_axis.y),
                  static_cast<float>(enter_axis.z)};
        normal = normal.Normalized();
    } else {
        Vec3f df = pose_b_toi.translation - pose_a_toi.translation;
        normal = df.LengthSq() > 1e-12f ? df.Normalized() : Vec3f{1.0f, 0.0f, 0.0f};
    }

    Vec3f pt_a = ObbSupportFaceCentroid(pose_a_toi, proxy_a.half_extents, normal);
    Vec3f pt_b = ObbSupportFaceCentroid(pose_b_toi, proxy_b.half_extents, -normal);
    // Project onto overlap plane using the narrower box's support centroid clamped to the other box.
    Vec3f pt_a_in_b = ClampToAabb(pose_b_toi.Inverse().TransformPoint(pt_a), proxy_b.half_extents);
    Vec3f pt_b_in_a = ClampToAabb(pose_a_toi.Inverse().TransformPoint(pt_b), proxy_a.half_extents);
    Vec3f ca = pose_a_toi.TransformPoint(pt_b_in_a);
    Vec3f cb = pose_b_toi.TransformPoint(pt_a_in_b);

    res.contact.colliding = true;
    res.contact.penetration_depth = 0.0f;
    res.contact.separation_distance = 0.0f;
    res.contact.normal_a_to_b = normal;
    res.contact.closest_point_a = ca;
    res.contact.closest_point_b = cb;
    res.contact.contact_point = (ca + cb) * 0.5f;
    return res;
}

// Exact upper bound on the projected velocity v(t) . dir over t in [t_cur, t_end]
// for a MotionSegment (analytic quadratic extremum for cubic Hermite, linear + accel bound otherwise).
double MaxProjectedSegmentSpeed(const MotionSegment& seg,
                                double t_cur,
                                double t_end,
                                const Vec3f& dir) {
    const double dt_rem = std::max(0.0, t_end - t_cur);
    if (seg.has_analytic_eval) {
        const double t0 = seg.t_start.ToSecondsDouble();
        const double t1 = seg.t_end.ToSecondsDouble();
        const double h = t1 - t0;
        if (h <= kEpsD) {
            return static_cast<double>(EvaluateMotionSegmentVelocity(seg, t_cur).Dot(dir));
        }
        double u0 = std::clamp((t_cur - t0) / h, 0.0, 1.0);
        double u1 = std::clamp((t_end - t0) / h, 0.0, 1.0);
        if (u1 < u0) std::swap(u0, u1);

        const Vec3d p0{seg.pose_start.translation.x, seg.pose_start.translation.y, seg.pose_start.translation.z};
        const Vec3d p1{seg.pose_end.translation.x, seg.pose_end.translation.y, seg.pose_end.translation.z};
        const Vec3d v0{seg.vel_start.x, seg.vel_start.y, seg.vel_start.z};
        const Vec3d v1{seg.vel_end.x, seg.vel_end.y, seg.vel_end.z};
        const Vec3d d{dir.x, dir.y, dir.z};

        // Cubic Hermite derivative:
        //   v(u) = (-6u^2 + 6u) * (p1 - p0)/h + (3u^2 - 4u + 1)*v0 + (3u^2 - 2u)*v1
        //        = A*u^2 + B*u + C
        const Vec3d v_chord = (p1 - p0) * (1.0 / h);
        const Vec3d A = v_chord * (-6.0) + v0 * 3.0 + v1 * 3.0;
        const Vec3d B = v_chord * 6.0 - v0 * 4.0 - v1 * 2.0;
        const Vec3d C = v0;

        const double a = A.Dot(d);
        const double b = B.Dot(d);
        const double c = C.Dot(d);
        auto eval_quad = [&](double u) -> double { return (a * u + b) * u + c; };

        double max_proj = std::max(eval_quad(u0), eval_quad(u1));
        if (std::abs(a) > 1e-12) {
            const double u_star = -b / (2.0 * a);
            if (u_star > u0 && u_star < u1) {
                max_proj = std::max(max_proj, eval_quad(u_star));
            }
        }
        return max_proj;
    }

    const Vec3f v_cur = EvaluateMotionSegmentVelocity(seg, t_cur);
    return static_cast<double>(v_cur.Dot(dir)) +
           static_cast<double>(seg.accel.Length()) * dt_rem;
}

// Compute conservative closing velocity upper bound along unit separating axis n (A -> B).
double ComputeConservativeClosingSpeed(const CollisionProxy& proxy_a,
                                       const MotionSegment& seg_a,
                                       const CollisionProxy& proxy_b,
                                       const MotionSegment& seg_b,
                                       double t_cur,
                                       double t_end,
                                       const Vec3f& sep_normal_a_to_b) {
    const double v_max_a = MaxProjectedSegmentSpeed(seg_a, t_cur, t_end, sep_normal_a_to_b);
    const double v_max_b = MaxProjectedSegmentSpeed(seg_b, t_cur, t_end, -sep_normal_a_to_b);

    // Angular velocity upper bound * max entity bounding radius.
    const double wa = static_cast<double>(EvaluateMotionSegmentAngularVelocity(seg_a).Length());
    const double wb = static_cast<double>(EvaluateMotionSegmentAngularVelocity(seg_b).Length());
    const double ra = static_cast<double>(proxy_a.MaxEntityBoundingRadius());
    const double rb = static_cast<double>(proxy_b.MaxEntityBoundingRadius());

    return v_max_a + v_max_b + wa * ra + wb * rb;
}

CcdResult RunConservativeAdvancement(const CollisionProxy& proxy_a,
                                     const MotionSegment& seg_a,
                                     const CollisionProxy& proxy_b,
                                     const MotionSegment& seg_b,
                                     double t_start,
                                     double t_end,
                                     const CcdConfig& config,
                                     uint32_t depth,
                                     uint32_t& total_iters) {
    CcdResult res{};
    double t = t_start;

    for (uint32_t iter = 0; iter < config.max_iterations; ++iter) {
        ++total_iters;
        Transform3f pa = EvaluateMotionSegmentPose(seg_a, t);
        Transform3f pb = EvaluateMotionSegmentPose(seg_b, t);
        ContactResult c = TestDiscreteContact(proxy_a, pa, proxy_b, pb);

        if (c.colliding || c.separation_distance <= config.distance_tolerance_m) {
            if (!c.colliding) {
                // Convert near-touching separation into contact at TOI.
                c.colliding = true;
                c.penetration_depth = 0.0f;
                c.contact_point = (c.closest_point_a + c.closest_point_b) * 0.5f;
                Vec3f diff = c.closest_point_b - c.closest_point_a;
                if (diff.LengthSq() > 1e-12f) {
                    c.normal_a_to_b = diff.Normalized();
                }
            }
            res.status = (t == t_start && depth == 0 && iter == 0 && c.penetration_depth > config.distance_tolerance_m)
                             ? CcdStatus::kInitialOverlap
                             : CcdStatus::kHit;
            res.toi_s = t;
            res.ccd_exact = true;
            res.iterations = total_iters;
            res.contact = c;
            return res;
        }

        if (t >= t_end - config.time_tolerance_s * 0.25) {
            res.status = CcdStatus::kSeparated;
            res.iterations = total_iters;
            res.contact = c;
            return res;
        }

        Vec3f sep_n = c.normal_a_to_b;
        if (sep_n.LengthSq() < 1e-10f) {
            Vec3f diff = c.closest_point_b - c.closest_point_a;
            sep_n = diff.LengthSq() > 1e-12f ? diff.Normalized() : Vec3f{1.0f, 0.0f, 0.0f};
        }

        double v_close = ComputeConservativeClosingSpeed(proxy_a, seg_a, proxy_b, seg_b,
                                                         t, t_end, sep_n);
        if (v_close <= 1e-9) {
            // Cannot close remaining gap along separating plane before t_end.
            res.status = CcdStatus::kSeparated;
            res.iterations = total_iters;
            res.contact = c;
            return res;
        }

        double dt_step = static_cast<double>(c.separation_distance) / v_close;
        if (t + dt_step > t_end) {
            // Final verification at t_end.
            Transform3f pa_end = EvaluateMotionSegmentPose(seg_a, t_end);
            Transform3f pb_end = EvaluateMotionSegmentPose(seg_b, t_end);
            ContactResult c_end = TestDiscreteContact(proxy_a, pa_end, proxy_b, pb_end);
            ++total_iters;
            if (c_end.colliding || c_end.separation_distance <= config.distance_tolerance_m) {
                if (!c_end.colliding) {
                    c_end.colliding = true;
                    c_end.contact_point = (c_end.closest_point_a + c_end.closest_point_b) * 0.5f;
                }
                res.status = CcdStatus::kHit;
                res.toi_s = t_end;
                res.ccd_exact = true;
                res.iterations = total_iters;
                res.contact = c_end;
                return res;
            }
            res.status = CcdStatus::kSeparated;
            res.iterations = total_iters;
            res.contact = c_end;
            return res;
        }

        if (dt_step < config.time_tolerance_s * 0.1) {
            // Slow convergence -> break to local subdivision fallback.
            break;
        }
        t += dt_step;
    }

    // Local subdivision fallback on remaining [t, t_end].
    if (depth < config.max_subdivision_depth && (t_end - t) > config.time_tolerance_s) {
        double t_mid = 0.5 * (t + t_end);
        CcdResult first_half = RunConservativeAdvancement(
            proxy_a, seg_a, proxy_b, seg_b, t, t_mid, config, depth + 1, total_iters);
        if (first_half.status == CcdStatus::kHit ||
            first_half.status == CcdStatus::kInitialOverlap ||
            first_half.status == CcdStatus::kNonConvergent) {
            return first_half;
        }
        return RunConservativeAdvancement(
            proxy_a, seg_a, proxy_b, seg_b, t_mid, t_end, config, depth + 1, total_iters);
    }

    // Explicit failure reporting if non-convergent after subdivision fallback.
    res.status = CcdStatus::kNonConvergent;
    res.toi_s = t;
    res.ccd_exact = false;
    res.iterations = total_iters;
    res.error = "Conservative Advancement did not converge within iteration and subdivision limits";
    return res;
}

}  // namespace

// ------------------------- Time Alignment & Evaluation -------------------------

std::optional<TimeInterval> IntersectMotionIntervals(const MotionSegment& a,
                                                     const MotionSegment& b) {
    RationalTime t0 = a.t_start > b.t_start ? a.t_start : b.t_start;
    RationalTime t1 = a.t_end < b.t_end ? a.t_end : b.t_end;
    if (t0 > t1) {
        return std::nullopt;
    }
    return TimeInterval{t0, t1};
}

void CanonicalizeAndSortPairs(std::vector<CandidatePair>& pairs) {
    for (auto& p : pairs) {
        if (p.b < p.a) {
            std::swap(p.a, p.b);
        }
    }
    std::sort(pairs.begin(), pairs.end());
    pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
}

Transform3f EvaluateMotionSegmentPose(const MotionSegment& seg, double t_s) {
    if (seg.is_breakpoint) {
        return seg.pose_end;
    }
    const double t0 = seg.t_start.ToSecondsDouble();
    const double t1 = seg.t_end.ToSecondsDouble();
    const double h = t1 - t0;
    if (h <= kEpsD) {
        return seg.pose_end;
    }
    const double u_d = std::clamp((t_s - t0) / h, 0.0, 1.0);
    const float u = static_cast<float>(u_d);

    Vec3f pos;
    if (seg.has_analytic_eval) {
        pos = HermitePosition(seg.pose_start.translation, seg.vel_start,
                              seg.pose_end.translation, seg.vel_end,
                              static_cast<float>(h), u);
    } else if (seg.accel.LengthSq() > 1e-10f) {
        float hf = static_cast<float>(h);
        pos = seg.pose_start.translation * (1.0f - u) +
              seg.pose_end.translation * u -
              seg.accel * (0.5f * hf * hf * u * (1.0f - u));
    } else {
        // Compute in double for sub-millimeter precision on large coordinates.
        pos = {
            static_cast<float>(static_cast<double>(seg.pose_start.translation.x) +
                               (static_cast<double>(seg.pose_end.translation.x) -
                                static_cast<double>(seg.pose_start.translation.x)) * u_d),
            static_cast<float>(static_cast<double>(seg.pose_start.translation.y) +
                               (static_cast<double>(seg.pose_end.translation.y) -
                                static_cast<double>(seg.pose_start.translation.y)) * u_d),
            static_cast<float>(static_cast<double>(seg.pose_start.translation.z) +
                               (static_cast<double>(seg.pose_end.translation.z) -
                                static_cast<double>(seg.pose_start.translation.z)) * u_d),
        };
    }

    Quatf rot = Quatf::Slerp(seg.pose_start.rotation, seg.pose_end.rotation, u);
    return {pos, rot};
}

Vec3f EvaluateMotionSegmentVelocity(const MotionSegment& seg, double t_s) {
    const double t0 = seg.t_start.ToSecondsDouble();
    const double t1 = seg.t_end.ToSecondsDouble();
    const double h = t1 - t0;
    if (h <= kEpsD) {
        return seg.vel_end.LengthSq() > 0.0f ? seg.vel_end : seg.vel_start;
    }
    const float u = static_cast<float>(std::clamp((t_s - t0) / h, 0.0, 1.0));
    const float hf = static_cast<float>(h);
    if (seg.has_analytic_eval) {
        return HermiteVelocity(seg.pose_start.translation, seg.vel_start,
                               seg.pose_end.translation, seg.vel_end, hf, u);
    }
    Vec3f chord_vel = (seg.pose_end.translation - seg.pose_start.translation) / hf;
    if (seg.accel.LengthSq() > 1e-10f) {
        return chord_vel + seg.accel * ((u - 0.5f) * hf);
    }
    // If segment displacement matches linear velocity, chord_vel is exact;
    // if displacement is zero but vel_start is non-zero (instantaneous probe), fall back to vel_start.
    if (chord_vel.LengthSq() < 1e-12f && seg.vel_start.LengthSq() > 1e-12f) {
        return seg.vel_start;
    }
    return chord_vel;
}

Vec3f EvaluateMotionSegmentAngularVelocity(const MotionSegment& seg) {
    const float dt = (seg.t_end - seg.t_start).ToSecondsFloat();
    if (dt <= 1e-9f) {
        return seg.angular_vel;
    }
    Quatf q0 = seg.pose_start.rotation.Normalized();
    Quatf q1 = seg.pose_end.rotation.Normalized();
    Quatf dq = q1 * q0.Conjugate();
    if (dq.w < 0.0f) {
        dq = {-dq.x, -dq.y, -dq.z, -dq.w};
    }
    Vec3f vec{dq.x, dq.y, dq.z};
    float sin_half = vec.Length();
    Vec3f implied_omega{};
    if (sin_half > 1e-7f) {
        float angle = 2.0f * std::atan2(sin_half, dq.w);
        implied_omega = (vec / sin_half) * (angle / dt);
    }
    return seg.angular_vel.LengthSq() >= implied_omega.LengthSq() ? seg.angular_vel : implied_omega;
}

MotionSegment MakeStaticSegment(EntityId entity,
                                const Transform3f& world_pose,
                                RationalTime t_start,
                                RationalTime t_end) {
    MotionSegment seg{};
    seg.entity = entity;
    seg.t_start = t_start;
    seg.t_end = t_end;
    seg.pose_start = world_pose;
    seg.pose_end = world_pose;
    seg.vel_start = {};
    seg.vel_end = {};
    seg.accel = {};
    seg.angular_vel = {};
    seg.has_analytic_eval = false;
    seg.is_breakpoint = false;
    return seg;
}

// ------------------------- Narrowphase Primitives -------------------------

ContactResult TestObbVsObb(const Transform3f& world_a, const Vec3f& half_a,
                           const Transform3f& world_b, const Vec3f& half_b) {
    ContactResult res{};

    const std::array<Vec3f, 3> ua = {
        world_a.TransformDirection({1.0f, 0.0f, 0.0f}),
        world_a.TransformDirection({0.0f, 1.0f, 0.0f}),
        world_a.TransformDirection({0.0f, 0.0f, 1.0f}),
    };
    const std::array<Vec3f, 3> ub = {
        world_b.TransformDirection({1.0f, 0.0f, 0.0f}),
        world_b.TransformDirection({0.0f, 1.0f, 0.0f}),
        world_b.TransformDirection({0.0f, 0.0f, 1.0f}),
    };
    const float ea[3] = {half_a.x, half_a.y, half_a.z};
    const float eb[3] = {half_b.x, half_b.y, half_b.z};
    const Vec3f d = world_b.translation - world_a.translation;

    std::array<Vec3f, 15> axes{};
    for (int i = 0; i < 3; ++i) axes[i] = ua[i];
    for (int i = 0; i < 3; ++i) axes[3 + i] = ub[i];
    int idx = 6;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            axes[idx++] = ua[i].Cross(ub[j]);
        }
    }

    float min_pen = std::numeric_limits<float>::max();
    float max_gap = -std::numeric_limits<float>::max();
    int best_axis = -1;
    Vec3f best_normal{1.0f, 0.0f, 0.0f};
    Vec3f best_sep_normal{1.0f, 0.0f, 0.0f};

    for (int k = 0; k < 15; ++k) {
        float len_sq = axes[k].LengthSq();
        if (len_sq < 1e-10f) continue;
        Vec3f L = axes[k] / std::sqrt(len_sq);

        float ra = std::abs(L.Dot(ua[0])) * ea[0] +
                   std::abs(L.Dot(ua[1])) * ea[1] +
                   std::abs(L.Dot(ua[2])) * ea[2];
        float rb = std::abs(L.Dot(ub[0])) * eb[0] +
                   std::abs(L.Dot(ub[1])) * eb[1] +
                   std::abs(L.Dot(ub[2])) * eb[2];

        float dist = std::abs(d.Dot(L));
        float overlap = (ra + rb) - dist;

        if (overlap < 0.0f) {
            float gap = -overlap;
            if (gap > max_gap) {
                max_gap = gap;
                best_sep_normal = d.Dot(L) >= 0.0f ? L : -L;
            }
        } else {
            // Slight preference for face axes (k < 6) over edge-edge axes (k >= 6) on ties.
            float bias = (k >= 6) ? 1e-4f : 0.0f;
            if (overlap + bias < min_pen) {
                min_pen = overlap;
                best_axis = k;
                best_normal = d.Dot(L) >= 0.0f ? L : -L;
            }
        }
    }

    if (max_gap > 0.0f) {
        res.colliding = false;
        res.penetration_depth = 0.0f;
        // Compute exact Euclidean distance & closest points via GJK.
        ConvexSupportShape sa{ConvexSupportShape::Kind::kObb, world_a, half_a, 0.0f, 0.0f, {}};
        ConvexSupportShape sb{ConvexSupportShape::Kind::kObb, world_b, half_b, 0.0f, 0.0f, {}};
        GjkDistanceResult gjk = ComputeGjkDistance(sa, sb);
        if (gjk.separated && gjk.distance >= max_gap - 1e-4f) {
            res.separation_distance = std::max(max_gap, gjk.distance);
            res.closest_point_a = gjk.closest_a;
            res.closest_point_b = gjk.closest_b;
            Vec3f diff = gjk.closest_b - gjk.closest_a;
            res.normal_a_to_b = diff.LengthSq() > 1e-12f ? diff.Normalized() : best_sep_normal;
        } else {
            res.separation_distance = max_gap;
            res.normal_a_to_b = best_sep_normal;
            res.closest_point_a = ObbSupportFaceCentroid(world_a, half_a, best_sep_normal);
            res.closest_point_b = ObbSupportFaceCentroid(world_b, half_b, -best_sep_normal);
        }
        return res;
    }

    res.colliding = true;
    res.penetration_depth = std::max(0.0f, min_pen);
    res.separation_distance = 0.0f;
    res.normal_a_to_b = best_normal;

    if (best_axis < 3) {
        // Face of A: take support face centroid of B along -normal and clamp onto A.
        Vec3f sup_b = ObbSupportFaceCentroid(world_b, half_b, -best_normal);
        Vec3f local_in_a = ClampToAabb(world_a.Inverse().TransformPoint(sup_b), half_a);
        Vec3f pt_a = world_a.TransformPoint(local_in_a);
        res.closest_point_a = pt_a;
        res.closest_point_b = sup_b;
        res.contact_point = (pt_a + sup_b) * 0.5f;
    } else if (best_axis < 6) {
        // Face of B: take support face centroid of A along +normal and clamp onto B.
        Vec3f sup_a = ObbSupportFaceCentroid(world_a, half_a, best_normal);
        Vec3f local_in_b = ClampToAabb(world_b.Inverse().TransformPoint(sup_a), half_b);
        Vec3f pt_b = world_b.TransformPoint(local_in_b);
        res.closest_point_a = sup_a;
        res.closest_point_b = pt_b;
        res.contact_point = (sup_a + pt_b) * 0.5f;
    } else {
        // Edge-edge contact: closest points between supporting edges of A and B.
        int edge_a = (best_axis - 6) / 3;
        int edge_b = (best_axis - 6) % 3;
        Vec3f a0, a1, b0, b1;
        ObbSupportEdge(world_a, half_a, best_normal, edge_a, a0, a1);
        ObbSupportEdge(world_b, half_b, -best_normal, edge_b, b0, b1);
        Vec3f pa, pb;
        ClosestPointsSegmentSegment(a0, a1, b0, b1, pa, pb);
        res.closest_point_a = pa;
        res.closest_point_b = pb;
        res.contact_point = (pa + pb) * 0.5f;
    }

    return res;
}

ContactResult TestSphereVsObb(const Vec3f& sphere_center, float radius,
                              const Transform3f& obb_world, const Vec3f& obb_half) {
    ContactResult res{};
    Vec3f local_c = obb_world.Inverse().TransformPoint(sphere_center);
    Vec3f clamped = ClampToAabb(local_c, obb_half);
    Vec3f delta_local = clamped - local_c;
    float dist_sq = delta_local.LengthSq();

    if (dist_sq > 1e-12f) {
        float dist = std::sqrt(dist_sq);
        Vec3f normal_local = delta_local / dist;  // Sphere -> OBB
        Vec3f normal_world = obb_world.TransformDirection(normal_local).Normalized();
        Vec3f pt_obb = obb_world.TransformPoint(clamped);
        Vec3f pt_sph = sphere_center + normal_world * radius;

        res.normal_a_to_b = normal_world;
        res.closest_point_a = pt_sph;
        res.closest_point_b = pt_obb;

        if (dist <= radius) {
            res.colliding = true;
            res.penetration_depth = radius - dist;
            res.separation_distance = 0.0f;
            res.contact_point = pt_obb;
        } else {
            res.colliding = false;
            res.penetration_depth = 0.0f;
            res.separation_distance = dist - radius;
        }
        return res;
    }

    // Sphere center lies inside OBB: find shallowest face push-out.
    float dx = obb_half.x - std::abs(local_c.x);
    float dy = obb_half.y - std::abs(local_c.y);
    float dz = obb_half.z - std::abs(local_c.z);

    Vec3f push_local{};
    Vec3f face_pt_local = local_c;
    float min_face = dx;
    if (dx <= dy && dx <= dz) {
        float sign = local_c.x >= 0.0f ? -1.0f : 1.0f;  // Sphere -> OBB interior/closest face
        push_local = {sign, 0.0f, 0.0f};
        face_pt_local.x = local_c.x >= 0.0f ? obb_half.x : -obb_half.x;
        min_face = dx;
    } else if (dy <= dz) {
        float sign = local_c.y >= 0.0f ? -1.0f : 1.0f;
        push_local = {0.0f, sign, 0.0f};
        face_pt_local.y = local_c.y >= 0.0f ? obb_half.y : -obb_half.y;
        min_face = dy;
    } else {
        float sign = local_c.z >= 0.0f ? -1.0f : 1.0f;
        push_local = {0.0f, 0.0f, sign};
        face_pt_local.z = local_c.z >= 0.0f ? obb_half.z : -obb_half.z;
        min_face = dz;
    }

    res.colliding = true;
    res.penetration_depth = min_face + radius;
    res.separation_distance = 0.0f;
    res.normal_a_to_b = obb_world.TransformDirection(push_local).Normalized();
    res.contact_point = obb_world.TransformPoint(face_pt_local);
    res.closest_point_a = sphere_center + res.normal_a_to_b * radius;
    res.closest_point_b = res.contact_point;
    return res;
}

ContactResult TestCapsuleVsCapsule(const Transform3f& world_a, float radius_a, float half_height_a,
                                   const Transform3f& world_b, float radius_b, float half_height_b) {
    ContactResult res{};
    Vec3f axis_a = world_a.TransformDirection({0.0f, 0.0f, 1.0f}) * half_height_a;
    Vec3f axis_b = world_b.TransformDirection({0.0f, 0.0f, 1.0f}) * half_height_b;
    Vec3f a0 = world_a.translation - axis_a;
    Vec3f a1 = world_a.translation + axis_a;
    Vec3f b0 = world_b.translation - axis_b;
    Vec3f b1 = world_b.translation + axis_b;

    Vec3f pa, pb;
    ClosestPointsSegmentSegment(a0, a1, b0, b1, pa, pb);

    Vec3f diff = pb - pa;
    float dist = diff.Length();
    float r_sum = radius_a + radius_b;

    Vec3f normal = dist > 1e-6f ? (diff / dist) : Vec3f{1.0f, 0.0f, 0.0f};
    res.normal_a_to_b = normal;
    res.closest_point_a = pa + normal * radius_a;
    res.closest_point_b = pb - normal * radius_b;

    if (dist <= r_sum) {
        res.colliding = true;
        res.penetration_depth = r_sum - dist;
        res.separation_distance = 0.0f;
        res.contact_point = (res.closest_point_a + res.closest_point_b) * 0.5f;
    } else {
        res.colliding = false;
        res.penetration_depth = 0.0f;
        res.separation_distance = dist - r_sum;
    }
    return res;
}

ContactResult TestCapsuleVsObb(const Transform3f& cap_world, float radius, float half_height,
                               const Transform3f& obb_world, const Vec3f& obb_half) {
    ContactResult res{};
    Transform3f inv_obb = obb_world.Inverse();
    Vec3f axis_world = cap_world.TransformDirection({0.0f, 0.0f, 1.0f}) * half_height;
    Vec3f p0_local = inv_obb.TransformPoint(cap_world.translation - axis_world);
    Vec3f p1_local = inv_obb.TransformPoint(cap_world.translation + axis_world);

    Vec3f seg_pt_local, box_pt_local;
    ClosestPointsSegmentAabb(p0_local, p1_local, obb_half, seg_pt_local, box_pt_local);

    Vec3f diff_local = box_pt_local - seg_pt_local;
    float dist_sq = diff_local.LengthSq();

    if (dist_sq > 1e-12f) {
        float dist = std::sqrt(dist_sq);
        Vec3f normal_local = diff_local / dist;  // Capsule -> OBB
        Vec3f normal_world = obb_world.TransformDirection(normal_local).Normalized();
        Vec3f seg_pt_world = obb_world.TransformPoint(seg_pt_local);
        Vec3f box_pt_world = obb_world.TransformPoint(box_pt_local);

        res.normal_a_to_b = normal_world;
        res.closest_point_a = seg_pt_world + normal_world * radius;
        res.closest_point_b = box_pt_world;

        if (dist <= radius) {
            res.colliding = true;
            res.penetration_depth = radius - dist;
            res.separation_distance = 0.0f;
            res.contact_point = box_pt_world;
        } else {
            res.colliding = false;
            res.penetration_depth = 0.0f;
            res.separation_distance = dist - radius;
        }
        return res;
    }

    // Capsule centerline intersects OBB interior: evaluate shallowest push-out at seg_pt_local.
    float dx = obb_half.x - std::abs(seg_pt_local.x);
    float dy = obb_half.y - std::abs(seg_pt_local.y);
    float dz = obb_half.z - std::abs(seg_pt_local.z);
    Vec3f push_local{};
    Vec3f face_local = seg_pt_local;
    float min_d = dx;
    if (dx <= dy && dx <= dz) {
        push_local = {seg_pt_local.x >= 0.0f ? -1.0f : 1.0f, 0.0f, 0.0f};
        face_local.x = seg_pt_local.x >= 0.0f ? obb_half.x : -obb_half.x;
        min_d = dx;
    } else if (dy <= dz) {
        push_local = {0.0f, seg_pt_local.y >= 0.0f ? -1.0f : 1.0f, 0.0f};
        face_local.y = seg_pt_local.y >= 0.0f ? obb_half.y : -obb_half.y;
        min_d = dy;
    } else {
        push_local = {0.0f, 0.0f, seg_pt_local.z >= 0.0f ? -1.0f : 1.0f};
        face_local.z = seg_pt_local.z >= 0.0f ? obb_half.z : -obb_half.z;
        min_d = dz;
    }

    res.colliding = true;
    res.penetration_depth = min_d + radius;
    res.separation_distance = 0.0f;
    res.normal_a_to_b = obb_world.TransformDirection(push_local).Normalized();
    res.contact_point = obb_world.TransformPoint(face_local);
    res.closest_point_a = obb_world.TransformPoint(seg_pt_local) + res.normal_a_to_b * radius;
    res.closest_point_b = res.contact_point;
    return res;
}

ContactResult TestObbVsTriangle(const Transform3f& obb_world, const Vec3f& obb_half,
                                const Triangle3f& world_tri) {
    ContactResult res{};
    Transform3f inv_obb = obb_world.Inverse();
    Vec3f v0 = inv_obb.TransformPoint(world_tri.v0);
    Vec3f v1 = inv_obb.TransformPoint(world_tri.v1);
    Vec3f v2 = inv_obb.TransformPoint(world_tri.v2);
    Vec3f e0 = v1 - v0;
    Vec3f e1 = v2 - v1;
    Vec3f e2 = v0 - v2;

    std::array<Vec3f, 13> axes{};
    axes[0] = {1.0f, 0.0f, 0.0f};
    axes[1] = {0.0f, 1.0f, 0.0f};
    axes[2] = {0.0f, 0.0f, 1.0f};
    axes[3] = e0.Cross(v2 - v0);  // Triangle normal
    const Vec3f box_axes[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    const Vec3f tri_edges[3] = {e0, e1, e2};
    int idx = 4;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            axes[idx++] = box_axes[i].Cross(tri_edges[j]);
        }
    }

    float min_pen = std::numeric_limits<float>::max();
    float max_gap = -std::numeric_limits<float>::max();
    Vec3f best_local_normal{0.0f, 0.0f, 1.0f};
    Vec3f best_sep_normal{0.0f, 0.0f, 1.0f};
    bool best_normal_tied = false;

    for (int k = 0; k < 13; ++k) {
        float l2 = axes[k].LengthSq();
        if (l2 < 1e-10f) continue;
        Vec3f L = axes[k] / std::sqrt(l2);

        float r_box = std::abs(L.x) * obb_half.x +
                      std::abs(L.y) * obb_half.y +
                      std::abs(L.z) * obb_half.z;
        float p0 = v0.Dot(L);
        float p1 = v1.Dot(L);
        float p2 = v2.Dot(L);
        float tri_min = std::min({p0, p1, p2});
        float tri_max = std::max({p0, p1, p2});

        // Box interval is [-r_box, +r_box], triangle interval is [tri_min, tri_max].
        if (tri_min > r_box) {
            float gap = tri_min - r_box;
            if (gap > max_gap) {
                max_gap = gap;
                best_sep_normal = L;  // OBB -> Triangle (+L)
            }
        } else if (tri_max < -r_box) {
            float gap = -r_box - tri_max;
            if (gap > max_gap) {
                max_gap = gap;
                best_sep_normal = -L;  // OBB -> Triangle (-L)
            }
        } else {
            // overlap_pos < overlap_neg <=> tri_mid > c_obb (0), so +L pushes triangle out of OBB (OBB -> Triangle).
            float overlap_pos = r_box - tri_min;   // push along +L
            float overlap_neg = tri_max + r_box;   // push along -L
            float pen = std::min(overlap_pos, overlap_neg);
            Vec3f n_dir = (overlap_pos <= overlap_neg) ? L : -L;
            float bias = (k >= 4) ? 1e-4f : 0.0f;
            if (pen + bias < min_pen) {
                min_pen = pen;
                best_local_normal = n_dir;
                best_normal_tied = (std::abs(overlap_pos - overlap_neg) <= 1e-5f);
            }
        }
    }

    if (max_gap > 0.0f) {
        res.colliding = false;
        res.penetration_depth = 0.0f;
        ConvexSupportShape sa{ConvexSupportShape::Kind::kObb, obb_world, obb_half, 0.0f, 0.0f, {}};
        ConvexSupportShape sb{ConvexSupportShape::Kind::kTriangle, Transform3f::Identity(), {}, 0.0f, 0.0f, world_tri};
        GjkDistanceResult gjk = ComputeGjkDistance(sa, sb);
        if (gjk.separated && gjk.distance >= max_gap - 1e-4f) {
            res.separation_distance = std::max(max_gap, gjk.distance);
            res.closest_point_a = gjk.closest_a;
            res.closest_point_b = gjk.closest_b;
            Vec3f diff = gjk.closest_b - gjk.closest_a;
            res.normal_a_to_b = diff.LengthSq() > 1e-12f
                                    ? diff.Normalized()
                                    : obb_world.TransformDirection(best_sep_normal).Normalized();
        } else {
            res.separation_distance = max_gap;
            res.normal_a_to_b = obb_world.TransformDirection(best_sep_normal).Normalized();
            res.closest_point_a = ObbSupportFaceCentroid(obb_world, obb_half, res.normal_a_to_b);
            res.closest_point_b = ClosestPointOnTriangle(res.closest_point_a, world_tri.v0, world_tri.v1, world_tri.v2);
        }
        return res;
    }

    // Approximate contact point as clamped triangle point closest to box origin.
    Vec3f pt_tri_local = ClosestPointOnTriangle({0.0f, 0.0f, 0.0f}, v0, v1, v2);
    // Break exact SAT overlap ties using (closest_point_on_tri - obb_center) in local frame (OBB -> Triangle),
    // never flipping an unambiguous SAT MTV against a far-away triangle centroid.
    if (best_normal_tied) {
        Vec3f obb_to_tri = pt_tri_local;  // obb_center is {0, 0, 0} in OBB local frame
        if (best_local_normal.Dot(obb_to_tri) < -1e-6f) {
            best_local_normal = -best_local_normal;
        }
    }

    res.colliding = true;
    res.penetration_depth = std::max(0.0f, min_pen);
    res.separation_distance = 0.0f;
    res.normal_a_to_b = obb_world.TransformDirection(best_local_normal).Normalized();

    Vec3f pt_box_local = ClampToAabb(pt_tri_local, obb_half);
    res.closest_point_a = obb_world.TransformPoint(pt_box_local);
    res.closest_point_b = obb_world.TransformPoint(pt_tri_local);
    res.contact_point = (res.closest_point_a + res.closest_point_b) * 0.5f;
    return res;
}

namespace {

ContactResult TestSphereVsSphere(const Vec3f& ca, float ra, const Vec3f& cb, float rb) {
    ContactResult res{};
    Vec3f diff = cb - ca;
    float dist = diff.Length();
    float r_sum = ra + rb;
    Vec3f n = dist > 1e-6f ? (diff / dist) : Vec3f{1.0f, 0.0f, 0.0f};
    res.normal_a_to_b = n;
    res.closest_point_a = ca + n * ra;
    res.closest_point_b = cb - n * rb;
    if (dist <= r_sum) {
        res.colliding = true;
        res.penetration_depth = r_sum - dist;
        res.contact_point = (res.closest_point_a + res.closest_point_b) * 0.5f;
    } else {
        res.colliding = false;
        res.separation_distance = dist - r_sum;
    }
    return res;
}

ContactResult TestSphereVsCapsule(const Vec3f& sphere_c, float sphere_r,
                                  const Transform3f& cap_world, float cap_r, float cap_hh) {
    Transform3f sph_world{sphere_c, Quatf::Identity()};
    return TestCapsuleVsCapsule(sph_world, sphere_r, 0.0f, cap_world, cap_r, cap_hh);
}

ContactResult TestSphereVsTriangle(const Vec3f& sphere_c, float radius, const Triangle3f& tri) {
    ContactResult res{};
    Vec3f closest = ClosestPointOnTriangle(sphere_c, tri.v0, tri.v1, tri.v2);
    Vec3f diff = closest - sphere_c;
    float dist = diff.Length();
    Vec3f n = dist > 1e-6f ? (diff / dist) : -tri.Normal();
    if (n.LengthSq() < 1e-10f) n = {0.0f, 0.0f, -1.0f};
    res.normal_a_to_b = n;
    res.closest_point_a = sphere_c + n * radius;
    res.closest_point_b = closest;
    if (dist <= radius) {
        res.colliding = true;
        res.penetration_depth = radius - dist;
        res.contact_point = closest;
    } else {
        res.colliding = false;
        res.separation_distance = dist - radius;
    }
    return res;
}

ContactResult TestCapsuleVsTriangle(const Transform3f& cap_world, float radius, float half_height,
                                    const Triangle3f& tri) {
    ContactResult res{};
    ConvexSupportShape sa{ConvexSupportShape::Kind::kCapsule, cap_world, {}, 0.0f, half_height, {}};
    ConvexSupportShape sb{ConvexSupportShape::Kind::kTriangle, Transform3f::Identity(), {}, 0.0f, 0.0f, tri};
    GjkDistanceResult gjk = ComputeGjkDistance(sa, sb);

    if (gjk.separated) {
        Vec3f diff = gjk.closest_b - gjk.closest_a;
        float dist = diff.Length();
        Vec3f n = dist > 1e-6f ? (diff / dist) : -tri.Normal();
        res.normal_a_to_b = n;
        res.closest_point_a = gjk.closest_a + n * radius;
        res.closest_point_b = gjk.closest_b;
        if (dist <= radius) {
            res.colliding = true;
            res.penetration_depth = radius - dist;
            res.contact_point = gjk.closest_b;
        } else {
            res.colliding = false;
            res.separation_distance = dist - radius;
        }
        return res;
    }

    // Centerline intersects triangle plane directly.
    Vec3f n = tri.Normal();
    if (n.LengthSq() < 1e-10f) n = {0.0f, 0.0f, 1.0f};
    Vec3f tri_c = (tri.v0 + tri.v1 + tri.v2) * (1.0f / 3.0f);
    if (n.Dot(tri_c - cap_world.translation) < 0.0f) n = -n;
    res.colliding = true;
    res.penetration_depth = radius;
    res.normal_a_to_b = n;
    res.contact_point = ClosestPointOnTriangle(cap_world.translation, tri.v0, tri.v1, tri.v2);
    res.closest_point_a = cap_world.translation + n * radius;
    res.closest_point_b = res.contact_point;
    return res;
}

struct StaticMeshTriBvh {
    struct Node {
        Aabb3f bounds{};
        int32_t left = -1;
        int32_t right = -1;
        uint32_t first_idx = 0;
        uint32_t tri_count = 0;
        bool IsLeaf() const { return tri_count > 0; }
    };

    struct TriEntry {
        uint32_t tri_idx = 0;
        Aabb3f bounds{};
        Vec3f centroid{};
    };

    std::vector<uint32_t> tri_indices;
    std::vector<Node> nodes;

    static int32_t BuildRecursive(std::vector<TriEntry>& entries,
                                  std::vector<Node>& out_nodes,
                                  uint32_t start,
                                  uint32_t count) {
        const int32_t node_idx = static_cast<int32_t>(out_nodes.size());
        out_nodes.push_back({});

        Aabb3f bounds;
        Aabb3f cent_bounds;
        for (uint32_t i = start; i < start + count; ++i) {
            bounds.Expand(entries[i].bounds);
            cent_bounds.Expand(entries[i].centroid);
        }

        if (count <= 4u) {
            out_nodes[node_idx].bounds = bounds;
            out_nodes[node_idx].first_idx = start;
            out_nodes[node_idx].tri_count = count;
            return node_idx;
        }

        Vec3f ext = cent_bounds.max - cent_bounds.min;
        int axis = 0;
        if (ext.y > ext.x && ext.y >= ext.z) axis = 1;
        else if (ext.z > ext.x && ext.z > ext.y) axis = 2;

        const uint32_t mid = start + count / 2u;
        std::nth_element(
            entries.begin() + static_cast<std::ptrdiff_t>(start),
            entries.begin() + static_cast<std::ptrdiff_t>(mid),
            entries.begin() + static_cast<std::ptrdiff_t>(start + count),
            [axis](const TriEntry& a, const TriEntry& b) {
                float ca = axis == 0 ? a.centroid.x : (axis == 1 ? a.centroid.y : a.centroid.z);
                float cb = axis == 0 ? b.centroid.x : (axis == 1 ? b.centroid.y : b.centroid.z);
                if (ca != cb) return ca < cb;
                return a.tri_idx < b.tri_idx;
            });

        int32_t left = BuildRecursive(entries, out_nodes, start, mid - start);
        int32_t right = BuildRecursive(entries, out_nodes, mid, start + count - mid);
        out_nodes[node_idx].bounds = bounds;
        out_nodes[node_idx].left = left;
        out_nodes[node_idx].right = right;
        return node_idx;
    }

    static std::shared_ptr<const StaticMeshTriBvh> Build(const std::vector<Triangle3f>& tris) {
        auto bvh = std::make_shared<StaticMeshTriBvh>();
        if (tris.empty()) return bvh;

        std::vector<TriEntry> entries;
        entries.reserve(tris.size());
        for (uint32_t i = 0; i < tris.size(); ++i) {
            TriEntry e;
            e.tri_idx = i;
            e.bounds = tris[i].ComputeAabb();
            e.centroid = (tris[i].v0 + tris[i].v1 + tris[i].v2) * (1.0f / 3.0f);
            entries.push_back(e);
        }

        bvh->nodes.reserve(tris.size() * 2u);
        BuildRecursive(entries, bvh->nodes, 0u, static_cast<uint32_t>(entries.size()));
        bvh->tri_indices.reserve(entries.size());
        for (const auto& e : entries) {
            bvh->tri_indices.push_back(e.tri_idx);
        }
        return bvh;
    }
};

struct MeshBvhCacheKey {
    ProxyKey proxy_key{};
    uint32_t shape_version = 0;
    size_t triangle_count = 0;
    uint64_t content_hash = 0;

    bool operator<(const MeshBvhCacheKey& o) const {
        if (proxy_key != o.proxy_key) return proxy_key < o.proxy_key;
        if (shape_version != o.shape_version) return shape_version < o.shape_version;
        if (triangle_count != o.triangle_count) return triangle_count < o.triangle_count;
        return content_hash < o.content_hash;
    }
};

uint64_t HashStaticTrianglesSample(const std::vector<Triangle3f>& tris) {
    uint64_t h = 14695981039346656037ULL;
    auto mix_f = [&](float v) {
        if (v == 0.0f) v = 0.0f;
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        h ^= bits;
        h *= 1099511628211ULL;
    };
    const size_t n = tris.size();
    const size_t stride = std::max<size_t>(1u, n / 16u);
    for (size_t i = 0; i < n; i += stride) {
        mix_f(tris[i].v0.x); mix_f(tris[i].v0.y); mix_f(tris[i].v0.z);
        mix_f(tris[i].v1.x); mix_f(tris[i].v1.y); mix_f(tris[i].v1.z);
        mix_f(tris[i].v2.x); mix_f(tris[i].v2.y); mix_f(tris[i].v2.z);
    }
    if (n > 0) {
        const auto& last = tris.back();
        mix_f(last.v0.x); mix_f(last.v0.y); mix_f(last.v0.z);
        mix_f(last.v2.x); mix_f(last.v2.y); mix_f(last.v2.z);
    }
    return h;
}

std::shared_ptr<const StaticMeshTriBvh> GetOrBuildStaticMeshBvh(const CollisionProxy& mesh_proxy) {
    MeshBvhCacheKey key{
        mesh_proxy.Key(),
        mesh_proxy.shape_version,
        mesh_proxy.static_triangles.size(),
        HashStaticTrianglesSample(mesh_proxy.static_triangles),
    };

    static std::mutex cache_mutex;
    static std::map<MeshBvhCacheKey, std::shared_ptr<const StaticMeshTriBvh>> cache;

    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        auto it = cache.find(key);
        if (it != cache.end()) {
            return it->second;
        }
    }

    auto built = StaticMeshTriBvh::Build(mesh_proxy.static_triangles);
    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        if (cache.size() >= 128u) {
            cache.clear();
        }
        cache[key] = built;
    }
    return built;
}

float AabbToAabbMinDistance(const Aabb3f& a, const Aabb3f& b) {
    float dx = std::max({0.0f, a.min.x - b.max.x, b.min.x - a.max.x});
    float dy = std::max({0.0f, a.min.y - b.max.y, b.min.y - a.max.y});
    float dz = std::max({0.0f, a.min.z - b.max.z, b.min.z - a.max.z});
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

Aabb3f ComputeDynamicAabbInMeshLocal(const CollisionProxy& dyn_proxy,
                                     const Transform3f& dyn_world,
                                     const Transform3f& mesh_world) {
    Transform3f local_tf = mesh_world.Inverse() * dyn_world;
    Aabb3f box;
    if (IsObbLike(dyn_proxy.shape_type)) {
        Vec3f ax = local_tf.TransformDirection({1.0f, 0.0f, 0.0f});
        Vec3f ay = local_tf.TransformDirection({0.0f, 1.0f, 0.0f});
        Vec3f az = local_tf.TransformDirection({0.0f, 0.0f, 1.0f});
        Vec3f ext{
            std::abs(ax.x) * dyn_proxy.half_extents.x +
                std::abs(ay.x) * dyn_proxy.half_extents.y +
                std::abs(az.x) * dyn_proxy.half_extents.z,
            std::abs(ax.y) * dyn_proxy.half_extents.x +
                std::abs(ay.y) * dyn_proxy.half_extents.y +
                std::abs(az.y) * dyn_proxy.half_extents.z,
            std::abs(ax.z) * dyn_proxy.half_extents.x +
                std::abs(ay.z) * dyn_proxy.half_extents.y +
                std::abs(az.z) * dyn_proxy.half_extents.z,
        };
        box.min = local_tf.translation - ext;
        box.max = local_tf.translation + ext;
    } else if (dyn_proxy.shape_type == ShapeType::kSphere) {
        float r = std::max(0.0f, dyn_proxy.radius);
        box.min = local_tf.translation - Vec3f{r, r, r};
        box.max = local_tf.translation + Vec3f{r, r, r};
    } else if (dyn_proxy.shape_type == ShapeType::kCapsule) {
        float hh = std::max(0.0f, dyn_proxy.half_height);
        float r = std::max(0.0f, dyn_proxy.radius);
        Vec3f axis = local_tf.TransformDirection({0.0f, 0.0f, 1.0f}) * hh;
        box.Expand(local_tf.translation - axis);
        box.Expand(local_tf.translation + axis);
        box.ExpandMargin(r);
    } else {
        box.Expand(local_tf.translation);
    }
    return box;
}

ContactResult TestShapeVsStaticMesh(const CollisionProxy& dyn_proxy,
                                    const Transform3f& dyn_entity_pose,
                                    const CollisionProxy& mesh_proxy,
                                    const Transform3f& mesh_entity_pose) {
    ContactResult best{};
    best.colliding = false;
    best.separation_distance = std::numeric_limits<float>::max();
    uint32_t best_tri_idx = std::numeric_limits<uint32_t>::max();

    const Transform3f dyn_world = dyn_entity_pose * dyn_proxy.local_transform;
    const Transform3f mesh_world = mesh_entity_pose * mesh_proxy.local_transform;

    if (mesh_proxy.static_triangles.empty()) {
        best.separation_distance = 0.0f;
        return best;
    }

    auto test_single_tri = [&](uint32_t tri_idx) {
        const auto& local_tri = mesh_proxy.static_triangles[tri_idx];
        Triangle3f wt{
            mesh_world.TransformPoint(local_tri.v0),
            mesh_world.TransformPoint(local_tri.v1),
            mesh_world.TransformPoint(local_tri.v2),
        };
        ContactResult c{};
        if (IsObbLike(dyn_proxy.shape_type)) {
            c = TestObbVsTriangle(dyn_world, dyn_proxy.half_extents, wt);
        } else if (dyn_proxy.shape_type == ShapeType::kSphere) {
            c = TestSphereVsTriangle(dyn_world.translation, dyn_proxy.radius, wt);
        } else if (dyn_proxy.shape_type == ShapeType::kCapsule) {
            c = TestCapsuleVsTriangle(dyn_world, dyn_proxy.radius, dyn_proxy.half_height, wt);
        }

        if (c.colliding) {
            if (!best.colliding || c.penetration_depth > best.penetration_depth ||
                (c.penetration_depth == best.penetration_depth && tri_idx < best_tri_idx)) {
                best = c;
                best_tri_idx = tri_idx;
            }
        } else if (!best.colliding) {
            if (c.separation_distance < best.separation_distance ||
                (c.separation_distance == best.separation_distance && tri_idx < best_tri_idx)) {
                best = c;
                best_tri_idx = tri_idx;
            }
        }
    };

    if (mesh_proxy.static_triangles.size() <= 8u) {
        for (uint32_t i = 0; i < mesh_proxy.static_triangles.size(); ++i) {
            test_single_tri(i);
        }
    } else {
        auto bvh = GetOrBuildStaticMeshBvh(mesh_proxy);
        if (!bvh->nodes.empty()) {
            const Aabb3f dyn_local_aabb =
                ComputeDynamicAabbInMeshLocal(dyn_proxy, dyn_world, mesh_world);

            struct StackItem {
                int32_t node_idx = 0;
                float min_dist = 0.0f;
            };
            std::vector<StackItem> stack;
            stack.reserve(64u);
            stack.push_back({0, AabbToAabbMinDistance(bvh->nodes[0].bounds, dyn_local_aabb)});

            while (!stack.empty()) {
                StackItem cur = stack.back();
                stack.pop_back();

                if (best.colliding && cur.min_dist > 1e-5f) continue;
                if (!best.colliding && cur.min_dist > best.separation_distance + 1e-5f) continue;

                const auto& node = bvh->nodes[static_cast<size_t>(cur.node_idx)];
                if (node.IsLeaf()) {
                    for (uint32_t i = 0; i < node.tri_count; ++i) {
                        test_single_tri(bvh->tri_indices[node.first_idx + i]);
                    }
                    continue;
                }

                float dl = node.left >= 0
                               ? AabbToAabbMinDistance(bvh->nodes[static_cast<size_t>(node.left)].bounds,
                                                       dyn_local_aabb)
                               : std::numeric_limits<float>::max();
                float dr = node.right >= 0
                               ? AabbToAabbMinDistance(bvh->nodes[static_cast<size_t>(node.right)].bounds,
                                                       dyn_local_aabb)
                               : std::numeric_limits<float>::max();

                // Push farther child first so the nearer child is popped and tightens bounds first.
                if (dl <= dr) {
                    if (node.right >= 0) stack.push_back({node.right, dr});
                    if (node.left >= 0) stack.push_back({node.left, dl});
                } else {
                    if (node.left >= 0) stack.push_back({node.left, dl});
                    if (node.right >= 0) stack.push_back({node.right, dr});
                }
            }
        }
    }

    if (!best.colliding && best.separation_distance == std::numeric_limits<float>::max()) {
        best.separation_distance = 0.0f;
    }
    return best;
}

}  // namespace

ContactResult TestDiscreteContact(const CollisionProxy& proxy_a,
                                  const Transform3f& entity_pose_a,
                                  const CollisionProxy& proxy_b,
                                  const Transform3f& entity_pose_b) {
    const Transform3f wa = entity_pose_a * proxy_a.local_transform;
    const Transform3f wb = entity_pose_b * proxy_b.local_transform;
    const ShapeType ta = proxy_a.shape_type;
    const ShapeType tb = proxy_b.shape_type;

    if (ta == ShapeType::kStaticMesh && tb == ShapeType::kStaticMesh) {
        return {};
    }
    if (tb == ShapeType::kStaticMesh) {
        return TestShapeVsStaticMesh(proxy_a, entity_pose_a, proxy_b, entity_pose_b);
    }
    if (ta == ShapeType::kStaticMesh) {
        return SwapContactResult(TestShapeVsStaticMesh(proxy_b, entity_pose_b, proxy_a, entity_pose_a));
    }

    if (IsObbLike(ta) && IsObbLike(tb)) {
        return TestObbVsObb(wa, proxy_a.half_extents, wb, proxy_b.half_extents);
    }
    if (ta == ShapeType::kSphere && tb == ShapeType::kSphere) {
        return TestSphereVsSphere(wa.translation, proxy_a.radius, wb.translation, proxy_b.radius);
    }
    if (ta == ShapeType::kSphere && IsObbLike(tb)) {
        return TestSphereVsObb(wa.translation, proxy_a.radius, wb, proxy_b.half_extents);
    }
    if (IsObbLike(ta) && tb == ShapeType::kSphere) {
        return SwapContactResult(TestSphereVsObb(wb.translation, proxy_b.radius, wa, proxy_a.half_extents));
    }
    if (ta == ShapeType::kCapsule && tb == ShapeType::kCapsule) {
        return TestCapsuleVsCapsule(wa, proxy_a.radius, proxy_a.half_height,
                                    wb, proxy_b.radius, proxy_b.half_height);
    }
    if (ta == ShapeType::kCapsule && IsObbLike(tb)) {
        return TestCapsuleVsObb(wa, proxy_a.radius, proxy_a.half_height, wb, proxy_b.half_extents);
    }
    if (IsObbLike(ta) && tb == ShapeType::kCapsule) {
        return SwapContactResult(
            TestCapsuleVsObb(wb, proxy_b.radius, proxy_b.half_height, wa, proxy_a.half_extents));
    }
    if (ta == ShapeType::kSphere && tb == ShapeType::kCapsule) {
        return TestSphereVsCapsule(wa.translation, proxy_a.radius, wb, proxy_b.radius, proxy_b.half_height);
    }
    if (ta == ShapeType::kCapsule && tb == ShapeType::kSphere) {
        return SwapContactResult(
            TestSphereVsCapsule(wb.translation, proxy_b.radius, wa, proxy_a.radius, proxy_a.half_height));
    }

    return {};
}

// ------------------------- CCD TOI Solver -------------------------

CcdResult SolveCcdToi(const CollisionProxy& proxy_a,
                      const MotionSegment& seg_a,
                      const CollisionProxy& proxy_b,
                      const MotionSegment& seg_b,
                      const CcdConfig& config) {
    CcdResult res{};

    // Strict same-timestamp alignment: intersect valid intervals first.
    auto interval = IntersectMotionIntervals(seg_a, seg_b);
    if (!interval.has_value()) {
        res.status = CcdStatus::kInvalidInterval;
        res.ccd_exact = false;
        res.error = "Motion segments have disjoint time intervals; cross-timestamp test forbidden";
        return res;
    }

    const double t0 = interval->t_start.ToSecondsDouble();
    const double t1 = interval->t_end.ToSecondsDouble();

    // Teleport / spawn discontinuity: check ONLY the landing pose at t1, never swept trajectory.
    if (seg_a.is_breakpoint || seg_b.is_breakpoint) {
        Transform3f pa = EvaluateMotionSegmentPose(seg_a, t1);
        Transform3f pb = EvaluateMotionSegmentPose(seg_b, t1);
        ContactResult c = TestDiscreteContact(proxy_a, pa, proxy_b, pb);
        res.iterations = 1;
        res.contact = c;
        if (c.colliding) {
            res.status = CcdStatus::kInitialOverlap;
            res.toi_s = t1;
            res.ccd_exact = true;
        } else {
            res.status = CcdStatus::kSeparated;
        }
        return res;
    }

    // Fast exact analytic path: constant-orientation linearly translating OBBs / TriggerZones.
    if (IsObbLike(proxy_a.shape_type) && IsObbLike(proxy_b.shape_type) &&
        IsConstantOrientationLinear(seg_a) && IsConstantOrientationLinear(seg_b)) {
        return SolveAnalyticTranslatingObbCcd(proxy_a, seg_a, proxy_b, seg_b, t0, t1);
    }

    // General convex / rotating / accelerating shapes: Conservative Advancement + Subdivision.
    uint32_t total_iters = 0;
    return RunConservativeAdvancement(proxy_a, seg_a, proxy_b, seg_b, t0, t1, config, 0, total_iters);
}

std::optional<double> ComputeConservativeToiLowerBound(const CollisionProxy& proxy_a,
                                                       const MotionSegment& seg_a,
                                                       const CollisionProxy& proxy_b,
                                                       const MotionSegment& seg_b) {
    auto interval = IntersectMotionIntervals(seg_a, seg_b);
    if (!interval.has_value()) return std::nullopt;

    const double t0 = interval->t_start.ToSecondsDouble();
    const double t1 = interval->t_end.ToSecondsDouble();

    if (seg_a.is_breakpoint || seg_b.is_breakpoint) {
        Transform3f pa = EvaluateMotionSegmentPose(seg_a, t1);
        Transform3f pb = EvaluateMotionSegmentPose(seg_b, t1);
        ContactResult c = TestDiscreteContact(proxy_a, pa, proxy_b, pb);
        return c.colliding ? std::optional<double>(t1) : std::nullopt;
    }

    Transform3f pa0 = EvaluateMotionSegmentPose(seg_a, t0);
    Transform3f pb0 = EvaluateMotionSegmentPose(seg_b, t0);
    ContactResult c0 = TestDiscreteContact(proxy_a, pa0, proxy_b, pb0);
    if (c0.colliding || c0.separation_distance <= 1e-4f) {
        return t0;
    }

    Vec3f sep_n = c0.normal_a_to_b;
    if (sep_n.LengthSq() < 1e-10f) {
        Vec3f diff = c0.closest_point_b - c0.closest_point_a;
        sep_n = diff.LengthSq() > 1e-12f ? diff.Normalized() : Vec3f{1.0f, 0.0f, 0.0f};
    }

    double v_close = ComputeConservativeClosingSpeed(proxy_a, seg_a, proxy_b, seg_b, t0, t1, sep_n);
    if (v_close <= 1e-9) {
        return std::nullopt;
    }

    double dt_lb = static_cast<double>(c0.separation_distance) / v_close;
    if (t0 + dt_lb > t1) {
        return std::nullopt;
    }
    return t0 + dt_lb;
}

}  // namespace gs
