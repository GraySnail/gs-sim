#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "engine/core/math/math_types.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"
#include "simulation/collision/broadphase.hpp"
#include "simulation/collision/collision_proxy.hpp"

namespace gs {

struct TimeInterval {
    RationalTime t_start{};
    RationalTime t_end{};

    bool IsValid() const { return t_start <= t_end; }
    double DurationSeconds() const { return (t_end - t_start).ToSecondsDouble(); }
};

// Discrete narrowphase contact / separation query result.
// Normal convention is strictly A -> B.
struct ContactResult {
    bool colliding = false;
    float penetration_depth = 0.0f;    // > 0 when overlapping
    float separation_distance = 0.0f;  // >= 0 when separated (0 when colliding)
    Vec3f contact_point{};             // World-space contact point
    Vec3f normal_a_to_b{};             // Unit vector pointing from A to B
    Vec3f closest_point_a{};           // World-space closest point on A
    Vec3f closest_point_b{};           // World-space closest point on B
};

enum class CcdStatus : uint8_t {
    kSeparated = 0,
    kHit = 1,
    kInitialOverlap = 2,
    kNonConvergent = 3,
    kInvalidInterval = 4,
};

struct CcdConfig {
    double time_tolerance_s = 1e-6;
    float distance_tolerance_m = 1e-4f;
    uint32_t max_iterations = 64;
    uint32_t max_subdivision_depth = 6;
};

struct CcdResult {
    CcdStatus status = CcdStatus::kSeparated;
    double toi_s = 0.0;          // Absolute simulation time (seconds) of first contact
    double exit_time_s = 0.0;    // Absolute simulation time (seconds) of exit (if analytic)
    bool has_exit_time = false;
    bool ccd_exact = true;
    uint32_t iterations = 0;
    ContactResult contact{};     // Contact geometry at toi_s (normal A -> B)
    std::string error;

    bool HasContact() const {
        return status == CcdStatus::kHit || status == CcdStatus::kInitialOverlap;
    }
};

// Strict same-timestamp alignment: intersect valid intervals of two motion segments.
// Returns std::nullopt if intervals do not share any common valid timestamp.
std::optional<TimeInterval> IntersectMotionIntervals(const MotionSegment& a,
                                                     const MotionSegment& b);

// Canonicalize (a < b), deduplicate, and deterministically sort candidate pairs by
// (entity.id, entity.generation, part_id).
void CanonicalizeAndSortPairs(std::vector<CandidatePair>& pairs);

// Evaluate entity world pose and linear/angular velocity at an exact timestamp t_s
// within [seg.t_start, seg.t_end].
Transform3f EvaluateMotionSegmentPose(const MotionSegment& seg, double t_s);
Vec3f EvaluateMotionSegmentVelocity(const MotionSegment& seg, double t_s);
Vec3f EvaluateMotionSegmentAngularVelocity(const MotionSegment& seg);

// Create a static MotionSegment covering [t_start, t_end] at a fixed world pose.
MotionSegment MakeStaticSegment(EntityId entity,
                                const Transform3f& world_pose,
                                RationalTime t_start,
                                RationalTime t_end);

// Discrete narrowphase contact and distance tests at a common timestamp.
// Supports OBB, Capsule, Sphere, StaticMesh (triangles), and TriggerZone (OBB volume).
ContactResult TestDiscreteContact(const CollisionProxy& proxy_a,
                                  const Transform3f& entity_pose_a,
                                  const CollisionProxy& proxy_b,
                                  const Transform3f& entity_pose_b);

// Specialized narrowphase primitives exposed for direct unit testing and reuse.
ContactResult TestObbVsObb(const Transform3f& world_a, const Vec3f& half_a,
                           const Transform3f& world_b, const Vec3f& half_b);
ContactResult TestSphereVsObb(const Vec3f& sphere_center, float radius,
                              const Transform3f& obb_world, const Vec3f& obb_half);
ContactResult TestCapsuleVsCapsule(const Transform3f& world_a, float radius_a, float half_height_a,
                                   const Transform3f& world_b, float radius_b, float half_height_b);
ContactResult TestCapsuleVsObb(const Transform3f& cap_world, float radius, float half_height,
                               const Transform3f& obb_world, const Vec3f& obb_half);
ContactResult TestObbVsTriangle(const Transform3f& obb_world, const Vec3f& obb_half,
                                const Triangle3f& world_tri);

// Continuous Collision Detection (CCD) TOI solver on the time-aligned overlap of seg_a and seg_b.
// - Translating constant-orientation OBBs: exact double-precision per-axis overlap interval intersection.
// - General convex / rotating / accelerating shapes: Conservative Advancement with
//   local subdivision fallback and explicit kNonConvergent reporting on failure.
CcdResult SolveCcdToi(const CollisionProxy& proxy_a,
                      const MotionSegment& seg_a,
                      const CollisionProxy& proxy_b,
                      const MotionSegment& seg_b,
                      const CcdConfig& config = {});

// Compute a fast conservative lower bound on TOI (for scheduler re-check registration).
// Returns std::nullopt if shapes are provably separated over the shared interval.
std::optional<double> ComputeConservativeToiLowerBound(const CollisionProxy& proxy_a,
                                                       const MotionSegment& seg_a,
                                                       const CollisionProxy& proxy_b,
                                                       const MotionSegment& seg_b);

}  // namespace gs
