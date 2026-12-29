#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

#include "simulation/collision/broadphase.hpp"
#include "simulation/collision/collision_proxy.hpp"
#include "simulation/collision/narrowphase_ccd.hpp"
#include "simulation/physics/jolt_physics_backend.hpp"
#include "simulation/physics/local_solver.hpp"
#include "simulation/physics/physics_backend_adapter.hpp"

using namespace gs;

namespace {

class MockMaterialDatabase final : public IMaterialDatabase {
public:
    void SetMaterial(uint32_t id, float restitution, float dynamic_friction, float static_friction = 0.8f) {
        MaterialEvalResult r{};
        r.valid = true;
        r.restitution = restitution;
        r.dynamic_friction = dynamic_friction;
        r.static_friction = static_friction;
        materials_[id] = r;
    }

    MaterialEvalResult Evaluate(MaterialHandle handle,
                                const DynamicSurfaceState& /*surface_state*/,
                                const MaterialQuery& /*query*/) const override {
        auto it = materials_.find(handle.material_id);
        if (it == materials_.end()) {
            MaterialEvalResult invalid{};
            invalid.valid = false;
            return invalid;
        }
        return it->second;
    }

private:
    std::map<uint32_t, MaterialEvalResult> materials_;
};

CollisionProxy MakeVehicleObb(EntityId id,
                              uint32_t part_id,
                              const Vec3f& half_extents,
                              float mass_kg = 1500.0f,
                              MaterialHandle mat = {1, 1}) {
    CollisionProxy p{};
    p.entity = id;
    p.part_id = part_id;
    p.shape_type = ShapeType::kObb;
    p.half_extents = half_extents;
    p.collision_layer = CollisionLayer::kVehicleBody;
    p.collision_mask = CollisionLayer::kAll;
    p.material = mat;
    p.is_static = false;
    p.SetMass(mass_kg);
    p.inertia = {600.0f, 2500.0f, 2800.0f};
    return p;
}

CollisionProxy MakeStaticWallObb(EntityId id,
                                 uint32_t part_id,
                                 const Vec3f& half_extents,
                                 MaterialHandle mat = {2, 1}) {
    CollisionProxy p{};
    p.entity = id;
    p.part_id = part_id;
    p.shape_type = ShapeType::kObb;
    p.half_extents = half_extents;
    p.collision_layer = CollisionLayer::kStaticWorld;
    p.collision_mask = CollisionLayer::kAll;
    p.material = mat;
    p.SetStatic(true);
    return p;
}

MotionSegment MakeLinearSegment(EntityId id,
                                RationalTime t0,
                                RationalTime t1,
                                const Vec3f& p0,
                                const Vec3f& p1,
                                const Quatf& rot = Quatf::Identity()) {
    MotionSegment seg{};
    seg.entity = id;
    seg.t_start = t0;
    seg.t_end = t1;
    seg.pose_start = {p0, rot};
    seg.pose_end = {p1, rot};
    float dt = (t1 - t0).ToSecondsFloat();
    if (dt > 1e-9f) {
        seg.vel_start = (p1 - p0) / dt;
        seg.vel_end = seg.vel_start;
    }
    return seg;
}

const ProposedEntityState* FindProposed(const SolveResult& res, EntityId id) {
    for (const auto& ps : res.proposed_states) {
        if (ps.entity == id) return &ps;
    }
    return nullptr;
}

}  // namespace

// -----------------------------------------------------------------------------
// 1. Thin-wall tunneling regression (docs/physics-system.md)
//    25 ms step, half-length 0.1 m, x: -0.5 -> +0.5 m, thin wall [-0.05, +0.05] m
//    Expected: endpoints separated, TOI = 8.75 ms, exit = 16.25 ms.
// -----------------------------------------------------------------------------
TEST(CollisionRegressionTest, ThinWallTunnelingDetectOnlyExactToiAndExit) {
    const EntityId box_id{1, 1};
    const EntityId wall_id{2, 1};
    const RationalTime t0 = RationalTime::FromMilliseconds(0);
    const RationalTime t1 = RationalTime::FromMilliseconds(25);

    CollisionProxy box = MakeVehicleObb(box_id, 0, {0.1f, 0.5f, 0.5f}, 1000.0f);
    CollisionProxy wall = MakeStaticWallObb(wall_id, 0, {0.05f, 2.0f, 2.0f});

    MotionSegment box_seg = MakeLinearSegment(box_id, t0, t1, {-0.5f, 0.0f, 0.0f}, {0.5f, 0.0f, 0.0f});
    MotionSegment wall_seg = MakeStaticSegment(wall_id, Transform3f::Identity(), t0, t1);

    // Verify both endpoints are strictly separated.
    EXPECT_FALSE(TestDiscreteContact(box, box_seg.pose_start, wall, wall_seg.pose_start).colliding);
    EXPECT_FALSE(TestDiscreteContact(box, box_seg.pose_end, wall, wall_seg.pose_end).colliding);

    // Direct CCD solver check.
    CcdResult ccd = SolveCcdToi(box, box_seg, wall, wall_seg);
    ASSERT_EQ(ccd.status, CcdStatus::kHit);
    EXPECT_TRUE(ccd.ccd_exact);
    EXPECT_TRUE(ccd.has_exit_time);
    EXPECT_NEAR(ccd.toi_s, 0.00875, 1e-6);       // 8.75 ms
    EXPECT_NEAR(ccd.exit_time_s, 0.01625, 1e-6); // 16.25 ms
    EXPECT_NEAR(ccd.contact.normal_a_to_b.x, 1.0f, 1e-5f);
    EXPECT_NEAR(ccd.contact.normal_a_to_b.y, 0.0f, 1e-5f);
    EXPECT_NEAR(ccd.contact.normal_a_to_b.z, 0.0f, 1e-5f);

    // Full CollisionSystem step in DetectOnly mode: emits Begin @ 8.75 ms and End @ 16.25 ms,
    // without modifying the scripted trajectory or emitting an impulse.
    CollisionSystem sys;
    sys.RegisterProxy(box);
    sys.RegisterProxy(wall, Transform3f::Identity());
    sys.Registry().PairMatrix().SetEntityPairPolicy(box_id, wall_id, CollisionPolicy::kDetectOnly);

    SolveResult sr = sys.StepSolve(1, {box_seg}, t1);
    ASSERT_EQ(sr.status, SimErrorCode::kOk);
    ASSERT_EQ(sr.events.size(), 2u);

    EXPECT_EQ(sr.events[0].phase, CollisionPhase::kBegin);
    EXPECT_NEAR(sr.events[0].toi_s, 0.00875, 1e-6);
    EXPECT_FALSE(sr.events[0].impulse_ns.has_value());
    EXPECT_NEAR(sr.events[0].normal_a_to_b.x, 1.0f, 1e-5f);

    EXPECT_EQ(sr.events[1].phase, CollisionPhase::kEnd);
    EXPECT_NEAR(sr.events[1].toi_s, 0.01625, 1e-6);
    EXPECT_EQ(sr.events[0].contact_seq, sr.events[1].contact_seq);
    EXPECT_FALSE(sr.events[1].impulse_ns.has_value());

    const auto* prop = FindProposed(sr, box_id);
    ASSERT_NE(prop, nullptr);
    EXPECT_NEAR(prop->pose.translation.x, 0.5f, 1e-5f);
    EXPECT_FALSE(prop->has_velocity_discontinuity);
}

// -----------------------------------------------------------------------------
// 2. Response modes: post-impact bounce (OneWayResponse vs guardrail & thin wall)
//    and momentum conservation (TwoWayResponse car-vs-car).
// -----------------------------------------------------------------------------
TEST(CollisionResponseTest, OneWayGuardrailBounceAndThinWallNoTunneling) {
    MockMaterialDatabase mat_db;
    mat_db.SetMaterial(1, 0.5f, 0.0f);  // Restitution 0.5, friction 0 for exact 1D check
    mat_db.SetMaterial(2, 0.5f, 0.0f);

    SolverConfig cfg;
    CollisionSystem sys(cfg, &mat_db);

    const EntityId car_id{10, 1};
    const EntityId wall_id{20, 1};
    const RationalTime t0 = RationalTime::FromMilliseconds(0);
    const RationalTime t1 = RationalTime::FromMilliseconds(25);

    // Thin wall tunneling scenario in OneWayResponse mode: must bounce at 8.75 ms instead of tunneling!
    sys.RegisterProxy(MakeVehicleObb(car_id, 0, {0.1f, 0.5f, 0.5f}, 1000.0f, {1, 1}));
    sys.RegisterProxy(MakeStaticWallObb(wall_id, 0, {0.05f, 2.0f, 2.0f}, {2, 1}), Transform3f::Identity());

    MotionSegment seg = MakeLinearSegment(car_id, t0, t1, {-0.5f, 0.0f, 0.0f}, {0.5f, 0.0f, 0.0f});
    // Initial velocity = +40 m/s, restitution e = 0.5 => post-impact velocity = -20 m/s.
    // Remaining time after TOI (8.75 ms) is 16.25 ms => x_end = -0.15 + (-20) * 0.01625 = -0.475 m.
    SolveResult sr = sys.StepSolve(1, {seg}, t1);
    ASSERT_EQ(sr.status, SimErrorCode::kOk);
    ASSERT_FALSE(sr.events.empty());
    EXPECT_EQ(sr.events[0].phase, CollisionPhase::kBegin);
    EXPECT_NEAR(sr.events[0].toi_s, 0.00875, 1e-6);
    ASSERT_TRUE(sr.events[0].impulse_ns.has_value());
    EXPECT_NEAR(*sr.events[0].impulse_ns, 60000.0f, 1.0f);  // m * (40 - (-20)) = 60,000 N*s

    const auto* prop = FindProposed(sr, car_id);
    ASSERT_NE(prop, nullptr);
    EXPECT_TRUE(prop->has_velocity_discontinuity);
    EXPECT_NEAR(prop->velocity.x, -20.0f, 1e-3f);
    EXPECT_LT(prop->pose.translation.x, -0.15f);  // Strictly bounced back, did NOT tunnel!
    EXPECT_NEAR(prop->pose.translation.x, -0.475f, 1e-3f);
}

TEST(CollisionResponseTest, TwoWayMomentumConservationAndRestitution) {
    MockMaterialDatabase mat_db;
    mat_db.SetMaterial(1, 0.5f, 0.0f);

    CollisionSystem sys({}, &mat_db);

    const EntityId car_a{1, 1};
    const EntityId car_b{2, 1};
    const RationalTime t0 = RationalTime::FromMilliseconds(0);
    const RationalTime t1 = RationalTime::FromMilliseconds(100);

    const float m_a = 1000.0f;
    const float m_b = 2000.0f;
    sys.RegisterProxy(MakeVehicleObb(car_a, 0, {1.0f, 1.0f, 0.75f}, m_a, {1, 1}));
    sys.RegisterProxy(MakeVehicleObb(car_b, 0, {1.0f, 1.0f, 0.75f}, m_b, {1, 1}));

    // Car A at x=0 moving +12 m/s toward stationary Car B at x=2.6 (gap = 0.6 m => TOI = 0.05 s).
    MotionSegment seg_a = MakeLinearSegment(car_a, t0, t1, {0.0f, 0.0f, 0.75f}, {1.2f, 0.0f, 0.75f});
    MotionSegment seg_b = MakeLinearSegment(car_b, t0, t1, {2.6f, 0.0f, 0.75f}, {2.6f, 0.0f, 0.75f});

    SolveResult sr = sys.StepSolve(1, {seg_a, seg_b}, t1);
    ASSERT_EQ(sr.status, SimErrorCode::kOk);
    ASSERT_EQ(sr.islands.size(), 1u);
    EXPECT_EQ(sr.islands[0].entities.size(), 2u);
    EXPECT_NEAR(sr.islands[0].toi_s, 0.05, 1e-5);

    const auto* pa = FindProposed(sr, car_a);
    const auto* pb = FindProposed(sr, car_b);
    ASSERT_NE(pa, nullptr);
    ASSERT_NE(pb, nullptr);

    // Analytic 1D solution with m_a=1000, m_b=2000, v_a0=12, v_b0=0, e=0.5:
    // J = (1+0.5)*12 / (1/1000 + 1/2000) = 18 / 0.0015 = 12000 N*s
    // v_a' = 12 - 12 = 0 m/s, v_b' = 0 + 6 = 6 m/s.
    const float p_before = m_a * 12.0f + m_b * 0.0f;
    const float p_after = m_a * pa->velocity.x + m_b * pb->velocity.x;
    EXPECT_NEAR(p_after, p_before, 1e-2f);
    EXPECT_NEAR(pa->velocity.x, 0.0f, 1e-3f);
    EXPECT_NEAR(pb->velocity.x, 6.0f, 1e-3f);
    EXPECT_NEAR(pb->velocity.x - pa->velocity.x, 0.5f * 12.0f, 1e-3f);
}

// -----------------------------------------------------------------------------
// 3. Three-car pileup island solving in deterministic order (simultaneous + chain)
// -----------------------------------------------------------------------------
TEST(CollisionIslandTest, ThreeCarPileupSimultaneousIslandAndChainReaction) {
    MockMaterialDatabase mat_db;
    mat_db.SetMaterial(1, 0.4f, 0.0f);

    // Case A: Simultaneous 3-car island (Car 1 strikes Car 2 while Car 2 is already touching Car 3).
    {
        CollisionSystem sys({}, &mat_db);
        const EntityId c1{1, 1}, c2{2, 1}, c3{3, 1};
        const RationalTime t0 = RationalTime::FromMilliseconds(0);
        const RationalTime t1 = RationalTime::FromMilliseconds(50);

        const float mass = 1500.0f;
        sys.RegisterProxy(MakeVehicleObb(c1, 0, {1.0f, 0.9f, 0.7f}, mass, {1, 1}));
        sys.RegisterProxy(MakeVehicleObb(c2, 0, {1.0f, 0.9f, 0.7f}, mass, {1, 1}));
        sys.RegisterProxy(MakeVehicleObb(c3, 0, {1.0f, 0.9f, 0.7f}, mass, {1, 1}));

        // Car 1 starts touching Car 2 (x=0 vs x=2.0, moving +10 m/s), Car 2 touches Car 3 (x=2.0 vs x=4.0).
        MotionSegment s1 = MakeLinearSegment(c1, t0, t1, {0.0f, 0.0f, 0.7f}, {0.5f, 0.0f, 0.7f});
        MotionSegment s2 = MakeLinearSegment(c2, t0, t1, {2.0f, 0.0f, 0.7f}, {2.0f, 0.0f, 0.7f});
        MotionSegment s3 = MakeLinearSegment(c3, t0, t1, {4.0f, 0.0f, 0.7f}, {4.0f, 0.0f, 0.7f});

        // Submit in scrambled order to verify deterministic island entity ordering.
        SolveResult sr = sys.StepSolve(1, {s3, s1, s2}, t1);
        ASSERT_EQ(sr.status, SimErrorCode::kOk);
        ASSERT_FALSE(sr.islands.empty());

        // All 3 cars must be grouped in a single deterministic island sorted {c1, c2, c3}.
        EXPECT_EQ(sr.islands[0].entities, (std::vector<EntityId>{c1, c2, c3}));

        const auto* p1 = FindProposed(sr, c1);
        const auto* p2 = FindProposed(sr, c2);
        const auto* p3 = FindProposed(sr, c3);
        ASSERT_NE(p1, nullptr);
        ASSERT_NE(p2, nullptr);
        ASSERT_NE(p3, nullptr);

        // Total momentum conserved across all 3 cars, and velocities ordered v1 <= v2 <= v3.
        float p_total = mass * (p1->velocity.x + p2->velocity.x + p3->velocity.x);
        EXPECT_NEAR(p_total, mass * 10.0f, 1e-1f);
        EXPECT_GT(p3->velocity.x, 1.0f);
        EXPECT_LE(p1->velocity.x, p2->velocity.x + 1e-3f);
        EXPECT_LE(p2->velocity.x, p3->velocity.x + 1e-3f);
    }

    // Case B: Chain reaction within a single step (Car 1 hits Car 2 at 10 ms, Car 2 hits Car 3 later).
    {
        CollisionSystem sys({}, &mat_db);
        const EntityId c1{1, 1}, c2{2, 1}, c3{3, 1};
        const RationalTime t0 = RationalTime::FromMilliseconds(0);
        const RationalTime t1 = RationalTime::FromMilliseconds(100);

        const float mass = 1500.0f;
        sys.RegisterProxy(MakeVehicleObb(c1, 0, {1.0f, 0.9f, 0.7f}, mass, {1, 1}));
        sys.RegisterProxy(MakeVehicleObb(c2, 0, {1.0f, 0.9f, 0.7f}, mass, {1, 1}));
        sys.RegisterProxy(MakeVehicleObb(c3, 0, {1.0f, 0.9f, 0.7f}, mass, {1, 1}));

        // Gap 1-2 = 0.2 m (Car 1 @ +20 m/s => hits Car 2 at 10 ms); Gap 2-3 = 0.2 m.
        MotionSegment s1 = MakeLinearSegment(c1, t0, t1, {0.0f, 0.0f, 0.7f}, {2.0f, 0.0f, 0.7f});
        MotionSegment s2 = MakeLinearSegment(c2, t0, t1, {2.2f, 0.0f, 0.7f}, {2.2f, 0.0f, 0.7f});
        MotionSegment s3 = MakeLinearSegment(c3, t0, t1, {4.4f, 0.0f, 0.7f}, {4.4f, 0.0f, 0.7f});

        SolveResult sr = sys.StepSolve(2, {s1, s2, s3}, t1);
        ASSERT_EQ(sr.status, SimErrorCode::kOk);
        EXPECT_GE(sr.total_substeps, 2u);

        const auto* p1 = FindProposed(sr, c1);
        const auto* p2 = FindProposed(sr, c2);
        const auto* p3 = FindProposed(sr, c3);
        ASSERT_NE(p1, nullptr);
        ASSERT_NE(p2, nullptr);
        ASSERT_NE(p3, nullptr);

        float p_total = mass * (p1->velocity.x + p2->velocity.x + p3->velocity.x);
        EXPECT_NEAR(p_total, mass * 20.0f, 1e-1f);
        EXPECT_GT(p3->velocity.x, 5.0f);  // Car 3 was hit in the chain reaction!
    }
}

// -----------------------------------------------------------------------------
// 4. Teleport landing-only check (no swept hit across intervening wall)
// -----------------------------------------------------------------------------
TEST(CollisionEdgeCaseTest, TeleportChecksLandingOnlyNoSweptWallHit) {
    CollisionSystem sys;
    const EntityId ego{1, 1};
    const EntityId wall{2, 1};
    const EntityId obstacle{3, 1};
    const RationalTime t0 = RationalTime::FromMilliseconds(0);
    const RationalTime t1 = RationalTime::FromMilliseconds(50);

    sys.RegisterProxy(MakeVehicleObb(ego, 0, {2.0f, 0.9f, 0.75f}));
    sys.RegisterProxy(MakeStaticWallObb(wall, 0, {0.5f, 10.0f, 5.0f}),
                      Transform3f{{0.0f, 0.0f, 2.5f}, Quatf::Identity()});
    sys.RegisterProxy(MakeStaticWallObb(obstacle, 0, {1.0f, 1.0f, 1.0f}),
                      Transform3f{{30.0f, 0.0f, 1.0f}, Quatf::Identity()});

    // Teleport across the wall at x=0: from x=-10 to x=+10 (is_breakpoint = true).
    MotionSegment tp_seg = MakeLinearSegment(ego, t0, t1, {-10.0f, 0.0f, 0.75f}, {10.0f, 0.0f, 0.75f});
    tp_seg.is_breakpoint = true;

    SolveResult sr_clear = sys.StepSolve(1, {tp_seg}, t1);
    ASSERT_EQ(sr_clear.status, SimErrorCode::kOk);
    EXPECT_TRUE(sr_clear.events.empty());  // NO swept hit on wall at x=0!

    // CheckTeleportLanding directly onto obstacle at x=30: MUST detect landing overlap!
    SolveResult sr_hit = sys.CheckTeleportLanding(
        1, ego, Transform3f{{30.0f, 0.0f, 0.75f}, Quatf::Identity()}, RationalTime::FromMilliseconds(100));
    ASSERT_EQ(sr_hit.status, SimErrorCode::kOk);
    ASSERT_EQ(sr_hit.events.size(), 1u);
    EXPECT_EQ(sr_hit.events[0].phase, CollisionPhase::kBegin);
    EXPECT_EQ(sr_hit.events[0].entity_a, ego);
    EXPECT_EQ(sr_hit.events[0].entity_b, obstacle);
}

// -----------------------------------------------------------------------------
// 5. Multi-level overpass (zero false collision across z layers),
//    cross-chunk guardrail dedup, missing-chunk error, trigger zone (no impulse),
//    ID reuse generation isolation, and order invariance.
// -----------------------------------------------------------------------------
TEST(CollisionEdgeCaseTest, MultiLevelOverpassZeroFalseCollision) {
    CollisionSystem sys;
    const EntityId lower_car{1, 1};
    const EntityId upper_car{2, 1};
    const EntityId overpass_deck{3, 1};
    const RationalTime t0 = RationalTime::FromMilliseconds(0);
    const RationalTime t1 = RationalTime::FromMilliseconds(100);

    sys.RegisterProxy(MakeVehicleObb(lower_car, 0, {2.2f, 0.95f, 0.75f}));
    sys.RegisterProxy(MakeVehicleObb(upper_car, 0, {2.2f, 0.95f, 0.75f}));
    // Overpass deck slab at z in [5.0, 5.5] m.
    sys.RegisterProxy(MakeStaticWallObb(overpass_deck, 0, {50.0f, 10.0f, 0.25f}),
                      Transform3f{{0.0f, 0.0f, 5.25f}, Quatf::Identity()});

    // Identical (x, y) motion paths at z = 0.75 m (lower road) and z = 6.5 m (upper overpass).
    MotionSegment low_seg = MakeLinearSegment(lower_car, t0, t1, {0.0f, 0.0f, 0.75f}, {3.0f, 0.0f, 0.75f});
    MotionSegment up_seg = MakeLinearSegment(upper_car, t0, t1, {0.0f, 0.0f, 6.5f}, {3.0f, 0.0f, 6.5f});

    SolveResult sr = sys.StepSolve(1, {low_seg, up_seg}, t1);
    ASSERT_EQ(sr.status, SimErrorCode::kOk);
    EXPECT_TRUE(sr.events.empty());
    EXPECT_TRUE(sr.islands.empty());
}

TEST(CollisionBroadphaseTest, CrossChunkGuardrailDedupAndMissingChunkError) {
    CollisionSystem sys;
    const EntityId car{1, 1};
    const EntityId guardrail{100, 1};

    // Guardrail centered at x = 256.0 m with half_length = 10.0 m => spans [246, 266] m
    // across 256 m chunks (0, 0) and (1, 0).
    CollisionProxy rail_proxy = MakeStaticWallObb(guardrail, 7, {10.0f, 0.2f, 0.6f});
    Transform3f rail_pose{{256.0f, 5.0f, 0.6f}, Quatf::Identity()};
    sys.RegisterProxy(rail_proxy, rail_pose);
    sys.RegisterProxy(MakeVehicleObb(car, 0, {2.0f, 0.9f, 0.7f}));

    // Direct static BVH query spanning both chunks must deduplicate guardrail to exactly 1 entry.
    std::vector<ProxyKey> hits;
    Aabb3f query{{240.0f, 0.0f, 0.0f}, {272.0f, 10.0f, 3.0f}};
    BroadphaseError err;
    ASSERT_TRUE(sys.StaticBvh().QueryAabb(query, hits, &err));
    ASSERT_EQ(hits.size(), 1u);
    EXPECT_EQ(hits[0], (ProxyKey{guardrail, 7}));

    // Sliding into the cross-chunk guardrail emits exactly ONE collision event.
    const RationalTime t0 = RationalTime::FromMilliseconds(0);
    const RationalTime t1 = RationalTime::FromMilliseconds(100);
    MotionSegment seg = MakeLinearSegment(car, t0, t1, {256.0f, 3.5f, 0.7f}, {256.0f, 5.0f, 0.7f});
    SolveResult sr = sys.StepSolve(1, {seg}, t1);
    ASSERT_EQ(sr.status, SimErrorCode::kOk);
    ASSERT_EQ(sr.events.size(), 1u);
    EXPECT_EQ(sr.events[0].part_b, 7u);

    // Enable strict chunk coverage and query an unloaded chunk (5, 5): must return explicit error.
    sys.StaticBvh().SetRequireChunkCoverage(true);
    Aabb3f missing_query{{1300.0f, 1300.0f, 0.0f}, {1310.0f, 1310.0f, 2.0f}};
    EXPECT_FALSE(sys.StaticBvh().QueryAabb(missing_query, hits, &err));
    EXPECT_EQ(err.code, SimErrorCode::kMapAssetMissing);
    ASSERT_FALSE(err.missing_chunks.empty());
    EXPECT_EQ(err.missing_chunks[0], (ChunkCoord{5, 5}));
}

TEST(CollisionEdgeCaseTest, TriggerZoneEmitsEnterExitNeverImpulse) {
    CollisionSystem sys;
    const EntityId car{1, 1};
    const EntityId trigger{50, 1};
    const RationalTime t0 = RationalTime::FromMilliseconds(0);
    const RationalTime t1 = RationalTime::FromMilliseconds(100);
    const RationalTime t2 = RationalTime::FromMilliseconds(200);

    sys.RegisterProxy(MakeVehicleObb(car, 0, {1.0f, 0.9f, 0.7f}, 1500.0f));

    CollisionProxy tz{};
    tz.entity = trigger;
    tz.part_id = 0;
    tz.shape_type = ShapeType::kTriggerZone;
    tz.half_extents = {2.0f, 3.0f, 2.0f};
    tz.collision_layer = CollisionLayer::kTriggerZone;
    tz.collision_mask = CollisionLayer::kAll;
    tz.SetStatic(true);
    sys.RegisterProxy(tz, Transform3f{{5.0f, 0.0f, 1.0f}, Quatf::Identity()});

    // Even if a caller attempts to force TwoWayResponse on the trigger pair, matrix clamps to DetectOnly.
    sys.Registry().PairMatrix().SetEntityPairPolicy(car, trigger, CollisionPolicy::kTwoWayResponse);
    EXPECT_EQ(sys.Registry().PairMatrix().ResolvePolicy(
                  *sys.Registry().FindProxy({car, 0}), *sys.Registry().FindProxy({trigger, 0})),
              CollisionPolicy::kDetectOnly);

    // Step 1: Enter trigger zone (x: 1 -> 5 m).
    MotionSegment s1 = MakeLinearSegment(car, t0, t1, {1.0f, 0.0f, 0.7f}, {5.0f, 0.0f, 0.7f});
    SolveResult r1 = sys.StepSolve(1, {s1}, t1);
    ASSERT_EQ(r1.status, SimErrorCode::kOk);
    ASSERT_EQ(r1.events.size(), 1u);
    EXPECT_EQ(r1.events[0].phase, CollisionPhase::kBegin);
    EXPECT_FALSE(r1.events[0].impulse_ns.has_value());
    const auto* p1 = FindProposed(r1, car);
    ASSERT_NE(p1, nullptr);
    EXPECT_NEAR(p1->pose.translation.x, 5.0f, 1e-5f);
    EXPECT_NEAR(p1->velocity.x, 40.0f, 1e-4f);
    EXPECT_FALSE(p1->has_velocity_discontinuity);

    // Step 2: Move completely past trigger zone (x: 9 -> 13 m) -> emits End.
    MotionSegment s2 = MakeLinearSegment(car, t1, t2, {9.0f, 0.0f, 0.7f}, {13.0f, 0.0f, 0.7f});
    SolveResult r2 = sys.StepSolve(1, {s2}, t2);
    ASSERT_EQ(r2.status, SimErrorCode::kOk);
    ASSERT_EQ(r2.events.size(), 1u);
    EXPECT_EQ(r2.events[0].phase, CollisionPhase::kEnd);
    EXPECT_EQ(r2.events[0].contact_seq, r1.events[0].contact_seq);
    EXPECT_FALSE(r2.events[0].impulse_ns.has_value());
}

TEST(CollisionEdgeCaseTest, IdReuseGenerationIsolationAndDestroyClosesContacts) {
    CollisionSystem sys;
    const EntityId car_gen1{42, 1};
    const EntityId car_gen2{42, 2};  // Reused slot id=42 with incremented generation!
    const EntityId wall{100, 1};
    const RationalTime t0 = RationalTime::FromMilliseconds(0);
    const RationalTime t1 = RationalTime::FromMilliseconds(50);
    const RationalTime t2 = RationalTime::FromMilliseconds(100);

    sys.RegisterProxy(MakeVehicleObb(car_gen1, 0, {1.0f, 1.0f, 0.7f}));
    sys.RegisterProxy(MakeStaticWallObb(wall, 0, {1.0f, 2.0f, 2.0f}),
                      Transform3f{{1.5f, 0.0f, 1.0f}, Quatf::Identity()});
    sys.Registry().PairMatrix().SetEntityPairPolicy(car_gen1, wall, CollisionPolicy::kDetectOnly);

    // Gen 1 overlaps wall -> Begin.
    MotionSegment s1 = MakeLinearSegment(car_gen1, t0, t1, {0.0f, 0.0f, 0.7f}, {0.2f, 0.0f, 0.7f});
    SolveResult r1 = sys.StepSolve(1, {s1}, t1);
    ASSERT_EQ(r1.events.size(), 1u);
    EXPECT_EQ(r1.events[0].phase, CollisionPhase::kBegin);
    const uint64_t gen1_seq = r1.events[0].contact_seq;
    EXPECT_TRUE(sys.EventManager().IsPairActive(car_gen1, wall));

    // Destroy Gen 1 -> immediately emits End and clears overrides.
    auto close_events = sys.DestroyEntity(1, car_gen1, t1);
    ASSERT_EQ(close_events.size(), 1u);
    EXPECT_EQ(close_events[0].phase, CollisionPhase::kEnd);
    EXPECT_EQ(close_events[0].entity_a, car_gen1);
    EXPECT_EQ(close_events[0].contact_seq, gen1_seq);
    EXPECT_FALSE(sys.EventManager().IsPairActive(car_gen1, wall));

    // Spawn Gen 2 reusing id=42 overlapping wall -> must NOT inherit Gen 1's contact_seq or DetectOnly override!
    sys.RegisterProxy(MakeVehicleObb(car_gen2, 0, {1.0f, 1.0f, 0.7f}));
    EXPECT_EQ(sys.Registry().PairMatrix().ResolvePolicy(
                  *sys.Registry().FindProxy({car_gen2, 0}), *sys.Registry().FindProxy({wall, 0})),
              CollisionPolicy::kOneWayResponse);

    MotionSegment s2 = MakeLinearSegment(car_gen2, t1, t2, {0.0f, 0.0f, 0.7f}, {0.2f, 0.0f, 0.7f});
    SolveResult r2 = sys.StepSolve(1, {s2}, t2);
    ASSERT_EQ(r2.events.size(), 1u);
    EXPECT_EQ(r2.events[0].phase, CollisionPhase::kBegin);
    EXPECT_EQ(r2.events[0].entity_a, car_gen2);
    EXPECT_NE(r2.events[0].contact_seq, gen1_seq);
}

TEST(CollisionDeterminismTest, OrderInvarianceUnderInputSegmentPermutations) {
    const RationalTime t0 = RationalTime::FromMilliseconds(0);
    const RationalTime t1 = RationalTime::FromMilliseconds(100);

    auto run_with_order = [&](const std::vector<size_t>& perm) -> SolveResult {
        MockMaterialDatabase mat_db;
        mat_db.SetMaterial(1, 0.4f, 0.3f);
        CollisionSystem sys({}, &mat_db);

        const EntityId e1{1, 1}, e2{2, 1}, e3{3, 1}, e4{4, 1}, wall{99, 1};
        sys.RegisterProxy(MakeVehicleObb(e1, 0, {1.0f, 0.9f, 0.7f}, 1200.0f, {1, 1}));
        sys.RegisterProxy(MakeVehicleObb(e2, 0, {1.0f, 0.9f, 0.7f}, 1500.0f, {1, 1}));
        sys.RegisterProxy(MakeVehicleObb(e3, 0, {1.0f, 0.9f, 0.7f}, 1800.0f, {1, 1}));
        sys.RegisterProxy(MakeVehicleObb(e4, 0, {1.0f, 0.9f, 0.7f}, 1400.0f, {1, 1}));
        sys.RegisterProxy(MakeStaticWallObb(wall, 0, {0.5f, 5.0f, 2.0f}, {1, 1}),
                          Transform3f{{12.0f, 0.0f, 1.0f}, Quatf::Identity()});

        std::vector<MotionSegment> base_segs = {
            MakeLinearSegment(e1, t0, t1, {0.0f, 0.0f, 0.7f}, {2.0f, 0.0f, 0.7f}),
            MakeLinearSegment(e2, t0, t1, {2.3f, 0.0f, 0.7f}, {2.3f, 0.0f, 0.7f}),
            MakeLinearSegment(e3, t0, t1, {10.0f, 0.0f, 0.7f}, {12.5f, 0.0f, 0.7f}),
            MakeLinearSegment(e4, t0, t1, {0.0f, 20.0f, 0.7f}, {1.5f, 20.0f, 0.7f}),  // Unrelated car
        };

        std::vector<MotionSegment> permuted;
        for (size_t idx : perm) permuted.push_back(base_segs[idx]);
        return sys.StepSolve(7, permuted, t1);
    };

    SolveResult ref = run_with_order({0, 1, 2, 3});
    ASSERT_EQ(ref.status, SimErrorCode::kOk);
    ASSERT_FALSE(ref.events.empty());

    std::vector<std::vector<size_t>> perms = {
        {3, 2, 1, 0},
        {2, 0, 3, 1},
        {1, 3, 0, 2},
        {3, 0, 2, 1},
        {1, 2, 3, 0},
    };

    for (const auto& p : perms) {
        SolveResult cur = run_with_order(p);
        ASSERT_EQ(cur.status, ref.status);
        ASSERT_EQ(cur.proposed_states.size(), ref.proposed_states.size());
        ASSERT_EQ(cur.events.size(), ref.events.size());
        ASSERT_EQ(cur.islands.size(), ref.islands.size());

        for (size_t i = 0; i < ref.proposed_states.size(); ++i) {
            EXPECT_EQ(cur.proposed_states[i].entity, ref.proposed_states[i].entity);
            EXPECT_FLOAT_EQ(cur.proposed_states[i].pose.translation.x,
                            ref.proposed_states[i].pose.translation.x);
            EXPECT_FLOAT_EQ(cur.proposed_states[i].velocity.x,
                            ref.proposed_states[i].velocity.x);
        }
        for (size_t i = 0; i < ref.events.size(); ++i) {
            EXPECT_EQ(cur.events[i].entity_a, ref.events[i].entity_a);
            EXPECT_EQ(cur.events[i].entity_b, ref.events[i].entity_b);
            EXPECT_EQ(cur.events[i].phase, ref.events[i].phase);
            EXPECT_EQ(cur.events[i].contact_seq, ref.events[i].contact_seq);
            EXPECT_DOUBLE_EQ(cur.events[i].toi_s, ref.events[i].toi_s);
            EXPECT_EQ(cur.events[i].impulse_ns.has_value(), ref.events[i].impulse_ns.has_value());
            if (ref.events[i].impulse_ns.has_value()) {
                EXPECT_FLOAT_EQ(*cur.events[i].impulse_ns, *ref.events[i].impulse_ns);
            }
        }
        for (size_t i = 0; i < ref.islands.size(); ++i) {
            EXPECT_EQ(cur.islands[i].entities, ref.islands[i].entities);
            EXPECT_DOUBLE_EQ(cur.islands[i].toi_s, ref.islands[i].toi_s);
        }
    }
}

// -----------------------------------------------------------------------------
// 6. Narrowphase shapes (Capsule-OBB, Capsule-Capsule, Sphere-OBB, OBB-Triangle),
//    rotating vehicle tail-sweep Conservative Advancement, non-convergence error,
//    and strict same-timestamp interval alignment.
// -----------------------------------------------------------------------------
TEST(CollisionNarrowphaseTest, AllShapePairsAndRotatingConservativeAdvancement) {
    // Sphere vs OBB
    {
        ContactResult hit = TestSphereVsObb({1.3f, 0.0f, 0.0f}, 0.5f,
                                            Transform3f::Identity(), {1.0f, 1.0f, 1.0f});
        EXPECT_TRUE(hit.colliding);
        EXPECT_NEAR(hit.penetration_depth, 0.2f, 1e-4f);
        EXPECT_NEAR(hit.normal_a_to_b.x, -1.0f, 1e-4f);  // Sphere (+1.3) -> OBB (0)

        ContactResult sep = TestSphereVsObb({2.0f, 0.0f, 0.0f}, 0.5f,
                                            Transform3f::Identity(), {1.0f, 1.0f, 1.0f});
        EXPECT_FALSE(sep.colliding);
        EXPECT_NEAR(sep.separation_distance, 0.5f, 1e-4f);
    }

    // Capsule vs Capsule (two pedestrians)
    {
        ContactResult hit = TestCapsuleVsCapsule(
            Transform3f{{0.0f, 0.0f, 0.9f}, Quatf::Identity()}, 0.3f, 0.6f,
            Transform3f{{0.5f, 0.0f, 0.9f}, Quatf::Identity()}, 0.3f, 0.6f);
        EXPECT_TRUE(hit.colliding);
        EXPECT_NEAR(hit.penetration_depth, 0.1f, 1e-4f);
        EXPECT_NEAR(hit.normal_a_to_b.x, 1.0f, 1e-4f);
    }

    // Capsule vs OBB (pedestrian vs car)
    {
        ContactResult hit = TestCapsuleVsObb(
            Transform3f{{2.4f, 0.0f, 0.9f}, Quatf::Identity()}, 0.35f, 0.55f,
            Transform3f{{0.0f, 0.0f, 0.75f}, Quatf::Identity()}, {2.2f, 0.95f, 0.75f});
        EXPECT_TRUE(hit.colliding);
        EXPECT_NEAR(hit.penetration_depth, 0.15f, 1e-4f);
        EXPECT_NEAR(hit.normal_a_to_b.x, -1.0f, 1e-4f);
    }

    // OBB vs Triangle (vehicle vs static ramp/curb mesh)
    {
        Triangle3f curb{{1.0f, -2.0f, 0.0f}, {1.0f, 2.0f, 0.0f}, {1.0f, 0.0f, 1.5f}};
        ContactResult hit = TestObbVsTriangle(
            Transform3f{{0.2f, 0.0f, 0.5f}, Quatf::Identity()}, {1.0f, 0.8f, 0.5f}, curb);
        EXPECT_TRUE(hit.colliding);
        EXPECT_NEAR(hit.penetration_depth, 0.2f, 1e-4f);
    }

    // Turning car tail-sweep hitting a static pillar (Conservative Advancement CCD)
    {
        CollisionProxy car = MakeVehicleObb({1, 1}, 0, {2.5f, 1.0f, 0.75f});
        CollisionProxy pillar = MakeStaticWallObb({2, 1}, 0, {0.2f, 0.2f, 1.5f});

        MotionSegment car_seg{};
        car_seg.entity = {1, 1};
        car_seg.t_start = RationalTime::FromMilliseconds(0);
        car_seg.t_end = RationalTime::FromMilliseconds(100);
        car_seg.pose_start = {{0.0f, 0.0f, 0.75f}, Quatf::Identity()};
        car_seg.pose_end = {{0.0f, 0.0f, 0.75f}, Quatf::FromEulerZYX(0.0f, 0.0f, 0.5f)};  // Yaw +0.5 rad
        car_seg.angular_vel = {0.0f, 0.0f, 5.0f};

        // Pillar located near the swept arc of the front-left corner (at yaw=0, corner is at (2.5, 1.0);
        // rotating +0.5 rad sweeps it across (2.1, 1.8)!)
        MotionSegment pillar_seg = MakeStaticSegment(
            {2, 1}, Transform3f{{2.0f, 1.85f, 0.75f}, Quatf::Identity()},
            car_seg.t_start, car_seg.t_end);

        // Conservative swept AABB must expand for rotation!
        SweptAabbInfo swept = ComputeConservativeSweptAabb(car, car_seg);
        EXPECT_FALSE(swept.is_pure_translation);
        EXPECT_GT(swept.rotation_radius_m, 2.5f);
        EXPECT_TRUE(swept.aabb.Intersects(pillar.ComputeWorldAabb(pillar_seg.pose_start)));

        // Conservative Advancement converges to the exact rotational hit TOI.
        CcdResult res = SolveCcdToi(car, car_seg, pillar, pillar_seg);
        ASSERT_EQ(res.status, CcdStatus::kHit);
        EXPECT_GT(res.toi_s, 0.0);
        EXPECT_LT(res.toi_s, 0.1);
        EXPECT_TRUE(res.ccd_exact);

        // Deliberately starving iterations & subdivision depth reports explicit kNonConvergent!
        CcdConfig tight{};
        tight.max_iterations = 1;
        tight.max_subdivision_depth = 0;
        CcdResult fail = SolveCcdToi(car, car_seg, pillar, pillar_seg, tight);
        EXPECT_EQ(fail.status, CcdStatus::kNonConvergent);
        EXPECT_FALSE(fail.ccd_exact);
        EXPECT_FALSE(fail.error.empty());
    }

    // Strict same-timestamp alignment: disjoint intervals MUST be rejected.
    {
        CollisionProxy a = MakeVehicleObb({1, 1}, 0, {1.0f, 1.0f, 1.0f});
        CollisionProxy b = MakeVehicleObb({2, 1}, 0, {1.0f, 1.0f, 1.0f});
        MotionSegment sa = MakeLinearSegment({1, 1}, RationalTime::FromMilliseconds(0),
                                             RationalTime::FromMilliseconds(10), {0, 0, 0}, {0, 0, 0});
        MotionSegment sb = MakeLinearSegment({2, 1}, RationalTime::FromMilliseconds(20),
                                             RationalTime::FromMilliseconds(30), {0, 0, 0}, {0, 0, 0});
        CcdResult disjoint = SolveCcdToi(a, sa, b, sb);
        EXPECT_EQ(disjoint.status, CcdStatus::kInvalidInterval);
    }
}

// -----------------------------------------------------------------------------
// 7. Multi-part contact aggregation (End only when last part clears),
//    intra-rigid-body culling, tire-ground layer separation, and recheck scheduling.
// -----------------------------------------------------------------------------
TEST(CollisionLifecycleTest, MultiPartAggregationLayerIsolationAndRecheckSchedule) {
    CollisionSystem sys;
    const EntityId truck{10, 1};
    const EntityId wall{20, 1};
    const EntityId road{30, 1};

    // Part 0 = cab, Part 1 = trailer (offset -4 m along x), Part 2 = tire on kTireGround layer.
    CollisionProxy cab = MakeVehicleObb(truck, 0, {1.5f, 1.0f, 1.0f});
    CollisionProxy trailer = MakeVehicleObb(truck, 1, {2.0f, 1.0f, 1.0f});
    trailer.local_transform.translation = {-4.0f, 0.0f, 0.0f};

    CollisionProxy tire{};
    tire.entity = truck;
    tire.part_id = 2;
    tire.shape_type = ShapeType::kSphere;
    tire.radius = 0.4f;
    tire.collision_layer = CollisionLayer::kTireGround;
    tire.collision_mask = CollisionLayer::kRoadSurface;

    CollisionProxy road_proxy{};
    road_proxy.entity = road;
    road_proxy.part_id = 0;
    road_proxy.shape_type = ShapeType::kObb;
    road_proxy.half_extents = {100.0f, 10.0f, 0.1f};
    road_proxy.collision_layer = CollisionLayer::kRoadSurface;
    road_proxy.collision_mask = CollisionLayer::kAll;
    road_proxy.SetStatic(true);

    CollisionProxy wall_proxy = MakeStaticWallObb(wall, 0, {5.0f, 0.5f, 1.5f});

    sys.RegisterProxy(cab);
    sys.RegisterProxy(trailer);
    sys.RegisterProxy(tire);
    sys.RegisterProxy(road_proxy, Transform3f{{0.0f, 0.0f, -0.1f}, Quatf::Identity()});
    sys.RegisterProxy(wall_proxy, Transform3f{{-2.0f, 2.0f, 1.0f}, Quatf::Identity()});
    sys.Registry().PairMatrix().SetEntityPairPolicy(truck, wall, CollisionPolicy::kDetectOnly);

    // Intra-rigid-body culling: cab vs trailer on same entity => kIgnore.
    EXPECT_EQ(sys.Registry().PairMatrix().ResolvePolicy(cab, trailer), CollisionPolicy::kIgnore);
    // Tire-ground vs road => OneWayResponse; Tire-ground vs wall/body => kIgnore; Body vs road => kIgnore.
    EXPECT_EQ(sys.Registry().PairMatrix().ResolvePolicy(tire, road_proxy), CollisionPolicy::kOneWayResponse);
    EXPECT_EQ(sys.Registry().PairMatrix().ResolvePolicy(tire, wall_proxy), CollisionPolicy::kIgnore);
    EXPECT_EQ(sys.Registry().PairMatrix().ResolvePolicy(cab, road_proxy), CollisionPolicy::kIgnore);

    // Step 1: Both cab and trailer graze wall at y = 0.7 m -> ONE aggregated Begin event!
    const RationalTime t0 = RationalTime::FromMilliseconds(0);
    const RationalTime t1 = RationalTime::FromMilliseconds(50);
    const RationalTime t2 = RationalTime::FromMilliseconds(100);
    const RationalTime t3 = RationalTime::FromMilliseconds(150);

    SolveResult r1 = sys.StepSolve(
        1, {MakeLinearSegment(truck, t0, t1, {0.0f, 0.7f, 1.0f}, {0.0f, 0.7f, 1.0f})}, t1);
    ASSERT_EQ(r1.events.size(), 1u);
    EXPECT_EQ(r1.events[0].phase, CollisionPhase::kBegin);
    const uint64_t seq = r1.events[0].contact_seq;

    // Step 2: Move forward to x = 5.0 m so cab clears the wall (wall x in [-7, +3]),
    // while trailer (x = 1.0 m, half_ext=2.0 -> [-1, +3]) STILL touches the wall!
    // Must emit Stay (NOT End!).
    SolveResult r2 = sys.StepSolve(
        1, {MakeLinearSegment(truck, t1, t2, {5.0f, 0.7f, 1.0f}, {5.0f, 0.7f, 1.0f})}, t2);
    ASSERT_EQ(r2.events.size(), 1u);
    EXPECT_EQ(r2.events[0].phase, CollisionPhase::kStay);
    EXPECT_EQ(r2.events[0].contact_seq, seq);

    // Step 3: Move forward to x = 15.0 m so trailer also clears wall -> NOW emits End!
    SolveResult r3 = sys.StepSolve(
        1, {MakeLinearSegment(truck, t2, t3, {15.0f, 0.7f, 1.0f}, {15.0f, 0.7f, 1.0f})}, t3);
    ASSERT_EQ(r3.events.size(), 1u);
    EXPECT_EQ(r3.events[0].phase, CollisionPhase::kEnd);
    EXPECT_EQ(r3.events[0].contact_seq, seq);

    // Verify ComputeEarliestRecheck produces a valid conservative lower bound <= actual TOI.
    CollisionSystem sched_sys;
    sched_sys.RegisterProxy(MakeVehicleObb({1, 1}, 0, {0.1f, 0.5f, 0.5f}));
    sched_sys.RegisterProxy(MakeStaticWallObb({2, 1}, 0, {0.05f, 2.0f, 2.0f}), Transform3f::Identity());
    MotionSegment fast_seg = MakeLinearSegment(
        {1, 1}, RationalTime::FromMilliseconds(0), RationalTime::FromMilliseconds(25),
        {-0.5f, 0.0f, 0.0f}, {0.5f, 0.0f, 0.0f});
    ReCheckSchedule sched = sched_sys.ComputeEarliestRecheck({fast_seg});
    EXPECT_EQ(sched.status, SimErrorCode::kOk);
    EXPECT_TRUE(sched.has_recheck);
    EXPECT_LE(sched.earliest_conservative_toi_s, 0.00875 + 1e-6);
    EXPECT_GE(sched.earliest_conservative_toi_s, 0.0);
}

TEST(CollisionVerificationTest, BroadphaseParityAcceleratingAabbStaticMeshAndZeroTimeCap) {
    // 1. Accelerating segment expands swept AABB conservatively by accel_error_bound.
    {
        CollisionProxy car = MakeVehicleObb({1, 1}, 0, {1.0f, 0.5f, 0.5f});
        MotionSegment seg{};
        seg.entity = {1, 1};
        seg.t_start = RationalTime::FromMilliseconds(0);
        seg.t_end = RationalTime::FromMilliseconds(1000);
        seg.pose_start = {{0.0f, 0.0f, 0.5f}, Quatf::Identity()};
        seg.pose_end = {{0.0f, 0.0f, 0.5f}, Quatf::Identity()};
        seg.accel = {0.0f, 8.0f, 0.0f};  // Midpoint bows by 0.125 * 8 * 1^2 = 1.0 m

        SweptAabbInfo info = ComputeConservativeSweptAabb(car, seg);
        EXPECT_FALSE(info.is_pure_translation);
        EXPECT_NEAR(info.accel_error_bound_m, 1.0f, 1e-4f);
        EXPECT_GE(info.aabb.max.y, 1.5f - 1e-4f);
        EXPECT_LE(info.aabb.min.y, -1.5f + 1e-4f);
    }

    // 2. StaticMesh (triangle soup) CCD hit via Conservative Advancement.
    {
        CollisionSystem sys;
        const EntityId car{1, 1};
        const EntityId ramp{2, 1};
        sys.RegisterProxy(MakeVehicleObb(car, 0, {0.5f, 0.5f, 0.5f}, 1000.0f));

        CollisionProxy mesh_proxy{};
        mesh_proxy.entity = ramp;
        mesh_proxy.part_id = 0;
        mesh_proxy.shape_type = ShapeType::kStaticMesh;
        mesh_proxy.collision_layer = CollisionLayer::kStaticWorld;
        mesh_proxy.collision_mask = CollisionLayer::kAll;
        mesh_proxy.SetStatic(true);
        mesh_proxy.static_triangles = {
            {{2.0f, -2.0f, 0.0f}, {2.0f, 2.0f, 0.0f}, {2.0f, 2.0f, 2.0f}},
            {{2.0f, -2.0f, 0.0f}, {2.0f, 2.0f, 2.0f}, {2.0f, -2.0f, 2.0f}},
        };
        sys.RegisterProxy(mesh_proxy, Transform3f::Identity());

        MotionSegment seg = MakeLinearSegment(
            car, RationalTime::FromMilliseconds(0), RationalTime::FromMilliseconds(100),
            {0.0f, 0.0f, 0.5f}, {3.0f, 0.0f, 0.5f});
        // Car front face at x = 0.5 moves at 30 m/s toward mesh plane x = 2.0 => TOI = 1.5 / 30 = 0.05 s.
        SolveResult sr = sys.StepSolve(1, {seg}, RationalTime::FromMilliseconds(100));
        ASSERT_EQ(sr.status, SimErrorCode::kOk);
        ASSERT_EQ(sr.events.size(), 1u);
        EXPECT_NEAR(sr.events[0].toi_s, 0.05, 1e-3);
        const auto* p = FindProposed(sr, car);
        ASSERT_NE(p, nullptr);
        EXPECT_LT(p->velocity.x, 0.0f);  // Bounced off static triangle mesh wall!
    }

    // 3. Broadphase vs all-pairs narrowphase parity: zero missed contacts.
    {
        CollisionSystem sys;
        const RationalTime t0 = RationalTime::FromMilliseconds(0);
        const RationalTime t1 = RationalTime::FromMilliseconds(50);
        std::vector<MotionSegment> segs;

        for (uint32_t i = 1; i <= 8; ++i) {
            EntityId eid{i, 1};
            sys.RegisterProxy(MakeVehicleObb(eid, 0, {0.8f, 0.8f, 0.8f}));
            float x0 = static_cast<float>(i % 4) * 1.4f;
            float y0 = static_cast<float>(i / 4) * 3.0f;
            segs.push_back(MakeLinearSegment(eid, t0, t1, {x0, y0, 0.8f}, {x0 + 0.5f, y0, 0.8f}));
            sys.Registry().PairMatrix().SetEntityMaxPolicy(eid, CollisionPolicy::kDetectOnly);
        }

        // Compute brute-force all-pairs contacts directly.
        std::set<EntityPairKey> brute_hits;
        for (size_t i = 0; i < segs.size(); ++i) {
            for (size_t j = i + 1; j < segs.size(); ++j) {
                const auto* pa = sys.Registry().FindProxy({segs[i].entity, 0});
                const auto* pb = sys.Registry().FindProxy({segs[j].entity, 0});
                CcdResult c = SolveCcdToi(*pa, segs[i], *pb, segs[j]);
                if (c.HasContact()) {
                    brute_hits.insert(EntityPairKey::Make(segs[i].entity, segs[j].entity));
                }
            }
        }

        SolveResult sr = sys.StepSolve(1, segs, t1);
        ASSERT_EQ(sr.status, SimErrorCode::kOk);
        std::set<EntityPairKey> bp_hits;
        for (const auto& ev : sr.events) {
            if (ev.phase == CollisionPhase::kBegin) {
                bp_hits.insert(EntityPairKey::Make(ev.entity_a, ev.entity_b));
            }
        }
        EXPECT_EQ(bp_hits, brute_hits);
        EXPECT_FALSE(bp_hits.empty());
    }

    // 4. Zero-time iteration cap bounds pathological boxed-in penetration cleanly.
    {
        SolverConfig cfg;
        cfg.max_zero_time_iterations = 3;
        cfg.position_correction_factor = 0.0f;  // Disable positional pushout to force repeated zero-time hits
        cfg.default_restitution = 1.0f;
        CollisionSystem sys(cfg);

        const EntityId ball{1, 1}, left_w{2, 1}, right_w{3, 1};
        sys.RegisterProxy(MakeVehicleObb(ball, 0, {1.0f, 1.0f, 1.0f}, 100.0f));
        sys.RegisterProxy(MakeStaticWallObb(left_w, 0, {0.5f, 2.0f, 2.0f}),
                          Transform3f{{-1.0f, 0.0f, 0.0f}, Quatf::Identity()});
        sys.RegisterProxy(MakeStaticWallObb(right_w, 0, {0.5f, 2.0f, 2.0f}),
                          Transform3f{{1.0f, 0.0f, 0.0f}, Quatf::Identity()});

        // Ball deeply pinched between both walls at t=0: must terminate cleanly at cap.
        MotionSegment seg = MakeLinearSegment(
            ball, RationalTime::FromMilliseconds(0), RationalTime::FromMilliseconds(50),
            {0.0f, 0.0f, 0.0f}, {0.5f, 0.0f, 0.0f});
        SolveResult sr = sys.StepSolve(1, {seg}, RationalTime::FromMilliseconds(50));
        EXPECT_EQ(sr.status, SimErrorCode::kOk);
        EXPECT_LE(sr.zero_time_iterations, cfg.max_zero_time_iterations + 1u);
        EXPECT_TRUE(sr.hit_zero_time_cap);
    }
}

// -----------------------------------------------------------------------------
// 8. Hermite CCD regression: vel_start == vel_end == 0 with non-zero displacement
//    moving through a thin obstacle MUST detect TOI (no false-negative tunneling).
// -----------------------------------------------------------------------------
TEST(CollisionRegressionTest, HermiteZeroEndpointVelocityDetectsThinWallToi) {
    const EntityId box_id{101, 1};
    const EntityId wall_id{102, 1};
    const RationalTime t0 = RationalTime::FromMilliseconds(0);
    const RationalTime t1 = RationalTime::FromMilliseconds(100);

    CollisionProxy box = MakeVehicleObb(box_id, 0, {0.1f, 0.5f, 0.5f}, 1000.0f);
    CollisionProxy wall = MakeStaticWallObb(wall_id, 0, {0.05f, 2.0f, 2.0f});

    MotionSegment hermite_seg{};
    hermite_seg.entity = box_id;
    hermite_seg.t_start = t0;
    hermite_seg.t_end = t1;
    hermite_seg.pose_start = {{-0.5f, 0.0f, 0.0f}, Quatf::Identity()};
    hermite_seg.pose_end = {{0.5f, 0.0f, 0.0f}, Quatf::Identity()};
    hermite_seg.vel_start = {0.0f, 0.0f, 0.0f};
    hermite_seg.vel_end = {0.0f, 0.0f, 0.0f};
    hermite_seg.has_analytic_eval = true;

    MotionSegment wall_seg = MakeStaticSegment(wall_id, Transform3f::Identity(), t0, t1);

    // Endpoints are strictly separated from thin wall [-0.05, +0.05].
    EXPECT_FALSE(TestDiscreteContact(box, hermite_seg.pose_start, wall, wall_seg.pose_start).colliding);
    EXPECT_FALSE(TestDiscreteContact(box, hermite_seg.pose_end, wall, wall_seg.pose_end).colliding);

    // Exact Hermite hit: -0.5 + (3u^2 - 2u^3) = -0.15 => u ~= 0.3987 => toi_s ~= 0.03987 s.
    CcdResult ccd = SolveCcdToi(box, hermite_seg, wall, wall_seg);
    ASSERT_EQ(ccd.status, CcdStatus::kHit);
    EXPECT_TRUE(ccd.ccd_exact);
    EXPECT_NEAR(ccd.toi_s, 0.03987, 1.5e-3);

    auto lb = ComputeConservativeToiLowerBound(box, hermite_seg, wall, wall_seg);
    ASSERT_TRUE(lb.has_value());
    EXPECT_LE(*lb, ccd.toi_s + 1e-6);

    // Verify CollisionSystem resolves impact and sets has_velocity_discontinuity without setting is_breakpoint.
    CollisionSystem sys;
    sys.RegisterProxy(box);
    sys.RegisterProxy(wall, Transform3f::Identity());
    SolveResult sr = sys.StepSolve(1, {hermite_seg}, t1);
    ASSERT_EQ(sr.status, SimErrorCode::kOk);
    ASSERT_FALSE(sr.events.empty());
    const auto* prop = FindProposed(sr, box_id);
    ASSERT_NE(prop, nullptr);
    EXPECT_TRUE(prop->has_velocity_discontinuity);
    EXPECT_TRUE(prop->post_impact_segment.has_velocity_discontinuity);
    EXPECT_FALSE(prop->post_impact_segment.is_breakpoint);
    EXPECT_LT(prop->pose.translation.x, 0.0f);
}

// -----------------------------------------------------------------------------
// 9. OneWayResponse role-based movable selection (independent of EntityId order),
//    resting contact lifecycle (stays kStay, no spurious kEnd), and commit_time truncation.
// -----------------------------------------------------------------------------
TEST(CollisionRegressionTest, OneWayRoleOrderInvarianceRestingStayAndCommitTruncation) {
    // A. Role-based OneWayResponse independent of EntityId ordering (a < b vs a > b).
    auto run_one_way = [](EntityId ego_id, EntityId npc_id) {
        MockMaterialDatabase mat_db;
        mat_db.SetMaterial(1, 0.5f, 0.0f);
        CollisionSystem sys({}, &mat_db);

        CollisionProxy ego = MakeVehicleObb(ego_id, 0, {1.0f, 0.9f, 0.7f}, 1500.0f, {1, 1});
        ego.SetScriptedKinematic(false);

        CollisionProxy npc = MakeVehicleObb(npc_id, 0, {1.0f, 0.9f, 0.7f}, 1500.0f, {1, 1});
        npc.SetScriptedKinematic(true);  // Scripted kinematic NPC resists impulse

        sys.RegisterProxy(ego);
        sys.RegisterProxy(npc);
        sys.Registry().PairMatrix().SetEntityPairPolicy(ego_id, npc_id, CollisionPolicy::kOneWayResponse);

        const RationalTime t0 = RationalTime::FromMilliseconds(0);
        const RationalTime t1 = RationalTime::FromMilliseconds(100);
        // Scripted NPC moves +10 m/s toward stationary Ego (gap 0.2 m => TOI = 0.02 s).
        MotionSegment npc_seg = MakeLinearSegment(npc_id, t0, t1, {0.0f, 0.0f, 0.7f}, {1.0f, 0.0f, 0.7f});
        MotionSegment ego_seg = MakeLinearSegment(ego_id, t0, t1, {2.2f, 0.0f, 0.7f}, {2.2f, 0.0f, 0.7f});

        SolveResult sr = sys.StepSolve(1, {ego_seg, npc_seg}, t1);
        EXPECT_EQ(sr.status, SimErrorCode::kOk);
        const auto* p_ego = FindProposed(sr, ego_id);
        const auto* p_npc = FindProposed(sr, npc_id);
        EXPECT_NE(p_ego, nullptr);
        EXPECT_NE(p_npc, nullptr);
        return std::make_pair(*p_ego, *p_npc);
    };

    auto [ego_lo, npc_hi] = run_one_way(EntityId{1, 1}, EntityId{10, 1});
    auto [ego_hi, npc_lo] = run_one_way(EntityId{10, 1}, EntityId{1, 1});

    // In BOTH ID orderings, dynamic Ego is deflected while scripted NPC stays untouched.
    EXPECT_TRUE(ego_lo.has_velocity_discontinuity);
    EXPECT_TRUE(ego_hi.has_velocity_discontinuity);
    EXPECT_NEAR(ego_lo.velocity.x, 15.0f, 1e-2f);  // (1 + e) * 10 = 15 m/s
    EXPECT_NEAR(ego_hi.velocity.x, 15.0f, 1e-2f);
    EXPECT_NEAR(ego_lo.pose.translation.x, ego_hi.pose.translation.x, 1e-4f);

    EXPECT_FALSE(npc_hi.has_velocity_discontinuity);
    EXPECT_FALSE(npc_lo.has_velocity_discontinuity);
    EXPECT_NEAR(npc_hi.velocity.x, 10.0f, 1e-3f);
    EXPECT_NEAR(npc_lo.velocity.x, 10.0f, 1e-3f);
    EXPECT_NEAR(npc_hi.pose.translation.x, 1.0f, 1e-4f);
    EXPECT_NEAR(npc_lo.pose.translation.x, 1.0f, 1e-4f);

    // B. Resting contact emits kStay on subsequent step (never spurious kEnd).
    {
        MockMaterialDatabase mat_db;
        mat_db.SetMaterial(1, 0.0f, 0.0f);  // Perfectly inelastic so box stops resting against wall
        CollisionSystem sys({}, &mat_db);

        const EntityId box_id{20, 1};
        const EntityId wall_id{21, 1};
        sys.RegisterProxy(MakeVehicleObb(box_id, 0, {1.0f, 0.9f, 0.7f}, 1000.0f, {1, 1}));
        sys.RegisterProxy(MakeStaticWallObb(wall_id, 0, {0.5f, 3.0f, 2.0f}, {1, 1}),
                          Transform3f{{0.5f, 0.0f, 0.7f}, Quatf::Identity()});

        const RationalTime t0 = RationalTime::FromMilliseconds(0);
        const RationalTime t1 = RationalTime::FromMilliseconds(50);
        const RationalTime t2 = RationalTime::FromMilliseconds(100);

        // Step 1: Impact wall at x = -1.0 (wall front face at x = 0.0) and stop with v = 0.
        MotionSegment s1 = MakeLinearSegment(box_id, t0, t1, {-1.1f, 0.0f, 0.7f}, {-0.9f, 0.0f, 0.7f});
        SolveResult r1 = sys.StepSolve(1, {s1}, t1);
        ASSERT_EQ(r1.status, SimErrorCode::kOk);
        ASSERT_EQ(r1.events.size(), 1u);
        EXPECT_EQ(r1.events[0].phase, CollisionPhase::kBegin);
        const uint64_t seq = r1.events[0].contact_seq;
        const auto* p1 = FindProposed(r1, box_id);
        ASSERT_NE(p1, nullptr);
        EXPECT_NEAR(p1->velocity.x, 0.0f, 1e-3f);

        // Step 2: Rest stationary against the wall -> must emit kStay, NOT kEnd.
        MotionSegment s2 = MakeLinearSegment(box_id, t1, t2, p1->pose.translation, p1->pose.translation);
        SolveResult r2 = sys.StepSolve(1, {s2}, t2);
        ASSERT_EQ(r2.status, SimErrorCode::kOk);
        ASSERT_EQ(r2.events.size(), 1u);
        EXPECT_EQ(r2.events[0].phase, CollisionPhase::kStay);
        EXPECT_EQ(r2.events[0].contact_seq, seq);
        EXPECT_TRUE(sys.EventManager().IsPairActive(box_id, wall_id));
    }

    // C. ProposedEntityState is truncated to commit_time for slower multi-rate entities.
    {
        CollisionSystem sys;
        const EntityId ego{30, 1};
        const EntityId npc{31, 1};
        sys.RegisterProxy(MakeVehicleObb(ego, 0, {1.0f, 0.9f, 0.7f}));
        sys.RegisterProxy(MakeVehicleObb(npc, 0, {1.0f, 0.9f, 0.7f}));

        const RationalTime t0 = RationalTime::FromMilliseconds(0);
        const RationalTime t_ego = RationalTime::FromMilliseconds(10);
        const RationalTime t_npc = RationalTime::FromMilliseconds(50);

        MotionSegment ego_seg = MakeLinearSegment(ego, t0, t_ego, {0.0f, 0.0f, 0.7f}, {0.2f, 0.0f, 0.7f});
        MotionSegment npc_seg = MakeLinearSegment(npc, t0, t_npc, {10.0f, 5.0f, 0.7f}, {10.5f, 5.0f, 0.7f});

        SolveResult sr = sys.StepSolve(1, {ego_seg, npc_seg}, t_ego);
        ASSERT_EQ(sr.status, SimErrorCode::kOk);
        const auto* p_npc = FindProposed(sr, npc);
        ASSERT_NE(p_npc, nullptr);
        EXPECT_EQ(p_npc->time, t_ego);
        EXPECT_NEAR(p_npc->pose.translation.x, 10.1f, 1e-4f);
    }
}

// -----------------------------------------------------------------------------
// 10. OBB-vs-Large-Triangle normal orientation & StaticMesh per-mesh BVH parity
// -----------------------------------------------------------------------------
TEST(CollisionRegressionTest, ObbLargeTriangleNormalAndStaticMeshBvh) {
    // Asymmetric triangle with centroid at (-0.1, 0, 0) on -X while unambiguous SAT MTV is +X
    // (overlap_pos = 1.0 - (-0.6) = 1.6 < overlap_neg = 0.9 + 1.0 = 1.9).
    Triangle3f asym_tri{{-0.6f, -1.0f, 0.0f}, {0.9f, 0.0f, 0.0f}, {-0.6f, 1.0f, 0.0f}};
    ContactResult hit = TestObbVsTriangle(Transform3f::Identity(), {1.0f, 5.0f, 5.0f}, asym_tri);
    EXPECT_TRUE(hit.colliding);
    EXPECT_NEAR(hit.normal_a_to_b.x, 1.0f, 1e-3f);
    EXPECT_NEAR(hit.penetration_depth, 1.6f, 1e-3f);

    // Multi-triangle StaticMesh (>8 triangles) exercises StaticMeshTriBvh for separated & colliding queries.
    CollisionProxy mesh_proxy{};
    mesh_proxy.entity = {400, 1};
    mesh_proxy.part_id = 0;
    mesh_proxy.shape_type = ShapeType::kStaticMesh;
    mesh_proxy.collision_layer = CollisionLayer::kStaticWorld;
    mesh_proxy.collision_mask = CollisionLayer::kAll;
    mesh_proxy.SetStatic(true);
    for (int i = 0; i < 20; ++i) {
        float y0 = -20.0f + static_cast<float>(i) * 2.0f;
        float y1 = y0 + 2.0f;
        mesh_proxy.static_triangles.push_back(
            {{5.0f, y0, 0.0f}, {5.0f, y1, 0.0f}, {5.0f, y1, 3.0f}});
        mesh_proxy.static_triangles.push_back(
            {{5.0f, y0, 0.0f}, {5.0f, y1, 3.0f}, {5.0f, y0, 3.0f}});
    }

    CollisionProxy box = MakeVehicleObb({401, 1}, 0, {0.5f, 0.5f, 0.5f});
    ContactResult sep = TestDiscreteContact(
        box, Transform3f{{3.0f, 1.0f, 1.0f}, Quatf::Identity()},
        mesh_proxy, Transform3f::Identity());
    EXPECT_FALSE(sep.colliding);
    EXPECT_NEAR(sep.separation_distance, 1.5f, 1e-3f);

    ContactResult col = TestDiscreteContact(
        box, Transform3f{{4.7f, 1.0f, 1.0f}, Quatf::Identity()},
        mesh_proxy, Transform3f::Identity());
    EXPECT_TRUE(col.colliding);
    EXPECT_NEAR(col.penetration_depth, 0.2f, 1e-3f);
    EXPECT_NEAR(col.normal_a_to_b.x, 1.0f, 1e-3f);
}

// -----------------------------------------------------------------------------
// 11. JoltPhysicsBackend regressions: empty kStaticMesh raycast (no crash/UB),
//     multi-rate 100 Hz Ego + 20 Hz NPC segment solve, accelerating segment accuracy,
//     head-on dynamic-vs-dynamic swept TOI, compound multi-part impulse, and
//     incremental add/remove determinism.
// -----------------------------------------------------------------------------
TEST(JoltPhysicsRegressionTest, EmptyStaticMeshRaycastMultiRateAndAcceleratingSegments) {
    // A. Empty kStaticMesh proxy raycast must not trigger type-confusion UB or crash.
    {
        JoltPhysicsBackend jolt;
        CollisionProxy empty_mesh{};
        empty_mesh.entity = {500, 1};
        empty_mesh.part_id = 0;
        empty_mesh.shape_type = ShapeType::kStaticMesh;
        empty_mesh.collision_layer = CollisionLayer::kStaticWorld;
        empty_mesh.collision_mask = CollisionLayer::kAll;
        empty_mesh.SetStatic(true);
        ASSERT_EQ(jolt.RegisterProxy(empty_mesh, Transform3f::Identity()), SimErrorCode::kOk);

        RayQuery rq{};
        rq.origin = {-2.0f, 0.0f, 0.0f};
        rq.direction = {1.0f, 0.0f, 0.0f};
        rq.t_min = 0.01f;
        rq.t_max = 10.0f;
        rq.instance_mask = CollisionLayer::kStaticWorld;

        RayHit single = jolt.TraceRay(rq);
        auto multi = jolt.TraceRayMultiHit(rq, 4u);
        if (single.hit) {
            EXPECT_EQ(single.entity, empty_mesh.entity);
            EXPECT_EQ(single.primitive_id, 0u);
        }
        EXPECT_LE(multi.size(), 4u);
    }

    // B. Multi-rate 100 Hz Ego (10 ms) + 20 Hz NPC (50 ms): Ego must NOT be over-advanced 5x.
    {
        JoltPhysicsBackend jolt;
        const EntityId ego{510, 1};
        const EntityId npc{511, 1};
        ASSERT_EQ(jolt.RegisterProxy(MakeVehicleObb(ego, 0, {1.0f, 0.9f, 0.7f}, 1500.0f)), SimErrorCode::kOk);
        ASSERT_EQ(jolt.RegisterProxy(MakeVehicleObb(npc, 0, {1.0f, 0.9f, 0.7f}, 1500.0f)), SimErrorCode::kOk);

        const RationalTime t0 = RationalTime::FromMilliseconds(0);
        const RationalTime t10 = RationalTime::FromMilliseconds(10);
        const RationalTime t50 = RationalTime::FromMilliseconds(50);

        // Ego runs at 100 Hz (0..10 ms) @ +20 m/s => +0.2 m; NPC runs at 20 Hz (0..50 ms) @ +10 m/s => +0.5 m.
        MotionSegment seg_ego = MakeLinearSegment(ego, t0, t10, {0.0f, 0.0f, 1.0f}, {0.2f, 0.0f, 1.0f});
        MotionSegment seg_npc = MakeLinearSegment(npc, t0, t50, {0.0f, 10.0f, 1.0f}, {0.5f, 10.0f, 1.0f});

        SolveResult res = jolt.StepInterval(1, {seg_ego, seg_npc}, t50);
        ASSERT_EQ(res.status, SimErrorCode::kOk) << res.error;
        const auto* p_ego = FindProposed(res, ego);
        const auto* p_npc = FindProposed(res, npc);
        ASSERT_NE(p_ego, nullptr);
        ASSERT_NE(p_npc, nullptr);
        EXPECT_EQ(p_ego->time, t10);
        EXPECT_NEAR(p_ego->pose.translation.x, 0.2f, 1e-3f) << "100 Hz Ego must NOT advance 5x (1.0 m)";
        EXPECT_EQ(p_npc->time, t50);
        EXPECT_NEAR(p_npc->pose.translation.x, 0.5f, 1e-3f);
    }

    // C. Accelerating segment collision-free pose & velocity accuracy.
    {
        JoltPhysicsBackend jolt;
        const EntityId car{520, 1};
        ASSERT_EQ(jolt.RegisterProxy(MakeVehicleObb(car, 0, {1.0f, 0.9f, 0.7f}, 1500.0f)), SimErrorCode::kOk);

        const RationalTime t0 = RationalTime::FromMilliseconds(0);
        const RationalTime t1 = RationalTime::FromMilliseconds(100);  // dt = 0.1 s
        MotionSegment accel_seg{};
        accel_seg.entity = car;
        accel_seg.t_start = t0;
        accel_seg.t_end = t1;
        accel_seg.pose_start = {{0.0f, 0.0f, 1.0f}, Quatf::Identity()};
        // p(0.1) = 0 + 10*0.1 + 0.5*6*(0.1)^2 = 1.03 m, v(0.1) = 10.6 m/s
        accel_seg.pose_end = {{1.03f, 0.0f, 1.0f}, Quatf::Identity()};
        accel_seg.vel_start = {10.0f, 0.0f, 0.0f};
        accel_seg.vel_end = {10.6f, 0.0f, 0.0f};
        accel_seg.accel = {6.0f, 0.0f, 0.0f};

        SolveResult res = jolt.StepInterval(1, {accel_seg}, t1);
        ASSERT_EQ(res.status, SimErrorCode::kOk) << res.error;
        const auto* p = FindProposed(res, car);
        ASSERT_NE(p, nullptr);
        EXPECT_NEAR(p->pose.translation.x, 1.03f, 1e-4f);
        EXPECT_NEAR(p->velocity.x, 10.6f, 1e-4f);
        EXPECT_FALSE(p->has_velocity_discontinuity);
    }
}

TEST(JoltPhysicsRegressionTest, HeadOnDynamicToiCompoundPartsAndIncrementalDeterminism) {
    // A. Fast head-on dynamic-vs-dynamic swept TOI where individual single-body displacements
    //    do NOT reach the other car's starting position (only relative sweep catches it).
    {
        JoltPhysicsBackend jolt;
        const EntityId car_a{600, 1};
        const EntityId car_b{601, 1};
        ASSERT_EQ(jolt.RegisterProxy(MakeVehicleObb(car_a, 0, {1.0f, 0.9f, 0.7f}, 1500.0f)), SimErrorCode::kOk);
        ASSERT_EQ(jolt.RegisterProxy(MakeVehicleObb(car_b, 0, {1.0f, 0.9f, 0.7f}, 1500.0f)), SimErrorCode::kOk);

        const RationalTime t0 = RationalTime::FromMilliseconds(0);
        const RationalTime t1 = RationalTime::FromMilliseconds(80);  // dt = 0.08 s
        // Initial gap = (5.0 - 1.0) - (0.0 + 1.0) = 3.0 m; closing speed = 60 m/s => TOI = 0.05 s.
        // Individual displacement is 2.4 m < 3.0 m!
        MotionSegment seg_a = MakeLinearSegment(car_a, t0, t1, {0.0f, 0.0f, 1.0f}, {2.4f, 0.0f, 1.0f});
        MotionSegment seg_b = MakeLinearSegment(car_b, t0, t1, {5.0f, 0.0f, 1.0f}, {2.6f, 0.0f, 1.0f});

        ReCheckSchedule sched = jolt.QueryEarliestRecheck({seg_a, seg_b});
        EXPECT_TRUE(sched.has_recheck);
        EXPECT_NEAR(sched.earliest_conservative_toi_s, 0.05, 2.5e-3);

        SolveResult res = jolt.StepInterval(1, {seg_a, seg_b}, t1);
        ASSERT_EQ(res.status, SimErrorCode::kOk) << res.error;
        ASSERT_FALSE(res.events.empty());
        EXPECT_TRUE(res.events[0].ccd_exact);
        EXPECT_NEAR(res.events[0].toi_s, 0.05, 2.5e-3);

        const auto* pa = FindProposed(res, car_a);
        const auto* pb = FindProposed(res, car_b);
        ASSERT_NE(pa, nullptr);
        ASSERT_NE(pb, nullptr);
        EXPECT_LT(pa->pose.translation.x, pb->pose.translation.x);
        EXPECT_LE(pa->velocity.x, 0.0f);
        EXPECT_GE(pb->velocity.x, 0.0f);
    }

    // B. Multi-proxy compound rigid body: impact on part_id > 0 transfers impulse to the entity.
    {
        JoltPhysicsBackend jolt;
        const EntityId truck{610, 1};
        const EntityId wall{611, 1};

        CollisionProxy cab = MakeVehicleObb(truck, 0, {1.0f, 0.9f, 0.7f}, 1000.0f);
        CollisionProxy trailer = MakeVehicleObb(truck, 1, {1.0f, 0.9f, 0.7f}, 1000.0f);
        trailer.local_transform.translation = {-4.0f, 0.0f, 0.0f};

        ASSERT_EQ(jolt.RegisterProxy(cab), SimErrorCode::kOk);
        ASSERT_EQ(jolt.RegisterProxy(trailer), SimErrorCode::kOk);
        ASSERT_EQ(jolt.RegisterProxy(MakeStaticWallObb(wall, 0, {0.5f, 4.0f, 2.0f}),
                                     Transform3f{{-6.5f, 0.0f, 1.0f}, Quatf::Identity()}),
                  SimErrorCode::kOk);

        const RationalTime t0 = RationalTime::FromMilliseconds(0);
        const RationalTime t1 = RationalTime::FromMilliseconds(100);
        // Reversing at -15 m/s: trailer back face starts at -5.0, wall front face at -6.0 => hits at ~67 ms.
        MotionSegment seg = MakeLinearSegment(truck, t0, t1, {0.0f, 0.0f, 1.0f}, {-1.5f, 0.0f, 1.0f});
        SolveResult res = jolt.StepInterval(1, {seg}, t1);
        ASSERT_EQ(res.status, SimErrorCode::kOk) << res.error;
        ASSERT_FALSE(res.events.empty());
        const auto* pt = FindProposed(res, truck);
        ASSERT_NE(pt, nullptr);
        EXPECT_TRUE(pt->has_velocity_discontinuity);
        EXPECT_GT(pt->velocity.x, -5.0f) << "Impulse on part_id=1 must decelerate/bounce compound body";
    }

    // C. Incremental body add/remove determinism independent of registration/unregistration order.
    {
        const EntityId wall{700, 1};
        const EntityId c1{701, 1}, c2{702, 1}, c3{703, 1}, c4{704, 1};
        const Transform3f wall_pose{{4.0f, 0.0f, 1.0f}, Quatf::Identity()};

        auto make_wall = [&]() { return MakeStaticWallObb(wall, 0, {0.2f, 5.0f, 2.0f}); };
        auto make_car = [](EntityId id) { return MakeVehicleObb(id, 0, {1.0f, 0.9f, 0.7f}, 1500.0f); };

        const RationalTime t0 = RationalTime::FromMilliseconds(0);
        const RationalTime t1 = RationalTime::FromMilliseconds(100);
        const RationalTime t2 = RationalTime::FromMilliseconds(200);

        MotionSegment s1_a = MakeLinearSegment(c1, t0, t1, {0.0f, 0.0f, 1.0f}, {2.0f, 0.0f, 1.0f});
        MotionSegment s2_a = MakeLinearSegment(c2, t0, t1, {0.0f, 6.0f, 1.0f}, {1.0f, 6.0f, 1.0f});
        MotionSegment s3_a = MakeLinearSegment(c3, t0, t1, {0.0f, -6.0f, 1.0f}, {1.0f, -6.0f, 1.0f});

        MotionSegment s1_b = MakeLinearSegment(c1, t1, t2, {2.0f, 0.0f, 1.0f}, {5.0f, 0.0f, 1.0f});
        MotionSegment s3_b = MakeLinearSegment(c3, t1, t2, {1.0f, -6.0f, 1.0f}, {2.0f, -6.0f, 1.0f});
        MotionSegment s4_b = MakeLinearSegment(c4, t1, t2, {1.0f, 2.0f, 1.0f}, {5.0f, 2.0f, 1.0f});

        JoltPhysicsBackend jolt_a;
        ASSERT_EQ(jolt_a.RegisterProxy(make_wall(), wall_pose), SimErrorCode::kOk);
        ASSERT_EQ(jolt_a.RegisterProxy(make_car(c1)), SimErrorCode::kOk);
        ASSERT_EQ(jolt_a.RegisterProxy(make_car(c2)), SimErrorCode::kOk);
        ASSERT_EQ(jolt_a.RegisterProxy(make_car(c3)), SimErrorCode::kOk);
        SolveResult ra1 = jolt_a.StepInterval(1, {s1_a, s2_a, s3_a}, t1);
        ASSERT_EQ(ra1.status, SimErrorCode::kOk);
        EXPECT_TRUE(jolt_a.UnregisterProxy({c2, 0}));
        ASSERT_EQ(jolt_a.RegisterProxy(make_car(c4)), SimErrorCode::kOk);
        SolveResult ra2 = jolt_a.StepInterval(1, {s1_b, s3_b, s4_b}, t2);
        ASSERT_EQ(ra2.status, SimErrorCode::kOk);

        JoltPhysicsBackend jolt_b;
        ASSERT_EQ(jolt_b.RegisterProxy(make_car(c3)), SimErrorCode::kOk);
        ASSERT_EQ(jolt_b.RegisterProxy(make_car(c1)), SimErrorCode::kOk);
        ASSERT_EQ(jolt_b.RegisterProxy(make_wall(), wall_pose), SimErrorCode::kOk);
        ASSERT_EQ(jolt_b.RegisterProxy(make_car(c2)), SimErrorCode::kOk);
        SolveResult rb1 = jolt_b.StepInterval(1, {s3_a, s1_a, s2_a}, t1);
        ASSERT_EQ(rb1.status, SimErrorCode::kOk);
        ASSERT_EQ(jolt_b.RegisterProxy(make_car(c4)), SimErrorCode::kOk);
        EXPECT_TRUE(jolt_b.UnregisterProxy({c2, 0}));
        SolveResult rb2 = jolt_b.StepInterval(1, {s4_b, s3_b, s1_b}, t2);
        ASSERT_EQ(rb2.status, SimErrorCode::kOk);

        EXPECT_EQ(ComputeSolveResultDigest(ra1), ComputeSolveResultDigest(rb1));
        EXPECT_EQ(ComputeSolveResultDigest(ra2), ComputeSolveResultDigest(rb2));
        EXPECT_FALSE(ra2.events.empty());
    }
}

// -----------------------------------------------------------------------------
// 12. Warm-start energy stability, Jolt scripted-kinematic OneWayResponse,
//     and Jolt head-on DetectOnly world-space contact point accuracy
// -----------------------------------------------------------------------------
TEST(CollisionRegressionTest, NoWarmStartEnergyExplosionAfterHighSpeedImpact) {
    MockMaterialDatabase mat_db;
    mat_db.SetMaterial(1, 0.0f, 0.0f);  // Perfectly inelastic
    CollisionSystem sys({}, &mat_db);

    const EntityId car_a{800, 1};
    const EntityId car_b{801, 1};
    const EntityId wall{802, 1};

    sys.RegisterProxy(MakeVehicleObb(car_a, 0, {1.0f, 0.9f, 0.7f}, 1500.0f, {1, 1}));
    sys.RegisterProxy(MakeVehicleObb(car_b, 0, {1.0f, 0.9f, 0.7f}, 1500.0f, {1, 1}));
    sys.RegisterProxy(MakeStaticWallObb(wall, 0, {0.5f, 4.0f, 2.0f}, {1, 1}),
                      Transform3f{{0.5f, 0.0f, 0.7f}, Quatf::Identity()});

    const RationalTime t0 = RationalTime::FromMilliseconds(0);
    const RationalTime t1 = RationalTime::FromMilliseconds(50);
    const RationalTime t2 = RationalTime::FromMilliseconds(100);

    // Step 1: Car A impacts the wall at high speed (+40 m/s -> 60,000 N*s one-shot impulse) and stops at x = -1.0.
    MotionSegment a1 = MakeLinearSegment(car_a, t0, t1, {-1.5f, 0.0f, 0.7f}, {0.5f, 0.0f, 0.7f});
    SolveResult r1 = sys.StepSolve(1, {a1}, t1);
    ASSERT_EQ(r1.status, SimErrorCode::kOk);
    const auto* pa1 = FindProposed(r1, car_a);
    ASSERT_NE(pa1, nullptr);
    EXPECT_NEAR(pa1->velocity.x, 0.0f, 1e-2f);

    // Step 2: Car A rests against wall while Car B gently taps Car A at +1.0 m/s.
    // Prior 60,000 N*s one-shot impact impulse MUST NOT be injected into PGS iter 0!
    MotionSegment a2 = MakeLinearSegment(car_a, t1, t2, pa1->pose.translation, pa1->pose.translation);
    MotionSegment b2 = MakeLinearSegment(car_b, t1, t2, {-3.01f, 0.0f, 0.7f}, {-2.96f, 0.0f, 0.7f});
    SolveResult r2 = sys.StepSolve(1, {a2, b2}, t2);
    ASSERT_EQ(r2.status, SimErrorCode::kOk);
    const auto* pa2 = FindProposed(r2, car_a);
    const auto* pb2 = FindProposed(r2, car_b);
    ASSERT_NE(pa2, nullptr);
    ASSERT_NE(pb2, nullptr);
    EXPECT_NEAR(pa2->velocity.x, 0.0f, 0.1f) << "No warm-start energy explosion on resting Car A";
    EXPECT_NEAR(pb2->velocity.x, 0.0f, 0.1f) << "Car B must stop gently against resting Car A + wall";
}

TEST(JoltPhysicsRegressionTest, ScriptedKinematicImmovableAndHeadOnDetectOnlyContactPoint) {
    // A. Scripted kinematic body vs static wall in Jolt: contact reported, trajectory never deflected.
    {
        JoltPhysicsBackend jolt;
        const EntityId npc{810, 1};
        const EntityId wall{811, 1};

        CollisionProxy npc_proxy = MakeVehicleObb(npc, 0, {1.0f, 0.9f, 0.7f}, 1500.0f);
        npc_proxy.SetScriptedKinematic(true);
        ASSERT_EQ(jolt.RegisterProxy(npc_proxy), SimErrorCode::kOk);
        ASSERT_EQ(jolt.RegisterProxy(MakeStaticWallObb(wall, 0, {0.2f, 5.0f, 2.0f}),
                                     Transform3f{{2.0f, 0.0f, 1.0f}, Quatf::Identity()}),
                  SimErrorCode::kOk);

        const RationalTime t0 = RationalTime::FromMilliseconds(0);
        const RationalTime t1 = RationalTime::FromMilliseconds(200);
        MotionSegment seg = MakeLinearSegment(npc, t0, t1, {0.0f, 0.0f, 1.0f}, {4.0f, 0.0f, 1.0f});

        SolveResult res = jolt.StepInterval(1, {seg}, t1);
        ASSERT_EQ(res.status, SimErrorCode::kOk) << res.error;
        EXPECT_FALSE(res.events.empty());
        const auto* p = FindProposed(res, npc);
        ASSERT_NE(p, nullptr);
        EXPECT_FALSE(p->has_velocity_discontinuity);
        EXPECT_NEAR(p->velocity.x, 20.0f, 1e-3f);
        EXPECT_NEAR(p->pose.translation.x, 4.0f, 1e-2f);
    }

    // B. Scripted kinematic vs scripted kinematic in Jolt: neither body deflected.
    {
        JoltPhysicsBackend jolt;
        const EntityId npc_a{820, 1};
        const EntityId npc_b{821, 1};

        CollisionProxy pa = MakeVehicleObb(npc_a, 0, {1.0f, 0.9f, 0.7f}, 1500.0f);
        pa.SetScriptedKinematic(true);
        CollisionProxy pb = MakeVehicleObb(npc_b, 0, {1.0f, 0.9f, 0.7f}, 1500.0f);
        pb.SetScriptedKinematic(true);
        ASSERT_EQ(jolt.RegisterProxy(pa), SimErrorCode::kOk);
        ASSERT_EQ(jolt.RegisterProxy(pb), SimErrorCode::kOk);

        const RationalTime t0 = RationalTime::FromMilliseconds(0);
        const RationalTime t1 = RationalTime::FromMilliseconds(200);
        MotionSegment seg_a = MakeLinearSegment(npc_a, t0, t1, {0.0f, 0.0f, 1.0f}, {4.0f, 0.0f, 1.0f});
        MotionSegment seg_b = MakeLinearSegment(npc_b, t0, t1, {4.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f});

        SolveResult res = jolt.StepInterval(1, {seg_a, seg_b}, t1);
        ASSERT_EQ(res.status, SimErrorCode::kOk) << res.error;
        EXPECT_FALSE(res.events.empty());
        const auto* out_a = FindProposed(res, npc_a);
        const auto* out_b = FindProposed(res, npc_b);
        ASSERT_NE(out_a, nullptr);
        ASSERT_NE(out_b, nullptr);
        EXPECT_FALSE(out_a->has_velocity_discontinuity);
        EXPECT_FALSE(out_b->has_velocity_discontinuity);
        EXPECT_NEAR(out_a->velocity.x, 20.0f, 1e-3f);
        EXPECT_NEAR(out_b->velocity.x, -20.0f, 1e-3f);
        EXPECT_NEAR(out_a->pose.translation.x, 4.0f, 1e-2f);
        EXPECT_NEAR(out_b->pose.translation.x, 0.0f, 1e-2f);
    }

    // C. Head-on dynamic-vs-dynamic DetectOnly reports world-space contact_point at toi_s
    //    (shifted by +disp_b * f rather than left in body B's start frame).
    {
        JoltPhysicsBackend jolt;
        const EntityId car_a{830, 1};
        const EntityId car_b{831, 1};
        ASSERT_EQ(jolt.RegisterProxy(MakeVehicleObb(car_a, 0, {1.0f, 0.9f, 0.7f}, 1500.0f)), SimErrorCode::kOk);
        ASSERT_EQ(jolt.RegisterProxy(MakeVehicleObb(car_b, 0, {1.0f, 0.9f, 0.7f}, 1500.0f)), SimErrorCode::kOk);
        jolt.SetEntityPairPolicy(car_a, car_b, CollisionPolicy::kDetectOnly);

        const RationalTime t0 = RationalTime::FromMilliseconds(0);
        const RationalTime t1 = RationalTime::FromMilliseconds(80);
        // Gap = 3.0 m, closing = 60 m/s => TOI = 0.05 s; world contact point at TOI is x = 2.5 m
        // (body B's start face was at x = 4.0 m).
        MotionSegment seg_a = MakeLinearSegment(car_a, t0, t1, {0.0f, 0.0f, 1.0f}, {2.4f, 0.0f, 1.0f});
        MotionSegment seg_b = MakeLinearSegment(car_b, t0, t1, {5.0f, 0.0f, 1.0f}, {2.6f, 0.0f, 1.0f});

        SolveResult res = jolt.StepInterval(1, {seg_a, seg_b}, t1);
        ASSERT_EQ(res.status, SimErrorCode::kOk) << res.error;
        ASSERT_FALSE(res.events.empty());
        EXPECT_NEAR(res.events[0].toi_s, 0.05, 2.5e-3);
        EXPECT_FALSE(res.events[0].impulse_ns.has_value());
        EXPECT_NEAR(res.events[0].contact_point.x, 2.5f, 0.05f)
            << "DetectOnly contact_point must be in world space at toi_s (2.5 m), not body B start frame (4.0 m)";
    }

    // D. Fast thin-body pass-through DetectOnly (caught solely by relative swept CastShape).
    {
        JoltPhysicsBackend jolt;
        const EntityId fast_a{840, 1};
        const EntityId fast_b{841, 1};
        ASSERT_EQ(jolt.RegisterProxy(MakeVehicleObb(fast_a, 0, {0.1f, 0.5f, 0.5f}, 100.0f)), SimErrorCode::kOk);
        ASSERT_EQ(jolt.RegisterProxy(MakeVehicleObb(fast_b, 0, {0.1f, 0.5f, 0.5f}, 100.0f)), SimErrorCode::kOk);
        jolt.SetEntityPairPolicy(fast_a, fast_b, CollisionPolicy::kDetectOnly);

        const RationalTime t0 = RationalTime::FromMilliseconds(0);
        const RationalTime t1 = RationalTime::FromMilliseconds(100);
        // Gap = 3.8 m, closing = 80 m/s => TOI = 0.0475 s; symmetric meeting plane is x = 2.0 m.
        MotionSegment seg_a = MakeLinearSegment(fast_a, t0, t1, {0.0f, 0.0f, 1.0f}, {4.0f, 0.0f, 1.0f});
        MotionSegment seg_b = MakeLinearSegment(fast_b, t0, t1, {4.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f});

        SolveResult res = jolt.StepInterval(1, {seg_a, seg_b}, t1);
        ASSERT_EQ(res.status, SimErrorCode::kOk) << res.error;
        ASSERT_FALSE(res.events.empty());
        EXPECT_NEAR(res.events[0].toi_s, 0.0475, 2.5e-3);
        EXPECT_FALSE(res.events[0].impulse_ns.has_value());
        EXPECT_NEAR(res.events[0].contact_point.x, 2.0f, 0.05f);
    }
}



