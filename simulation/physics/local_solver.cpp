#include "simulation/physics/local_solver.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace gs {

namespace {

// Transform a local diagonal inverse inertia vector into world space: R * diag(inv_I) * R^T * v.
Vec3f ApplyWorldInvInertia(const Quatf& rot, const Vec3f& inv_i_local, const Vec3f& vec_world) {
    Quatf inv_r = rot.Normalized().Conjugate();
    Vec3f v_local = inv_r.Rotate(vec_world);
    Vec3f scaled{v_local.x * inv_i_local.x,
                 v_local.y * inv_i_local.y,
                 v_local.z * inv_i_local.z};
    return rot.Normalized().Rotate(scaled);
}

// Convert double seconds to nearest RationalTime (nanosecond resolution for scheduler registration).
RationalTime SecondsDoubleToRationalTime(double s) {
    int64_t ns = static_cast<int64_t>(std::llround(s * 1e9));
    return RationalTime::FromNanoseconds(ns);
}

struct DisjointSet {
    std::vector<size_t> parent;

    explicit DisjointSet(size_t n) : parent(n) {
        std::iota(parent.begin(), parent.end(), 0);
    }

    size_t Find(size_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }

    void Unite(size_t a, size_t b) {
        size_t ra = Find(a);
        size_t rb = Find(b);
        if (ra != rb) {
            if (ra < rb) parent[rb] = ra;
            else parent[ra] = rb;
        }
    }
};

struct WorkingBody {
    EntityId entity{};
    MotionSegment current_seg{};
    Transform3f pose{};
    Vec3f velocity{};
    Vec3f angular_velocity{};
    float inv_mass = 0.0f;
    Vec3f inv_inertia{};
    double current_time_s = 0.0;
    double end_time_s = 0.0;
    bool is_static = false;
    bool modified_by_response = false;
    bool has_velocity_discontinuity = false;
};

struct DetectedHit {
    CandidatePair pair{};
    CcdResult ccd{};
    const CollisionProxy* proxy_a = nullptr;
    const CollisionProxy* proxy_b = nullptr;
    bool a_is_dynamic = false;
    bool b_is_dynamic = false;
};

}  // namespace

// ------------------------- CollisionEventManager -------------------------

RawContactObservation CollisionEventManager::CanonicalizeObservation(
    const RawContactObservation& obs) {
    if (obs.proxy_b.entity < obs.proxy_a.entity ||
        (obs.proxy_b.entity == obs.proxy_a.entity && obs.proxy_b.part_id < obs.proxy_a.part_id)) {
        RawContactObservation flipped = obs;
        flipped.proxy_a = obs.proxy_b;
        flipped.proxy_b = obs.proxy_a;
        flipped.normal_a_to_b = -obs.normal_a_to_b;
        flipped.material_a = obs.material_b;
        flipped.material_b = obs.material_a;
        return flipped;
    }
    return obs;
}

std::vector<CollisionEvent> CollisionEventManager::ProcessStepContacts(
    RunBatchId run_batch,
    RationalTime commit_time,
    const std::vector<RawContactObservation>& observations) {
    // Group canonicalized observations by canonical EntityPairKey.
    struct PairBucket {
        std::set<std::pair<uint32_t, uint32_t>> active_parts;
        std::vector<RawContactObservation> all_obs;
        std::vector<RawContactObservation> pass_through_obs;
    };

    std::map<EntityPairKey, PairBucket> buckets;
    for (const auto& raw : observations) {
        RawContactObservation c = CanonicalizeObservation(raw);
        if (c.proxy_a.entity == c.proxy_b.entity) continue;
        EntityPairKey ep = EntityPairKey::Make(c.proxy_a.entity, c.proxy_b.entity);
        PairBucket& b = buckets[ep];
        b.all_obs.push_back(c);
        if (c.is_pass_through) {
            b.pass_through_obs.push_back(c);
        } else {
            b.active_parts.insert({c.proxy_a.part_id, c.proxy_b.part_id});
        }
    }

    std::vector<CollisionEvent> events;
    std::set<EventDedupKey> emitted_keys;

    auto emit_unique = [&](const CollisionEvent& ev) {
        EventDedupKey dk{
            ev.run_batch,
            EntityPairKey::Make(ev.entity_a, ev.entity_b),
            ev.contact_seq,
            ev.phase,
        };
        if (emitted_keys.insert(dk).second) {
            events.push_back(ev);
        }
    };

    auto make_event = [&](const RawContactObservation& obs,
                          uint64_t seq,
                          CollisionPhase phase,
                          double time_s) -> CollisionEvent {
        CollisionEvent ev{};
        ev.run_batch = run_batch;
        ev.entity_a = obs.proxy_a.entity;
        ev.entity_b = obs.proxy_b.entity;
        ev.part_a = obs.proxy_a.part_id;
        ev.part_b = obs.proxy_b.part_id;
        ev.contact_seq = seq;
        ev.phase = phase;
        ev.contact_point = obs.contact_point;
        ev.normal_a_to_b = obs.normal_a_to_b;
        ev.relative_normal_vel = obs.relative_normal_vel;
        ev.material_a = obs.material_a;
        ev.material_b = obs.material_b;
        ev.toi_s = time_s;
        ev.commit_time = commit_time;
        ev.ccd_exact = obs.ccd_exact;
        ev.impulse_ns = obs.impulse_ns;
        return ev;
    };

    // 1. Handle pairs that have observations in this step (sorted deterministically by EntityPairKey).
    for (auto& kv : buckets) {
        const EntityPairKey& ep = kv.first;
        PairBucket& bucket = kv.second;

        // Deterministic sort of observations inside bucket by (toi_s, part_a, part_b).
        std::sort(bucket.all_obs.begin(), bucket.all_obs.end(),
                  [](const RawContactObservation& lhs, const RawContactObservation& rhs) {
                      if (lhs.toi_s != rhs.toi_s) return lhs.toi_s < rhs.toi_s;
                      if (lhs.proxy_a.part_id != rhs.proxy_a.part_id)
                          return lhs.proxy_a.part_id < rhs.proxy_a.part_id;
                      return lhs.proxy_b.part_id < rhs.proxy_b.part_id;
                  });

        const RawContactObservation& primary = bucket.all_obs.front();
        // Aggregate total impulse across all part contacts for this pair if any impulse was applied.
        std::optional<float> agg_impulse;
        for (const auto& o : bucket.all_obs) {
            if (o.impulse_ns.has_value()) {
                agg_impulse = agg_impulse.value_or(0.0f) + *o.impulse_ns;
            }
        }
        RawContactObservation rep = primary;
        rep.impulse_ns = agg_impulse;

        auto act_it = active_contacts_.find(ep);
        const bool was_active = (act_it != active_contacts_.end());
        const bool remains_active = !bucket.active_parts.empty();

        if (!was_active) {
            uint64_t seq = next_contact_seq_++;
            CollisionEvent begin_ev = make_event(rep, seq, CollisionPhase::kBegin, rep.toi_s);
            emit_unique(begin_ev);

            if (remains_active) {
                ActiveObjectContact ac;
                ac.contact_seq = seq;
                ac.active_part_pairs = bucket.active_parts;
                ac.last_event = begin_ev;
                active_contacts_[ep] = std::move(ac);
            } else {
                // Full pass-through within this step (DetectOnly): emit End at latest exit_time_s.
                double exit_t = rep.toi_s;
                for (const auto& pt : bucket.pass_through_obs) {
                    if (pt.has_exit_time) {
                        exit_t = std::max(exit_t, pt.exit_time_s);
                    }
                }
                CollisionEvent end_ev = make_event(rep, seq, CollisionPhase::kEnd, exit_t);
                end_ev.impulse_ns = std::nullopt;
                emit_unique(end_ev);
            }
        } else {
            uint64_t seq = act_it->second.contact_seq;
            if (remains_active) {
                CollisionEvent stay_ev = make_event(rep, seq, CollisionPhase::kStay, rep.toi_s);
                emit_unique(stay_ev);
                act_it->second.active_part_pairs = bucket.active_parts;
                act_it->second.last_event = stay_ev;
            } else {
                // Last part exited during this step.
                double exit_t = rep.toi_s;
                for (const auto& pt : bucket.pass_through_obs) {
                    if (pt.has_exit_time) {
                        exit_t = std::max(exit_t, pt.exit_time_s);
                    }
                }
                CollisionEvent end_ev = make_event(rep, seq, CollisionPhase::kEnd, exit_t);
                end_ev.impulse_ns = std::nullopt;
                emit_unique(end_ev);
                active_contacts_.erase(act_it);
            }
        }
    }

    // 2. Emit End for previously active object pairs that have zero contacting parts in this step.
    for (auto it = active_contacts_.begin(); it != active_contacts_.end();) {
        if (buckets.find(it->first) == buckets.end()) {
            CollisionEvent end_ev = it->second.last_event;
            end_ev.run_batch = run_batch;
            end_ev.phase = CollisionPhase::kEnd;
            end_ev.commit_time = commit_time;
            end_ev.toi_s = commit_time.ToSecondsDouble();
            end_ev.impulse_ns = std::nullopt;
            emit_unique(end_ev);
            it = active_contacts_.erase(it);
        } else {
            ++it;
        }
    }

    // Final deterministic sort by (entity_a, entity_b, contact_seq, phase).
    std::sort(events.begin(), events.end(),
              [](const CollisionEvent& lhs, const CollisionEvent& rhs) {
                  if (lhs.entity_a != rhs.entity_a) return lhs.entity_a < rhs.entity_a;
                  if (lhs.entity_b != rhs.entity_b) return lhs.entity_b < rhs.entity_b;
                  if (lhs.contact_seq != rhs.contact_seq) return lhs.contact_seq < rhs.contact_seq;
                  return static_cast<uint8_t>(lhs.phase) < static_cast<uint8_t>(rhs.phase);
              });

    return events;
}

std::vector<CollisionEvent> CollisionEventManager::NotifyEntityDestroyed(
    RunBatchId run_batch,
    EntityId entity,
    RationalTime commit_time) {
    std::vector<CollisionEvent> closed;
    for (auto it = active_contacts_.begin(); it != active_contacts_.end();) {
        if (it->first.a == entity || it->first.b == entity) {
            CollisionEvent end_ev = it->second.last_event;
            end_ev.run_batch = run_batch;
            end_ev.phase = CollisionPhase::kEnd;
            end_ev.commit_time = commit_time;
            end_ev.toi_s = commit_time.ToSecondsDouble();
            end_ev.impulse_ns = std::nullopt;
            closed.push_back(end_ev);
            it = active_contacts_.erase(it);
        } else {
            ++it;
        }
    }
    return closed;
}

bool CollisionEventManager::IsPairActive(EntityId a, EntityId b) const {
    return active_contacts_.find(EntityPairKey::Make(a, b)) != active_contacts_.end();
}

std::vector<EntityPairKey> CollisionEventManager::ActiveEntityPairs() const {
    std::vector<EntityPairKey> pairs;
    pairs.reserve(active_contacts_.size());
    for (const auto& kv : active_contacts_) {
        pairs.push_back(kv.first);
    }
    return pairs;
}

void CollisionEventManager::Clear() {
    active_contacts_.clear();
    next_contact_seq_ = 1;
}

// ------------------------- CollisionSystem -------------------------

CollisionSystem::CollisionSystem(const SolverConfig& config, IMaterialDatabase* material_db)
    : config_(config),
      material_db_(material_db),
      static_bvh_(config.static_chunk_size_m),
      dynamic_hash_(config.broadphase_cell_size_m) {}

void CollisionSystem::RegisterProxy(const CollisionProxy& proxy,
                                    const Transform3f& static_world_pose) {
    registry_.RegisterOrUpdateProxy(proxy);
    if (proxy.is_static) {
        static_bvh_.InsertStaticProxy(proxy, static_world_pose);
    }
}

bool CollisionSystem::UnregisterProxy(const ProxyKey& key) {
    static_bvh_.RemoveStaticProxy(key);
    dynamic_hash_.Remove(key);
    for (auto it = checked_until_cache_.begin(); it != checked_until_cache_.end();) {
        if (it->first.a == key || it->first.b == key) {
            it = checked_until_cache_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = persistent_impulse_cache_.begin(); it != persistent_impulse_cache_.end();) {
        if (it->first.a == key || it->first.b == key) {
            it = persistent_impulse_cache_.erase(it);
        } else {
            ++it;
        }
    }
    return registry_.UnregisterProxy(key);
}

std::vector<CollisionEvent> CollisionSystem::DestroyEntity(RunBatchId run_batch,
                                                           EntityId entity,
                                                           RationalTime commit_time) {
    static_bvh_.RemoveStaticEntity(entity);
    registered_segments_.erase(entity);

    // Purge dynamic hash entries for this exact entity generation.
    auto proxies = registry_.FindProxiesForEntity(entity);
    for (const auto* p : proxies) {
        dynamic_hash_.Remove(p->Key());
    }
    registry_.UnregisterEntity(entity);

    // Invalidate caches referencing this entity generation.
    for (auto it = checked_until_cache_.begin(); it != checked_until_cache_.end();) {
        if (it->first.a.entity == entity || it->first.b.entity == entity) {
            it = checked_until_cache_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = persistent_impulse_cache_.begin(); it != persistent_impulse_cache_.end();) {
        if (it->first.a.entity == entity || it->first.b.entity == entity) {
            it = persistent_impulse_cache_.erase(it);
        } else {
            ++it;
        }
    }

    return event_manager_.NotifyEntityDestroyed(run_batch, entity, commit_time);
}

void CollisionSystem::RegisterMotionSegment(const MotionSegment& segment) {
    if (!segment.entity.IsValid()) return;
    registered_segments_[segment.entity] = segment;
    // Invalidate checked-until predictions involving this entity.
    for (auto it = checked_until_cache_.begin(); it != checked_until_cache_.end();) {
        if (it->first.a.entity == segment.entity || it->first.b.entity == segment.entity) {
            it = checked_until_cache_.erase(it);
        } else {
            ++it;
        }
    }
}

void CollisionSystem::ClearMotionSegments() {
    registered_segments_.clear();
    checked_until_cache_.clear();
}

void CollisionSystem::Reset() {
    registry_.Clear();
    static_bvh_.Clear();
    dynamic_hash_.Clear();
    event_manager_.Clear();
    registered_segments_.clear();
    checked_until_cache_.clear();
    persistent_impulse_cache_.clear();
}

CollisionSystem::ContactMaterialProps CollisionSystem::ResolveContactMaterial(
    MaterialHandle mat_a,
    MaterialHandle mat_b,
    const DynamicSurfaceState& surface) const {
    ContactMaterialProps out{config_.default_restitution, config_.default_dynamic_friction};
    if (!material_db_) {
        return out;
    }

    MaterialQuery q;
    q.domain = MaterialDomain::kContact;

    float e_a = config_.default_restitution;
    float e_b = config_.default_restitution;
    float mu_a = config_.default_dynamic_friction;
    float mu_b = config_.default_dynamic_friction;
    bool has_a = false;
    bool has_b = false;

    if (mat_a.IsValid()) {
        MaterialEvalResult ra = material_db_->Evaluate(mat_a, surface, q);
        if (ra.valid) {
            e_a = std::clamp(ra.restitution, 0.0f, 1.0f);
            mu_a = std::max(0.0f, ra.dynamic_friction);
            has_a = true;
        }
    }
    if (mat_b.IsValid()) {
        MaterialEvalResult rb = material_db_->Evaluate(mat_b, surface, q);
        if (rb.valid) {
            e_b = std::clamp(rb.restitution, 0.0f, 1.0f);
            mu_b = std::max(0.0f, rb.dynamic_friction);
            has_b = true;
        }
    }

    if (has_a && has_b) {
        out.restitution = std::max(e_a, e_b);
        out.friction = std::sqrt(mu_a * mu_b);
    } else if (has_a) {
        out.restitution = e_a;
        out.friction = mu_a;
    } else if (has_b) {
        out.restitution = e_b;
        out.friction = mu_b;
    }
    return out;
}

ReCheckSchedule CollisionSystem::ComputeEarliestRecheck() const {
    std::vector<MotionSegment> segs;
    segs.reserve(registered_segments_.size());
    for (const auto& kv : registered_segments_) {
        segs.push_back(kv.second);
    }
    return ComputeEarliestRecheck(segs);
}

ReCheckSchedule CollisionSystem::ComputeEarliestRecheck(
    const std::vector<MotionSegment>& segments) const {
    ReCheckSchedule sched{};

    // Canonicalize input segments by EntityId for strict determinism.
    std::map<EntityId, MotionSegment> seg_map;
    for (const auto& seg : segments) {
        if (seg.entity.IsValid()) {
            seg_map[seg.entity] = seg;
        }
    }

    DynamicSpatialHash local_hash(config_.broadphase_cell_size_m);
    for (const auto& kv : seg_map) {
        auto proxies = registry_.FindProxiesForEntity(kv.first);
        for (const auto* proxy : proxies) {
            if (proxy->is_static) continue;
            SweptAabbInfo swept = ComputeConservativeSweptAabb(*proxy, kv.second);
            local_hash.InsertOrUpdate(proxy->Key(), swept.aabb);
        }
    }

    std::vector<CandidatePair> pairs;
    BroadphaseError bp_err;
    if (!GenerateBroadphasePairs(registry_, local_hash, static_bvh_, pairs, &bp_err)) {
        sched.status = bp_err.code;
        sched.error = bp_err.message;
        return sched;
    }
    CanonicalizeAndSortPairs(pairs);
    sched.candidate_pairs = pairs;

    double earliest = std::numeric_limits<double>::infinity();
    for (const auto& pair : pairs) {
        const CollisionProxy* pa = registry_.FindProxy(pair.a);
        const CollisionProxy* pb = registry_.FindProxy(pair.b);
        if (!pa || !pb) continue;

        auto ita = seg_map.find(pair.a.entity);
        auto itb = seg_map.find(pair.b.entity);

        MotionSegment seg_a{};
        MotionSegment seg_b{};
        if (pa->is_static) {
            auto st_pose = static_bvh_.FindStaticPose(pair.a);
            if (!st_pose || itb == seg_map.end()) continue;
            seg_b = itb->second;
            seg_a = MakeStaticSegment(pair.a.entity, *st_pose, seg_b.t_start, seg_b.t_end);
        } else if (pb->is_static) {
            auto st_pose = static_bvh_.FindStaticPose(pair.b);
            if (!st_pose || ita == seg_map.end()) continue;
            seg_a = ita->second;
            seg_b = MakeStaticSegment(pair.b.entity, *st_pose, seg_a.t_start, seg_a.t_end);
        } else {
            if (ita == seg_map.end() || itb == seg_map.end()) continue;
            seg_a = ita->second;
            seg_b = itb->second;
        }

        auto lb = ComputeConservativeToiLowerBound(*pa, seg_a, *pb, seg_b);
        if (lb.has_value() && *lb < earliest) {
            earliest = *lb;
            sched.has_recheck = true;
        }
    }

    if (sched.has_recheck) {
        sched.earliest_conservative_toi_s = earliest;
        sched.earliest_recheck_time = SecondsDoubleToRationalTime(earliest);
    }
    return sched;
}

SolveResult CollisionSystem::CheckTeleportLanding(
    RunBatchId run_batch,
    EntityId entity,
    const Transform3f& landing_pose,
    RationalTime commit_time,
    const std::vector<MotionSegment>& other_segments,
    const DynamicSurfaceState& surface_state) {
    MotionSegment tp_seg{};
    tp_seg.entity = entity;
    tp_seg.t_start = commit_time;
    tp_seg.t_end = commit_time;
    tp_seg.pose_start = landing_pose;
    tp_seg.pose_end = landing_pose;
    tp_seg.is_breakpoint = true;

    std::vector<MotionSegment> combined;
    combined.reserve(other_segments.size() + 1);
    for (const auto& s : other_segments) {
        if (s.entity != entity) {
            combined.push_back(s);
        }
    }
    combined.push_back(tp_seg);

    // Note: CheckTeleportLanding only checks landing overlaps and records events/proposed pose;
    // it never sweeps across an intervening path.
    return StepSolve(run_batch, combined, commit_time, surface_state);
}

SolveResult CollisionSystem::StepSolve(RunBatchId run_batch,
                                       RationalTime commit_time,
                                       const DynamicSurfaceState& surface_state) {
    std::vector<MotionSegment> segs;
    segs.reserve(registered_segments_.size());
    for (const auto& kv : registered_segments_) {
        segs.push_back(kv.second);
    }
    return StepSolve(run_batch, segs, commit_time, surface_state);
}

SolveResult CollisionSystem::StepSolve(RunBatchId run_batch,
                                       const std::vector<MotionSegment>& segments,
                                       RationalTime commit_time,
                                       const DynamicSurfaceState& surface_state) {
    SolveResult result{};
    static_bvh_.RebuildDirtyChunks();

    // 1. Canonicalize all input segments into a map keyed by EntityId.
    // Input vector ordering is completely erased here, guaranteeing thread/order invariance.
    std::map<EntityId, WorkingBody> bodies;
    for (const auto& seg : segments) {
        if (!seg.entity.IsValid()) continue;
        auto proxies = registry_.FindProxiesForEntity(seg.entity);
        if (proxies.empty()) continue;

        WorkingBody wb{};
        wb.entity = seg.entity;
        wb.current_seg = seg;
        wb.current_time_s = seg.t_start.ToSecondsDouble();
        wb.end_time_s = seg.t_end.ToSecondsDouble();
        wb.pose = seg.is_breakpoint ? seg.pose_end : seg.pose_start;
        wb.velocity = EvaluateMotionSegmentVelocity(seg, wb.current_time_s);
        wb.angular_velocity = EvaluateMotionSegmentAngularVelocity(seg);

        // Aggregate mass / inertia from the primary dynamic proxy part on this entity.
        bool any_dynamic = false;
        float total_mass = 0.0f;
        Vec3f total_inertia{};
        for (const auto* p : proxies) {
            if (!p->is_static && p->shape_type != ShapeType::kTriggerZone) {
                any_dynamic = true;
                float im = p->EffectiveInvMass();
                if (im > 0.0f) {
                    total_mass += 1.0f / im;
                }
                total_inertia += p->inertia;
            }
        }
        wb.is_static = !any_dynamic;
        if (any_dynamic && total_mass > 0.0f) {
            wb.inv_mass = 1.0f / total_mass;
            wb.inv_inertia = {
                total_inertia.x > 1e-6f ? 1.0f / total_inertia.x : 0.0f,
                total_inertia.y > 1e-6f ? 1.0f / total_inertia.y : 0.0f,
                total_inertia.z > 1e-6f ? 1.0f / total_inertia.z : 0.0f,
            };
        } else {
            wb.inv_mass = 0.0f;
            wb.inv_inertia = {0.0f, 0.0f, 0.0f};
        }

        bodies[seg.entity] = wb;
    }

    // 2. Build dynamic spatial hash for all moving proxies.
    dynamic_hash_.Clear();
    auto update_entity_in_hash = [&](const WorkingBody& wb) {
        auto proxies = registry_.FindProxiesForEntity(wb.entity);
        for (const auto* p : proxies) {
            if (p->is_static) continue;
            SweptAabbInfo swept = ComputeConservativeSweptAabb(*p, wb.current_seg);
            dynamic_hash_.InsertOrUpdate(p->Key(), swept.aabb);
        }
    };
    for (const auto& kv : bodies) {
        update_entity_in_hash(kv.second);
    }

    // Reset per-step separated-interval cache (repopulated and reused across substeps of this step).
    checked_until_cache_.clear();

    const double commit_time_s = commit_time.ToSecondsDouble();
    std::vector<RawContactObservation> all_observations;
    std::set<ProxyPairKey> recorded_detect_only_pairs;
    std::set<ProxyPairKey> recorded_resting_pairs;
    double last_solved_toi = -std::numeric_limits<double>::infinity();
    uint32_t consecutive_zero_time = 0;
    uint32_t next_island_id = 1;

    auto emit_resting_observations = [&](const std::vector<DetectedHit>& resting) {
        for (const auto& rc : resting) {
            ProxyPairKey ppk = ProxyPairKey::Make(rc.pair.a, rc.pair.b);
            if (!recorded_resting_pairs.insert(ppk).second) continue;
            RawContactObservation obs{};
            obs.proxy_a = rc.pair.a;
            obs.proxy_b = rc.pair.b;
            obs.contact_point = rc.ccd.contact.contact_point;
            obs.normal_a_to_b = rc.ccd.contact.normal_a_to_b;
            Vec3f va_rc = rc.a_is_dynamic
                              ? EvaluateMotionSegmentVelocity(
                                    bodies[rc.pair.a.entity].current_seg, rc.ccd.toi_s)
                              : Vec3f{};
            Vec3f vb_rc = rc.b_is_dynamic
                              ? EvaluateMotionSegmentVelocity(
                                    bodies[rc.pair.b.entity].current_seg, rc.ccd.toi_s)
                              : Vec3f{};
            obs.relative_normal_vel = (vb_rc - va_rc).Dot(rc.ccd.contact.normal_a_to_b);
            obs.material_a = rc.proxy_a->material;
            obs.material_b = rc.proxy_b->material;
            obs.toi_s = rc.ccd.toi_s;
            obs.ccd_exact = rc.ccd.ccd_exact;
            obs.impulse_ns = 0.0f;
            all_observations.push_back(obs);
        }
    };

    // 3. Iterative TOI substepping & local solver island loop.
    for (uint32_t substep = 0; substep < config_.max_substeps; ++substep) {
        std::vector<CandidatePair> pairs;
        BroadphaseError bp_err;
        if (!GenerateBroadphasePairs(registry_, dynamic_hash_, static_bvh_, pairs, &bp_err)) {
            result.status = bp_err.code;
            result.error = bp_err.message;
            return result;
        }
        CanonicalizeAndSortPairs(pairs);

        std::vector<DetectedHit> active_impacts;
        std::vector<DetectedHit> resting_contacts;

        for (const auto& pair : pairs) {
            const CollisionProxy* pa = registry_.FindProxy(pair.a);
            const CollisionProxy* pb = registry_.FindProxy(pair.b);
            if (!pa || !pb) continue;

            auto ita = bodies.find(pair.a.entity);
            auto itb = bodies.find(pair.b.entity);

            MotionSegment seg_a{};
            MotionSegment seg_b{};
            bool dyn_a = false;
            bool dyn_b = false;

            if (pa->is_static) {
                auto st_pose = static_bvh_.FindStaticPose(pair.a);
                if (!st_pose || itb == bodies.end()) continue;
                seg_b = itb->second.current_seg;
                seg_a = MakeStaticSegment(pair.a.entity, *st_pose, seg_b.t_start, seg_b.t_end);
                dyn_b = true;
            } else if (pb->is_static) {
                auto st_pose = static_bvh_.FindStaticPose(pair.b);
                if (!st_pose || ita == bodies.end()) continue;
                seg_a = ita->second.current_seg;
                seg_b = MakeStaticSegment(pair.b.entity, *st_pose, seg_a.t_start, seg_a.t_end);
                dyn_a = true;
            } else {
                if (ita == bodies.end() || itb == bodies.end()) continue;
                seg_a = ita->second.current_seg;
                seg_b = itb->second.current_seg;
                dyn_a = true;
                dyn_b = true;
            }

            // Skip pairs already proven separated across their full shared interval in an earlier substep.
            ProxyPairKey ppk = ProxyPairKey::Make(pair.a, pair.b);
            auto shared_interval = IntersectMotionIntervals(seg_a, seg_b);
            if (shared_interval.has_value()) {
                double interval_end_s = shared_interval->t_end.ToSecondsDouble();
                auto cit = checked_until_cache_.find(ppk);
                if (cit != checked_until_cache_.end() && cit->second >= interval_end_s - 1e-9) {
                    continue;
                }
            }

            ++result.total_ccd_queries;
            CcdResult ccd = SolveCcdToi(*pa, seg_a, *pb, seg_b, config_.ccd);
            result.total_narrowphase_checks += std::max<uint32_t>(1u, ccd.iterations);

            if (ccd.status == CcdStatus::kNonConvergent) {
                result.status = SimErrorCode::kInvalidState;
                result.error = ccd.error;
                return result;
            }
            if (!ccd.HasContact()) {
                if (ccd.status == CcdStatus::kSeparated && shared_interval.has_value()) {
                    checked_until_cache_[ppk] = shared_interval->t_end.ToSecondsDouble();
                }
                continue;
            }

            // Do not prematurely resolve contacts occurring strictly after commit_time.
            if (shared_interval.has_value() && shared_interval->t_start <= commit_time &&
                ccd.toi_s > commit_time_s + 1e-9) {
                continue;
            }

            // Compute relative normal velocity at TOI: (vb - va) . normal_a_to_b.
            Vec3f va_toi = EvaluateMotionSegmentVelocity(seg_a, ccd.toi_s);
            Vec3f vb_toi = EvaluateMotionSegmentVelocity(seg_b, ccd.toi_s);
            float rel_vn = (vb_toi - va_toi).Dot(ccd.contact.normal_a_to_b);

            if (pair.policy == CollisionPolicy::kDetectOnly) {
                if (recorded_detect_only_pairs.insert(ppk).second) {
                    RawContactObservation obs{};
                    obs.proxy_a = pair.a;
                    obs.proxy_b = pair.b;
                    obs.contact_point = ccd.contact.contact_point;
                    obs.normal_a_to_b = ccd.contact.normal_a_to_b;
                    obs.relative_normal_vel = rel_vn;
                    obs.material_a = pa->material;
                    obs.material_b = pb->material;
                    obs.toi_s = ccd.toi_s;
                    obs.exit_time_s = ccd.exit_time_s;
                    obs.has_exit_time = ccd.has_exit_time;
                    obs.ccd_exact = ccd.ccd_exact;
                    obs.impulse_ns = std::nullopt;  // DetectOnly / TriggerZone NEVER emits impulse.

                    // Detect if this DetectOnly contact fully exited before the end of the shared interval.
                    double t_end_s = shared_interval ? shared_interval->t_end.ToSecondsDouble() : ccd.toi_s;
                    if (shared_interval && shared_interval->t_start <= commit_time) {
                        t_end_s = std::min(t_end_s, commit_time_s);
                    }
                    if (ccd.has_exit_time && ccd.exit_time_s < t_end_s - 1e-7) {
                        obs.is_pass_through = true;
                    }
                    all_observations.push_back(obs);
                }
                continue;
            }

            // Teleport / breakpoint landing overlap: report contact event without impulse bounce.
            if (seg_a.is_breakpoint || seg_b.is_breakpoint) {
                if (recorded_detect_only_pairs.insert(ppk).second) {
                    RawContactObservation obs{};
                    obs.proxy_a = pair.a;
                    obs.proxy_b = pair.b;
                    obs.contact_point = ccd.contact.contact_point;
                    obs.normal_a_to_b = ccd.contact.normal_a_to_b;
                    obs.relative_normal_vel = rel_vn;
                    obs.material_a = pa->material;
                    obs.material_b = pb->material;
                    obs.toi_s = ccd.toi_s;
                    obs.ccd_exact = ccd.ccd_exact;
                    obs.impulse_ns = std::nullopt;
                    all_observations.push_back(obs);
                }
                continue;
            }

            // Response hit (OneWayResponse or TwoWayResponse).
            double t_interval_start = std::max(seg_a.t_start.ToSecondsDouble(),
                                               seg_b.t_start.ToSecondsDouble());
            bool at_start = (ccd.toi_s <= t_interval_start + 1e-9);
            bool shallow = (ccd.contact.penetration_depth <= config_.penetration_slop_m);

            if (at_start && shallow && rel_vn > 1e-4f) {
                // Strictly separating zero-penetration boundary contact from prior substep: skip.
                continue;
            }
            if (at_start && shallow && std::abs(rel_vn) <= 1e-4f) {
                // Resting contact: does not trigger a substep on its own, but participates if
                // connected to an active impact at the same TOI (e.g., 3-car simultaneous pileup)
                // and is preserved in all_observations to maintain kStay lifecycle.
                resting_contacts.push_back({pair, ccd, pa, pb, dyn_a, dyn_b});
                continue;
            }

            active_impacts.push_back({pair, ccd, pa, pb, dyn_a, dyn_b});
        }

        if (active_impacts.empty()) {
            // Preserve resting contacts as kStay observations so resting bodies never emit spurious kEnd.
            emit_resting_observations(resting_contacts);
            break;
        }

        // Find earliest TOI across all active response impacts.
        double toi_min = std::numeric_limits<double>::infinity();
        for (const auto& h : active_impacts) {
            if (h.ccd.toi_s < toi_min) {
                toi_min = h.ccd.toi_s;
            }
        }

        // Enforce zero-time iteration cap to prevent infinite chattering at the same timestamp.
        if (toi_min <= last_solved_toi + 1e-9) {
            ++consecutive_zero_time;
            ++result.zero_time_iterations;
            if (consecutive_zero_time > config_.max_zero_time_iterations) {
                result.hit_zero_time_cap = true;
                emit_resting_observations(resting_contacts);
                break;
            }
        } else {
            consecutive_zero_time = 0;
        }
        last_solved_toi = toi_min;
        ++result.total_substeps;

        // Collect all active impacts within toi_batch_tolerance_s of toi_min in deterministic order.
        std::vector<DetectedHit> batch_hits;
        std::set<EntityId> batch_entity_set;
        for (const auto& h : active_impacts) {
            if (h.ccd.toi_s <= toi_min + config_.toi_batch_tolerance_s) {
                batch_hits.push_back(h);
                if (h.a_is_dynamic) batch_entity_set.insert(h.pair.a.entity);
                if (h.b_is_dynamic) batch_entity_set.insert(h.pair.b.entity);
            }
        }

        // Transitively pull in resting contacts at toi_min connected to active impact entities.
        std::vector<bool> resting_added(resting_contacts.size(), false);
        bool expanded = true;
        while (expanded) {
            expanded = false;
            for (size_t i = 0; i < resting_contacts.size(); ++i) {
                if (resting_added[i]) continue;
                const auto& r = resting_contacts[i];
                if (r.ccd.toi_s > toi_min + config_.toi_batch_tolerance_s) continue;
                bool touches_a = r.a_is_dynamic && batch_entity_set.count(r.pair.a.entity) > 0;
                bool touches_b = r.b_is_dynamic && batch_entity_set.count(r.pair.b.entity) > 0;
                if (touches_a || touches_b) {
                    resting_added[i] = true;
                    batch_hits.push_back(r);
                    if (r.a_is_dynamic) batch_entity_set.insert(r.pair.a.entity);
                    if (r.b_is_dynamic) batch_entity_set.insert(r.pair.b.entity);
                    expanded = true;
                }
            }
        }
        std::sort(batch_hits.begin(), batch_hits.end(),
                  [](const DetectedHit& lhs, const DetectedHit& rhs) {
                      return lhs.pair < rhs.pair;
                  });

        // Build deterministic connected components (local solver islands) over dynamic entities
        // participating in this TOI batch.
        std::vector<EntityId> batch_dyn_entities;
        for (const auto& h : batch_hits) {
            if (h.a_is_dynamic && !bodies[h.pair.a.entity].is_static) {
                batch_dyn_entities.push_back(h.pair.a.entity);
            }
            if (h.b_is_dynamic && !bodies[h.pair.b.entity].is_static) {
                batch_dyn_entities.push_back(h.pair.b.entity);
            }
        }
        std::sort(batch_dyn_entities.begin(), batch_dyn_entities.end());
        batch_dyn_entities.erase(
            std::unique(batch_dyn_entities.begin(), batch_dyn_entities.end()),
            batch_dyn_entities.end());

        std::map<EntityId, size_t> entity_to_idx;
        for (size_t i = 0; i < batch_dyn_entities.size(); ++i) {
            entity_to_idx[batch_dyn_entities[i]] = i;
        }

        // Unite both bodies for dynamic-dynamic TwoWayResponse AND OneWayResponse contacts
        // so both bodies advance to toi_min together and pose/vel/lever-arm are never stale.
        DisjointSet dsu(batch_dyn_entities.size());
        for (const auto& h : batch_hits) {
            auto ia = entity_to_idx.find(h.pair.a.entity);
            auto ib = entity_to_idx.find(h.pair.b.entity);
            if (ia != entity_to_idx.end() && ib != entity_to_idx.end() &&
                (h.pair.policy == CollisionPolicy::kTwoWayResponse ||
                 h.pair.policy == CollisionPolicy::kOneWayResponse)) {
                dsu.Unite(ia->second, ib->second);
            }
        }

        // Partition batch contacts into deterministic islands keyed by root index.
        std::map<size_t, std::vector<size_t>> island_entities_map;
        for (size_t i = 0; i < batch_dyn_entities.size(); ++i) {
            island_entities_map[dsu.Find(i)].push_back(i);
        }

        std::map<size_t, std::vector<size_t>> island_contacts_map;
        for (size_t hi = 0; hi < batch_hits.size(); ++hi) {
            const auto& h = batch_hits[hi];
            auto ia = entity_to_idx.find(h.pair.a.entity);
            auto ib = entity_to_idx.find(h.pair.b.entity);
            if (ia != entity_to_idx.end()) {
                island_contacts_map[dsu.Find(ia->second)].push_back(hi);
            } else if (ib != entity_to_idx.end()) {
                island_contacts_map[dsu.Find(ib->second)].push_back(hi);
            }
        }

        // Solve each island independently and deterministically.
        std::set<EntityId> affected_entities;

        for (const auto& ikv : island_entities_map) {
            const size_t root = ikv.first;
            const auto& ent_indices = ikv.second;
            auto cit = island_contacts_map.find(root);
            if (cit == island_contacts_map.end() || cit->second.empty()) continue;
            const auto& contact_indices = cit->second;

            // Advance all dynamic entities in this island to toi_min so pos/vel/r are exact.
            for (size_t idx : ent_indices) {
                EntityId eid = batch_dyn_entities[idx];
                WorkingBody& wb = bodies[eid];
                wb.pose = EvaluateMotionSegmentPose(wb.current_seg, toi_min);
                wb.velocity = EvaluateMotionSegmentVelocity(wb.current_seg, toi_min);
                wb.angular_velocity = EvaluateMotionSegmentAngularVelocity(wb.current_seg);
                wb.current_time_s = toi_min;
            }

            // Prepare contact solver constraints for this island.
            struct ContactConstraint {
                size_t hit_idx = 0;
                EntityId ent_a{};
                EntityId ent_b{};
                bool a_movable = false;
                bool b_movable = false;
                Vec3f contact_point{};
                Vec3f normal{};  // A -> B
                Vec3f r_a{};
                Vec3f r_b{};
                float inv_m_a = 0.0f;
                float inv_m_b = 0.0f;
                Vec3f inv_i_a{};
                Vec3f inv_i_b{};
                Quatf rot_a = Quatf::Identity();
                Quatf rot_b = Quatf::Identity();
                float k_normal = 0.0f;
                float target_vn = 0.0f;
                float initial_vn = 0.0f;
                float friction = 0.6f;
                float pen_depth = 0.0f;
                float accum_jn = 0.0f;
                Vec3f accum_jt_vec{};
            };

            std::vector<ContactConstraint> constraints;
            constraints.reserve(contact_indices.size());
            std::set<EntityId> island_movable_entities;

            for (size_t hi : contact_indices) {
                const DetectedHit& h = batch_hits[hi];
                ContactConstraint cc{};
                cc.hit_idx = hi;
                cc.ent_a = h.pair.a.entity;
                cc.ent_b = h.pair.b.entity;
                cc.contact_point = h.ccd.contact.contact_point;
                cc.normal = h.ccd.contact.normal_a_to_b;
                cc.pen_depth = h.ccd.contact.penetration_depth;

                const bool dyn_a = h.a_is_dynamic && !bodies[cc.ent_a].is_static &&
                                   bodies[cc.ent_a].inv_mass > 0.0f;
                const bool dyn_b = h.b_is_dynamic && !bodies[cc.ent_b].is_static &&
                                   bodies[cc.ent_b].inv_mass > 0.0f;
                const bool role_a = dyn_a && h.proxy_a->IsMovable();
                const bool role_b = dyn_b && h.proxy_b->IsMovable();

                if (h.pair.policy == CollisionPolicy::kTwoWayResponse) {
                    cc.a_movable = role_a;
                    cc.b_movable = role_b;
                } else if (h.pair.policy == CollisionPolicy::kOneWayResponse) {
                    // Select movable body strictly by role (dynamic movable vs static/scripted kinematic),
                    // independent of EntityId ordering (a < b vs a > b).
                    if (role_a && !role_b) {
                        cc.a_movable = true;
                        cc.b_movable = false;
                    } else if (!role_a && role_b) {
                        cc.a_movable = false;
                        cc.b_movable = true;
                    } else if (role_a && role_b) {
                        // Both are explicitly dynamic movable under OneWayResponse:
                        // heavier body resists, lighter yields (mass-based, ID-order invariant).
                        const float mass_a = 1.0f / bodies[cc.ent_a].inv_mass;
                        const float mass_b = 1.0f / bodies[cc.ent_b].inv_mass;
                        if (std::abs(mass_a - mass_b) > 1e-3f) {
                            cc.a_movable = (mass_a < mass_b);
                            cc.b_movable = !cc.a_movable;
                        } else {
                            cc.a_movable = true;
                            cc.b_movable = false;
                        }
                    } else {
                        cc.a_movable = false;
                        cc.b_movable = false;
                    }
                }

                if (cc.a_movable) island_movable_entities.insert(cc.ent_a);
                if (cc.b_movable) island_movable_entities.insert(cc.ent_b);

                Vec3f pos_a{}, vel_a{}, w_a{};
                if (h.a_is_dynamic) {
                    const WorkingBody& wa = bodies[cc.ent_a];
                    pos_a = wa.pose.translation;
                    cc.rot_a = wa.pose.rotation;
                    vel_a = wa.velocity;
                    w_a = wa.angular_velocity;
                    if (cc.a_movable) {
                        cc.inv_m_a = wa.inv_mass;
                        cc.inv_i_a = wa.inv_inertia;
                    }
                } else {
                    auto st_p = static_bvh_.FindStaticPose(h.pair.a);
                    pos_a = st_p ? st_p->translation : cc.contact_point;
                    cc.rot_a = st_p ? st_p->rotation : Quatf::Identity();
                }

                Vec3f pos_b{}, vel_b{}, w_b{};
                if (h.b_is_dynamic) {
                    const WorkingBody& wb = bodies[cc.ent_b];
                    pos_b = wb.pose.translation;
                    cc.rot_b = wb.pose.rotation;
                    vel_b = wb.velocity;
                    w_b = wb.angular_velocity;
                    if (cc.b_movable) {
                        cc.inv_m_b = wb.inv_mass;
                        cc.inv_i_b = wb.inv_inertia;
                    }
                } else {
                    auto st_p = static_bvh_.FindStaticPose(h.pair.b);
                    pos_b = st_p ? st_p->translation : cc.contact_point;
                    cc.rot_b = st_p ? st_p->rotation : Quatf::Identity();
                }

                cc.r_a = cc.contact_point - pos_a;
                cc.r_b = cc.contact_point - pos_b;

                Vec3f ra_x_n = cc.r_a.Cross(cc.normal);
                Vec3f rb_x_n = cc.r_b.Cross(cc.normal);
                Vec3f ang_a = ApplyWorldInvInertia(cc.rot_a, cc.inv_i_a, ra_x_n).Cross(cc.r_a);
                Vec3f ang_b = ApplyWorldInvInertia(cc.rot_b, cc.inv_i_b, rb_x_n).Cross(cc.r_b);
                cc.k_normal = cc.inv_m_a + cc.inv_m_b + (ang_a + ang_b).Dot(cc.normal);

                Vec3f v_pa = vel_a + w_a.Cross(cc.r_a);
                Vec3f v_pb = vel_b + w_b.Cross(cc.r_b);
                cc.initial_vn = (v_pb - v_pa).Dot(cc.normal);

                ContactMaterialProps mat = ResolveContactMaterial(
                    h.proxy_a->material, h.proxy_b->material, surface_state);
                cc.friction = mat.friction;
                if (cc.initial_vn < -config_.restitution_velocity_threshold_mps) {
                    cc.target_vn = -mat.restitution * cc.initial_vn;
                } else {
                    cc.target_vn = 0.0f;
                }

                // Warm-start ONLY small persistent resting contacts with aligned normal
                // (never inject one-shot TOI impact impulses from prior steps into PGS iter 0).
                if (cc.k_normal > 1e-12f && std::abs(cc.initial_vn) < 1e-4f && cc.target_vn == 0.0f) {
                    ProxyPairKey ppk = ProxyPairKey::Make(h.pair.a, h.pair.b);
                    auto pit = persistent_impulse_cache_.find(ppk);
                    if (pit != persistent_impulse_cache_.end() &&
                        pit->second.is_resting &&
                        pit->second.normal_impulse > 1e-6f &&
                        pit->second.normal_a_to_b.Dot(cc.normal) > 0.99f) {
                        const float max_resting_warm = 1e-4f / cc.k_normal;
                        const float warm_jn =
                            std::min(0.5f * pit->second.normal_impulse, max_resting_warm);
                        if (warm_jn > 1e-6f) {
                            cc.accum_jn = warm_jn;
                            Vec3f warm_imp = cc.normal * cc.accum_jn;
                            if (cc.a_movable) {
                                WorkingBody& wa = bodies[cc.ent_a];
                                wa.velocity -= warm_imp * cc.inv_m_a;
                                wa.angular_velocity -= ApplyWorldInvInertia(
                                    cc.rot_a, cc.inv_i_a, cc.r_a.Cross(warm_imp));
                            }
                            if (cc.b_movable) {
                                WorkingBody& wb = bodies[cc.ent_b];
                                wb.velocity += warm_imp * cc.inv_m_b;
                                wb.angular_velocity += ApplyWorldInvInertia(
                                    cc.rot_b, cc.inv_i_b, cc.r_b.Cross(warm_imp));
                            }
                        }
                    }
                }

                constraints.push_back(cc);
            }

            // Projected Gauss-Seidel Sequential Impulse iterations.
            for (uint32_t iter = 0; iter < config_.solver_iterations; ++iter) {
                for (auto& cc : constraints) {
                    if (cc.k_normal <= 1e-12f) continue;

                    Vec3f vel_a{}, w_a{}, vel_b{}, w_b{};
                    if (bodies.count(cc.ent_a)) {
                        vel_a = bodies[cc.ent_a].velocity;
                        w_a = bodies[cc.ent_a].angular_velocity;
                    }
                    if (bodies.count(cc.ent_b)) {
                        vel_b = bodies[cc.ent_b].velocity;
                        w_b = bodies[cc.ent_b].angular_velocity;
                    }

                    Vec3f v_pa = vel_a + w_a.Cross(cc.r_a);
                    Vec3f v_pb = vel_b + w_b.Cross(cc.r_b);
                    Vec3f v_rel = v_pb - v_pa;
                    float vn = v_rel.Dot(cc.normal);

                    float delta_jn = -(vn - cc.target_vn) / cc.k_normal;
                    float new_jn = std::max(0.0f, cc.accum_jn + delta_jn);
                    delta_jn = new_jn - cc.accum_jn;
                    cc.accum_jn = new_jn;

                    if (std::abs(delta_jn) > 1e-12f) {
                        Vec3f imp = cc.normal * delta_jn;
                        if (cc.a_movable) {
                            WorkingBody& wa = bodies[cc.ent_a];
                            wa.velocity -= imp * cc.inv_m_a;
                            wa.angular_velocity -= ApplyWorldInvInertia(
                                cc.rot_a, cc.inv_i_a, cc.r_a.Cross(imp));
                        }
                        if (cc.b_movable) {
                            WorkingBody& wb = bodies[cc.ent_b];
                            wb.velocity += imp * cc.inv_m_b;
                            wb.angular_velocity += ApplyWorldInvInertia(
                                cc.rot_b, cc.inv_i_b, cc.r_b.Cross(imp));
                        }
                    }

                    // Coulomb friction impulse (tangential).
                    if (cc.friction > 1e-6f && cc.accum_jn > 1e-12f) {
                        if (bodies.count(cc.ent_a)) {
                            vel_a = bodies[cc.ent_a].velocity;
                            w_a = bodies[cc.ent_a].angular_velocity;
                        }
                        if (bodies.count(cc.ent_b)) {
                            vel_b = bodies[cc.ent_b].velocity;
                            w_b = bodies[cc.ent_b].angular_velocity;
                        }
                        v_pa = vel_a + w_a.Cross(cc.r_a);
                        v_pb = vel_b + w_b.Cross(cc.r_b);
                        v_rel = v_pb - v_pa;
                        Vec3f vt_vec = v_rel - cc.normal * v_rel.Dot(cc.normal);
                        float vt_len = vt_vec.Length();
                        if (vt_len > 1e-6f) {
                            Vec3f tangent = vt_vec / vt_len;
                            Vec3f ra_x_t = cc.r_a.Cross(tangent);
                            Vec3f rb_x_t = cc.r_b.Cross(tangent);
                            Vec3f ang_at = ApplyWorldInvInertia(cc.rot_a, cc.inv_i_a, ra_x_t).Cross(cc.r_a);
                            Vec3f ang_bt = ApplyWorldInvInertia(cc.rot_b, cc.inv_i_b, rb_x_t).Cross(cc.r_b);
                            float k_t = cc.inv_m_a + cc.inv_m_b + (ang_at + ang_bt).Dot(tangent);
                            if (k_t > 1e-12f) {
                                float dj_t = -vt_len / k_t;
                                Vec3f new_jt = cc.accum_jt_vec + tangent * dj_t;
                                float max_jt = cc.friction * cc.accum_jn;
                                float new_len = new_jt.Length();
                                if (new_len > max_jt && new_len > 1e-12f) {
                                    new_jt = new_jt * (max_jt / new_len);
                                }
                                Vec3f applied_jt = new_jt - cc.accum_jt_vec;
                                cc.accum_jt_vec = new_jt;

                                if (cc.a_movable) {
                                    WorkingBody& wa = bodies[cc.ent_a];
                                    wa.velocity -= applied_jt * cc.inv_m_a;
                                    wa.angular_velocity -= ApplyWorldInvInertia(
                                        cc.rot_a, cc.inv_i_a, cc.r_a.Cross(applied_jt));
                                }
                                if (cc.b_movable) {
                                    WorkingBody& wb = bodies[cc.ent_b];
                                    wb.velocity += applied_jt * cc.inv_m_b;
                                    wb.angular_velocity += ApplyWorldInvInertia(
                                        cc.rot_b, cc.inv_i_b, cc.r_b.Cross(applied_jt));
                                }
                            }
                        }
                    }
                }
            }

            // Mark velocity discontinuity for movable bodies that actually received a net impulse.
            for (const auto& cc : constraints) {
                if (cc.accum_jn > 1e-6f || cc.accum_jt_vec.LengthSq() > 1e-12f) {
                    if (cc.a_movable) {
                        bodies[cc.ent_a].modified_by_response = true;
                        bodies[cc.ent_a].has_velocity_discontinuity = true;
                    }
                    if (cc.b_movable) {
                        bodies[cc.ent_b].modified_by_response = true;
                        bodies[cc.ent_b].has_velocity_discontinuity = true;
                    }
                }
            }

            // Positional projection for initial penetrations exceeding slop.
            for (const auto& cc : constraints) {
                float excess = cc.pen_depth - config_.penetration_slop_m;
                float inv_sum = cc.inv_m_a + cc.inv_m_b;
                if (excess > 0.0f && inv_sum > 1e-12f) {
                    Vec3f corr = cc.normal * (config_.position_correction_factor * excess / inv_sum);
                    if (cc.a_movable) {
                        bodies[cc.ent_a].pose.translation -= corr * cc.inv_m_a;
                        bodies[cc.ent_a].modified_by_response = true;
                    }
                    if (cc.b_movable) {
                        bodies[cc.ent_b].pose.translation += corr * cc.inv_m_b;
                        bodies[cc.ent_b].modified_by_response = true;
                    }
                }
            }

            // Only movable island entities rebuild their remaining motion segments from toi_min;
            // scripted kinematic entities preserve their original scripted segments untouched.
            for (const EntityId& eid : island_movable_entities) {
                affected_entities.insert(eid);
            }

            // Record island summary and collision observations with computed impulse.
            SolverIslandSummary summary{};
            summary.island_id = next_island_id++;
            summary.toi_s = toi_min;
            summary.iterations = config_.solver_iterations;
            summary.contact_count = static_cast<uint32_t>(constraints.size());
            for (size_t idx : ent_indices) {
                summary.entities.push_back(batch_dyn_entities[idx]);
            }
            result.islands.push_back(std::move(summary));

            for (const auto& cc : constraints) {
                const DetectedHit& h = batch_hits[cc.hit_idx];
                const bool solved_as_resting =
                    (std::abs(cc.initial_vn) < 1e-4f && cc.target_vn == 0.0f);
                persistent_impulse_cache_[ProxyPairKey::Make(h.pair.a, h.pair.b)] =
                    PersistentContactImpulse{
                        solved_as_resting ? cc.accum_jn : 0.0f,
                        cc.normal,
                        solved_as_resting,
                    };

                RawContactObservation obs{};
                obs.proxy_a = h.pair.a;
                obs.proxy_b = h.pair.b;
                obs.contact_point = cc.contact_point;
                obs.normal_a_to_b = cc.normal;
                obs.relative_normal_vel = cc.initial_vn;
                obs.material_a = h.proxy_a->material;
                obs.material_b = h.proxy_b->material;
                obs.toi_s = h.ccd.toi_s;
                obs.ccd_exact = h.ccd.ccd_exact;
                obs.impulse_ns = cc.accum_jn;
                all_observations.push_back(obs);
            }
        }

        // Update remaining motion segments [toi_min, min(end_time, commit_time)] ONLY for affected
        // movable island entities, preserving unrelated/kinematic entities' trajectories untouched.
        for (const EntityId& eid : affected_entities) {
            WorkingBody& wb = bodies[eid];
            RationalTime target_end_rt =
                (wb.current_seg.t_start <= commit_time && commit_time < wb.current_seg.t_end)
                    ? commit_time
                    : wb.current_seg.t_end;
            wb.end_time_s = target_end_rt.ToSecondsDouble();
            double dt_rem = std::max(0.0, wb.end_time_s - toi_min);

            MotionSegment next_seg{};
            next_seg.entity = eid;
            next_seg.t_start = SecondsDoubleToRationalTime(toi_min);
            next_seg.t_end = target_end_rt;
            if (next_seg.t_start > next_seg.t_end) {
                next_seg.t_start = next_seg.t_end;
            }
            next_seg.pose_start = wb.pose;
            next_seg.vel_start = wb.velocity;
            next_seg.vel_end = wb.velocity;
            next_seg.accel = {};
            next_seg.angular_vel = wb.angular_velocity;
            next_seg.has_analytic_eval = false;
            next_seg.is_breakpoint = false;
            next_seg.has_velocity_discontinuity = wb.has_velocity_discontinuity;

            Transform3f end_pose = wb.pose;
            end_pose.translation = wb.pose.translation + wb.velocity * static_cast<float>(dt_rem);
            float omega_mag = wb.angular_velocity.Length();
            if (omega_mag > 1e-6f && dt_rem > 1e-9) {
                Quatf dq = Quatf::FromAxisAngle(wb.angular_velocity / omega_mag,
                                                omega_mag * static_cast<float>(dt_rem));
                end_pose.rotation = (dq * wb.pose.rotation).Normalized();
            }
            next_seg.pose_end = end_pose;

            wb.current_seg = next_seg;
            update_entity_in_hash(wb);

            // Invalidate separated-interval cache entries involving this modified entity.
            for (auto cit = checked_until_cache_.begin(); cit != checked_until_cache_.end();) {
                if (cit->first.a.entity == eid || cit->first.b.entity == eid) {
                    cit = checked_until_cache_.erase(cit);
                } else {
                    ++cit;
                }
            }
        }

        if (substep + 1u == config_.max_substeps) {
            std::vector<DetectedHit> unconsumed_resting;
            for (size_t i = 0; i < resting_contacts.size(); ++i) {
                if (!resting_added[i]) {
                    unconsumed_resting.push_back(resting_contacts[i]);
                }
            }
            emit_resting_observations(unconsumed_resting);
        }
    }

    // 4. Build candidate ProposedEntityStates (sorted deterministically by EntityId) truncated to
    // commit_time, without mutating any external world storage.
    result.proposed_states.reserve(bodies.size());
    for (const auto& kv : bodies) {
        const WorkingBody& wb = kv.second;
        RationalTime target_end_rt =
            (wb.current_seg.t_start <= commit_time && commit_time < wb.current_seg.t_end)
                ? commit_time
                : wb.current_seg.t_end;
        double target_end_s = target_end_rt.ToSecondsDouble();

        ProposedEntityState ps{};
        ps.entity = wb.entity;
        ps.time = target_end_rt;
        ps.pose = EvaluateMotionSegmentPose(wb.current_seg, target_end_s);
        ps.velocity = wb.modified_by_response
                          ? wb.velocity
                          : EvaluateMotionSegmentVelocity(wb.current_seg, target_end_s);
        ps.angular_velocity = wb.modified_by_response
                                  ? wb.angular_velocity
                                  : EvaluateMotionSegmentAngularVelocity(wb.current_seg);
        ps.has_velocity_discontinuity = wb.has_velocity_discontinuity;
        ps.post_impact_segment = wb.current_seg;
        if (target_end_rt < ps.post_impact_segment.t_end) {
            ps.post_impact_segment.t_end = target_end_rt;
            ps.post_impact_segment.pose_end = ps.pose;
            ps.post_impact_segment.vel_end = ps.velocity;
        }
        ps.post_impact_segment.is_breakpoint = wb.current_seg.is_breakpoint;
        ps.post_impact_segment.has_velocity_discontinuity = wb.has_velocity_discontinuity;
        result.proposed_states.push_back(ps);
    }

    // 5. Emit lifecycle-aggregated Begin / Stay / End CollisionEvents.
    result.events = event_manager_.ProcessStepContacts(run_batch, commit_time, all_observations);

    // Prune warm-start cache entries whose entity pair is no longer in active contact.
    for (auto pit = persistent_impulse_cache_.begin(); pit != persistent_impulse_cache_.end();) {
        if (!event_manager_.IsPairActive(pit->first.a.entity, pit->first.b.entity)) {
            pit = persistent_impulse_cache_.erase(pit);
        } else {
            ++pit;
        }
    }

    return result;
}

}  // namespace gs
