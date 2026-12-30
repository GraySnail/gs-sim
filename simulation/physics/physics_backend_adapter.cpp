#include "simulation/physics/physics_backend_adapter.hpp"
#include "simulation/physics/jolt_physics_backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace gs {

namespace {

constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;

void HashBytes(uint64_t& h, const void* data, size_t n) {
    const auto* p = reinterpret_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= kFnvPrime;
    }
}

void HashFloatCanonical(uint64_t& h, float v) {
    if (v == 0.0f) v = 0.0f;  // Canonicalize -0.0f -> +0.0f
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    HashBytes(h, &bits, sizeof(bits));
}

void HashDoubleCanonical(uint64_t& h, double v) {
    if (v == 0.0) v = 0.0;  // Canonicalize -0.0 -> +0.0
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    HashBytes(h, &bits, sizeof(bits));
}

void HashVec3f(uint64_t& h, const Vec3f& v) {
    HashFloatCanonical(h, v.x);
    HashFloatCanonical(h, v.y);
    HashFloatCanonical(h, v.z);
}

void HashTransform3f(uint64_t& h, const Transform3f& tf) {
    HashVec3f(h, tf.translation);
    // Canonicalize quaternion sign hemisphere (q and -q represent identical rotation).
    Quatf q = tf.rotation.Normalized();
    if (q.w < 0.0f || (q.w == 0.0f && (q.x < 0.0f || (q.x == 0.0f && (q.y < 0.0f || (q.y == 0.0f && q.z < 0.0f)))))) {
        q = {-q.x, -q.y, -q.z, -q.w};
    }
    HashFloatCanonical(h, q.x);
    HashFloatCanonical(h, q.y);
    HashFloatCanonical(h, q.z);
    HashFloatCanonical(h, q.w);
}

}  // namespace

const char* BackendKindToString(BackendKind kind) {
    switch (kind) {
        case BackendKind::kGsNative: return "gs_native";
        case BackendKind::kJoltAdapter: return "jolt_adapter";
        case BackendKind::kPhysxAdapter: return "physx_adapter";
    }
    return "unknown";
}

uint64_t ComputeSolveResultDigest(const SolveResult& result) {
    uint64_t h = kFnvOffsetBasis;
    uint32_t status = static_cast<uint32_t>(result.status);
    HashBytes(h, &status, sizeof(status));

    uint64_t n_states = result.proposed_states.size();
    HashBytes(h, &n_states, sizeof(n_states));
    for (const auto& ps : result.proposed_states) {
        HashBytes(h, &ps.entity.id, sizeof(ps.entity.id));
        HashBytes(h, &ps.entity.generation, sizeof(ps.entity.generation));
        HashBytes(h, &ps.time.num, sizeof(ps.time.num));
        HashBytes(h, &ps.time.den, sizeof(ps.time.den));
        HashTransform3f(h, ps.pose);
        HashVec3f(h, ps.velocity);
        HashVec3f(h, ps.angular_velocity);
        uint8_t disc = ps.has_velocity_discontinuity ? 1u : 0u;
        HashBytes(h, &disc, sizeof(disc));
    }

    uint64_t n_events = result.events.size();
    HashBytes(h, &n_events, sizeof(n_events));
    for (const auto& ev : result.events) {
        HashBytes(h, &ev.run_batch, sizeof(ev.run_batch));
        HashBytes(h, &ev.entity_a.id, sizeof(ev.entity_a.id));
        HashBytes(h, &ev.entity_a.generation, sizeof(ev.entity_a.generation));
        HashBytes(h, &ev.entity_b.id, sizeof(ev.entity_b.id));
        HashBytes(h, &ev.entity_b.generation, sizeof(ev.entity_b.generation));
        HashBytes(h, &ev.part_a, sizeof(ev.part_a));
        HashBytes(h, &ev.part_b, sizeof(ev.part_b));
        HashBytes(h, &ev.contact_seq, sizeof(ev.contact_seq));
        uint8_t phase = static_cast<uint8_t>(ev.phase);
        HashBytes(h, &phase, sizeof(phase));
        HashVec3f(h, ev.contact_point);
        HashVec3f(h, ev.normal_a_to_b);
        HashFloatCanonical(h, ev.relative_normal_vel);
        HashDoubleCanonical(h, ev.toi_s);
        uint8_t has_imp = ev.impulse_ns.has_value() ? 1u : 0u;
        HashBytes(h, &has_imp, sizeof(has_imp));
        if (ev.impulse_ns.has_value()) {
            HashFloatCanonical(h, *ev.impulse_ns);
        }
    }
    return h;
}

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

GsNativePhysicsBackend::GsNativePhysicsBackend(const SolverConfig& config,
                                               IMaterialDatabase* material_db)
    : config_(config), material_db_(material_db), system_(config, material_db) {}

PhysicsBackendCapabilities GsNativePhysicsBackend::GetCapabilities() const {
    return DescribePhysicsBackend(BackendKind::kGsNative);
}

SimErrorCode GsNativePhysicsBackend::RegisterProxy(const CollisionProxy& proxy,
                                                   const Transform3f& static_world_pose) {
    if (!proxy.entity.IsValid()) {
        return SimErrorCode::kInvalidArgument;
    }
    system_.RegisterProxy(proxy, static_world_pose);
    return SimErrorCode::kOk;
}

bool GsNativePhysicsBackend::UnregisterProxy(const ProxyKey& key) {
    return system_.UnregisterProxy(key);
}

std::vector<CollisionEvent> GsNativePhysicsBackend::DestroyEntity(RunBatchId run_batch,
                                                                  EntityId entity,
                                                                  RationalTime commit_time) {
    return system_.DestroyEntity(run_batch, entity, commit_time);
}

void GsNativePhysicsBackend::SetLayerPolicy(uint32_t layer_a,
                                            uint32_t layer_b,
                                            CollisionPolicy policy) {
    system_.Registry().PairMatrix().SetLayerPolicy(layer_a, layer_b, policy);
}

void GsNativePhysicsBackend::SetEntityPairPolicy(EntityId a, EntityId b, CollisionPolicy policy) {
    system_.Registry().PairMatrix().SetEntityPairPolicy(a, b, policy);
}

void GsNativePhysicsBackend::SetEntityMaxPolicy(EntityId entity, CollisionPolicy max_policy) {
    system_.Registry().PairMatrix().SetEntityMaxPolicy(entity, max_policy);
}

ReCheckSchedule GsNativePhysicsBackend::QueryEarliestRecheck(
    const std::vector<MotionSegment>& segments) const {
    return system_.ComputeEarliestRecheck(segments);
}

SimErrorCode GsNativePhysicsBackend::ValidateExternalTimeControl(
    RunBatchId run_batch,
    const std::vector<MotionSegment>& segments,
    RationalTime commit_time,
    std::string* err_out) const {
    if (has_last_commit_ && run_batch == last_run_batch_ && commit_time < last_commit_time_) {
        if (err_out) {
            *err_out = "Non-monotonic commit_time within run_batch (" + commit_time.ToString() +
                       " < " + last_commit_time_.ToString() + ")";
        }
        return SimErrorCode::kTimeModeConflict;
    }
    for (const auto& seg : segments) {
        if (!seg.entity.IsValid()) {
            if (err_out) *err_out = "MotionSegment has invalid EntityId";
            return SimErrorCode::kInvalidArgument;
        }
        if (seg.t_end < seg.t_start) {
            if (err_out) {
                *err_out = "MotionSegment has inverted time interval [" + seg.t_start.ToString() +
                           ", " + seg.t_end.ToString() + "]";
            }
            return SimErrorCode::kTimeModeConflict;
        }
    }
    return SimErrorCode::kOk;
}

SolveResult GsNativePhysicsBackend::StepInterval(RunBatchId run_batch,
                                                 const std::vector<MotionSegment>& segments,
                                                 RationalTime commit_time,
                                                 const DynamicSurfaceState& surface_state) {
    return SolveContacts(run_batch, segments, commit_time, surface_state);
}

SolveResult GsNativePhysicsBackend::SolveContacts(RunBatchId run_batch,
                                                  const std::vector<MotionSegment>& segments,
                                                  RationalTime commit_time,
                                                  const DynamicSurfaceState& surface_state) {
    SolveResult err_res;
    std::string err_msg;
    SimErrorCode tc = ValidateExternalTimeControl(run_batch, segments, commit_time, &err_msg);
    if (tc != SimErrorCode::kOk) {
        err_res.status = tc;
        err_res.error = err_msg;
        return err_res;
    }

    SolveResult res = system_.StepSolve(run_batch, segments, commit_time, surface_state);
    if (res.status == SimErrorCode::kOk) {
        has_last_commit_ = true;
        last_run_batch_ = run_batch;
        last_commit_time_ = commit_time;
    }
    return res;
}

void GsNativePhysicsBackend::Reset() {
    system_.Reset();
    has_last_commit_ = false;
    last_run_batch_ = 0;
    last_commit_time_ = RationalTime{};
}

DeterminismCheckReport GsNativePhysicsBackend::VerifyDeterminism(
    RunBatchId run_batch,
    const std::vector<CollisionProxy>& proxies,
    const std::vector<Transform3f>& static_poses,
    const std::vector<MotionSegment>& segments,
    RationalTime commit_time,
    const DeterminismBenchmarkConfig& bench_cfg,
    const DynamicSurfaceState& surface_state) const {
    DeterminismCheckReport report;
    uint32_t runs = std::max<uint32_t>(2u, bench_cfg.num_runs);
    if (!static_poses.empty() && static_poses.size() != proxies.size()) {
        report.status = SimErrorCode::kInvalidArgument;
        report.diagnostic = "static_poses size must be empty or match proxies size";
        return report;
    }

    std::vector<SolveResult> results;
    results.reserve(runs);

    for (uint32_t r = 0; r < runs; ++r) {
        GsNativePhysicsBackend trial(config_, material_db_);

        // Build deterministic per-run insertion permutation (identity, reversed, rotated)
        // to prove complete insertion-order invariance across runs.
        std::vector<size_t> proxy_order(proxies.size());
        for (size_t i = 0; i < proxies.size(); ++i) proxy_order[i] = i;
        if (bench_cfg.shuffle_proxy_insertion_order && proxies.size() > 1) {
            if (r % 2 == 1) {
                std::reverse(proxy_order.begin(), proxy_order.end());
            } else if (r > 0) {
                std::rotate(proxy_order.begin(),
                            proxy_order.begin() + static_cast<std::ptrdiff_t>(r % proxy_order.size()),
                            proxy_order.end());
            }
        }

        for (size_t idx : proxy_order) {
            Transform3f sp = static_poses.empty() ? Transform3f::Identity() : static_poses[idx];
            SimErrorCode reg_err = trial.RegisterProxy(proxies[idx], sp);
            if (reg_err != SimErrorCode::kOk) {
                report.status = reg_err;
                report.diagnostic = "Proxy registration failed during determinism benchmark";
                return report;
            }
        }

        std::vector<MotionSegment> trial_segments = segments;
        if (bench_cfg.shuffle_segment_order && trial_segments.size() > 1) {
            if (r % 2 == 1) {
                std::reverse(trial_segments.begin(), trial_segments.end());
            } else if (r > 0) {
                std::rotate(trial_segments.begin(),
                            trial_segments.begin() +
                                static_cast<std::ptrdiff_t>(r % trial_segments.size()),
                            trial_segments.end());
            }
        }

        SolveResult res = trial.StepInterval(run_batch, trial_segments, commit_time, surface_state);
        if (res.status != SimErrorCode::kOk) {
            report.status = res.status;
            report.diagnostic = "StepInterval failed on run " + std::to_string(r) + ": " + res.error;
            return report;
        }
        report.run_digests.push_back(ComputeSolveResultDigest(res));
        results.push_back(std::move(res));
    }

    const SolveResult& ref = results[0];
    report.runs_compared = runs;
    report.reference_digest = report.run_digests[0];
    report.event_count = ref.events.size();
    report.proposed_state_count = ref.proposed_states.size();

    bool all_match = true;
    for (uint32_t r = 1; r < runs; ++r) {
        const SolveResult& cur = results[r];
        if (report.run_digests[r] != report.reference_digest) {
            all_match = false;
        }
        if (cur.proposed_states.size() != ref.proposed_states.size() ||
            cur.events.size() != ref.events.size()) {
            all_match = false;
            continue;
        }
        for (size_t i = 0; i < ref.proposed_states.size(); ++i) {
            Vec3f dp = cur.proposed_states[i].pose.translation - ref.proposed_states[i].pose.translation;
            Vec3f dv = cur.proposed_states[i].velocity - ref.proposed_states[i].velocity;
            report.max_position_diff_m = std::max<double>(report.max_position_diff_m, dp.Length());
            report.max_velocity_diff_mps = std::max<double>(report.max_velocity_diff_mps, dv.Length());
        }
        for (size_t i = 0; i < ref.events.size(); ++i) {
            double dt = std::abs(cur.events[i].toi_s - ref.events[i].toi_s);
            report.max_toi_diff_s = std::max(report.max_toi_diff_s, dt);
        }
    }

    report.deterministic = all_match;
    report.status = SimErrorCode::kOk;
    report.diagnostic = all_match
                            ? "Bit-identical deterministic replay verified across all runs"
                            : "Determinism mismatch detected across benchmark runs";
    return report;
}

PhysicsBackendCapabilities DescribePhysicsBackend(BackendKind kind) {
    PhysicsBackendCapabilities caps;
    caps.kind = kind;
    caps.enforces_single_owner_commit = true;
    caps.supports_external_time_control = true;

    switch (kind) {
        case BackendKind::kGsNative:
            caps.backend_name = "gs-sim Native CCD & Local Island Solver";
            caps.backend_version = "1.0.0";
            caps.available_on_host = true;
            caps.supports_ccd_toi = true;
            caps.supports_ccd = true;
            caps.supports_deterministic_replay = true;
            caps.deterministic_replay = true;
            caps.supports_bidirectional_response = true;
            caps.supports_multi_rate_segments = true;
            break;
        case BackendKind::kJoltAdapter:
            caps.backend_name = "Jolt Physics v5.2.0 Deterministic Backend";
            caps.backend_version = "5.2.0";
            caps.available_on_host = true;
            caps.supports_ccd_toi = true;
            caps.supports_ccd = true;
            caps.supports_deterministic_replay = true;
            caps.deterministic_replay = true;
            caps.supports_bidirectional_response = true;
            caps.supports_multi_rate_segments = true;
            break;
        case BackendKind::kPhysxAdapter:
            caps.backend_name = "NVIDIA PhysX C++17 Adapter";
            caps.backend_version = "adapter-contract-5.x";
            caps.available_on_host = false;  // External PhysX SDK not linked in default build
            caps.supports_ccd_toi = true;
            caps.supports_ccd = true;
            caps.supports_deterministic_replay = false;
            caps.deterministic_replay = false;
            caps.supports_bidirectional_response = true;
            caps.supports_multi_rate_segments = false;
            break;
    }
    return caps;
}

PhysicsBackendCapabilities QueryPhysicsBackendCapabilities(BackendKind kind) {
    return DescribePhysicsBackend(kind);
}

std::unique_ptr<IPhysicsBackend> CreatePhysicsBackend(BackendKind kind,
                                                      const SolverConfig& config,
                                                      IMaterialDatabase* material_db,
                                                      SimErrorCode* err_out) {
    if (kind == BackendKind::kJoltAdapter) {
        if (err_out) *err_out = SimErrorCode::kOk;
        return std::make_unique<JoltPhysicsBackend>(config, material_db);
    }
    if (kind == BackendKind::kGsNative) {
        if (err_out) *err_out = SimErrorCode::kOk;
        return std::make_unique<GsNativePhysicsBackend>(config, material_db);
    }
    if (err_out) *err_out = SimErrorCode::kHardwareCapabilityMissing;
    return nullptr;
}

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

}  // namespace gs
