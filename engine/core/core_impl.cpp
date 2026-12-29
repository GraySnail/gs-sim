#include <cerrno>
#include <cmath>
#include <cstddef>
#include <ctime>
#include <poll.h>
#include <sstream>
#include <sys/eventfd.h>
#include <sys/timerfd.h>
#include <unistd.h>
#include <unordered_set>

#include "engine/core/diagnostics/metrics.hpp"
#include "engine/core/math/geo_coord.hpp"
#include "engine/core/platform/linux_platform.hpp"
#include "engine/core/types/common_types.hpp"

namespace gs {

namespace {
// WGS84 ellipsoid constants.
constexpr double kWgs84A = 6378137.0;
constexpr double kWgs84F = 1.0 / 298.257223563;
constexpr double kWgs84E2 = kWgs84F * (2.0 - kWgs84F);

uint64_t SplitMix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

double SafeJsonDouble(double v) {
    return std::isfinite(v) ? v : 0.0;
}
}  // namespace

const char* SimErrorCodeToString(SimErrorCode code) {
    switch (code) {
        case SimErrorCode::kOk: return "OK";
        case SimErrorCode::kTimeModeConflict: return "TIME_MODE_CONFLICT";
        case SimErrorCode::kInvalidFrequency: return "INVALID_FREQUENCY";
        case SimErrorCode::kInvalidPixelLayout: return "INVALID_PIXEL_LAYOUT";
        case SimErrorCode::kCausalDependency: return "CAUSAL_DEPENDENCY";
        case SimErrorCode::kConfigReferenceMissing: return "CONFIG_REFERENCE_MISSING";
        case SimErrorCode::kUnsupportedSchemaVersion: return "UNSUPPORTED_SCHEMA_VERSION";
        case SimErrorCode::kMapVersionMismatch: return "MAP_VERSION_MISMATCH";
        case SimErrorCode::kMapAssetMissing: return "MAP_ASSET_MISSING";
        case SimErrorCode::kModeMismatch: return "MODE_MISMATCH";
        case SimErrorCode::kStepInProgress: return "STEP_IN_PROGRESS";
        case SimErrorCode::kStepCancelled: return "STEP_CANCELLED";
        case SimErrorCode::kInputNotReady: return "INPUT_NOT_READY";
        case SimErrorCode::kCheckpointBusy: return "CHECKPOINT_BUSY";
        case SimErrorCode::kInvalidState: return "INVALID_STATE";
        case SimErrorCode::kRealtimeDeadlineExceeded: return "REALTIME_DEADLINE_EXCEEDED";
        case SimErrorCode::kDeliveryAckTimeout: return "DELIVERY_ACK_TIMEOUT";
        case SimErrorCode::kUnauthorized: return "UNAUTHORIZED";
        case SimErrorCode::kRoleConflict: return "ROLE_CONFLICT";
        case SimErrorCode::kInvalidArgument: return "INVALID_ARGUMENT";
        case SimErrorCode::kBufferPoolExhausted: return "BUFFER_POOL_EXHAUSTED";
        case SimErrorCode::kHardwareCapabilityMissing: return "HARDWARE_CAPABILITY_MISSING";
        case SimErrorCode::kNotFound: return "NOT_FOUND";
    }
    return "UNKNOWN";
}

DeterministicRng::DeterministicRng(uint64_t scenario_seed, uint64_t stream_key,
                                   uint64_t sample_seq, uint64_t sample_index) {
    uint64_t mix = scenario_seed ^ 0xa0761d6478bd642fULL;
    mix = SplitMix64(mix) ^ stream_key;
    mix = SplitMix64(mix) ^ sample_seq;
    mix = SplitMix64(mix) ^ sample_index;
    state_ = SplitMix64(mix);
}

uint64_t DeterministicRng::NextU64() {
    return SplitMix64(state_);
}

double DeterministicRng::NextUniform01() {
    return static_cast<double>(NextU64() >> 11) * (1.0 / 9007199254740992.0);
}

double DeterministicRng::NextGaussian(double mean, double stddev) {
    double u1 = std::max(NextUniform01(), 1e-12);
    double u2 = NextUniform01();
    double z0 = std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * kPiD * u2);
    return mean + z0 * stddev;
}

uint64_t DeterministicRng::HashString(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

Transform3f MakeForwardCameraExtrinsics(const Vec3f& mount_in_vehicle,
                                        float yaw_rad, float pitch_rad, float roll_rad) {
    // Base rotation mapping optical camera axes (x right, y down, z forward)
    // to vehicle axes (x forward, y left, z up):
    // cam_x -> -veh_y, cam_y -> -veh_z, cam_z -> +veh_x.
    // Rotation matrix R_V_C columns are:
    // col0 = (0, -1, 0), col1 = (0, 0, -1), col2 = (1, 0, 0)
    // Equivalent quaternion: q = (-0.5, 0.5, -0.5, 0.5).
    Quatf q_base{-0.5f, 0.5f, -0.5f, 0.5f};
    Quatf q_mount = Quatf::FromEulerZYX(roll_rad, pitch_rad, yaw_rad);
    return {mount_in_vehicle, (q_mount * q_base).Normalized()};
}

EcefCoord Wgs84ToEcef(const Wgs84Coord& wgs) {
    double lat = wgs.lat_deg * kPiD / 180.0;
    double lon = wgs.lon_deg * kPiD / 180.0;
    double sin_lat = std::sin(lat);
    double cos_lat = std::cos(lat);
    double sin_lon = std::sin(lon);
    double cos_lon = std::cos(lon);
    double n = kWgs84A / std::sqrt(1.0 - kWgs84E2 * sin_lat * sin_lat);
    return {
        (n + wgs.height_m) * cos_lat * cos_lon,
        (n + wgs.height_m) * cos_lat * sin_lon,
        (n * (1.0 - kWgs84E2) + wgs.height_m) * sin_lat,
    };
}

Wgs84Coord EcefToWgs84(const EcefCoord& ecef) {
    double p = std::hypot(ecef.x, ecef.y);
    if (p == 0.0 && ecef.z == 0.0) {
        return {0.0, 0.0, 0.0};
    }
    double lon = std::atan2(ecef.y, ecef.x);
    double lat = std::atan2(ecef.z, p * (1.0 - kWgs84E2));
    for (int i = 0; i < 8; ++i) {
        double sin_lat = std::sin(lat);
        double n = kWgs84A / std::sqrt(1.0 - kWgs84E2 * sin_lat * sin_lat);
        lat = std::atan2(ecef.z + kWgs84E2 * n * sin_lat, p);
    }
    double sin_lat = std::sin(lat);
    double cos_lat = std::cos(lat);
    double n = kWgs84A / std::sqrt(1.0 - kWgs84E2 * sin_lat * sin_lat);
    double h = 0.0;
    if (std::abs(cos_lat) > 1e-10) {
        h = p / cos_lat - n;
    } else if (std::abs(sin_lat) > 1e-12) {
        h = ecef.z / sin_lat - n * (1.0 - kWgs84E2);
    }
    return {lon * 180.0 / kPiD, lat * 180.0 / kPiD, h};
}

std::optional<Vec3d> Wgs84ToEnu(const Wgs84Coord& point, const EnuOrigin& origin,
                                std::string* error_out) {
    if (!origin.has_georef) {
        if (error_out) *error_out = "EnuOrigin lacks georeference; WGS84->ENU disabled";
        return std::nullopt;
    }
    // Wgs84Coord::height_m is always WGS84 ellipsoidal height.
    // Only EnuOrigin::wgs84.height_m is shifted once when the origin datum is orthometric.
    Wgs84Coord orig_ellip = origin.wgs84;
    if (origin.elevation_datum == "orthometric") {
        orig_ellip.height_m += origin.geoid_undulation_m;
    }
    EcefCoord p_ecef = Wgs84ToEcef(point);
    EcefCoord o_ecef = Wgs84ToEcef(orig_ellip);
    double dx = p_ecef.x - o_ecef.x;
    double dy = p_ecef.y - o_ecef.y;
    double dz = p_ecef.z - o_ecef.z;

    double lat0 = orig_ellip.lat_deg * kPiD / 180.0;
    double lon0 = orig_ellip.lon_deg * kPiD / 180.0;
    double slat = std::sin(lat0), clat = std::cos(lat0);
    double slon = std::sin(lon0), clon = std::cos(lon0);

    double e = -slon * dx + clon * dy;
    double n = -slat * clon * dx - slat * slon * dy + clat * dz;
    double u = clat * clon * dx + clat * slon * dy + slat * dz;
    return Vec3d{e, n, u};
}

std::optional<Wgs84Coord> EnuToWgs84(const Vec3d& enu, const EnuOrigin& origin,
                                     std::string* error_out) {
    if (!origin.has_georef) {
        if (error_out) *error_out = "EnuOrigin lacks georeference; ENU->WGS84 disabled";
        return std::nullopt;
    }
    Wgs84Coord orig_ellip = origin.wgs84;
    if (origin.elevation_datum == "orthometric") {
        orig_ellip.height_m += origin.geoid_undulation_m;
    }
    EcefCoord o_ecef = Wgs84ToEcef(orig_ellip);
    double lat0 = orig_ellip.lat_deg * kPiD / 180.0;
    double lon0 = orig_ellip.lon_deg * kPiD / 180.0;
    double slat = std::sin(lat0), clat = std::cos(lat0);
    double slon = std::sin(lon0), clon = std::cos(lon0);

    double dx = -slon * enu.x - slat * clon * enu.y + clat * clon * enu.z;
    double dy = clon * enu.x - slat * slon * enu.y + clat * slon * enu.z;
    double dz = clat * enu.y + slat * enu.z;

    // Return WGS84 ellipsoidal coordinates consistent with Wgs84Coord contract.
    return EcefToWgs84({o_ecef.x + dx, o_ecef.y + dy, o_ecef.z + dz});
}

bool TransformGraph::AddOrUpdateFrame(const FrameNode& node, std::string* error_out) {
    if (node.name.empty()) {
        if (error_out) *error_out = "Frame name must not be empty";
        return false;
    }
    auto it = nodes_.find(node.name);
    if (it != nodes_.end() && !it->second.parent.empty() && !node.parent.empty() &&
        it->second.parent != node.parent) {
        if (error_out) {
            *error_out = "Multi-parent conflict on frame '" + node.name + "': existing parent '" +
                         it->second.parent + "' vs '" + node.parent + "'";
        }
        return false;
    }
    // Check for cycle before inserting.
    std::string cur = node.parent;
    std::unordered_set<std::string> visited;
    visited.insert(node.name);
    while (!cur.empty()) {
        if (visited.count(cur)) {
            if (error_out) *error_out = "Cycle detected when adding frame '" + node.name + "'";
            return false;
        }
        visited.insert(cur);
        auto pit = nodes_.find(cur);
        if (pit == nodes_.end()) break;
        cur = pit->second.parent;
    }
    nodes_[node.name] = node;
    return true;
}

TransformLookupResult TransformGraph::Lookup(const std::string& target,
                                             const std::string& source,
                                             uint32_t expected_source_gen) const {
    return Lookup(target, source, /*expected_time_ns=*/-1, /*expected_snapshot_id=*/0,
                  expected_source_gen, {});
}

TransformLookupResult TransformGraph::Lookup(
    const std::string& target,
    const std::string& source,
    int64_t expected_time_ns,
    uint64_t expected_snapshot_id,
    uint32_t expected_source_gen,
    const std::unordered_map<std::string, uint32_t>& expected_frame_generations) const {
    TransformLookupResult res;
    res.origin_version = origin_version_;

    auto check_explicit_gen = [&](const FrameNode& node, std::string& err) -> bool {
        auto git = expected_frame_generations.find(node.name);
        if (git != expected_frame_generations.end() && git->second != 0 &&
            node.generation != git->second) {
            err = "Generation mismatch for frame: " + node.name;
            return false;
        }
        return true;
    };

    if (target == source) {
        if (nodes_.find(source) == nodes_.end() && source != "world") {
            res.error = "Unknown frame: " + source;
            return res;
        }
        if (auto it = nodes_.find(source); it != nodes_.end()) {
            const FrameNode& n = it->second;
            if (expected_source_gen != 0 && n.generation != expected_source_gen) {
                res.error = "Generation mismatch for frame: " + source;
                return res;
            }
            if (!check_explicit_gen(n, res.error)) {
                return res;
            }
            if (!n.is_static) {
                if (expected_time_ns >= 0 && n.source_time_ns != expected_time_ns) {
                    res.error = "Timestamp mismatch for frame: " + source;
                    return res;
                }
                if (expected_snapshot_id != 0 && n.snapshot_id != expected_snapshot_id) {
                    res.error = "Snapshot mismatch for frame: " + source;
                    return res;
                }
            }
            res.source_time_ns = n.source_time_ns;
            res.calibration_version = n.calibration_version;
            res.snapshot_id = n.snapshot_id;
        }
        res.valid = true;
        res.transform = Transform3f::Identity();
        return res;
    }

    auto collect_chain = [&](const std::string& frame,
                             std::vector<std::string>& chain,
                             std::vector<Transform3f>& to_root,
                             std::string& err) -> bool {
        std::unordered_set<std::string> seen;
        std::string cur = frame;
        Transform3f acc = Transform3f::Identity();
        while (true) {
            if (seen.count(cur)) {
                err = "Cycle detected during Lookup from " + frame;
                return false;
            }
            seen.insert(cur);
            chain.push_back(cur);
            to_root.push_back(acc);
            auto it = nodes_.find(cur);
            if (it == nodes_.end()) {
                if (cur == "world") return true;
                err = "Missing frame in transform graph: " + cur;
                return false;
            }
            if (it->second.parent.empty()) return true;
            acc = it->second.t_parent_node * acc;
            cur = it->second.parent;
        }
    };

    if (auto sit = nodes_.find(source); sit != nodes_.end()) {
        if (expected_source_gen != 0 && sit->second.generation != expected_source_gen) {
            res.error = "Generation mismatch for source frame: " + source;
            return res;
        }
        res.source_time_ns = sit->second.source_time_ns;
        res.calibration_version = sit->second.calibration_version;
        res.snapshot_id = sit->second.snapshot_id;
    }

    std::vector<std::string> s_chain, t_chain;
    std::vector<Transform3f> s_to_root, t_to_root;
    if (!collect_chain(source, s_chain, s_to_root, res.error)) return res;
    if (!collect_chain(target, t_chain, t_to_root, res.error)) return res;

    // Find lowest common ancestor.
    size_t lca_si = s_chain.size();
    size_t lca_ti = t_chain.size();
    for (size_t si = 0; si < s_chain.size() && lca_si == s_chain.size(); ++si) {
        for (size_t ti = 0; ti < t_chain.size(); ++ti) {
            if (s_chain[si] == t_chain[ti]) {
                lca_si = si;
                lca_ti = ti;
                break;
            }
        }
    }
    if (lca_si == s_chain.size()) {
        res.error = "Disconnected transform frames: " + target + " and " + source;
        return res;
    }

    // Validate all traversed edges and intermediate parent frames up to the LCA.
    bool has_chain_time = false;
    int64_t chain_time_ns = 0;
    bool has_chain_snapshot = false;
    uint64_t chain_snapshot_id = 0;

    auto validate_edge_node = [&](const std::string& frame_name) -> bool {
        auto it = nodes_.find(frame_name);
        if (it == nodes_.end()) {
            return true;
        }
        const FrameNode& n = it->second;
        if (!check_explicit_gen(n, res.error)) {
            return false;
        }
        if (n.expected_parent_generation != 0 && !n.parent.empty()) {
            auto pit = nodes_.find(n.parent);
            if (pit != nodes_.end() && pit->second.generation != n.expected_parent_generation) {
                res.error = "Parent generation mismatch on edge '" + n.name + "' -> '" +
                            n.parent + "'";
                return false;
            }
        }
        if (!n.is_static) {
            if (expected_time_ns >= 0) {
                if (n.source_time_ns != expected_time_ns) {
                    res.error = "Timestamp mismatch on frame '" + n.name + "'";
                    return false;
                }
            } else if (n.source_time_ns != 0) {
                if (!has_chain_time) {
                    has_chain_time = true;
                    chain_time_ns = n.source_time_ns;
                } else if (chain_time_ns != n.source_time_ns) {
                    res.error = "Timestamp mismatch along transform chain at frame '" + n.name + "'";
                    return false;
                }
            }
            if (expected_snapshot_id != 0) {
                if (n.snapshot_id != expected_snapshot_id) {
                    res.error = "Snapshot mismatch on frame '" + n.name + "'";
                    return false;
                }
            } else if (n.snapshot_id != 0) {
                if (!has_chain_snapshot) {
                    has_chain_snapshot = true;
                    chain_snapshot_id = n.snapshot_id;
                } else if (chain_snapshot_id != n.snapshot_id) {
                    res.error = "Snapshot mismatch along transform chain at frame '" + n.name + "'";
                    return false;
                }
            }
        }
        return true;
    };

    for (size_t i = 0; i < lca_si; ++i) {
        if (!validate_edge_node(s_chain[i])) return res;
    }
    for (size_t i = 0; i < lca_ti; ++i) {
        if (!validate_edge_node(t_chain[i])) return res;
    }
    // Also validate explicit generation expectation on the LCA node if requested.
    if (auto lca_it = nodes_.find(s_chain[lca_si]); lca_it != nodes_.end()) {
        if (!check_explicit_gen(lca_it->second, res.error)) {
            return res;
        }
    }

    if (res.source_time_ns == 0 && has_chain_time) {
        res.source_time_ns = chain_time_ns;
    }
    if (res.snapshot_id == 0 && has_chain_snapshot) {
        res.snapshot_id = chain_snapshot_id;
    }

    // T_lca_source = s_to_root[lca_si], T_lca_target = t_to_root[lca_ti]
    // T_target_source = inverse(T_lca_target) * T_lca_source
    res.transform = t_to_root[lca_ti].Inverse() * s_to_root[lca_si];
    res.valid = true;
    return res;
}

void MetricsRegistry::RecordSample(const std::string& name, double value) {
    if (!std::isfinite(value)) {
        dropped_samples_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    std::shared_ptr<SampleRing> ring;
    {
        std::shared_lock<std::shared_mutex> rlock(map_mu_, std::try_to_lock);
        if (!rlock.owns_lock()) {
            dropped_samples_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        auto it = windows_.find(name);
        if (it != windows_.end()) {
            ring = it->second;
        }
    }
    if (!ring) {
        std::unique_lock<std::shared_mutex> wlock(map_mu_, std::try_to_lock);
        if (!wlock.owns_lock()) {
            dropped_samples_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        auto& slot = windows_[name];
        if (!slot) {
            slot = std::make_shared<SampleRing>(max_window_samples_);
        }
        ring = slot;
    }

    std::unique_lock<std::mutex> slock(ring->slot_mu, std::try_to_lock);
    if (!slock.owns_lock()) {
        dropped_samples_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    // O(1) circular ring write (zero vector::erase).
    ring->buffer[ring->write_index] = value;
    ring->write_index = (ring->write_index + 1) % ring->buffer.size();
    if (ring->count < ring->buffer.size()) {
        ++ring->count;
    }
    ++ring->total_recorded;
}

void MetricsRegistry::RecordCorrelatedSample(const std::string& name,
                                             double value,
                                             const MetricCorrelation& correlation) {
    if (!std::isfinite(value)) {
        dropped_samples_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    RecordSample(name, value);
    std::unique_lock<std::mutex> lock(correlated_mu_, std::try_to_lock);
    if (!lock.owns_lock()) {
        dropped_samples_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (!correlated_ring_.empty()) {
        correlated_ring_[correlated_write_index_] = {name, value, correlation};
        correlated_write_index_ = (correlated_write_index_ + 1) % correlated_ring_.size();
        if (correlated_count_ < correlated_ring_.size()) {
            ++correlated_count_;
        }
    }
}

void MetricsRegistry::IncrementCounter(const std::string& name, uint64_t delta) {
    {
        std::shared_lock<std::shared_mutex> rlock(map_mu_);
        auto it = counters_.find(name);
        if (it != counters_.end()) {
            it->second->fetch_add(delta, std::memory_order_relaxed);
            return;
        }
    }
    std::unique_lock<std::shared_mutex> wlock(map_mu_);
    auto& ptr = counters_[name];
    if (!ptr) {
        ptr = std::make_shared<std::atomic<uint64_t>>(0);
    }
    ptr->fetch_add(delta, std::memory_order_relaxed);
}

void MetricsRegistry::SetGauge(const std::string& name, double value) {
    {
        std::shared_lock<std::shared_mutex> rlock(map_mu_);
        auto it = gauges_.find(name);
        if (it != gauges_.end()) {
            it->second->store(value, std::memory_order_relaxed);
            return;
        }
    }
    std::unique_lock<std::shared_mutex> wlock(map_mu_);
    auto& ptr = gauges_[name];
    if (!ptr) {
        ptr = std::make_shared<std::atomic<double>>(value);
    } else {
        ptr->store(value, std::memory_order_relaxed);
    }
}

WindowStats MetricsRegistry::GetWindowStats(const std::string& name) const {
    std::shared_ptr<SampleRing> ring;
    {
        std::shared_lock<std::shared_mutex> rlock(map_mu_);
        auto it = windows_.find(name);
        if (it == windows_.end()) return {};
        ring = it->second;
    }
    std::vector<double> sorted;
    {
        std::lock_guard<std::mutex> slock(ring->slot_mu);
        if (ring->count == 0) return {};
        sorted.assign(ring->buffer.begin(),
                      ring->buffer.begin() + static_cast<std::ptrdiff_t>(ring->count));
    }
    std::sort(sorted.begin(), sorted.end());
    double sum = 0.0;
    for (double v : sorted) sum += v;
    auto pct = [&](double p) {
        size_t idx = static_cast<size_t>(std::ceil(p * static_cast<double>(sorted.size())));
        if (idx == 0) idx = 1;
        if (idx > sorted.size()) idx = sorted.size();
        return sorted[idx - 1];
    };
    WindowStats s;
    s.count = sorted.size();
    s.mean = sum / static_cast<double>(sorted.size());
    s.min = sorted.front();
    s.max = sorted.back();
    s.p95 = pct(0.95);
    s.p99 = pct(0.99);
    return s;
}

uint64_t MetricsRegistry::GetCounter(const std::string& name) const {
    std::shared_lock<std::shared_mutex> rlock(map_mu_);
    auto it = counters_.find(name);
    return it == counters_.end() ? 0 : it->second->load(std::memory_order_relaxed);
}

double MetricsRegistry::GetGauge(const std::string& name) const {
    std::shared_lock<std::shared_mutex> rlock(map_mu_);
    auto it = gauges_.find(name);
    return it == gauges_.end() ? 0.0 : it->second->load(std::memory_order_relaxed);
}

std::vector<CorrelatedMetricSample> MetricsRegistry::RecentCorrelatedSamples(
    size_t max_count) const {
    std::lock_guard<std::mutex> lock(correlated_mu_);
    if (correlated_count_ == 0 || correlated_ring_.empty()) {
        return {};
    }
    const size_t cap = correlated_ring_.size();
    const size_t total = correlated_count_;
    const size_t take = (max_count == 0 || max_count >= total) ? total : max_count;
    // Start index of oldest entry in ring:
    const size_t oldest = (correlated_write_index_ + cap - total) % cap;
    const size_t start = (oldest + (total - take)) % cap;
    std::vector<CorrelatedMetricSample> out;
    out.reserve(take);
    for (size_t i = 0; i < take; ++i) {
        out.push_back(correlated_ring_[(start + i) % cap]);
    }
    return out;
}

std::string MetricsRegistry::ExportJsonSummary() const {
    // Snapshot shared_ptrs briefly under shared_lock so hot-path counter/gauge/sample updates
    // are NEVER blocked while sorting windows or formatting JSON.
    std::vector<std::pair<std::string, std::shared_ptr<std::atomic<uint64_t>>>> counter_snap;
    std::vector<std::pair<std::string, std::shared_ptr<std::atomic<double>>>> gauge_snap;
    std::vector<std::pair<std::string, std::shared_ptr<SampleRing>>> window_snap;
    {
        std::shared_lock<std::shared_mutex> rlock(map_mu_);
        counter_snap.reserve(counters_.size());
        for (const auto& kv : counters_) counter_snap.push_back(kv);
        gauge_snap.reserve(gauges_.size());
        for (const auto& kv : gauges_) gauge_snap.push_back(kv);
        window_snap.reserve(windows_.size());
        for (const auto& kv : windows_) window_snap.push_back(kv);
    }

    std::ostringstream oss;
    oss << "{\n  \"dropped_samples\": " << dropped_samples_.load(std::memory_order_relaxed)
        << ",\n  \"counters\": {";
    bool first = true;
    for (const auto& kv : counter_snap) {
        if (!first) oss << ",";
        first = false;
        oss << "\n    \"" << kv.first << "\": " << kv.second->load(std::memory_order_relaxed);
    }
    oss << "\n  },\n  \"gauges\": {";
    first = true;
    for (const auto& kv : gauge_snap) {
        if (!first) oss << ",";
        first = false;
        oss << "\n    \"" << kv.first << "\": "
            << SafeJsonDouble(kv.second->load(std::memory_order_relaxed));
    }
    oss << "\n  },\n  \"windows\": {";
    first = true;
    for (const auto& kv : window_snap) {
        std::vector<double> sorted;
        {
            std::lock_guard<std::mutex> slock(kv.second->slot_mu);
            if (kv.second->count == 0) continue;
            sorted.assign(kv.second->buffer.begin(),
                          kv.second->buffer.begin() +
                              static_cast<std::ptrdiff_t>(kv.second->count));
        }
        std::sort(sorted.begin(), sorted.end());
        double sum = 0.0;
        for (double v : sorted) sum += v;
        auto pct = [&](double p) {
            size_t idx = static_cast<size_t>(std::ceil(p * static_cast<double>(sorted.size())));
            if (idx == 0) idx = 1;
            if (idx > sorted.size()) idx = sorted.size();
            return sorted[idx - 1];
        };
        if (!first) oss << ",";
        first = false;
        oss << "\n    \"" << kv.first << "\": {"
            << "\"count\": " << sorted.size()
            << ", \"mean\": " << SafeJsonDouble(sum / static_cast<double>(sorted.size()))
            << ", \"p95\": " << SafeJsonDouble(pct(0.95))
            << ", \"p99\": " << SafeJsonDouble(pct(0.99))
            << ", \"max\": " << SafeJsonDouble(sorted.back()) << "}";
    }
    oss << "\n  }\n}\n";
    return oss.str();
}

void MetricsRegistry::Reset() {
    {
        std::unique_lock<std::shared_mutex> wlock(map_mu_);
        windows_.clear();
        counters_.clear();
        gauges_.clear();
    }
    {
        std::lock_guard<std::mutex> clock_lock(correlated_mu_);
        correlated_write_index_ = 0;
        correlated_count_ = 0;
    }
    dropped_samples_.store(0, std::memory_order_relaxed);
}

int64_t MonotonicNowNs() {
    struct timespec ts {};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + static_cast<int64_t>(ts.tv_nsec);
}

void SleepUntilMonotonicNs(int64_t target_ns) {
    if (target_ns <= 0) return;
    struct timespec ts {};
    ts.tv_sec = static_cast<time_t>(target_ns / 1000000000LL);
    ts.tv_nsec = static_cast<long>(target_ns % 1000000000LL);
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {
        // Retry until absolute monotonic target is reached.
    }
}

LinuxMonotonicWallClock::LinuxMonotonicWallClock() {
    wake_fd_ = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    timer_fd_ = timerfd_create(CLOCK_MONOTONIC, TFD_NONBLOCK | TFD_CLOEXEC);
}

LinuxMonotonicWallClock::~LinuxMonotonicWallClock() {
    if (wake_fd_ >= 0) {
        close(wake_fd_);
        wake_fd_ = -1;
    }
    if (timer_fd_ >= 0) {
        close(timer_fd_);
        timer_fd_ = -1;
    }
}

void LinuxMonotonicWallClock::WakeUp() {
    if (wake_fd_ >= 0) {
        uint64_t one = 1;
        ssize_t r = write(wake_fd_, &one, sizeof(one));
        (void)r;
    }
}

void LinuxMonotonicWallClock::ClearWakeUp() {
    if (wake_fd_ >= 0) {
        uint64_t v = 0;
        while (read(wake_fd_, &v, sizeof(v)) > 0) {
            // Drain pending wakeup counter.
        }
    }
}

bool LinuxMonotonicWallClock::SleepUntilInterruptibleNs(int64_t target_ns) {
    if (wake_fd_ < 0 || timer_fd_ < 0) {
        SleepUntilMonotonicNs(target_ns);
        return false;
    }

    // Check if an interrupt wakeup is already pending before arming timer.
    {
        uint64_t v = 0;
        if (read(wake_fd_, &v, sizeof(v)) > 0 && v > 0) {
            return true;
        }
    }

    if (target_ns <= MonotonicNowNs()) {
        return false;
    }

    struct itimerspec its {};
    its.it_value.tv_sec = static_cast<time_t>(target_ns / 1000000000LL);
    its.it_value.tv_nsec = static_cast<long>(target_ns % 1000000000LL);
    if (its.it_value.tv_sec == 0 && its.it_value.tv_nsec == 0) {
        its.it_value.tv_nsec = 1;  // Ensure timerfd_settime arms rather than disarms.
    }
    if (timerfd_settime(timer_fd_, TFD_TIMER_ABSTIME, &its, nullptr) != 0) {
        SleepUntilMonotonicNs(target_ns);
        return false;
    }

    struct pollfd fds[2];
    fds[0].fd = wake_fd_;
    fds[0].events = POLLIN;
    fds[0].revents = 0;
    fds[1].fd = timer_fd_;
    fds[1].events = POLLIN;
    fds[1].revents = 0;

    while (true) {
        int rc = poll(fds, 2, -1);
        if (rc < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if ((fds[0].revents & (POLLERR | POLLHUP | POLLNVAL)) ||
            (fds[1].revents & (POLLERR | POLLHUP | POLLNVAL))) {
            break;
        }
        if (fds[0].revents & POLLIN) {
            uint64_t v = 0;
            ssize_t r = read(wake_fd_, &v, sizeof(v));
            (void)r;
            // Disarm timerfd cleanly.
            struct itimerspec disarm {};
            timerfd_settime(timer_fd_, 0, &disarm, nullptr);
            return true;
        }
        if (fds[1].revents & POLLIN) {
            uint64_t exp = 0;
            ssize_t r = read(timer_fd_, &exp, sizeof(exp));
            (void)r;
            return false;
        }
    }
    return false;
}

}  // namespace gs
