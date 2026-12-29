#include <cerrno>
#include <cmath>
#include <ctime>
#include <sstream>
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
    double h = (std::abs(cos_lat) > 1e-10)
                   ? (p / cos_lat - n)
                   : (ecef.z / sin_lat - n * (1.0 - kWgs84E2));
    return {lon * 180.0 / kPiD, lat * 180.0 / kPiD, h};
}

std::optional<Vec3d> Wgs84ToEnu(const Wgs84Coord& point, const EnuOrigin& origin,
                                std::string* error_out) {
    if (!origin.has_georef) {
        if (error_out) *error_out = "EnuOrigin lacks georeference; WGS84->ENU disabled";
        return std::nullopt;
    }
    Wgs84Coord pt_ellip = point;
    Wgs84Coord orig_ellip = origin.wgs84;
    if (origin.elevation_datum == "orthometric") {
        pt_ellip.height_m += origin.geoid_undulation_m;
        orig_ellip.height_m += origin.geoid_undulation_m;
    }
    EcefCoord p_ecef = Wgs84ToEcef(pt_ellip);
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

    Wgs84Coord res = EcefToWgs84({o_ecef.x + dx, o_ecef.y + dy, o_ecef.z + dz});
    if (origin.elevation_datum == "orthometric") {
        res.height_m -= origin.geoid_undulation_m;
    }
    return res;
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
    TransformLookupResult res;
    res.origin_version = origin_version_;
    if (target == source) {
        if (nodes_.find(source) == nodes_.end() && source != "world") {
            res.error = "Unknown frame: " + source;
            return res;
        }
        res.valid = true;
        res.transform = Transform3f::Identity();
        if (auto it = nodes_.find(source); it != nodes_.end()) {
            if (expected_source_gen != 0 && it->second.generation != expected_source_gen) {
                res.valid = false;
                res.error = "Generation mismatch for frame: " + source;
                return res;
            }
            res.source_time_ns = it->second.source_time_ns;
            res.calibration_version = it->second.calibration_version;
        }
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
    }

    std::vector<std::string> s_chain, t_chain;
    std::vector<Transform3f> s_to_root, t_to_root;
    if (!collect_chain(source, s_chain, s_to_root, res.error)) return res;
    if (!collect_chain(target, t_chain, t_to_root, res.error)) return res;

    // Find lowest common ancestor.
    for (size_t si = 0; si < s_chain.size(); ++si) {
        for (size_t ti = 0; ti < t_chain.size(); ++ti) {
            if (s_chain[si] == t_chain[ti]) {
                // T_lca_source = s_to_root[si], T_lca_target = t_to_root[ti]
                // T_target_source = inverse(T_lca_target) * T_lca_source
                res.transform = t_to_root[ti].Inverse() * s_to_root[si];
                res.valid = true;
                return res;
            }
        }
    }
    res.error = "Disconnected transform frames: " + target + " and " + source;
    return res;
}

void MetricsRegistry::RecordSample(const std::string& name, double value) {
    std::unique_lock<std::mutex> lock(mu_, std::try_to_lock);
    if (!lock.owns_lock()) {
        dropped_samples_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    auto& vec = windows_[name];
    if (vec.size() >= max_window_samples_) {
        vec.erase(vec.begin());
    }
    vec.push_back(value);
}

void MetricsRegistry::IncrementCounter(const std::string& name, uint64_t delta) {
    std::lock_guard<std::mutex> lock(mu_);
    counters_[name] += delta;
}

void MetricsRegistry::SetGauge(const std::string& name, double value) {
    std::lock_guard<std::mutex> lock(mu_);
    gauges_[name] = value;
}

WindowStats MetricsRegistry::GetWindowStats(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = windows_.find(name);
    if (it == windows_.end() || it->second.empty()) return {};
    std::vector<double> sorted = it->second;
    std::sort(sorted.begin(), sorted.end());
    double sum = 0.0;
    for (double v : sorted) sum += v;
    auto pct = [&](double p) {
        size_t idx = static_cast<size_t>(std::ceil(p * static_cast<double>(sorted.size()))) ;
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
    std::lock_guard<std::mutex> lock(mu_);
    auto it = counters_.find(name);
    return it == counters_.end() ? 0 : it->second;
}

double MetricsRegistry::GetGauge(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = gauges_.find(name);
    return it == gauges_.end() ? 0.0 : it->second;
}

std::string MetricsRegistry::ExportJsonSummary() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::ostringstream oss;
    oss << "{\n  \"dropped_samples\": " << dropped_samples_.load() << ",\n  \"counters\": {";
    bool first = true;
    for (const auto& kv : counters_) {
        if (!first) oss << ",";
        first = false;
        oss << "\n    \"" << kv.first << "\": " << kv.second;
    }
    oss << "\n  },\n  \"gauges\": {";
    first = true;
    for (const auto& kv : gauges_) {
        if (!first) oss << ",";
        first = false;
        oss << "\n    \"" << kv.first << "\": " << kv.second;
    }
    oss << "\n  },\n  \"windows\": {";
    first = true;
    for (const auto& kv : windows_) {
        if (kv.second.empty()) continue;
        std::vector<double> sorted = kv.second;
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
            << ", \"mean\": " << (sum / static_cast<double>(sorted.size()))
            << ", \"p95\": " << pct(0.95)
            << ", \"p99\": " << pct(0.99)
            << ", \"max\": " << sorted.back() << "}";
    }
    oss << "\n  }\n}\n";
    return oss.str();
}

void MetricsRegistry::Reset() {
    std::lock_guard<std::mutex> lock(mu_);
    windows_.clear();
    counters_.clear();
    gauges_.clear();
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

}  // namespace gs
