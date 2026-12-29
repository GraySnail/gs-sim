#pragma once

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/core/math/math_types.hpp"
#include "engine/core/time/rational_time.hpp"

namespace gs {

constexpr float kDefaultEnuTileSizeM = 256.0f;

// WGS84 geodetic coordinates in double precision (degrees, degrees, meters ellipsoidal height).
struct Wgs84Coord {
    double lon_deg = 0.0;
    double lat_deg = 0.0;
    double height_m = 0.0;
};

// Earth-Centered Earth-Fixed Cartesian coordinates in double precision (meters).
struct EcefCoord {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

// ENU map origin.
// Note: Wgs84Coord::height_m passed to/from Wgs84ToEnu/EnuToWgs84 is always WGS84
// ellipsoidal height (meters). When EnuOrigin::elevation_datum == "orthometric",
// EnuOrigin::wgs84.height_m is interpreted as orthometric (MSL) height and converted
// once to ellipsoidal height via h_ellip = H_ortho + geoid_undulation_m.
struct EnuOrigin {
    bool has_georef = false;
    Wgs84Coord wgs84{};
    std::string projection = "local_enu";
    std::string elevation_datum = "ellipsoidal";
    double geoid_undulation_m = 0.0;
    uint32_t origin_version = 1;
};

// Large-scene ENU coordinate: integer tile index (floor) + local float32 in [0, tile_size).
struct ChunkedEnuPos {
    int32_t tile_x = 0;
    int32_t tile_y = 0;
    Vec3f local{};
    float tile_size = kDefaultEnuTileSizeM;

    static ChunkedEnuPos FromEnuDouble(const Vec3d& enu, float tile_size_m = kDefaultEnuTileSizeM) {
        if (tile_size_m <= 0.0f) {
            tile_size_m = kDefaultEnuTileSizeM;
        }
        double ts = static_cast<double>(tile_size_m);
        int32_t tx = static_cast<int32_t>(std::floor(enu.x / ts));
        int32_t ty = static_cast<int32_t>(std::floor(enu.y / ts));
        float lx = static_cast<float>(enu.x - static_cast<double>(tx) * ts);
        float ly = static_cast<float>(enu.y - static_cast<double>(ty) * ts);
        // Handle floating-point rounding slightly below 0 or right onto tile_size boundary.
        if (lx < 0.0f) {
            lx += tile_size_m;
            --tx;
        }
        if (lx >= tile_size_m) {
            lx -= tile_size_m;
            ++tx;
        }
        if (ly < 0.0f) {
            ly += tile_size_m;
            --ty;
        }
        if (ly >= tile_size_m) {
            ly -= tile_size_m;
            ++ty;
        }
        return {tx, ty, {lx, ly, static_cast<float>(enu.z)}, tile_size_m};
    }

    static ChunkedEnuPos FromEnuFloat(const Vec3f& enu, float tile_size_m = kDefaultEnuTileSizeM) {
        return FromEnuDouble({enu.x, enu.y, enu.z}, tile_size_m);
    }

    // Relative position (this - ref) without subtracting two large world floats.
    Vec3f RelativeTo(const ChunkedEnuPos& ref) const {
        if (tile_size != ref.tile_size) {
            const Vec3d self_d = ToEnuDouble();
            const Vec3d ref_d = ref.ToEnuDouble();
            return {
                static_cast<float>(self_d.x - ref_d.x),
                static_cast<float>(self_d.y - ref_d.y),
                static_cast<float>(self_d.z - ref_d.z),
            };
        }
        int64_t dx_tiles = static_cast<int64_t>(tile_x) - static_cast<int64_t>(ref.tile_x);
        int64_t dy_tiles = static_cast<int64_t>(tile_y) - static_cast<int64_t>(ref.tile_y);
        double ts = static_cast<double>(tile_size);
        float rx = static_cast<float>(static_cast<double>(dx_tiles) * ts +
                                      (static_cast<double>(local.x) - static_cast<double>(ref.local.x)));
        float ry = static_cast<float>(static_cast<double>(dy_tiles) * ts +
                                      (static_cast<double>(local.y) - static_cast<double>(ref.local.y)));
        float rz = static_cast<float>(static_cast<double>(local.z) - static_cast<double>(ref.local.z));
        return {rx, ry, rz};
    }

    Vec3d ToEnuDouble() const {
        double ts = static_cast<double>(tile_size);
        return {
            static_cast<double>(tile_x) * ts + static_cast<double>(local.x),
            static_cast<double>(tile_y) * ts + static_cast<double>(local.y),
            static_cast<double>(local.z),
        };
    }

    Vec3f ToEnuFloat() const {
        Vec3d d = ToEnuDouble();
        return {static_cast<float>(d.x), static_cast<float>(d.y), static_cast<float>(d.z)};
    }
};

struct RoadCoord {
    int64_t road_id = 0;
    int32_t lane_id = 0;
    float s = 0.0f;
    float t = 0.0f;
    float h = 0.0f;
};

// Standard vehicle-to-camera optical frame rotation for a forward-looking camera:
// Vehicle: x forward, y left, z up
// Camera optical: x right, y down, z forward
// Thus: cam_x = -veh_y, cam_y = -veh_z, cam_z = veh_x => T_V_C maps C->V:
// veh_x = cam_z, veh_y = -cam_x, veh_z = -cam_y.
Transform3f MakeForwardCameraExtrinsics(const Vec3f& mount_in_vehicle,
                                        float yaw_rad = 0.0f,
                                        float pitch_rad = 0.0f,
                                        float roll_rad = 0.0f);

// Double-precision WGS84 <-> ECEF <-> ENU conversions (WGS84 ellipsoid).
EcefCoord Wgs84ToEcef(const Wgs84Coord& wgs);
Wgs84Coord EcefToWgs84(const EcefCoord& ecef);
std::optional<Vec3d> Wgs84ToEnu(const Wgs84Coord& point, const EnuOrigin& origin,
                                std::string* error_out = nullptr);
std::optional<Wgs84Coord> EnuToWgs84(const Vec3d& enu, const EnuOrigin& origin,
                                     std::string* error_out = nullptr);

// Transform graph with Lookup(target, source) validation (missing, generation mismatch, cycle, multi-parent).
struct TransformLookupResult {
    bool valid = false;
    Transform3f transform = Transform3f::Identity();
    int64_t source_time_ns = 0;
    uint32_t calibration_version = 0;
    uint32_t origin_version = 0;
    std::string error;
    uint64_t snapshot_id = 0;
};

class TransformGraph {
public:
    struct FrameNode {
        std::string name;
        std::string parent;
        Transform3f t_parent_node;
        uint32_t generation = 1;
        int64_t source_time_ns = 0;
        uint32_t calibration_version = 1;
        uint64_t snapshot_id = 0;
        uint32_t expected_parent_generation = 0;  // 0 = wildcard; non-zero = enforce parent generation
        bool is_static = false;
    };

    bool AddOrUpdateFrame(const FrameNode& node, std::string* error_out = nullptr);
    void SetOriginVersion(uint32_t version) { origin_version_ = version; }

    // Lookup T_target_source (transforms points in source into target).
    // Validates source generation, intermediate parent generations, and chain timestamp/snapshot consistency.
    TransformLookupResult Lookup(const std::string& target,
                                 const std::string& source,
                                 uint32_t expected_source_gen = 0) const;

    // Time- and snapshot-aware lookup T_target_source.
    // Validates all traversed non-static frames match expected_time_ns (when >= 0),
    // expected_snapshot_id (when != 0), parent generation links, and optional per-frame generations.
    TransformLookupResult Lookup(
        const std::string& target,
        const std::string& source,
        int64_t expected_time_ns,
        uint64_t expected_snapshot_id,
        uint32_t expected_source_gen = 0,
        const std::unordered_map<std::string, uint32_t>& expected_frame_generations = {}) const;

    TransformLookupResult LookupAt(
        const std::string& target,
        const std::string& source,
        RationalTime query_time,
        uint64_t expected_snapshot_id = 0,
        uint32_t expected_source_gen = 0,
        const std::unordered_map<std::string, uint32_t>& expected_frame_generations = {}) const {
        return Lookup(target, source, query_time.ToNanosecondsFloor(),
                      expected_snapshot_id, expected_source_gen, expected_frame_generations);
    }

private:
    std::unordered_map<std::string, FrameNode> nodes_;
    uint32_t origin_version_ = 1;
};

}  // namespace gs
