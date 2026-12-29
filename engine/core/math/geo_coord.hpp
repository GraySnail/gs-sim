#pragma once

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/core/math/math_types.hpp"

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
        double ts = static_cast<double>(tile_size_m);
        int32_t tx = static_cast<int32_t>(std::floor(enu.x / ts));
        int32_t ty = static_cast<int32_t>(std::floor(enu.y / ts));
        float lx = static_cast<float>(enu.x - static_cast<double>(tx) * ts);
        float ly = static_cast<float>(enu.y - static_cast<double>(ty) * ts);
        // Handle floating-point rounding right onto tile_size boundary.
        if (lx >= tile_size_m) {
            lx -= tile_size_m;
            ++tx;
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

    // Relative position (this - origin_pos) without subtracting two large world floats.
    Vec3f RelativeTo(const ChunkedEnuPos& ref) const {
        int64_t dx_tiles = static_cast<int64_t>(tile_x) - static_cast<int64_t>(ref.tile_x);
        int64_t dy_tiles = static_cast<int64_t>(tile_y) - static_cast<int64_t>(ref.tile_y);
        float rx = static_cast<float>(dx_tiles) * tile_size + (local.x - ref.local.x);
        float ry = static_cast<float>(dy_tiles) * tile_size + (local.y - ref.local.y);
        float rz = local.z - ref.local.z;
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
    };

    bool AddOrUpdateFrame(const FrameNode& node, std::string* error_out = nullptr);
    void SetOriginVersion(uint32_t version) { origin_version_ = version; }

    // Lookup T_target_source (transforms points in source into target).
    TransformLookupResult Lookup(const std::string& target,
                                 const std::string& source,
                                 uint32_t expected_source_gen = 0) const;

private:
    std::unordered_map<std::string, FrameNode> nodes_;
    uint32_t origin_version_ = 1;
};

}  // namespace gs
