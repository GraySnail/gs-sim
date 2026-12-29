#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/core/math/geo_coord.hpp"
#include "engine/core/math/math_types.hpp"
#include "engine/core/types/common_types.hpp"

namespace gs {

namespace SemanticClassId {
constexpr uint32_t kUnknown = 0;
constexpr uint32_t kRoad = 1;
constexpr uint32_t kLaneMarking = 2;
constexpr uint32_t kCurb = 3;
constexpr uint32_t kGuardrail = 4;
constexpr uint32_t kBuilding = 5;
constexpr uint32_t kTrafficSign = 6;
constexpr uint32_t kVehicle = 7;
constexpr uint32_t kPedestrian = 8;
constexpr uint32_t kVegetation = 9;
}  // namespace SemanticClassId

namespace BuiltinMeshId {
constexpr uint32_t kRoadSegment = 1;
constexpr uint32_t kSedanVehicle = 2;
constexpr uint32_t kPedestrian = 3;
constexpr uint32_t kBuilding = 4;
constexpr uint32_t kTrafficSign = 5;
constexpr uint32_t kCurb = 6;
constexpr uint32_t kGuardrail = 7;
// High-detail photoreal sculpted assets
constexpr uint32_t kDetailedSedan = 101;
constexpr uint32_t kDetailedSuv = 102;
constexpr uint32_t kDetailedUrbanRoad = 103;
constexpr uint32_t kDetailedBuilding = 104;
constexpr uint32_t kDetailedTree = 105;
constexpr uint32_t kDetailedTrafficLightGantry = 106;
}  // namespace BuiltinMeshId

// Stable photoreal material slot IDs shared between sim_assets geometry builders and Vulkan renderer.
enum class PhotorealMaterialSlot : uint32_t {
    kAsphalt = 1,            // Asphalt Road (asphalt)
    kConcrete = 2,           // Concrete Sidewalk / Curb (concrete)
    kPaintRed = 3,           // Car Paint Red Metallic Clearcoat (paint_red)
    kPaintSilver = 4,        // Car Paint Silver Metallic Clearcoat (paint_silver)
    kCarGlass = 5,           // Automotive Tinted Glass (car_glass)
    kCarInterior = 6,        // Dark Cabin Interior / Matte Trim (car_interior)
    kTireRubber = 7,         // Rubber Tire (tire_rubber)
    kChromeAlloy = 8,        // Brushed Alloy Rim / Chrome (chrome_alloy)
    kEmissiveHeadlight = 9,  // Emissive Headlight LED (emissive_headlight)
    kEmissiveTaillight = 10, // Emissive Brake/Taillight LED (emissive_taillight)
    kBuildingWall = 11,      // Building Brick/Plaster Facade (building_wall)
    kBuildingGlass = 12,     // Building Architectural Window Glass (building_glass)
    kTreeBark = 13,          // Tree Bark (tree_bark)
    kPaintBlue = 14,         // Car Paint Blue Metallic Clearcoat (paint_blue)
    kPaintWhite = 15,        // Car Paint White Metallic Clearcoat (paint_white)
    kPaintDark = 16,         // Car Paint Dark Metallic Clearcoat (paint_dark)
    kTreeFoliage = 17,       // Tree Foliage (tree_foliage)
    kMetalDark = 18,         // Traffic Light Housing / Metallic Pole (metal_dark)
    kEmissiveGreen = 19,     // Emissive Traffic Green (emissive_green)
    kEmissiveRed = 20,       // Emissive Traffic Red (emissive_red)
    kEmissiveYellow = 21,    // Emissive Traffic Yellow (emissive_yellow)
    kSignReflective = 22,    // Reflective License Plate / Road Sign (sign_reflective)
    kUrbanGround = 23,       // Urban Ground / Grass Verge (urban_ground)
};

constexpr uint32_t ToMaterialId(PhotorealMaterialSlot slot) {
    return static_cast<uint32_t>(slot);
}

// Canonical mapping from PhotorealMaterialSlot (1..23) to physical BuiltinMaterialId (1..8)
// shared by PhotorealVulkanRenderer and GPU ranging sensors (LiDAR / Radar) so all domains
// resolve identical material physics without ID collisions.
// BuiltinMaterialId values (engine/materials/material_database.hpp):
//   1=kAsphalt, 2=kConcrete, 3=kCarPaint, 4=kAutomotiveGlass,
//   5=kRetroreflectiveSign, 6=kPedestrianRubber, 7=kVegetation, 8=kRoadMarkingPaint.
constexpr uint32_t PhotorealSlotToBuiltinMaterialId(uint32_t slot) {
    switch (slot) {
        case static_cast<uint32_t>(PhotorealMaterialSlot::kAsphalt):
            return 1u;  // BuiltinMaterialId::kAsphalt
        case static_cast<uint32_t>(PhotorealMaterialSlot::kConcrete):
        case static_cast<uint32_t>(PhotorealMaterialSlot::kBuildingWall):
            return 2u;  // BuiltinMaterialId::kConcrete
        case static_cast<uint32_t>(PhotorealMaterialSlot::kPaintRed):
        case static_cast<uint32_t>(PhotorealMaterialSlot::kPaintSilver):
        case static_cast<uint32_t>(PhotorealMaterialSlot::kChromeAlloy):
        case static_cast<uint32_t>(PhotorealMaterialSlot::kPaintBlue):
        case static_cast<uint32_t>(PhotorealMaterialSlot::kPaintWhite):
        case static_cast<uint32_t>(PhotorealMaterialSlot::kPaintDark):
        case static_cast<uint32_t>(PhotorealMaterialSlot::kMetalDark):
            return 3u;  // BuiltinMaterialId::kCarPaint (painted/metallic vehicle & poles)
        case static_cast<uint32_t>(PhotorealMaterialSlot::kCarGlass):
        case static_cast<uint32_t>(PhotorealMaterialSlot::kEmissiveHeadlight):
        case static_cast<uint32_t>(PhotorealMaterialSlot::kEmissiveTaillight):
        case static_cast<uint32_t>(PhotorealMaterialSlot::kBuildingGlass):
        case static_cast<uint32_t>(PhotorealMaterialSlot::kEmissiveGreen):
        case static_cast<uint32_t>(PhotorealMaterialSlot::kEmissiveRed):
        case static_cast<uint32_t>(PhotorealMaterialSlot::kEmissiveYellow):
            return 4u;  // BuiltinMaterialId::kAutomotiveGlass (glass & optical lenses)
        case static_cast<uint32_t>(PhotorealMaterialSlot::kSignReflective):
            return 5u;  // BuiltinMaterialId::kRetroreflectiveSign
        case static_cast<uint32_t>(PhotorealMaterialSlot::kCarInterior):
        case static_cast<uint32_t>(PhotorealMaterialSlot::kTireRubber):
            return 6u;  // BuiltinMaterialId::kPedestrianRubber (rubber / matte polymer)
        case static_cast<uint32_t>(PhotorealMaterialSlot::kTreeBark):
        case static_cast<uint32_t>(PhotorealMaterialSlot::kTreeFoliage):
        case static_cast<uint32_t>(PhotorealMaterialSlot::kUrbanGround):
            return 7u;  // BuiltinMaterialId::kVegetation
        default:
            return 2u;  // BuiltinMaterialId::kConcrete fallback
    }
}

constexpr uint32_t PhotorealSlotToBuiltinMaterialId(PhotorealMaterialSlot slot) {
    return PhotorealSlotToBuiltinMaterialId(static_cast<uint32_t>(slot));
}

const char* PhotorealMaterialSlotName(PhotorealMaterialSlot slot);

enum class AssetCategory : uint8_t {
    kSedan = 0,
    kSuv = 1,
    kPedestrian = 2,
    kRoadSegment = 3,
    kBuilding = 4,
    kTrafficSign = 5,
    kCurb = 6,
    kGuardrail = 7,
    kVegetation = 8,
    kGeneric = 9,
};

struct MeshVertex {
    Vec3f position{};
    Vec3f normal{0.0f, 0.0f, 1.0f};
    Vec2f uv{};
    Vec4f color{1.0f, 1.0f, 1.0f, 1.0f};
};

// Per-triangle identity mapping preserved across LOD/proxy compilation.
struct PrimitiveMapping {
    uint32_t part_id = 0;
    uint32_t material_id = 1;
    uint32_t semantic_class_id = 0;
    int64_t source_road_id = 0;
    int32_t source_lane_id = 0;
    int32_t gltf_material_index = -1;
};

enum class AlphaMode : uint8_t {
    kOpaque = 0,
    kMask = 1,
    kBlend = 2,
};

struct MeshTextureRef {
    std::string resolved_path;           // Resolved absolute path on disk (for external glTF URIs)
    std::string mime_type;               // e.g. "image/png", "image/jpeg"
    std::vector<uint8_t> embedded_bytes; // Raw encoded PNG/JPEG bytes from GLB bufferView or data URI
    bool IsValid() const { return !resolved_path.empty() || !embedded_bytes.empty(); }
};

struct MeshMaterialPbr {
    std::string name;
    std::array<float, 4> base_color_factor{1.0f, 1.0f, 1.0f, 1.0f};
    float metallic_factor = 0.0f;
    float roughness_factor = 0.8f;
    std::array<float, 3> emissive_factor{0.0f, 0.0f, 0.0f};
    AlphaMode alpha_mode = AlphaMode::kOpaque;
    float alpha_cutoff = 0.5f;
    float ior = 1.5f;
    float transmission_factor = 0.0f;
    float subsurface_factor = 0.0f;
    bool double_sided = false;
    MeshTextureRef base_color_tex;
    MeshTextureRef normal_tex;
    MeshTextureRef orm_tex;       // glTF metallicRoughness (G=roughness, B=metallic, optional R=AO)
    MeshTextureRef emissive_tex;
};

struct MeshGeometry {
    std::vector<MeshVertex> vertices;
    std::vector<uint32_t> indices;  // Triangle list (multiple of 3)
    std::vector<PrimitiveMapping> primitive_mappings;  // One per triangle (indices.size() / 3)
    Aabb3f bounds{};
    bool has_vertex_color = false;

    size_t TriangleCount() const { return indices.size() / 3; }
    void RecomputeBounds();
    bool Validate(bool require_primitive_mappings = true,
                  std::string* error_out = nullptr) const;
};

struct MeshLod {
    uint32_t lod_level = 0;
    float max_screen_error_px = 1.0f;
    MeshGeometry geometry;
};

struct MeshAsset {
    uint32_t mesh_id = 0;
    std::string asset_id;
    uint32_t version = 1;
    AssetCategory category = AssetCategory::kGeneric;
    std::string unit = "meters";
    std::string coord_frame = "enu";  // +X East, +Y North, +Z Up
    std::string source = "builtin";
    std::string license = "Apache-2.0";

    // Independent visual LOD chain, collision proxy, and ranging (raytracing) proxy.
    std::vector<MeshLod> visual_lods;
    MeshGeometry collision_proxy;
    MeshGeometry ranging_proxy;
    std::vector<MeshMaterialPbr> materials;

    bool Validate(bool enforce_budget = true, std::string* error_out = nullptr) const;
    static uint32_t TriangleBudgetFor(AssetCategory category, uint32_t lod_level);
};

// Runtime file dependency declared in a standalone map.json package.
struct MapFileEntry {
    std::string id;
    std::string relative_path;
    std::string sha256;      // Optional lowercase hex SHA-256 digest
    std::string role;        // e.g. "tile", "road", "collision", "sensor_proxy", "asset"
    bool required = true;
};

struct MapChunkManifestEntry {
    int32_t tile_x = 0;
    int32_t tile_y = 0;
    std::string chunk_id;
    std::string visual_path;
    std::string collision_path;
    std::string ranging_path;
    std::string sha256;
    Aabb3f bounds{};
    bool required = true;
};

struct MapPackageManifest {
    uint32_t schema_version = 1;
    std::string map_id;
    std::string map_version;
    std::string delivery_type = "runtime_slim";       // "runtime_slim", "full_authoring", "builtin"
    std::string acceptance_status = "runtime_verified";  // "runtime_verified", "offline_candidate"
    EnuOrigin enu_origin{};
    float tile_size_m = kDefaultEnuTileSizeM;
    std::string root_directory;
    std::string road_source_path;
    std::vector<MapFileEntry> files;
    std::vector<MapChunkManifestEntry> chunks;
    bool is_builtin = false;
};

struct MapLoadResult {
    bool ok = false;
    SimErrorCode error_code = SimErrorCode::kOk;
    std::string field_path;
    std::string conflicting_value;
    std::string message;
    MapPackageManifest manifest;
};

// Pure C++17 SHA-256 & path-safety utilities (shared with config_loader).
std::string ComputeBytesSha256Hex(const uint8_t* data, size_t size);
std::optional<std::string> ComputeFileSha256Hex(const std::string& file_path,
                                                std::string* error_out = nullptr);
bool IsRelativePathSafeWithinRoot(const std::string& root_dir,
                                  const std::string& rel_path,
                                  std::string* resolved_path_out = nullptr,
                                  std::string* error_out = nullptr);

// Load glTF 2.0 (.gltf or binary .glb) mesh asset with unit/axis/normal/budget validation.
std::optional<MeshAsset> LoadGltfOrGlbMesh(const std::string& file_path,
                                           AssetCategory category = AssetCategory::kGeneric,
                                           bool convert_yup_to_enu_zup = true,
                                           std::string* error_out = nullptr);

// Load standalone map.json package or builtin/straight_road_v1 with path-traversal and SHA-256 checks.
MapLoadResult LoadMapPackage(const std::string& map_package_ref,
                             const std::string& base_dir = "",
                             const std::string& expected_map_version = "",
                             bool allow_candidate = true);

// Built-in procedural & standard mesh asset library.
class MeshAssetLibrary {
public:
    explicit MeshAssetLibrary(bool register_builtins = true);

    bool RegisterAsset(MeshAsset asset, std::string* error_out = nullptr);
    const MeshAsset* FindById(uint32_t mesh_id) const;
    const MeshAsset* FindByAssetId(const std::string& asset_id) const;
    size_t Count() const { return assets_.size(); }

    void RegisterBuiltinMeshes();

    static MeshAsset BuildRoadSegmentMesh(float length_m = 100.0f, float width_m = 14.0f);
    static MeshAsset BuildSedanVehicleMesh();
    static MeshAsset BuildPedestrianMesh();
    static MeshAsset BuildBuildingMesh(float width_m = 16.0f, float depth_m = 12.0f, float height_m = 15.0f);
    static MeshAsset BuildTrafficSignMesh();
    static MeshAsset BuildCurbMesh(float length_m = 20.0f);
    static MeshAsset BuildGuardrailMesh(float length_m = 20.0f);

    // Load glTF 2.0 (.gltf with external .bin or embedded .glb) with node hierarchy & ENU Z-up conversion.
    static std::optional<MeshAsset> LoadGltfOrGlb(const std::string& file_path,
                                                  AssetCategory category = AssetCategory::kGeneric,
                                                  bool convert_yup_to_enu_zup = true,
                                                  std::string* error_out = nullptr);

    // High-detail sculpted multi-part 3D vehicles & complete urban street geometry.
    static MeshAsset BuildDetailedSedanMesh(
        uint32_t body_paint_mat_id = ToMaterialId(PhotorealMaterialSlot::kPaintRed));
    static MeshAsset BuildDetailedSuvMesh(
        uint32_t body_paint_mat_id = ToMaterialId(PhotorealMaterialSlot::kPaintBlue));
    static MeshAsset BuildDetailedUrbanRoadSegmentMesh(float length_m = 200.0f,
                                                       float road_width_m = 14.0f,
                                                       float sidewalk_width_m = 4.0f);
    static MeshAsset BuildDetailedBuildingMesh(
        float width_x = 18.0f,
        float depth_y = 14.0f,
        float height_z = 16.0f,
        uint32_t wall_mat_id = ToMaterialId(PhotorealMaterialSlot::kBuildingWall),
        uint32_t floors = 4);
    static MeshAsset BuildDetailedTreeMesh(float height_m = 8.5f, uint32_t seed = 1);
    static MeshAsset BuildDetailedTrafficLightGantryMesh(float arm_length_m = 7.5f,
                                                         bool green_on = true);

private:
    std::unordered_map<uint32_t, MeshAsset> assets_;
    std::unordered_map<std::string, uint32_t> name_to_id_;
};

}  // namespace gs
