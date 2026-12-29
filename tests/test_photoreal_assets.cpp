#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "engine/assets/mesh_asset.hpp"
#include "engine/assets/texture_loader.hpp"

using namespace gs;
namespace fs = std::filesystem;

namespace {

fs::path AssetLibraryPath(const std::string& rel) {
#ifdef GS_SOURCE_DIR
    fs::path p = fs::path(GS_SOURCE_DIR) / "asset_library" / rel;
    if (fs::exists(p)) return p;
#endif
    return fs::path("asset_library") / rel;
}

std::set<uint32_t> CollectMaterialIds(const MeshGeometry& geom) {
    std::set<uint32_t> mats;
    for (const auto& pm : geom.primitive_mappings) {
        mats.insert(pm.material_id);
    }
    return mats;
}

void VerifyMeshGeometryQuality(const MeshGeometry& geom, const std::string& label) {
    std::string err;
    ASSERT_TRUE(geom.Validate(true, &err)) << label << ": " << err;
    EXPECT_GT(geom.TriangleCount(), 0u) << label;
    EXPECT_TRUE(geom.bounds.IsValid()) << label;
    for (size_t i = 0; i < geom.vertices.size(); ++i) {
        const auto& v = geom.vertices[i];
        EXPECT_TRUE(std::isfinite(v.uv.x) && std::isfinite(v.uv.y)) << label << " vertex " << i;
        float nlen = v.normal.Length();
        EXPECT_NEAR(nlen, 1.0f, 0.05f) << label << " vertex " << i;
    }
}

class ScopedTempDir {
public:
    explicit ScopedTempDir(const std::string& tag) {
        path_ = fs::temp_directory_path() / ("gs_sim_photoreal_" + tag);
        std::error_code ec;
        fs::remove_all(path_, ec);
        fs::create_directories(path_);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        fs::remove_all(path_, ec);
    }
    const fs::path& Path() const { return path_; }

private:
    fs::path path_;
};

}  // namespace

// ===========================================================================
// 1. Real CC0 Photogrammetry LDR Textures, Mipmaps, PBR Sets & BC5/BC7 Sizing
// ===========================================================================

TEST(PhotorealTextureTest, LoadsRealAsphaltJpgBaseColorAndNormalWithMipmaps) {
    const fs::path base_path = AssetLibraryPath("materials/asphalt/Asphalt020L/r1/BaseColor.jpg");
    const fs::path norm_path = AssetLibraryPath("materials/asphalt/Asphalt020L/r1/Normal.jpg");
    ASSERT_TRUE(fs::exists(base_path)) << "Missing CC0 texture: " << base_path;
    ASSERT_TRUE(fs::exists(norm_path)) << "Missing CC0 texture: " << norm_path;

    std::string err;
    auto base_tex = TextureLoader::LoadLdrTexture(base_path.string(), true, 512, &err);
    ASSERT_TRUE(base_tex.has_value()) << err;
    EXPECT_TRUE(base_tex->IsValid());
    EXPECT_EQ(base_tex->width, 512u);
    EXPECT_EQ(base_tex->height, 512u);
    EXPECT_EQ(base_tex->channels, 4u);
    EXPECT_TRUE(base_tex->is_srgb);

    base_tex->GenerateMipmaps(false);
    EXPECT_EQ(base_tex->MipCount(), ComputeMipLevelCount(512, 512));
    ASSERT_EQ(base_tex->mipmaps.size(), 10u);  // 512..1
    EXPECT_EQ(base_tex->mipmaps.front().width, 512u);
    EXPECT_EQ(base_tex->mipmaps.back().width, 1u);
    EXPECT_EQ(base_tex->mipmaps.back().height, 1u);
    for (const auto& mip : base_tex->mipmaps) {
        EXPECT_TRUE(mip.IsValid());
    }

    auto norm_tex = TextureLoader::LoadLdrTexture(norm_path.string(), false, 512, &err);
    ASSERT_TRUE(norm_tex.has_value()) << err;
    EXPECT_TRUE(norm_tex->IsValid());
    EXPECT_FALSE(norm_tex->is_srgb);
    norm_tex->GenerateMipmaps(true);
    ASSERT_EQ(norm_tex->mipmaps.size(), 10u);
    // Tangent-space normal map should predominantly point along +Z (blue channel > 128)
    const auto& last_mip = norm_tex->mipmaps.back().rgba8;
    EXPECT_GT(last_mip[2], 128u);
}

TEST(PhotorealTextureTest, ScansPbrRevisionDirectoriesAndReadsPhysicalCoverage) {
    std::string err;
    auto asphalt_set = TextureLoader::LoadPbrTextureSet(
        AssetLibraryPath("materials/asphalt/Asphalt020L/r1").string(), 256, true, &err);
    ASSERT_TRUE(asphalt_set.has_value()) << err;
    EXPECT_EQ(asphalt_set->asset_id, "Asphalt020L");
    EXPECT_NEAR(asphalt_set->physical_coverage_m.x, 4.6f, 1e-3f);
    EXPECT_NEAR(asphalt_set->physical_coverage_m.y, 4.6f, 1e-3f);
    EXPECT_TRUE(asphalt_set->HasBaseColor());
    EXPECT_TRUE(asphalt_set->HasNormal());
    EXPECT_TRUE(asphalt_set->HasRoughness());
    EXPECT_TRUE(asphalt_set->HasAo());
    EXPECT_GT(asphalt_set->base_color->MipCount(), 1u);

    auto ph_asphalt = TextureLoader::LoadPbrTextureSet(
        AssetLibraryPath("materials/asphalt/ph_asphalt_02/r1").string(), 256, true, &err);
    ASSERT_TRUE(ph_asphalt.has_value()) << err;
    EXPECT_TRUE(ph_asphalt->HasBaseColor());
    EXPECT_TRUE(ph_asphalt->HasNormal());
    EXPECT_TRUE(ph_asphalt->HasRoughness());
    EXPECT_TRUE(ph_asphalt->HasArm());
    EXPECT_NEAR(ph_asphalt->physical_coverage_m.x, 2.5f, 1e-3f);

    auto bricks = TextureLoader::LoadPbrTextureSet(
        AssetLibraryPath("materials/concrete/Bricks075A/r1").string(), 256, false, &err);
    ASSERT_TRUE(bricks.has_value()) << err;
    EXPECT_TRUE(bricks->HasBaseColor());
    EXPECT_TRUE(bricks->HasNormal());
    EXPECT_TRUE(bricks->HasRoughness());
    EXPECT_TRUE(bricks->HasAo());
}

TEST(PhotorealTextureTest, ComputesExactBc7AndBc5BlockContainerSizes) {
    // 2048x2048 single mip: (2048/4)*(2048/4)*16 = 512*512*16 = 4,194,304 bytes
    EXPECT_EQ(ComputeBc7ByteSize(2048, 2048, 1), 4194304ull);
    EXPECT_EQ(ComputeBc5ByteSize(2048, 2048, 1), 4194304ull);

    // Non-multiple-of-4 size: 5x5 -> 2x2 blocks -> 64 bytes
    EXPECT_EQ(ComputeBc7ByteSize(5, 5, 1), 64ull);
    EXPECT_EQ(ComputeBc5ByteSize(1, 1, 1), 16ull);

    // Full mip chain for 1024x1024 (11 mips)
    uint32_t mips = ComputeMipLevelCount(1024, 1024);
    EXPECT_EQ(mips, 11u);
    uint64_t bc7_full = ComputeBc7ByteSize(1024, 1024, mips);
    EXPECT_GT(bc7_full, ComputeBc7ByteSize(1024, 1024, 1));

    TextureBlockHeader hdr = TextureBlockHeader::Make(TextureBlockFormat::kBc7Srgb, 1024, 1024, mips);
    EXPECT_TRUE(hdr.IsValid());
    EXPECT_EQ(hdr.is_srgb, 1u);
    EXPECT_EQ(hdr.payload_bytes, bc7_full);

    TextureBlockHeader norm_hdr = TextureBlockHeader::Make(TextureBlockFormat::kBc5Unorm, 1024, 1024, mips);
    EXPECT_TRUE(norm_hdr.IsValid());
    EXPECT_EQ(norm_hdr.is_srgb, 0u);
    EXPECT_EQ(norm_hdr.payload_bytes, ComputeBc5ByteSize(1024, 1024, mips));
}

// ===========================================================================
// 2. Real CC0 HDRI Equirectangular Sky Panoramas
// ===========================================================================

TEST(PhotorealHdriTest, LoadsRealSkyHdriWithPeakRadianceAboveUnity) {
    const fs::path hdr_path =
        AssetLibraryPath("hdri/sky_sunny_partly_cloudy/r1/sky_sunny_partly_cloudy.hdr");
    ASSERT_TRUE(fs::exists(hdr_path)) << "Missing CC0 HDRI: " << hdr_path;

    std::string err;
    auto hdr = LoadHdrTexture(hdr_path.string(), 512, &err);
    ASSERT_TRUE(hdr.has_value()) << err;
    EXPECT_TRUE(hdr->IsValid());
    EXPECT_EQ(hdr->width, 512u);
    EXPECT_GT(hdr->height, 0u);
    EXPECT_EQ(hdr->channels, 4u);
    // Real sunny sky HDRI must contain true HDR sun radiance >> 1.0!
    EXPECT_GT(hdr->peak_luminance, 1.0f);
    EXPECT_GT(hdr->max_channel_radiance, 1.0f);
    EXPECT_GT(hdr->mean_luminance, 0.01f);

    Vec3f zenith = hdr->SampleEquirectangular({0.0f, 0.0f, 1.0f});
    EXPECT_TRUE(std::isfinite(zenith.x) && std::isfinite(zenith.y) && std::isfinite(zenith.z));
    EXPECT_GT(zenith.x + zenith.y + zenith.z, 0.0f);
}

TEST(PhotorealHdriTest, LoadsUrbanStreetHdris) {
    for (const char* rel : {
             "hdri/urban_street_01/r1/urban_street_01.hdr",
             "hdri/urban_street_02/r1/urban_street_02.hdr",
         }) {
        const fs::path p = AssetLibraryPath(rel);
        ASSERT_TRUE(fs::exists(p)) << "Missing HDRI: " << p;
        std::string err;
        auto hdr = TextureLoader::LoadHdrTexture(p.string(), 256, &err);
        ASSERT_TRUE(hdr.has_value()) << rel << ": " << err;
        EXPECT_TRUE(hdr->IsValid());
        EXPECT_GT(hdr->peak_luminance, 1.0f) << rel;
    }
}

// ===========================================================================
// 3. Real Poly Haven glTF 2.0 (.gltf + external .bin) Loader Tests
// ===========================================================================

TEST(PhotorealGltfTest, LoadsRealPolyHavenStreetFurnitureModelsIntoEnuZup) {
    struct ModelExpect {
        const char* rel_path;
        size_t min_tris;
        float min_height_m;
    };
    const std::vector<ModelExpect> models = {
        {"models/street_furniture/concrete_road_barrier_02/r1/concrete_road_barrier_02.gltf", 10000, 0.8f},
        {"models/street_furniture/street_lamp_01/r1/street_lamp_01.gltf", 20000, 3.0f},
        {"models/street_furniture/fire_hydrant/r1/fire_hydrant.gltf", 50000, 0.6f},
    };

    for (const auto& m : models) {
        const fs::path p = AssetLibraryPath(m.rel_path);
        ASSERT_TRUE(fs::exists(p)) << "Missing Poly Haven glTF: " << p;

        std::string err;
        auto asset = MeshAssetLibrary::LoadGltfOrGlb(p.string(), AssetCategory::kGeneric, true, &err);
        ASSERT_TRUE(asset.has_value()) << m.rel_path << ": " << err;
        ASSERT_TRUE(asset->Validate(true, &err)) << m.rel_path << ": " << err;
        ASSERT_FALSE(asset->visual_lods.empty());

        const MeshGeometry& g = asset->visual_lods[0].geometry;
        VerifyMeshGeometryQuality(g, m.rel_path);
        EXPECT_GE(g.TriangleCount(), m.min_tris) << m.rel_path;

        // Verify ENU Z-up bounds: bottom sits cleanly at z == 0 and height matches upright model!
        EXPECT_NEAR(g.bounds.min.z, 0.0f, 1e-3f) << m.rel_path;
        EXPECT_GE(g.bounds.max.z - g.bounds.min.z, m.min_height_m) << m.rel_path;

        // Verify non-trivial UVs were loaded from TEXCOORD_0
        bool has_nonzero_uv = false;
        for (const auto& v : g.vertices) {
            if (std::abs(v.uv.x) > 1e-4f || std::abs(v.uv.y) > 1e-4f) {
                has_nonzero_uv = true;
                break;
            }
        }
        EXPECT_TRUE(has_nonzero_uv) << m.rel_path;
    }

    // Specific check on fire_hydrant.gltf node hierarchy transforms:
    // Nodes 0..4 are translated by -0.3 on X and nodes 5..9 by +0.3 on X, so X span > 0.75 m.
    std::string err;
    auto hydrant = LoadGltfOrGlbMesh(
        AssetLibraryPath("models/street_furniture/fire_hydrant/r1/fire_hydrant.gltf").string(),
        AssetCategory::kGeneric, true, &err);
    ASSERT_TRUE(hydrant.has_value()) << err;
    const Aabb3f& hb = hydrant->visual_lods[0].geometry.bounds;
    EXPECT_GT(hb.max.x - hb.min.x, 0.75f);
}

TEST(PhotorealGltfTest, ComputesSmoothNormalsAndNodeHierarchyTransformsWhenNormalsOmitted) {
    ScopedTempDir tmp("smooth_gltf");

    // 4-vertex pyramid without NORMAL attribute, using uint32 indices (5125) and nested node translation.
    std::vector<uint8_t> bin;
    auto push_f3 = [&](float x, float y, float z) {
        float v[3] = {x, y, z};
        const uint8_t* p = reinterpret_cast<const uint8_t*>(v);
        bin.insert(bin.end(), p, p + 12);
    };
    push_f3(0.0f, 0.0f, 0.0f);
    push_f3(1.0f, 0.0f, 0.0f);
    push_f3(0.5f, 0.0f, 1.0f);
    push_f3(0.5f, 1.5f, 0.5f);

    uint32_t indices[12] = {0, 2, 1,  0, 1, 3,  1, 2, 3,  2, 0, 3};
    const uint8_t* ip = reinterpret_cast<const uint8_t*>(indices);
    bin.insert(bin.end(), ip, ip + sizeof(indices));

    {
        std::ofstream bofs(tmp.Path() / "mesh.bin", std::ios::binary);
        bofs.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
    }

    nlohmann::json gltf = {
        {"asset", {{"version", "2.0"}}},
        {"scene", 0},
        {"scenes", {{{"nodes", {0}}}}},
        {"nodes", {
            {{"translation", {1.0, 0.0, 0.0}}, {"children", {1}}},
            {{"translation", {2.0, 0.5, 0.0}}, {"mesh", 0}},
        }},
        {"buffers", {{{"uri", "mesh.bin"}, {"byteLength", bin.size()}}}},
        {"bufferViews", {
            {{"buffer", 0}, {"byteOffset", 0}, {"byteLength", 48}},
            {{"buffer", 0}, {"byteOffset", 48}, {"byteLength", 48}},
        }},
        {"accessors", {
            {{"bufferView", 0}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}},
            {{"bufferView", 1}, {"componentType", 5125}, {"count", 12}, {"type", "SCALAR"}},
        }},
        {"meshes", {{
            {"primitives", {{
                {"attributes", {{"POSITION", 0}}},
                {"indices", 1},
                {"extras", {{"part_id", 11}, {"material_id", 4}, {"semantic_class_id", 7}}},
            }}},
        }}},
    };
    {
        std::ofstream gofs(tmp.Path() / "pyramid.gltf");
        gofs << gltf.dump(2);
    }

    std::string err;
    auto asset = MeshAssetLibrary::LoadGltfOrGlb((tmp.Path() / "pyramid.gltf").string(),
                                                 AssetCategory::kGeneric, true, &err);
    ASSERT_TRUE(asset.has_value()) << err;
    const MeshGeometry& g = asset->visual_lods[0].geometry;
    VerifyMeshGeometryQuality(g, "synthetic_smooth_pyramid");
    EXPECT_EQ(g.TriangleCount(), 4u);
    // Parent X=1 + child X=2 => min.x should be 3.0; child Y=0.5 => ENU min.z should be 0.5
    EXPECT_NEAR(g.bounds.min.x, 3.0f, 1e-4f);
    EXPECT_NEAR(g.bounds.min.z, 0.5f, 1e-4f);
    EXPECT_EQ(g.primitive_mappings[0].part_id, 11u);
    EXPECT_EQ(g.primitive_mappings[0].material_id, 4u);
    EXPECT_EQ(g.primitive_mappings[0].semantic_class_id, 7u);
}

// ===========================================================================
// 4. High-Detail Sculpted Multi-Part 3D Vehicles & Urban Street Meshes
// ===========================================================================

TEST(PhotorealMeshBuilderTest, BuildsSculptedMultiMaterialSedanAndSuv) {
    std::string err;
    MeshAsset sedan = MeshAssetLibrary::BuildDetailedSedanMesh(ToMaterialId(PhotorealMaterialSlot::kPaintRed));
    ASSERT_TRUE(sedan.Validate(true, &err)) << err;
    const MeshGeometry& sg = sedan.visual_lods[0].geometry;
    VerifyMeshGeometryQuality(sg, "detailed_sedan");

    // Detailed vehicle must have >= 1,000 triangles and rest with tires on z = 0
    EXPECT_GE(sg.TriangleCount(), 1000u);
    EXPECT_NEAR(sg.bounds.min.z, 0.0f, 0.01f);
    EXPECT_GT(sg.bounds.max.x - sg.bounds.min.x, 4.2f);
    EXPECT_GT(sg.bounds.max.y - sg.bounds.min.y, 1.7f);
    EXPECT_GT(sg.bounds.max.z, 1.35f);

    // Verify outward normals on roof (topmost vertices point +Z) and tires (tread points radially outward)
    int roof_up_count = 0;
    int tire_out_ok = 0;
    int tire_out_bad = 0;
    for (size_t t = 0; t < sg.TriangleCount(); ++t) {
        uint32_t mat = sg.primitive_mappings[t].material_id;
        const auto& v0 = sg.vertices[sg.indices[t * 3 + 0]];
        const auto& v1 = sg.vertices[sg.indices[t * 3 + 1]];
        const auto& v2 = sg.vertices[sg.indices[t * 3 + 2]];
        Vec3f c = (v0.position + v1.position + v2.position) * (1.0f / 3.0f);
        Vec3f fn = (v1.position - v0.position).Cross(v2.position - v0.position).Normalized();
        if (mat == ToMaterialId(PhotorealMaterialSlot::kPaintRed) &&
            c.z > 1.41f && std::abs(c.y) < 0.55f) {
            EXPECT_GT(fn.z, 0.5f);
            ++roof_up_count;
        }
        if (mat == ToMaterialId(PhotorealMaterialSlot::kTireRubber)) {
            float wx = (c.x >= 0.0f) ? 1.40f : -1.36f;
            Vec3f radial{c.x - wx, 0.0f, c.z - 0.34f};
            if (radial.Length() > 0.30f) {
                if (fn.Dot(radial) > 0.0f) ++tire_out_ok;
                else ++tire_out_bad;
            }
        }
    }
    EXPECT_GT(roof_up_count, 10);
    EXPECT_GT(tire_out_ok, 100);
    EXPECT_EQ(tire_out_bad, 0);

    auto smats = CollectMaterialIds(sg);
    EXPECT_TRUE(smats.count(ToMaterialId(PhotorealMaterialSlot::kPaintRed)));
    EXPECT_TRUE(smats.count(ToMaterialId(PhotorealMaterialSlot::kCarGlass)));
    EXPECT_TRUE(smats.count(ToMaterialId(PhotorealMaterialSlot::kCarInterior)));
    EXPECT_TRUE(smats.count(ToMaterialId(PhotorealMaterialSlot::kTireRubber)));
    EXPECT_TRUE(smats.count(ToMaterialId(PhotorealMaterialSlot::kChromeAlloy)));
    EXPECT_TRUE(smats.count(ToMaterialId(PhotorealMaterialSlot::kEmissiveHeadlight)));
    EXPECT_TRUE(smats.count(ToMaterialId(PhotorealMaterialSlot::kEmissiveTaillight)));
    EXPECT_TRUE(smats.count(ToMaterialId(PhotorealMaterialSlot::kSignReflective)));

    MeshAsset suv = MeshAssetLibrary::BuildDetailedSuvMesh(ToMaterialId(PhotorealMaterialSlot::kPaintBlue));
    ASSERT_TRUE(suv.Validate(true, &err)) << err;
    const MeshGeometry& ug = suv.visual_lods[0].geometry;
    VerifyMeshGeometryQuality(ug, "detailed_suv");
    EXPECT_GE(ug.TriangleCount(), 1000u);
    EXPECT_NEAR(ug.bounds.min.z, 0.0f, 0.01f);
    EXPECT_GT(ug.bounds.max.z, sg.bounds.max.z + 0.2f);  // SUV taller than sedan

    auto umats = CollectMaterialIds(ug);
    EXPECT_TRUE(umats.count(ToMaterialId(PhotorealMaterialSlot::kPaintBlue)));
    EXPECT_TRUE(umats.count(ToMaterialId(PhotorealMaterialSlot::kCarGlass)));
    EXPECT_TRUE(umats.count(ToMaterialId(PhotorealMaterialSlot::kCarInterior)));
    EXPECT_TRUE(umats.count(ToMaterialId(PhotorealMaterialSlot::kTireRubber)));
    EXPECT_TRUE(umats.count(ToMaterialId(PhotorealMaterialSlot::kChromeAlloy)));
    EXPECT_TRUE(umats.count(ToMaterialId(PhotorealMaterialSlot::kEmissiveHeadlight)));
    EXPECT_TRUE(umats.count(ToMaterialId(PhotorealMaterialSlot::kEmissiveTaillight)));
}

TEST(PhotorealMeshBuilderTest, BuildsDetailedUrbanRoadBuildingTreeAndTrafficGantry) {
    std::string err;

    // 1) Urban road segment with curbs, sidewalks & wide horizon ground skirts
    MeshAsset road = MeshAssetLibrary::BuildDetailedUrbanRoadSegmentMesh(200.0f, 14.0f, 4.0f);
    ASSERT_TRUE(road.Validate(true, &err)) << err;
    const MeshGeometry& rg = road.visual_lods[0].geometry;
    VerifyMeshGeometryQuality(rg, "detailed_urban_road");
    EXPECT_NEAR(rg.bounds.max.x - rg.bounds.min.x, 200.0f, 0.1f);
    EXPECT_GE(rg.bounds.max.y, 175.0f);
    EXPECT_LE(rg.bounds.min.y, -175.0f);
    EXPECT_NEAR(rg.bounds.min.z, 0.0f, 1e-4f);
    EXPECT_NEAR(rg.bounds.max.z, 0.16f, 1e-3f);
    auto rmats = CollectMaterialIds(rg);
    EXPECT_TRUE(rmats.count(ToMaterialId(PhotorealMaterialSlot::kAsphalt)));
    EXPECT_TRUE(rmats.count(ToMaterialId(PhotorealMaterialSlot::kConcrete)));
    EXPECT_TRUE(rmats.count(ToMaterialId(PhotorealMaterialSlot::kUrbanGround)));

    // 2) Multi-story architectural building with recessed 3D windows & storefront
    MeshAsset bldg = MeshAssetLibrary::BuildDetailedBuildingMesh(
        18.0f, 14.0f, 16.0f, ToMaterialId(PhotorealMaterialSlot::kBuildingWall), 4);
    ASSERT_TRUE(bldg.Validate(true, &err)) << err;
    const MeshGeometry& bg = bldg.visual_lods[0].geometry;
    VerifyMeshGeometryQuality(bg, "detailed_building");
    EXPECT_GE(bg.TriangleCount(), 400u);
    EXPECT_NEAR(bg.bounds.min.z, 0.0f, 1e-3f);
    EXPECT_GE(bg.bounds.max.z, 16.0f);
    auto bmats = CollectMaterialIds(bg);
    EXPECT_TRUE(bmats.count(ToMaterialId(PhotorealMaterialSlot::kBuildingWall)));
    EXPECT_TRUE(bmats.count(ToMaterialId(PhotorealMaterialSlot::kBuildingGlass)));
    EXPECT_TRUE(bmats.count(ToMaterialId(PhotorealMaterialSlot::kConcrete)));
    EXPECT_TRUE(bmats.count(ToMaterialId(PhotorealMaterialSlot::kMetalDark)));

    // 3) Organic street tree with bark trunk/branches + multi-lobe foliage
    MeshAsset tree1 = MeshAssetLibrary::BuildDetailedTreeMesh(9.0f, 7);
    MeshAsset tree2 = MeshAssetLibrary::BuildDetailedTreeMesh(9.0f, 42);
    ASSERT_TRUE(tree1.Validate(true, &err)) << err;
    ASSERT_TRUE(tree2.Validate(true, &err)) << err;
    const MeshGeometry& tg1 = tree1.visual_lods[0].geometry;
    VerifyMeshGeometryQuality(tg1, "detailed_tree_1");
    VerifyMeshGeometryQuality(tree2.visual_lods[0].geometry, "detailed_tree_2");
    EXPECT_GE(tg1.TriangleCount(), 500u);
    EXPECT_NEAR(tg1.bounds.min.z, 0.0f, 0.05f);
    auto tmats = CollectMaterialIds(tg1);
    EXPECT_TRUE(tmats.count(ToMaterialId(PhotorealMaterialSlot::kTreeBark)));
    EXPECT_TRUE(tmats.count(ToMaterialId(PhotorealMaterialSlot::kTreeFoliage)));
    // Different seeds should produce distinct geometry bounds
    EXPECT_NE(tg1.bounds.max.x, tree2.visual_lods[0].geometry.bounds.max.x);

    // 4) Traffic light gantry (green & red states)
    MeshAsset gantry_green = MeshAssetLibrary::BuildDetailedTrafficLightGantryMesh(7.5f, true);
    MeshAsset gantry_red = MeshAssetLibrary::BuildDetailedTrafficLightGantryMesh(7.5f, false);
    ASSERT_TRUE(gantry_green.Validate(true, &err)) << err;
    ASSERT_TRUE(gantry_red.Validate(true, &err)) << err;
    VerifyMeshGeometryQuality(gantry_green.visual_lods[0].geometry, "gantry_green");
    VerifyMeshGeometryQuality(gantry_red.visual_lods[0].geometry, "gantry_red");

    auto gmats_green = CollectMaterialIds(gantry_green.visual_lods[0].geometry);
    EXPECT_TRUE(gmats_green.count(ToMaterialId(PhotorealMaterialSlot::kMetalDark)));
    EXPECT_TRUE(gmats_green.count(ToMaterialId(PhotorealMaterialSlot::kEmissiveGreen)));
    EXPECT_FALSE(gmats_green.count(ToMaterialId(PhotorealMaterialSlot::kEmissiveRed)));

    auto gmats_red = CollectMaterialIds(gantry_red.visual_lods[0].geometry);
    EXPECT_TRUE(gmats_red.count(ToMaterialId(PhotorealMaterialSlot::kMetalDark)));
    EXPECT_TRUE(gmats_red.count(ToMaterialId(PhotorealMaterialSlot::kEmissiveRed)));
    EXPECT_FALSE(gmats_red.count(ToMaterialId(PhotorealMaterialSlot::kEmissiveGreen)));
}
