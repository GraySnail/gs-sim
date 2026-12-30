#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "engine/assets/bc_codec.hpp"
#include "engine/assets/mesh_asset.hpp"
#include "engine/renderer/raytracing/map_streaming_bridge.hpp"
#include "engine/renderer/raytracing/photoreal_vulkan_renderer.hpp"
#include "engine/rhi/vulkan/vulkan_context.hpp"
#include "tools/common/glb_io.hpp"

namespace gs {
namespace {

namespace fs = std::filesystem;

struct ScopedTempDir {
    fs::path path;
    explicit ScopedTempDir(const std::string& name) {
        path = fs::temp_directory_path() / name;
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

// Generate a smooth tangent-space normal map (w x h RGBA8) with gentle continuous slopes.
std::vector<uint8_t> MakeSmoothNormalMap(uint32_t w, uint32_t h) {
    std::vector<uint8_t> rgba(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u, 255u);
    constexpr float kTwoPi = 6.28318530718f;
    for (uint32_t y = 0; y < h; ++y) {
        const float v = static_cast<float>(y) / static_cast<float>(h);
        for (uint32_t x = 0; x < w; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(w);
            float nx = 0.42f * std::sin(kTwoPi * u * 2.0f) * std::cos(kTwoPi * v);
            float ny = 0.38f * std::cos(kTwoPi * v * 2.0f) + 0.12f * std::sin(kTwoPi * u);
            float nz = std::sqrt(std::max(0.05f, 1.0f - nx * nx - ny * ny));
            float inv = 1.0f / std::sqrt(nx * nx + ny * ny + nz * nz);
            nx *= inv;
            ny *= inv;
            nz *= inv;
            uint8_t* px = rgba.data() + (static_cast<size_t>(y) * w + x) * 4u;
            px[0] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround((nx * 0.5f + 0.5f) * 255.0f)), 0, 255));
            px[1] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround((ny * 0.5f + 0.5f) * 255.0f)), 0, 255));
            px[2] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround((nz * 0.5f + 0.5f) * 255.0f)), 0, 255));
            px[3] = 255u;
        }
    }
    return rgba;
}

// Generate an urban road texture with smooth gradient asphalt + high-contrast white & yellow lane markings.
std::vector<uint8_t> MakeRoadAndLaneMarkingTexture(uint32_t w, uint32_t h) {
    std::vector<uint8_t> rgba(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u, 255u);
    for (uint32_t y = 0; y < h; ++y) {
        const float v = static_cast<float>(y) / static_cast<float>(h);
        for (uint32_t x = 0; x < w; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(w);
            uint8_t* px = rgba.data() + (static_cast<size_t>(y) * w + x) * 4u;

            // Smooth shaded asphalt base gradient
            float r = 46.0f + 44.0f * u + 16.0f * v;
            float g = 48.0f + 42.0f * u + 18.0f * v;
            float b = 52.0f + 40.0f * u + 22.0f * v;

            // High-contrast crisp white solid shoulder line (u in [0.10, 0.16])
            if (u >= 0.10f && u <= 0.16f) {
                r = 242.0f;
                g = 244.0f;
                b = 238.0f;
            }
            // High-contrast double yellow center line (u in [0.47, 0.53])
            if ((u >= 0.46f && u <= 0.49f) || (u >= 0.51f && u <= 0.54f)) {
                r = 236.0f;
                g = 186.0f;
                b = 34.0f;
            }
            // High-contrast dashed white lane divider (u in [0.78, 0.83])
            if (u >= 0.78f && u <= 0.83f && (y % 32u) < 18u) {
                r = 245.0f;
                g = 245.0f;
                b = 240.0f;
            }

            px[0] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(r)), 0, 255));
            px[1] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(g)), 0, 255));
            px[2] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(b)), 0, 255));
            px[3] = 255u;
        }
    }
    return rgba;
}

// Generate an ORM (AO / Roughness / Metallic) linear texture.
std::vector<uint8_t> MakeOrmTexture(uint32_t w, uint32_t h) {
    std::vector<uint8_t> rgba(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u, 255u);
    for (uint32_t y = 0; y < h; ++y) {
        const float v = static_cast<float>(y) / static_cast<float>(h);
        for (uint32_t x = 0; x < w; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(w);
            uint8_t* px = rgba.data() + (static_cast<size_t>(y) * w + x) * 4u;
            px[0] = static_cast<uint8_t>(180 + static_cast<int>(65.0f * u));   // AO
            px[1] = static_cast<uint8_t>(110 + static_cast<int>(120.0f * v));  // Roughness
            px[2] = static_cast<uint8_t>((x > w / 2u) ? 200u : 12u);           // Metallic split
            px[3] = 255u;
        }
    }
    return rgba;
}

// Helper: create a valid offline map package with N contiguous 256m ENU tiles (.glb) and 3 .gstex textures.
bool BuildSyntheticOfflineMapPackage(const fs::path& map_dir,
                                     int32_t num_tiles_x,
                                     float tile_size_m,
                                     std::string* err_out = nullptr) {
    std::error_code ec;
    fs::create_directories(map_dir / "runtime" / "tiles", ec);
    fs::create_directories(map_dir / "runtime" / "textures", ec);
    fs::create_directories(map_dir / "runtime" / "roads", ec);

    {
        std::ofstream ofs(map_dir / "runtime" / "roads" / "road_network.json");
        ofs << R"({"schema_version":1,"roads":[]})";
    }

    nlohmann::json chunks_j = nlohmann::json::array();
    nlohmann::json files_j = nlohmann::json::array();
    size_t file_idx = 0;

    auto register_file = [&](const std::string& rel, const std::string& role) -> std::string {
        auto sha = ComputeFileSha256Hex((map_dir / rel).string(), err_out);
        if (!sha) return "";
        files_j.push_back({
            {"id", "file_" + std::to_string(file_idx++)},
            {"path", rel},
            {"sha256", *sha},
            {"role", role},
            {"required", true},
        });
        return *sha;
    };

    if (register_file("runtime/roads/road_network.json", "road").empty()) return false;

    for (int32_t tx = 0; tx < num_tiles_x; ++tx) {
        const std::string cid = "tile_" + std::to_string(tx) + "_0";
        const float x0 = static_cast<float>(tx) * tile_size_m;
        const float x1 = static_cast<float>(tx + 1) * tile_size_m;

        tools::ToolScene scene;
        scene.unit = "meters";
        scene.coord_frame = "enu";
        scene.asset_name = cid;
        tools::ToolMaterial mat;
        mat.name = "road_asphalt";
        scene.materials.push_back(mat);

        tools::ToolMeshPrimitive prim;
        prim.name = "road_surface";
        prim.material_index = 0;
        prim.vertices = {
            {{x0, -7.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f}},
            {{x1, -7.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {16.0f, 0.0f}},
            {{x1, 7.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {16.0f, 1.0f}},
            {{x0, 7.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 1.0f}},
        };
        prim.indices = {0, 1, 2, 0, 2, 3};
        tools::ToolPrimitiveMapping pm{};
        pm.part_id = static_cast<uint32_t>(tx + 1);
        pm.material_id = ToMaterialId(PhotorealMaterialSlot::kAsphalt);
        pm.semantic_class_id = SemanticClassId::kRoad;
        prim.primitive_mappings = {pm, pm};
        scene.primitives.push_back(std::move(prim));

        const std::string rel_glb = "runtime/tiles/" + cid + ".glb";
        if (!tools::WriteGlb(scene, (map_dir / rel_glb).string(), err_out)) {
            return false;
        }
        const std::string glb_sha = register_file(rel_glb, "tile");
        if (glb_sha.empty()) return false;

        chunks_j.push_back({
            {"tile_x", tx},
            {"tile_y", 0},
            {"chunk_id", cid},
            {"visual_path", rel_glb},
            {"sha256", glb_sha},
            {"required", true},
        });
    }

    // Generate 3 real BC7/BC5 .gstex textures (base_color, normal, orm).
    constexpr uint32_t kTexDim = 64u;
    struct TexSpec {
        std::string id;
        std::string rel;
        BcFormat fmt;
        std::vector<uint8_t> pixels;
    };
    std::vector<TexSpec> tex_specs = {
        {"road_asphalt_base_color", "runtime/textures/road_asphalt_base_color.gstex",
         BcFormat::kBC7_SRGB, MakeRoadAndLaneMarkingTexture(kTexDim, kTexDim)},
        {"road_asphalt_normal", "runtime/textures/road_asphalt_normal.gstex",
         BcFormat::kBC5_UNORM, MakeSmoothNormalMap(kTexDim, kTexDim)},
        {"road_asphalt_orm", "runtime/textures/road_asphalt_orm.gstex",
         BcFormat::kBC7_UNORM, MakeOrmTexture(kTexDim, kTexDim)},
    };

    nlohmann::json tex_list_j = nlohmann::json::array();
    for (const auto& ts : tex_specs) {
        GsTexImage img;
        if (!EncodeRgbaToGsTex(ts.pixels.data(), kTexDim, kTexDim, ts.fmt, img, /*generate_mips=*/true)) {
            if (err_out) *err_out = "Failed encoding test .gstex: " + ts.id;
            return false;
        }
        if (!SaveGsTex((map_dir / ts.rel).string(), img, err_out)) {
            return false;
        }
        const std::string sha = register_file(ts.rel, "compressed_texture");
        if (sha.empty()) return false;
        tex_list_j.push_back({
            {"texture_id", ts.id},
            {"gstex_path", ts.rel},
            {"gstex_sha256", sha},
            {"compression_format", BcFormatToString(ts.fmt)},
            {"compressed_bytes", img.header.payload_bytes},
            {"uncompressed_bytes", img.UncompressedRgba8Bytes()},
            {"compression_ratio", img.CompressionRatio()},
        });
    }

    {
        nlohmann::json desc_j = {
            {"schema_version", 1},
            {"map_id", "StreamingCorridorTest"},
            {"textures", tex_list_j},
        };
        std::ofstream ofs(map_dir / "runtime" / "textures" / "texture_descriptors.json");
        ofs << desc_j.dump(2) << "\n";
    }
    if (register_file("runtime/textures/texture_descriptors.json", "texture_descriptor").empty()) {
        return false;
    }

    nlohmann::json map_j = {
        {"format_version", 1},
        {"schema_version", 1},
        {"map_id", "StreamingCorridorTest"},
        {"map_version", "1.0.0"},
        {"delivery_type", "runtime_slim"},
        {"acceptance_status", "runtime_verified"},
        {"tile_size_m", tile_size_m},
        {"enu_origin", {{"has_georef", false}, {"projection", "local_enu"}}},
        {"files", files_j},
        {"chunks", chunks_j},
    };
    {
        std::ofstream ofs(map_dir / "map.json");
        ofs << map_j.dump(2) << "\n";
    }
    return true;
}

// ===========================================================================
// Test 1: BC5_UNORM Block Codec Roundtrip (Normal Map > 44 dB PSNR, 4:1 Ratio)
// ===========================================================================

TEST(BcCodecTest, Bc5NormalMapRoundtripPsnrAndCompressionRatio) {
    // 1a. Constant block must roundtrip with 0 error.
    uint8_t const_rg[16 * 2];
    for (int i = 0; i < 16; ++i) {
        const_rg[i * 2 + 0] = 128u;
        const_rg[i * 2 + 1] = 131u;
    }
    uint8_t bc5_block[16]{};
    uint8_t dec_rg[16 * 2]{};
    EncodeBlockBC5(const_rg, bc5_block);
    DecodeBlockBC5(bc5_block, dec_rg);
    for (int i = 0; i < 32; ++i) {
        EXPECT_EQ(dec_rg[i], const_rg[i]);
    }

    // 1b. Outlier block with exact 0 and 255 + tight interior cluster exercises 6-value mode.
    uint8_t outlier_rg[16 * 2];
    for (int i = 0; i < 16; ++i) {
        outlier_rg[i * 2 + 0] = (i == 0) ? 0u : ((i == 15) ? 255u : static_cast<uint8_t>(120 + i));
        outlier_rg[i * 2 + 1] = static_cast<uint8_t>(100 + i * 2);
    }
    EncodeBlockBC5(outlier_rg, bc5_block);
    DecodeBlockBC5(bc5_block, dec_rg);
    EXPECT_EQ(dec_rg[0], 0u);
    EXPECT_EQ(dec_rg[30], 255u);

    // 1c. Full 128x128 smooth normal map image encode/decode.
    constexpr uint32_t kW = 128u;
    constexpr uint32_t kH = 128u;
    const auto orig_rgba = MakeSmoothNormalMap(kW, kH);

    GsTexImage img;
    ASSERT_TRUE(EncodeRgbaToGsTex(orig_rgba.data(), kW, kH, BcFormat::kBC5_UNORM, img, /*generate_mips=*/true));
    EXPECT_TRUE(img.IsValid());
    EXPECT_EQ(img.header.format, BcFormat::kBC5_UNORM);
    EXPECT_EQ(img.header.mip_levels, 8u);  // 128 -> 64 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1

    // Exact 4:1 compression vs RGBA8 at mip 0: (128*128*4) / ((32*32)*16) == 65536 / 16384 == 4.0
    const uint64_t mip0_uncompressed = static_cast<uint64_t>(kW) * kH * 4ull;
    EXPECT_EQ(img.mips[0].size, (kW / 4u) * (kH / 4u) * 16ull);
    EXPECT_DOUBLE_EQ(static_cast<double>(mip0_uncompressed) / static_cast<double>(img.mips[0].size), 4.0);
    EXPECT_GT(img.CompressionRatio(), 3.95);

    std::vector<uint8_t> decoded_mip0;
    ASSERT_TRUE(DecodeGsTexMipToRgba(img, 0u, decoded_mip0));
    ASSERT_EQ(decoded_mip0.size(), orig_rgba.size());

    const double psnr_rg = ComputePsnrDb(orig_rgba.data(), decoded_mip0.data(), kW, kH, /*rg_only=*/true);
    EXPECT_GT(psnr_rg, 44.0) << "BC5 smooth normal map RG PSNR was " << psnr_rg << " dB";
}

// ===========================================================================
// Test 2: BC7_SRGB & BC7_UNORM Mode 6 Codec (PSNR > 34 dB, Anchor Bit 0)
// ===========================================================================

TEST(BcCodecTest, Bc7Mode6ColorGradientAndLaneMarkingAndAnchorBit) {
    // 2a. Verify Mode 6 anchor bit 0 invariant across high-contrast block with both bright and dark pixel 0.
    for (int flip = 0; flip < 2; ++flip) {
        uint8_t blk[16 * 4];
        for (int i = 0; i < 16; ++i) {
            bool bright = ((i < 8) != (flip == 1));
            blk[i * 4 + 0] = bright ? 245u : 40u;
            blk[i * 4 + 1] = bright ? 242u : 44u;
            blk[i * 4 + 2] = bright ? 236u : 48u;
            blk[i * 4 + 3] = 255u;
        }
        uint8_t enc_m6[16]{};
        EncodeBlockBC7Mode6(blk, enc_m6);
        EXPECT_EQ(GetBc7BlockMode(enc_m6), 6);
        EXPECT_EQ(enc_m6[0] & 0x7Fu, 0x40u);

        uint8_t enc[16]{};
        EncodeBlockBC7(blk, enc);
        EXPECT_GE(GetBc7BlockMode(enc), 0);
        EXPECT_LE(GetBc7BlockMode(enc), 7);

        // Decode and verify high accuracy (no anchor-bit corruption!).
        uint8_t dec[16 * 4]{};
        DecodeBlockBC7(enc, dec);
        const double blk_psnr = ComputePsnrDb(blk, dec, 4u, 4u, /*rg_only=*/false);
        EXPECT_GT(blk_psnr, 45.0) << "Bi-color block PSNR failed (flip=" << flip << ")";
    }

    // 2b. Full 128x128 color gradient + high-contrast road lane markings (BC7_SRGB).
    constexpr uint32_t kW = 128u;
    constexpr uint32_t kH = 128u;
    const auto road_rgba = MakeRoadAndLaneMarkingTexture(kW, kH);

    GsTexImage bc7_srgb;
    ASSERT_TRUE(EncodeRgbaToGsTex(road_rgba.data(), kW, kH, BcFormat::kBC7_SRGB, bc7_srgb, /*generate_mips=*/true));
    EXPECT_TRUE(bc7_srgb.IsValid());
    EXPECT_EQ(bc7_srgb.mips[0].size, (kW / 4u) * (kH / 4u) * 16ull);

    // Every encoded block in mip 0 must carry a valid BC7 mode [0..7].
    const size_t mip0_blocks = static_cast<size_t>(bc7_srgb.mips[0].size / 16u);
    for (size_t b = 0; b < mip0_blocks; ++b) {
        const int mode = GetBc7BlockMode(bc7_srgb.payload.data() + b * 16u);
        EXPECT_GE(mode, 0);
        EXPECT_LE(mode, 7);
    }

    std::vector<uint8_t> decoded_road;
    ASSERT_TRUE(DecodeGsTexMipToRgba(bc7_srgb, 0u, decoded_road));
    const double psnr_srgb = ComputePsnrDb(road_rgba.data(), decoded_road.data(), kW, kH, /*rg_only=*/false);
    EXPECT_GT(psnr_srgb, 38.0) << "BC7_SRGB multi-mode road+lane marking PSNR was " << psnr_srgb << " dB";

    // 2c. Full 128x128 ORM texture (BC7_UNORM).
    const auto orm_rgba = MakeOrmTexture(kW, kH);
    GsTexImage bc7_unorm;
    ASSERT_TRUE(EncodeRgbaToGsTex(orm_rgba.data(), kW, kH, BcFormat::kBC7_UNORM, bc7_unorm, /*generate_mips=*/true));
    EXPECT_TRUE(bc7_unorm.IsValid());
    std::vector<uint8_t> decoded_orm;
    ASSERT_TRUE(DecodeGsTexMipToRgba(bc7_unorm, 0u, decoded_orm));
    const double psnr_unorm = ComputePsnrDb(orm_rgba.data(), decoded_orm.data(), kW, kH, /*rg_only=*/false);
    EXPECT_GT(psnr_unorm, 34.0) << "BC7_UNORM ORM PSNR was " << psnr_unorm << " dB";
}

TEST(BcCodecTest, Bc7MultiModeOutperformsMode6OnSharpBiColorEdges) {
    // Construct a 64x64 test image full of sharp multi-hue high-contrast edges:
    // yellow/white lane markings over textured dark asphalt + red/blue traffic signs.
    constexpr uint32_t kW = 64u;
    constexpr uint32_t kH = 64u;
    std::vector<uint8_t> img(static_cast<size_t>(kW) * kH * 4u, 255u);
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            uint8_t* px = img.data() + (static_cast<size_t>(y) * kW + x) * 4u;
            const uint32_t lx = x & 3u;
            const uint32_t ly = y & 3u;
            if ((x / 4u + y / 4u) % 2u == 0u) {
                // Vertical split inside block: shaded asphalt (left) vs yellow/red marking (right)
                if (lx < 2u) {
                    px[0] = static_cast<uint8_t>(38u + ly * 6u);
                    px[1] = static_cast<uint8_t>(42u + lx * 8u);
                    px[2] = static_cast<uint8_t>(50u + ly * 5u);
                } else {
                    px[0] = static_cast<uint8_t>(235u - ly * 10u);
                    px[1] = static_cast<uint8_t>(175u + lx * 10u);
                    px[2] = static_cast<uint8_t>(24u + ly * 12u);
                }
            } else {
                // Horizontal split inside block: crimson red sign top vs bright cyan/blue bottom
                if (ly < 2u) {
                    px[0] = static_cast<uint8_t>(220u - lx * 12u);
                    px[1] = static_cast<uint8_t>(28u + lx * 10u);
                    px[2] = static_cast<uint8_t>(32u + ly * 14u);
                } else {
                    px[0] = static_cast<uint8_t>(28u + lx * 12u);
                    px[1] = static_cast<uint8_t>(140u + ly * 15u);
                    px[2] = static_cast<uint8_t>(232u - lx * 10u);
                }
            }
            px[3] = 255u;
        }
    }

    std::vector<uint8_t> dec_m6(img.size(), 0u);
    std::vector<uint8_t> dec_mm(img.size(), 0u);
    int multi_subset_blocks = 0;

    for (uint32_t by = 0; by < kH / 4u; ++by) {
        for (uint32_t bx = 0; bx < kW / 4u; ++bx) {
            uint8_t blk[16 * 4];
            for (uint32_t ly = 0; ly < 4u; ++ly) {
                for (uint32_t lx = 0; lx < 4u; ++lx) {
                    const uint8_t* src = img.data() + ((by * 4u + ly) * kW + (bx * 4u + lx)) * 4u;
                    std::memcpy(blk + (ly * 4u + lx) * 4u, src, 4u);
                }
            }
            uint8_t enc_m6[16]{}, enc_mm[16]{}, enc_mm2[16]{};
            EncodeBlockBC7Mode6(blk, enc_m6);
            EncodeBlockBC7(blk, enc_mm);
            EncodeBlockBC7(blk, enc_mm2);
            // Determinism check
            EXPECT_EQ(std::memcmp(enc_mm, enc_mm2, 16), 0);

            const int mode = GetBc7BlockMode(enc_mm);
            if (mode == 1 || mode == 3) {
                ++multi_subset_blocks;
            }

            uint8_t dm6[16 * 4]{}, dmm[16 * 4]{};
            DecodeBlockBC7(enc_m6, dm6);
            DecodeBlockBC7(enc_mm, dmm);
            for (uint32_t ly = 0; ly < 4u; ++ly) {
                for (uint32_t lx = 0; lx < 4u; ++lx) {
                    std::memcpy(dec_m6.data() + ((by * 4u + ly) * kW + (bx * 4u + lx)) * 4u,
                                dm6 + (ly * 4u + lx) * 4u, 4u);
                    std::memcpy(dec_mm.data() + ((by * 4u + ly) * kW + (bx * 4u + lx)) * 4u,
                                dmm + (ly * 4u + lx) * 4u, 4u);
                }
            }
        }
    }

    const double psnr_m6 = ComputePsnrDb(img.data(), dec_m6.data(), kW, kH, false);
    const double psnr_mm = ComputePsnrDb(img.data(), dec_mm.data(), kW, kH, false);
    EXPECT_GT(multi_subset_blocks, 0) << "Expected multi-mode BC7 to pick Mode 1/3 on sharp bi-color edges";
    EXPECT_GT(psnr_mm, psnr_m6 + 3.0)
        << "Expected multi-mode BC7 PSNR (" << psnr_mm
        << " dB) to significantly beat Mode-6-only (" << psnr_m6 << " dB)";

    // Also verify alpha-varying bimodal cutout block triggers Mode 5 or Mode 7 and beats Mode 6.
    uint8_t alpha_blk[16 * 4];
    for (int i = 0; i < 16; ++i) {
        const int x = i & 3;
        const int y = i >> 2;
        if (x < 2) {
            alpha_blk[i * 4 + 0] = static_cast<uint8_t>(220 - y * 20);
            alpha_blk[i * 4 + 1] = 30u;
            alpha_blk[i * 4 + 2] = 40u;
            alpha_blk[i * 4 + 3] = 250u;
        } else {
            alpha_blk[i * 4 + 0] = 20u;
            alpha_blk[i * 4 + 1] = static_cast<uint8_t>(200 - y * 20);
            alpha_blk[i * 4 + 2] = 230u;
            alpha_blk[i * 4 + 3] = 16u;
        }
    }
    uint8_t a_m6[16]{}, a_mm[16]{};
    EncodeBlockBC7Mode6(alpha_blk, a_m6);
    EncodeBlockBC7(alpha_blk, a_mm);
    uint8_t da_m6[16 * 4]{}, da_mm[16 * 4]{};
    DecodeBlockBC7(a_m6, da_m6);
    DecodeBlockBC7(a_mm, da_mm);
    const double psnr_a_m6 = ComputePsnrDb(alpha_blk, da_m6, 4u, 4u, false);
    const double psnr_a_mm = ComputePsnrDb(alpha_blk, da_mm, 4u, 4u, false);
    EXPECT_GT(psnr_a_mm, psnr_a_m6 + 2.0)
        << "Expected multi-mode BC7 (mode=" << GetBc7BlockMode(a_mm)
        << ") to outperform Mode 6 on bimodal RGBA cutout (" << psnr_a_mm << " vs " << psnr_a_m6 << " dB)";
}

TEST(BcCodecTest, Bc7DecoderSupportsAllModes0Through7) {
    // Helper bit packer for constructing exact Khronos DFS 1.3 BC7 bitstreams across modes 0..7.
    struct TestBitPacker {
        uint8_t buf[16]{};
        uint32_t pos = 0;
        void Put(uint32_t v, uint32_t bits) {
            for (uint32_t b = 0; b < bits; ++b) {
                if ((v >> b) & 1u) buf[pos >> 3u] |= static_cast<uint8_t>(1u << (pos & 7u));
                ++pos;
            }
        }
    };

    // Invalid mode (byte 0 == 0x00) -> GetBc7BlockMode == -1 and decodes to all zeros.
    {
        uint8_t bad[16]{};
        uint8_t dec[16 * 4];
        std::memset(dec, 0xAA, sizeof(dec));
        EXPECT_EQ(GetBc7BlockMode(bad), -1);
        DecodeBlockBC7(bad, dec);
        for (uint8_t v : dec) EXPECT_EQ(v, 0u);
    }

    // Mode 0 (3 subsets, partition 0, 4-bit RGB + 1 unique P-bit, 3-bit indices; anchors 0, 3, 15).
    // Set all endpoints of subset 0 to (248, 0, 0), subset 1 to (0, 248, 0), subset 2 to (0, 0, 248).
    {
        TestBitPacker p;
        p.Put(0x01u, 1);  // Mode 0
        p.Put(0u, 4);     // Partition 0: {0,0,1,1, 0,0,1,1, 0,2,2,1, 2,2,2,2}
        const uint32_t R[6] = {15, 15, 0, 0, 0, 0};
        const uint32_t G[6] = {0, 0, 15, 15, 0, 0};
        const uint32_t B[6] = {0, 0, 0, 0, 15, 15};
        for (int e = 0; e < 6; ++e) p.Put(R[e], 4);
        for (int e = 0; e < 6; ++e) p.Put(G[e], 4);
        for (int e = 0; e < 6; ++e) p.Put(B[e], 4);
        for (int e = 0; e < 6; ++e) p.Put(1u, 1);  // P-bits = 1 -> 5-bit val 31 -> 255, val 1 -> 8
        for (int i = 0; i < 16; ++i) p.Put(0u, (i == 0 || i == 3 || i == 15) ? 2u : 3u);
        ASSERT_EQ(p.pos, 128u);
        EXPECT_EQ(GetBc7BlockMode(p.buf), 0);

        uint8_t dec[16 * 4]{};
        DecodeBlockBC7(p.buf, dec);
        // Pixel 0 (subset 0): R=255, G=8, B=8, A=255
        EXPECT_EQ(dec[0 * 4 + 0], 255u);
        EXPECT_EQ(dec[0 * 4 + 1], 8u);
        EXPECT_EQ(dec[0 * 4 + 3], 255u);
        // Pixel 2 (subset 1): R=8, G=255, B=8, A=255
        EXPECT_EQ(dec[2 * 4 + 1], 255u);
        EXPECT_EQ(dec[2 * 4 + 0], 8u);
        // Pixel 15 (subset 2): R=8, G=8, B=255, A=255
        EXPECT_EQ(dec[15 * 4 + 2], 255u);
        EXPECT_EQ(dec[15 * 4 + 3], 255u);
    }

    // Mode 1 (2 subsets, partition 0, 6-bit RGB + 1 shared P-bit, 3-bit indices; anchors 0, 15).
    {
        TestBitPacker p;
        p.Put(0x02u, 2);  // Mode 1
        p.Put(0u, 6);     // Partition 0: left half 0, right half 1
        const uint32_t R[4] = {63, 63, 0, 0};
        const uint32_t G[4] = {0, 0, 63, 63};
        const uint32_t B[4] = {0, 0, 0, 0};
        for (int e = 0; e < 4; ++e) p.Put(R[e], 6);
        for (int e = 0; e < 4; ++e) p.Put(G[e], 6);
        for (int e = 0; e < 4; ++e) p.Put(B[e], 6);
        p.Put(1u, 1);  // P0=1 -> (63<<1)|1=127 -> 255; (0<<1)|1=1 -> 2
        p.Put(1u, 1);  // P1=1
        for (int i = 0; i < 16; ++i) p.Put(0u, (i == 0 || i == 15) ? 2u : 3u);
        ASSERT_EQ(p.pos, 128u);
        EXPECT_EQ(GetBc7BlockMode(p.buf), 1);

        uint8_t dec[16 * 4]{};
        DecodeBlockBC7(p.buf, dec);
        EXPECT_EQ(dec[0 * 4 + 0], 255u);
        EXPECT_EQ(dec[0 * 4 + 1], 2u);
        EXPECT_EQ(dec[0 * 4 + 3], 255u);
        EXPECT_EQ(dec[2 * 4 + 0], 2u);
        EXPECT_EQ(dec[2 * 4 + 1], 255u);
    }

    // Mode 2 (3 subsets, partition 8: rows 0-1=0, row 2=1, row 3=2; 5-bit RGB, 2-bit indices; anchors 0, 8, 15).
    {
        TestBitPacker p;
        p.Put(0x04u, 3);  // Mode 2
        p.Put(8u, 6);     // Partition 8
        const uint32_t R[6] = {31, 31, 0, 0, 0, 0};
        const uint32_t G[6] = {0, 0, 31, 31, 0, 0};
        const uint32_t B[6] = {0, 0, 0, 0, 31, 31};
        for (int e = 0; e < 6; ++e) p.Put(R[e], 5);
        for (int e = 0; e < 6; ++e) p.Put(G[e], 5);
        for (int e = 0; e < 6; ++e) p.Put(B[e], 5);
        for (int i = 0; i < 16; ++i) p.Put(0u, (i == 0 || i == 8 || i == 15) ? 1u : 2u);
        ASSERT_EQ(p.pos, 128u);
        EXPECT_EQ(GetBc7BlockMode(p.buf), 2);

        uint8_t dec[16 * 4]{};
        DecodeBlockBC7(p.buf, dec);
        EXPECT_EQ(dec[0 * 4 + 0], 255u);   // Row 0 -> subset 0 (Red)
        EXPECT_EQ(dec[8 * 4 + 1], 255u);   // Row 2 -> subset 1 (Green)
        EXPECT_EQ(dec[12 * 4 + 2], 255u);  // Row 3 -> subset 2 (Blue)
        EXPECT_EQ(dec[12 * 4 + 3], 255u);
    }

    // Mode 3 (2 subsets, partition 13: top half 0, bottom half 1; 7-bit RGB + unique P, 2-bit indices).
    {
        TestBitPacker p;
        p.Put(0x08u, 4);  // Mode 3
        p.Put(13u, 6);    // Partition 13 (anchors 0, 15)
        const uint32_t R[4] = {100, 100, 10, 10};
        const uint32_t G[4] = {20, 20, 110, 110};
        const uint32_t B[4] = {30, 30, 40, 40};
        for (int e = 0; e < 4; ++e) p.Put(R[e], 7);
        for (int e = 0; e < 4; ++e) p.Put(G[e], 7);
        for (int e = 0; e < 4; ++e) p.Put(B[e], 7);
        const uint32_t P[4] = {1, 1, 0, 0};
        for (int e = 0; e < 4; ++e) p.Put(P[e], 1);
        for (int i = 0; i < 16; ++i) p.Put(0u, (i == 0 || i == 15) ? 1u : 2u);
        ASSERT_EQ(p.pos, 128u);
        EXPECT_EQ(GetBc7BlockMode(p.buf), 3);

        uint8_t dec[16 * 4]{};
        DecodeBlockBC7(p.buf, dec);
        EXPECT_EQ(dec[0 * 4 + 0], 201u);   // (100<<1)|1
        EXPECT_EQ(dec[0 * 4 + 1], 41u);    // (20<<1)|1
        EXPECT_EQ(dec[12 * 4 + 0], 20u);   // (10<<1)|0
        EXPECT_EQ(dec[12 * 4 + 1], 220u);  // (110<<1)|0
        EXPECT_EQ(dec[12 * 4 + 3], 255u);
    }

    // Mode 4 (1 subset, rotation=1 swaps R<->A, isb=1 swaps 2-bit/3-bit index streams).
    {
        TestBitPacker p;
        p.Put(0x10u, 5);  // Mode 4
        p.Put(1u, 2);     // rot = 1 (swap R and A)
        p.Put(1u, 1);     // isb = 1 (color uses 3-bit idx, alpha uses 2-bit idx)
        p.Put(0u, 5);  p.Put(31u, 5);  // R: 0 -> 255 (swapped with A after interp!)
        p.Put(0u, 5);  p.Put(0u, 5);   // G: 0
        p.Put(31u, 5); p.Put(31u, 5);  // B: 255
        p.Put(0u, 6);  p.Put(63u, 6);  // A: 0 -> 255 (becomes R after rot=1!)
        // 2-bit primary indices (alpha since isb=1): pixel 0 -> 0, pixels 1..15 -> 3 (max)
        for (int i = 0; i < 16; ++i) p.Put((i == 0) ? 0u : 3u, (i == 0) ? 1u : 2u);
        // 3-bit secondary indices (color since isb=1): pixel 0 -> 0, pixels 1..15 -> 7 (max)
        for (int i = 0; i < 16; ++i) p.Put((i == 0) ? 0u : 7u, (i == 0) ? 2u : 3u);
        ASSERT_EQ(p.pos, 128u);
        EXPECT_EQ(GetBc7BlockMode(p.buf), 4);

        uint8_t dec[16 * 4]{};
        DecodeBlockBC7(p.buf, dec);
        // Pixel 0: pre-rot (R=0,G=0,B=255,A=0) -> post-rot (R=0,G=0,B=255,A=0)
        EXPECT_EQ(dec[0 * 4 + 0], 0u);
        EXPECT_EQ(dec[0 * 4 + 2], 255u);
        EXPECT_EQ(dec[0 * 4 + 3], 0u);
        // Pixel 1: pre-rot (R=255,G=0,B=255,A=255) -> post-rot (R=255,G=0,B=255,A=255)
        EXPECT_EQ(dec[1 * 4 + 0], 255u);
        EXPECT_EQ(dec[1 * 4 + 1], 0u);
        EXPECT_EQ(dec[1 * 4 + 2], 255u);
        EXPECT_EQ(dec[1 * 4 + 3], 255u);
    }

    // Mode 5 (1 subset, rotation=2 swaps G<->A, 7-bit RGB + 8-bit A, separate 2-bit indices).
    {
        TestBitPacker p;
        p.Put(0x20u, 6);  // Mode 5
        p.Put(2u, 2);     // rot = 2 (swap G and A)
        p.Put(127u, 7); p.Put(127u, 7);  // R = 255
        p.Put(0u, 7);   p.Put(0u, 7);    // G = 0 (becomes A=0 after rot=2)
        p.Put(64u, 7);  p.Put(64u, 7);   // B = 129 ((64<<1)|(64>>6))
        p.Put(200u, 8); p.Put(200u, 8);  // A = 200 (becomes G=200 after rot=2)
        for (int i = 0; i < 16; ++i) p.Put(0u, (i == 0) ? 1u : 2u);  // c_idx
        for (int i = 0; i < 16; ++i) p.Put(0u, (i == 0) ? 1u : 2u);  // a_idx
        ASSERT_EQ(p.pos, 128u);
        EXPECT_EQ(GetBc7BlockMode(p.buf), 5);

        uint8_t dec[16 * 4]{};
        DecodeBlockBC7(p.buf, dec);
        EXPECT_EQ(dec[0 * 4 + 0], 255u);
        EXPECT_EQ(dec[0 * 4 + 1], 200u);  // Swapped from A
        EXPECT_EQ(dec[0 * 4 + 2], 129u);
        EXPECT_EQ(dec[0 * 4 + 3], 0u);    // Swapped from G
    }

    // Mode 6 (1 subset, 7-bit RGBA + unique P, 4-bit indices).
    {
        uint8_t blk[16 * 4];
        for (int i = 0; i < 16; ++i) {
            blk[i * 4 + 0] = 120u;
            blk[i * 4 + 1] = 140u;
            blk[i * 4 + 2] = 160u;
            blk[i * 4 + 3] = 200u;
        }
        uint8_t enc[16]{};
        EncodeBlockBC7Mode6(blk, enc);
        EXPECT_EQ(GetBc7BlockMode(enc), 6);
        uint8_t dec[16 * 4]{};
        DecodeBlockBC7(enc, dec);
        EXPECT_EQ(dec[0], 120u);
        EXPECT_EQ(dec[1], 140u);
        EXPECT_EQ(dec[2], 160u);
        EXPECT_EQ(dec[3], 200u);
    }

    // Mode 7 (2 subsets, partition 0, 5-bit RGBA + unique P-bit, 2-bit indices; anchors 0, 15).
    {
        TestBitPacker p;
        p.Put(0x80u, 8);  // Mode 7
        p.Put(0u, 6);     // Partition 0 (left half 0, right half 1)
        const uint32_t R[4] = {31, 31, 0, 0};
        const uint32_t G[4] = {0, 0, 31, 31};
        const uint32_t B[4] = {0, 0, 0, 0};
        const uint32_t A[4] = {31, 31, 0, 0};
        for (int e = 0; e < 4; ++e) p.Put(R[e], 5);
        for (int e = 0; e < 4; ++e) p.Put(G[e], 5);
        for (int e = 0; e < 4; ++e) p.Put(B[e], 5);
        for (int e = 0; e < 4; ++e) p.Put(A[e], 5);
        const uint32_t P[4] = {1, 1, 1, 1};  // (31<<1)|1=63 -> 255; (0<<1)|1=1 -> 4
        for (int e = 0; e < 4; ++e) p.Put(P[e], 1);
        for (int i = 0; i < 16; ++i) p.Put(0u, (i == 0 || i == 15) ? 1u : 2u);
        ASSERT_EQ(p.pos, 128u);
        EXPECT_EQ(GetBc7BlockMode(p.buf), 7);

        uint8_t dec[16 * 4]{};
        DecodeBlockBC7(p.buf, dec);
        // Pixel 0 (subset 0): R=255, G=4, B=4, A=255
        EXPECT_EQ(dec[0 * 4 + 0], 255u);
        EXPECT_EQ(dec[0 * 4 + 1], 4u);
        EXPECT_EQ(dec[0 * 4 + 3], 255u);
        // Pixel 2 (subset 1): R=4, G=255, B=4, A=4
        EXPECT_EQ(dec[2 * 4 + 0], 4u);
        EXPECT_EQ(dec[2 * 4 + 1], 255u);
        EXPECT_EQ(dec[2 * 4 + 3], 4u);
    }
}

// ===========================================================================
// Test 3: .gstex Mipmap Chain Persistence Roundtrip & Tamper Rejection
// ===========================================================================

TEST(BcCodecTest, GsTexMipmapSaveLoadRoundtripAndTamperDetection) {
    ScopedTempDir tmp("gs_test_gstex_roundtrip");
    const fs::path tex_path = tmp.path / "asphalt_albedo.gstex";

    constexpr uint32_t kW = 64u;
    constexpr uint32_t kH = 64u;
    const auto pixels = MakeRoadAndLaneMarkingTexture(kW, kH);

    GsTexImage encoded;
    ASSERT_TRUE(EncodeRgbaToGsTex(pixels.data(), kW, kH, BcFormat::kBC7_SRGB, encoded, /*generate_mips=*/true));
    ASSERT_EQ(encoded.header.mip_levels, 7u);  // 64, 32, 16, 8, 4, 2, 1
    ASSERT_EQ(encoded.mips.back().mip_w, 1u);
    ASSERT_EQ(encoded.mips.back().mip_h, 1u);

    std::string err;
    ASSERT_TRUE(SaveGsTex(tex_path.string(), encoded, &err)) << err;

    GsTexImage loaded;
    ASSERT_TRUE(LoadGsTex(tex_path.string(), loaded, &err)) << err;
    EXPECT_TRUE(loaded.IsValid());
    EXPECT_EQ(loaded.header.format, encoded.header.format);
    EXPECT_EQ(loaded.header.width, kW);
    EXPECT_EQ(loaded.header.height, kH);
    EXPECT_EQ(loaded.header.mip_levels, 7u);
    EXPECT_EQ(loaded.header.payload_bytes, encoded.header.payload_bytes);
    EXPECT_EQ(loaded.Sha256Hex(), encoded.Sha256Hex());
    EXPECT_EQ(loaded.payload, encoded.payload);

    // Verify smallest mip decodes cleanly.
    std::vector<uint8_t> mip_last_rgba;
    ASSERT_TRUE(DecodeGsTexMipToRgba(loaded, loaded.header.mip_levels - 1u, mip_last_rgba));
    EXPECT_EQ(mip_last_rgba.size(), 4u);

    // Tamper test 1: flip a single bit in the compressed block payload -> MUST reject!
    {
        std::vector<uint8_t> bytes;
        {
            std::ifstream ifs(tex_path, std::ios::binary);
            bytes.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
        }
        ASSERT_GT(bytes.size(), 300u);
        bytes[bytes.size() - 17u] ^= 0x01u;
        const fs::path bad_payload_path = tmp.path / "tampered_payload.gstex";
        {
            std::ofstream ofs(bad_payload_path, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        }
        GsTexImage bad_out;
        std::string bad_err;
        EXPECT_FALSE(LoadGsTex(bad_payload_path.string(), bad_out, &bad_err));
        EXPECT_FALSE(bad_err.empty());
    }

    // Tamper test 2: flip a single byte in the header format field -> MUST reject!
    {
        std::vector<uint8_t> bytes;
        {
            std::ifstream ifs(tex_path, std::ios::binary);
            bytes.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
        }
        bytes[8] = static_cast<uint8_t>(BcFormat::kBC7_UNORM);  // Mutate BcFormat from BC7_SRGB to BC7_UNORM
        const fs::path bad_hdr_path = tmp.path / "tampered_header.gstex";
        {
            std::ofstream ofs(bad_hdr_path, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        }
        GsTexImage bad_out;
        std::string bad_err;
        EXPECT_FALSE(LoadGsTex(bad_hdr_path.string(), bad_out, &bad_err));
        EXPECT_FALSE(bad_err.empty());
    }
}

// ===========================================================================
// Test 4: 5-Tier Offline Map Package Streaming Bridge (0m -> 500m -> 1200m -> 2500m -> Evict All)
// ===========================================================================

TEST(MapStreamingBridgeTest, FiveTierTransitionsLookaheadAndZeroLeakedBlas) {
    ScopedTempDir tmp("gs_test_map_streaming_bridge");
    const fs::path map_dir = tmp.path / "corridor_map";

    constexpr int32_t kNumTiles = 12;      // [0 .. 3072 m] along +X East
    constexpr float kTileSizeM = 256.0f;
    std::string build_err;
    ASSERT_TRUE(BuildSyntheticOfflineMapPackage(map_dir, kNumTiles, kTileSizeM, &build_err)) << build_err;

    // Attach real headless Vulkan PhotorealVulkanRenderer when Vulkan RT is available (Lavapipe/NVIDIA).
    VulkanContext vk_ctx;
    PhotorealVulkanRenderer renderer;
    PhotorealVulkanRenderer* renderer_ptr = nullptr;
    VulkanContextConfig vk_cfg;
    vk_cfg.app_name = "test_bc_codec_and_streaming";
    auto vk_init = vk_ctx.Initialize(vk_cfg);
    if (vk_init.ok && vk_ctx.IsRayQueryEnabled() && vk_ctx.IsAccelerationStructureEnabled()) {
        std::string vk_err;
        if (renderer.Initialize(&vk_ctx, "", "", &vk_err)) {
            renderer_ptr = &renderer;
        }
    }

    StreamingBridgeConfig cfg;
    cfg.streaming.core_radius_m = 100.0f;
    cfg.streaming.active_radius_m = 300.0f;
    cfg.streaming.preload_radius_m = 800.0f;
    cfg.streaming.far_hlod_radius_m = 2000.0f;
    cfg.streaming.hysteresis_m = 25.0f;
    cfg.streaming.default_lookahead_s = 5.0f;
    cfg.streaming.tile_size_m = kTileSizeM;

    MapStreamingSceneBridge bridge(renderer_ptr, cfg);
    std::string load_err;
    ASSERT_TRUE(bridge.LoadMapPackage(map_dir.string(), "", "1.0.0", &load_err)) << load_err;
    EXPECT_TRUE(bridge.IsMapLoaded());
    EXPECT_EQ(bridge.Stats().manifest_chunks, static_cast<size_t>(kNumTiles));

    // Verify bundled .gstex textures were loaded and show ~4:1 compression.
    EXPECT_EQ(bridge.Stats().loaded_gstex_count, 3u);
    EXPECT_GT(bridge.Stats().compressed_texture_bytes, 0u);
    EXPECT_GT(bridge.Stats().uncompressed_equivalent_bytes, bridge.Stats().compressed_texture_bytes * 3u);
    if (renderer_ptr) {
        EXPECT_EQ(bridge.Stats().uploaded_gstex_count, 3u)
            << "Bundled .gstex textures must upload into attached PhotorealVulkanRenderer";
        EXPECT_FALSE(renderer_ptr->Environment().enable_procedural_road_markings)
            << "Offline authored map packages must disable legacy straight-road procedural markings";
    }

    // Step 1: Ego stationary at x = 0 m -> verify exact 5-tier classification.
    auto r0 = bridge.UpdateForEgo({0.0, 0.0, 0.0}, {0.0f, 0.0f, 0.0f}, /*snapshot=*/1u, 5.0f);
    ASSERT_TRUE(r0.ok) << r0.error;
    // Tile 0: [0..256] -> dist 0m -> kCore
    // Tile 1: [256..512] -> dist 256m -> kActive
    // Tile 2: [512..768] -> dist 512m -> kPreload
    // Tile 3: [768..1024] -> dist 768m -> kPreload
    // Tiles 4..7: [1024..2048] -> dist 1024..1792m -> kFarHlod
    // Tiles 8..11: [2048..3072] -> dist >= 2048m -> kRelease (NOT loaded!)
    EXPECT_EQ(bridge.Streamer().GetChunk({0, 0})->current_tier, ResidencyTier::kCore);
    EXPECT_EQ(bridge.Streamer().GetChunk({1, 0})->current_tier, ResidencyTier::kActive);
    EXPECT_EQ(bridge.Streamer().GetChunk({2, 0})->current_tier, ResidencyTier::kPreload);
    EXPECT_EQ(bridge.Streamer().GetChunk({4, 0})->current_tier, ResidencyTier::kFarHlod);
    EXPECT_EQ(bridge.Streamer().GetChunk({8, 0})->current_tier, ResidencyTier::kRelease);
    EXPECT_EQ(bridge.Stats().loaded_chunks, 8u);
    EXPECT_EQ(bridge.Stats().active_blas_meshes, 8u);
    EXPECT_FALSE(bridge.HasActiveChunk({8, 0}));
    if (renderer_ptr) {
        EXPECT_TRUE(r0.renderer_synced);
        EXPECT_EQ(bridge.Stats().renderer_blas_builds, 8u);
        EXPECT_GE(bridge.Stats().renderer_tlas_builds, 1u);
    }

    // Step 2: Velocity lookahead check at x = 0 m, v = 120 km/h (33.333 m/s) * 5 s = 166.67 m!
    // Effective distance to Tile 8 ([2048..2304]) drops to 2048 - 166.67 = 1881.33 m <= 2000 m -> prefetched!
    const float v_120kmh_mps = 120.0f / 3.6f;
    auto r_look = bridge.UpdateForEgo({0.0, 0.0, 0.0}, {v_120kmh_mps, 0.0f, 0.0f}, /*snapshot=*/2u, 5.0f);
    ASSERT_TRUE(r_look.ok) << r_look.error;
    EXPECT_TRUE(bridge.HasActiveChunk({8, 0})) << "Velocity lookahead (166.67 m) must prefetch tile_8_0";
    EXPECT_EQ(bridge.Stats().loaded_chunks, 9u);

    // Step 3: Move ego to x = 500 m (stationary).
    auto r_500 = bridge.UpdateForEgo({500.0, 0.0, 0.0}, {0.0f, 0.0f, 0.0f}, /*snapshot=*/3u, 5.0f);
    ASSERT_TRUE(r_500.ok) << r_500.error;
    EXPECT_EQ(bridge.Streamer().GetChunk({1, 0})->current_tier, ResidencyTier::kCore);
    EXPECT_EQ(bridge.Streamer().GetChunk({2, 0})->current_tier, ResidencyTier::kCore);
    EXPECT_EQ(bridge.Streamer().GetChunk({0, 0})->current_tier, ResidencyTier::kActive);
    EXPECT_TRUE(bridge.HasActiveChunk({9, 0}));  // [2304..2560], dist 1804 m <= 2000 m

    // Step 4: Move ego to x = 1200 m (stationary).
    auto r_1200 = bridge.UpdateForEgo({1200.0, 0.0, 0.0}, {0.0f, 0.0f, 0.0f}, /*snapshot=*/4u, 5.0f);
    ASSERT_TRUE(r_1200.ok) << r_1200.error;
    EXPECT_EQ(bridge.Streamer().GetChunk({4, 0})->current_tier, ResidencyTier::kCore);
    EXPECT_EQ(bridge.Streamer().GetChunk({0, 0})->current_tier, ResidencyTier::kFarHlod);  // 1200 - 256 = 944 m
    EXPECT_TRUE(bridge.HasActiveChunk({10, 0}));
    EXPECT_TRUE(bridge.HasActiveChunk({11, 0}));

    // Step 5: Move ego to x = 2500 m -> Tile 0 ([0..256], dist = 2244 m > 2025 m) MUST evict!
    auto r_2500 = bridge.UpdateForEgo({2500.0, 0.0, 0.0}, {0.0f, 0.0f, 0.0f}, /*snapshot=*/5u, 5.0f);
    ASSERT_TRUE(r_2500.ok) << r_2500.error;
    EXPECT_EQ(bridge.Streamer().GetChunk({9, 0})->current_tier, ResidencyTier::kCore);
    EXPECT_EQ(bridge.Streamer().GetChunk({0, 0})->current_tier, ResidencyTier::kRelease);
    EXPECT_EQ(bridge.Streamer().GetChunk({0, 0})->state, ChunkResidencyState::kUnloaded);
    EXPECT_FALSE(bridge.HasActiveChunk({0, 0}));
    EXPECT_GE(bridge.Stats().evicted_chunks, 1u);
    EXPECT_FALSE(r_2500.newly_evicted_mesh_ids.empty());

    // Step 6: Drive past corridor to x = 6000 m -> ALL tiles > 2025 m away MUST evict with zero leaks!
    auto r_far = bridge.UpdateForEgo({6000.0, 0.0, 0.0}, {0.0f, 0.0f, 0.0f}, /*snapshot=*/6u, 5.0f);
    ASSERT_TRUE(r_far.ok) << r_far.error;
    EXPECT_EQ(bridge.Stats().loaded_chunks, 0u);
    EXPECT_EQ(bridge.Stats().active_blas_meshes, 0u);
    EXPECT_TRUE(bridge.ActiveMeshIds().empty());
    EXPECT_EQ(bridge.Stats().evicted_chunks, bridge.Stats().total_chunk_loads)
        << "Every loaded chunk must be cleanly evicted with zero leaked BLAS/meshes";
    if (renderer_ptr) {
        EXPECT_EQ(renderer_ptr->TlasHandle(), VK_NULL_HANDLE)
            << "TLAS must be cleared when last tile evicts with zero dynamic instances";
        EXPECT_EQ(renderer_ptr->ActiveInstanceCount(), 0u);
        EXPECT_EQ(renderer_ptr->ActiveBlasCount(), 0u);
    }

    if (renderer_ptr) {
        renderer.Shutdown();
        vk_ctx.Shutdown();
    }
}

// ===========================================================================
// Test 5: Tile Eviction WITH Active Dynamic Instances (Zero BLAS UAF Regression)
// ===========================================================================

TEST(MapStreamingBridgeTest, TileEvictionPreservesDynamicActorBlasAndClearsLastTileSafely) {
    VulkanContext vk_ctx;
    VulkanContextConfig vk_cfg;
    vk_cfg.app_name = "test_streaming_dyn_blas_uaf";
    vk_cfg.require_hardware_rt = true;
    auto vk_init = vk_ctx.Initialize(vk_cfg);
    ASSERT_TRUE(vk_init.ok) << vk_init.message;

    PhotorealVulkanRenderer renderer;
    std::string err;
    ASSERT_TRUE(renderer.Initialize(&vk_ctx, "", "", &err)) << err;

    ScopedTempDir tmp("gs_test_map_streaming_dyn_uaf");
    const fs::path map_dir = tmp.path / "corridor_dyn_map";
    constexpr int32_t kNumTiles = 12;
    constexpr float kTileSizeM = 256.0f;
    ASSERT_TRUE(BuildSyntheticOfflineMapPackage(map_dir, kNumTiles, kTileSizeM, &err)) << err;

    // Upload a dynamic vehicle mesh (mesh_id = 777) into the renderer before streaming tiles.
    constexpr uint32_t kDynMeshId = 777u;
    constexpr uint32_t kDynInstanceId = 7770u;
    MeshGeometry car_geom;
    {
        auto add_quad = [&](Vec3f p0, Vec3f p1, Vec3f p2, Vec3f p3, Vec3f n) {
            uint32_t base = static_cast<uint32_t>(car_geom.vertices.size());
            car_geom.vertices.push_back({p0, n, {0.0f, 0.0f}});
            car_geom.vertices.push_back({p1, n, {1.0f, 0.0f}});
            car_geom.vertices.push_back({p2, n, {1.0f, 1.0f}});
            car_geom.vertices.push_back({p3, n, {0.0f, 1.0f}});
            car_geom.indices.insert(car_geom.indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
            PrimitiveMapping pm{};
            pm.part_id = 1u;
            pm.material_id = ToMaterialId(PhotorealMaterialSlot::kPaintRed);
            pm.semantic_class_id = SemanticClassId::kVehicle;
            car_geom.primitive_mappings.push_back(pm);
            car_geom.primitive_mappings.push_back(pm);
        };
        Vec3f mn{-2.2f, -0.95f, 0.2f}, mx{2.2f, 0.95f, 1.5f};
        add_quad({mn.x, mn.y, mx.z}, {mx.x, mn.y, mx.z}, {mx.x, mx.y, mx.z}, {mn.x, mx.y, mx.z}, {0, 0, 1});
        add_quad({mn.x, mx.y, mn.z}, {mx.x, mx.y, mn.z}, {mx.x, mn.y, mn.z}, {mn.x, mn.y, mn.z}, {0, 0, -1});
        add_quad({mx.x, mn.y, mn.z}, {mx.x, mx.y, mn.z}, {mx.x, mx.y, mx.z}, {mx.x, mn.y, mx.z}, {1, 0, 0});
        add_quad({mn.x, mx.y, mn.z}, {mn.x, mn.y, mn.z}, {mn.x, mn.y, mx.z}, {mn.x, mx.y, mx.z}, {-1, 0, 0});
        add_quad({mx.x, mx.y, mn.z}, {mn.x, mx.y, mn.z}, {mn.x, mx.y, mx.z}, {mx.x, mx.y, mx.z}, {0, 1, 0});
        add_quad({mn.x, mn.y, mn.z}, {mx.x, mn.y, mn.z}, {mx.x, mn.y, mx.z}, {mn.x, mn.y, mx.z}, {0, -1, 0});
        car_geom.RecomputeBounds();
    }

    PhotorealInstanceInput dyn_car{};
    dyn_car.mesh_id = kDynMeshId;
    dyn_car.instance_id = kDynInstanceId;
    dyn_car.transform = Transform3f{{12.0f, 0.0f, 0.0f}, Quatf::Identity()};
    dyn_car.scale = {1.0f, 1.0f, 1.0f};
    ASSERT_TRUE(renderer.UploadSceneMeshesAndInstances({{kDynMeshId, car_geom}}, {dyn_car}, &err)) << err;
    ASSERT_TRUE(renderer.HasBlas(kDynMeshId));

    StreamingBridgeConfig cfg;
    cfg.streaming.core_radius_m = 100.0f;
    cfg.streaming.active_radius_m = 300.0f;
    cfg.streaming.preload_radius_m = 800.0f;
    cfg.streaming.far_hlod_radius_m = 2000.0f;
    cfg.streaming.hysteresis_m = 25.0f;
    cfg.streaming.tile_size_m = kTileSizeM;

    MapStreamingSceneBridge bridge(&renderer, cfg);
    ASSERT_TRUE(bridge.LoadMapPackage(map_dir.string(), "", "1.0.0", &err)) << err;

    // Step 1: Stream tiles around x = 0 with active dynamic vehicle.
    auto r1 = bridge.UpdateForEgo({0.0, 0.0, 0.0}, {0.0f, 0.0f, 0.0f}, 1u, 5.0f, {dyn_car});
    ASSERT_TRUE(r1.ok) << r1.error;
    EXPECT_TRUE(renderer.HasBlas(kDynMeshId));

    // Step 2: Drive to x = 2500 m so Tile 0 evicts WHILE dynamic vehicle is still active!
    dyn_car.transform.translation = {2512.0f, 0.0f, 0.0f};
    auto r2 = bridge.UpdateForEgo({2500.0, 0.0, 0.0}, {0.0f, 0.0f, 0.0f}, 2u, 5.0f, {dyn_car});
    ASSERT_TRUE(r2.ok) << r2.error;
    ASSERT_FALSE(r2.newly_evicted_mesh_ids.empty()) << "Expected tile eviction at x = 2500 m";
    EXPECT_TRUE(renderer.HasBlas(kDynMeshId))
        << "CRITICAL: dynamic actor BLAS must NEVER be destroyed during map tile eviction!";

    // Render a real Vulkan ray-query frame at x = 2500 m looking directly at the dynamic car at x = 2512 m.
    PhotorealEnvConfig env = renderer.Environment();
    env.spp = 1;
    env.enable_denoiser = false;
    env.enable_ddgi = false;
    ASSERT_TRUE(renderer.SetEnvironment(env, &err)) << err;

    PhotorealCameraView view{};
    view.camera_id = "uaf_check_cam";
    view.width = 128;
    view.height = 72;
    view.intrinsics = {128, 72, 110.0f, 110.0f, 63.5f, 35.5f, 0.0f};
    view.t_world_cam = MakeForwardCameraExtrinsics({2500.0f, 0.0f, 1.4f});
    view.enable_svgf = false;
    view.enable_sharc = false;
    view.readback_hdr = true;
    view.readback_depth = true;
    view.readback_ids = true;

    PhotorealRenderOutput out{};
    ASSERT_TRUE(renderer.RenderCamera(view, out, &err)) << err;
    ASSERT_TRUE(out.ok);
    uint32_t car_hits = 0;
    for (size_t i = 0; i < out.instance_ids.size(); ++i) {
        if (out.instance_ids[i] == kDynInstanceId) {
            car_hits++;
            EXPECT_GT(out.depth_m[i], 8.0f);
            EXPECT_LT(out.depth_m[i], 16.0f);
            EXPECT_TRUE(std::isfinite(out.hdr_color[i].x));
        }
    }
    EXPECT_GT(car_hits, 40u) << "Dynamic vehicle BLAS must remain intact and render cleanly after tile eviction";

    // Step 3: Drive far beyond corridor with empty dynamic instances -> TLAS & all BLASes clear cleanly!
    auto r3 = bridge.UpdateForEgo({6000.0, 0.0, 0.0}, {0.0f, 0.0f, 0.0f}, 3u, 5.0f, {});
    ASSERT_TRUE(r3.ok) << r3.error;
    EXPECT_EQ(renderer.TlasHandle(), VK_NULL_HANDLE);
    EXPECT_EQ(renderer.ActiveInstanceCount(), 0u);
    EXPECT_EQ(renderer.ActiveBlasCount(), 0u);

    renderer.Shutdown();
    vk_ctx.Shutdown();
}

// ===========================================================================
// Test 6: Free-List GPU Geometry Arena Incremental Scatter-Copy & Zero Full Rebuilds
// ===========================================================================

TEST(MapStreamingBridgeTest, FreeListArenaIncrementalUploadZeroFullRebuildsAcrossEvictReload) {
    VulkanContext vk_ctx;
    VulkanContextConfig vk_cfg;
    vk_cfg.app_name = "test_freelist_arena_streaming";
    vk_cfg.require_hardware_rt = true;
    auto vk_init = vk_ctx.Initialize(vk_cfg);
    ASSERT_TRUE(vk_init.ok) << vk_init.message;

    PhotorealVulkanRenderer renderer;
    std::string err;
    ASSERT_TRUE(renderer.Initialize(&vk_ctx, "", "", &err)) << err;

    ScopedTempDir tmp("gs_test_freelist_arena");
    const fs::path map_dir = tmp.path / "arena_corridor_map";
    constexpr int32_t kNumTiles = 12;
    constexpr float kTileSizeM = 256.0f;
    ASSERT_TRUE(BuildSyntheticOfflineMapPackage(map_dir, kNumTiles, kTileSizeM, &err)) << err;

    StreamingBridgeConfig cfg;
    cfg.streaming.core_radius_m = 100.0f;
    cfg.streaming.active_radius_m = 300.0f;
    cfg.streaming.preload_radius_m = 800.0f;
    cfg.streaming.far_hlod_radius_m = 2000.0f;
    cfg.streaming.hysteresis_m = 25.0f;
    cfg.streaming.tile_size_m = kTileSizeM;

    MapStreamingSceneBridge bridge(&renderer, cfg);
    ASSERT_TRUE(bridge.LoadMapPackage(map_dir.string(), "", "1.0.0", &err)) << err;

    // 1. Initial load at x = 0 m allocates initial arena capacity once.
    auto r0 = bridge.UpdateForEgo({0.0, 0.0, 0.0}, {0.0f, 0.0f, 0.0f}, 1u, 5.0f);
    ASSERT_TRUE(r0.ok) << r0.error;
    EXPECT_GT(renderer.ArenaIncrementalUploadCount(), 0u);

    const uint64_t full_rebuilds_after_init = renderer.GeometryFullRebuildCount();
    const uint64_t inc_uploads_after_init = renderer.ArenaIncrementalUploadCount();

    // 2. Drive to x = 2500 m (evicts early tiles & loads far tiles incrementally into arena).
    auto r1 = bridge.UpdateForEgo({2500.0, 0.0, 0.0}, {0.0f, 0.0f, 0.0f}, 2u, 5.0f);
    ASSERT_TRUE(r1.ok) << r1.error;
    ASSERT_FALSE(r1.newly_evicted_mesh_ids.empty());

    // 3. Drive back to x = 0 m (evicts far tiles & reloads tiles 0..3 into freed Free-List ranges!).
    auto r2 = bridge.UpdateForEgo({0.0, 0.0, 0.0}, {0.0f, 0.0f, 0.0f}, 3u, 5.0f);
    ASSERT_TRUE(r2.ok) << r2.error;
    ASSERT_FALSE(r2.newly_evicted_mesh_ids.empty());

    EXPECT_EQ(renderer.GeometryFullRebuildCount(), full_rebuilds_after_init)
        << "Streaming evict/reload cycles must reuse Free-List Arena slots with ZERO full arena rebuilds!";
    EXPECT_GT(renderer.ArenaIncrementalUploadCount(), inc_uploads_after_init)
        << "Streaming new/reloaded tiles must use incremental scatter-copy uploads";

    // 4. Render frame at x = 0 m to prove reloaded tile geometry in reused arena ranges traces cleanly.
    PhotorealEnvConfig env = renderer.Environment();
    env.spp = 1;
    env.enable_denoiser = false;
    env.enable_ddgi = false;
    ASSERT_TRUE(renderer.SetEnvironment(env, &err)) << err;

    PhotorealCameraView view{};
    view.camera_id = "arena_verify_cam";
    view.width = 128;
    view.height = 72;
    view.intrinsics = {128, 72, 110.0f, 110.0f, 63.5f, 35.5f, 0.0f};
    view.t_world_cam = MakeForwardCameraExtrinsics({10.0f, 0.0f, 1.5f});
    view.enable_svgf = false;
    view.enable_sharc = false;
    view.readback_depth = true;

    PhotorealRenderOutput out{};
    ASSERT_TRUE(renderer.RenderCamera(view, out, &err)) << err;
    ASSERT_TRUE(out.ok);
    uint32_t valid_road_hits = 0;
    for (float d : out.depth_m) {
        if (std::isfinite(d) && d > 1.0f && d < 250.0f) valid_road_hits++;
    }
    EXPECT_GT(valid_road_hits, 2000u)
        << "Reloaded map tiles in reused Free-List Arena ranges must trace cleanly";

    renderer.Shutdown();
    vk_ctx.Shutdown();
}

}  // namespace
}  // namespace gs
