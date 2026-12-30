#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <vector>

#include <nlohmann/json.hpp>

#include "interfaces/cuda/cuda_external_interop.hpp"
#include "interfaces/network/wire_protocol.hpp"
#include "interfaces/ros/ros2_dds_bridge.hpp"
#include "interfaces/shared_memory/buffer_lease_pool.hpp"
#include "simulation/physics/physics_backend_adapter.hpp"
#include "simulation/scenario/esmini_adapter.hpp"
#include "tools/common/glb_io.hpp"

namespace fs = std::filesystem;

namespace {

std::string SourceDir() {
#ifdef GS_SOURCE_DIR
    return std::string(GS_SOURCE_DIR);
#else
    return ".";
#endif
}

std::string ToolsBinDir() {
#ifdef GS_TOOLS_BIN_DIR
    return std::string(GS_TOOLS_BIN_DIR);
#else
    return "./tools";
#endif
}

struct ScopedTempDir {
    fs::path path;
    explicit ScopedTempDir(const std::string& prefix) {
        std::string tmpl = (fs::temp_directory_path() / (prefix + "XXXXXX")).string();
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char* res = ::mkdtemp(buf.data());
        if (res) {
            path = fs::path(res);
        }
    }
    ~ScopedTempDir() {
        if (!path.empty()) {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    }
};

// Build a curved 2-part subdivided surface mesh with deliberately scrambled triangle order
// so meshoptimizer vertex-cache optimization yields a measurable ACMR reduction, while
// every triangle carries an explicit (part_id, material_id, semantic_class_id) mapping.
gs::tools::ToolScene BuildScrambledMultiPartMesh() {
    gs::tools::ToolScene scene;
    scene.unit = "meters";
    scene.coord_frame = "enu";
    scene.asset_name = "Vehicle_SedanA_Body_LOD0";

    gs::tools::ToolMaterial mat0;
    mat0.name = "body_paint";
    mat0.base_color[0] = 0.2f;
    mat0.base_color[1] = 0.4f;
    mat0.base_color[2] = 0.8f;
    mat0.base_color[3] = 1.0f;
    mat0.metallic = 0.7f;
    mat0.roughness = 0.25f;
    scene.materials.push_back(mat0);

    gs::tools::ToolMeshPrimitive prim;
    prim.name = "chassis_grid";
    prim.material_index = 0;

    constexpr int kGridN = 24;
    constexpr int kVertsPerRow = kGridN + 1;

    for (int j = 0; j < kVertsPerRow; ++j) {
        for (int i = 0; i < kVertsPerRow; ++i) {
            float u = static_cast<float>(i) / static_cast<float>(kGridN);
            float v = static_cast<float>(j) / static_cast<float>(kGridN);
            float x = u * 12.0f;
            float y = v * 12.0f;
            // Gentle smooth dome so simplification has real 3D curvature
            float z = 0.4f * std::sin(u * 3.14159265f) * std::sin(v * 3.14159265f);

            gs::tools::ToolVertex vert;
            vert.position = {x, y, z};
            vert.normal = {0.0f, 0.0f, 1.0f};
            vert.uv = {u, v};
            prim.vertices.push_back(vert);
        }
    }

    struct TriEntry {
        uint32_t i0, i1, i2;
        gs::tools::ToolPrimitiveMapping pm;
    };
    std::vector<TriEntry> tris;
    tris.reserve(static_cast<size_t>(kGridN) * kGridN * 2);

    for (int j = 0; j < kGridN; ++j) {
        for (int i = 0; i < kGridN; ++i) {
            uint32_t v00 = static_cast<uint32_t>(j * kVertsPerRow + i);
            uint32_t v10 = static_cast<uint32_t>(j * kVertsPerRow + (i + 1));
            uint32_t v01 = static_cast<uint32_t>((j + 1) * kVertsPerRow + i);
            uint32_t v11 = static_cast<uint32_t>((j + 1) * kVertsPerRow + (i + 1));

            // Split grid into two distinct (part_id, material_id, semantic_class_id) halves
            gs::tools::ToolPrimitiveMapping pm;
            if (i < kGridN / 2) {
                pm.part_id = 101;
                pm.material_id = 11;
                pm.semantic_class_id = 4;
            } else {
                pm.part_id = 202;
                pm.material_id = 22;
                pm.semantic_class_id = 7;
            }
            tris.push_back({v00, v10, v11, pm});
            tris.push_back({v00, v11, v01, pm});
        }
    }

    // Deterministic prime-stride permutation to create poor initial vertex-cache locality (high ACMR).
    const size_t n = tris.size();
    const size_t stride = 353;  // coprime to 1152 (24*24*2)
    for (size_t k = 0; k < n; ++k) {
        const auto& t = tris[(k * stride) % n];
        prim.indices.push_back(t.i0);
        prim.indices.push_back(t.i1);
        prim.indices.push_back(t.i2);
        prim.primitive_mappings.push_back(t.pm);
    }

    scene.primitives.push_back(std::move(prim));
    return scene;
}

}  // namespace

// ===========================================================================
// Test 1: asset_compiler + Real meshoptimizer + Meshlets + BC5/BC7 Packing
// ===========================================================================

TEST(EcosystemIntegrationsTest, AssetCompilerMeshoptSimplificationMeshletsAndBcPacking) {
    ScopedTempDir tmp("gs_eco_asset_");
    ASSERT_FALSE(tmp.path.empty());

    fs::path src_glb = tmp.path / "vehicle_body.glb";
    fs::path compile_out = tmp.path / "compiled_asset";

    gs::tools::ToolScene src_scene = BuildScrambledMultiPartMesh();
    std::string write_err;
    ASSERT_TRUE(gs::tools::WriteGlb(src_scene, src_glb.string(), &write_err)) << write_err;

    // Count expected per-(part_id, material_id, semantic_class_id) triangle histogram
    using Key = std::tuple<uint32_t, uint32_t, uint32_t>;
    std::map<Key, size_t> expected_hist;
    for (const auto& pm : src_scene.primitives[0].primitive_mappings) {
        expected_hist[{pm.part_id, pm.material_id, pm.semantic_class_id}]++;
    }
    ASSERT_EQ(expected_hist.size(), 2u);

    fs::path asset_compiler = fs::path(ToolsBinDir()) / "asset_compiler";
    ASSERT_TRUE(fs::exists(asset_compiler)) << "Missing binary: " << asset_compiler;

    std::string cmd = "\"" + asset_compiler.string() + "\" --compile-asset \"" +
                      src_glb.string() + "\" --output \"" + compile_out.string() + "\"";
    int rc = std::system(cmd.c_str());
    ASSERT_EQ(rc, 0) << "asset_compiler --compile-asset failed";

    // Parse compiled_asset.json and verify meshoptimizer stats & meshlet bounds
    fs::path manifest_path = compile_out / "compiled_asset.json";
    ASSERT_TRUE(fs::exists(manifest_path));
    nlohmann::json manifest;
    {
        std::ifstream ifs(manifest_path);
        ifs >> manifest;
    }

    EXPECT_GT(manifest.value("meshoptimizer_version", 0), 0);
    EXPECT_TRUE(manifest.value("primitive_mappings_verified", false));
    ASSERT_TRUE(manifest.contains("lods") && manifest["lods"].size() == 3u);

    const auto& lod0_j = manifest["lods"][0];
    const auto& lod1_j = manifest["lods"][1];
    const auto& lod2_j = manifest["lods"][2];

    size_t lod0_tris = lod0_j["triangles"].get<size_t>();
    size_t lod1_tris = lod1_j["triangles"].get<size_t>();
    size_t lod2_tris = lod2_j["triangles"].get<size_t>();
    EXPECT_EQ(lod0_tris, 1152u);
    EXPECT_LT(lod1_tris, lod0_tris);
    EXPECT_GT(lod1_tris, 0u);
    EXPECT_LE(lod2_tris, lod1_tris);
    EXPECT_GT(lod2_tris, 0u);

    // Verify real vertex-cache ACMR improvement from meshopt_optimizeVertexCache!
    float acmr_before = lod0_j["meshopt"]["acmr_before"].get<float>();
    float acmr_after = lod0_j["meshopt"]["acmr_after"].get<float>();
    EXPECT_GT(acmr_before, 1.5f);
    EXPECT_LT(acmr_after, acmr_before);
    EXPECT_LT(acmr_after, 1.1f);

    // Verify Meshlets + bounding cones
    ASSERT_TRUE(manifest.contains("meshlets"));
    size_t meshlet_count = manifest["meshlets"]["lod0_meshlet_count"].get<size_t>();
    size_t meshlet_tris = manifest["meshlets"]["lod0_total_triangles"].get<size_t>();
    EXPECT_GT(meshlet_count, 0u);
    EXPECT_EQ(meshlet_tris, lod0_tris);

    const auto& bounds_arr = manifest["meshlets"]["lod0_bounds"];
    ASSERT_EQ(bounds_arr.size(), meshlet_count);
    for (const auto& mb : bounds_arr) {
        EXPECT_GT(mb["vertex_count"].get<uint32_t>(), 0u);
        EXPECT_LE(mb["vertex_count"].get<uint32_t>(), 64u);
        EXPECT_GT(mb["triangle_count"].get<uint32_t>(), 0u);
        EXPECT_LE(mb["triangle_count"].get<uint32_t>(), 124u);
        EXPECT_GT(mb["radius"].get<float>(), 0.0f);
        EXPECT_TRUE(std::isfinite(mb["cone_cutoff"].get<float>()));
        Key mk{mb["part_id"].get<uint32_t>(),
               mb["material_id"].get<uint32_t>(),
               mb["semantic_class_id"].get<uint32_t>()};
        EXPECT_TRUE(expected_hist.count(mk) > 0);
    }

    // Read back LOD0/LOD1/LOD2 GLBs and verify 100% preserved primitive mappings!
    gs::tools::ToolScene loaded_lod0, loaded_lod1, loaded_lod2;
    gs::tools::GlbReadOptions ropts;
    ropts.require_primitive_mappings = true;
    std::string read_err;
    ASSERT_TRUE(gs::tools::ReadGltfOrGlb((compile_out / "lod0.glb").string(), &loaded_lod0, ropts, &read_err)) << read_err;
    ASSERT_TRUE(gs::tools::ReadGltfOrGlb((compile_out / "lod1.glb").string(), &loaded_lod1, ropts, &read_err)) << read_err;
    ASSERT_TRUE(gs::tools::ReadGltfOrGlb((compile_out / "lod2.glb").string(), &loaded_lod2, ropts, &read_err)) << read_err;

    std::map<Key, size_t> lod0_hist;
    for (const auto& p : loaded_lod0.primitives) {
        ASSERT_EQ(p.primitive_mappings.size(), p.indices.size() / 3);
        for (const auto& pm : p.primitive_mappings) {
            lod0_hist[{pm.part_id, pm.material_id, pm.semantic_class_id}]++;
        }
    }
    EXPECT_EQ(lod0_hist, expected_hist) << "LOD0 must preserve 100% of primitive mapping counts";

    // Both part/material groups must survive LOD1 and LOD2 simplification without boundary mixing.
    for (const auto* lod_scene : {&loaded_lod1, &loaded_lod2}) {
        std::set<Key> seen_keys;
        for (const auto& p : lod_scene->primitives) {
            ASSERT_EQ(p.primitive_mappings.size(), p.indices.size() / 3);
            for (const auto& pm : p.primitive_mappings) {
                Key k{pm.part_id, pm.material_id, pm.semantic_class_id};
                EXPECT_TRUE(expected_hist.count(k) > 0);
                seen_keys.insert(k);
            }
        }
        EXPECT_EQ(seen_keys.size(), 2u);
    }

    // Verify map_packager BC7 (color) / BC5 (normal) + mipmap chain descriptor packing!
    fs::path map_in = tmp.path / "mini_map_in";
    fs::path map_out = tmp.path / "mini_map_out";
    fs::create_directories(map_in / "editor");
    fs::create_directories(map_in / "roads");
    fs::create_directories(map_in / "runtime" / "tiles");
    fs::create_directories(map_in / "assets" / "textures");

    ASSERT_TRUE(gs::tools::WriteGlb(src_scene, (map_in / "runtime" / "tiles" / "tile_0_0.glb").string(), &write_err));
    {
        std::ofstream(map_in / "assets" / "textures" / "asphalt_albedo.png") << "PNG_COLOR_DATA";
        std::ofstream(map_in / "assets" / "textures" / "asphalt_normal.png") << "PNG_NORMAL_DATA";
        std::ofstream(map_in / "roads" / "road_network.json") << R"({"schema_version":1,"roads":[]})";
        std::ofstream(map_in / "editor" / "scene.json") << R"({
            "map_id": "EcoTestMap",
            "tile_size_m": 256.0,
            "tiles": [{"tile_x": 0, "tile_y": 0, "chunk_id": "tile_0_0", "glb_path": "runtime/tiles/tile_0_0.glb"}]
        })";
    }

    std::string pkg_cmd = "\"" + asset_compiler.string() + "\" --package-map \"" +
                          map_in.string() + "\" --output \"" + map_out.string() + "\" --map-id EcoTestMap";
    ASSERT_EQ(std::system(pkg_cmd.c_str()), 0);

    nlohmann::json map_j, tex_j;
    {
        std::ifstream ifs(map_out / "map.json");
        ifs >> map_j;
    }
    ASSERT_TRUE(map_j.contains("texture_compression"));
    EXPECT_EQ(map_j["texture_compression"]["color_format"], "BC7_SRGB");
    EXPECT_EQ(map_j["texture_compression"]["normal_format"], "BC5_UNORM");
    EXPECT_GT(map_j["texture_compression"]["bc7_count"].get<size_t>(), 0u);
    EXPECT_GT(map_j["texture_compression"]["bc5_count"].get<size_t>(), 0u);

    fs::path tex_desc_path = map_out / map_j["texture_compression"]["descriptor_path"].get<std::string>();
    ASSERT_TRUE(fs::exists(tex_desc_path));
    {
        std::ifstream ifs(tex_desc_path);
        ifs >> tex_j;
    }
    bool found_bc7 = false;
    bool found_bc5 = false;
    for (const auto& td : tex_j["textures"]) {
        uint32_t mip_count = td["mip_count"].get<uint32_t>();
        uint32_t base_w = td["base_width"].get<uint32_t>();
        ASSERT_GE(base_w, 128u);
        uint32_t expected_mips = 1;
        for (uint32_t d = base_w; d > 1u; d >>= 1u) ++expected_mips;
        EXPECT_EQ(mip_count, expected_mips);
        ASSERT_EQ(td["mips"].size(), expected_mips);
        EXPECT_EQ(td["mips"][0]["width"].get<uint32_t>(), base_w);
        EXPECT_EQ(td["mips"][expected_mips - 1]["width"].get<uint32_t>(), 1u);
        EXPECT_GT(td["compression_ratio"].get<double>(), 3.5);
        if (td["compression_format"] == "BC7_SRGB") {
            EXPECT_EQ(td["color_space"], "sRGB");
            found_bc7 = true;
        }
        if (td["compression_format"] == "BC5_UNORM") {
            EXPECT_EQ(td["color_space"], "linear");
            found_bc5 = true;
        }
    }
    EXPECT_TRUE(found_bc7);
    EXPECT_TRUE(found_bc5);
}

// ===========================================================================
// Test 2: ROS 2 / DDS CDR Round-Trip + QoS Depth + Channel Separation + UDP
// ===========================================================================

TEST(EcosystemIntegrationsTest, Ros2DdsCdrRoundTripQosAndChannelSeparation) {
    using namespace gs::ros;

    Ros2DdsBridge bridge;

    // Explicit channel separation: control message on sensor channel MUST be rejected!
    EXPECT_EQ(bridge.RegisterTopic({"/bad_mix", "ackermann_msgs/msg/AckermannDriveStamped",
                                    DdsTopicChannel::kSensorData, DdsQosProfile::SensorDataDefault()}),
              gs::SimErrorCode::kRoleConflict);
    // Sensor message on control channel MUST be rejected!
    EXPECT_EQ(bridge.RegisterTopic({"/bad_sensor", "sensor_msgs/msg/Image",
                                    DdsTopicChannel::kControlCommand, DdsQosProfile::ControlCommandDefault()}),
              gs::SimErrorCode::kRoleConflict);

    // Register all 7 standard autonomous driving topics on proper channels
    ASSERT_EQ(bridge.RegisterTopic({"/clock", "rosgraph_msgs/msg/Clock",
                                    DdsTopicChannel::kClockAndTf, DdsQosProfile::ClockAndTfDefault(4)}),
              gs::SimErrorCode::kOk);
    ASSERT_EQ(bridge.RegisterTopic({"/sensors/cam_front/image", "sensor_msgs/msg/Image",
                                    DdsTopicChannel::kSensorData, DdsQosProfile::SensorDataDefault(3)}),
              gs::SimErrorCode::kOk);
    ASSERT_EQ(bridge.RegisterTopic({"/sensors/lidar_top/points", "sensor_msgs/msg/PointCloud2",
                                    DdsTopicChannel::kSensorData, DdsQosProfile::SensorDataDefault(4)}),
              gs::SimErrorCode::kOk);
    ASSERT_EQ(bridge.RegisterTopic({"/sensors/imu/data", "sensor_msgs/msg/Imu",
                                    DdsTopicChannel::kSensorData, DdsQosProfile::SensorDataDefault(4)}),
              gs::SimErrorCode::kOk);
    ASSERT_EQ(bridge.RegisterTopic({"/sensors/gnss/fix", "sensor_msgs/msg/NavSatFix",
                                    DdsTopicChannel::kSensorData, DdsQosProfile::SensorDataDefault(4)}),
              gs::SimErrorCode::kOk);
    ASSERT_EQ(bridge.RegisterTopic({"/tf", "tf2_msgs/msg/TFMessage",
                                    DdsTopicChannel::kClockAndTf, DdsQosProfile::ClockAndTfDefault(4)}),
              gs::SimErrorCode::kOk);
    ASSERT_EQ(bridge.RegisterTopic({"/control/ackermann_cmd", "ackermann_msgs/msg/AckermannDriveStamped",
                                    DdsTopicChannel::kControlCommand, DdsQosProfile::ControlCommandDefault(8)}),
              gs::SimErrorCode::kOk);

    // Cross-channel subscribe/publish rejection
    EXPECT_EQ(bridge.Subscribe("/control/ackermann_cmd", "rogue_sub", DdsTopicChannel::kSensorData),
              gs::SimErrorCode::kRoleConflict);
    EXPECT_EQ(bridge.PublishRaw("/control/ackermann_cmd", DdsTopicChannel::kSensorData,
                                {0x00, 0x01, 0x00, 0x00}),
              gs::SimErrorCode::kRoleConflict);

    ASSERT_EQ(bridge.Subscribe("/clock", "sim_sub", DdsTopicChannel::kClockAndTf), gs::SimErrorCode::kOk);
    ASSERT_EQ(bridge.Subscribe("/sensors/cam_front/image", "cam_sub", DdsTopicChannel::kSensorData), gs::SimErrorCode::kOk);
    ASSERT_EQ(bridge.Subscribe("/sensors/lidar_top/points", "lidar_sub", DdsTopicChannel::kSensorData), gs::SimErrorCode::kOk);
    ASSERT_EQ(bridge.Subscribe("/sensors/imu/data", "imu_sub", DdsTopicChannel::kSensorData), gs::SimErrorCode::kOk);
    ASSERT_EQ(bridge.Subscribe("/sensors/gnss/fix", "gnss_sub", DdsTopicChannel::kSensorData), gs::SimErrorCode::kOk);
    ASSERT_EQ(bridge.Subscribe("/tf", "tf_sub", DdsTopicChannel::kClockAndTf), gs::SimErrorCode::kOk);
    ASSERT_EQ(bridge.Subscribe("/control/ackermann_cmd", "ctrl_sub", DdsTopicChannel::kControlCommand), gs::SimErrorCode::kOk);

    auto verify_cdr_header = [](const std::vector<uint8_t>& buf) {
        ASSERT_GE(buf.size(), 4u);
        EXPECT_EQ(buf[0], 0x00);
        EXPECT_EQ(buf[1], 0x01);
        EXPECT_EQ(buf[2], 0x00);
        EXPECT_EQ(buf[3], 0x00);
    };

    // 1. Clock round-trip
    {
        RosClockMsg clk;
        clk.clock = RosTime::FromRationalTime(gs::RationalTime::FromMilliseconds(1250));
        ASSERT_EQ(bridge.PublishClock("/clock", clk), gs::SimErrorCode::kOk);
        DdsMessageEnvelope env;
        ASSERT_EQ(bridge.PollMessage("/clock", "sim_sub", &env), gs::SimErrorCode::kOk);
        verify_cdr_header(env.cdr_payload);
        RosClockMsg dec;
        ASSERT_EQ(DeserializeCdr(env.cdr_payload.data(), env.cdr_payload.size(), &dec), gs::SimErrorCode::kOk);
        EXPECT_EQ(dec.clock.sec, 1);
        EXPECT_EQ(dec.clock.nanosec, 250000000u);
    }

    // 2. Image round-trip + QoS bounded depth enforcement (depth=3, publish 6 -> drops 3 oldest)
    {
        for (uint32_t f = 1; f <= 6; ++f) {
            RosImageMsg img;
            img.header.stamp = {static_cast<int32_t>(f), 1000u * f};
            img.header.frame_id = "cam_front";
            img.width = 4;
            img.height = 2;
            img.encoding = "rgb8";
            img.step = 12;
            img.data.assign(24, static_cast<uint8_t>(f * 10));
            ASSERT_EQ(bridge.PublishImage("/sensors/cam_front/image", img), gs::SimErrorCode::kOk);
        }
        EXPECT_EQ(bridge.QueuedMessageCount("/sensors/cam_front/image", "cam_sub"), 3u);
        DdsTopicStats st;
        ASSERT_EQ(bridge.GetTopicStats("/sensors/cam_front/image", &st), gs::SimErrorCode::kOk);
        EXPECT_EQ(st.published_count, 6u);
        EXPECT_EQ(st.dropped_count, 3u);

        DdsMessageEnvelope env;
        ASSERT_EQ(bridge.PollMessage("/sensors/cam_front/image", "cam_sub", &env), gs::SimErrorCode::kOk);
        verify_cdr_header(env.cdr_payload);
        EXPECT_EQ(env.sequence, 4u);  // Oldest surviving frame is #4
        RosImageMsg dec;
        ASSERT_EQ(DeserializeCdr(env.cdr_payload.data(), env.cdr_payload.size(), &dec), gs::SimErrorCode::kOk);
        EXPECT_EQ(dec.header.frame_id, "cam_front");
        EXPECT_EQ(dec.width, 4u);
        EXPECT_EQ(dec.height, 2u);
        EXPECT_EQ(dec.encoding, "rgb8");
        ASSERT_EQ(dec.data.size(), 24u);
        EXPECT_EQ(dec.data[0], 40u);
    }

    // 3. PointCloud2 round-trip
    {
        RosPointCloud2Msg pc;
        pc.header.stamp = {2, 500000000u};
        pc.header.frame_id = "lidar_top";
        pc.height = 1;
        pc.width = 2;
        pc.fields = {
            {"x", 0, RosPointField::kFloat32, 1},
            {"y", 4, RosPointField::kFloat32, 1},
            {"z", 8, RosPointField::kFloat32, 1},
            {"intensity", 12, RosPointField::kFloat32, 1},
        };
        pc.point_step = 16;
        pc.row_step = 32;
        pc.data.resize(32, 0x3F);
        pc.is_dense = true;
        ASSERT_EQ(bridge.PublishPointCloud2("/sensors/lidar_top/points", pc), gs::SimErrorCode::kOk);
        DdsMessageEnvelope env;
        ASSERT_EQ(bridge.PollMessage("/sensors/lidar_top/points", "lidar_sub", &env), gs::SimErrorCode::kOk);
        verify_cdr_header(env.cdr_payload);
        RosPointCloud2Msg dec;
        ASSERT_EQ(DeserializeCdr(env.cdr_payload.data(), env.cdr_payload.size(), &dec), gs::SimErrorCode::kOk);
        EXPECT_EQ(dec.width, 2u);
        ASSERT_EQ(dec.fields.size(), 4u);
        EXPECT_EQ(dec.fields[3].name, "intensity");
        EXPECT_EQ(dec.data.size(), 32u);
        EXPECT_TRUE(dec.is_dense);
    }

    // 4. Imu round-trip
    {
        RosImuMsg imu;
        imu.header.stamp = {3, 10000000u};
        imu.header.frame_id = "imu_link";
        imu.orientation = {0.0, 0.0, 0.1, 0.995};
        imu.angular_velocity = {0.01, -0.02, 0.15};
        imu.linear_acceleration = {1.2, -0.3, 9.81};
        imu.linear_acceleration_covariance[0] = 0.04;
        ASSERT_EQ(bridge.PublishImu("/sensors/imu/data", imu), gs::SimErrorCode::kOk);
        DdsMessageEnvelope env;
        ASSERT_EQ(bridge.PollMessage("/sensors/imu/data", "imu_sub", &env), gs::SimErrorCode::kOk);
        RosImuMsg dec;
        ASSERT_EQ(DeserializeCdr(env.cdr_payload.data(), env.cdr_payload.size(), &dec), gs::SimErrorCode::kOk);
        EXPECT_DOUBLE_EQ(dec.linear_acceleration.z, 9.81);
        EXPECT_DOUBLE_EQ(dec.angular_velocity.z, 0.15);
        EXPECT_DOUBLE_EQ(dec.linear_acceleration_covariance[0], 0.04);
    }

    // 5. NavSatFix round-trip
    {
        RosNavSatFixMsg fix;
        fix.header.stamp = {4, 0};
        fix.header.frame_id = "gnss_ant";
        fix.status.status = RosNavSatStatus::kStatusGbasFix;
        fix.status.service = RosNavSatStatus::kServiceGps | RosNavSatStatus::kServiceGalileo;
        fix.latitude = 37.4220656;
        fix.longitude = -122.0840897;
        fix.altitude = 15.25;
        fix.position_covariance = {0.5, 0, 0, 0, 0.5, 0, 0, 0, 1.0};
        fix.position_covariance_type = RosNavSatFixMsg::kCovarianceTypeDiagonalKnown;
        ASSERT_EQ(bridge.PublishNavSatFix("/sensors/gnss/fix", fix), gs::SimErrorCode::kOk);
        DdsMessageEnvelope env;
        ASSERT_EQ(bridge.PollMessage("/sensors/gnss/fix", "gnss_sub", &env), gs::SimErrorCode::kOk);
        RosNavSatFixMsg dec;
        ASSERT_EQ(DeserializeCdr(env.cdr_payload.data(), env.cdr_payload.size(), &dec), gs::SimErrorCode::kOk);
        EXPECT_DOUBLE_EQ(dec.latitude, 37.4220656);
        EXPECT_DOUBLE_EQ(dec.longitude, -122.0840897);
        EXPECT_DOUBLE_EQ(dec.altitude, 15.25);
        EXPECT_EQ(dec.status.status, RosNavSatStatus::kStatusGbasFix);
    }

    // 6. TFMessage round-trip
    {
        RosTFMessage tf_msg;
        RosTransformStamped tfs;
        tfs.header.stamp = {5, 0};
        tfs.header.frame_id = "map";
        tfs.child_frame_id = "ego_base_link";
        tfs.transform.translation = {10.5, -1.75, 0.0};
        tfs.transform.rotation = {0.0, 0.0, 0.0, 1.0};
        tf_msg.transforms.push_back(tfs);
        ASSERT_EQ(bridge.PublishTf("/tf", tf_msg), gs::SimErrorCode::kOk);
        DdsMessageEnvelope env;
        ASSERT_EQ(bridge.PollMessage("/tf", "tf_sub", &env), gs::SimErrorCode::kOk);
        RosTFMessage dec;
        ASSERT_EQ(DeserializeCdr(env.cdr_payload.data(), env.cdr_payload.size(), &dec), gs::SimErrorCode::kOk);
        ASSERT_EQ(dec.transforms.size(), 1u);
        EXPECT_EQ(dec.transforms[0].child_frame_id, "ego_base_link");
        EXPECT_DOUBLE_EQ(dec.transforms[0].transform.translation.x, 10.5);
    }

    // 7. AckermannDriveStamped control feedback round-trip + VehicleCommand mapping
    {
        RosAckermannDriveStampedMsg ack;
        ack.header.stamp = RosTime::FromRationalTime(gs::RationalTime::FromMilliseconds(120));
        ack.header.frame_id = "base_link";
        ack.drive.steering_angle = 0.12f;
        ack.drive.steering_angle_velocity = 0.5f;
        ack.drive.speed = 11.5f;
        ack.drive.acceleration = -2.4f;
        ack.drive.jerk = -0.5f;

        ASSERT_EQ(bridge.PublishAckermannDrive("/control/ackermann_cmd", ack), gs::SimErrorCode::kOk);
        DdsMessageEnvelope env;
        ASSERT_EQ(bridge.PollMessage("/control/ackermann_cmd", "ctrl_sub", &env), gs::SimErrorCode::kOk);
        verify_cdr_header(env.cdr_payload);
        RosAckermannDriveStampedMsg dec;
        ASSERT_EQ(DeserializeCdr(env.cdr_payload.data(), env.cdr_payload.size(), &dec), gs::SimErrorCode::kOk);
        EXPECT_FLOAT_EQ(dec.drive.steering_angle, 0.12f);
        EXPECT_FLOAT_EQ(dec.drive.acceleration, -2.4f);

        gs::VehicleCommand vcmd = dec.ToVehicleCommand(/*run_batch=*/7, gs::EntityId{1, 1}, /*seq=*/42);
        EXPECT_EQ(vcmd.run_batch, 7u);
        EXPECT_FLOAT_EQ(vcmd.lateral_value, 0.12f);
        EXPECT_FLOAT_EQ(vcmd.target_accel_mps2, -2.4f);
        EXPECT_EQ(vcmd.requested_effective_time, gs::RationalTime::FromMilliseconds(120));
    }

    // 8. UDP loopback transport between two bridges
    {
        Ros2DdsBridge rx_bridge;
        ASSERT_EQ(rx_bridge.RegisterTopic({"/clock", "rosgraph_msgs/msg/Clock",
                                           DdsTopicChannel::kClockAndTf, DdsQosProfile::ClockAndTfDefault(4)}),
                  gs::SimErrorCode::kOk);
        ASSERT_EQ(rx_bridge.Subscribe("/clock", "udp_rx", DdsTopicChannel::kClockAndTf), gs::SimErrorCode::kOk);
        ASSERT_EQ(rx_bridge.EnableUdpTransport(0), gs::SimErrorCode::kOk);
        ASSERT_GT(rx_bridge.BoundUdpPort(), 0u);

        ASSERT_EQ(bridge.EnableUdpTransport(0, "127.0.0.1", rx_bridge.BoundUdpPort()), gs::SimErrorCode::kOk);
        RosClockMsg clk;
        clk.clock = {99, 123456789u};
        ASSERT_EQ(bridge.PublishClock("/clock", clk), gs::SimErrorCode::kOk);

        DdsMessageEnvelope udp_env;
        gs::SimErrorCode poll_rc = gs::SimErrorCode::kNotFound;
        for (int attempt = 0; attempt < 20 && poll_rc != gs::SimErrorCode::kOk; ++attempt) {
            poll_rc = rx_bridge.PollUdpOnce(&udp_env);
            if (poll_rc != gs::SimErrorCode::kOk) ::usleep(1000);
        }
        ASSERT_EQ(poll_rc, gs::SimErrorCode::kOk);
        RosClockMsg dec;
        ASSERT_EQ(DeserializeCdr(udp_env.cdr_payload.data(), udp_env.cdr_payload.size(), &dec), gs::SimErrorCode::kOk);
        EXPECT_EQ(dec.clock.sec, 99);
        EXPECT_EQ(dec.clock.nanosec, 123456789u);
    }
}

// ===========================================================================
// Test 3: Vulkan <-> CUDA External FD Interop Adapter
// ===========================================================================

TEST(EcosystemIntegrationsTest, CudaExternalFdInteropLeaseZeroCopyAndCpuFallback) {
    using namespace gs::cuda;

    // 1. Requiring physical CUDA GPU on a CPU-only VM gracefully returns kHardwareCapabilityMissing
    {
        CudaExternalInteropAdapter strict_adapter;
        CudaInteropConfig strict_cfg;
        strict_cfg.require_physical_cuda = true;
        strict_cfg.allow_host_mmap_fallback = false;
        gs::SimErrorCode rc = strict_adapter.Initialize(strict_cfg);
        if (rc == gs::SimErrorCode::kOk) {
            EXPECT_EQ(strict_adapter.ActiveBackend(), CudaInteropBackend::kCudaDriverApi);
            // Strict physical CUDA mode must reject non-GPU POSIX memfd handles without silent fallback.
            int plain_fd = CudaExternalInteropAdapter::CreateMemfdBacking(4096, "gs_strict_reject");
            ASSERT_GE(plain_fd, 0);
            gs::BufferLeasePoolManager strict_pool(1, 4096, 4096, 1);
            gs::WriteSlotHandle swh;
            ASSERT_EQ(strict_pool.AcquireForWrite(&swh), gs::SimErrorCode::kOk);
            ASSERT_EQ(strict_pool.CommitWrite(swh, 4096, false), gs::SimErrorCode::kOk);
            gs::BufferLease slease;
            ASSERT_EQ(strict_pool.GrantLease(swh, "strict_cuda", &slease), gs::SimErrorCode::kOk);
            ASSERT_EQ(strict_pool.FinishPublishing(swh), gs::SimErrorCode::kOk);
            ExternalMemoryFdHandle strict_h;
            strict_h.fd = plain_fd;
            strict_h.size_bytes = 4096;
            strict_h.lease = slease;
            strict_h.holder_id = "strict_cuda";
            uint64_t strict_id = 0;
            EXPECT_EQ(strict_adapter.ImportExternalMemory(strict_h, &strict_id), gs::SimErrorCode::kInvalidState);
            ::close(plain_fd);
        } else {
            EXPECT_EQ(rc, gs::SimErrorCode::kHardwareCapabilityMissing);
            EXPECT_FALSE(strict_adapter.IsInitialized());
        }
    }

    // 2. Lease-bound OPAQUE_FD import, zero-copy mmap readback, forged-lease rejection, clean close
    gs::BufferLeasePoolManager pool(/*num_slots=*/2, /*slot_size_bytes=*/4096,
                                    /*retired_byte_budget=*/16384, /*initial_run_batch=*/5);
    gs::WriteSlotHandle wh;
    ASSERT_EQ(pool.AcquireForWrite(&wh), gs::SimErrorCode::kOk);
    ASSERT_EQ(pool.CommitWrite(wh, 4096, /*hw_fence_pending=*/true), gs::SimErrorCode::kOk);
    gs::BufferLease lease;
    ASSERT_EQ(pool.GrantLease(wh, "cuda_consumer", &lease), gs::SimErrorCode::kOk);
    ASSERT_EQ(pool.FinishPublishing(wh), gs::SimErrorCode::kOk);

    CudaExternalInteropAdapter adapter;
    CudaInteropConfig cfg;
    cfg.require_physical_cuda = false;
    cfg.allow_host_mmap_fallback = true;
    cfg.lease_pool = &pool;
    cfg.mark_hw_done_on_release = true;
    cfg.release_pool_lease_on_release = true;
    ASSERT_EQ(adapter.Initialize(cfg), gs::SimErrorCode::kOk);
    EXPECT_TRUE(adapter.IsInitialized());

    constexpr size_t kBufSize = 4096;
    int mem_fd = CudaExternalInteropAdapter::CreateMemfdBacking(kBufSize, "gs_vk_cuda_test");
    ASSERT_GE(mem_fd, 0);

    // Write test payload into the backing memfd before import
    std::vector<uint8_t> pattern(kBufSize);
    for (size_t i = 0; i < kBufSize; ++i) {
        pattern[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
    }
    ASSERT_EQ(::pwrite(mem_fd, pattern.data(), pattern.size(), 0), static_cast<ssize_t>(kBufSize));

    // Reject unbound / invalid lease
    ExternalMemoryFdHandle bad_handle;
    bad_handle.fd = mem_fd;
    bad_handle.size_bytes = kBufSize;
    uint64_t bad_id = 0;
    EXPECT_EQ(adapter.ImportExternalMemory(bad_handle, &bad_id), gs::SimErrorCode::kInvalidArgument);

    // Valid lease-bound import
    ExternalMemoryFdHandle handle;
    handle.fd = mem_fd;
    handle.size_bytes = kBufSize;
    handle.offset_bytes = 0;
    handle.lease = lease;
    handle.holder_id = "cuda_consumer";
    handle.width = 32;
    handle.height = 32;
    handle.stride_bytes = 128;
    handle.pixel_format = gs::PixelFormat::kRGBA32;

    uint64_t import_id = 0;
    ASSERT_EQ(adapter.ImportExternalMemory(handle, &import_id), gs::SimErrorCode::kOk);
    EXPECT_GT(import_id, 0u);

    // Duplicate binding of same lease MUST be rejected
    uint64_t dup_id = 0;
    EXPECT_EQ(adapter.ImportExternalMemory(handle, &dup_id), gs::SimErrorCode::kRoleConflict);

    // Verify readback matches pattern bit-for-bit
    std::vector<uint8_t> readback(kBufSize, 0);
    ASSERT_EQ(adapter.ReadbackMemory(import_id, readback.data(), kBufSize), gs::SimErrorCode::kOk);
    EXPECT_EQ(readback, pattern);

    // Verify zero-copy shared visibility whenever the imported handle uses host mmap staging
    ImportedMemoryInfo info{};
    ASSERT_EQ(adapter.GetImportedMemoryInfo(import_id, &info), gs::SimErrorCode::kOk);
    EXPECT_TRUE(info.fd_valid);
    if (info.backend == CudaInteropBackend::kHostMmapFallback) {
        const void* zc_ptr = nullptr;
        size_t zc_size = 0;
        ASSERT_EQ(adapter.GetZeroCopyHostPointer(import_id, &zc_ptr, &zc_size), gs::SimErrorCode::kOk);
        ASSERT_NE(zc_ptr, nullptr);
        EXPECT_EQ(zc_size, kBufSize);

        uint32_t magic = 0xDEADBEEFu;
        ASSERT_EQ(::pwrite(mem_fd, &magic, sizeof(magic), 64), static_cast<ssize_t>(sizeof(magic)));
        uint32_t observed = 0;
        std::memcpy(&observed, static_cast<const uint8_t*>(zc_ptr) + 64, sizeof(observed));
        EXPECT_EQ(observed, magic) << "Zero-copy mmap pointer must immediately observe backing FD writes";
    }

    // Forged lease release MUST be rejected with kUnauthorized
    gs::BufferLease forged = lease;
    forged.lease_id += 999;
    EXPECT_EQ(adapter.ReleaseExternalMemory(import_id, forged), gs::SimErrorCode::kUnauthorized);

    // Genuine lease release cleans up FD/mapping AND returns pool slot to Free!
    ASSERT_EQ(adapter.ReleaseExternalMemory(import_id, lease), gs::SimErrorCode::kOk);
    EXPECT_EQ(pool.FreeSlotCount(), 2u);
    EXPECT_EQ(adapter.GetDiagnostics().active_memory_imports, 0u);

    ::close(mem_fd);

    // 3. External semaphore FD import / signal / wait / release with explicit CUstream parameter
    int ev_fd = CudaExternalInteropAdapter::CreateEventfdSemaphore(0);
    ASSERT_GE(ev_fd, 0);
    ExternalSemaphoreFdHandle sem_h;
    sem_h.fd = ev_fd;
    sem_h.is_timeline = true;
    sem_h.initial_value = 0;
    uint64_t sem_id = 0;
    ASSERT_EQ(adapter.ImportExternalSemaphore(sem_h, &sem_id), gs::SimErrorCode::kOk);
    EXPECT_EQ(adapter.WaitExternalSemaphore(sem_id, 2, /*cuda_stream=*/nullptr),
              gs::SimErrorCode::kInputNotReady);
    ASSERT_EQ(adapter.SignalExternalSemaphore(sem_id, 2, /*cuda_stream=*/nullptr),
              gs::SimErrorCode::kOk);
    EXPECT_EQ(adapter.WaitExternalSemaphore(sem_id, 2, /*cuda_stream=*/nullptr),
              gs::SimErrorCode::kOk);
    ASSERT_EQ(adapter.ReleaseExternalSemaphore(sem_id), gs::SimErrorCode::kOk);
    ::close(ev_fd);

    // 4. End-to-end UDS SCM_RIGHTS FD passing -> CudaExternalInteropAdapter optimal-image import
    const std::string sock_path =
        "/tmp/gs_sim_vk_cuda_scm_" + std::to_string(::getpid()) + ".sock";
    gs::UnixDomainSocketServer uds_srv;
    ASSERT_EQ(uds_srv.Listen(sock_path), gs::SimErrorCode::kOk);

    gs::WriteSlotHandle wh2;
    ASSERT_EQ(pool.AcquireForWrite(&wh2), gs::SimErrorCode::kOk);
    ASSERT_EQ(pool.CommitWrite(wh2, kBufSize, false), gs::SimErrorCode::kOk);
    gs::BufferLease lease2;
    ASSERT_EQ(pool.GrantLease(wh2, "scm_cuda_rx", &lease2), gs::SimErrorCode::kOk);
    ASSERT_EQ(pool.FinishPublishing(wh2), gs::SimErrorCode::kOk);

    std::vector<uint8_t> rx_bytes(kBufSize, 0);
    bool rx_optimal = false;
    bool rx_ok = false;
    std::thread rx_thr([&]() {
        auto srv_conn = uds_srv.Accept(5000);
        if (!srv_conn) return;
        gs::WireFrame wf{};
        std::vector<int> fds;
        if (srv_conn->RecvFrameWithFds(&wf, &fds, 5000) != gs::SimErrorCode::kOk ||
            fds.size() != 1u) {
            for (int fd : fds) ::close(fd);
            return;
        }
        gs::WireExternalMemoryFdMsg msg{};
        if (!gs::DecodeExternalMemoryFdMsg(wf.payload, &msg)) {
            ::close(fds[0]);
            return;
        }
        ExternalMemoryFdHandle rx_h{};
        rx_h.fd = fds[0];
        rx_h.size_bytes = msg.size_bytes;
        rx_h.offset_bytes = msg.offset_bytes;
        rx_h.lease = msg.lease;
        rx_h.holder_id = "scm_cuda_rx";
        rx_h.dedicated_allocation = msg.dedicated_allocation;
        rx_h.is_optimal_image = msg.is_optimal_image;
        rx_h.mip_levels = 1;
        rx_h.width = msg.width;
        rx_h.height = msg.height;
        rx_h.stride_bytes = msg.stride_bytes;
        rx_h.pixel_format = msg.pixel_format;

        uint64_t rx_imp = 0;
        if (adapter.ImportExternalMemory(rx_h, &rx_imp) == gs::SimErrorCode::kOk) {
            ImportedMemoryInfo rinfo{};
            if (adapter.GetImportedMemoryInfo(rx_imp, &rinfo) == gs::SimErrorCode::kOk &&
                adapter.ReadbackMemory(rx_imp, rx_bytes.data(), rx_bytes.size()) ==
                    gs::SimErrorCode::kOk) {
                rx_optimal = rinfo.is_optimal_image;
                rx_ok = true;
            }
            (void)adapter.ReleaseExternalMemory(rx_imp, msg.lease);
        }
        ::close(fds[0]);
    });

    auto cli_conn = gs::ConnectUnixDomainSocket(sock_path);
    ASSERT_NE(cli_conn, nullptr);
    int tx_fd = CudaExternalInteropAdapter::CreateMemfdBacking(kBufSize, "gs_scm_tx_img");
    ASSERT_GE(tx_fd, 0);
    ASSERT_EQ(::pwrite(tx_fd, pattern.data(), pattern.size(), 0),
              static_cast<ssize_t>(pattern.size()));

    gs::WireExternalMemoryFdMsg tx_msg{};
    tx_msg.sensor_id = "front_cam";
    tx_msg.stream_id = 1;
    tx_msg.sample_id = 77;
    tx_msg.size_bytes = kBufSize;
    tx_msg.width = 32;
    tx_msg.height = 32;
    tx_msg.stride_bytes = 128;
    tx_msg.pixel_format = gs::PixelFormat::kRGBA32;
    tx_msg.dedicated_allocation = true;
    tx_msg.is_optimal_image = true;
    tx_msg.lease = lease2;

    gs::WireFrame tx_wf{};
    tx_wf.header.msg_type = gs::WireMessageType::kExternalMemoryFd;
    tx_wf.header.request_id = 1;
    tx_wf.header.run_id = lease2.run_batch;
    tx_wf.payload = gs::EncodeExternalMemoryFdMsg(tx_msg);
    ASSERT_EQ(cli_conn->SendFrameWithFds(tx_wf, {tx_fd}), gs::SimErrorCode::kOk);
    ::close(tx_fd);

    rx_thr.join();
    uds_srv.Close();
    EXPECT_TRUE(rx_ok);
    EXPECT_TRUE(rx_optimal);
    EXPECT_EQ(rx_bytes, pattern);
    EXPECT_EQ(pool.FreeSlotCount(), 2u);
}

// ===========================================================================
// Test 4: Pluggable IPhysicsBackend (GsNativePhysicsBackend) Tunneling TOI & Determinism
// ===========================================================================

TEST(EcosystemIntegrationsTest, PhysicsBackendAdapterTunnelingToiAndCrossRunDeterminism) {
    // Verify backend capability descriptors & factory
    auto native_caps = gs::DescribePhysicsBackend(gs::BackendKind::kGsNative);
    EXPECT_TRUE(native_caps.available_on_host);
    EXPECT_TRUE(native_caps.supports_ccd_toi);
    EXPECT_TRUE(native_caps.supports_deterministic_replay);
    EXPECT_TRUE(native_caps.enforces_single_owner_commit);
    EXPECT_TRUE(native_caps.supports_external_time_control);

    auto jolt_caps = gs::DescribePhysicsBackend(gs::BackendKind::kJoltAdapter);
    EXPECT_EQ(jolt_caps.kind, gs::BackendKind::kJoltAdapter);
    EXPECT_TRUE(jolt_caps.available_on_host);
    EXPECT_TRUE(jolt_caps.enforces_single_owner_commit);
    auto physx_caps = gs::DescribePhysicsBackend(gs::BackendKind::kPhysxAdapter);
    EXPECT_EQ(physx_caps.kind, gs::BackendKind::kPhysxAdapter);
    EXPECT_FALSE(physx_caps.available_on_host);

    gs::SimErrorCode err = gs::SimErrorCode::kOk;
    EXPECT_EQ(gs::CreatePhysicsBackend(gs::BackendKind::kPhysxAdapter, {}, nullptr, &err), nullptr);
    EXPECT_EQ(err, gs::SimErrorCode::kHardwareCapabilityMissing);

    auto jolt_backend = gs::CreatePhysicsBackend(gs::BackendKind::kJoltAdapter, {}, nullptr, &err);
    ASSERT_NE(jolt_backend, nullptr);
    ASSERT_EQ(err, gs::SimErrorCode::kOk);

    auto backend = gs::CreatePhysicsBackend(gs::BackendKind::kGsNative, {}, nullptr, &err);
    ASSERT_NE(backend, nullptr);
    ASSERT_EQ(err, gs::SimErrorCode::kOk);

    // High-speed tunneling scenario:
    // Thin static barrier wall at x = 10.0 m (half_x = 0.1 m -> front face at x = 9.9 m)
    // Dynamic vehicle OBB (half_x = 1.0 m) sweeping x = 0.0 m -> 20.0 m over [0.0, 0.5] s (v = 40 m/s)
    // Expected exact first contact TOI when front bumper (x + 1.0) hits wall face (9.9):
    // x_hit = 8.9 m -> t_toi = 8.9 / 40.0 = 0.2225 s!
    gs::CollisionProxy wall;
    wall.entity = {10, 1};
    wall.part_id = 1;
    wall.shape_type = gs::ShapeType::kObb;
    wall.half_extents = {0.1f, 5.0f, 2.0f};
    wall.collision_layer = gs::CollisionLayer::kStaticWorld;
    wall.collision_mask = gs::CollisionLayer::kAll;
    wall.SetStatic(true);

    gs::Transform3f wall_pose = gs::Transform3f::Identity();
    wall_pose.translation = {10.0f, 0.0f, 1.0f};

    gs::CollisionProxy car;
    car.entity = {20, 1};
    car.part_id = 1;
    car.shape_type = gs::ShapeType::kObb;
    car.half_extents = {1.0f, 0.9f, 0.75f};
    car.collision_layer = gs::CollisionLayer::kVehicleBody;
    car.collision_mask = gs::CollisionLayer::kAll;
    car.SetStatic(false);
    car.SetMass(1500.0f);

    ASSERT_EQ(backend->RegisterProxy(wall, wall_pose), gs::SimErrorCode::kOk);
    ASSERT_EQ(backend->RegisterProxy(car), gs::SimErrorCode::kOk);

    gs::MotionSegment car_seg;
    car_seg.entity = car.entity;
    car_seg.t_start = gs::RationalTime(0, 1);
    car_seg.t_end = gs::RationalTime(1, 2);  // 0.5 s
    car_seg.pose_start = gs::Transform3f::Identity();
    car_seg.pose_start.translation = {0.0f, 0.0f, 1.0f};
    car_seg.pose_end = gs::Transform3f::Identity();
    car_seg.pose_end.translation = {20.0f, 0.0f, 1.0f};
    car_seg.vel_start = {40.0f, 0.0f, 0.0f};
    car_seg.vel_end = {40.0f, 0.0f, 0.0f};

    std::vector<gs::MotionSegment> segs = {car_seg};
    gs::SolveResult res = backend->StepInterval(/*run_batch=*/1, segs, gs::RationalTime(1, 2));
    ASSERT_EQ(res.status, gs::SimErrorCode::kOk) << res.error;
    ASSERT_FALSE(res.events.empty()) << "Fast OBB must NOT tunnel through thin static barrier";
    EXPECT_NEAR(res.events[0].toi_s, 0.2225, 1e-3);

    // Single-owner commit: proposed_states returned with post-impact velocity reversal/clamping
    ASSERT_FALSE(res.proposed_states.empty());
    EXPECT_EQ(res.proposed_states[0].entity, car.entity);
    EXPECT_LT(res.proposed_states[0].pose.translation.x, 10.0f);

    // External time control enforcement: regressing commit_time on same run_batch rejected
    gs::SolveResult bad_time = backend->StepInterval(/*run_batch=*/1, segs, gs::RationalTime(1, 4));
    EXPECT_EQ(bad_time.status, gs::SimErrorCode::kTimeModeConflict);

    // Cross-run determinism & insertion-order invariance verification benchmark
    gs::DeterminismBenchmarkConfig bench_cfg;
    bench_cfg.num_runs = 4;
    bench_cfg.shuffle_proxy_insertion_order = true;
    bench_cfg.shuffle_segment_order = true;

    gs::DeterminismCheckReport det = backend->VerifyDeterminism(
        /*run_batch=*/1, {wall, car}, {wall_pose, gs::Transform3f::Identity()},
        segs, gs::RationalTime(1, 2), bench_cfg);
    ASSERT_EQ(det.status, gs::SimErrorCode::kOk) << det.diagnostic;
    EXPECT_TRUE(det.deterministic) << det.diagnostic;
    EXPECT_EQ(det.runs_compared, 4u);
    EXPECT_GT(det.event_count, 0u);
    EXPECT_DOUBLE_EQ(det.max_position_diff_m, 0.0);
    EXPECT_DOUBLE_EQ(det.max_velocity_diff_mps, 0.0);
    EXPECT_DOUBLE_EQ(det.max_toi_diff_s, 0.0);
    for (uint64_t d : det.run_digests) {
        EXPECT_EQ(d, det.reference_digest);
    }
}

// ===========================================================================
// Test 5: Version-Locked esmini-Compatible Scenario Adapter
// ===========================================================================

TEST(EcosystemIntegrationsTest, EsminiAdapterCutIn120msSingleWriterAndUnsupportedRejection) {
    // 1. Verify contract version & supported action/condition manifests
    EXPECT_FALSE(gs::EsminiCompatibleAdapter::GetContractVersion().empty());
    auto actions = gs::EsminiCompatibleAdapter::GetSupportedActionManifest();
    auto conditions = gs::EsminiCompatibleAdapter::GetSupportedConditionManifest();
    EXPECT_EQ(actions.size(), 5u);
    EXPECT_EQ(conditions.size(), 6u);

    auto has_feature = [](const std::vector<gs::EsminiFeatureEntry>& list, const std::string& name) {
        for (const auto& f : list) {
            if (f.name == name && f.supported) return true;
        }
        return false;
    };
    EXPECT_TRUE(has_feature(actions, "TeleportAction"));
    EXPECT_TRUE(has_feature(actions, "SpeedAction"));
    EXPECT_TRUE(has_feature(actions, "LaneChangeAction"));
    EXPECT_TRUE(has_feature(actions, "LaneOffsetAction"));
    EXPECT_TRUE(has_feature(actions, "FollowTrajectoryAction"));
    EXPECT_TRUE(has_feature(conditions, "SimulationTimeCondition"));
    EXPECT_TRUE(has_feature(conditions, "RelativeDistanceCondition"));
    EXPECT_TRUE(has_feature(conditions, "CollisionCondition"));

    // 2. Load examples/cut_in_scenario.xosc and step 0 -> 2.0 s
    std::string xosc_path = (fs::path(SourceDir()) / "examples" / "cut_in_scenario.xosc").string();
    ASSERT_TRUE(fs::exists(xosc_path)) << "Missing scenario file: " << xosc_path;

    gs::EsminiCompatibleAdapter adapter;
    ASSERT_EQ(adapter.Init(xosc_path), gs::SimErrorCode::kOk);
    ASSERT_TRUE(adapter.IsInitialized());
    ASSERT_EQ(adapter.GetNumberOfObjects(), 2u);

    int32_t ego_idx = adapter.FindObjectIndex("Ego");
    int32_t npc_idx = adapter.FindObjectIndex("NPC_CutIn");
    ASSERT_GE(ego_idx, 0);
    ASSERT_GE(npc_idx, 0);

    auto ego0 = adapter.GetObjectState(static_cast<size_t>(ego_idx));
    auto npc0 = adapter.GetObjectState(static_cast<size_t>(npc_idx));
    ASSERT_TRUE(ego0.has_value());
    ASSERT_TRUE(npc0.has_value());
    EXPECT_NEAR(ego0->x, 10.0, 1e-4);
    EXPECT_NEAR(ego0->y, -1.75, 1e-4);
    EXPECT_EQ(ego0->lane_id, -1);
    EXPECT_NEAR(npc0->x, 25.0, 1e-4);
    EXPECT_NEAR(npc0->y, -5.25, 1e-4);
    EXPECT_EQ(npc0->lane_id, -2);

    // Step 200 x 10 ms = 2.00 s (exact rational stepping hits 120 ms & 2000 ms cleanly)
    for (int step = 1; step <= 200; ++step) {
        ASSERT_EQ(adapter.Step(0.01), gs::SimErrorCode::kOk);
        if (step < 12) {
            auto npc = adapter.GetObjectState(static_cast<size_t>(npc_idx));
            ASSERT_TRUE(npc.has_value());
            EXPECT_NEAR(npc->y, -5.25, 1e-3);  // Strictly stays in lane -2 prior to 120 ms
        }
    }

    EXPECT_NEAR(adapter.GetSimulationTime(), 2.0, 1e-9);
    EXPECT_TRUE(adapter.IsQuitRequested());

    // NPC must have completed lane change into Ego lane -1 (y = -1.75 m)
    auto npc_end = adapter.GetObjectState(static_cast<size_t>(npc_idx));
    ASSERT_TRUE(npc_end.has_value());
    EXPECT_NEAR(npc_end->y, -1.75, 1e-2);
    EXPECT_EQ(npc_end->lane_id, -1);

    // Verify exact 120 ms CutInEvent and 2.0 s StopTrigger in event log
    bool found_cut_in_npc = false;
    bool found_stop = false;
    for (const auto& ev : adapter.GetEventLog()) {
        if (ev.event_name == "CutInEvent") {
            EXPECT_NEAR(ev.sim_time_s, 0.12, 1e-6);
            EXPECT_DOUBLE_EQ(ev.quantization_lag_ms, 0.0);
            EXPECT_TRUE(ev.accepted);
            if (ev.target_entity.IsValid()) {
                EXPECT_EQ(ev.target_entity_name, "NPC_CutIn");
                found_cut_in_npc = true;
            }
        } else if (ev.event_name == "Storyboard::StopTrigger") {
            found_stop = true;
            EXPECT_NEAR(ev.sim_time_s, 2.0, 1e-6);
        }
    }
    EXPECT_TRUE(found_cut_in_npc);
    EXPECT_TRUE(found_stop);

    // 3. Single pose writer ownership guarantee (no double integration when externally owned!)
    {
        gs::EsminiCompatibleAdapter owner_test;
        ASSERT_EQ(owner_test.Init(xosc_path), gs::SimErrorCode::kOk);
        int32_t e_idx = owner_test.FindObjectIndex("Ego");
        int32_t n_idx = owner_test.FindObjectIndex("NPC_CutIn");

        // Reporting external pose on adapter-owned object MUST fail with kRoleConflict
        EXPECT_EQ(owner_test.ReportExternalObjectPose(
                      static_cast<size_t>(n_idx), gs::Transform3f::Identity(), gs::Vec3f{}),
                  gs::SimErrorCode::kRoleConflict);

        // Transfer Ego ownership to external host
        ASSERT_EQ(owner_test.SetPoseWriterOwner("Ego", gs::PoseWriterOwner::kExternalHost),
                  gs::SimErrorCode::kOk);
        gs::Transform3f ext_pose = gs::Transform3f::Identity();
        ext_pose.translation = {42.0f, -1.75f, 0.0f};
        gs::Vec3f ext_vel{15.0f, 0.0f, 0.0f};
        ASSERT_EQ(owner_test.ReportExternalObjectPose(static_cast<size_t>(e_idx), ext_pose, ext_vel),
                  gs::SimErrorCode::kOk);

        ASSERT_EQ(owner_test.Step(0.01), gs::SimErrorCode::kOk);
        // Zero internal integrations for externally owned Ego; 1 internal integration for NPC
        EXPECT_EQ(owner_test.GetInternalIntegrationCount(static_cast<size_t>(e_idx)), 0u);
        EXPECT_EQ(owner_test.GetInternalIntegrationCount(static_cast<size_t>(n_idx)), 1u);

        auto ego_st = owner_test.GetObjectState(static_cast<size_t>(e_idx));
        ASSERT_TRUE(ego_st.has_value());
        EXPECT_NEAR(ego_st->x, 42.0, 1e-4);
        EXPECT_EQ(ego_st->pose_owner, gs::PoseWriterOwner::kExternalHost);
        EXPECT_EQ(ego_st->pose_owner_name, "ExternalHost");
    }

    // 4. Strict load-time rejection of unsupported .xosc action with exact (entity, action, reason)
    {
        const std::string bad_xosc = R"XML(<?xml version="1.0" encoding="UTF-8"?>
<OpenSCENARIO>
  <FileHeader revMajor="1" revMinor="2" date="2026-12-28T00:00:00" description="Unsupported action test" author="gs-sim"/>
  <ParameterDeclarations/>
  <CatalogLocations/>
  <RoadNetwork><LogicFile filepath="builtin/straight_road_v1"/></RoadNetwork>
  <Entities>
    <ScenarioObject name="Ego">
      <Vehicle name="ego_sedan" vehicleCategory="car">
        <BoundingBox><Center x="1.4" y="0" z="0.75"/><Dimensions width="1.9" length="4.5" height="1.5"/></BoundingBox>
        <Performance maxSpeed="50" maxAcceleration="5" maxDeceleration="10"/>
        <Axles><FrontAxle maxSteering="0.5" wheelDiameter="0.68" trackWidth="1.65" positionX="2.8" positionZ="0.34"/>
               <RearAxle maxSteering="0" wheelDiameter="0.68" trackWidth="1.65" positionX="0" positionZ="0.34"/></Axles>
      </Vehicle>
    </ScenarioObject>
  </Entities>
  <Storyboard>
    <Init><Actions/></Init>
    <Story name="BadStory">
      <Act name="BadAct">
        <ManeuverGroup maximumExecutionCount="1" name="BadMG">
          <Actors selectTriggeringEntities="false"><EntityRef entityRef="Ego"/></Actors>
          <Maneuver name="BadMan">
            <Event name="BadEvt" priority="overwrite">
              <Action name="UnsupportedActionNode">
                <PrivateAction>
                  <SynchronizeAction masterEntityRef="Ego"/>
                </PrivateAction>
              </Action>
              <StartTrigger>
                <ConditionGroup>
                  <Condition name="T0" delay="0" conditionEdge="rising">
                    <ByValueCondition><SimulationTimeCondition value="0.0" rule="greaterOrEqual"/></ByValueCondition>
                  </Condition>
                </ConditionGroup>
              </StartTrigger>
            </Event>
          </Maneuver>
        </ManeuverGroup>
      </Act>
    </Story>
  </Storyboard>
</OpenSCENARIO>)XML";

        gs::EsminiCompatibleAdapter bad_adapter;
        gs::SimErrorCode rc = bad_adapter.InitFromString(bad_xosc);
        EXPECT_NE(rc, gs::SimErrorCode::kOk);
        EXPECT_FALSE(bad_adapter.IsInitialized());
        ASSERT_FALSE(bad_adapter.GetDiagnostics().empty());
        const auto& diag = bad_adapter.GetDiagnostics().front();
        EXPECT_EQ(diag.entity, "Ego");
        EXPECT_EQ(diag.action_or_condition, "SynchronizeAction");
        EXPECT_NE(diag.reason.find("Unsupported"), std::string::npos);
    }
}

TEST(EcosystemIntegrationsTest, CudaOverflowBoundsAndRos2ChunkedUdpLargeImage) {
    // 1. CudaExternalInteropAdapter overflow-safe bounds checks
    {
        using namespace gs::cuda;
        gs::BufferLeasePoolManager pool(2, 4096, 8192, 1);
        gs::WriteSlotHandle wh;
        ASSERT_EQ(pool.AcquireForWrite(&wh), gs::SimErrorCode::kOk);
        ASSERT_EQ(pool.CommitWrite(wh, 4096, false), gs::SimErrorCode::kOk);
        gs::BufferLease lease;
        ASSERT_EQ(pool.GrantLease(wh, "cuda_ovf", &lease), gs::SimErrorCode::kOk);

        CudaExternalInteropAdapter adapter;
        CudaInteropConfig cfg;
        cfg.require_physical_cuda = false;
        cfg.allow_host_mmap_fallback = true;
        ASSERT_EQ(adapter.Initialize(cfg), gs::SimErrorCode::kOk);

        int mem_fd = CudaExternalInteropAdapter::CreateMemfdBacking(4096, "gs_cuda_ovf_test");
        ASSERT_GE(mem_fd, 0);

        // Overflowing offset_bytes + size_bytes on ImportExternalMemory must be rejected safely.
        ExternalMemoryFdHandle ovf_h;
        ovf_h.fd = mem_fd;
        ovf_h.offset_bytes = std::numeric_limits<size_t>::max() - 16;
        ovf_h.size_bytes = 64;
        ovf_h.lease = lease;
        ovf_h.holder_id = "cuda_ovf";
        uint64_t bad_import_id = 0;
        EXPECT_EQ(adapter.ImportExternalMemory(ovf_h, &bad_import_id),
                  gs::SimErrorCode::kInvalidArgument);

        // Valid import followed by overflowing ReadbackMemory / WriteMemory offsets.
        ExternalMemoryFdHandle valid_h;
        valid_h.fd = mem_fd;
        valid_h.offset_bytes = 0;
        valid_h.size_bytes = 4096;
        valid_h.lease = lease;
        valid_h.holder_id = "cuda_ovf";
        uint64_t import_id = 0;
        ASSERT_EQ(adapter.ImportExternalMemory(valid_h, &import_id), gs::SimErrorCode::kOk);

        uint8_t buf[32] = {};
        const size_t wrap_offset = std::numeric_limits<size_t>::max() - 8;
        EXPECT_EQ(adapter.ReadbackMemory(import_id, buf, sizeof(buf), wrap_offset),
                  gs::SimErrorCode::kInvalidArgument);
        EXPECT_EQ(adapter.WriteMemory(import_id, buf, sizeof(buf), wrap_offset),
                  gs::SimErrorCode::kInvalidArgument);
        EXPECT_EQ(adapter.ReadbackMemory(import_id, buf, 16, 4090),
                  gs::SimErrorCode::kInvalidArgument);
        EXPECT_EQ(adapter.WriteMemory(import_id, buf, 16, 4090),
                  gs::SimErrorCode::kInvalidArgument);

        ASSERT_EQ(adapter.ReleaseExternalMemory(import_id, lease), gs::SimErrorCode::kOk);
        ::close(mem_fd);
    }

    // 2. Ros2DdsBridge chunked UDP send/recv for >65 KB Image payload
    {
        using namespace gs::ros;
        Ros2DdsBridge tx_bridge;
        Ros2DdsBridge rx_bridge;
        const DdsTopicDescriptor img_topic{
            "/sensors/cam_hd/image",
            "sensor_msgs/msg/Image",
            DdsTopicChannel::kSensorData,
            DdsQosProfile::SensorDataDefault(4),
        };
        ASSERT_EQ(tx_bridge.RegisterTopic(img_topic), gs::SimErrorCode::kOk);
        ASSERT_EQ(rx_bridge.RegisterTopic(img_topic), gs::SimErrorCode::kOk);
        ASSERT_EQ(rx_bridge.Subscribe("/sensors/cam_hd/image", "rx_sub",
                                      DdsTopicChannel::kSensorData),
                  gs::SimErrorCode::kOk);

        ASSERT_EQ(rx_bridge.EnableUdpTransport(0), gs::SimErrorCode::kOk);
        ASSERT_GT(rx_bridge.BoundUdpPort(), 0u);
        ASSERT_EQ(tx_bridge.EnableUdpTransport(0, "127.0.0.1", rx_bridge.BoundUdpPort()),
                  gs::SimErrorCode::kOk);

        // 160 KB RGB image (> 65 KB single IPv4 UDP datagram limit -> triggers chunking!)
        RosImageMsg img;
        img.header.stamp = {12, 345678901u};
        img.header.frame_id = "cam_hd";
        img.width = 320;
        img.height = 170;
        img.encoding = "rgb8";
        img.step = 320 * 3;
        img.data.resize(static_cast<size_t>(img.step) * img.height);
        for (size_t i = 0; i < img.data.size(); ++i) {
            img.data[i] = static_cast<uint8_t>((i * 29u + 7u) & 0xFFu);
        }
        ASSERT_GT(img.data.size(), 150000u);

        ASSERT_EQ(tx_bridge.PublishImage("/sensors/cam_hd/image", img), gs::SimErrorCode::kOk);

        DdsMessageEnvelope rx_env;
        gs::SimErrorCode poll_rc = gs::SimErrorCode::kNotFound;
        for (int attempt = 0; attempt < 50 && poll_rc != gs::SimErrorCode::kOk; ++attempt) {
            poll_rc = rx_bridge.PollUdpOnce(&rx_env);
            if (poll_rc != gs::SimErrorCode::kOk) ::usleep(1000);
        }
        ASSERT_EQ(poll_rc, gs::SimErrorCode::kOk);

        RosImageMsg dec;
        ASSERT_EQ(DeserializeCdr(rx_env.cdr_payload.data(), rx_env.cdr_payload.size(), &dec),
                  gs::SimErrorCode::kOk);
        EXPECT_EQ(dec.header.frame_id, "cam_hd");
        EXPECT_EQ(dec.width, 320u);
        EXPECT_EQ(dec.height, 170u);
        EXPECT_EQ(dec.data, img.data);
    }
}
