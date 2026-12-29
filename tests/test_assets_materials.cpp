#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "engine/assets/config_loader.hpp"
#include "engine/assets/mesh_asset.hpp"
#include "engine/materials/material_database.hpp"
#include "engine/streaming/chunk_streamer.hpp"

using namespace gs;
namespace fs = std::filesystem;

namespace {

class ScopedTempDir {
public:
    explicit ScopedTempDir(const std::string& tag) {
        path_ = fs::temp_directory_path() / ("gs_sim_test_" + tag);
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

std::string ReadTextFile(const fs::path& p) {
    std::ifstream ifs(p);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

void WriteTextFile(const fs::path& p, const std::string& content) {
    fs::create_directories(p.parent_path());
    std::ofstream ofs(p);
    ofs << content;
}

fs::path FindExamplesDir() {
    fs::path candidates[] = {
        fs::path("docs/examples"),
        fs::path("../docs/examples"),
        fs::path("../../docs/examples"),
        fs::path("/home/antigravity/GraySnail/gs-sim/docs/examples"),
    };
    for (const auto& c : candidates) {
        if (fs::exists(c / "run.yaml")) return c;
    }
    return fs::path("/home/antigravity/GraySnail/gs-sim/docs/examples");
}

void CopyExamplesTo(const fs::path& dst) {
    fs::path src = FindExamplesDir();
    for (const char* name : {"run.yaml", "engine.yaml", "rig.yaml", "sensors.yaml"}) {
        WriteTextFile(dst / name, ReadTextFile(src / name));
    }
}

void ReplaceAll(std::string& s, const std::string& from, const std::string& to) {
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

// Build a minimal valid binary glTF 2.0 (.glb) single-triangle file for testing.
void WriteMinimalGlb(const fs::path& path, bool negative_scale = false) {
    // 3 vertices (VEC3 float) + 3 normals (VEC3 float) + 3 uint16 indices (padded to 4 bytes)
    std::vector<uint8_t> bin;
    auto append_f3 = [&](float x, float y, float z) {
        float v[3] = {x, y, z};
        const uint8_t* p = reinterpret_cast<const uint8_t*>(v);
        bin.insert(bin.end(), p, p + 12);
    };
    // Triangle in glTF Y-up space: (0,0,0), (1,0,0), (0,2,0)
    append_f3(0.0f, 0.0f, 0.0f);
    append_f3(1.0f, 0.0f, 0.0f);
    append_f3(0.0f, 2.0f, 0.0f);
    // Normals along +Z in glTF (which maps to -Y in ENU Z-up)
    append_f3(0.0f, 0.0f, 1.0f);
    append_f3(0.0f, 0.0f, 1.0f);
    append_f3(0.0f, 0.0f, 1.0f);
    uint16_t idx[3] = {0, 1, 2};
    const uint8_t* ip = reinterpret_cast<const uint8_t*>(idx);
    bin.insert(bin.end(), ip, ip + 6);
    while ((bin.size() % 4) != 0) bin.push_back(0);

    nlohmann::json j = {
        {"asset", {{"version", "2.0"}, {"extras", {{"unit", "meters"}}}}},
        {"buffers", {{{"byteLength", bin.size()}}}},
        {"bufferViews", {
            {{"buffer", 0}, {"byteOffset", 0}, {"byteLength", 36}},
            {{"buffer", 0}, {"byteOffset", 36}, {"byteLength", 36}},
            {{"buffer", 0}, {"byteOffset", 72}, {"byteLength", 6}},
        }},
        {"accessors", {
            {{"bufferView", 0}, {"componentType", 5126}, {"count", 3}, {"type", "VEC3"}},
            {{"bufferView", 1}, {"componentType", 5126}, {"count", 3}, {"type", "VEC3"}},
            {{"bufferView", 2}, {"componentType", 5123}, {"count", 3}, {"type", "SCALAR"}},
        }},
        {"meshes", {{
            {"primitives", {{
                {"attributes", {{"POSITION", 0}, {"NORMAL", 1}}},
                {"indices", 2},
                {"extras", {{"part_id", 7}, {"material_id", 2}, {"semantic_class_id", 5}}},
            }}},
        }}},
    };
    if (negative_scale) {
        j["nodes"] = nlohmann::json::array({{{"mesh", 0}, {"scale", {-1.0, 1.0, 1.0}}}});
    }

    std::string json_str = j.dump();
    while ((json_str.size() % 4) != 0) json_str.push_back(' ');

    uint32_t total_len = static_cast<uint32_t>(12 + 8 + json_str.size() + 8 + bin.size());
    std::ofstream ofs(path, std::ios::binary);
    auto write_u32 = [&](uint32_t v) { ofs.write(reinterpret_cast<const char*>(&v), 4); };
    ofs.write("glTF", 4);
    write_u32(2);
    write_u32(total_len);
    write_u32(static_cast<uint32_t>(json_str.size()));
    write_u32(0x4E4F534AU);  // JSON
    ofs.write(json_str.data(), static_cast<std::streamsize>(json_str.size()));
    write_u32(static_cast<uint32_t>(bin.size()));
    write_u32(0x004E4942U);  // BIN
    ofs.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
}

}  // namespace

// ===========================================================================
// 1. 4-File YAML Configuration Loader & Mandatory 6 Negative Cases + Map Tests
// ===========================================================================

TEST(ConfigLoaderTest, LoadsValidDocsExamplesRunYamlAndFreezesConfig) {
    fs::path run_yaml = FindExamplesDir() / "run.yaml";
    ConfigLoadResult res = LoadEffectiveConfig(run_yaml.string());
    ASSERT_TRUE(res.ok) << (res.diagnostics.empty() ? "" : res.diagnostics[0].message);
    EXPECT_TRUE(res.diagnostics.empty());
    EXPECT_TRUE(res.config.IsFrozen());
    EXPECT_FALSE(res.config.config_hash.empty());

    EXPECT_EQ(res.config.run.use_case, "sil");
    EXPECT_EQ(res.config.run.scene, "builtin/straight_road");
    EXPECT_EQ(res.config.run.map_package, "builtin/straight_road_v1");
    EXPECT_EQ(res.config.run.seed, 42u);
    EXPECT_EQ(res.config.run.time.mode, SteppingMode::kSynchronous);
    ASSERT_TRUE(res.config.run.time.step_period.has_value());
    EXPECT_EQ(*res.config.run.time.step_period, RationalTime(1, 30));
    EXPECT_EQ(res.config.run.time.completion, CompletionLevel::kCallbackCompleted);
    EXPECT_EQ(res.config.run.time.step_timeout_ms, 5000);

    EXPECT_EQ(res.config.engine.sensor_backend, "mock");
    EXPECT_EQ(res.config.engine.state_sampling_mode, StateSamplingMode::kInterpolate);
    EXPECT_TRUE(res.config.engine.collision_enabled);
    EXPECT_TRUE(res.config.engine.monitoring_enabled);

    EXPECT_EQ(res.config.rig.ego.id, "ego");
    EXPECT_EQ(res.config.rig.ego.model, "builtin/constant_velocity");
    EXPECT_DOUBLE_EQ(res.config.rig.ego.speed_mps, 10.0);
    EXPECT_DOUBLE_EQ(res.config.rig.ego.dynamics_hz, 100.0);
    EXPECT_TRUE(res.config.rig.ego.provides_analytic_segments);

    ASSERT_EQ(res.config.sensors.sensors.size(), 4u);
    const SensorConfig* front = res.config.FindSensor("front");
    ASSERT_NE(front, nullptr);
    EXPECT_EQ(front->type, SensorType::kCamera);
    EXPECT_DOUBLE_EQ(front->frequency_hz, 30.0);
    EXPECT_EQ(front->width, 1920);
    EXPECT_EQ(front->height, 1080);
    EXPECT_EQ(front->pixel_format, PixelFormat::kRGB24);

    const SensorConfig* rear = res.config.FindSensor("rear");
    ASSERT_NE(rear, nullptr);
    EXPECT_EQ(rear->pixel_format, PixelFormat::kNV12);
    EXPECT_EQ(rear->width, 1280);
    EXPECT_EQ(rear->height, 1080);

    const SensorConfig* lidar = res.config.FindSensor("lidar");
    ASSERT_NE(lidar, nullptr);
    EXPECT_EQ(lidar->type, SensorType::kLidar);
    EXPECT_DOUBLE_EQ(lidar->frequency_hz, 10.0);
    EXPECT_DOUBLE_EQ(lidar->rotation_hz, 10.0);
    EXPECT_EQ(lidar->output, "full_scan");

    EXPECT_TRUE(res.config.map_package.is_builtin);
    EXPECT_EQ(res.config.map_package.map_id, "builtin/straight_road_v1");
}

TEST(ConfigLoaderTest, RejectsNegativeCase1_TimeModeConflict) {
    ScopedTempDir tmp("neg1_time_conflict");
    CopyExamplesTo(tmp.Path());

    std::string run_txt = ReadTextFile(tmp.Path() / "run.yaml");
    ReplaceAll(run_txt, "step_period: {num: 1, den: 30}",
               "step_period: {num: 1, den: 30}\n    tick_period: auto");
    WriteTextFile(tmp.Path() / "run.yaml", run_txt);

    ConfigLoadResult res = LoadEffectiveConfig((tmp.Path() / "run.yaml").string());
    EXPECT_FALSE(res.ok);
    EXPECT_FALSE(res.config.IsFrozen());
    EXPECT_TRUE(res.HasError(SimErrorCode::kTimeModeConflict));
    ASSERT_FALSE(res.diagnostics.empty());
    EXPECT_FALSE(res.diagnostics[0].file.empty());
    EXPECT_FALSE(res.diagnostics[0].field_path.empty());
    EXPECT_FALSE(res.diagnostics[0].dependencies.empty());
}

TEST(ConfigLoaderTest, RejectsNegativeCase2_InvalidFrequencyZeroAndMissing) {
    // Subcase A: frequency_hz = 0
    {
        ScopedTempDir tmp("neg2_freq_zero");
        CopyExamplesTo(tmp.Path());
        std::string sens_txt = ReadTextFile(tmp.Path() / "sensors.yaml");
        ReplaceAll(sens_txt, "frequency_hz: 30", "frequency_hz: 0");
        WriteTextFile(tmp.Path() / "sensors.yaml", sens_txt);

        ConfigLoadResult res = LoadEffectiveConfig((tmp.Path() / "run.yaml").string());
        EXPECT_FALSE(res.ok);
        EXPECT_TRUE(res.HasError(SimErrorCode::kInvalidFrequency));
    }
    // Subcase B: frequency_hz deleted
    {
        ScopedTempDir tmp("neg2_freq_missing");
        CopyExamplesTo(tmp.Path());
        std::string sens_txt = ReadTextFile(tmp.Path() / "sensors.yaml");
        ReplaceAll(sens_txt, "    frequency_hz: 30\n", "");
        WriteTextFile(tmp.Path() / "sensors.yaml", sens_txt);

        ConfigLoadResult res = LoadEffectiveConfig((tmp.Path() / "run.yaml").string());
        EXPECT_FALSE(res.ok);
        EXPECT_TRUE(res.HasError(SimErrorCode::kInvalidFrequency));
    }
    // Subcase C: Single-source-of-truth violation (frequency_hz placed in engine.yaml)
    {
        ScopedTempDir tmp("neg2_ssot");
        CopyExamplesTo(tmp.Path());
        std::string eng_txt = ReadTextFile(tmp.Path() / "engine.yaml");
        eng_txt += "  scheduler_override:\n    frequency_hz: 30\n";
        WriteTextFile(tmp.Path() / "engine.yaml", eng_txt);

        ConfigLoadResult res = LoadEffectiveConfig((tmp.Path() / "run.yaml").string());
        EXPECT_FALSE(res.ok);
        EXPECT_TRUE(res.HasError(SimErrorCode::kInvalidFrequency));
    }
}

TEST(ConfigLoaderTest, RejectsNegativeCase3_InvalidPixelLayout) {
    // Subcase A: odd width for NV12 (1279 x 1080)
    {
        ScopedTempDir tmp("neg3_odd_nv12");
        CopyExamplesTo(tmp.Path());
        std::string sens_txt = ReadTextFile(tmp.Path() / "sensors.yaml");
        ReplaceAll(sens_txt, "width: 1280", "width: 1279");
        WriteTextFile(tmp.Path() / "sensors.yaml", sens_txt);

        ConfigLoadResult res = LoadEffectiveConfig((tmp.Path() / "run.yaml").string());
        EXPECT_FALSE(res.ok);
        EXPECT_TRUE(res.HasError(SimErrorCode::kInvalidPixelLayout));
    }
    // Subcase B: unsupported pixel format
    {
        ScopedTempDir tmp("neg3_bad_fmt");
        CopyExamplesTo(tmp.Path());
        std::string sens_txt = ReadTextFile(tmp.Path() / "sensors.yaml");
        ReplaceAll(sens_txt, "pixel_format: RGB24", "pixel_format: BGR16");
        WriteTextFile(tmp.Path() / "sensors.yaml", sens_txt);

        ConfigLoadResult res = LoadEffectiveConfig((tmp.Path() / "run.yaml").string());
        EXPECT_FALSE(res.ok);
        EXPECT_TRUE(res.HasError(SimErrorCode::kInvalidPixelLayout));
    }
}

TEST(ConfigLoaderTest, RejectsNegativeCase4_CausalDependencyDiscreteEndpointInterpolate) {
    ScopedTempDir tmp("neg4_causal");
    CopyExamplesTo(tmp.Path());

    // Replace ego model with discrete-endpoint-only model at 100 Hz while keeping
    // step_period = 1/30 s (33.333 ms) and default_mode: interpolate -> lacks 40 ms state!
    std::string rig_txt = ReadTextFile(tmp.Path() / "rig.yaml");
    ReplaceAll(rig_txt, "builtin/constant_velocity", "builtin/discrete_endpoint");
    WriteTextFile(tmp.Path() / "rig.yaml", rig_txt);

    ConfigLoadResult res = LoadEffectiveConfig((tmp.Path() / "run.yaml").string());
    EXPECT_FALSE(res.ok);
    EXPECT_TRUE(res.HasError(SimErrorCode::kCausalDependency));
    ASSERT_FALSE(res.diagnostics.empty());
    EXPECT_NE(res.diagnostics[0].message.find("40"), std::string::npos);
    EXPECT_GE(res.diagnostics[0].dependencies.size(), 4u);
}

TEST(ConfigLoaderTest, RejectsNegativeCase5_ConfigReferenceMissing) {
    ScopedTempDir tmp("neg5_missing_ref");
    CopyExamplesTo(tmp.Path());

    std::string run_txt = ReadTextFile(tmp.Path() / "run.yaml");
    ReplaceAll(run_txt, "rig_config: rig.yaml", "rig_config: missing_rig.yaml");
    WriteTextFile(tmp.Path() / "run.yaml", run_txt);

    ConfigLoadResult res = LoadEffectiveConfig((tmp.Path() / "run.yaml").string());
    EXPECT_FALSE(res.ok);
    EXPECT_TRUE(res.HasError(SimErrorCode::kConfigReferenceMissing));
}

TEST(ConfigLoaderTest, RejectsNegativeCase6_UnsupportedSchemaVersion) {
    ScopedTempDir tmp("neg6_schema");
    CopyExamplesTo(tmp.Path());

    std::string eng_txt = ReadTextFile(tmp.Path() / "engine.yaml");
    ReplaceAll(eng_txt, "schema_version: 1", "schema_version: 99");
    WriteTextFile(tmp.Path() / "engine.yaml", eng_txt);

    ConfigLoadResult res = LoadEffectiveConfig((tmp.Path() / "run.yaml").string());
    EXPECT_FALSE(res.ok);
    EXPECT_TRUE(res.HasError(SimErrorCode::kUnsupportedSchemaVersion));
}

TEST(ConfigLoaderTest, ValidatesStandaloneMapPackageChecksumsVersionAndPathTraversal) {
    ScopedTempDir tmp("map_pkg");
    fs::path map_dir = tmp.Path() / "maps" / "TownTest";
    fs::create_directories(map_dir / "runtime" / "tiles");

    // Create a valid tile file and compute its exact SHA-256
    std::string tile_data = "GS_TILE_PAYLOAD_V1";
    fs::path tile_path = map_dir / "runtime" / "tiles" / "tile_0_0.bin";
    WriteTextFile(tile_path, tile_data);
    std::string sha = ComputeBytesSha256Hex(
        reinterpret_cast<const uint8_t*>(tile_data.data()), tile_data.size());

    nlohmann::json map_json = {
        {"schema_version", 1},
        {"map_id", "TownTest"},
        {"map_version", "2.1.0"},
        {"delivery_type", "runtime_slim"},
        {"acceptance_status", "runtime_verified"},
        {"tile_size_m", 256.0},
        {"files", {{
            {"id", "tile0"},
            {"path", "runtime/tiles/tile_0_0.bin"},
            {"sha256", sha},
            {"role", "tile"},
            {"required", true},
        }}},
        {"chunks", {{
            {"tile_x", 0},
            {"tile_y", 0},
            {"chunk_id", "tile_0_0"},
            {"visual_path", "runtime/tiles/tile_0_0.bin"},
            {"sha256", sha},
            {"required", true},
        }}},
    };
    WriteTextFile(map_dir / "map.json", map_json.dump(2));

    // 1) Valid load succeeds
    MapLoadResult ok_res = LoadMapPackage("maps/TownTest/map.json", tmp.Path().string(), "2.1.0");
    ASSERT_TRUE(ok_res.ok) << ok_res.message;
    EXPECT_EQ(ok_res.manifest.map_version, "2.1.0");
    EXPECT_EQ(ok_res.manifest.chunks.size(), 1u);

    // 2) Version mismatch rejected with MAP_VERSION_MISMATCH
    MapLoadResult ver_bad = LoadMapPackage("maps/TownTest/map.json", tmp.Path().string(), "3.0.0");
    EXPECT_FALSE(ver_bad.ok);
    EXPECT_EQ(ver_bad.error_code, SimErrorCode::kMapVersionMismatch);

    // 3) Corrupted SHA-256 rejected with MAP_ASSET_MISSING
    nlohmann::json bad_sha_json = map_json;
    bad_sha_json["files"][0]["sha256"] = "0000000000000000000000000000000000000000000000000000000000000000";
    WriteTextFile(map_dir / "map.json", bad_sha_json.dump(2));
    MapLoadResult sha_bad = LoadMapPackage("maps/TownTest/map.json", tmp.Path().string());
    EXPECT_FALSE(sha_bad.ok);
    EXPECT_EQ(sha_bad.error_code, SimErrorCode::kMapAssetMissing);

    // 4) Path traversal rejected with MAP_ASSET_MISSING
    WriteTextFile(tmp.Path() / "outside.bin", "SECRET");
    nlohmann::json traversal_json = map_json;
    traversal_json["files"][0]["path"] = "../../outside.bin";
    traversal_json["files"][0]["sha256"] = "";
    WriteTextFile(map_dir / "map.json", traversal_json.dump(2));
    MapLoadResult trav_bad = LoadMapPackage("maps/TownTest/map.json", tmp.Path().string());
    EXPECT_FALSE(trav_bad.ok);
    EXPECT_EQ(trav_bad.error_code, SimErrorCode::kMapAssetMissing);
}

TEST(ConfigLoaderTest, RejectsUnknownYamlKeysAndNonMapEngineSections) {
    // 1) Unknown key in run.yaml
    {
        ScopedTempDir tmp("unknown_run_key");
        CopyExamplesTo(tmp.Path());
        std::string run_txt = ReadTextFile(tmp.Path() / "run.yaml");
        run_txt += "  unknown_run_key: 123\n";
        WriteTextFile(tmp.Path() / "run.yaml", run_txt);

        ConfigLoadResult res = LoadEffectiveConfig((tmp.Path() / "run.yaml").string());
        EXPECT_FALSE(res.ok);
        EXPECT_TRUE(res.HasError(SimErrorCode::kInvalidArgument));
    }

    // 2) Unknown key in engine.yaml
    {
        ScopedTempDir tmp("unknown_eng_key");
        CopyExamplesTo(tmp.Path());
        std::string eng_txt = ReadTextFile(tmp.Path() / "engine.yaml");
        eng_txt += "  unknown_engine_flag: true\n";
        WriteTextFile(tmp.Path() / "engine.yaml", eng_txt);

        ConfigLoadResult res = LoadEffectiveConfig((tmp.Path() / "run.yaml").string());
        EXPECT_FALSE(res.ok);
        EXPECT_TRUE(res.HasError(SimErrorCode::kInvalidArgument));
    }

    // 3) Unknown key in sensors.yaml
    {
        ScopedTempDir tmp("unknown_sens_key");
        CopyExamplesTo(tmp.Path());
        std::string sens_txt = ReadTextFile(tmp.Path() / "sensors.yaml");
        ReplaceAll(sens_txt, "    fields: all\n", "    fields: all\n    unknown_sensor_opt: 7\n");
        WriteTextFile(tmp.Path() / "sensors.yaml", sens_txt);

        ConfigLoadResult res = LoadEffectiveConfig((tmp.Path() / "run.yaml").string());
        EXPECT_FALSE(res.ok);
        EXPECT_TRUE(res.HasError(SimErrorCode::kInvalidArgument));
    }

    // 4) Non-map scalar/sequence for engine.{hil,physics,streaming,scheduler,monitoring,simulation}
    //    and engine.simulation.state_sampling
    const std::vector<std::pair<std::string, std::string>> bad_engine_yamls = {
        {"engine.hil",
         "schema_version: 1\nengine:\n  hil: [1, 2, 3]\n  sensor_backend: mock\n"},
        {"engine.physics",
         "schema_version: 1\nengine:\n  physics: jolt\n  sensor_backend: mock\n"},
        {"engine.streaming",
         "schema_version: 1\nengine:\n  streaming: true\n  sensor_backend: mock\n"},
        {"engine.scheduler",
         "schema_version: 1\nengine:\n  scheduler: rational\n  sensor_backend: mock\n"},
        {"engine.monitoring",
         "schema_version: 1\nengine:\n  monitoring: [enabled]\n  sensor_backend: mock\n"},
        {"engine.simulation",
         "schema_version: 1\nengine:\n  simulation: 42\n  sensor_backend: mock\n"},
        {"engine.simulation.state_sampling",
         "schema_version: 1\nengine:\n  simulation:\n    state_sampling: interpolate\n"
         "  sensor_backend: mock\n"},
    };
    for (size_t i = 0; i < bad_engine_yamls.size(); ++i) {
        ScopedTempDir tmp("non_map_eng_" + std::to_string(i));
        CopyExamplesTo(tmp.Path());
        WriteTextFile(tmp.Path() / "engine.yaml", bad_engine_yamls[i].second);

        ConfigLoadResult res = LoadEffectiveConfig((tmp.Path() / "run.yaml").string());
        EXPECT_FALSE(res.ok) << "Expected rejection for non-map " << bad_engine_yamls[i].first;
        EXPECT_TRUE(res.HasError(SimErrorCode::kInvalidArgument))
            << "Expected kInvalidArgument for non-map " << bad_engine_yamls[i].first;
        bool matched_path = false;
        for (const auto& d : res.diagnostics) {
            if (d.field_path == bad_engine_yamls[i].first) {
                matched_path = true;
                break;
            }
        }
        EXPECT_TRUE(matched_path) << "Missing diagnostic field_path " << bad_engine_yamls[i].first;
    }
}

TEST(ConfigLoaderTest, ParsesFullStateSamplingHierarchy) {
    ScopedTempDir tmp("full_state_sampling");
    CopyExamplesTo(tmp.Path());

    WriteTextFile(tmp.Path() / "engine.yaml",
                  "schema_version: 1\n"
                  "engine:\n"
                  "  scheduler:\n"
                  "    time_representation: rational\n"
                  "    logical_tick: auto\n"
                  "  simulation:\n"
                  "    collision: true\n"
                  "    state_sampling:\n"
                  "      default_mode: extrapolate\n"
                  "      interpolation:\n"
                  "        position: linear\n"
                  "        orientation: slerp\n"
                  "      extrapolation:\n"
                  "        model: constant_acceleration\n"
                  "        max_horizon_ms: 12.5\n"
                  "      groups:\n"
                  "        ego:\n"
                  "          mode: interpolate\n"
                  "          max_horizon_ms: 6.0\n"
                  "          max_horizon_ms_by_role:\n"
                  "            camera: 4.5\n"
                  "            lidar: 8.0\n"
                  "        npc:\n"
                  "          mode: latest\n"
                  "      on_unavailable: hold_last\n"
                  "  sensor_backend: mock\n"
                  "  monitoring:\n"
                  "    enabled: true\n");

    ConfigLoadResult res = LoadEffectiveConfig((tmp.Path() / "run.yaml").string());
    ASSERT_TRUE(res.ok) << (res.diagnostics.empty() ? "" : res.diagnostics[0].message);
    EXPECT_EQ(res.config.engine.state_sampling_mode, StateSamplingMode::kExtrapolate);
    EXPECT_EQ(res.config.engine.on_unavailable, OnUnavailablePolicy::kHoldLast);

    const auto& ss = res.config.engine.state_sampling;
    EXPECT_EQ(ss.default_mode, StateSamplingMode::kExtrapolate);
    EXPECT_EQ(ss.interpolation_position, "linear");
    EXPECT_EQ(ss.interpolation_orientation, "slerp");
    EXPECT_EQ(ss.extrapolation_model, "constant_acceleration");
    EXPECT_DOUBLE_EQ(ss.extrapolation_max_horizon_ms, 12.5);
    EXPECT_EQ(ss.on_unavailable, OnUnavailablePolicy::kHoldLast);

    ASSERT_EQ(ss.groups.count("ego"), 1u);
    const auto& ego_grp = ss.groups.at("ego");
    EXPECT_TRUE(ego_grp.has_mode);
    EXPECT_EQ(ego_grp.mode, StateSamplingMode::kInterpolate);
    EXPECT_TRUE(ego_grp.has_max_horizon_ms);
    EXPECT_DOUBLE_EQ(ego_grp.max_horizon_ms, 6.0);
    ASSERT_EQ(ego_grp.max_horizon_ms_by_role.count("camera"), 1u);
    ASSERT_EQ(ego_grp.max_horizon_ms_by_role.count("lidar"), 1u);
    EXPECT_DOUBLE_EQ(ego_grp.max_horizon_ms_by_role.at("camera"), 4.5);
    EXPECT_DOUBLE_EQ(ego_grp.max_horizon_ms_by_role.at("lidar"), 8.0);

    ASSERT_EQ(ss.groups.count("npc"), 1u);
    EXPECT_TRUE(ss.groups.at("npc").has_mode);
    EXPECT_EQ(ss.groups.at("npc").mode, StateSamplingMode::kLatest);
}

TEST(ConfigLoaderTest, RecomputeConfigHashSensitivityAndPathInvariance) {
    // 1) Sensitivity to runtime overrides including nested camera fields
    fs::path run_yaml = FindExamplesDir() / "run.yaml";
    ConfigLoadResult base_res = LoadEffectiveConfig(run_yaml.string());
    ASSERT_TRUE(base_res.ok);
    const std::string h0 = base_res.config.config_hash;
    ASSERT_FALSE(h0.empty());

    EffectiveConfig cfg = base_res.config;
    EXPECT_EQ(RecomputeConfigHash(cfg), h0);

    // Mutate nested camera field -> hash must change
    size_t cam_idx = cfg.sensors.id_to_index.at("front");
    cfg.sensors.sensors[cam_idx].camera.enable_rolling_shutter = true;
    const std::string h_cam_nested = RecomputeConfigHash(cfg);
    EXPECT_NE(h_cam_nested, h0);

    // Mutate flat camera field -> hash must change
    cfg.sensors.sensors[cam_idx].exposure_ev = 1.25;
    const std::string h_cam_flat = RecomputeConfigHash(cfg);
    EXPECT_NE(h_cam_flat, h_cam_nested);

    // Mutate state_sampling field -> hash must change
    cfg.engine.state_sampling.extrapolation_max_horizon_ms = 16.0;
    const std::string h_ss = RecomputeConfigHash(cfg);
    EXPECT_NE(h_ss, h_cam_flat);

    // 2) Path/CWD invariance when run.yaml references a file-based scene
    ScopedTempDir tmp("hash_cwd_invariance");
    fs::path cfg_dir = tmp.Path() / "cfg";
    CopyExamplesTo(cfg_dir);
    WriteTextFile(cfg_dir / "custom_scene.xosc", "<OpenSCENARIO/>\n");
    std::string run_txt = ReadTextFile(cfg_dir / "run.yaml");
    ReplaceAll(run_txt, "scene: builtin/straight_road", "scene: custom_scene.xosc");
    WriteTextFile(cfg_dir / "run.yaml", run_txt);

    struct ScopedCwd {
        fs::path prev;
        explicit ScopedCwd(const fs::path& next) : prev(fs::current_path()) {
            fs::current_path(next);
        }
        ~ScopedCwd() {
            std::error_code ec;
            fs::current_path(prev, ec);
        }
    };

    std::string hash_from_parent_rel;
    std::string hash_from_tmp_abs;
    {
        ScopedCwd guard(tmp.Path());
        ConfigLoadResult r1 = LoadEffectiveConfig("cfg/run.yaml");
        ASSERT_TRUE(r1.ok) << (r1.diagnostics.empty() ? "" : r1.diagnostics[0].message);
        hash_from_parent_rel = r1.config.config_hash;
    }
    {
        ScopedCwd guard(fs::temp_directory_path());
        ConfigLoadResult r2 = LoadEffectiveConfig((cfg_dir / "run.yaml").string());
        ASSERT_TRUE(r2.ok) << (r2.diagnostics.empty() ? "" : r2.diagnostics[0].message);
        hash_from_tmp_abs = r2.config.config_hash;
    }
    EXPECT_EQ(hash_from_parent_rel, hash_from_tmp_abs);
}

TEST(ConfigLoaderTest, MultiStepCausalDependencyRejects15HzAtStep2AndAllowsAlignedSensors) {
    // Subcase A: 15 Hz sensor fires at t = 66.67 ms (step 2), strictly inside (60 ms, 66.67 ms],
    // while step 1 (33.33 ms) has no unaligned sensor fire. Must fail with CAUSAL_DEPENDENCY!
    {
        ScopedTempDir tmp("causal_multistep_15hz");
        CopyExamplesTo(tmp.Path());

        std::string rig_txt = ReadTextFile(tmp.Path() / "rig.yaml");
        ReplaceAll(rig_txt, "builtin/constant_velocity", "builtin/kinematic_bicycle");
        WriteTextFile(tmp.Path() / "rig.yaml", rig_txt);

        WriteTextFile(tmp.Path() / "sensors.yaml",
                      "schema_version: 1\n"
                      "sensors:\n"
                      "  chassis:\n"
                      "    type: chassis\n"
                      "    frequency_hz: 100\n"
                      "    phase_s: 0\n"
                      "    measurement: ideal\n"
                      "    fields: all\n"
                      "  cam15:\n"
                      "    type: camera\n"
                      "    calibration: builtin/front_pinhole\n"
                      "    frequency_hz: 15\n"
                      "    phase_s: 0\n"
                      "    measurement: realistic\n"
                      "    projection: pinhole\n"
                      "    width: 1280\n"
                      "    height: 720\n"
                      "    pixel_format: RGB24\n");

        ConfigLoadResult res = LoadEffectiveConfig((tmp.Path() / "run.yaml").string());
        EXPECT_FALSE(res.ok);
        EXPECT_TRUE(res.HasError(SimErrorCode::kCausalDependency));
        ASSERT_FALSE(res.diagnostics.empty());
        EXPECT_NE(res.diagnostics[0].message.find("step 2"), std::string::npos);
        EXPECT_NE(res.diagnostics[0].message.find("70"), std::string::npos);
    }

    // Subcase B: Aligned sensors (100 Hz chassis, 20 Hz camera, 10 Hz lidar) never fire in
    // (last_ego_tick(m), m * p_step] across the hyperperiod -> MUST pass!
    {
        ScopedTempDir tmp("causal_multistep_aligned");
        CopyExamplesTo(tmp.Path());

        std::string rig_txt = ReadTextFile(tmp.Path() / "rig.yaml");
        ReplaceAll(rig_txt, "builtin/constant_velocity", "builtin/kinematic_bicycle");
        WriteTextFile(tmp.Path() / "rig.yaml", rig_txt);

        WriteTextFile(tmp.Path() / "sensors.yaml",
                      "schema_version: 1\n"
                      "sensors:\n"
                      "  chassis:\n"
                      "    type: chassis\n"
                      "    frequency_hz: 100\n"
                      "    phase_s: 0\n"
                      "    measurement: ideal\n"
                      "    fields: all\n"
                      "  cam20:\n"
                      "    type: camera\n"
                      "    calibration: builtin/front_pinhole\n"
                      "    frequency_hz: 20\n"
                      "    phase_s: 0\n"
                      "    measurement: realistic\n"
                      "    projection: pinhole\n"
                      "    width: 1280\n"
                      "    height: 720\n"
                      "    pixel_format: RGB24\n"
                      "  lidar:\n"
                      "    type: lidar\n"
                      "    calibration: builtin/roof_lidar\n"
                      "    frequency_hz: 10\n"
                      "    phase_s: 0\n"
                      "    measurement: ideal\n"
                      "    rotation_hz: 10\n"
                      "    horizontal_fov_deg: 360\n"
                      "    output: full_scan\n");

        ConfigLoadResult res = LoadEffectiveConfig((tmp.Path() / "run.yaml").string());
        EXPECT_TRUE(res.ok) << (res.diagnostics.empty() ? "" : res.diagnostics[0].message);
    }
}

TEST(ConfigLoaderTest, RealTimeStrictRequiresPositiveHilDeadlines) {
    // Subcase A: real_time + strict: true without HIL deadlines -> kTimeModeConflict
    {
        ScopedTempDir tmp("rt_strict_missing_hil");
        CopyExamplesTo(tmp.Path());

        WriteTextFile(tmp.Path() / "run.yaml",
                      "schema_version: 1\n"
                      "run:\n"
                      "  engine_config: engine.yaml\n"
                      "  rig_config: rig.yaml\n"
                      "  use_case: hil\n"
                      "  scene: builtin/straight_road\n"
                      "  map_package: builtin/straight_road_v1\n"
                      "  time:\n"
                      "    mode: real_time\n"
                      "    tick_period: {num: 1, den: 100}\n"
                      "    strict: true\n"
                      "  seed: 42\n");
        std::string eng_txt = ReadTextFile(tmp.Path() / "engine.yaml");
        ReplaceAll(eng_txt, "sensor_backend: mock", "sensor_backend: cpu");
        WriteTextFile(tmp.Path() / "engine.yaml", eng_txt);

        ConfigLoadResult res = LoadEffectiveConfig((tmp.Path() / "run.yaml").string());
        EXPECT_FALSE(res.ok);
        EXPECT_TRUE(res.HasError(SimErrorCode::kTimeModeConflict));
    }

    // Subcase B: Providing all 4 positive HIL deadlines succeeds
    {
        ScopedTempDir tmp("rt_strict_valid_hil");
        CopyExamplesTo(tmp.Path());

        WriteTextFile(tmp.Path() / "run.yaml",
                      "schema_version: 1\n"
                      "run:\n"
                      "  engine_config: engine.yaml\n"
                      "  rig_config: rig.yaml\n"
                      "  use_case: hil\n"
                      "  scene: builtin/straight_road\n"
                      "  map_package: builtin/straight_road_v1\n"
                      "  time:\n"
                      "    mode: real_time\n"
                      "    tick_period: {num: 1, den: 100}\n"
                      "    strict: true\n"
                      "  seed: 42\n");
        std::string eng_txt = ReadTextFile(tmp.Path() / "engine.yaml");
        ReplaceAll(eng_txt, "sensor_backend: mock", "sensor_backend: cpu");
        eng_txt += "  hil:\n"
                   "    compute_deadline_ms: 4.0\n"
                   "    delivery_deadline_ms: 2.0\n"
                   "    ack_deadline_ms: 1.0\n"
                   "    control_deadline_ms: 5.0\n";
        WriteTextFile(tmp.Path() / "engine.yaml", eng_txt);

        ConfigLoadResult res = LoadEffectiveConfig((tmp.Path() / "run.yaml").string());
        ASSERT_TRUE(res.ok) << (res.diagnostics.empty() ? "" : res.diagnostics[0].message);
        EXPECT_TRUE(res.config.run.time.strict);
        EXPECT_DOUBLE_EQ(res.config.engine.hil_compute_deadline_ms, 4.0);
        EXPECT_DOUBLE_EQ(res.config.engine.hil_delivery_deadline_ms, 2.0);
        EXPECT_DOUBLE_EQ(res.config.engine.hil_ack_deadline_ms, 1.0);
        EXPECT_DOUBLE_EQ(res.config.engine.hil_control_deadline_ms, 5.0);
    }
}

// ===========================================================================
// 2. Unified Physical Material Database Tests
// ===========================================================================

TEST(MaterialDatabaseTest, EnergyConservationAndStrictCalibrationGate) {
    MaterialDatabase db;

    // Built-in materials cover all 5 categories and evaluate cleanly
    EXPECT_GE(db.TotalRecords(), 8u);
    auto asphalt = db.FindByName("asphalt");
    ASSERT_TRUE(asphalt.has_value());
    EXPECT_EQ(asphalt->material_id, BuiltinMaterialId::kAsphalt);

    // Reject passive energy conservation violation (R + T + A > 1.0 + 1e-4)
    PhysicalMaterialRecord bad_energy;
    bad_energy.header = {100, 1, "bad_energy", MaterialCategory::kRoad, "test", "MIT", false};
    bad_energy.has_optical = false;
    bad_energy.has_radar = false;
    bad_energy.has_acoustic = false;
    bad_energy.has_contact = false;
    bad_energy.has_lidar = true;
    bad_energy.lidar.reflectance_vs_wavelength_nm =
        ParameterCurve::Constant(MaterialDomain::kLidar, "nm", 850.0f, 1600.0f, 0.70f);
    bad_energy.lidar.transmittance_vs_wavelength_nm =
        ParameterCurve::Constant(MaterialDomain::kLidar, "nm", 850.0f, 1600.0f, 0.20f);
    bad_energy.lidar.absorptance_vs_wavelength_nm =
        ParameterCurve::Constant(MaterialDomain::kLidar, "nm", 850.0f, 1600.0f, 0.25f);  // Sum = 1.15 > 1
    std::string err;
    EXPECT_FALSE(db.RegisterMaterial(bad_energy, &err));
    EXPECT_NE(err.find("conservation"), std::string::npos);

    // Reject negative energy component
    bad_energy.lidar.absorptance_vs_wavelength_nm =
        ParameterCurve::Constant(MaterialDomain::kLidar, "nm", 850.0f, 1600.0f, -0.05f);
    err.clear();
    EXPECT_FALSE(db.RegisterMaterial(bad_energy, &err));
    EXPECT_NE(err.find("negative"), std::string::npos);

    // Strict calibration gate rejects approximate material when strict_calibration == true
    PhysicalMaterialRecord approx_mat;
    approx_mat.header = {101, 1, "approx_plastic", MaterialCategory::kAutomotive,
                         "estimated", "MIT", true};
    approx_mat.has_optical = true;
    approx_mat.has_lidar = true;
    approx_mat.has_radar = false;
    approx_mat.has_acoustic = false;
    approx_mat.has_contact = false;
    approx_mat.lidar.reflectance_vs_wavelength_nm =
        ParameterCurve::Constant(MaterialDomain::kLidar, "nm", 850.0f, 1600.0f, 0.40f);
    approx_mat.lidar.transmittance_vs_wavelength_nm =
        ParameterCurve::Constant(MaterialDomain::kLidar, "nm", 850.0f, 1600.0f, 0.0f);
    approx_mat.lidar.absorptance_vs_wavelength_nm =
        ParameterCurve::Constant(MaterialDomain::kLidar, "nm", 850.0f, 1600.0f, 0.60f);
    ASSERT_TRUE(db.RegisterMaterial(approx_mat, &err)) << err;

    DynamicSurfaceState dry{};
    MaterialQuery q_relaxed;
    q_relaxed.domain = MaterialDomain::kLidar;
    q_relaxed.wavelength_nm = 905.0f;
    q_relaxed.strict_calibration = false;
    auto r_relaxed = db.Evaluate({101, 1}, dry, q_relaxed);
    EXPECT_TRUE(r_relaxed.valid);
    EXPECT_TRUE(r_relaxed.is_approximate);

    MaterialQuery q_strict = q_relaxed;
    q_strict.strict_calibration = true;
    auto r_strict = db.Evaluate({101, 1}, dry, q_strict);
    EXPECT_FALSE(r_strict.valid);
    EXPECT_TRUE(r_strict.is_approximate);
    EXPECT_FALSE(db.CheckStrictCalibrationGate({101, 1}, MaterialDomain::kLidar, true));
    EXPECT_TRUE(db.CheckStrictCalibrationGate(*asphalt, MaterialDomain::kLidar, true));
}

TEST(MaterialDatabaseTest, LayeredCarPaintInvarianceAndGlassAbsorption) {
    MaterialDatabase db;
    DynamicSurfaceState dry{};

    // Resolve built-in car paint v1 (with clearcoat = 1.0)
    auto resolved_v1 = db.Resolve({BuiltinMaterialId::kCarPaint, 1}, MaterialDomain::kOptical);
    ASSERT_TRUE(resolved_v1.valid);
    ASSERT_NE(resolved_v1.record, nullptr);

    // Publish v2 with clearcoat = 0.0 (reverts strictly to basecoat)
    PhysicalMaterialRecord no_coat = *resolved_v1.record;
    no_coat.optical.clearcoat = 0.0f;
    std::string err;
    auto h_v2 = db.PublishNewVersion(BuiltinMaterialId::kCarPaint, no_coat, &err);
    ASSERT_TRUE(h_v2.has_value()) << err;
    EXPECT_EQ(h_v2->version, 2u);

    // Publish v3 with tweaked clearcoat roughness & flake scale
    PhysicalMaterialRecord rough_coat = *resolved_v1.record;
    rough_coat.optical.clearcoat = 0.8f;
    rough_coat.optical.clearcoat_roughness = 0.25f;
    rough_coat.optical.metallic_flake_scale = 0.01f;
    auto h_v3 = db.PublishNewVersion(BuiltinMaterialId::kCarPaint, rough_coat, &err);
    ASSERT_TRUE(h_v3.has_value()) << err;
    EXPECT_EQ(h_v3->version, 3u);

    // 1) Clearcoat=0 reverts exactly to unattenuated basecoat color
    MaterialQuery q_opt;
    q_opt.domain = MaterialDomain::kOptical;
    q_opt.incidence_angle_rad = 0.4f;
    auto opt_v1 = db.Evaluate({BuiltinMaterialId::kCarPaint, 1}, dry, q_opt);
    auto opt_v2 = db.Evaluate(*h_v2, dry, q_opt);
    auto opt_v3 = db.Evaluate(*h_v3, dry, q_opt);
    ASSERT_TRUE(opt_v1.valid && opt_v2.valid && opt_v3.valid);

    EXPECT_FLOAT_EQ(opt_v2.clearcoat, 0.0f);
    EXPECT_FLOAT_EQ(opt_v2.base_color.x, resolved_v1.record->optical.base_color.x);
    EXPECT_FLOAT_EQ(opt_v2.base_color.y, resolved_v1.record->optical.base_color.y);
    EXPECT_FLOAT_EQ(opt_v2.base_color.z, resolved_v1.record->optical.base_color.z);
    // With clearcoat=1.0, basecoat contribution is attenuated by clearcoat two-way transmission
    EXPECT_LT(opt_v1.base_color.x, opt_v2.base_color.x);
    EXPECT_NE(opt_v1.clearcoat_roughness, opt_v3.clearcoat_roughness);

    // 2) Changing clearcoat visual params does NOT alter LiDAR (905/1550 nm) or Acoustic (40 kHz)!
    for (float wl : {905.0f, 1550.0f}) {
        MaterialQuery q_lid;
        q_lid.domain = MaterialDomain::kLidar;
        q_lid.wavelength_nm = wl;
        q_lid.incidence_angle_rad = 0.3f;
        auto l1 = db.Evaluate({BuiltinMaterialId::kCarPaint, 1}, dry, q_lid);
        auto l2 = db.Evaluate(*h_v2, dry, q_lid);
        auto l3 = db.Evaluate(*h_v3, dry, q_lid);
        EXPECT_FLOAT_EQ(l1.reflectance, l2.reflectance);
        EXPECT_FLOAT_EQ(l1.reflectance, l3.reflectance);
        EXPECT_FLOAT_EQ(l1.absorptance, l2.absorptance);
        EXPECT_FLOAT_EQ(l1.absorptance, l3.absorptance);
    }
    MaterialQuery q_ac;
    q_ac.domain = MaterialDomain::kAcoustic;
    q_ac.frequency_hz = 40000.0f;
    q_ac.incidence_angle_rad = 0.2f;
    auto a1 = db.Evaluate({BuiltinMaterialId::kCarPaint, 1}, dry, q_ac);
    auto a2 = db.Evaluate(*h_v2, dry, q_ac);
    auto a3 = db.Evaluate(*h_v3, dry, q_ac);
    EXPECT_FLOAT_EQ(a1.reflectance, a2.reflectance);
    EXPECT_FLOAT_EQ(a1.reflectance, a3.reflectance);

    // 3) Multi-version retention: v1 is still intact for in-flight snapshots after v2 & v3 published
    auto versions = db.ListVersions(BuiltinMaterialId::kCarPaint);
    ASSERT_EQ(versions.size(), 3u);
    EXPECT_FLOAT_EQ(db.Evaluate({BuiltinMaterialId::kCarPaint, 1}, dry, q_opt).clearcoat, 1.0f);
    EXPECT_FLOAT_EQ(db.Evaluate({BuiltinMaterialId::kCarPaint, 2}, dry, q_opt).clearcoat, 0.0f);
    EXPECT_FLOAT_EQ(db.Evaluate({BuiltinMaterialId::kCarPaint, 3}, dry, q_opt).clearcoat, 0.8f);

    // 4) Automotive glass homogeneous absorption exp(-a * d)
    MaterialQuery q_glass_thin;
    q_glass_thin.domain = MaterialDomain::kOptical;
    q_glass_thin.path_length_m = 0.004f;  // 4 mm
    MaterialQuery q_glass_thick = q_glass_thin;
    q_glass_thick.path_length_m = 0.040f;  // 40 mm
    auto g_thin = db.Evaluate({BuiltinMaterialId::kAutomotiveGlass, 1}, dry, q_glass_thin);
    auto g_thick = db.Evaluate({BuiltinMaterialId::kAutomotiveGlass, 1}, dry, q_glass_thick);
    ASSERT_TRUE(g_thin.valid && g_thick.valid);
    EXPECT_GT(g_thin.transmission, g_thick.transmission);
    float expected_ratio = std::exp(-18.0f * (0.040f - 0.004f));
    EXPECT_NEAR(g_thick.transmission / g_thin.transmission, expected_ratio, 1e-4f);
    EXPECT_LE(g_thick.reflectance + g_thick.transmittance + g_thick.absorptance, 1.0f + 1e-4f);
}

TEST(MaterialDatabaseTest, PairedDryWetRoadIsolationAndNoFogDoubleCounting) {
    MaterialDatabase db;
    MaterialHandle asphalt{BuiltinMaterialId::kAsphalt, 1};

    DynamicSurfaceState dry_state{};
    DynamicSurfaceState wet_state{};
    wet_state.water_film_thickness_mm = 1.5f;
    wet_state.wetness = 0.9f;

    DynamicSurfaceState dry_with_fog{};
    dry_with_fog.fog_extinction_inv_m = 0.08f;
    dry_with_fog.rain_rate_mmph = 35.0f;

    MaterialQuery q_opt{MaterialDomain::kOptical, 905.0f, 40000.0f, 0.25f, 0.0f, true};
    MaterialQuery q_lid{MaterialDomain::kLidar, 905.0f, 40000.0f, 0.5f, 0.0f, true};
    MaterialQuery q_con{MaterialDomain::kContact, 905.0f, 40000.0f, 0.0f, 0.0f, true};

    // Baseline dry evaluation
    auto dry_opt_before = db.Evaluate(asphalt, dry_state, q_opt);
    auto dry_lid_before = db.Evaluate(asphalt, dry_state, q_lid);
    auto dry_con_before = db.Evaluate(asphalt, dry_state, q_con);

    // Evaluate wet instance (must NOT mutate shared template!)
    auto wet_opt = db.Evaluate(asphalt, wet_state, q_opt);
    auto wet_lid = db.Evaluate(asphalt, wet_state, q_lid);
    auto wet_con = db.Evaluate(asphalt, wet_state, q_con);

    EXPECT_LT(wet_opt.roughness, dry_opt_before.roughness);
    EXPECT_LT(wet_opt.base_color.x, dry_opt_before.base_color.x);
    EXPECT_LT(wet_lid.reflectance, dry_lid_before.reflectance);
    EXPECT_LT(wet_con.static_friction, dry_con_before.static_friction);

    // Paired dry instance re-evaluated after wet instance is bitwise identical
    auto dry_opt_after = db.Evaluate(asphalt, dry_state, q_opt);
    auto dry_lid_after = db.Evaluate(asphalt, dry_state, q_lid);
    auto dry_con_after = db.Evaluate(asphalt, dry_state, q_con);
    EXPECT_FLOAT_EQ(dry_opt_before.roughness, dry_opt_after.roughness);
    EXPECT_FLOAT_EQ(dry_lid_before.reflectance, dry_lid_after.reflectance);
    EXPECT_FLOAT_EQ(dry_con_before.static_friction, dry_con_after.static_friction);

    // Atmospheric fog/rain MUST NOT be double-counted inside surface response
    auto fog_opt = db.Evaluate(asphalt, dry_with_fog, q_opt);
    auto fog_lid = db.Evaluate(asphalt, dry_with_fog, q_lid);
    EXPECT_FLOAT_EQ(fog_opt.base_color.x, dry_opt_before.base_color.x);
    EXPECT_FLOAT_EQ(fog_opt.roughness, dry_opt_before.roughness);
    EXPECT_FLOAT_EQ(fog_lid.reflectance, dry_lid_before.reflectance);

    // Vegetation NIR (905 nm) is strictly decoupled from dark green RGB albedo
    MaterialHandle veg{BuiltinMaterialId::kVegetation, 1};
    auto veg_opt = db.Evaluate(veg, dry_state, q_opt);
    auto veg_905 = db.Evaluate(veg, dry_state, {MaterialDomain::kLidar, 905.0f, 0.0f, 0.0f, 0.0f, true});
    auto veg_1550 = db.Evaluate(veg, dry_state, {MaterialDomain::kLidar, 1550.0f, 0.0f, 0.0f, 0.0f, true});
    float rgb_luma = 0.2126f * veg_opt.base_color.x + 0.7152f * veg_opt.base_color.y +
                     0.0722f * veg_opt.base_color.z;
    EXPECT_GT(veg_905.reflectance, rgb_luma + 0.20f);
    EXPECT_GT(veg_905.reflectance, veg_1550.reflectance);
}

// ===========================================================================
// 3. 3D Mesh Asset & glTF/GLB Loader Tests
// ===========================================================================

TEST(MeshAssetTest, BuiltinMeshesValidateIndependentProxiesAndLods) {
    MeshAssetLibrary lib;
    EXPECT_GE(lib.Count(), 7u);

    const MeshAsset* sedan = lib.FindByAssetId("builtin/sedan_vehicle");
    ASSERT_NE(sedan, nullptr);
    std::string err;
    EXPECT_TRUE(sedan->Validate(true, &err)) << err;
    ASSERT_EQ(sedan->visual_lods.size(), 5u);  // LOD0..LOD4

    // Strictly decreasing triangle count across LOD0..LOD4, all within spec budget
    for (size_t i = 0; i < sedan->visual_lods.size(); ++i) {
        EXPECT_EQ(sedan->visual_lods[i].lod_level, static_cast<uint32_t>(i));
        EXPECT_LE(sedan->visual_lods[i].geometry.TriangleCount(),
                  MeshAsset::TriangleBudgetFor(AssetCategory::kSedan, static_cast<uint32_t>(i)));
        if (i > 0) {
            EXPECT_LT(sedan->visual_lods[i].geometry.TriangleCount(),
                      sedan->visual_lods[i - 1].geometry.TriangleCount());
        }
    }

    // Independent collision & ranging proxies preserved separately from visual LODs
    EXPECT_NE(sedan->collision_proxy.TriangleCount(), sedan->visual_lods[0].geometry.TriangleCount());
    EXPECT_NE(sedan->ranging_proxy.TriangleCount(), sedan->visual_lods[0].geometry.TriangleCount());
    EXPECT_EQ(sedan->ranging_proxy.primitive_mappings.size(), sedan->ranging_proxy.TriangleCount());

    // Negative check: removing a primitive mapping must fail validation
    MeshAsset broken = *sedan;
    broken.ranging_proxy.primitive_mappings.pop_back();
    EXPECT_FALSE(broken.Validate(true, &err));
    EXPECT_NE(err.find("Primitive mapping"), std::string::npos);
}

TEST(MeshAssetTest, LoadsValidGlbAndRejectsNegativeScale) {
    ScopedTempDir tmp("glb_test");
    fs::path ok_glb = tmp.Path() / "prop.glb";
    WriteMinimalGlb(ok_glb, false);

    std::string err;
    auto loaded = LoadGltfOrGlbMesh(ok_glb.string(), AssetCategory::kTrafficSign, true, &err);
    ASSERT_TRUE(loaded.has_value()) << err;
    EXPECT_EQ(loaded->visual_lods[0].geometry.TriangleCount(), 1u);
    ASSERT_EQ(loaded->visual_lods[0].geometry.primitive_mappings.size(), 1u);
    EXPECT_EQ(loaded->visual_lods[0].geometry.primitive_mappings[0].part_id, 7u);
    EXPECT_EQ(loaded->visual_lods[0].geometry.primitive_mappings[0].material_id, 2u);
    EXPECT_EQ(loaded->visual_lods[0].geometry.primitive_mappings[0].semantic_class_id, 5u);
    // glTF (0, 2, 0) -> ENU Z-up (0, 0, 2)
    EXPECT_NEAR(loaded->visual_lods[0].geometry.vertices[2].position.z, 2.0f, 1e-5f);

    fs::path neg_glb = tmp.Path() / "neg_scale.glb";
    WriteMinimalGlb(neg_glb, true);
    auto bad = LoadGltfOrGlbMesh(neg_glb.string(), AssetCategory::kTrafficSign, true, &err);
    EXPECT_FALSE(bad.has_value());
    EXPECT_NE(err.find("scale"), std::string::npos);
}

// ===========================================================================
// 4. Spatial Map Streaming Manager Tests
// ===========================================================================

TEST(ChunkStreamerTest, FiveTiersHysteresisStateMachineAndVelocityPrefetch) {
    StreamingConfig cfg;
    cfg.hysteresis_m = 25.0f;
    ChunkStreamer streamer(cfg);

    // Register a row of 12 chunks along +X East (tile_x = 0..11, 256 m each)
    MapPackageManifest manifest;
    manifest.map_version = "v1.2";
    manifest.tile_size_m = 256.0f;
    for (int32_t tx = 0; tx < 12; ++tx) {
        MapChunkManifestEntry e;
        e.tile_x = tx;
        e.tile_y = 0;
        e.chunk_id = "tile_" + std::to_string(tx) + "_0";
        e.bounds.min = {static_cast<float>(tx) * 256.0f, -50.0f, -5.0f};
        e.bounds.max = {static_cast<float>(tx + 1) * 256.0f, 50.0f, 50.0f};
        manifest.chunks.push_back(e);
    }
    streamer.LoadManifest(manifest);

    // 1) Verify exact 5-tier distance classification + hysteresis
    EXPECT_EQ(streamer.ClassifyDistance(50.0f), ResidencyTier::kCore);
    EXPECT_EQ(streamer.ClassifyDistance(200.0f), ResidencyTier::kActive);
    EXPECT_EQ(streamer.ClassifyDistance(500.0f), ResidencyTier::kPreload);
    EXPECT_EQ(streamer.ClassifyDistance(1500.0f), ResidencyTier::kFarHlod);
    EXPECT_EQ(streamer.ClassifyDistance(2100.0f), ResidencyTier::kRelease);
    // Hysteresis: chunk at kCore stays kCore at 115 m (< 100 + 25), demotes at 130 m
    EXPECT_EQ(streamer.ClassifyDistance(115.0f, ResidencyTier::kCore), ResidencyTier::kCore);
    EXPECT_EQ(streamer.ClassifyDistance(130.0f, ResidencyTier::kCore), ResidencyTier::kActive);
    // Chunk at kFarHlod stays kFarHlod at 2020 m (< 2000 + 25), releases at 2030 m
    EXPECT_EQ(streamer.ClassifyDistance(2020.0f, ResidencyTier::kFarHlod), ResidencyTier::kFarHlod);
    EXPECT_EQ(streamer.ClassifyDistance(2030.0f, ResidencyTier::kFarHlod), ResidencyTier::kRelease);

    // 2) Velocity lookahead distance: 120 km/h * 5 s = 166.67 m
    float speed_120kmh = 120.0f / 3.6f;
    EXPECT_NEAR(ChunkStreamer::ComputeLookaheadDistance(speed_120kmh, 5.0f), 166.6667f, 0.05f);

    // Stationary at x = 10 m: tile_1 (256..512 m) is 246 m away -> kActive
    // Moving East at 120 km/h (lookahead 166.7 m -> x = 176.7 m): tile_1 is only 79.3 m ahead -> promoted to kCore!
    StreamingViewpoint vp_static{{10.0, 0.0, 0.0}, {0.0f, 0.0f, 0.0f}, 5.0f, 0.0f, {}};
    streamer.Update({vp_static}, 1);
    EXPECT_EQ(streamer.GetChunk({1, 0})->current_tier, ResidencyTier::kActive);
    EXPECT_EQ(streamer.GetChunk({1, 0})->state, ChunkResidencyState::kRequested);

    StreamingViewpoint vp_fast{{10.0, 0.0, 0.0}, {speed_120kmh, 0.0f, 0.0f}, 5.0f, 0.0f, {}};
    streamer.Update({vp_fast}, 2);
    EXPECT_EQ(streamer.GetChunk({1, 0})->current_tier, ResidencyTier::kCore);

    // 3) Full state machine lifecycle: Requested -> CpuReady -> GpuReady -> Published -> Retired -> Unloaded
    ChunkId c0{0, 0};
    ASSERT_EQ(streamer.GetChunk(c0)->state, ChunkResidencyState::kRequested);
    EXPECT_TRUE(streamer.MarkCpuReady(c0));
    EXPECT_EQ(streamer.GetChunk(c0)->state, ChunkResidencyState::kCpuReady);
    EXPECT_TRUE(streamer.MarkGpuReady(c0));
    EXPECT_EQ(streamer.GetChunk(c0)->state, ChunkResidencyState::kGpuReady);

    auto pub = streamer.CommitSnapshotBoundary(10);
    ASSERT_FALSE(pub.empty());
    EXPECT_EQ(streamer.GetChunk(c0)->state, ChunkResidencyState::kPublished);
    EXPECT_EQ(streamer.GetChunk(c0)->published_snapshot_version, 10u);

    // Acquire an in-flight snapshot reference on c0, then teleport far away (>2025 m)
    ASSERT_TRUE(streamer.AcquireChunkRef(c0));

    // Also confirm stale prefetch cancellation on chunk {2, 0} which is still in kRequested
    ASSERT_EQ(streamer.GetChunk({2, 0})->state, ChunkResidencyState::kRequested);

    StreamingViewpoint vp_far{{2800.0, 0.0, 0.0}, {0.0f, 0.0f, 0.0f}, 5.0f, 0.0f, {}};
    auto rep = streamer.Update({vp_far}, 11);

    // Stale prefetch cancelled for tile_2_0
    EXPECT_EQ(streamer.GetChunk({2, 0})->state, ChunkResidencyState::kUnloaded);
    EXPECT_GT(streamer.GetStats().total_cancelled_prefetches, 0u);

    // Published chunk c0 transitions to kRetired and stays retired while in_flight_refs > 0
    EXPECT_EQ(streamer.GetChunk(c0)->state, ChunkResidencyState::kRetired);
    EXPECT_TRUE(streamer.ReleaseChunkRef(c0));
    EXPECT_EQ(streamer.GetChunk(c0)->state, ChunkResidencyState::kUnloaded);

    // 4) Explicit missing-chunk error reporting (map_version, chunk_id) without fallback generation
    auto missing = streamer.RequireChunk({99, 0}, ResidencyTier::kCore);
    ASSERT_TRUE(missing.has_value());
    EXPECT_EQ(missing->map_version, "v1.2");
    EXPECT_EQ(missing->chunk_id, (ChunkId{99, 0}));
    EXPECT_FALSE(streamer.GetChunk({99, 0}).has_value());  // No fallback chunk synthesized
    EXPECT_EQ(streamer.GetStats().total_missing_chunk_errors, 1u);
}
