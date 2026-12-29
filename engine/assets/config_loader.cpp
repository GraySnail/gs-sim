#include "engine/assets/config_loader.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <set>
#include <sstream>

#include <yaml-cpp/yaml.h>

namespace gs {

namespace fs = std::filesystem;

namespace {

std::string ToLower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::string NodeToString(const YAML::Node& n) {
    if (!n || n.IsNull()) return "<null>";
    std::ostringstream oss;
    oss << n;
    return oss.str();
}

void AddDiag(std::vector<ConfigDiagnostic>& diags,
             SimErrorCode code,
             const std::string& file,
             const std::string& field_path,
             const std::string& conflicting_value,
             std::vector<std::string> deps,
             const std::string& message) {
    diags.push_back({code, file, field_path, conflicting_value, std::move(deps), message});
}

// Parse a rational period like {num: 1, den: 30} or a positive scalar double/int.
bool ParseRationalPeriod(const YAML::Node& node, RationalTime& out, std::string* err_out) {
    if (!node || node.IsNull()) {
        if (err_out) *err_out = "missing period value";
        return false;
    }
    if (node.IsMap()) {
        if (!node["num"] || !node["den"]) {
            if (err_out) *err_out = "rational period map must have 'num' and 'den'";
            return false;
        }
        try {
            int64_t num = node["num"].as<int64_t>();
            int64_t den = node["den"].as<int64_t>();
            if (num <= 0 || den <= 0) {
                if (err_out) *err_out = "rational period 'num' and 'den' must be positive integers";
                return false;
            }
            out = RationalTime(num, den);
            return true;
        } catch (const std::exception& e) {
            if (err_out) *err_out = std::string("invalid rational period integers: ") + e.what();
            return false;
        }
    }
    if (node.IsScalar()) {
        try {
            double val = node.as<double>();
            if (!std::isfinite(val) || val <= 0.0) {
                if (err_out) *err_out = "period must be a finite positive number";
                return false;
            }
            // Convert to exact microseconds rational.
            int64_t us = static_cast<int64_t>(std::llround(val * 1000000.0));
            if (us <= 0) {
                if (err_out) *err_out = "period too small";
                return false;
            }
            out = RationalTime(us, 1000000);
            return true;
        } catch (const std::exception& e) {
            if (err_out) *err_out = std::string("invalid scalar period: ") + e.what();
            return false;
        }
    }
    if (err_out) *err_out = "unsupported period node type";
    return false;
}

// Parse frequency_hz as integer, rational {num, den}, or finite positive float.
bool ParseFrequencyHz(const YAML::Node& node, double& hz_out,
                      int64_t& num_out, int64_t& den_out, std::string* err_out) {
    if (!node || node.IsNull()) {
        if (err_out) *err_out = "missing frequency_hz";
        return false;
    }
    if (node.IsMap()) {
        if (!node["num"] || !node["den"]) {
            if (err_out) *err_out = "rational frequency must have 'num' and 'den'";
            return false;
        }
        try {
            int64_t n = node["num"].as<int64_t>();
            int64_t d = node["den"].as<int64_t>();
            if (n <= 0 || d <= 0) {
                if (err_out) *err_out = "frequency_hz num and den must be > 0";
                return false;
            }
            int64_t g = std::gcd(n, d);
            num_out = n / g;
            den_out = d / g;
            hz_out = static_cast<double>(num_out) / static_cast<double>(den_out);
            return true;
        } catch (const std::exception& e) {
            if (err_out) *err_out = std::string("invalid rational frequency: ") + e.what();
            return false;
        }
    }
    if (node.IsScalar()) {
        try {
            double v = node.as<double>();
            if (!std::isfinite(v) || v <= 0.0) {
                if (err_out) *err_out = "frequency_hz must be finite and > 0";
                return false;
            }
            hz_out = v;
            double rounded = std::round(v);
            if (std::abs(v - rounded) < 1e-9 && rounded >= 1.0 && rounded < 1e12) {
                num_out = static_cast<int64_t>(rounded);
                den_out = 1;
            } else {
                constexpr int64_t kScale = 1000000;
                int64_t n = static_cast<int64_t>(std::llround(v * kScale));
                if (n <= 0) {
                    if (err_out) *err_out = "frequency_hz rounds to <= 0";
                    return false;
                }
                int64_t g = std::gcd(n, kScale);
                num_out = n / g;
                den_out = kScale / g;
            }
            return true;
        } catch (const std::exception& e) {
            if (err_out) *err_out = std::string("invalid frequency_hz value: ") + e.what();
            return false;
        }
    }
    if (err_out) *err_out = "unsupported frequency_hz node type";
    return false;
}

bool ParsePhaseSeconds(const YAML::Node& node, RationalTime& out, std::string* err_out) {
    if (!node || node.IsNull()) {
        if (err_out) *err_out = "missing phase_s";
        return false;
    }
    if (node.IsMap()) {
        if (!node["num"] || !node["den"]) {
            if (err_out) *err_out = "rational phase_s must have 'num' and 'den'";
            return false;
        }
        try {
            int64_t n = node["num"].as<int64_t>();
            int64_t d = node["den"].as<int64_t>();
            if (n < 0 || d <= 0) {
                if (err_out) *err_out = "phase_s must be non-negative with den > 0";
                return false;
            }
            out = RationalTime(n, d);
            return true;
        } catch (const std::exception& e) {
            if (err_out) *err_out = std::string("invalid rational phase_s: ") + e.what();
            return false;
        }
    }
    if (node.IsScalar()) {
        try {
            double v = node.as<double>();
            if (!std::isfinite(v) || v < 0.0) {
                if (err_out) *err_out = "phase_s must be finite and >= 0";
                return false;
            }
            if (v == 0.0) {
                out = RationalTime(0, 1);
                return true;
            }
            int64_t ns = static_cast<int64_t>(std::llround(v * 1000000000.0));
            out = RationalTime(ns, 1000000000LL);
            return true;
        } catch (const std::exception& e) {
            if (err_out) *err_out = std::string("invalid phase_s value: ") + e.what();
            return false;
        }
    }
    if (err_out) *err_out = "unsupported phase_s node type";
    return false;
}

// Recursively detect single-source-of-truth violations (sensor frequency_hz / phase_s
// declared outside sensors.yaml).
void CheckForbiddenSensorTimingKeys(const YAML::Node& node,
                                    const std::string& file,
                                    const std::string& prefix,
                                    std::vector<ConfigDiagnostic>& diags) {
    if (!node || !node.IsMap()) return;
    for (const auto& kv : node) {
        std::string key = kv.first.as<std::string>();
        std::string path = prefix.empty() ? key : (prefix + "." + key);
        if (key == "frequency_hz" || key == "phase_s") {
            AddDiag(diags, SimErrorCode::kInvalidFrequency, file, path, NodeToString(kv.second),
                    {"sensors.yaml"},
                    "Single-source-of-truth violation: '" + key +
                        "' is only permitted in sensors.yaml, not in " + file);
        }
        if (kv.second.IsMap()) {
            CheckForbiddenSensorTimingKeys(kv.second, file, path, diags);
        } else if (kv.second.IsSequence()) {
            for (size_t i = 0; i < kv.second.size(); ++i) {
                CheckForbiddenSensorTimingKeys(kv.second[i], file,
                                               path + "[" + std::to_string(i) + "]", diags);
            }
        }
    }
}

bool LoadYamlFile(const std::string& path,
                  const std::string& ref_field,
                  const std::string& declaring_file,
                  YAML::Node& root_out,
                  std::string& raw_text_out,
                  std::vector<ConfigDiagnostic>& diags) {
    if (!fs::exists(path)) {
        AddDiag(diags, SimErrorCode::kConfigReferenceMissing,
                declaring_file.empty() ? path : declaring_file,
                ref_field, path, {},
                "Referenced configuration file does not exist: " + path);
        return false;
    }
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        AddDiag(diags, SimErrorCode::kConfigReferenceMissing,
                declaring_file.empty() ? path : declaring_file,
                ref_field, path, {},
                "Failed to open configuration file: " + path);
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    raw_text_out = ss.str();

    try {
        root_out = YAML::Load(raw_text_out);
    } catch (const std::exception& e) {
        AddDiag(diags, SimErrorCode::kInvalidArgument, path, "", "", {},
                std::string("YAML parse error: ") + e.what());
        return false;
    }
    if (!root_out || !root_out.IsMap()) {
        AddDiag(diags, SimErrorCode::kInvalidArgument, path, "", "", {},
                "YAML root must be a mapping");
        return false;
    }
    return true;
}

bool ValidateSchemaVersion(const YAML::Node& root, const std::string& file,
                           const std::string& expected_top_key,
                           std::vector<ConfigDiagnostic>& diags) {
    if (!root["schema_version"]) {
        AddDiag(diags, SimErrorCode::kUnsupportedSchemaVersion, file, "schema_version", "<missing>",
                {}, "Missing required 'schema_version: 1'");
        return false;
    }
    try {
        int ver = root["schema_version"].as<int>();
        if (ver != 1) {
            AddDiag(diags, SimErrorCode::kUnsupportedSchemaVersion, file, "schema_version",
                    std::to_string(ver), {},
                    "Unsupported schema_version " + std::to_string(ver) + " (expected 1)");
            return false;
        }
    } catch (const std::exception&) {
        AddDiag(diags, SimErrorCode::kUnsupportedSchemaVersion, file, "schema_version",
                NodeToString(root["schema_version"]), {},
                "schema_version must be integer 1");
        return false;
    }

    if (!root[expected_top_key] || !root[expected_top_key].IsMap()) {
        AddDiag(diags, SimErrorCode::kInvalidArgument, file, expected_top_key, "<missing>", {},
                "Missing required top-level mapping '" + expected_top_key + "'");
        return false;
    }
    return true;
}

std::string ResolveRelativeToFile(const std::string& declaring_file, const std::string& ref) {
    fs::path p(ref);
    if (p.is_absolute()) return p.lexically_normal().string();
    fs::path base = fs::path(declaring_file).parent_path();
    return (base / p).lexically_normal().string();
}

bool IsDiscreteOnlyEgoModel(const std::string& model_name) {
    std::string lower = ToLower(model_name);
    if (lower.find("discrete") != std::string::npos ||
        lower.find("endpoint_only") != std::string::npos) {
        return true;
    }
    return false;
}

}  // namespace

ConfigLoadResult LoadEffectiveConfig(const std::string& run_yaml_path,
                                     const ConfigLoadOptions& options) {
    ConfigLoadResult res;
    std::vector<ConfigDiagnostic>& diags = res.diagnostics;

    // Track visited canonical config paths to prevent reference cycles.
    std::set<std::string> visited_files;
    std::ostringstream hash_accumulator;

    // -----------------------------------------------------------------------
    // 1. Load & validate run.yaml
    // -----------------------------------------------------------------------
    YAML::Node run_root;
    std::string run_raw;
    if (!LoadYamlFile(run_yaml_path, "run_config", "", run_root, run_raw, diags)) {
        return res;
    }
    visited_files.insert(fs::weakly_canonical(run_yaml_path).string());
    hash_accumulator << "RUN:" << run_raw << "\n";

    if (!ValidateSchemaVersion(run_root, run_yaml_path, "run", diags)) {
        return res;
    }
    CheckForbiddenSensorTimingKeys(run_root["run"], run_yaml_path, "run", diags);

    const YAML::Node run_node = run_root["run"];
    RunConfig& run_cfg = res.config.run;
    run_cfg.schema_version = 1;
    run_cfg.source_file = run_yaml_path;

    auto require_str = [&](const YAML::Node& parent, const char* key, const std::string& file,
                           const std::string& field_path, SimErrorCode err_code,
                           std::string& target) -> bool {
        if (!parent[key] || !parent[key].IsScalar() || parent[key].as<std::string>().empty()) {
            AddDiag(diags, err_code, file, field_path, "<missing>", {},
                    "Missing required string field '" + field_path + "'");
            return false;
        }
        target = parent[key].as<std::string>();
        return true;
    };

    require_str(run_node, "engine_config", run_yaml_path, "run.engine_config",
                SimErrorCode::kConfigReferenceMissing, run_cfg.engine_config_ref);
    require_str(run_node, "rig_config", run_yaml_path, "run.rig_config",
                SimErrorCode::kConfigReferenceMissing, run_cfg.rig_config_ref);
    require_str(run_node, "use_case", run_yaml_path, "run.use_case",
                SimErrorCode::kInvalidArgument, run_cfg.use_case);
    require_str(run_node, "scene", run_yaml_path, "run.scene",
                SimErrorCode::kInvalidArgument, run_cfg.scene);
    require_str(run_node, "map_package", run_yaml_path, "run.map_package",
                SimErrorCode::kMapAssetMissing, run_cfg.map_package);

    if (run_node["expected_map_version"] && run_node["expected_map_version"].IsScalar()) {
        run_cfg.expected_map_version = run_node["expected_map_version"].as<std::string>();
    }
    if (run_node["strict_calibration"] && run_node["strict_calibration"].IsScalar()) {
        run_cfg.strict_calibration = run_node["strict_calibration"].as<bool>();
    }

    if (!run_node["seed"] || !run_node["seed"].IsScalar()) {
        AddDiag(diags, SimErrorCode::kInvalidArgument, run_yaml_path, "run.seed", "<missing>", {},
                "run.seed is required (no implicit random seed)");
    } else {
        try {
            run_cfg.seed = run_node["seed"].as<uint64_t>();
            run_cfg.has_seed = true;
        } catch (const std::exception&) {
            AddDiag(diags, SimErrorCode::kInvalidArgument, run_yaml_path, "run.seed",
                    NodeToString(run_node["seed"]), {}, "run.seed must be an unsigned integer");
        }
    }

    // Parse & validate run.time
    if (!run_node["time"] || !run_node["time"].IsMap()) {
        AddDiag(diags, SimErrorCode::kTimeModeConflict, run_yaml_path, "run.time", "<missing>", {},
                "Missing required run.time mapping");
    } else {
        const YAML::Node time_node = run_node["time"];
        std::string mode_str;
        if (!time_node["mode"] || !time_node["mode"].IsScalar()) {
            AddDiag(diags, SimErrorCode::kTimeModeConflict, run_yaml_path, "run.time.mode",
                    "<missing>", {}, "Missing required run.time.mode");
        } else {
            mode_str = time_node["mode"].as<std::string>();
            if (mode_str == "synchronous") {
                run_cfg.time.mode = SteppingMode::kSynchronous;
            } else if (mode_str == "real_time") {
                run_cfg.time.mode = SteppingMode::kRealTime;
            } else if (mode_str == "fast") {
                run_cfg.time.mode = SteppingMode::kFast;
            } else {
                AddDiag(diags, SimErrorCode::kTimeModeConflict, run_yaml_path, "run.time.mode",
                        mode_str, {}, "Unknown run.time.mode: " + mode_str);
            }
        }

        const bool has_step_period = static_cast<bool>(time_node["step_period"]);
        const bool has_tick_period = static_cast<bool>(time_node["tick_period"]);

        if (has_step_period && has_tick_period) {
            AddDiag(diags, SimErrorCode::kTimeModeConflict, run_yaml_path, "run.time",
                    "step_period=" + NodeToString(time_node["step_period"]) +
                        ", tick_period=" + NodeToString(time_node["tick_period"]),
                    {"run.time.mode", "run.time.step_period", "run.time.tick_period"},
                    "TIME_MODE_CONFLICT: step_period and tick_period are mutually exclusive");
        }

        if (mode_str == "synchronous") {
            if (!has_step_period) {
                AddDiag(diags, SimErrorCode::kTimeModeConflict, run_yaml_path,
                        "run.time.step_period", "<missing>", {"run.time.mode"},
                        "synchronous mode requires step_period");
            } else {
                RationalTime sp;
                std::string err;
                if (!ParseRationalPeriod(time_node["step_period"], sp, &err)) {
                    AddDiag(diags, SimErrorCode::kTimeModeConflict, run_yaml_path,
                            "run.time.step_period", NodeToString(time_node["step_period"]),
                            {"run.time.mode"}, err);
                } else {
                    run_cfg.time.step_period = sp;
                }
            }
            if (has_tick_period && !has_step_period) {
                AddDiag(diags, SimErrorCode::kTimeModeConflict, run_yaml_path,
                        "run.time.tick_period", NodeToString(time_node["tick_period"]),
                        {"run.time.mode"},
                        "tick_period is forbidden in synchronous mode");
            }
            if (time_node["strict"]) {
                AddDiag(diags, SimErrorCode::kTimeModeConflict, run_yaml_path, "run.time.strict",
                        NodeToString(time_node["strict"]), {"run.time.mode"},
                        "strict flag is only valid for real_time mode");
            }
            if (time_node["completion"]) {
                std::string comp = time_node["completion"].as<std::string>();
                if (comp == "ServerCompleted") {
                    run_cfg.time.completion = CompletionLevel::kServerCompleted;
                } else if (comp == "DataReceived") {
                    run_cfg.time.completion = CompletionLevel::kDataReceived;
                } else if (comp == "CallbackCompleted") {
                    run_cfg.time.completion = CompletionLevel::kCallbackCompleted;
                } else {
                    AddDiag(diags, SimErrorCode::kInvalidArgument, run_yaml_path,
                            "run.time.completion", comp, {"run.time.mode"},
                            "Invalid completion level: " + comp);
                }
            }
            if (time_node["step_timeout_ms"]) {
                try {
                    int64_t timeout = time_node["step_timeout_ms"].as<int64_t>();
                    if (timeout <= 0) {
                        AddDiag(diags, SimErrorCode::kInvalidArgument, run_yaml_path,
                                "run.time.step_timeout_ms", std::to_string(timeout), {},
                                "step_timeout_ms must be > 0");
                    } else {
                        run_cfg.time.step_timeout_ms = timeout;
                    }
                } catch (const std::exception&) {
                    AddDiag(diags, SimErrorCode::kInvalidArgument, run_yaml_path,
                            "run.time.step_timeout_ms",
                            NodeToString(time_node["step_timeout_ms"]), {},
                            "step_timeout_ms must be a positive integer");
                }
            }
        } else if (mode_str == "real_time" || mode_str == "fast") {
            if (has_step_period && !has_tick_period) {
                AddDiag(diags, SimErrorCode::kTimeModeConflict, run_yaml_path,
                        "run.time.step_period", NodeToString(time_node["step_period"]),
                        {"run.time.mode"},
                        "step_period is forbidden in " + mode_str + " mode");
            }
            if (!has_tick_period) {
                AddDiag(diags, SimErrorCode::kTimeModeConflict, run_yaml_path,
                        "run.time.tick_period", "<missing>", {"run.time.mode"},
                        mode_str + " mode requires tick_period ('auto' or rational fraction)");
            } else {
                const YAML::Node tp = time_node["tick_period"];
                if (tp.IsScalar() && tp.as<std::string>() == "auto") {
                    run_cfg.time.tick_period_auto = true;
                } else {
                    RationalTime rt;
                    std::string err;
                    if (!ParseRationalPeriod(tp, rt, &err)) {
                        AddDiag(diags, SimErrorCode::kTimeModeConflict, run_yaml_path,
                                "run.time.tick_period", NodeToString(tp), {"run.time.mode"}, err);
                    } else {
                        run_cfg.time.tick_period = rt;
                    }
                }
            }
            if (time_node["completion"]) {
                AddDiag(diags, SimErrorCode::kTimeModeConflict, run_yaml_path,
                        "run.time.completion", NodeToString(time_node["completion"]),
                        {"run.time.mode"}, "completion is only valid in synchronous mode");
            }
            if (mode_str == "real_time" && time_node["strict"]) {
                run_cfg.time.strict = time_node["strict"].as<bool>();
            } else if (mode_str == "fast" && time_node["strict"]) {
                AddDiag(diags, SimErrorCode::kTimeModeConflict, run_yaml_path, "run.time.strict",
                        NodeToString(time_node["strict"]), {"run.time.mode"},
                        "strict flag is only valid in real_time mode");
            }
        }
    }

    // -----------------------------------------------------------------------
    // 2. Load & validate engine.yaml (resolved relative to run.yaml)
    // -----------------------------------------------------------------------
    bool engine_loaded = false;
    if (!run_cfg.engine_config_ref.empty()) {
        run_cfg.resolved_engine_config =
            ResolveRelativeToFile(run_yaml_path, run_cfg.engine_config_ref);
        YAML::Node eng_root;
        std::string eng_raw;
        if (LoadYamlFile(run_cfg.resolved_engine_config, "run.engine_config", run_yaml_path,
                         eng_root, eng_raw, diags)) {
            std::string canon = fs::weakly_canonical(run_cfg.resolved_engine_config).string();
            if (!visited_files.insert(canon).second) {
                AddDiag(diags, SimErrorCode::kInvalidArgument, run_yaml_path, "run.engine_config",
                        run_cfg.engine_config_ref, {}, "Configuration reference cycle detected");
            } else {
                hash_accumulator << "ENGINE:" << eng_raw << "\n";
                if (ValidateSchemaVersion(eng_root, run_cfg.resolved_engine_config, "engine", diags)) {
                    engine_loaded = true;
                    const YAML::Node eng = eng_root["engine"];
                    CheckForbiddenSensorTimingKeys(eng, run_cfg.resolved_engine_config, "engine", diags);

                    EngineConfig& ec = res.config.engine;
                    ec.schema_version = 1;
                    ec.source_file = run_cfg.resolved_engine_config;
                    if (eng["scheduler"] && eng["scheduler"].IsMap()) {
                        if (eng["scheduler"]["time_representation"]) {
                            ec.time_representation =
                                eng["scheduler"]["time_representation"].as<std::string>();
                        }
                        if (eng["scheduler"]["logical_tick"]) {
                            ec.logical_tick = eng["scheduler"]["logical_tick"].as<std::string>();
                        }
                    }
                    if (eng["simulation"] && eng["simulation"].IsMap()) {
                        const auto& sim = eng["simulation"];
                        if (sim["collision"]) {
                            ec.collision_enabled = sim["collision"].as<bool>();
                        }
                        if (sim["state_sampling"] && sim["state_sampling"].IsMap()) {
                            const auto& ss = sim["state_sampling"];
                            if (ss["default_mode"]) {
                                std::string dm = ss["default_mode"].as<std::string>();
                                if (dm == "interpolate") {
                                    ec.state_sampling_mode = StateSamplingMode::kInterpolate;
                                } else if (dm == "latest") {
                                    ec.state_sampling_mode = StateSamplingMode::kLatest;
                                } else if (dm == "extrapolate") {
                                    ec.state_sampling_mode = StateSamplingMode::kExtrapolate;
                                } else if (dm == "analytic_only") {
                                    ec.state_sampling_mode = StateSamplingMode::kAnalyticOnly;
                                } else {
                                    AddDiag(diags, SimErrorCode::kInvalidArgument,
                                            ec.source_file,
                                            "engine.simulation.state_sampling.default_mode",
                                            dm, {}, "Unknown state_sampling.default_mode: " + dm);
                                }
                            }
                            if (ss["on_unavailable"]) {
                                std::string ou = ss["on_unavailable"].as<std::string>();
                                if (ou == "report_invalid") {
                                    ec.on_unavailable = OnUnavailablePolicy::kReportInvalid;
                                } else if (ou == "hold_last") {
                                    ec.on_unavailable = OnUnavailablePolicy::kHoldLast;
                                } else if (ou == "error") {
                                    ec.on_unavailable = OnUnavailablePolicy::kError;
                                } else {
                                    AddDiag(diags, SimErrorCode::kInvalidArgument,
                                            ec.source_file,
                                            "engine.simulation.state_sampling.on_unavailable",
                                            ou, {}, "Unknown on_unavailable policy: " + ou);
                                }
                            }
                        }
                    }
                    if (eng["sensor_backend"]) {
                        ec.sensor_backend = eng["sensor_backend"].as<std::string>();
                    }
                    if (eng["monitoring"] && eng["monitoring"].IsMap() &&
                        eng["monitoring"]["enabled"]) {
                        ec.monitoring_enabled = eng["monitoring"]["enabled"].as<bool>();
                    }

                    // Cross-check: mock sensor_backend is forbidden in formal HIL runs.
                    if (ToLower(run_cfg.use_case) == "hil" && ToLower(ec.sensor_backend) == "mock") {
                        AddDiag(diags, SimErrorCode::kInvalidArgument, ec.source_file,
                                "engine.sensor_backend", ec.sensor_backend,
                                {"run.use_case"},
                                "mock sensor_backend is forbidden when run.use_case is 'hil'");
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // 3. Load & validate rig.yaml (resolved relative to run.yaml)
    // -----------------------------------------------------------------------
    bool rig_loaded = false;
    if (!run_cfg.rig_config_ref.empty()) {
        run_cfg.resolved_rig_config =
            ResolveRelativeToFile(run_yaml_path, run_cfg.rig_config_ref);
        YAML::Node rig_root;
        std::string rig_raw;
        if (LoadYamlFile(run_cfg.resolved_rig_config, "run.rig_config", run_yaml_path,
                         rig_root, rig_raw, diags)) {
            std::string canon = fs::weakly_canonical(run_cfg.resolved_rig_config).string();
            if (!visited_files.insert(canon).second) {
                AddDiag(diags, SimErrorCode::kInvalidArgument, run_yaml_path, "run.rig_config",
                        run_cfg.rig_config_ref, {}, "Configuration reference cycle detected");
            } else {
                hash_accumulator << "RIG:" << rig_raw << "\n";
                if (ValidateSchemaVersion(rig_root, run_cfg.resolved_rig_config, "rig", diags)) {
                    rig_loaded = true;
                    const YAML::Node rig = rig_root["rig"];
                    CheckForbiddenSensorTimingKeys(rig, run_cfg.resolved_rig_config, "rig", diags);

                    RigConfig& rc = res.config.rig;
                    rc.schema_version = 1;
                    rc.source_file = run_cfg.resolved_rig_config;

                    if (!rig["ego"] || !rig["ego"].IsMap()) {
                        AddDiag(diags, SimErrorCode::kInvalidArgument, rc.source_file, "rig.ego",
                                "<missing>", {}, "Missing required rig.ego mapping");
                    } else {
                        const YAML::Node ego = rig["ego"];
                        require_str(ego, "id", rc.source_file, "rig.ego.id",
                                    SimErrorCode::kInvalidArgument, rc.ego.id);
                        require_str(ego, "model", rc.source_file, "rig.ego.model",
                                    SimErrorCode::kInvalidArgument, rc.ego.model);

                        // Determine whether ego provides analytic segments
                        rc.ego.provides_analytic_segments = !IsDiscreteOnlyEgoModel(rc.ego.model);
                        if (ego["analytic_segments"]) {
                            rc.ego.provides_analytic_segments = ego["analytic_segments"].as<bool>();
                        } else if (ego["provides_analytic_segments"]) {
                            rc.ego.provides_analytic_segments =
                                ego["provides_analytic_segments"].as<bool>();
                        } else if (ego["continuous_query"]) {
                            rc.ego.provides_analytic_segments = ego["continuous_query"].as<bool>();
                        }

                        if (ego["speed_mps"]) {
                            try {
                                double spd = ego["speed_mps"].as<double>();
                                if (!std::isfinite(spd)) {
                                    AddDiag(diags, SimErrorCode::kInvalidArgument, rc.source_file,
                                            "rig.ego.speed_mps", NodeToString(ego["speed_mps"]), {},
                                            "speed_mps must be finite");
                                } else {
                                    rc.ego.speed_mps = spd;
                                    rc.ego.has_speed_mps = true;
                                }
                            } catch (const std::exception&) {
                                AddDiag(diags, SimErrorCode::kInvalidArgument, rc.source_file,
                                        "rig.ego.speed_mps", NodeToString(ego["speed_mps"]), {},
                                        "speed_mps must be numeric");
                            }
                        } else if (rc.ego.model == "builtin/constant_velocity") {
                            AddDiag(diags, SimErrorCode::kInvalidArgument, rc.source_file,
                                    "rig.ego.speed_mps", "<missing>", {"rig.ego.model"},
                                    "builtin/constant_velocity requires finite speed_mps");
                        }

                        std::string freq_err;
                        if (!ParseFrequencyHz(ego["dynamics_hz"], rc.ego.dynamics_hz,
                                              rc.ego.dynamics_rate_num, rc.ego.dynamics_rate_den,
                                              &freq_err)) {
                            AddDiag(diags, SimErrorCode::kInvalidFrequency, rc.source_file,
                                    "rig.ego.dynamics_hz",
                                    ego["dynamics_hz"] ? NodeToString(ego["dynamics_hz"]) : "<missing>",
                                    {}, "Invalid ego dynamics_hz: " + freq_err);
                        }
                    }

                    require_str(rig, "sensor_config", rc.source_file, "rig.sensor_config",
                                SimErrorCode::kConfigReferenceMissing, rc.sensor_config_ref);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // 4. Load & validate sensors.yaml (resolved relative to rig.yaml)
    // -----------------------------------------------------------------------
    bool sensors_loaded = false;
    if (rig_loaded && !res.config.rig.sensor_config_ref.empty()) {
        res.config.rig.resolved_sensor_config =
            ResolveRelativeToFile(res.config.rig.source_file, res.config.rig.sensor_config_ref);
        YAML::Node sens_root;
        std::string sens_raw;
        if (LoadYamlFile(res.config.rig.resolved_sensor_config, "rig.sensor_config",
                         res.config.rig.source_file, sens_root, sens_raw, diags)) {
            std::string canon = fs::weakly_canonical(res.config.rig.resolved_sensor_config).string();
            if (!visited_files.insert(canon).second) {
                AddDiag(diags, SimErrorCode::kInvalidArgument, res.config.rig.source_file,
                        "rig.sensor_config", res.config.rig.sensor_config_ref, {},
                        "Configuration reference cycle detected");
            } else {
                hash_accumulator << "SENSORS:" << sens_raw << "\n";
                if (ValidateSchemaVersion(sens_root, res.config.rig.resolved_sensor_config,
                                          "sensors", diags)) {
                    sensors_loaded = true;
                    const YAML::Node sensors_node = sens_root["sensors"];
                    SensorsConfig& sc = res.config.sensors;
                    sc.schema_version = 1;
                    sc.source_file = res.config.rig.resolved_sensor_config;

                    for (const auto& kv : sensors_node) {
                        std::string sid = kv.first.as<std::string>();
                        const YAML::Node snode = kv.second;
                        std::string spath = "sensors." + sid;

                        if (!snode.IsMap()) {
                            AddDiag(diags, SimErrorCode::kInvalidArgument, sc.source_file, spath,
                                    NodeToString(snode), {}, "Sensor entry must be a mapping");
                            continue;
                        }
                        if (sc.id_to_index.count(sid)) {
                            AddDiag(diags, SimErrorCode::kInvalidArgument, sc.source_file, spath,
                                    sid, {}, "Duplicate sensor ID: " + sid);
                            continue;
                        }

                        SensorConfig cfg;
                        cfg.id = sid;

                        // Sensor type
                        std::string type_str;
                        if (require_str(snode, "type", sc.source_file, spath + ".type",
                                        SimErrorCode::kInvalidArgument, type_str)) {
                            if (type_str == "chassis") cfg.type = SensorType::kChassis;
                            else if (type_str == "camera") cfg.type = SensorType::kCamera;
                            else if (type_str == "lidar") cfg.type = SensorType::kLidar;
                            else if (type_str == "radar") cfg.type = SensorType::kRadar;
                            else if (type_str == "ultrasonic" || type_str == "uss")
                                cfg.type = SensorType::kUltrasonic;
                            else if (type_str == "imu") cfg.type = SensorType::kImu;
                            else if (type_str == "gnss") cfg.type = SensorType::kGnss;
                            else {
                                AddDiag(diags, SimErrorCode::kInvalidArgument, sc.source_file,
                                        spath + ".type", type_str, {},
                                        "Unsupported sensor type: " + type_str);
                            }
                        }

                        // frequency_hz (mandatory, > 0)
                        std::string freq_err;
                        bool freq_ok = ParseFrequencyHz(
                            snode["frequency_hz"], cfg.frequency_hz,
                            cfg.frequency_num, cfg.frequency_den, &freq_err);
                        if (!freq_ok) {
                            AddDiag(diags, SimErrorCode::kInvalidFrequency, sc.source_file,
                                    spath + ".frequency_hz",
                                    snode["frequency_hz"] ? NodeToString(snode["frequency_hz"])
                                                          : "<missing>",
                                    {}, "INVALID_FREQUENCY: " + freq_err);
                        }

                        // phase_s (mandatory, in [0, period))
                        std::string phase_err;
                        if (!ParsePhaseSeconds(snode["phase_s"], cfg.phase, &phase_err)) {
                            AddDiag(diags, SimErrorCode::kInvalidFrequency, sc.source_file,
                                    spath + ".phase_s",
                                    snode["phase_s"] ? NodeToString(snode["phase_s"]) : "<missing>",
                                    {spath + ".frequency_hz"},
                                    "Invalid phase_s: " + phase_err);
                        } else if (freq_ok) {
                            RationalTime period =
                                RationalTime::FromRateHz(cfg.frequency_num, cfg.frequency_den);
                            if (cfg.phase < RationalTime(0, 1) || cfg.phase >= period) {
                                AddDiag(diags, SimErrorCode::kInvalidFrequency, sc.source_file,
                                        spath + ".phase_s", cfg.phase.ToString(),
                                        {spath + ".frequency_hz"},
                                        "phase_s must satisfy 0 <= phase_s < period (" +
                                            period.ToString() + ")");
                            }
                        }

                        // measurement mode
                        std::string meas_str;
                        if (require_str(snode, "measurement", sc.source_file, spath + ".measurement",
                                        SimErrorCode::kInvalidArgument, meas_str)) {
                            if (meas_str == "ideal") cfg.measurement = MeasurementMode::kIdeal;
                            else if (meas_str == "realistic")
                                cfg.measurement = MeasurementMode::kRealistic;
                            else {
                                AddDiag(diags, SimErrorCode::kInvalidArgument, sc.source_file,
                                        spath + ".measurement", meas_str, {},
                                        "measurement must be 'ideal' or 'realistic'");
                            }
                        }

                        // Calibration required for external perception sensors (all except chassis)
                        if (cfg.type == SensorType::kChassis) {
                            require_str(snode, "fields", sc.source_file, spath + ".fields",
                                        SimErrorCode::kInvalidArgument, cfg.fields);
                        } else {
                            require_str(snode, "calibration", sc.source_file,
                                        spath + ".calibration",
                                        SimErrorCode::kConfigReferenceMissing, cfg.calibration);
                        }

                        // Camera-specific validation (pixel format & even dimensions for 4:2:0)
                        if (cfg.type == SensorType::kCamera) {
                            std::string proj_str;
                            if (require_str(snode, "projection", sc.source_file,
                                            spath + ".projection", SimErrorCode::kInvalidArgument,
                                            proj_str)) {
                                if (proj_str == "pinhole") cfg.projection = CameraProjection::kPinhole;
                                else if (proj_str == "fisheye") cfg.projection = CameraProjection::kFisheye;
                                else if (proj_str == "brown_conrady") cfg.projection = CameraProjection::kBrownConrady;
                                else if (proj_str == "kannala_brandt") cfg.projection = CameraProjection::kKannalaBrandt;
                                else if (proj_str == "f_theta") cfg.projection = CameraProjection::kFTheta;
                                else if (proj_str == "mei") cfg.projection = CameraProjection::kMei;
                                else if (proj_str == "lut") cfg.projection = CameraProjection::kLut;
                                else {
                                    AddDiag(diags, SimErrorCode::kInvalidArgument, sc.source_file,
                                            spath + ".projection", proj_str, {},
                                            "Unsupported camera projection: " + proj_str);
                                }
                            }

                            bool dims_ok = true;
                            if (!snode["width"] || !snode["height"]) {
                                dims_ok = false;
                                AddDiag(diags, SimErrorCode::kInvalidPixelLayout, sc.source_file,
                                        spath + ".width", "<missing>", {spath + ".height"},
                                        "Camera width and height are required");
                            } else {
                                try {
                                    cfg.width = snode["width"].as<int32_t>();
                                    cfg.height = snode["height"].as<int32_t>();
                                    if (cfg.width <= 0 || cfg.height <= 0) {
                                        dims_ok = false;
                                        AddDiag(diags, SimErrorCode::kInvalidPixelLayout,
                                                sc.source_file, spath + ".width",
                                                std::to_string(cfg.width) + "x" +
                                                    std::to_string(cfg.height),
                                                {spath + ".height"},
                                                "Camera width and height must be positive integers");
                                    }
                                } catch (const std::exception&) {
                                    dims_ok = false;
                                    AddDiag(diags, SimErrorCode::kInvalidPixelLayout,
                                            sc.source_file, spath + ".width",
                                            NodeToString(snode["width"]), {},
                                            "Camera width/height must be integers");
                                }
                            }

                            std::string fmt_str;
                            bool fmt_ok = false;
                            if (!snode["pixel_format"] || !snode["pixel_format"].IsScalar()) {
                                AddDiag(diags, SimErrorCode::kInvalidPixelLayout, sc.source_file,
                                        spath + ".pixel_format", "<missing>", {},
                                        "Camera pixel_format is required");
                            } else {
                                fmt_str = snode["pixel_format"].as<std::string>();
                                if (fmt_str == "RGB24") {
                                    cfg.pixel_format = PixelFormat::kRGB24;
                                    fmt_ok = true;
                                } else if (fmt_str == "RGBA32") {
                                    cfg.pixel_format = PixelFormat::kRGBA32;
                                    fmt_ok = true;
                                } else if (fmt_str == "NV12") {
                                    cfg.pixel_format = PixelFormat::kNV12;
                                    fmt_ok = true;
                                } else if (fmt_str == "YUV420") {
                                    cfg.pixel_format = PixelFormat::kYUV420;
                                    fmt_ok = true;
                                } else {
                                    AddDiag(diags, SimErrorCode::kInvalidPixelLayout,
                                            sc.source_file, spath + ".pixel_format", fmt_str, {},
                                            "INVALID_PIXEL_LAYOUT: unsupported pixel_format '" +
                                                fmt_str +
                                                "' (supported: RGB24, RGBA32, NV12, YUV420)");
                                }
                            }

                            if (dims_ok && fmt_ok &&
                                (cfg.pixel_format == PixelFormat::kNV12 ||
                                 cfg.pixel_format == PixelFormat::kYUV420)) {
                                if ((cfg.width % 2) != 0 || (cfg.height % 2) != 0) {
                                    std::string bad_field =
                                        (cfg.width % 2) != 0 ? (spath + ".width")
                                                             : (spath + ".height");
                                    std::string bad_val =
                                        (cfg.width % 2) != 0 ? std::to_string(cfg.width)
                                                             : std::to_string(cfg.height);
                                    AddDiag(diags, SimErrorCode::kInvalidPixelLayout,
                                            sc.source_file, bad_field, bad_val,
                                            {spath + ".pixel_format", spath + ".width",
                                             spath + ".height"},
                                            "INVALID_PIXEL_LAYOUT: " + fmt_str +
                                                " 4:2:0 requires even width and height, got " +
                                                std::to_string(cfg.width) + "x" +
                                                std::to_string(cfg.height));
                                }
                            }
                        }

                        // LiDAR-specific validation
                        if (cfg.type == SensorType::kLidar) {
                            if (snode["output"]) {
                                cfg.output = snode["output"].as<std::string>();
                            }
                            if (snode["rotation_hz"]) {
                                double rot = 0.0;
                                int64_t rn = 0, rd = 1;
                                std::string rerr;
                                if (!ParseFrequencyHz(snode["rotation_hz"], rot, rn, rd, &rerr)) {
                                    AddDiag(diags, SimErrorCode::kInvalidFrequency, sc.source_file,
                                            spath + ".rotation_hz",
                                            NodeToString(snode["rotation_hz"]), {},
                                            "Invalid LiDAR rotation_hz: " + rerr);
                                } else {
                                    cfg.rotation_hz = rot;
                                }
                            } else if (cfg.output == "full_scan") {
                                AddDiag(diags, SimErrorCode::kInvalidFrequency, sc.source_file,
                                        spath + ".rotation_hz", "<missing>", {spath + ".output"},
                                        "full_scan LiDAR requires positive rotation_hz");
                            }
                            if (snode["horizontal_fov_deg"]) {
                                cfg.horizontal_fov_deg = snode["horizontal_fov_deg"].as<double>();
                                if (cfg.output == "full_scan" &&
                                    std::abs(cfg.horizontal_fov_deg - 360.0) > 1e-6) {
                                    AddDiag(diags, SimErrorCode::kInvalidArgument, sc.source_file,
                                            spath + ".horizontal_fov_deg",
                                            std::to_string(cfg.horizontal_fov_deg),
                                            {spath + ".output"},
                                            "full_scan LiDAR requires horizontal_fov_deg == 360");
                                }
                            }
                        }

                        sc.id_to_index[sid] = sc.sensors.size();
                        sc.sensors.push_back(std::move(cfg));
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // 5. Cross-module causal dependency validation
    // -----------------------------------------------------------------------
    // If ego dynamics model provides only discrete endpoints (no analytic motion segments)
    // and state_sampling.default_mode == interpolate, then any step boundary (or sensor sample
    // timestamp within step 1) that does not fall on or before the last ego dynamics tick in
    // that step requires a future ego state beyond the step boundary -> CAUSAL_DEPENDENCY!
    if (engine_loaded && rig_loaded &&
        res.config.engine.state_sampling_mode == StateSamplingMode::kInterpolate &&
        !res.config.rig.ego.provides_analytic_segments &&
        res.config.rig.ego.dynamics_rate_num > 0) {
        RationalTime p_ego = RationalTime::FromRateHz(res.config.rig.ego.dynamics_rate_num,
                                                      res.config.rig.ego.dynamics_rate_den);

        std::optional<RationalTime> boundary_period;
        std::string boundary_field;
        if (run_cfg.time.mode == SteppingMode::kSynchronous && run_cfg.time.step_period) {
            boundary_period = *run_cfg.time.step_period;
            boundary_field = "run.time.step_period";
        } else if (run_cfg.time.tick_period) {
            boundary_period = *run_cfg.time.tick_period;
            boundary_field = "run.time.tick_period";
        }

        if (boundary_period.has_value()) {
            const RationalTime& p_step = *boundary_period;
            // Ratio p_step / p_ego = (p_step.num * p_ego.den) / (p_step.den * p_ego.num)
            __int128 numer = static_cast<__int128>(p_step.num) * static_cast<__int128>(p_ego.den);
            __int128 denom = static_cast<__int128>(p_step.den) * static_cast<__int128>(p_ego.num);
            if ((numer % denom) != 0) {
                int64_t k = static_cast<int64_t>(numer / denom);
                RationalTime last_ego_tick = p_ego * k;
                RationalTime missing_future_tick = p_ego * (k + 1);

                // Collect any sensors whose sample time in step 1 falls strictly in (last_ego_tick, p_step].
                std::vector<std::string> deps = {
                    "rig.ego.model",
                    "rig.ego.dynamics_hz",
                    boundary_field,
                    "engine.simulation.state_sampling.default_mode",
                };
                if (sensors_loaded) {
                    for (const auto& s : res.config.sensors.sensors) {
                        if (s.frequency_num <= 0) continue;
                        RationalTime s_period =
                            RationalTime::FromRateHz(s.frequency_num, s.frequency_den);
                        // Check first few sample timestamps of this sensor up to p_step.
                        for (uint64_t seq = 1; seq <= 1000; ++seq) {
                            RationalTime t_sample = s.phase + s_period * static_cast<int64_t>(seq);
                            if (t_sample > p_step) break;
                            if (t_sample > last_ego_tick) {
                                deps.push_back("sensors." + s.id + ".frequency_hz");
                                break;
                            }
                        }
                    }
                }

                std::ostringstream oss;
                oss << "CAUSAL_DEPENDENCY: discrete-endpoint ego model '"
                    << res.config.rig.ego.model << "' (" << res.config.rig.ego.dynamics_hz
                    << " Hz) with state_sampling.default_mode='interpolate' cannot interpolate "
                    << "at step boundary " << (p_step.ToSecondsDouble() * 1000.0)
                    << " ms because required future ego state at "
                    << (missing_future_tick.ToSecondsDouble() * 1000.0)
                    << " ms is unavailable before step 1 completes";

                AddDiag(diags, SimErrorCode::kCausalDependency,
                        res.config.rig.source_file, "rig.ego.model",
                        res.config.rig.ego.model, std::move(deps), oss.str());
            }
        }
    }

    // -----------------------------------------------------------------------
    // 6. Validate map package (builtin or standalone map.json)
    // -----------------------------------------------------------------------
    if (options.validate_map_package && !run_cfg.map_package.empty()) {
        std::string run_dir = fs::path(run_yaml_path).parent_path().string();
        MapLoadResult map_res = LoadMapPackage(run_cfg.map_package, run_dir,
                                               run_cfg.expected_map_version,
                                               options.allow_candidate_map);
        if (!map_res.ok) {
            AddDiag(diags, map_res.error_code, run_yaml_path,
                    map_res.field_path.empty() ? "run.map_package" : map_res.field_path,
                    map_res.conflicting_value.empty() ? run_cfg.map_package
                                                      : map_res.conflicting_value,
                    {"run.map_package"}, map_res.message);
        } else {
            res.config.map_package = std::move(map_res.manifest);
        }
    }

    // -----------------------------------------------------------------------
    // 7. Freeze EffectiveConfig snapshot if zero errors
    // -----------------------------------------------------------------------
    if (diags.empty()) {
        std::string all_text = hash_accumulator.str();
        res.config.config_hash = ComputeBytesSha256Hex(
            reinterpret_cast<const uint8_t*>(all_text.data()), all_text.size());
        res.config.frozen = true;
        res.ok = true;
    }

    return res;
}

}  // namespace gs
