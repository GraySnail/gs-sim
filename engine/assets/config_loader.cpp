#include "engine/assets/config_loader.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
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

    for (const auto& kv : root) {
        std::string key = kv.first.as<std::string>();
        if (key != "schema_version" && key != expected_top_key) {
            AddDiag(diags, SimErrorCode::kInvalidArgument, file, key, NodeToString(kv.second), {},
                    "Unknown top-level configuration key '" + key + "'");
        }
    }
    return true;
}

void CheckAllowedKeys(const YAML::Node& map_node,
                      const std::set<std::string>& allowed,
                      const std::string& file,
                      const std::string& prefix,
                      std::vector<ConfigDiagnostic>& diags) {
    if (!map_node || !map_node.IsMap()) return;
    for (const auto& kv : map_node) {
        std::string key = kv.first.as<std::string>();
        if (allowed.find(key) == allowed.end()) {
            std::string path = prefix.empty() ? key : (prefix + "." + key);
            AddDiag(diags, SimErrorCode::kInvalidArgument, file, path, NodeToString(kv.second), {},
                    "Unknown configuration key '" + path + "'");
        }
    }
}

bool ParseStateSamplingModeStr(const std::string& s, StateSamplingMode& out) {
    if (s == "interpolate") {
        out = StateSamplingMode::kInterpolate;
        return true;
    }
    if (s == "latest") {
        out = StateSamplingMode::kLatest;
        return true;
    }
    if (s == "extrapolate") {
        out = StateSamplingMode::kExtrapolate;
        return true;
    }
    if (s == "analytic_only") {
        out = StateSamplingMode::kAnalyticOnly;
        return true;
    }
    return false;
}

bool ParsePositiveDoubleField(const YAML::Node& node,
                              const std::string& file,
                              const std::string& field_path,
                              double& out,
                              std::vector<ConfigDiagnostic>& diags) {
    try {
        double v = node.as<double>();
        if (!std::isfinite(v) || v <= 0.0) {
            AddDiag(diags, SimErrorCode::kInvalidArgument, file, field_path, NodeToString(node), {},
                    field_path + " must be a finite positive number");
            return false;
        }
        out = v;
        return true;
    } catch (const std::exception&) {
        AddDiag(diags, SimErrorCode::kInvalidArgument, file, field_path, NodeToString(node), {},
                field_path + " must be a finite positive number");
        return false;
    }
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
        lower.find("endpoint_only") != std::string::npos ||
        lower == "builtin/kinematic_bicycle" ||
        lower.find("kinematic_bicycle") != std::string::npos ||
        lower.find("14dof") != std::string::npos ||
        lower.find("fmu") != std::string::npos) {
        return true;
    }
    return false;
}

std::string NormalizePathForConfigHash(const std::string& p_str,
                                       const std::string& run_source_file) {
    if (p_str.empty() || p_str.rfind("builtin/", 0) == 0) {
        return p_str;
    }
    std::error_code ec;
    fs::path p(p_str);
    fs::path canon_run_dir;
    if (!run_source_file.empty()) {
        fs::path canon_src = fs::weakly_canonical(fs::path(run_source_file), ec);
        if (!ec) {
            canon_run_dir = canon_src.parent_path();
        }
        ec.clear();
    }
    fs::path resolved;
    if (p.is_absolute()) {
        resolved = fs::weakly_canonical(p, ec);
    } else if (!canon_run_dir.empty() && fs::exists(canon_run_dir / p, ec)) {
        resolved = fs::weakly_canonical(canon_run_dir / p, ec);
    } else if (fs::exists(p, ec)) {
        resolved = fs::weakly_canonical(p, ec);
    } else if (!canon_run_dir.empty()) {
        resolved = (canon_run_dir / p).lexically_normal();
    } else {
        resolved = p.lexically_normal();
    }
    if (!canon_run_dir.empty() && !resolved.empty()) {
        fs::path rel = resolved.lexically_relative(canon_run_dir);
        if (!rel.empty()) {
            return rel.generic_string();
        }
    }
    return resolved.empty() ? p.lexically_normal().generic_string() : resolved.generic_string();
}

__int128 Gcd128Local(__int128 a, __int128 b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) {
        __int128 t = a % b;
        a = b;
        b = t;
    }
    return a == 0 ? 1 : a;
}

// Compute hyperperiod step count lcm(p_step, p_ego, s_period) / p_step, safely capped.
int64_t ComputeCausalHyperperiodSteps(const RationalTime& p_step,
                                      const RationalTime& p_ego,
                                      const RationalTime& s_period,
                                      int64_t max_steps = 256) {
    constexpr __int128 kSafeMulCap = static_cast<__int128>(1) << 60;
    auto lcm_rat = [&](__int128 n1, __int128 d1, __int128 n2, __int128 d2,
                       __int128& out_n, __int128& out_d) -> bool {
        __int128 gn = Gcd128Local(n1, n2);
        __int128 q1 = n1 / gn;
        if (n2 > 0 && q1 > kSafeMulCap / n2) return false;
        __int128 ln = q1 * n2;
        __int128 gd = Gcd128Local(d1, d2);
        __int128 g = Gcd128Local(ln, gd);
        out_n = ln / g;
        out_d = gd / g;
        return true;
    };

    __int128 h_num = p_step.num;
    __int128 h_den = p_step.den;
    if (!lcm_rat(h_num, h_den, p_ego.num, p_ego.den, h_num, h_den)) return max_steps;
    if (!lcm_rat(h_num, h_den, s_period.num, s_period.den, h_num, h_den)) return max_steps;

    if (p_step.den > 0 && h_num > kSafeMulCap / static_cast<__int128>(p_step.den)) {
        return max_steps;
    }
    __int128 steps_num = h_num * static_cast<__int128>(p_step.den);
    __int128 steps_den = h_den * static_cast<__int128>(p_step.num);
    if (steps_den <= 0) return max_steps;
    __int128 steps = steps_num / steps_den;
    if (steps < 1) return 1;
    if (steps > max_steps) return max_steps;
    return static_cast<int64_t>(steps);
}

bool SensorFiresInCausalWindow(const SensorConfig& s,
                               const RationalTime& last_ego_tick,
                               const RationalTime& t_step) {
    if (s.frequency_num <= 0 || s.frequency_den <= 0) return false;
    if (t_step < s.phase) return false;
    if (last_ego_tick < s.phase) {
        return true;
    }
    const RationalTime s_period = RationalTime::FromRateHz(s.frequency_num, s.frequency_den);
    const RationalTime lo = last_ego_tick - s.phase;
    const RationalTime hi = t_step - s.phase;
    const __int128 lo_q = (static_cast<__int128>(lo.num) * static_cast<__int128>(s_period.den)) /
                          (static_cast<__int128>(lo.den) * static_cast<__int128>(s_period.num));
    const __int128 hi_q = (static_cast<__int128>(hi.num) * static_cast<__int128>(s_period.den)) /
                          (static_cast<__int128>(hi.den) * static_cast<__int128>(s_period.num));
    return hi_q > lo_q;
}

}  // namespace

std::string RecomputeConfigHash(EffectiveConfig& cfg) {
    std::ostringstream oss;
    oss << std::setprecision(17);
    const std::string norm_scene = NormalizePathForConfigHash(cfg.run.scene, cfg.run.source_file);
    const std::string norm_resolved_scene =
        NormalizePathForConfigHash(cfg.run.resolved_scene, cfg.run.source_file);
    const std::string norm_map_pkg =
        NormalizePathForConfigHash(cfg.run.map_package, cfg.run.source_file);
    oss << "v=" << cfg.config_version << "\n";
    oss << "run:" << cfg.run.schema_version << "|" << cfg.run.use_case << "|" << norm_scene
        << "|" << norm_resolved_scene << "|" << norm_map_pkg << "|"
        << cfg.run.expected_map_version << "|" << cfg.run.seed << "|"
        << (cfg.run.has_seed ? 1 : 0) << "|" << (cfg.run.strict_calibration ? 1 : 0) << "\n";
    oss << "time:" << static_cast<int>(cfg.run.time.mode) << "|"
        << (cfg.run.time.step_period ? cfg.run.time.step_period->ToString() : "none") << "|"
        << (cfg.run.time.tick_period_auto ? 1 : 0) << "|"
        << (cfg.run.time.tick_period ? cfg.run.time.tick_period->ToString() : "none") << "|"
        << static_cast<int>(cfg.run.time.completion) << "|" << cfg.run.time.step_timeout_ms << "|"
        << (cfg.run.time.strict ? 1 : 0) << "\n";

    oss << "engine:" << cfg.engine.schema_version << "|" << cfg.engine.time_representation << "|"
        << cfg.engine.logical_tick << "|" << (cfg.engine.collision_enabled ? 1 : 0) << "|"
        << static_cast<int>(cfg.engine.state_sampling_mode) << "|"
        << static_cast<int>(cfg.engine.on_unavailable) << "|" << cfg.engine.sensor_backend << "|"
        << (cfg.engine.monitoring_enabled ? 1 : 0) << "|" << cfg.engine.physics_backend << "|"
        << cfg.engine.hil_compute_deadline_ms << "|" << cfg.engine.hil_delivery_deadline_ms << "|"
        << cfg.engine.hil_ack_deadline_ms << "|" << cfg.engine.hil_control_deadline_ms << "|"
        << (cfg.engine.map_streaming_enabled ? 1 : 0) << "\n";

    const auto& ss = cfg.engine.state_sampling;
    oss << "ss:" << static_cast<int>(ss.default_mode) << "|" << ss.interpolation_position << "|"
        << ss.interpolation_orientation << "|" << ss.extrapolation_model << "|"
        << ss.extrapolation_max_horizon_ms << "|" << static_cast<int>(ss.on_unavailable) << "\n";
    std::map<std::string, StateSamplingGroupConfig> sorted_groups(ss.groups.begin(), ss.groups.end());
    for (const auto& [gname, gcfg] : sorted_groups) {
        oss << "ss_grp:" << gname << "|" << (gcfg.has_mode ? static_cast<int>(gcfg.mode) : -1)
            << "|" << (gcfg.has_max_horizon_ms ? gcfg.max_horizon_ms : -1.0);
        std::map<std::string, double> sorted_roles(gcfg.max_horizon_ms_by_role.begin(),
                                                   gcfg.max_horizon_ms_by_role.end());
        for (const auto& [rname, rval] : sorted_roles) {
            oss << "|" << rname << "=" << rval;
        }
        oss << "\n";
    }

    oss << "rig:" << cfg.rig.schema_version << "|" << cfg.rig.ego.id << "|" << cfg.rig.ego.model
        << "|" << cfg.rig.ego.speed_mps << "|" << (cfg.rig.ego.has_speed_mps ? 1 : 0) << "|"
        << cfg.rig.ego.dynamics_rate_num << "/" << cfg.rig.ego.dynamics_rate_den << "|"
        << (cfg.rig.ego.provides_analytic_segments ? 1 : 0) << "|"
        << cfg.rig.ego.calibration_yaml << "|" << cfg.rig.ego.tir_file << "|"
        << cfg.rig.ego.fmu_file << "\n";

    for (const auto& s : cfg.sensors.sensors) {
        oss << "sensor:" << s.id << "|" << static_cast<int>(s.type) << "|" << s.calibration << "|"
            << s.frequency_num << "/" << s.frequency_den << "|" << s.phase.ToString() << "|"
            << static_cast<int>(s.measurement) << "|" << s.fields << "|"
            << static_cast<int>(s.projection) << "|" << s.width << "x" << s.height << "|"
            << static_cast<int>(s.pixel_format) << "|"
            << (s.enable_rolling_shutter ? 1 : 0) << "|" << s.row_readout_time_s << "|"
            << (s.enable_auto_exposure ? 1 : 0) << "|" << s.exposure_ev << "|"
            << (s.camera.enable_rolling_shutter ? 1 : 0) << "|" << s.camera.row_readout_time_s
            << "|" << (s.camera.enable_auto_exposure ? 1 : 0) << "|" << s.camera.exposure_ev << "|"
            << s.rotation_hz << "|" << s.horizontal_fov_deg << "|" << s.output << "\n";
    }
    oss << "map:" << cfg.map_package.map_id << "|" << cfg.map_package.map_version << "\n";

    const std::string canonical = oss.str();
    cfg.config_hash = ComputeBytesSha256Hex(
        reinterpret_cast<const uint8_t*>(canonical.data()), canonical.size());
    return cfg.config_hash;
}

ConfigLoadResult LoadEffectiveConfig(const std::string& run_yaml_path,
                                     const ConfigLoadOptions& options) {
    ConfigLoadResult res;
    std::vector<ConfigDiagnostic>& diags = res.diagnostics;

    // Track visited canonical config paths to prevent reference cycles.
    std::set<std::string> visited_files;

    // -----------------------------------------------------------------------
    // 1. Load & validate run.yaml
    // -----------------------------------------------------------------------
    YAML::Node run_root;
    std::string run_raw;
    if (!LoadYamlFile(run_yaml_path, "run_config", "", run_root, run_raw, diags)) {
        return res;
    }
    visited_files.insert(fs::weakly_canonical(run_yaml_path).string());

    if (!ValidateSchemaVersion(run_root, run_yaml_path, "run", diags)) {
        return res;
    }
    CheckForbiddenSensorTimingKeys(run_root["run"], run_yaml_path, "run", diags);

    const YAML::Node run_node = run_root["run"];
    CheckAllowedKeys(run_node,
                     {"engine_config", "rig_config", "use_case", "scene", "map_package",
                      "expected_map_version", "strict_calibration", "time", "seed", "weather",
                      "hil"},
                     run_yaml_path, "run", diags);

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

    // Resolve non-builtin run.scene relative to run.yaml per docs/operations.md.
    if (run_cfg.scene.rfind("builtin/", 0) == 0) {
        run_cfg.resolved_scene = run_cfg.scene;
    } else if (!run_cfg.scene.empty()) {
        std::string candidate = ResolveRelativeToFile(run_yaml_path, run_cfg.scene);
        std::error_code ec;
        if (fs::exists(candidate, ec)) {
            fs::path canon_cand = fs::weakly_canonical(candidate, ec);
            run_cfg.resolved_scene = ec ? candidate : canon_cand.string();
            fs::path canon_cwd = fs::weakly_canonical(fs::current_path(ec), ec);
            if (!ec) {
                fs::path rel = canon_cand.lexically_relative(canon_cwd);
                if (!rel.empty() && rel.native().rfind("..", 0) != 0) {
                    run_cfg.scene = rel.generic_string();
                } else {
                    run_cfg.scene = candidate;
                }
            }
        } else if (fs::exists(run_cfg.scene, ec)) {
            run_cfg.resolved_scene = fs::weakly_canonical(run_cfg.scene, ec).string();
        } else {
            fs::path canon_cand = fs::weakly_canonical(candidate, ec);
            run_cfg.resolved_scene = ec ? candidate : canon_cand.string();
        }
    }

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

    double run_hil_compute_ms = 0.0;
    double run_hil_delivery_ms = 0.0;
    double run_hil_ack_ms = 0.0;
    double run_hil_control_ms = 0.0;
    if (run_node["hil"]) {
        if (!run_node["hil"].IsMap()) {
            AddDiag(diags, SimErrorCode::kInvalidArgument, run_yaml_path, "run.hil",
                    NodeToString(run_node["hil"]), {}, "run.hil must be a mapping");
        } else {
            const YAML::Node rhil = run_node["hil"];
            CheckAllowedKeys(rhil,
                             {"compute_deadline_ms", "delivery_deadline_ms", "ack_deadline_ms",
                              "control_deadline_ms"},
                             run_yaml_path, "run.hil", diags);
            if (rhil["compute_deadline_ms"]) {
                ParsePositiveDoubleField(rhil["compute_deadline_ms"], run_yaml_path,
                                         "run.hil.compute_deadline_ms", run_hil_compute_ms, diags);
            }
            if (rhil["delivery_deadline_ms"]) {
                ParsePositiveDoubleField(rhil["delivery_deadline_ms"], run_yaml_path,
                                         "run.hil.delivery_deadline_ms", run_hil_delivery_ms, diags);
            }
            if (rhil["ack_deadline_ms"]) {
                ParsePositiveDoubleField(rhil["ack_deadline_ms"], run_yaml_path,
                                         "run.hil.ack_deadline_ms", run_hil_ack_ms, diags);
            }
            if (rhil["control_deadline_ms"]) {
                ParsePositiveDoubleField(rhil["control_deadline_ms"], run_yaml_path,
                                         "run.hil.control_deadline_ms", run_hil_control_ms, diags);
            }
        }
    }

    // Parse & validate run.time
    if (!run_node["time"] || !run_node["time"].IsMap()) {
        AddDiag(diags, SimErrorCode::kTimeModeConflict, run_yaml_path, "run.time", "<missing>", {},
                "Missing required run.time mapping");
    } else {
        const YAML::Node time_node = run_node["time"];
        CheckAllowedKeys(time_node,
                         {"mode", "step_period", "tick_period", "completion", "step_timeout_ms",
                          "strict", "hil_compute_deadline_ms", "hil_delivery_deadline_ms",
                          "hil_ack_deadline_ms", "hil_control_deadline_ms"},
                         run_yaml_path, "run.time", diags);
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

        if (time_node["hil_compute_deadline_ms"]) {
            ParsePositiveDoubleField(time_node["hil_compute_deadline_ms"], run_yaml_path,
                                     "run.time.hil_compute_deadline_ms", run_hil_compute_ms, diags);
        }
        if (time_node["hil_delivery_deadline_ms"]) {
            ParsePositiveDoubleField(time_node["hil_delivery_deadline_ms"], run_yaml_path,
                                     "run.time.hil_delivery_deadline_ms", run_hil_delivery_ms, diags);
        }
        if (time_node["hil_ack_deadline_ms"]) {
            ParsePositiveDoubleField(time_node["hil_ack_deadline_ms"], run_yaml_path,
                                     "run.time.hil_ack_deadline_ms", run_hil_ack_ms, diags);
        }
        if (time_node["hil_control_deadline_ms"]) {
            ParsePositiveDoubleField(time_node["hil_control_deadline_ms"], run_yaml_path,
                                     "run.time.hil_control_deadline_ms", run_hil_control_ms, diags);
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
                if (ValidateSchemaVersion(eng_root, run_cfg.resolved_engine_config, "engine", diags)) {
                    engine_loaded = true;
                    const YAML::Node eng = eng_root["engine"];
                    CheckForbiddenSensorTimingKeys(eng, run_cfg.resolved_engine_config, "engine", diags);
                    CheckAllowedKeys(eng,
                                     {"scheduler", "simulation", "sensor_backend", "monitoring",
                                      "physics", "physics_backend", "hil",
                                      "hil_compute_deadline_ms", "hil_delivery_deadline_ms",
                                      "hil_ack_deadline_ms", "hil_control_deadline_ms",
                                      "streaming", "map_streaming_enabled"},
                                     run_cfg.resolved_engine_config, "engine", diags);

                    EngineConfig& ec = res.config.engine;
                    ec.schema_version = 1;
                    ec.source_file = run_cfg.resolved_engine_config;
                    if (eng["scheduler"]) {
                        if (!eng["scheduler"].IsMap()) {
                            AddDiag(diags, SimErrorCode::kInvalidArgument, ec.source_file,
                                    "engine.scheduler", NodeToString(eng["scheduler"]), {},
                                    "engine.scheduler must be a mapping");
                        } else {
                            CheckAllowedKeys(eng["scheduler"],
                                             {"time_representation", "logical_tick"},
                                             ec.source_file, "engine.scheduler", diags);
                            if (eng["scheduler"]["time_representation"]) {
                                ec.time_representation =
                                    eng["scheduler"]["time_representation"].as<std::string>();
                            }
                            if (eng["scheduler"]["logical_tick"]) {
                                ec.logical_tick = eng["scheduler"]["logical_tick"].as<std::string>();
                            }
                        }
                    }
                    if (eng["physics"]) {
                        if (!eng["physics"].IsMap()) {
                            AddDiag(diags, SimErrorCode::kInvalidArgument, ec.source_file,
                                    "engine.physics", NodeToString(eng["physics"]), {},
                                    "engine.physics must be a mapping");
                        } else {
                            CheckAllowedKeys(eng["physics"], {"backend"}, ec.source_file,
                                             "engine.physics", diags);
                            if (eng["physics"]["backend"]) {
                                ec.physics_backend = eng["physics"]["backend"].as<std::string>();
                            }
                        }
                    }
                    if (eng["physics_backend"]) {
                        ec.physics_backend = eng["physics_backend"].as<std::string>();
                    }
                    if (eng["streaming"]) {
                        if (!eng["streaming"].IsMap()) {
                            AddDiag(diags, SimErrorCode::kInvalidArgument, ec.source_file,
                                    "engine.streaming", NodeToString(eng["streaming"]), {},
                                    "engine.streaming must be a mapping");
                        } else {
                            CheckAllowedKeys(eng["streaming"], {"enabled"}, ec.source_file,
                                             "engine.streaming", diags);
                            if (eng["streaming"]["enabled"]) {
                                ec.map_streaming_enabled = eng["streaming"]["enabled"].as<bool>();
                            }
                        }
                    }
                    if (eng["map_streaming_enabled"]) {
                        ec.map_streaming_enabled = eng["map_streaming_enabled"].as<bool>();
                    }
                    if (eng["hil"]) {
                        if (!eng["hil"].IsMap()) {
                            AddDiag(diags, SimErrorCode::kInvalidArgument, ec.source_file,
                                    "engine.hil", NodeToString(eng["hil"]), {},
                                    "engine.hil must be a mapping");
                        } else {
                            const auto& ehil = eng["hil"];
                            CheckAllowedKeys(ehil,
                                             {"compute_deadline_ms", "delivery_deadline_ms",
                                              "ack_deadline_ms", "control_deadline_ms"},
                                             ec.source_file, "engine.hil", diags);
                            if (ehil["compute_deadline_ms"]) {
                                ParsePositiveDoubleField(ehil["compute_deadline_ms"], ec.source_file,
                                                         "engine.hil.compute_deadline_ms",
                                                         ec.hil_compute_deadline_ms, diags);
                            }
                            if (ehil["delivery_deadline_ms"]) {
                                ParsePositiveDoubleField(ehil["delivery_deadline_ms"], ec.source_file,
                                                         "engine.hil.delivery_deadline_ms",
                                                         ec.hil_delivery_deadline_ms, diags);
                            }
                            if (ehil["ack_deadline_ms"]) {
                                ParsePositiveDoubleField(ehil["ack_deadline_ms"], ec.source_file,
                                                         "engine.hil.ack_deadline_ms",
                                                         ec.hil_ack_deadline_ms, diags);
                            }
                            if (ehil["control_deadline_ms"]) {
                                ParsePositiveDoubleField(ehil["control_deadline_ms"], ec.source_file,
                                                         "engine.hil.control_deadline_ms",
                                                         ec.hil_control_deadline_ms, diags);
                            }
                        }
                    }
                    if (eng["hil_compute_deadline_ms"]) {
                        ParsePositiveDoubleField(eng["hil_compute_deadline_ms"], ec.source_file,
                                                 "engine.hil_compute_deadline_ms",
                                                 ec.hil_compute_deadline_ms, diags);
                    }
                    if (eng["hil_delivery_deadline_ms"]) {
                        ParsePositiveDoubleField(eng["hil_delivery_deadline_ms"], ec.source_file,
                                                 "engine.hil_delivery_deadline_ms",
                                                 ec.hil_delivery_deadline_ms, diags);
                    }
                    if (eng["hil_ack_deadline_ms"]) {
                        ParsePositiveDoubleField(eng["hil_ack_deadline_ms"], ec.source_file,
                                                 "engine.hil_ack_deadline_ms",
                                                 ec.hil_ack_deadline_ms, diags);
                    }
                    if (eng["hil_control_deadline_ms"]) {
                        ParsePositiveDoubleField(eng["hil_control_deadline_ms"], ec.source_file,
                                                 "engine.hil_control_deadline_ms",
                                                 ec.hil_control_deadline_ms, diags);
                    }
                    // Apply any run.yaml HIL deadline overrides on top of engine.yaml defaults.
                    if (run_hil_compute_ms > 0.0) ec.hil_compute_deadline_ms = run_hil_compute_ms;
                    if (run_hil_delivery_ms > 0.0) ec.hil_delivery_deadline_ms = run_hil_delivery_ms;
                    if (run_hil_ack_ms > 0.0) ec.hil_ack_deadline_ms = run_hil_ack_ms;
                    if (run_hil_control_ms > 0.0) ec.hil_control_deadline_ms = run_hil_control_ms;

                    if (eng["simulation"] && !eng["simulation"].IsMap()) {
                        AddDiag(diags, SimErrorCode::kInvalidArgument, ec.source_file,
                                "engine.simulation", NodeToString(eng["simulation"]), {},
                                "engine.simulation must be a mapping");
                    } else if (eng["simulation"]) {
                        const auto& sim = eng["simulation"];
                        CheckAllowedKeys(sim, {"collision", "state_sampling", "physics_backend"},
                                         ec.source_file, "engine.simulation", diags);
                        if (sim["collision"]) {
                            ec.collision_enabled = sim["collision"].as<bool>();
                        }
                        if (sim["physics_backend"]) {
                            ec.physics_backend = sim["physics_backend"].as<std::string>();
                        }
                        if (sim["state_sampling"] && !sim["state_sampling"].IsMap()) {
                            AddDiag(diags, SimErrorCode::kInvalidArgument, ec.source_file,
                                    "engine.simulation.state_sampling",
                                    NodeToString(sim["state_sampling"]), {},
                                    "engine.simulation.state_sampling must be a mapping");
                        } else if (sim["state_sampling"]) {
                            const auto& ss = sim["state_sampling"];
                            CheckAllowedKeys(ss,
                                             {"default_mode", "interpolation", "extrapolation",
                                              "groups", "on_unavailable"},
                                             ec.source_file, "engine.simulation.state_sampling",
                                             diags);
                            if (ss["default_mode"]) {
                                std::string dm = ss["default_mode"].as<std::string>();
                                StateSamplingMode parsed_mode = StateSamplingMode::kInterpolate;
                                if (ParseStateSamplingModeStr(dm, parsed_mode)) {
                                    ec.state_sampling_mode = parsed_mode;
                                    ec.state_sampling.default_mode = parsed_mode;
                                } else {
                                    AddDiag(diags, SimErrorCode::kInvalidArgument,
                                            ec.source_file,
                                            "engine.simulation.state_sampling.default_mode",
                                            dm, {}, "Unknown state_sampling.default_mode: " + dm);
                                }
                            }
                            if (ss["interpolation"]) {
                                if (!ss["interpolation"].IsMap()) {
                                    AddDiag(diags, SimErrorCode::kInvalidArgument, ec.source_file,
                                            "engine.simulation.state_sampling.interpolation",
                                            NodeToString(ss["interpolation"]), {},
                                            "state_sampling.interpolation must be a mapping");
                                } else {
                                    const auto& interp = ss["interpolation"];
                                    CheckAllowedKeys(interp, {"position", "orientation"},
                                                     ec.source_file,
                                                     "engine.simulation.state_sampling.interpolation",
                                                     diags);
                                    if (interp["position"]) {
                                        std::string pos = interp["position"].as<std::string>();
                                        if (pos == "linear" || pos == "hermite") {
                                            ec.state_sampling.interpolation_position = pos;
                                        } else {
                                            AddDiag(diags, SimErrorCode::kInvalidArgument,
                                                    ec.source_file,
                                                    "engine.simulation.state_sampling.interpolation.position",
                                                    pos, {},
                                                    "Unsupported interpolation.position: " + pos);
                                        }
                                    }
                                    if (interp["orientation"]) {
                                        std::string ori = interp["orientation"].as<std::string>();
                                        if (ori == "slerp") {
                                            ec.state_sampling.interpolation_orientation = ori;
                                        } else {
                                            AddDiag(diags, SimErrorCode::kInvalidArgument,
                                                    ec.source_file,
                                                    "engine.simulation.state_sampling.interpolation.orientation",
                                                    ori, {},
                                                    "Unsupported interpolation.orientation: " + ori);
                                        }
                                    }
                                }
                            }
                            if (ss["extrapolation"]) {
                                if (!ss["extrapolation"].IsMap()) {
                                    AddDiag(diags, SimErrorCode::kInvalidArgument, ec.source_file,
                                            "engine.simulation.state_sampling.extrapolation",
                                            NodeToString(ss["extrapolation"]), {},
                                            "state_sampling.extrapolation must be a mapping");
                                } else {
                                    const auto& extrap = ss["extrapolation"];
                                    CheckAllowedKeys(extrap, {"model", "max_horizon_ms"},
                                                     ec.source_file,
                                                     "engine.simulation.state_sampling.extrapolation",
                                                     diags);
                                    if (extrap["model"]) {
                                        std::string em = extrap["model"].as<std::string>();
                                        if (em == "constant_velocity" ||
                                            em == "constant_acceleration") {
                                            ec.state_sampling.extrapolation_model = em;
                                        } else {
                                            AddDiag(diags, SimErrorCode::kInvalidArgument,
                                                    ec.source_file,
                                                    "engine.simulation.state_sampling.extrapolation.model",
                                                    em, {},
                                                    "Unsupported extrapolation.model: " + em);
                                        }
                                    }
                                    if (extrap["max_horizon_ms"]) {
                                        ParsePositiveDoubleField(
                                            extrap["max_horizon_ms"], ec.source_file,
                                            "engine.simulation.state_sampling.extrapolation.max_horizon_ms",
                                            ec.state_sampling.extrapolation_max_horizon_ms, diags);
                                    }
                                }
                            }
                            if (ss["groups"]) {
                                if (!ss["groups"].IsMap()) {
                                    AddDiag(diags, SimErrorCode::kInvalidArgument, ec.source_file,
                                            "engine.simulation.state_sampling.groups",
                                            NodeToString(ss["groups"]), {},
                                            "state_sampling.groups must be a mapping");
                                } else {
                                    for (const auto& gkv : ss["groups"]) {
                                        std::string gname = gkv.first.as<std::string>();
                                        const YAML::Node gnode = gkv.second;
                                        std::string gpath =
                                            "engine.simulation.state_sampling.groups." + gname;
                                        if (!gnode.IsMap()) {
                                            AddDiag(diags, SimErrorCode::kInvalidArgument,
                                                    ec.source_file, gpath, NodeToString(gnode), {},
                                                    "state_sampling group must be a mapping");
                                            continue;
                                        }
                                        CheckAllowedKeys(gnode,
                                                         {"mode", "max_horizon_ms",
                                                          "max_horizon_ms_by_role"},
                                                         ec.source_file, gpath, diags);
                                        StateSamplingGroupConfig gcfg;
                                        if (gnode["mode"]) {
                                            std::string gm = gnode["mode"].as<std::string>();
                                            StateSamplingMode parsed_gm =
                                                StateSamplingMode::kInterpolate;
                                            if (ParseStateSamplingModeStr(gm, parsed_gm)) {
                                                gcfg.mode = parsed_gm;
                                                gcfg.has_mode = true;
                                            } else {
                                                AddDiag(diags, SimErrorCode::kInvalidArgument,
                                                        ec.source_file, gpath + ".mode", gm, {},
                                                        "Unknown group state_sampling mode: " + gm);
                                            }
                                        }
                                        if (gnode["max_horizon_ms"]) {
                                            if (ParsePositiveDoubleField(
                                                    gnode["max_horizon_ms"], ec.source_file,
                                                    gpath + ".max_horizon_ms",
                                                    gcfg.max_horizon_ms, diags)) {
                                                gcfg.has_max_horizon_ms = true;
                                            }
                                        }
                                        if (gnode["max_horizon_ms_by_role"]) {
                                            if (!gnode["max_horizon_ms_by_role"].IsMap()) {
                                                AddDiag(diags, SimErrorCode::kInvalidArgument,
                                                        ec.source_file,
                                                        gpath + ".max_horizon_ms_by_role",
                                                        NodeToString(gnode["max_horizon_ms_by_role"]),
                                                        {},
                                                        "max_horizon_ms_by_role must be a mapping");
                                            } else {
                                                for (const auto& rkv :
                                                     gnode["max_horizon_ms_by_role"]) {
                                                    std::string role = rkv.first.as<std::string>();
                                                    double h_ms = 0.0;
                                                    if (ParsePositiveDoubleField(
                                                            rkv.second, ec.source_file,
                                                            gpath + ".max_horizon_ms_by_role." +
                                                                role,
                                                            h_ms, diags)) {
                                                        gcfg.max_horizon_ms_by_role[role] = h_ms;
                                                    }
                                                }
                                            }
                                        }
                                        ec.state_sampling.groups[gname] = std::move(gcfg);
                                    }
                                }
                            }
                            if (ss["on_unavailable"]) {
                                std::string ou = ss["on_unavailable"].as<std::string>();
                                if (ou == "report_invalid") {
                                    ec.on_unavailable = OnUnavailablePolicy::kReportInvalid;
                                    ec.state_sampling.on_unavailable = ec.on_unavailable;
                                } else if (ou == "hold_last") {
                                    ec.on_unavailable = OnUnavailablePolicy::kHoldLast;
                                    ec.state_sampling.on_unavailable = ec.on_unavailable;
                                } else if (ou == "error") {
                                    ec.on_unavailable = OnUnavailablePolicy::kError;
                                    ec.state_sampling.on_unavailable = ec.on_unavailable;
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
                    if (eng["monitoring"] && !eng["monitoring"].IsMap()) {
                        AddDiag(diags, SimErrorCode::kInvalidArgument, ec.source_file,
                                "engine.monitoring", NodeToString(eng["monitoring"]), {},
                                "engine.monitoring must be a mapping");
                    } else if (eng["monitoring"]) {
                        CheckAllowedKeys(eng["monitoring"], {"enabled"}, ec.source_file,
                                         "engine.monitoring", diags);
                        if (eng["monitoring"]["enabled"]) {
                            ec.monitoring_enabled = eng["monitoring"]["enabled"].as<bool>();
                        }
                    }

                    // Cross-check: mock sensor_backend is forbidden in formal HIL runs.
                    if (ToLower(run_cfg.use_case) == "hil" && ToLower(ec.sensor_backend) == "mock") {
                        AddDiag(diags, SimErrorCode::kInvalidArgument, ec.source_file,
                                "engine.sensor_backend", ec.sensor_backend,
                                {"run.use_case"},
                                "mock sensor_backend is forbidden when run.use_case is 'hil'");
                    }

                    // Cross-check: strict real_time mode requires explicit positive HIL deadlines
                    // (docs/operations.md & docs/hil-architecture.md).
                    if (run_cfg.time.mode == SteppingMode::kRealTime && run_cfg.time.strict) {
                        const bool deadlines_ok =
                            ec.hil_compute_deadline_ms > 0.0 &&
                            ec.hil_delivery_deadline_ms > 0.0 &&
                            ec.hil_ack_deadline_ms > 0.0 &&
                            ec.hil_control_deadline_ms > 0.0;
                        if (!deadlines_ok) {
                            AddDiag(
                                diags, SimErrorCode::kTimeModeConflict, run_yaml_path,
                                "run.time.strict", "true",
                                {"run.time.mode", "engine.hil_compute_deadline_ms",
                                 "engine.hil_delivery_deadline_ms", "engine.hil_ack_deadline_ms",
                                 "engine.hil_control_deadline_ms"},
                                "real_time mode with strict: true requires positive "
                                "hil_compute_deadline_ms, hil_delivery_deadline_ms, "
                                "hil_ack_deadline_ms, and hil_control_deadline_ms budgets");
                        }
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
                if (ValidateSchemaVersion(rig_root, run_cfg.resolved_rig_config, "rig", diags)) {
                    rig_loaded = true;
                    const YAML::Node rig = rig_root["rig"];
                    CheckForbiddenSensorTimingKeys(rig, run_cfg.resolved_rig_config, "rig", diags);
                    CheckAllowedKeys(rig, {"ego", "sensor_config"}, run_cfg.resolved_rig_config,
                                     "rig", diags);

                    RigConfig& rc = res.config.rig;
                    rc.schema_version = 1;
                    rc.source_file = run_cfg.resolved_rig_config;

                    if (!rig["ego"] || !rig["ego"].IsMap()) {
                        AddDiag(diags, SimErrorCode::kInvalidArgument, rc.source_file, "rig.ego",
                                "<missing>", {}, "Missing required rig.ego mapping");
                    } else {
                        const YAML::Node ego = rig["ego"];
                        CheckAllowedKeys(ego,
                                         {"id", "model", "speed_mps", "dynamics_hz",
                                          "analytic_segments", "provides_analytic_segments",
                                          "continuous_query", "calibration_yaml", "tir_file",
                                          "fmu_file"},
                                         rc.source_file, "rig.ego", diags);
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

                        if (ego["calibration_yaml"] && ego["calibration_yaml"].IsScalar()) {
                            rc.ego.calibration_yaml = ego["calibration_yaml"].as<std::string>();
                        }
                        if (ego["tir_file"] && ego["tir_file"].IsScalar()) {
                            rc.ego.tir_file = ego["tir_file"].as<std::string>();
                        }
                        if (ego["fmu_file"] && ego["fmu_file"].IsScalar()) {
                            rc.ego.fmu_file = ego["fmu_file"].as<std::string>();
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
                        bool known_type = false;
                        if (require_str(snode, "type", sc.source_file, spath + ".type",
                                        SimErrorCode::kInvalidArgument, type_str)) {
                            if (type_str == "chassis") { cfg.type = SensorType::kChassis; known_type = true; }
                            else if (type_str == "camera") { cfg.type = SensorType::kCamera; known_type = true; }
                            else if (type_str == "lidar") { cfg.type = SensorType::kLidar; known_type = true; }
                            else if (type_str == "radar") { cfg.type = SensorType::kRadar; known_type = true; }
                            else if (type_str == "ultrasonic" || type_str == "uss") {
                                cfg.type = SensorType::kUltrasonic;
                                known_type = true;
                            }
                            else if (type_str == "imu") { cfg.type = SensorType::kImu; known_type = true; }
                            else if (type_str == "gnss") { cfg.type = SensorType::kGnss; known_type = true; }
                            else {
                                AddDiag(diags, SimErrorCode::kInvalidArgument, sc.source_file,
                                        spath + ".type", type_str, {},
                                        "Unsupported sensor type: " + type_str);
                            }
                        }

                        // Reject unknown sensor-level keys based on sensor type.
                        if (known_type) {
                            std::set<std::string> allowed_sensor_keys = {
                                "type", "frequency_hz", "phase_s", "measurement", "calibration"};
                            if (cfg.type == SensorType::kChassis) {
                                allowed_sensor_keys.insert("fields");
                            } else if (cfg.type == SensorType::kCamera) {
                                allowed_sensor_keys.insert(
                                    {"projection", "width", "height", "pixel_format",
                                     "enable_rolling_shutter", "row_readout_time_s",
                                     "enable_auto_exposure", "exposure_ev"});
                            } else if (cfg.type == SensorType::kLidar) {
                                allowed_sensor_keys.insert(
                                    {"rotation_hz", "horizontal_fov_deg", "output"});
                            } else {
                                allowed_sensor_keys.insert("output");
                            }
                            CheckAllowedKeys(snode, allowed_sensor_keys, sc.source_file, spath,
                                             diags);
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

                            // Optional rolling shutter & exposure controls
                            if (snode["enable_rolling_shutter"]) {
                                cfg.enable_rolling_shutter =
                                    snode["enable_rolling_shutter"].as<bool>();
                                cfg.camera.enable_rolling_shutter = cfg.enable_rolling_shutter;
                            }
                            if (snode["row_readout_time_s"]) {
                                try {
                                    double rt = snode["row_readout_time_s"].as<double>();
                                    if (!std::isfinite(rt) || rt < 0.0) {
                                        AddDiag(diags, SimErrorCode::kInvalidArgument,
                                                sc.source_file, spath + ".row_readout_time_s",
                                                NodeToString(snode["row_readout_time_s"]), {},
                                                "row_readout_time_s must be finite and >= 0");
                                    } else {
                                        cfg.row_readout_time_s = rt;
                                        cfg.camera.row_readout_time_s = rt;
                                    }
                                } catch (const std::exception&) {
                                    AddDiag(diags, SimErrorCode::kInvalidArgument, sc.source_file,
                                            spath + ".row_readout_time_s",
                                            NodeToString(snode["row_readout_time_s"]), {},
                                            "row_readout_time_s must be numeric");
                                }
                            }
                            if (snode["enable_auto_exposure"]) {
                                cfg.enable_auto_exposure = snode["enable_auto_exposure"].as<bool>();
                                cfg.camera.enable_auto_exposure = cfg.enable_auto_exposure;
                            }
                            if (snode["exposure_ev"]) {
                                try {
                                    double ev = snode["exposure_ev"].as<double>();
                                    if (!std::isfinite(ev)) {
                                        AddDiag(diags, SimErrorCode::kInvalidArgument,
                                                sc.source_file, spath + ".exposure_ev",
                                                NodeToString(snode["exposure_ev"]), {},
                                                "exposure_ev must be finite");
                                    } else {
                                        cfg.exposure_ev = ev;
                                        cfg.camera.exposure_ev = ev;
                                    }
                                } catch (const std::exception&) {
                                    AddDiag(diags, SimErrorCode::kInvalidArgument, sc.source_file,
                                            spath + ".exposure_ev",
                                            NodeToString(snode["exposure_ev"]), {},
                                            "exposure_ev must be numeric");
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
    // and state_sampling.default_mode == interpolate, reject when an actual sensor sample
    // timestamp falls strictly in (last_ego_tick, p_step] requiring a future ego state
    // beyond the step boundary -> CAUSAL_DEPENDENCY!
    if (engine_loaded && rig_loaded && sensors_loaded &&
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
                // Check across multi-step boundaries m = 1..M up to the rational hyperperiod
                // lcm(p_step, p_ego, s_period) / p_step (safely capped at 256 steps) to detect
                // any sensor whose fire time falls strictly inside (last_ego_tick(m), m * p_step].
                constexpr int64_t kMaxCausalSteps = 256;
                int64_t max_steps = 1;
                for (const auto& s : res.config.sensors.sensors) {
                    if (s.frequency_num <= 0 || s.frequency_den <= 0) continue;
                    RationalTime s_period =
                        RationalTime::FromRateHz(s.frequency_num, s.frequency_den);
                    max_steps = std::max(
                        max_steps,
                        ComputeCausalHyperperiodSteps(p_step, p_ego, s_period, kMaxCausalSteps));
                }

                int64_t failing_step = 0;
                RationalTime failing_t_step{};
                RationalTime failing_future_tick{};
                std::vector<std::string> offending_sensor_deps;

                for (int64_t m = 1; m <= max_steps; ++m) {
                    __int128 m_numer = static_cast<__int128>(m) * numer;
                    if ((m_numer % denom) == 0) {
                        continue;  // Step m boundary aligns exactly with an ego dynamics tick.
                    }
                    int64_t k = static_cast<int64_t>(m_numer / denom);
                    RationalTime t_step = p_step * m;
                    RationalTime last_ego_tick = p_ego * k;

                    for (const auto& s : res.config.sensors.sensors) {
                        if (SensorFiresInCausalWindow(s, last_ego_tick, t_step)) {
                            offending_sensor_deps.push_back("sensors." + s.id + ".frequency_hz");
                        }
                    }

                    if (!offending_sensor_deps.empty()) {
                        failing_step = m;
                        failing_t_step = t_step;
                        failing_future_tick = p_ego * (k + 1);
                        break;
                    }
                }

                if (!offending_sensor_deps.empty()) {
                    std::vector<std::string> deps = {
                        "rig.ego.model",
                        "rig.ego.dynamics_hz",
                        boundary_field,
                        "engine.simulation.state_sampling.default_mode",
                    };
                    deps.insert(deps.end(), offending_sensor_deps.begin(),
                                offending_sensor_deps.end());

                    std::ostringstream oss;
                    oss << "CAUSAL_DEPENDENCY: discrete-endpoint ego model '"
                        << res.config.rig.ego.model << "' (" << res.config.rig.ego.dynamics_hz
                        << " Hz) with state_sampling.default_mode='interpolate' cannot interpolate "
                        << "at step " << failing_step << " boundary "
                        << (failing_t_step.ToSecondsDouble() * 1000.0)
                        << " ms because required future ego state at "
                        << (failing_future_tick.ToSecondsDouble() * 1000.0)
                        << " ms is unavailable before step " << failing_step << " completes";

                    AddDiag(diags, SimErrorCode::kCausalDependency,
                            res.config.rig.source_file, "rig.ego.model",
                            res.config.rig.ego.model, std::move(deps), oss.str());
                }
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
        RecomputeConfigHash(res.config);
        res.config.frozen = true;
        res.ok = true;
    }

    return res;
}

}  // namespace gs
