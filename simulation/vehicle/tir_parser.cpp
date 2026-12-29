#include "simulation/vehicle/tir_parser.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <sstream>
#include <unordered_map>

namespace gs {

namespace {

std::string Trim(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    return s.substr(start, end - start);
}

std::string ToUpper(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
    return s;
}

std::string Unquote(std::string s) {
    s = Trim(s);
    if (s.size() >= 2 &&
        ((s.front() == '\'' && s.back() == '\'') || (s.front() == '"' && s.back() == '"'))) {
        return s.substr(1, s.size() - 2);
    }
    return s;
}

std::string StripComments(const std::string& line) {
    bool in_single = false;
    bool in_double = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (c == '\'' && !in_double) {
            in_single = !in_single;
        } else if (c == '"' && !in_single) {
            in_double = !in_double;
        } else if (!in_single && !in_double && (c == '$' || c == '!')) {
            return line.substr(0, i);
        }
    }
    return line;
}

bool ParseFloatStrict(const std::string& raw, float* out) {
    std::string s = Trim(raw);
    if (s.empty()) return false;
    // Handle Fortran 'D'/'d' exponent notation if present in legacy .tir files.
    for (char& c : s) {
        if (c == 'D' || c == 'd') c = 'e';
    }
    char* end_ptr = nullptr;
    double val = std::strtod(s.c_str(), &end_ptr);
    if (end_ptr == s.c_str() || !std::isfinite(val)) {
        return false;
    }
    while (*end_ptr != '\0' && std::isspace(static_cast<unsigned char>(*end_ptr))) {
        ++end_ptr;
    }
    if (*end_ptr != '\0') return false;
    *out = static_cast<float>(val);
    return true;
}

inline float Signum(float x) {
    return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f);
}

}  // namespace

bool PacejkaTirParams::Validate(std::string* err_out) const {
    if (!(unloaded_radius_m > 0.05f && unloaded_radius_m < 2.0f)) {
        if (err_out) *err_out = "Invalid UNLOADED_RADIUS in .tir (must be in (0.05, 2.0) m)";
        return false;
    }
    if (!(fnomin_n > 100.0f && fnomin_n < 1e6f)) {
        if (err_out) *err_out = "Invalid FNOMIN in .tir (must be in (100, 1e6) N)";
        return false;
    }
    if (!(vertical_stiffness_npm > 1000.0f)) {
        if (err_out) *err_out = "Invalid VERTICAL_STIFFNESS in .tir (must be > 1000 N/m)";
        return false;
    }
    if (!(pcx1 > 0.1f && pdx1 > 0.1f && pcy1 > 0.1f && pdy1 > 0.1f)) {
        if (err_out) {
            *err_out = "Invalid Pacejka shape/peak coefficients (PCX1, PDX1, PCY1, PDY1 must be > 0.1)";
        }
        return false;
    }
    if (!(lfzo > 0.0f && lmux > 0.0f && lmuy > 0.0f)) {
        if (err_out) *err_out = "Invalid Pacejka scaling factors (LFZO, LMUX, LMUY must be > 0)";
        return false;
    }
    return true;
}

PacejkaTirParams PacejkaTirParams::DefaultPassengerSedan() {
    return PacejkaTirParams{};
}

bool TirTireParser::ParseFile(const std::string& file_path,
                              PacejkaTirParams* out,
                              std::string* err_out) {
    if (!out) {
        if (err_out) *err_out = "Null PacejkaTirParams output pointer";
        return false;
    }
    std::ifstream ifs(file_path);
    if (!ifs.is_open()) {
        if (err_out) *err_out = "Unable to open .tir file: " + file_path;
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ParseString(ss.str(), out, err_out);
}

bool TirTireParser::ParseString(const std::string& content,
                                PacejkaTirParams* out,
                                std::string* err_out) {
    if (!out) {
        if (err_out) *err_out = "Null PacejkaTirParams output pointer";
        return false;
    }

    PacejkaTirParams params = PacejkaTirParams::DefaultPassengerSedan();

    // Map known float parameter keys directly to member pointers.
    const std::unordered_map<std::string, float*> float_fields = {
        // [DIMENSION]
        {"UNLOADED_RADIUS", &params.unloaded_radius_m},
        {"WIDTH", &params.width_m},
        {"ASPECT_RATIO", &params.aspect_ratio},
        {"RIM_RADIUS", &params.rim_radius_m},
        // [VERTICAL]
        {"FNOMIN", &params.fnomin_n},
        {"VERTICAL_STIFFNESS", &params.vertical_stiffness_npm},
        {"VERTICAL_DAMPING", &params.vertical_damping_nspm},
        {"BREFF", &params.breff},
        {"DREFF", &params.dreff},
        {"FREFF", &params.freff},
        // [LONGITUDINAL_COEFFICIENTS]
        {"PCX1", &params.pcx1},
        {"PDX1", &params.pdx1},
        {"PDX2", &params.pdx2},
        {"PDX3", &params.pdx3},
        {"PEX1", &params.pex1},
        {"PEX2", &params.pex2},
        {"PEX3", &params.pex3},
        {"PEX4", &params.pex4},
        {"PKX1", &params.pkx1},
        {"PKX2", &params.pkx2},
        {"PKX3", &params.pkx3},
        {"PHX1", &params.phx1},
        {"PHX2", &params.phx2},
        {"PVX1", &params.pvx1},
        {"PVX2", &params.pvx2},
        {"RBX1", &params.rbx1},
        {"RBX2", &params.rbx2},
        {"RCX1", &params.rcx1},
        {"REX1", &params.rex1},
        {"REX2", &params.rex2},
        {"RHX1", &params.rhx1},
        // [LATERAL_COEFFICIENTS]
        {"PCY1", &params.pcy1},
        {"PDY1", &params.pdy1},
        {"PDY2", &params.pdy2},
        {"PDY3", &params.pdy3},
        {"PEY1", &params.pey1},
        {"PEY2", &params.pey2},
        {"PEY3", &params.pey3},
        {"PEY4", &params.pey4},
        {"PKY1", &params.pky1},
        {"PKY2", &params.pky2},
        {"PKY3", &params.pky3},
        {"PHY1", &params.phy1},
        {"PHY2", &params.phy2},
        {"PHY3", &params.phy3},
        {"PVY1", &params.pvy1},
        {"PVY2", &params.pvy2},
        {"PVY3", &params.pvy3},
        {"PVY4", &params.pvy4},
        {"RBY1", &params.rby1},
        {"RBY2", &params.rby2},
        {"RBY3", &params.rby3},
        {"RCY1", &params.rcy1},
        {"REY1", &params.rey1},
        {"REY2", &params.rey2},
        {"RHY1", &params.rhy1},
        {"RHY2", &params.rhy2},
        // [ALIGNING_COEFFICIENTS]
        {"QBZ1", &params.qbz1},
        {"QBZ2", &params.qbz2},
        {"QCZ1", &params.qcz1},
        {"QDZ1", &params.qdz1},
        {"QDZ2", &params.qdz2},
        {"QEZ1", &params.qez1},
        // [SCALING_COEFFICIENTS]
        {"LFZO", &params.lfzo},
        {"LCX", &params.lcx},
        {"LMUX", &params.lmux},
        {"LEX", &params.lex},
        {"LKX", &params.lkx},
        {"LHX", &params.lhx},
        {"LVX", &params.lvx},
        {"LCY", &params.lcy},
        {"LMUY", &params.lmuy},
        {"LEY", &params.ley},
        {"LKY", &params.lky},
        {"LHY", &params.lhy},
        {"LVY", &params.lvy},
        {"LTR", &params.ltr},
        {"LXAL", &params.lxal},
        {"LYKA", &params.lyka},
        {"LMY", &params.lmy},
        // [ROLLING_COEFFICIENTS]
        {"QSY1", &params.qsy1},
        {"QSY2", &params.qsy2},
        {"QSY3", &params.qsy3},
        {"QSY4", &params.qsy4},
    };

    std::istringstream iss(content);
    std::string line;
    std::string current_section;
    size_t line_no = 0;
    size_t parsed_keys = 0;

    while (std::getline(iss, line)) {
        ++line_no;
        std::string clean = Trim(StripComments(line));
        if (clean.empty()) continue;

        if (clean.front() == '[' && clean.back() == ']') {
            current_section = ToUpper(Trim(clean.substr(1, clean.size() - 2)));
            continue;
        }

        size_t eq = clean.find('=');
        if (eq == std::string::npos) continue;

        std::string key = ToUpper(Trim(clean.substr(0, eq)));
        std::string val = Trim(clean.substr(eq + 1));
        if (key.empty() || val.empty()) continue;

        if (current_section == "UNITS") {
            std::string u = Unquote(val);
            if (key == "LENGTH") params.unit_length = u;
            else if (key == "FORCE") params.unit_force = u;
            else if (key == "ANGLE") params.unit_angle = u;
            else if (key == "MASS") params.unit_mass = u;
            else if (key == "TIME") params.unit_time = u;
            ++parsed_keys;
            continue;
        }

        auto fit = float_fields.find(key);
        if (fit != float_fields.end()) {
            float parsed = 0.0f;
            if (!ParseFloatStrict(val, &parsed)) {
                if (err_out) {
                    *err_out = "Failed to parse float for key '" + key + "' on line " +
                               std::to_string(line_no) + " (value: '" + val + "')";
                }
                return false;
            }
            *(fit->second) = parsed;
            ++parsed_keys;
        }
    }

    if (parsed_keys == 0) {
        if (err_out) *err_out = "No valid .tir keys found in input";
        return false;
    }

    if (!params.Validate(err_out)) {
        return false;
    }

    *out = params;
    return true;
}

PacejkaForceResult EvaluatePacejkaCombined(const PacejkaTirParams& tir,
                                           float fz_n,
                                           float kappa,
                                           float alpha_rad,
                                           float road_mu_scale,
                                           float vx_wheel_mps) {
    PacejkaForceResult out;
    if (fz_n <= 1.0f || road_mu_scale <= 0.0f) {
        return out;
    }

    // Clamp extreme inputs for numerical robustness.
    const float fz = std::clamp(fz_n, 1.0f, 50000.0f);
    const float k = std::clamp(kappa, -1.0f, 1.0f);
    const float a = std::clamp(alpha_rad, -1.55f, 1.55f);
    const float mu_scale = std::clamp(road_mu_scale, 0.05f, 2.0f);

    const float fnomin_eff = std::max(100.0f, tir.fnomin_n * tir.lfzo);
    const float dfz = std::clamp((fz - fnomin_eff) / fnomin_eff, -0.95f, 2.5f);

    // -----------------------------------------------------------------------
    // 1. Pure Longitudinal Force Fx0 (Pacejka MF 5.2)
    // -----------------------------------------------------------------------
    const float cx = std::max(0.1f, tir.pcx1 * tir.lcx);
    const float mux = std::max(0.05f, (tir.pdx1 + tir.pdx2 * dfz) * tir.lmux * mu_scale);
    const float dx = mux * fz;

    const float shx = (tir.phx1 + tir.phx2 * dfz) * tir.lhx;
    const float kx = k + shx;
    const float svx = fz * (tir.pvx1 + tir.pvx2 * dfz) * tir.lvx * tir.lmux * mu_scale;

    const float kxk =
        std::max(100.0f, fz * (tir.pkx1 + tir.pkx2 * dfz) * std::exp(tir.pkx3 * dfz) * tir.lkx);
    const float bx = kxk / std::max(1e-3f, cx * dx);
    const float ex = std::min(
        0.99f,
        (tir.pex1 + tir.pex2 * dfz + tir.pex3 * dfz * dfz) *
            (1.0f - tir.pex4 * Signum(kx)) * tir.lex);

    const float bx_kx = bx * kx;
    const float fx0 = dx * std::sin(cx * std::atan(bx_kx - ex * (bx_kx - std::atan(bx_kx)))) + svx;

    // -----------------------------------------------------------------------
    // 2. Pure Lateral Force Fy0 (Pacejka MF 5.2, restoring sign convention)
    // -----------------------------------------------------------------------
    const float cy = std::max(0.1f, tir.pcy1 * tir.lcy);
    const float muy = std::max(0.05f, (tir.pdy1 + tir.pdy2 * dfz) * tir.lmuy * mu_scale);
    const float dy = muy * fz;

    const float shy = (tir.phy1 + tir.phy2 * dfz) * tir.lhy;
    // Restoring convention: alpha > 0 (drifting +y left) produces Fy < 0 opposing slip.
    const float ay = -a + shy;
    const float svy = fz * (tir.pvy1 + tir.pvy2 * dfz) * tir.lvy * tir.lmuy * mu_scale;

    const float pky1_abs = std::abs(tir.pky1);
    const float pky2_eff = std::max(0.2f, std::abs(tir.pky2));
    const float kya = std::max(
        100.0f,
        pky1_abs * fnomin_eff * std::sin(2.0f * std::atan(fz / (pky2_eff * fnomin_eff))) * tir.lky);
    const float by = kya / std::max(1e-3f, cy * dy);
    const float ey = std::min(
        0.99f,
        (tir.pey1 + tir.pey2 * dfz) * (1.0f - tir.pey3 * Signum(ay)) * tir.ley);

    const float by_ay = by * ay;
    const float fy0 = dy * std::sin(cy * std::atan(by_ay - ey * (by_ay - std::atan(by_ay)))) + svy;

    // -----------------------------------------------------------------------
    // 3. Combined-Slip Weighting (Gxa, Gyk) + Friction Ellipse Saturation
    // -----------------------------------------------------------------------
    const float b_xa = std::max(0.1f, tir.rbx1 * std::cos(std::atan(tir.rbx2 * k)) * tir.lxal);
    const float c_xa = std::max(0.1f, tir.rcx1);
    const float e_xa = std::min(0.99f, tir.rex1 + tir.rex2 * dfz);
    const float a_s = a + tir.rhx1;
    const float b_xa_as = b_xa * a_s;
    const float gxa_num =
        std::cos(c_xa * std::atan(b_xa_as - e_xa * (b_xa_as - std::atan(b_xa_as))));
    const float b_xa_sh = b_xa * tir.rhx1;
    const float gxa_den = std::max(
        1e-3f, std::cos(c_xa * std::atan(b_xa_sh - e_xa * (b_xa_sh - std::atan(b_xa_sh)))));
    const float gxa = std::clamp(gxa_num / gxa_den, 0.05f, 1.0f);

    const float b_yk =
        std::max(0.1f, tir.rby1 * std::cos(std::atan(tir.rby2 * (a - tir.rby3))) * tir.lyka);
    const float c_yk = std::max(0.1f, tir.rcy1);
    const float e_yk = std::min(0.99f, tir.rey1 + tir.rey2 * dfz);
    const float k_s = k + (tir.rhy1 + tir.rhy2 * dfz);
    const float b_yk_ks = b_yk * k_s;
    const float gyk_num =
        std::cos(c_yk * std::atan(b_yk_ks - e_yk * (b_yk_ks - std::atan(b_yk_ks))));
    const float b_yk_sh = b_yk * (tir.rhy1 + tir.rhy2 * dfz);
    const float gyk_den = std::max(
        1e-3f, std::cos(c_yk * std::atan(b_yk_sh - e_yk * (b_yk_sh - std::atan(b_yk_sh)))));
    const float gyk = std::clamp(gyk_num / gyk_den, 0.05f, 1.0f);

    float fx = gxa * fx0;
    float fy = gyk * fy0;

    // Enforce hard physical friction ellipse: (Fx / Dx)^2 + (Fy / Dy)^2 <= 1.0.
    const float nx = fx / std::max(1.0f, dx);
    const float ny = fy / std::max(1.0f, dy);
    float util = std::sqrt(nx * nx + ny * ny);
    if (util > 1.0f) {
        fx /= util;
        fy /= util;
        util = 1.0f;
    }

    // -----------------------------------------------------------------------
    // 4. Self-Aligning Torque Mz (pneumatic trail model) & Rolling Resistance
    // -----------------------------------------------------------------------
    const float bt = std::max(0.5f, (tir.qbz1 + tir.qbz2 * dfz) * tir.lky / std::max(0.1f, tir.lmuy));
    const float ct = std::max(0.5f, tir.qcz1);
    const float dt_trail =
        std::max(0.0f, fz * (tir.qdz1 + tir.qdz2 * dfz) * (tir.unloaded_radius_m / fnomin_eff) * tir.ltr);
    const float et = std::min(0.95f, tir.qez1);
    const float bt_a = bt * a;
    const float pneumatic_trail_m =
        dt_trail * std::cos(ct * std::atan(bt_a - et * (bt_a - std::atan(bt_a))));
    // Aligning torque opposes slip angle (restoring steering torque).
    const float mz = -pneumatic_trail_m * fy;

    const float v_norm = std::abs(vx_wheel_mps) / 30.0f;
    const float rr_coeff =
        std::max(0.0f, (tir.qsy1 + tir.qsy2 * v_norm + tir.qsy3 * v_norm * v_norm) * tir.lmy);
    const float f_rr = fz * rr_coeff;

    out.fx_n = fx;
    out.fy_n = fy;
    out.mz_nm = mz;
    out.fx0_n = fx0;
    out.fy0_n = fy0;
    out.rolling_resistance_n = f_rr;
    out.effective_mu_x = mux;
    out.effective_mu_y = muy;
    out.combined_utilization = util;
    return out;
}

}  // namespace gs
