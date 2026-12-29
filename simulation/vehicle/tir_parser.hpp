#pragma once

#include <string>

namespace gs {

// Standard Pacejka MF-Tyre (.tir) parameter table covering [UNITS], [DIMENSION], [VERTICAL],
// [LONGITUDINAL_COEFFICIENTS], [LATERAL_COEFFICIENTS], [ALIGNING_COEFFICIENTS],
// [SCALING_COEFFICIENTS], and [ROLLING_COEFFICIENTS].
struct PacejkaTirParams {
    // [UNITS]
    std::string unit_length = "meter";
    std::string unit_force = "newton";
    std::string unit_angle = "radians";
    std::string unit_mass = "kg";
    std::string unit_time = "second";

    // [DIMENSION]
    float unloaded_radius_m = 0.334f;
    float width_m = 0.235f;
    float aspect_ratio = 0.45f;
    float rim_radius_m = 0.2286f;

    // [VERTICAL]
    float fnomin_n = 4500.0f;
    float vertical_stiffness_npm = 220000.0f;
    float vertical_damping_nspm = 500.0f;
    float breff = 8.4f;
    float dreff = 0.27f;
    float freff = 0.07f;

    // [LONGITUDINAL_COEFFICIENTS]
    float pcx1 = 1.65f;
    float pdx1 = 1.12f;
    float pdx2 = -0.11f;
    float pdx3 = 0.0f;
    float pex1 = 0.34f;
    float pex2 = -0.10f;
    float pex3 = -0.02f;
    float pex4 = 0.0f;
    float pkx1 = 21.5f;
    float pkx2 = -0.15f;
    float pkx3 = 0.20f;
    float phx1 = 0.0f;
    float phx2 = 0.0f;
    float pvx1 = 0.0f;
    float pvx2 = 0.0f;
    float rbx1 = 12.5f;
    float rbx2 = -10.5f;
    float rcx1 = 1.05f;
    float rex1 = -0.25f;
    float rex2 = -0.15f;
    float rhx1 = 0.0f;

    // [LATERAL_COEFFICIENTS]
    float pcy1 = 1.35f;
    float pdy1 = 1.05f;
    float pdy2 = -0.14f;
    float pdy3 = 0.0f;
    float pey1 = -0.45f;
    float pey2 = -0.12f;
    float pey3 = 0.0f;
    float pey4 = 0.0f;
    float pky1 = -18.5f;
    float pky2 = 1.75f;
    float pky3 = 0.0f;
    float phy1 = 0.0f;
    float phy2 = 0.0f;
    float phy3 = 0.0f;
    float pvy1 = 0.0f;
    float pvy2 = 0.0f;
    float pvy3 = 0.0f;
    float pvy4 = 0.0f;
    float rby1 = 9.5f;
    float rby2 = 7.2f;
    float rby3 = 0.0f;
    float rcy1 = 1.02f;
    float rey1 = -0.20f;
    float rey2 = -0.10f;
    float rhy1 = 0.0f;
    float rhy2 = 0.0f;

    // [ALIGNING_COEFFICIENTS]
    float qbz1 = 9.2f;
    float qbz2 = -1.5f;
    float qcz1 = 1.18f;
    float qdz1 = 0.12f;
    float qdz2 = -0.008f;
    float qez1 = -1.2f;

    // [SCALING_COEFFICIENTS]
    float lfzo = 1.0f;
    float lcx = 1.0f;
    float lmux = 1.0f;
    float lex = 1.0f;
    float lkx = 1.0f;
    float lhx = 1.0f;
    float lvx = 1.0f;
    float lcy = 1.0f;
    float lmuy = 1.0f;
    float ley = 1.0f;
    float lky = 1.0f;
    float lhy = 1.0f;
    float lvy = 1.0f;
    float ltr = 1.0f;
    float lxal = 1.0f;
    float lyka = 1.0f;
    float lmy = 1.0f;

    // [ROLLING_COEFFICIENTS]
    float qsy1 = 0.0095f;
    float qsy2 = 0.0004f;
    float qsy3 = 0.0002f;
    float qsy4 = 0.0f;

    bool Validate(std::string* err_out = nullptr) const;
    static PacejkaTirParams DefaultPassengerSedan();
};

struct PacejkaForceResult {
    float fx_n = 0.0f;                 // Combined longitudinal force in wheel frame (+x forward)
    float fy_n = 0.0f;                 // Combined lateral force in wheel frame (+y left)
    float mz_nm = 0.0f;                // Self-aligning torque around +z up
    float fx0_n = 0.0f;                // Pure-slip longitudinal force
    float fy0_n = 0.0f;                // Pure-slip lateral force
    float rolling_resistance_n = 0.0f; // Non-negative rolling resistance magnitude
    float effective_mu_x = 0.0f;
    float effective_mu_y = 0.0f;
    float combined_utilization = 0.0f; // sqrt((Fx/Dx)^2 + (Fy/Dy)^2) in [0, 1]
    float effective_radius_m = 0.0f;   // Load-dependent effective rolling radius (BREFF/DREFF/FREFF)
};

class TirTireParser {
public:
    static bool ParseFile(const std::string& file_path,
                          PacejkaTirParams* out,
                          std::string* err_out = nullptr);

    static bool ParseString(const std::string& content,
                            PacejkaTirParams* out,
                            std::string* err_out = nullptr);
};

// Computes Pacejka load-dependent effective rolling radius using BREFF/DREFF/FREFF.
float ComputeEffectiveRollingRadiusM(const PacejkaTirParams& tir, float fz_n);

// Evaluates Pacejka MF-Tyre combined-slip forces in wheel ENU frame (+x forward, +y left, +z up):
//   - kappa: longitudinal slip ratio (omega*R - vx) / max(|vx|, v_eps); >0 traction, <0 braking.
//   - alpha_rad: wheel slip angle atan2(vy_wheel, max(|vx_wheel|, v_eps)).
//     Convention: alpha_rad > 0 (wheel drifting toward +y left) produces restoring Fy < 0;
//     alpha_rad < 0 (steered left while moving +x) produces Fy > 0 pushing wheel left.
//   - road_mu_scale: dynamic road surface friction multiplier (e.g. 1.0 dry, 0.55 wet, 0.25 ice).
//   - gamma_rad: inclination/camber angle in radians.
PacejkaForceResult EvaluatePacejkaCombined(const PacejkaTirParams& tir,
                                           float fz_n,
                                           float kappa,
                                           float alpha_rad,
                                           float road_mu_scale = 1.0f,
                                           float vx_wheel_mps = 10.0f,
                                           float gamma_rad = 0.0f);

}  // namespace gs
