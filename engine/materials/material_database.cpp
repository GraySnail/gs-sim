#include "engine/materials/material_database.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <sstream>

namespace gs {

namespace {

bool IsFinite(float v) {
    return std::isfinite(v);
}

bool ValidateNonNegativeCurve(const ParameterCurve& curve, const char* label,
                              std::string* error_out) {
    if (!curve.Validate(error_out)) {
        if (error_out) {
            *error_out = std::string(label) + ": " + *error_out;
        }
        return false;
    }
    for (const auto& s : curve.samples) {
        if (s.y < -1e-6f) {
            if (error_out) {
                std::ostringstream oss;
                oss << label << ": negative energy component " << s.y << " at x=" << s.x;
                *error_out = oss.str();
            }
            return false;
        }
    }
    return true;
}

bool ValidatePassiveConservation(const ParameterCurve& r_curve,
                                 const ParameterCurve& t_curve,
                                 const ParameterCurve& a_curve,
                                 const char* domain_label,
                                 const std::vector<float>& extra_check_points,
                                 std::string* error_out) {
    if (!ValidateNonNegativeCurve(r_curve, (std::string(domain_label) + ".reflectance").c_str(), error_out)) {
        return false;
    }
    if (!ValidateNonNegativeCurve(t_curve, (std::string(domain_label) + ".transmittance").c_str(), error_out)) {
        return false;
    }
    if (!ValidateNonNegativeCurve(a_curve, (std::string(domain_label) + ".absorptance").c_str(), error_out)) {
        return false;
    }

    std::set<float> check_x;
    for (const auto& s : r_curve.samples) check_x.insert(s.x);
    for (const auto& s : t_curve.samples) check_x.insert(s.x);
    for (const auto& s : a_curve.samples) check_x.insert(s.x);
    for (float x : extra_check_points) {
        if (x >= r_curve.min_bound && x <= r_curve.max_bound) {
            check_x.insert(x);
        }
    }

    for (float x : check_x) {
        auto r = r_curve.Evaluate(x);
        auto t = t_curve.Evaluate(x);
        auto a = a_curve.Evaluate(x);
        if (!r || !t || !a) {
            continue;
        }
        if (*r < -1e-6f || *t < -1e-6f || *a < -1e-6f) {
            if (error_out) {
                std::ostringstream oss;
                oss << domain_label << ": negative interpolated energy component at x=" << x;
                *error_out = oss.str();
            }
            return false;
        }
        float sum = *r + *t + *a;
        if (sum > 1.0f + MaterialDatabase::kEnergyConservationEpsilon) {
            if (error_out) {
                std::ostringstream oss;
                oss << domain_label << ": passive energy conservation violated at x=" << x
                    << " (R=" << *r << ", T=" << *t << ", A=" << *a << ", R+T+A=" << sum << " > 1.0)";
                *error_out = oss.str();
            }
            return false;
        }
    }
    return true;
}

float Clamp01(float v) {
    return std::clamp(v, 0.0f, 1.0f);
}

float Lerp(float a, float b, float t) {
    return a + (b - a) * t;
}

Vec3f LerpVec3(const Vec3f& a, const Vec3f& b, float t) {
    return {Lerp(a.x, b.x, t), Lerp(a.y, b.y, t), Lerp(a.z, b.z, t)};
}

}  // namespace

// ---------------------------------------------------------------------------
// ParameterCurve
// ---------------------------------------------------------------------------

bool ParameterCurve::Validate(std::string* error_out) const {
    if (samples.empty()) {
        if (error_out) *error_out = "curve has no sample points";
        return false;
    }
    if (!IsFinite(min_bound) || !IsFinite(max_bound) || min_bound > max_bound) {
        if (error_out) *error_out = "invalid curve bounds";
        return false;
    }
    for (size_t i = 0; i < samples.size(); ++i) {
        if (!IsFinite(samples[i].x) || !IsFinite(samples[i].y)) {
            if (error_out) *error_out = "non-finite sample value in curve";
            return false;
        }
        if (i > 0 && samples[i].x < samples[i - 1].x) {
            if (error_out) *error_out = "curve samples must be sorted by non-decreasing x";
            return false;
        }
    }
    return true;
}

std::optional<float> ParameterCurve::Evaluate(float x, bool* out_of_bounds) const {
    if (samples.empty() || !IsFinite(x)) {
        return std::nullopt;
    }
    bool oob = (x < min_bound || x > max_bound);
    if (out_of_bounds) {
        *out_of_bounds = oob;
    }
    if (oob) {
        switch (oob_policy) {
            case CurveOutOfBoundsPolicy::kError:
                return std::nullopt;
            case CurveOutOfBoundsPolicy::kZero:
                return 0.0f;
            case CurveOutOfBoundsPolicy::kClamp:
                x = std::clamp(x, min_bound, max_bound);
                break;
        }
    }

    if (samples.size() == 1 || x <= samples.front().x) {
        return samples.front().y;
    }
    if (x >= samples.back().x) {
        return samples.back().y;
    }

    auto it = std::lower_bound(
        samples.begin(), samples.end(), x,
        [](const CurveSample& s, float val) { return s.x < val; });
    if (it == samples.begin()) {
        return it->y;
    }
    const CurveSample& hi = *it;
    const CurveSample& lo = *(it - 1);
    float span = hi.x - lo.x;
    if (span <= 1e-12f) {
        return lo.y;
    }

    switch (interpolation) {
        case CurveInterpolation::kLinear: {
            float u = (x - lo.x) / span;
            return lo.y + (hi.y - lo.y) * u;
        }
        case CurveInterpolation::kNearest:
            return (x - lo.x) <= (hi.x - x) ? lo.y : hi.y;
        case CurveInterpolation::kStep:
            return lo.y;
    }
    return lo.y;
}

ParameterCurve ParameterCurve::Constant(MaterialDomain domain, const std::string& unit,
                                        float min_x, float max_x, float value) {
    ParameterCurve c;
    c.domain = domain;
    c.input_unit = unit;
    c.min_bound = min_x;
    c.max_bound = max_x;
    c.samples = {{min_x, value}, {max_x, value}};
    return c;
}

ParameterCurve ParameterCurve::FromPoints(MaterialDomain domain, const std::string& unit,
                                          std::vector<CurveSample> pts,
                                          CurveOutOfBoundsPolicy oob) {
    std::sort(pts.begin(), pts.end(),
              [](const CurveSample& a, const CurveSample& b) { return a.x < b.x; });
    ParameterCurve c;
    c.domain = domain;
    c.input_unit = unit;
    c.oob_policy = oob;
    if (!pts.empty()) {
        c.min_bound = pts.front().x;
        c.max_bound = pts.back().x;
    }
    c.samples = std::move(pts);
    return c;
}

// ---------------------------------------------------------------------------
// PhysicalMaterialRecord
// ---------------------------------------------------------------------------

bool PhysicalMaterialRecord::HasDomain(MaterialDomain domain) const {
    switch (domain) {
        case MaterialDomain::kOptical: return has_optical;
        case MaterialDomain::kLidar: return has_lidar;
        case MaterialDomain::kRadar: return has_radar;
        case MaterialDomain::kAcoustic: return has_acoustic;
        case MaterialDomain::kContact: return has_contact;
    }
    return false;
}

bool PhysicalMaterialRecord::IsDomainApproximate(MaterialDomain domain) const {
    if (header.is_approximate) return true;
    switch (domain) {
        case MaterialDomain::kOptical: return optical.is_approximate;
        case MaterialDomain::kLidar:
            return lidar.is_approximate ||
                   lidar.reflectance_vs_wavelength_nm.is_approximate ||
                   lidar.transmittance_vs_wavelength_nm.is_approximate ||
                   lidar.absorptance_vs_wavelength_nm.is_approximate;
        case MaterialDomain::kRadar: return radar.is_approximate;
        case MaterialDomain::kAcoustic: return acoustic.is_approximate;
        case MaterialDomain::kContact: return contact.is_approximate;
    }
    return true;
}

// ---------------------------------------------------------------------------
// MaterialDatabase
// ---------------------------------------------------------------------------

MaterialDatabase::MaterialDatabase(bool register_builtins) {
    if (register_builtins) {
        RegisterBuiltinMaterials();
    }
}

float MaterialDatabase::FresnelSchlick(float cos_theta, float ior) {
    cos_theta = Clamp01(cos_theta);
    float r0 = (ior - 1.0f) / (ior + 1.0f);
    r0 = r0 * r0;
    float one_minus = 1.0f - cos_theta;
    float one_minus_5 = one_minus * one_minus * one_minus * one_minus * one_minus;
    return Clamp01(r0 + (1.0f - r0) * one_minus_5);
}

bool MaterialDatabase::ValidateRecord(const PhysicalMaterialRecord& rec, std::string* error_out) {
    if (rec.header.material_id == 0) {
        if (error_out) *error_out = "material_id must be non-zero";
        return false;
    }
    if (rec.header.version == 0) {
        if (error_out) *error_out = "material version must be >= 1";
        return false;
    }
    if (rec.header.name.empty()) {
        if (error_out) *error_out = "material name must not be empty";
        return false;
    }

    if (rec.has_optical) {
        const auto& o = rec.optical;
        auto check_unit = [&](float v, const char* field) -> bool {
            if (!IsFinite(v) || v < -1e-6f || v > 1.0f + kEnergyConservationEpsilon) {
                if (error_out) {
                    *error_out = std::string("optical.") + field + " out of [0, 1] range";
                }
                return false;
            }
            return true;
        };
        if (!check_unit(o.base_color.x, "base_color.r") ||
            !check_unit(o.base_color.y, "base_color.g") ||
            !check_unit(o.base_color.z, "base_color.b") ||
            !check_unit(o.metallic, "metallic") ||
            !check_unit(o.roughness, "roughness") ||
            !check_unit(o.clearcoat, "clearcoat") ||
            !check_unit(o.clearcoat_roughness, "clearcoat_roughness") ||
            !check_unit(o.transmission, "transmission")) {
            return false;
        }
        if (!IsFinite(o.ior) || o.ior < 1.0f || !IsFinite(o.clearcoat_ior) || o.clearcoat_ior < 1.0f) {
            if (error_out) *error_out = "optical IOR must be finite and >= 1.0";
            return false;
        }
        if (!IsFinite(o.absorption_coeff_inv_m) || o.absorption_coeff_inv_m < 0.0f) {
            if (error_out) *error_out = "optical absorption_coeff_inv_m must be >= 0";
            return false;
        }
        if (!IsFinite(o.thickness_m) || o.thickness_m < 0.0f) {
            if (error_out) *error_out = "optical thickness_m must be >= 0";
            return false;
        }
    }

    if (rec.has_lidar) {
        const auto& l = rec.lidar;
        if (!ValidatePassiveConservation(
                l.reflectance_vs_wavelength_nm,
                l.transmittance_vs_wavelength_nm,
                l.absorptance_vs_wavelength_nm,
                "lidar", {905.0f, 1550.0f}, error_out)) {
            return false;
        }
        if (!l.angular_falloff_vs_rad.IsEmpty()) {
            if (!ValidateNonNegativeCurve(l.angular_falloff_vs_rad, "lidar.angular_falloff", error_out)) {
                return false;
            }
            for (const auto& s : l.angular_falloff_vs_rad.samples) {
                if (s.y > 1.0f + kEnergyConservationEpsilon) {
                    if (error_out) *error_out = "lidar.angular_falloff must be <= 1.0";
                    return false;
                }
            }
        }
        if (!IsFinite(l.retro_reflection_gain) || l.retro_reflection_gain < 0.0f) {
            if (error_out) *error_out = "lidar.retro_reflection_gain must be >= 0";
            return false;
        }
        if (!IsFinite(l.absorption_coeff_inv_m) || l.absorption_coeff_inv_m < 0.0f) {
            if (error_out) *error_out = "lidar.absorption_coeff_inv_m must be >= 0";
            return false;
        }
    }

    if (rec.has_radar) {
        const auto& r = rec.radar;
        if (!ValidatePassiveConservation(
                r.reflectance_vs_freq_hz,
                r.transmittance_vs_freq_hz,
                r.absorptance_vs_freq_hz,
                "radar", {77.0e9f}, error_out)) {
            return false;
        }
        if (!IsFinite(r.permittivity_real) || r.permittivity_real < 1.0f ||
            !IsFinite(r.permittivity_imag) || r.permittivity_imag < 0.0f ||
            !IsFinite(r.conductivity_s_per_m) || r.conductivity_s_per_m < 0.0f) {
            if (error_out) *error_out = "radar dielectric/conductivity parameters invalid";
            return false;
        }
    }

    if (rec.has_acoustic) {
        const auto& a = rec.acoustic;
        if (!ValidatePassiveConservation(
                a.reflectance_vs_freq_hz,
                a.transmittance_vs_freq_hz,
                a.absorptance_vs_freq_hz,
                "acoustic", {40000.0f}, error_out)) {
            return false;
        }
        if (!a.angular_scattering_vs_rad.IsEmpty() &&
            !ValidateNonNegativeCurve(a.angular_scattering_vs_rad, "acoustic.angular_scattering", error_out)) {
            return false;
        }
    }

    if (rec.has_contact) {
        const auto& c = rec.contact;
        if (!IsFinite(c.static_friction) || c.static_friction < 0.0f ||
            !IsFinite(c.dynamic_friction) || c.dynamic_friction < 0.0f ||
            !IsFinite(c.restitution) || c.restitution < 0.0f || c.restitution > 1.0f) {
            if (error_out) *error_out = "contact friction/restitution out of valid range";
            return false;
        }
    }

    return true;
}

bool MaterialDatabase::RegisterMaterial(const PhysicalMaterialRecord& record,
                                        std::string* error_out) {
    if (!ValidateRecord(record, error_out)) {
        return false;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    MaterialKey key{record.header.material_id, record.header.version};
    if (records_.find(key) != records_.end()) {
        if (error_out) {
            std::ostringstream oss;
            oss << "Material (id=" << key.material_id << ", version=" << key.version
                << ") already exists; publish a new version instead of mutating in place";
            *error_out = oss.str();
        }
        return false;
    }

    records_.emplace(key, record);
    auto& latest = latest_versions_[record.header.material_id];
    if (record.header.version > latest) {
        latest = record.header.version;
    }
    name_to_id_[record.header.name] = record.header.material_id;
    return true;
}

std::optional<MaterialHandle> MaterialDatabase::PublishNewVersion(
    uint32_t material_id, PhysicalMaterialRecord updated_record, std::string* error_out) {
    if (material_id == 0) {
        if (error_out) *error_out = "material_id must be non-zero";
        return std::nullopt;
    }
    uint32_t next_version = 1;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = latest_versions_.find(material_id);
        if (it != latest_versions_.end()) {
            next_version = it->second + 1;
        }
    }
    updated_record.header.material_id = material_id;
    updated_record.header.version = next_version;
    if (!RegisterMaterial(updated_record, error_out)) {
        return std::nullopt;
    }
    return MaterialHandle{material_id, next_version};
}

const PhysicalMaterialRecord* MaterialDatabase::FindRecordLocked(MaterialHandle handle) const {
    if (!handle.IsValid()) return nullptr;
    uint32_t ver = handle.version;
    if (ver == 0) {
        auto lit = latest_versions_.find(handle.material_id);
        if (lit == latest_versions_.end()) return nullptr;
        ver = lit->second;
    }
    auto it = records_.find(MaterialKey{handle.material_id, ver});
    if (it == records_.end()) return nullptr;
    return &it->second;
}

ResolvedMaterialDomain MaterialDatabase::Resolve(MaterialHandle handle,
                                                 MaterialDomain domain) const {
    std::lock_guard<std::mutex> lock(mutex_);
    ResolvedMaterialDomain out;
    out.domain = domain;
    const PhysicalMaterialRecord* rec = FindRecordLocked(handle);
    if (!rec) {
        out.error = "Material handle not found (id=" + std::to_string(handle.material_id) +
                    ", ver=" + std::to_string(handle.version) + ")";
        return out;
    }
    if (!rec->HasDomain(domain)) {
        out.error = "Material '" + rec->header.name + "' does not define requested domain";
        return out;
    }
    out.valid = true;
    out.header = rec->header;
    out.domain_approximate = rec->IsDomainApproximate(domain);
    out.record = rec;
    return out;
}

bool MaterialDatabase::CheckStrictCalibrationGate(MaterialHandle handle, MaterialDomain domain,
                                                  bool strict_calibration,
                                                  std::string* error_out) const {
    ResolvedMaterialDomain resolved = Resolve(handle, domain);
    if (!resolved.valid) {
        if (error_out) *error_out = resolved.error;
        return false;
    }
    if (strict_calibration && resolved.domain_approximate) {
        if (error_out) {
            *error_out = "Strict calibration gate rejected approximate material '" +
                         resolved.header.name + "' (id=" +
                         std::to_string(resolved.header.material_id) +
                         ", ver=" + std::to_string(resolved.header.version) + ")";
        }
        return false;
    }
    return true;
}

MaterialEvalResult MaterialDatabase::Evaluate(MaterialHandle handle,
                                              const DynamicSurfaceState& surface_state,
                                              const MaterialQuery& query) const {
    MaterialEvalResult res;

    // Fetch a read-only copy/pointer of the immutable record under lock.
    const PhysicalMaterialRecord* rec = nullptr;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        rec = FindRecordLocked(handle);
    }

    if (!rec) {
        res.error = "Unknown material handle (id=" + std::to_string(handle.material_id) +
                    ", ver=" + std::to_string(handle.version) + ")";
        return res;
    }
    if (!rec->HasDomain(query.domain)) {
        res.error = "Material '" + rec->header.name + "' missing requested physical domain";
        return res;
    }

    const bool domain_approx = rec->IsDomainApproximate(query.domain);
    res.is_approximate = domain_approx;
    if (query.strict_calibration && domain_approx) {
        res.valid = false;
        res.error = "Strict calibration rejected approximate material '" + rec->header.name + "'";
        return res;
    }

    // Clamp surface-local environmental states (NOTE: fog_extinction_inv_m and rain_rate_mmph
    // are intentionally NOT used here — atmospheric propagation belongs strictly to the
    // environment/sensor path to prevent double-counting).
    const float wetness = Clamp01(surface_state.wetness);
    const float water_mm = std::max(0.0f, surface_state.water_film_thickness_mm);
    const float water_film_factor = Clamp01(water_mm / 2.0f);  // Saturates smoothly around 2 mm film
    const float effective_wet = std::max(wetness, water_film_factor);
    const float snow_factor = Clamp01(surface_state.snow_accumulation_mm / 10.0f);
    const float contaminants = Clamp01(surface_state.contaminants);
    const float theta = std::clamp(query.incidence_angle_rad, 0.0f, kPiF * 0.5f);
    const float cos_theta = std::cos(theta);

    // Populate baseline optical fields when available (useful context, while domain-specific
    // evaluation governs the primary response).
    switch (query.domain) {
        case MaterialDomain::kOptical: {
            const auto& o = rec->optical;
            Vec3f base_color = o.base_color;
            float metallic = o.metallic;
            float roughness = o.roughness;
            float clearcoat = o.clearcoat;
            float clearcoat_roughness = o.clearcoat_roughness;
            float ior = o.ior;
            float transmission = o.transmission;

            // 1) Dynamic surface modulation (wetness, water film, snow, contaminants)
            if (effective_wet > 0.0f && transmission < 0.5f) {
                // Wet porous surfaces darken due to internal trapping and become smoother.
                float darken = 1.0f - 0.35f * effective_wet * (1.0f - metallic);
                base_color = base_color * darken;
                roughness = Lerp(roughness, 0.06f, effective_wet * 0.85f);
                if (water_mm > 0.0f) {
                    // Standing water film acts like an additional dielectric top layer.
                    clearcoat = std::max(clearcoat, water_film_factor * 0.9f);
                    clearcoat_roughness = Lerp(clearcoat_roughness, 0.02f, water_film_factor);
                }
            }
            if (contaminants > 0.0f) {
                base_color = LerpVec3(base_color, Vec3f{0.35f, 0.32f, 0.28f}, contaminants * 0.3f);
                roughness = Lerp(roughness, 0.85f, contaminants * 0.4f);
            }
            if (snow_factor > 0.0f) {
                base_color = LerpVec3(base_color, Vec3f{0.88f, 0.90f, 0.92f}, snow_factor);
                roughness = Lerp(roughness, 0.75f, snow_factor);
                metallic = Lerp(metallic, 0.0f, snow_factor);
                clearcoat = Lerp(clearcoat, 0.0f, snow_factor);
            }

            // 2) Automotive glass homogeneous medium absorption: exp(-a * d)
            if (transmission > 0.0f) {
                float path_len = (query.path_length_m > 0.0f) ? query.path_length_m : o.thickness_m;
                float fresnel = FresnelSchlick(cos_theta, ior);
                float internal_trans = std::exp(-o.absorption_coeff_inv_m * std::max(0.0f, path_len));
                float eff_trans = Clamp01(transmission * (1.0f - fresnel) * internal_trans);
                float eff_refl = Clamp01(fresnel);
                float eff_abs = Clamp01(1.0f - eff_refl - eff_trans);

                res.base_color = base_color;
                res.metallic = metallic;
                res.roughness = roughness;
                res.clearcoat = clearcoat;
                res.clearcoat_roughness = clearcoat_roughness;
                res.ior = ior;
                res.transmission = eff_trans;
                res.absorption = eff_abs;
                res.reflectance = eff_refl;
                res.transmittance = eff_trans;
                res.absorptance = eff_abs;
            } else if (clearcoat > 0.0f) {
                // 3) 2-layer clearcoat + basecoat model:
                // Incident and exitant light passes through clearcoat; basecoat is attenuated
                // by clearcoat transmission (1 - clearcoat * F_c)^2, then clearcoat Fresnel reflection adds on top.
                float f_coat = FresnelSchlick(cos_theta, o.clearcoat_ior);
                float coat_refl = Clamp01(clearcoat * f_coat);
                float coat_trans = 1.0f - coat_refl;
                float two_way_attenuation = coat_trans * coat_trans;

                Vec3f attenuated_base = base_color * two_way_attenuation;
                float base_luma = 0.2126f * base_color.x + 0.7152f * base_color.y + 0.0722f * base_color.z;
                float total_refl = Clamp01(coat_refl + two_way_attenuation * base_luma);

                res.base_color = attenuated_base;
                res.metallic = metallic;
                res.roughness = roughness;
                res.clearcoat = clearcoat;
                res.clearcoat_roughness = clearcoat_roughness;
                res.ior = ior;
                res.transmission = 0.0f;
                res.absorption = Clamp01(1.0f - total_refl);
                res.reflectance = total_refl;
                res.transmittance = 0.0f;
                res.absorptance = res.absorption;
            } else {
                // Single-layer basecoat (clearcoat == 0 reverts strictly to basecoat with zero attenuation).
                float base_luma = 0.2126f * base_color.x + 0.7152f * base_color.y + 0.0722f * base_color.z;
                res.base_color = base_color;
                res.metallic = metallic;
                res.roughness = roughness;
                res.clearcoat = 0.0f;
                res.clearcoat_roughness = clearcoat_roughness;
                res.ior = ior;
                res.transmission = 0.0f;
                res.absorption = Clamp01(1.0f - base_luma);
                res.reflectance = Clamp01(base_luma);
                res.transmittance = 0.0f;
                res.absorptance = res.absorption;
            }
            res.valid = true;
            break;
        }

        case MaterialDomain::kLidar: {
            const auto& l = rec->lidar;
            bool oob_r = false, oob_t = false, oob_a = false;
            auto r_opt = l.reflectance_vs_wavelength_nm.Evaluate(query.wavelength_nm, &oob_r);
            auto t_opt = l.transmittance_vs_wavelength_nm.Evaluate(query.wavelength_nm, &oob_t);
            auto a_opt = l.absorptance_vs_wavelength_nm.Evaluate(query.wavelength_nm, &oob_a);
            if (!r_opt || !t_opt || !a_opt) {
                res.error = "LiDAR wavelength out of curve bounds for material '" + rec->header.name + "'";
                return res;
            }

            float refl = std::max(0.0f, *r_opt);
            float trans = std::max(0.0f, *t_opt);
            float abs_val = std::max(0.0f, *a_opt);

            // Incidence-angle falloff modulation on diffuse return
            if (!l.angular_falloff_vs_rad.IsEmpty()) {
                if (auto ang_opt = l.angular_falloff_vs_rad.Evaluate(theta)) {
                    float mult = Clamp01(*ang_opt);
                    float lost = refl * (1.0f - mult);
                    refl *= mult;
                    abs_val = Clamp01(abs_val + lost);
                }
            }

            // Glass / transmissive medium NIR absorption over path_length_m
            if (trans > 0.0f && query.path_length_m > 0.0f && l.absorption_coeff_inv_m > 0.0f) {
                float atten = std::exp(-l.absorption_coeff_inv_m * query.path_length_m);
                float absorbed = trans * (1.0f - atten);
                trans *= atten;
                abs_val = Clamp01(abs_val + absorbed);
            }

            // Surface wetness / water film (strictly surface-level; NO fog/rain path loss!)
            if (effective_wet > 0.0f) {
                // Water has stronger absorption around 1550 nm than 905 nm, and specularly
                // redirects oblique LiDAR beams away from the co-located receiver.
                float wavelength_water_abs = (query.wavelength_nm >= 1300.0f) ? 0.55f : 0.25f;
                float oblique_loss = 1.0f - Clamp01((1.0f - cos_theta) * 0.6f * effective_wet);
                float water_atten = (1.0f - wavelength_water_abs * effective_wet) * oblique_loss;
                float lost = refl * (1.0f - water_atten);
                refl = std::max(0.0f, refl * water_atten);
                abs_val = Clamp01(abs_val + lost);
            }

            if (snow_factor > 0.0f) {
                // Fresh snow has high NIR reflectance at 905 nm, lower at 1550 nm.
                float snow_refl = (query.wavelength_nm >= 1300.0f) ? 0.15f : 0.78f;
                refl = Lerp(refl, snow_refl, snow_factor);
                trans = Lerp(trans, 0.0f, snow_factor);
                abs_val = Clamp01(1.0f - refl - trans);
            }

            // Guarantee strict passive energy conservation R + T + A <= 1.0
            float sum = refl + trans + abs_val;
            if (sum > 1.0f) {
                refl /= sum;
                trans /= sum;
                abs_val /= sum;
            }

            // Directional retro-reflection (separate from passive hemispherical R+T+A)
            float retro = 0.0f;
            if (l.retro_reflection_gain > 0.0f) {
                float half_ang = std::max(1e-3f, l.retro_half_angle_rad);
                float lobe = std::exp(-(theta * theta) / (2.0f * half_ang * half_ang));
                retro = l.retro_reflection_gain * lobe * (1.0f - 0.5f * contaminants) *
                        (1.0f - 0.8f * snow_factor);
            }

            res.reflectance = refl;
            res.transmittance = trans;
            res.absorptance = abs_val;
            res.retro_reflection = std::max(0.0f, retro);
            res.valid = true;
            break;
        }

        case MaterialDomain::kRadar: {
            const auto& r = rec->radar;
            float freq = query.frequency_hz > 0.0f ? query.frequency_hz : r.reference_frequency_hz;
            auto r_opt = r.reflectance_vs_freq_hz.Evaluate(freq);
            auto t_opt = r.transmittance_vs_freq_hz.Evaluate(freq);
            auto a_opt = r.absorptance_vs_freq_hz.Evaluate(freq);
            if (!r_opt || !t_opt || !a_opt) {
                res.error = "Radar frequency out of bounds for material '" + rec->header.name + "'";
                return res;
            }
            float refl = std::max(0.0f, *r_opt);
            float trans = std::max(0.0f, *t_opt);
            float abs_val = std::max(0.0f, *a_opt);
            float rcs_db = r.base_rcs_dbm2;

            // Surface water film modifies dielectric permittivity and specular reflection
            if (effective_wet > 0.0f) {
                refl = Clamp01(Lerp(refl, std::min(0.95f, refl + 0.15f), effective_wet));
                abs_val = Clamp01(1.0f - refl - trans);
                rcs_db += 1.5f * effective_wet;
            }
            if (snow_factor > 0.0f) {
                rcs_db -= 2.0f * snow_factor;
            }

            float sum = refl + trans + abs_val;
            if (sum > 1.0f) {
                refl /= sum;
                trans /= sum;
                abs_val /= sum;
            }

            res.reflectance = refl;
            res.transmittance = trans;
            res.absorptance = abs_val;
            res.radar_rcs_dbm2 = rcs_db;
            res.valid = true;
            break;
        }

        case MaterialDomain::kAcoustic: {
            const auto& a = rec->acoustic;
            float freq = query.frequency_hz > 0.0f ? query.frequency_hz : 40000.0f;
            auto r_opt = a.reflectance_vs_freq_hz.Evaluate(freq);
            auto t_opt = a.transmittance_vs_freq_hz.Evaluate(freq);
            auto a_opt = a.absorptance_vs_freq_hz.Evaluate(freq);
            if (!r_opt || !t_opt || !a_opt) {
                res.error = "Acoustic frequency out of bounds for material '" + rec->header.name + "'";
                return res;
            }
            float refl = std::max(0.0f, *r_opt);
            float trans = std::max(0.0f, *t_opt);
            float abs_val = std::max(0.0f, *a_opt);

            if (!a.angular_scattering_vs_rad.IsEmpty()) {
                if (auto sc = a.angular_scattering_vs_rad.Evaluate(theta)) {
                    float mult = Clamp01(*sc);
                    float lost = refl * (1.0f - mult);
                    refl *= mult;
                    abs_val = Clamp01(abs_val + lost);
                }
            }
            if (effective_wet > 0.0f) {
                // Water film seals surface pores slightly, raising specular acoustic reflection.
                refl = Clamp01(Lerp(refl, std::min(0.98f, refl + 0.06f), effective_wet));
                abs_val = Clamp01(1.0f - refl - trans);
            }
            if (snow_factor > 0.0f) {
                // Fresh snow is strongly sound-absorbing at ultrasonic frequencies.
                refl = Lerp(refl, 0.15f, snow_factor);
                abs_val = Clamp01(1.0f - refl - trans);
            }

            float sum = refl + trans + abs_val;
            if (sum > 1.0f) {
                refl /= sum;
                trans /= sum;
                abs_val /= sum;
            }

            res.reflectance = refl;
            res.transmittance = trans;
            res.absorptance = abs_val;
            res.valid = true;
            break;
        }

        case MaterialDomain::kContact: {
            const auto& c = rec->contact;
            float mu_s = c.static_friction;
            float mu_d = c.dynamic_friction;
            float rest = c.restitution;

            if (effective_wet > 0.0f) {
                mu_s = Lerp(mu_s, mu_s * 0.62f, effective_wet);
                mu_d = Lerp(mu_d, mu_d * 0.58f, effective_wet);
            }
            if (snow_factor > 0.0f) {
                mu_s = Lerp(mu_s, 0.30f, snow_factor);
                mu_d = Lerp(mu_d, 0.24f, snow_factor);
            }
            if (surface_state.icing || (surface_state.temperature_c <= 0.0f && effective_wet > 0.2f)) {
                mu_s = std::min(mu_s, 0.18f);
                mu_d = std::min(mu_d, 0.12f);
            }

            res.static_friction = std::max(0.0f, mu_s);
            res.dynamic_friction = std::max(0.0f, std::min(mu_d, mu_s));
            res.restitution = Clamp01(rest);
            res.valid = true;
            break;
        }
    }

    return res;
}

std::optional<MaterialHandle> MaterialDatabase::LatestHandle(uint32_t material_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = latest_versions_.find(material_id);
    if (it == latest_versions_.end()) return std::nullopt;
    return MaterialHandle{material_id, it->second};
}

std::optional<MaterialHandle> MaterialDatabase::FindByName(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = name_to_id_.find(name);
    if (it == name_to_id_.end()) return std::nullopt;
    auto vit = latest_versions_.find(it->second);
    if (vit == latest_versions_.end()) return std::nullopt;
    return MaterialHandle{it->second, vit->second};
}

std::vector<uint32_t> MaterialDatabase::ListVersions(uint32_t material_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<uint32_t> versions;
    for (const auto& kv : records_) {
        if (kv.first.material_id == material_id) {
            versions.push_back(kv.first.version);
        }
    }
    return versions;
}

size_t MaterialDatabase::TotalRecords() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return records_.size();
}

void MaterialDatabase::RegisterBuiltinMaterials() {
    auto make_angular_lambert = []() {
        return ParameterCurve::FromPoints(
            MaterialDomain::kLidar, "rad",
            {{0.0f, 1.0f}, {0.5f, 0.96f}, {1.0f, 0.85f}, {kPiF * 0.5f, 0.35f}});
    };
    auto make_acoustic_ang = []() {
        return ParameterCurve::FromPoints(
            MaterialDomain::kAcoustic, "rad",
            {{0.0f, 1.0f}, {0.4f, 0.85f}, {0.9f, 0.50f}, {kPiF * 0.5f, 0.10f}});
    };

    // 1. Dry Asphalt (Road)
    {
        PhysicalMaterialRecord m;
        m.header = {BuiltinMaterialId::kAsphalt, 1, "asphalt", MaterialCategory::kRoad,
                    "gs_builtin_measured_v1", "Apache-2.0", false};
        m.optical.base_color = {0.12f, 0.12f, 0.13f};
        m.optical.metallic = 0.0f;
        m.optical.roughness = 0.82f;
        m.optical.ior = 1.50f;

        // Measured NIR asphalt reflectance is decoupled from dark RGB (0.12)
        m.lidar.reflectance_vs_wavelength_nm = ParameterCurve::FromPoints(
            MaterialDomain::kLidar, "nm", {{850.0f, 0.19f}, {905.0f, 0.18f}, {1550.0f, 0.14f}});
        m.lidar.transmittance_vs_wavelength_nm = ParameterCurve::Constant(
            MaterialDomain::kLidar, "nm", 850.0f, 1550.0f, 0.0f);
        m.lidar.absorptance_vs_wavelength_nm = ParameterCurve::FromPoints(
            MaterialDomain::kLidar, "nm", {{850.0f, 0.81f}, {905.0f, 0.82f}, {1550.0f, 0.86f}});
        m.lidar.angular_falloff_vs_rad = make_angular_lambert();

        m.radar.permittivity_real = 4.5f;
        m.radar.permittivity_imag = 0.2f;
        m.radar.base_rcs_dbm2 = -15.0f;
        m.radar.reflectance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kRadar, "Hz", 24e9f, 81e9f, 0.35f);
        m.radar.transmittance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kRadar, "Hz", 24e9f, 81e9f, 0.0f);
        m.radar.absorptance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kRadar, "Hz", 24e9f, 81e9f, 0.65f);

        m.acoustic.reflectance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kAcoustic, "Hz", 20000.0f, 80000.0f, 0.84f);
        m.acoustic.transmittance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kAcoustic, "Hz", 20000.0f, 80000.0f, 0.0f);
        m.acoustic.absorptance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kAcoustic, "Hz", 20000.0f, 80000.0f, 0.16f);
        m.acoustic.angular_scattering_vs_rad = make_acoustic_ang();

        m.contact = {0.90f, 0.80f, 0.05f, false};
        RegisterMaterial(m);
    }

    // 2. Concrete (Road / Building)
    {
        PhysicalMaterialRecord m;
        m.header = {BuiltinMaterialId::kConcrete, 1, "concrete", MaterialCategory::kBuilding,
                    "gs_builtin_measured_v1", "Apache-2.0", false};
        m.optical.base_color = {0.55f, 0.54f, 0.52f};
        m.optical.metallic = 0.0f;
        m.optical.roughness = 0.78f;

        m.lidar.reflectance_vs_wavelength_nm = ParameterCurve::FromPoints(
            MaterialDomain::kLidar, "nm", {{850.0f, 0.43f}, {905.0f, 0.42f}, {1550.0f, 0.38f}});
        m.lidar.transmittance_vs_wavelength_nm = ParameterCurve::Constant(
            MaterialDomain::kLidar, "nm", 850.0f, 1550.0f, 0.0f);
        m.lidar.absorptance_vs_wavelength_nm = ParameterCurve::FromPoints(
            MaterialDomain::kLidar, "nm", {{850.0f, 0.57f}, {905.0f, 0.58f}, {1550.0f, 0.62f}});
        m.lidar.angular_falloff_vs_rad = make_angular_lambert();

        m.radar.permittivity_real = 5.5f;
        m.radar.permittivity_imag = 0.3f;
        m.radar.base_rcs_dbm2 = -6.0f;
        m.radar.reflectance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kRadar, "Hz", 24e9f, 81e9f, 0.48f);
        m.radar.transmittance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kRadar, "Hz", 24e9f, 81e9f, 0.0f);
        m.radar.absorptance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kRadar, "Hz", 24e9f, 81e9f, 0.52f);

        m.acoustic.reflectance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kAcoustic, "Hz", 20000.0f, 80000.0f, 0.92f);
        m.acoustic.transmittance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kAcoustic, "Hz", 20000.0f, 80000.0f, 0.0f);
        m.acoustic.absorptance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kAcoustic, "Hz", 20000.0f, 80000.0f, 0.08f);
        m.acoustic.angular_scattering_vs_rad = make_acoustic_ang();

        m.contact = {0.85f, 0.75f, 0.10f, false};
        RegisterMaterial(m);
    }

    // 3. Automotive 2-Layer Car Paint (Clearcoat + Basecoat)
    {
        PhysicalMaterialRecord m;
        m.header = {BuiltinMaterialId::kCarPaint, 1, "car_paint", MaterialCategory::kAutomotive,
                    "gs_builtin_measured_v1", "Apache-2.0", false};
        m.optical.base_color = {0.72f, 0.08f, 0.08f};
        m.optical.metallic = 0.35f;
        m.optical.roughness = 0.32f;
        m.optical.clearcoat = 1.0f;
        m.optical.clearcoat_roughness = 0.04f;
        m.optical.clearcoat_ior = 1.50f;
        m.optical.metallic_flake_scale = 0.002f;

        m.lidar.reflectance_vs_wavelength_nm = ParameterCurve::FromPoints(
            MaterialDomain::kLidar, "nm", {{850.0f, 0.56f}, {905.0f, 0.55f}, {1550.0f, 0.48f}});
        m.lidar.transmittance_vs_wavelength_nm = ParameterCurve::Constant(
            MaterialDomain::kLidar, "nm", 850.0f, 1550.0f, 0.0f);
        m.lidar.absorptance_vs_wavelength_nm = ParameterCurve::FromPoints(
            MaterialDomain::kLidar, "nm", {{850.0f, 0.44f}, {905.0f, 0.45f}, {1550.0f, 0.52f}});
        m.lidar.angular_falloff_vs_rad = make_angular_lambert();

        m.radar.permittivity_real = 1.0f;
        m.radar.conductivity_s_per_m = 1.0e7f;  // Metallic body under paint
        m.radar.base_rcs_dbm2 = 10.0f;
        m.radar.reflectance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kRadar, "Hz", 24e9f, 81e9f, 0.94f);
        m.radar.transmittance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kRadar, "Hz", 24e9f, 81e9f, 0.0f);
        m.radar.absorptance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kRadar, "Hz", 24e9f, 81e9f, 0.06f);

        m.acoustic.reflectance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kAcoustic, "Hz", 20000.0f, 80000.0f, 0.95f);
        m.acoustic.transmittance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kAcoustic, "Hz", 20000.0f, 80000.0f, 0.0f);
        m.acoustic.absorptance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kAcoustic, "Hz", 20000.0f, 80000.0f, 0.05f);
        m.acoustic.angular_scattering_vs_rad = make_acoustic_ang();

        m.contact = {0.55f, 0.45f, 0.25f, false};
        RegisterMaterial(m);
    }

    // 4. Automotive Glass (Homogeneous Absorption exp(-a * d))
    {
        PhysicalMaterialRecord m;
        m.header = {BuiltinMaterialId::kAutomotiveGlass, 1, "automotive_glass",
                    MaterialCategory::kAutomotive, "gs_builtin_measured_v1", "Apache-2.0", false};
        m.optical.base_color = {0.92f, 0.96f, 0.95f};
        m.optical.metallic = 0.0f;
        m.optical.roughness = 0.02f;
        m.optical.ior = 1.52f;
        m.optical.transmission = 0.90f;
        m.optical.absorption_coeff_inv_m = 18.0f;  // ~9% loss per 5 mm automotive windshield
        m.optical.thickness_m = 0.005f;
        m.optical.is_thin_sheet = false;

        m.lidar.reflectance_vs_wavelength_nm = ParameterCurve::FromPoints(
            MaterialDomain::kLidar, "nm", {{850.0f, 0.08f}, {905.0f, 0.08f}, {1550.0f, 0.07f}});
        m.lidar.transmittance_vs_wavelength_nm = ParameterCurve::FromPoints(
            MaterialDomain::kLidar, "nm", {{850.0f, 0.83f}, {905.0f, 0.82f}, {1550.0f, 0.75f}});
        m.lidar.absorptance_vs_wavelength_nm = ParameterCurve::FromPoints(
            MaterialDomain::kLidar, "nm", {{850.0f, 0.09f}, {905.0f, 0.10f}, {1550.0f, 0.18f}});
        m.lidar.absorption_coeff_inv_m = 12.0f;

        m.radar.permittivity_real = 6.2f;
        m.radar.permittivity_imag = 0.05f;
        m.radar.base_rcs_dbm2 = -4.0f;
        m.radar.reflectance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kRadar, "Hz", 24e9f, 81e9f, 0.35f);
        m.radar.transmittance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kRadar, "Hz", 24e9f, 81e9f, 0.55f);
        m.radar.absorptance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kRadar, "Hz", 24e9f, 81e9f, 0.10f);

        m.acoustic.reflectance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kAcoustic, "Hz", 20000.0f, 80000.0f, 0.96f);
        m.acoustic.transmittance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kAcoustic, "Hz", 20000.0f, 80000.0f, 0.01f);
        m.acoustic.absorptance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kAcoustic, "Hz", 20000.0f, 80000.0f, 0.03f);
        m.acoustic.angular_scattering_vs_rad = make_acoustic_ang();

        m.contact = {0.40f, 0.30f, 0.35f, false};
        RegisterMaterial(m);
    }

    // 5. Retroreflective Traffic Sign
    {
        PhysicalMaterialRecord m;
        m.header = {BuiltinMaterialId::kRetroreflectiveSign, 1, "retroreflective_sign",
                    MaterialCategory::kTraffic, "gs_builtin_measured_v1", "Apache-2.0", false};
        m.optical.base_color = {0.90f, 0.85f, 0.12f};
        m.optical.metallic = 0.10f;
        m.optical.roughness = 0.25f;

        m.lidar.reflectance_vs_wavelength_nm = ParameterCurve::FromPoints(
            MaterialDomain::kLidar, "nm", {{850.0f, 0.86f}, {905.0f, 0.85f}, {1550.0f, 0.80f}});
        m.lidar.transmittance_vs_wavelength_nm = ParameterCurve::Constant(
            MaterialDomain::kLidar, "nm", 850.0f, 1550.0f, 0.0f);
        m.lidar.absorptance_vs_wavelength_nm = ParameterCurve::FromPoints(
            MaterialDomain::kLidar, "nm", {{850.0f, 0.14f}, {905.0f, 0.15f}, {1550.0f, 0.20f}});
        m.lidar.retro_reflection_gain = 6.0f;
        m.lidar.retro_half_angle_rad = 0.30f;

        m.radar.permittivity_real = 1.0f;
        m.radar.conductivity_s_per_m = 3.5e7f;  // Aluminum backing plate
        m.radar.base_rcs_dbm2 = 2.0f;
        m.radar.reflectance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kRadar, "Hz", 24e9f, 81e9f, 0.92f);
        m.radar.transmittance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kRadar, "Hz", 24e9f, 81e9f, 0.0f);
        m.radar.absorptance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kRadar, "Hz", 24e9f, 81e9f, 0.08f);

        m.acoustic.reflectance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kAcoustic, "Hz", 20000.0f, 80000.0f, 0.94f);
        m.acoustic.transmittance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kAcoustic, "Hz", 20000.0f, 80000.0f, 0.0f);
        m.acoustic.absorptance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kAcoustic, "Hz", 20000.0f, 80000.0f, 0.06f);
        m.acoustic.angular_scattering_vs_rad = make_acoustic_ang();

        m.contact = {0.50f, 0.40f, 0.30f, false};
        RegisterMaterial(m);
    }

    // 6. Pedestrian / Tire Rubber
    {
        PhysicalMaterialRecord m;
        m.header = {BuiltinMaterialId::kPedestrianRubber, 1, "pedestrian_rubber",
                    MaterialCategory::kTraffic, "gs_builtin_measured_v1", "Apache-2.0", false};
        m.optical.base_color = {0.08f, 0.08f, 0.09f};
        m.optical.metallic = 0.0f;
        m.optical.roughness = 0.88f;

        m.lidar.reflectance_vs_wavelength_nm = ParameterCurve::FromPoints(
            MaterialDomain::kLidar, "nm", {{850.0f, 0.08f}, {905.0f, 0.07f}, {1550.0f, 0.06f}});
        m.lidar.transmittance_vs_wavelength_nm = ParameterCurve::Constant(
            MaterialDomain::kLidar, "nm", 850.0f, 1550.0f, 0.0f);
        m.lidar.absorptance_vs_wavelength_nm = ParameterCurve::FromPoints(
            MaterialDomain::kLidar, "nm", {{850.0f, 0.92f}, {905.0f, 0.93f}, {1550.0f, 0.94f}});
        m.lidar.angular_falloff_vs_rad = make_angular_lambert();

        m.radar.permittivity_real = 3.0f;
        m.radar.permittivity_imag = 0.4f;
        m.radar.base_rcs_dbm2 = -5.0f;
        m.radar.reflectance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kRadar, "Hz", 24e9f, 81e9f, 0.30f);
        m.radar.transmittance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kRadar, "Hz", 24e9f, 81e9f, 0.0f);
        m.radar.absorptance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kRadar, "Hz", 24e9f, 81e9f, 0.70f);

        m.acoustic.reflectance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kAcoustic, "Hz", 20000.0f, 80000.0f, 0.35f);
        m.acoustic.transmittance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kAcoustic, "Hz", 20000.0f, 80000.0f, 0.0f);
        m.acoustic.absorptance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kAcoustic, "Hz", 20000.0f, 80000.0f, 0.65f);
        m.acoustic.angular_scattering_vs_rad = make_acoustic_ang();

        m.contact = {0.95f, 0.85f, 0.20f, false};
        RegisterMaterial(m);
    }

    // 7. Vegetation (Foliage: dark green RGB, HIGH 905 nm chlorophyll NIR reflectance!)
    {
        PhysicalMaterialRecord m;
        m.header = {BuiltinMaterialId::kVegetation, 1, "vegetation",
                    MaterialCategory::kVegetation, "gs_builtin_measured_v1", "Apache-2.0", false};
        m.optical.base_color = {0.14f, 0.32f, 0.11f};
        m.optical.metallic = 0.0f;
        m.optical.roughness = 0.72f;

        // Chlorophyll red-edge: high 905 nm NIR reflectance despite dark green visible RGB.
        m.lidar.reflectance_vs_wavelength_nm = ParameterCurve::FromPoints(
            MaterialDomain::kLidar, "nm", {{850.0f, 0.54f}, {905.0f, 0.52f}, {1550.0f, 0.25f}});
        m.lidar.transmittance_vs_wavelength_nm = ParameterCurve::FromPoints(
            MaterialDomain::kLidar, "nm", {{850.0f, 0.28f}, {905.0f, 0.28f}, {1550.0f, 0.18f}});
        m.lidar.absorptance_vs_wavelength_nm = ParameterCurve::FromPoints(
            MaterialDomain::kLidar, "nm", {{850.0f, 0.18f}, {905.0f, 0.20f}, {1550.0f, 0.57f}});
        m.lidar.angular_falloff_vs_rad = make_angular_lambert();

        m.radar.permittivity_real = 12.0f;
        m.radar.permittivity_imag = 3.0f;
        m.radar.base_rcs_dbm2 = -8.0f;
        m.radar.reflectance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kRadar, "Hz", 24e9f, 81e9f, 0.25f);
        m.radar.transmittance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kRadar, "Hz", 24e9f, 81e9f, 0.30f);
        m.radar.absorptance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kRadar, "Hz", 24e9f, 81e9f, 0.45f);

        m.acoustic.reflectance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kAcoustic, "Hz", 20000.0f, 80000.0f, 0.25f);
        m.acoustic.transmittance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kAcoustic, "Hz", 20000.0f, 80000.0f, 0.30f);
        m.acoustic.absorptance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kAcoustic, "Hz", 20000.0f, 80000.0f, 0.45f);
        m.acoustic.angular_scattering_vs_rad = make_acoustic_ang();

        m.contact = {0.60f, 0.50f, 0.05f, false};
        RegisterMaterial(m);
    }

    // 8. Road Marking Paint (Lane Lines)
    {
        PhysicalMaterialRecord m;
        m.header = {BuiltinMaterialId::kRoadMarkingPaint, 1, "road_marking_paint",
                    MaterialCategory::kRoad, "gs_builtin_measured_v1", "Apache-2.0", false};
        m.optical.base_color = {0.88f, 0.88f, 0.85f};
        m.optical.metallic = 0.0f;
        m.optical.roughness = 0.55f;

        m.lidar.reflectance_vs_wavelength_nm = ParameterCurve::FromPoints(
            MaterialDomain::kLidar, "nm", {{850.0f, 0.74f}, {905.0f, 0.72f}, {1550.0f, 0.65f}});
        m.lidar.transmittance_vs_wavelength_nm = ParameterCurve::Constant(
            MaterialDomain::kLidar, "nm", 850.0f, 1550.0f, 0.0f);
        m.lidar.absorptance_vs_wavelength_nm = ParameterCurve::FromPoints(
            MaterialDomain::kLidar, "nm", {{850.0f, 0.26f}, {905.0f, 0.28f}, {1550.0f, 0.35f}});
        m.lidar.retro_reflection_gain = 1.2f;
        m.lidar.retro_half_angle_rad = 0.35f;

        m.radar.permittivity_real = 4.2f;
        m.radar.permittivity_imag = 0.15f;
        m.radar.base_rcs_dbm2 = -14.0f;
        m.radar.reflectance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kRadar, "Hz", 24e9f, 81e9f, 0.36f);
        m.radar.transmittance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kRadar, "Hz", 24e9f, 81e9f, 0.0f);
        m.radar.absorptance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kRadar, "Hz", 24e9f, 81e9f, 0.64f);

        m.acoustic.reflectance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kAcoustic, "Hz", 20000.0f, 80000.0f, 0.86f);
        m.acoustic.transmittance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kAcoustic, "Hz", 20000.0f, 80000.0f, 0.0f);
        m.acoustic.absorptance_vs_freq_hz = ParameterCurve::Constant(
            MaterialDomain::kAcoustic, "Hz", 20000.0f, 80000.0f, 0.14f);
        m.acoustic.angular_scattering_vs_rad = make_acoustic_ang();

        m.contact = {0.72f, 0.62f, 0.06f, false};
        RegisterMaterial(m);
    }
}

}  // namespace gs
