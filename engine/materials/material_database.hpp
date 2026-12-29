#pragma once

#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "engine/core/interfaces/sim_interfaces.hpp"
#include "engine/core/types/common_types.hpp"

namespace gs {

// Built-in physical material IDs registered by default in MaterialDatabase.
namespace BuiltinMaterialId {
constexpr uint32_t kAsphalt = 1;
constexpr uint32_t kConcrete = 2;
constexpr uint32_t kCarPaint = 3;
constexpr uint32_t kAutomotiveGlass = 4;
constexpr uint32_t kRetroreflectiveSign = 5;
constexpr uint32_t kPedestrianRubber = 6;
constexpr uint32_t kVegetation = 7;
constexpr uint32_t kRoadMarkingPaint = 8;
}  // namespace BuiltinMaterialId

enum class CurveInterpolation : uint8_t {
    kLinear = 0,
    kNearest = 1,
    kStep = 2,
};

enum class CurveOutOfBoundsPolicy : uint8_t {
    kClamp = 0,
    kError = 1,
    kZero = 2,
};

struct CurveSample {
    float x = 0.0f;
    float y = 0.0f;
};

struct ParameterCurve {
    MaterialDomain domain = MaterialDomain::kOptical;
    std::string input_unit;           // e.g. "nm", "Hz", "rad"
    std::string angle_reference = "surface_normal";
    std::string measurement_condition = "standard_lab";
    float min_bound = 0.0f;
    float max_bound = 0.0f;
    CurveInterpolation interpolation = CurveInterpolation::kLinear;
    CurveOutOfBoundsPolicy oob_policy = CurveOutOfBoundsPolicy::kClamp;
    bool is_approximate = false;
    std::vector<CurveSample> samples;

    bool IsEmpty() const { return samples.empty(); }
    bool Validate(std::string* error_out = nullptr) const;
    std::optional<float> Evaluate(float x, bool* out_of_bounds = nullptr) const;

    static ParameterCurve Constant(MaterialDomain domain, const std::string& unit,
                                   float min_x, float max_x, float value);
    static ParameterCurve FromPoints(MaterialDomain domain, const std::string& unit,
                                     std::vector<CurveSample> pts,
                                     CurveOutOfBoundsPolicy oob = CurveOutOfBoundsPolicy::kClamp);
};

struct MaterialTemplateHeader {
    uint32_t material_id = 0;
    uint32_t version = 1;
    std::string name;
    MaterialCategory category = MaterialCategory::kRoad;
    std::string source;
    std::string license;
    bool is_approximate = false;
};

struct OpticalMaterialParams {
    Vec3f base_color{0.5f, 0.5f, 0.5f};
    float metallic = 0.0f;
    float roughness = 0.5f;
    float clearcoat = 0.0f;
    float clearcoat_roughness = 0.1f;
    float clearcoat_ior = 1.5f;
    float metallic_flake_scale = 0.0f;
    float ior = 1.5f;
    float transmission = 0.0f;
    float absorption_coeff_inv_m = 0.0f;  // Homogeneous medium: exp(-absorption_coeff * path_length)
    float thickness_m = 0.0f;             // Default optical path length when query.path_length_m == 0
    bool is_thin_sheet = false;
    Vec3f emissive{0.0f, 0.0f, 0.0f};
    bool is_approximate = false;
};

struct LidarMaterialParams {
    // Strictly decoupled from RGB optical albedo. Must cover 905 nm and 1550 nm.
    ParameterCurve reflectance_vs_wavelength_nm;
    ParameterCurve transmittance_vs_wavelength_nm;
    ParameterCurve absorptance_vs_wavelength_nm;
    ParameterCurve angular_falloff_vs_rad;  // Relative multiplier vs incidence angle [0, pi/2]
    float retro_reflection_gain = 0.0f;     // Directional retro-reflective gain (separate from R+T+A<=1)
    float retro_half_angle_rad = 0.25f;     // Half-angle over which retro-reflection is strong
    float absorption_coeff_inv_m = 0.0f;    // Optional homogeneous NIR absorption for glass
    bool is_approximate = false;
};

struct RadarMaterialParams {
    float reference_frequency_hz = 77.0e9f;
    float permittivity_real = 4.0f;
    float permittivity_imag = 0.1f;
    float conductivity_s_per_m = 0.0f;
    float surface_roughness_m = 0.001f;
    float base_rcs_dbm2 = 0.0f;
    ParameterCurve reflectance_vs_freq_hz;
    ParameterCurve transmittance_vs_freq_hz;
    ParameterCurve absorptance_vs_freq_hz;
    bool is_approximate = false;
};

struct AcousticMaterialParams {
    ParameterCurve reflectance_vs_freq_hz;
    ParameterCurve transmittance_vs_freq_hz;
    ParameterCurve absorptance_vs_freq_hz;
    ParameterCurve angular_scattering_vs_rad;
    float acoustic_impedance_rayl = 1.0e6f;
    float surface_roughness_m = 0.001f;
    bool is_approximate = false;
};

struct ContactMaterialParams {
    float static_friction = 0.8f;
    float dynamic_friction = 0.7f;
    float restitution = 0.1f;
    bool is_approximate = false;
};

struct PhysicalMaterialRecord {
    MaterialTemplateHeader header{};

    bool has_optical = true;
    OpticalMaterialParams optical{};

    bool has_lidar = true;
    LidarMaterialParams lidar{};

    bool has_radar = true;
    RadarMaterialParams radar{};

    bool has_acoustic = true;
    AcousticMaterialParams acoustic{};

    bool has_contact = true;
    ContactMaterialParams contact{};

    bool HasDomain(MaterialDomain domain) const;
    bool IsDomainApproximate(MaterialDomain domain) const;
};

// Read-only resolved view returned by Resolve(material_id, domain, version).
struct ResolvedMaterialDomain {
    bool valid = false;
    std::string error;
    MaterialTemplateHeader header{};
    MaterialDomain domain = MaterialDomain::kOptical;
    bool domain_approximate = false;
    const PhysicalMaterialRecord* record = nullptr;
};

class MaterialDatabase : public IMaterialDatabase {
public:
    static constexpr float kEnergyConservationEpsilon = 1e-4f;

    explicit MaterialDatabase(bool register_builtins = true);
    ~MaterialDatabase() override = default;

    // Validate energy conservation, non-negativity, curve bounds, and parameter ranges.
    static bool ValidateRecord(const PhysicalMaterialRecord& record, std::string* error_out = nullptr);

    // Register a material record at (header.material_id, header.version).
    // Preserves previously registered versions of the same material_id.
    bool RegisterMaterial(const PhysicalMaterialRecord& record, std::string* error_out = nullptr);

    // Publish an updated version of an existing material_id (auto-increments version, keeps old versions).
    std::optional<MaterialHandle> PublishNewVersion(uint32_t material_id,
                                                    PhysicalMaterialRecord updated_record,
                                                    std::string* error_out = nullptr);

    // Resolve a read-only domain entry at exact (material_id, version).
    ResolvedMaterialDomain Resolve(MaterialHandle handle, MaterialDomain domain) const;

    // Startup calibration gate: verifies material exists, has domain, and is not approximate when strict.
    bool CheckStrictCalibrationGate(MaterialHandle handle, MaterialDomain domain,
                                    bool strict_calibration,
                                    std::string* error_out = nullptr) const;

    // IMaterialDatabase contract: strictly const, never mutates shared templates,
    // never double-counts atmospheric fog/rain attenuation inside surface response.
    MaterialEvalResult Evaluate(MaterialHandle handle,
                                const DynamicSurfaceState& surface_state,
                                const MaterialQuery& query) const override;

    // Lookup helpers.
    std::optional<MaterialHandle> LatestHandle(uint32_t material_id) const;
    std::optional<MaterialHandle> FindByName(const std::string& name) const;
    std::vector<uint32_t> ListVersions(uint32_t material_id) const;
    size_t TotalRecords() const;

    void RegisterBuiltinMaterials();

private:
    struct MaterialKey {
        uint32_t material_id = 0;
        uint32_t version = 0;

        bool operator<(const MaterialKey& o) const {
            return material_id != o.material_id ? material_id < o.material_id
                                                : version < o.version;
        }
    };

    const PhysicalMaterialRecord* FindRecordLocked(MaterialHandle handle) const;

    static float FresnelSchlick(float cos_theta, float ior);

    mutable std::mutex mutex_;
    // std::map preserves pointer stability on insertion so old versions remain valid for in-flight reads.
    std::map<MaterialKey, PhysicalMaterialRecord> records_;
    std::unordered_map<uint32_t, uint32_t> latest_versions_;
    std::unordered_map<std::string, uint32_t> name_to_id_;
};

}  // namespace gs
