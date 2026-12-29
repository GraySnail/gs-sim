#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "engine/core/math/math_types.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"
#include "simulation/vehicle/vehicle_dynamics.hpp"

// ---------------------------------------------------------------------------
// Standard FMI 2.0 Co-Simulation C ABI Definitions (Zero External Dependencies)
// Conforms to Modelica Association FMI 2.0.x Standard Specification.
// ---------------------------------------------------------------------------
extern "C" {

typedef void* fmi2Component;
typedef void* fmi2ComponentEnvironment;
typedef void* fmi2FMUstate;
typedef unsigned int fmi2ValueReference;
typedef double fmi2Real;
typedef int fmi2Integer;
typedef int fmi2Boolean;
typedef char fmi2Char;
typedef const fmi2Char* fmi2String;
typedef char fmi2Byte;

constexpr fmi2Boolean fmi2True = 1;
constexpr fmi2Boolean fmi2False = 0;

typedef enum {
    fmi2OK = 0,
    fmi2Warning = 1,
    fmi2Discard = 2,
    fmi2Error = 3,
    fmi2Fatal = 4,
    fmi2Pending = 5,
} fmi2Status;

typedef enum {
    fmi2ModelExchange = 0,
    fmi2CoSimulation = 1,
} fmi2Type;

typedef void (*fmi2CallbackLogger)(fmi2ComponentEnvironment,
                                   fmi2String,
                                   fmi2Status,
                                   fmi2String,
                                   fmi2String,
                                   ...);
typedef void* (*fmi2CallbackAllocateMemory)(size_t, size_t);
typedef void (*fmi2CallbackFreeMemory)(void*);
typedef void (*fmi2StepFinished)(fmi2ComponentEnvironment, fmi2Status);

typedef struct {
    fmi2CallbackLogger logger;
    fmi2CallbackAllocateMemory allocateMemory;
    fmi2CallbackFreeMemory freeMemory;
    fmi2StepFinished stepFinished;
    fmi2ComponentEnvironment componentEnvironment;
} fmi2CallbackFunctions;

typedef fmi2Component (*fmi2InstantiateTYPE)(fmi2String instanceName,
                                             fmi2Type fmuType,
                                             fmi2String fmuGUID,
                                             fmi2String fmuResourceLocation,
                                             const fmi2CallbackFunctions* functions,
                                             fmi2Boolean visible,
                                             fmi2Boolean loggingOn);

typedef fmi2Status (*fmi2SetupExperimentTYPE)(fmi2Component c,
                                              fmi2Boolean toleranceDefined,
                                              fmi2Real tolerance,
                                              fmi2Real startTime,
                                              fmi2Boolean stopTimeDefined,
                                              fmi2Real stopTime);

typedef fmi2Status (*fmi2EnterInitializationModeTYPE)(fmi2Component c);
typedef fmi2Status (*fmi2ExitInitializationModeTYPE)(fmi2Component c);
typedef fmi2Status (*fmi2TerminateTYPE)(fmi2Component c);
typedef fmi2Status (*fmi2ResetTYPE)(fmi2Component c);
typedef void (*fmi2FreeInstanceTYPE)(fmi2Component c);

typedef fmi2Status (*fmi2SetRealTYPE)(fmi2Component c,
                                      const fmi2ValueReference vr[],
                                      size_t nvr,
                                      const fmi2Real value[]);

typedef fmi2Status (*fmi2GetRealTYPE)(fmi2Component c,
                                      const fmi2ValueReference vr[],
                                      size_t nvr,
                                      fmi2Real value[]);

typedef fmi2Status (*fmi2DoStepTYPE)(fmi2Component c,
                                     fmi2Real currentCommunicationPoint,
                                     fmi2Real communicationStepSize,
                                     fmi2Boolean noSetFMUStatePriorToCurrentPoint);

}  // extern "C"

namespace gs {

// Value-reference mapping for standard automotive FMI 2.0 Co-Simulation vehicle FMUs.
struct Fmi2VehicleVariableMap {
    // Inputs
    fmi2ValueReference vr_throttle = 0;
    fmi2ValueReference vr_brake = 1;
    fmi2ValueReference vr_steer_rad = 2;
    fmi2ValueReference vr_road_mu = 3;

    // Outputs
    fmi2ValueReference vr_x = 10;
    fmi2ValueReference vr_y = 11;
    fmi2ValueReference vr_z = 12;
    fmi2ValueReference vr_yaw = 13;
    fmi2ValueReference vr_pitch = 14;
    fmi2ValueReference vr_roll = 15;
    fmi2ValueReference vr_vx = 16;
    fmi2ValueReference vr_vy = 17;
    fmi2ValueReference vr_yaw_rate = 18;
};

struct Fmi2ModelDescription {
    std::string model_name;
    std::string model_identifier;
    std::string guid;
    std::map<std::string, fmi2ValueReference> name_to_vr;
};

struct Fmi2VehicleConfig {
    std::string fmu_or_so_path;  // Path to Linux x86_64 .so, unpacked .fmu dir, or zipped .fmu file
    std::string instance_name = "gs_ego_fmu";
    std::string guid = "{gs-sim-fmi2-default}";
    Fmi2VehicleVariableMap vr_map{};
    float steering_ratio = 15.2f;
    float wheel_radius_m = 0.334f;
    float mass_kg = 1700.0f;
    double start_time_s = 0.0;
};

// Standard FMI 2.0 Co-Simulation vehicle model adapter implementing IVehicleDynamicsModel.
// Dynamically loads Linux x86_64 FMU shared libraries via dlopen() with zero external deps.
class Fmi2VehicleDynamicsModel final : public IVehicleDynamicsModel {
public:
    Fmi2VehicleDynamicsModel(EntityId vehicle_id,
                             const Fmi2VehicleConfig& config,
                             const Transform3f& initial_pose = Transform3f::Identity(),
                             float initial_speed_mps = 0.0f);
    ~Fmi2VehicleDynamicsModel() override;

    Fmi2VehicleDynamicsModel(const Fmi2VehicleDynamicsModel&) = delete;
    Fmi2VehicleDynamicsModel& operator=(const Fmi2VehicleDynamicsModel&) = delete;

    // Parse an FMI 2.0 modelDescription.xml string to extract GUID, modelIdentifier, and VRs.
    static bool ParseModelDescriptionXml(const std::string& xml_content,
                                         Fmi2ModelDescription* out,
                                         std::string* err_out = nullptr);

    // Load & initialize the FMU shared library. Must succeed before calling Step().
    bool Initialize(std::string* err_out = nullptr);
    bool IsInitialized() const { return initialized_; }

    void SetRoadFriction(float mu) { road_mu_ = mu; }
    float RoadFriction() const { return road_mu_; }

    std::string ModelName() const override {
        return model_name_.empty() ? "fmi2/co_simulation" : ("fmi2/" + model_name_);
    }
    bool ProvidesAnalyticSegments() const override { return false; }

    MotionSegment Step(RationalTime t_start,
                       RationalTime t_end,
                       const LatchedDomainValues& latched,
                       VehicleControlManager* control_mgr = nullptr) override;

    const VehicleChassisState& State() const override { return state_; }
    void SetWheelFault(size_t wheel_index, bool fault) override;

    const Fmi2VehicleVariableMap& VariableMap() const { return config_.vr_map; }

private:
    void Shutdown();
    bool ResolveLibraryPath(std::string* so_path_out,
                            std::string* resource_uri_out,
                            std::string* err_out);

    Fmi2VehicleConfig config_{};
    Transform3f initial_pose_ = Transform3f::Identity();
    float initial_speed_mps_ = 0.0f;
    float road_mu_ = 0.95f;
    std::string model_name_;
    std::string temp_extract_dir_;

    void* dl_handle_ = nullptr;
    fmi2Component component_ = nullptr;
    fmi2CallbackFunctions callbacks_{};
    bool initialized_ = false;
    bool terminated_ = false;

    // Resolved FMI 2.0 C function pointers
    fmi2InstantiateTYPE fn_instantiate_ = nullptr;
    fmi2SetupExperimentTYPE fn_setup_experiment_ = nullptr;
    fmi2EnterInitializationModeTYPE fn_enter_init_ = nullptr;
    fmi2ExitInitializationModeTYPE fn_exit_init_ = nullptr;
    fmi2SetRealTYPE fn_set_real_ = nullptr;
    fmi2GetRealTYPE fn_get_real_ = nullptr;
    fmi2DoStepTYPE fn_do_step_ = nullptr;
    fmi2TerminateTYPE fn_terminate_ = nullptr;
    fmi2FreeInstanceTYPE fn_free_instance_ = nullptr;
    fmi2ResetTYPE fn_reset_ = nullptr;

    VehicleChassisState state_{};
};

}  // namespace gs
