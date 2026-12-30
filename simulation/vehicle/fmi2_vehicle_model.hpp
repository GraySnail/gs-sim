#pragma once

#include <cstddef>
#include <cstdint>
#include <stddef.h>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "engine/core/math/math_types.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"
#include "simulation/vehicle/four_wheel_dynamics.hpp"
#include "simulation/vehicle/vehicle_dynamics.hpp"

// ---------------------------------------------------------------------------
// Standard FMI 2.0 Co-Simulation C ABI Definitions (Zero External Dependencies)
// Conforms to Modelica Association FMI 2.0.x Standard Specification
// (fmi2TypesPlatform.h and complete fmi2FunctionTypes.h).
// Guarded with official Modelica FMI 2.0 include guards so downstream code can
// include official FMI 2.0 headers in either order without ABI collisions.
// ---------------------------------------------------------------------------
#ifndef fmi2TypesPlatform_h
#define fmi2TypesPlatform_h

#ifdef __cplusplus
extern "C" {
#endif

#ifndef fmi2TypesPlatform
#define fmi2TypesPlatform "default"
#endif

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

#ifndef fmi2True
#define fmi2True 1
#endif
#ifndef fmi2False
#define fmi2False 0
#endif

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // fmi2TypesPlatform_h

#ifndef fmi2FunctionTypes_h
#define fmi2FunctionTypes_h

#ifdef __cplusplus
extern "C" {
#endif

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

typedef enum {
    fmi2DoStepStatus = 0,
    fmi2PendingStatus = 1,
    fmi2LastSuccessfulTime = 2,
    fmi2Terminated = 3,
} fmi2StatusKind;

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

typedef struct {
    fmi2Boolean newDiscreteStatesNeeded;
    fmi2Boolean terminateSimulation;
    fmi2Boolean nominalsOfContinuousStatesChanged;
    fmi2Boolean valuesOfContinuousStatesChanged;
    fmi2Boolean nextEventTimeDefined;
    fmi2Real nextEventTime;
} fmi2EventInfo;

// Common FMI 2.0 function types (official Modelica FMI 2.0.x signatures)
typedef const char* fmi2GetTypesPlatformTYPE(void);
typedef const char* fmi2GetVersionTYPE(void);
typedef fmi2Status fmi2SetDebugLoggingTYPE(fmi2Component, fmi2Boolean, size_t, const fmi2String[]);
typedef fmi2Component fmi2InstantiateTYPE(fmi2String,
                                          fmi2Type,
                                          fmi2String,
                                          fmi2String,
                                          const fmi2CallbackFunctions*,
                                          fmi2Boolean,
                                          fmi2Boolean);
typedef void fmi2FreeInstanceTYPE(fmi2Component);
typedef fmi2Status fmi2SetupExperimentTYPE(
    fmi2Component, fmi2Boolean, fmi2Real, fmi2Real, fmi2Boolean, fmi2Real);
typedef fmi2Status fmi2EnterInitializationModeTYPE(fmi2Component);
typedef fmi2Status fmi2ExitInitializationModeTYPE(fmi2Component);
typedef fmi2Status fmi2TerminateTYPE(fmi2Component);
typedef fmi2Status fmi2ResetTYPE(fmi2Component);
typedef fmi2Status fmi2GetRealTYPE(fmi2Component, const fmi2ValueReference[], size_t, fmi2Real[]);
typedef fmi2Status fmi2GetIntegerTYPE(fmi2Component,
                                      const fmi2ValueReference[],
                                      size_t,
                                      fmi2Integer[]);
typedef fmi2Status fmi2GetBooleanTYPE(fmi2Component,
                                      const fmi2ValueReference[],
                                      size_t,
                                      fmi2Boolean[]);
typedef fmi2Status fmi2GetStringTYPE(fmi2Component,
                                     const fmi2ValueReference[],
                                     size_t,
                                     fmi2String[]);
typedef fmi2Status fmi2SetRealTYPE(fmi2Component,
                                   const fmi2ValueReference[],
                                   size_t,
                                   const fmi2Real[]);
typedef fmi2Status fmi2SetIntegerTYPE(fmi2Component,
                                      const fmi2ValueReference[],
                                      size_t,
                                      const fmi2Integer[]);
typedef fmi2Status fmi2SetBooleanTYPE(fmi2Component,
                                      const fmi2ValueReference[],
                                      size_t,
                                      const fmi2Boolean[]);
typedef fmi2Status fmi2SetStringTYPE(fmi2Component,
                                     const fmi2ValueReference[],
                                     size_t,
                                     const fmi2String[]);
typedef fmi2Status fmi2GetFMUstateTYPE(fmi2Component, fmi2FMUstate*);
typedef fmi2Status fmi2SetFMUstateTYPE(fmi2Component, fmi2FMUstate);
typedef fmi2Status fmi2FreeFMUstateTYPE(fmi2Component, fmi2FMUstate*);
typedef fmi2Status fmi2SerializedFMUstateSizeTYPE(fmi2Component, fmi2FMUstate, size_t*);
typedef fmi2Status fmi2SerializeFMUstateTYPE(fmi2Component, fmi2FMUstate, fmi2Byte[], size_t);
typedef fmi2Status fmi2DeSerializeFMUstateTYPE(fmi2Component,
                                               const fmi2Byte[],
                                               size_t,
                                               fmi2FMUstate*);
typedef fmi2Status fmi2GetDirectionalDerivativeTYPE(fmi2Component,
                                                    const fmi2ValueReference[],
                                                    size_t,
                                                    const fmi2ValueReference[],
                                                    size_t,
                                                    const fmi2Real[],
                                                    fmi2Real[]);

// Model Exchange FMI 2.0 function types
typedef fmi2Status fmi2EnterEventModeTYPE(fmi2Component);
typedef fmi2Status fmi2NewDiscreteStatesTYPE(fmi2Component, fmi2EventInfo*);
typedef fmi2Status fmi2EnterContinuousTimeModeTYPE(fmi2Component);
typedef fmi2Status fmi2CompletedIntegratorStepTYPE(fmi2Component,
                                                   fmi2Boolean,
                                                   fmi2Boolean*,
                                                   fmi2Boolean*);
typedef fmi2Status fmi2SetTimeTYPE(fmi2Component, fmi2Real);
typedef fmi2Status fmi2SetContinuousStatesTYPE(fmi2Component, const fmi2Real[], size_t);
typedef fmi2Status fmi2GetDerivativesTYPE(fmi2Component, fmi2Real[], size_t);
typedef fmi2Status fmi2GetEventIndicatorsTYPE(fmi2Component, fmi2Real[], size_t);
typedef fmi2Status fmi2GetContinuousStatesTYPE(fmi2Component, fmi2Real[], size_t);
typedef fmi2Status fmi2GetNominalsOfContinuousStatesTYPE(fmi2Component, fmi2Real[], size_t);

// Co-Simulation FMI 2.0 function types
typedef fmi2Status fmi2SetRealInputDerivativesTYPE(fmi2Component,
                                                   const fmi2ValueReference[],
                                                   size_t,
                                                   const fmi2Integer[],
                                                   const fmi2Real[]);
typedef fmi2Status fmi2GetRealOutputDerivativesTYPE(fmi2Component,
                                                    const fmi2ValueReference[],
                                                    size_t,
                                                    const fmi2Integer[],
                                                    fmi2Real[]);
typedef fmi2Status fmi2DoStepTYPE(fmi2Component, fmi2Real, fmi2Real, fmi2Boolean);
typedef fmi2Status fmi2CancelStepTYPE(fmi2Component);
typedef fmi2Status fmi2GetStatusTYPE(fmi2Component, const fmi2StatusKind, fmi2Status*);
typedef fmi2Status fmi2GetRealStatusTYPE(fmi2Component, const fmi2StatusKind, fmi2Real*);
typedef fmi2Status fmi2GetIntegerStatusTYPE(fmi2Component, const fmi2StatusKind, fmi2Integer*);
typedef fmi2Status fmi2GetBooleanStatusTYPE(fmi2Component, const fmi2StatusKind, fmi2Boolean*);
typedef fmi2Status fmi2GetStringStatusTYPE(fmi2Component, const fmi2StatusKind, fmi2String*);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // fmi2FunctionTypes_h

namespace gs {

// Value-reference mapping for standard automotive FMI 2.0 Co-Simulation vehicle FMUs.
struct Fmi2VehicleVariableMap {
    // Inputs
    fmi2ValueReference vr_throttle = 0;
    fmi2ValueReference vr_brake = 1;
    fmi2ValueReference vr_steer_rad = 2;
    fmi2ValueReference vr_road_mu = 3;

    // Optional terrain/road inputs (populated from modelDescription.xml when declared)
    fmi2ValueReference vr_ground_z = 4;
    fmi2ValueReference vr_ground_slope_x = 5;
    fmi2ValueReference vr_ground_slope_y = 6;
    fmi2ValueReference vr_ground_pitch = 7;
    fmi2ValueReference vr_ground_roll = 8;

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

struct Fmi2ScalarVariable {
    std::string name;
    fmi2ValueReference vr = 0;
    std::string causality;
    std::string variability;
    std::string initial;
    bool is_real = false;
};

struct Fmi2ModelDescription {
    std::string fmi_version;
    std::string model_name;
    std::string model_identifier;
    std::string guid;
    std::map<std::string, fmi2ValueReference> name_to_vr;
    std::map<std::string, Fmi2ScalarVariable> variables;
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

// Complete checkpoint state for FMI 2.0 Co-Simulation vehicle model (cached chassis + optional binary FMU state).
struct Fmi2CheckpointState {
    bool initialized = false;
    float road_mu = 0.95f;
    bool has_last_ground_contact = false;
    WheelGroundContact last_ground_contact{};
    float last_ground_slope_x = 0.0f;
    float last_ground_slope_y = 0.0f;
    double last_fmu_raw_z = 0.0;
    bool fmu_faulted = false;
    bool fmu_fatal = false;
    fmi2Status last_status = fmi2OK;
    std::string last_error;
    VehicleChassisState chassis_state{};
    bool has_fmu_state_blob = false;
    std::vector<uint8_t> fmu_state_blob;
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

    // Reset the FMU to initial state (calls fmi2Reset when available, or re-instantiates).
    bool Reset(std::string* err_out = nullptr);

    // Fault / status diagnostics from FMI 2.0 calls.
    bool IsFaulted() const { return fmu_faulted_; }
    fmi2Status LastStatus() const { return last_status_; }
    const std::string& LastError() const { return last_error_; }

    void SetRoadFriction(float mu) { road_mu_ = mu; }
    float RoadFriction() const { return road_mu_; }

    // Optional terrain/road contact query hook (feeds elevation, slope, and friction into FMU).
    void SetGroundQueryCallback(GroundContactQueryFn cb);
    const WheelGroundContact& LastGroundContact() const { return last_ground_contact_; }
    bool HasLastGroundContact() const { return has_last_ground_contact_; }
    float LastGroundSlopeX() const { return last_ground_slope_x_; }
    float LastGroundSlopeY() const { return last_ground_slope_y_; }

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
    void CommitSolvedState(const Transform3f& pose,
                           const Vec3f& vel,
                           const Vec3f& ang_vel) override;

    const Fmi2VehicleVariableMap& VariableMap() const { return config_.vr_map; }

    // Checkpoint export/import (captures cached chassis state + native FMU binary blob when supported).
    bool SupportsNativeFmuStateSerialization() const;
    Fmi2CheckpointState ExportCheckpointState() const;
    bool ImportCheckpointState(const Fmi2CheckpointState& cp, std::string* err_out = nullptr);

private:
    void InitializeChassisState();
    void Shutdown();
    bool RunInitializationSequence(std::string* err_out);
    void RecordFmiFault(const char* op_name, fmi2Status status);
    bool ResolveLibraryPath(std::string* so_path_out,
                            std::string* resource_uri_out,
                            std::string* err_out);

    EntityId vehicle_id_{};
    Fmi2VehicleConfig config_{};
    Transform3f initial_pose_ = Transform3f::Identity();
    float initial_speed_mps_ = 0.0f;
    float road_mu_ = 0.95f;
    std::string model_name_;
    std::string model_identifier_;
    std::string resource_uri_;
    std::string temp_extract_dir_;

    GroundContactQueryFn ground_query_cb_;
    WheelGroundContact last_ground_contact_{};
    bool has_last_ground_contact_ = false;
    float last_ground_slope_x_ = 0.0f;
    float last_ground_slope_y_ = 0.0f;
    double last_fmu_raw_z_ = 0.0;

    // Optional variable presence & mutability flags (all true for direct .so; refined from XML)
    bool has_road_mu_ = true;
    bool road_mu_settable_in_step_ = true;
    bool has_ground_z_ = false;
    bool has_ground_slope_x_ = false;
    bool has_ground_slope_y_ = false;
    bool has_ground_pitch_ = false;
    bool has_ground_roll_ = false;
    bool has_z_ = true;
    bool has_pitch_ = true;
    bool has_roll_ = true;
    bool has_vy_ = true;
    bool has_yaw_rate_ = true;

    // Initial-mode output seeding flags (true for direct .so; exact/approx only for XML FMUs)
    bool can_seed_x_ = true;
    bool can_seed_y_ = true;
    bool can_seed_z_ = true;
    bool can_seed_yaw_ = true;
    bool can_seed_vx_ = true;

    void* dl_handle_ = nullptr;
    fmi2Component component_ = nullptr;
    fmi2CallbackFunctions callbacks_{};
    bool initialized_ = false;
    bool terminated_ = false;
    bool fmu_faulted_ = false;
    bool fmu_fatal_ = false;
    fmi2Status last_status_ = fmi2OK;
    std::string last_error_;

    // Resolved FMI 2.0 C function pointers
    fmi2InstantiateTYPE* fn_instantiate_ = nullptr;
    fmi2SetupExperimentTYPE* fn_setup_experiment_ = nullptr;
    fmi2EnterInitializationModeTYPE* fn_enter_init_ = nullptr;
    fmi2ExitInitializationModeTYPE* fn_exit_init_ = nullptr;
    fmi2SetRealTYPE* fn_set_real_ = nullptr;
    fmi2GetRealTYPE* fn_get_real_ = nullptr;
    fmi2DoStepTYPE* fn_do_step_ = nullptr;
    fmi2TerminateTYPE* fn_terminate_ = nullptr;
    fmi2FreeInstanceTYPE* fn_free_instance_ = nullptr;
    fmi2ResetTYPE* fn_reset_ = nullptr;
    fmi2GetFMUstateTYPE* fn_get_fmu_state_ = nullptr;
    fmi2SetFMUstateTYPE* fn_set_fmu_state_ = nullptr;
    fmi2FreeFMUstateTYPE* fn_free_fmu_state_ = nullptr;
    fmi2SerializedFMUstateSizeTYPE* fn_serialized_fmu_state_size_ = nullptr;
    fmi2SerializeFMUstateTYPE* fn_serialize_fmu_state_ = nullptr;
    fmi2DeSerializeFMUstateTYPE* fn_deserialize_fmu_state_ = nullptr;

    VehicleChassisState state_{};
};

}  // namespace gs
