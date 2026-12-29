// Self-contained FMI 2.0 Co-Simulation Test Vehicle FMU shared library (libfmi2_test_vehicle.so).
// Exports standard FMI 2.0 C ABI symbols so test_jolt_and_calibrated_dynamics exercises real
// dlopen() FMU co-simulation end-to-end without any external FMI SDK dependency.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <new>

extern "C" {

typedef void* fmi2Component;
typedef void* fmi2ComponentEnvironment;
typedef unsigned int fmi2ValueReference;
typedef double fmi2Real;
typedef int fmi2Integer;
typedef int fmi2Boolean;
typedef char fmi2Char;
typedef const fmi2Char* fmi2String;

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

}  // extern "C"

namespace {

enum class TestFaultMode {
    kNone = 0,
    kDiscardOnStep2 = 1,
    kErrorOnStep2 = 2,
    kFatalOnStep2 = 3,
    kPendingOnStep2 = 4,
    kStrictReadOnlyOutputs = 5,
    kFatalOnTerminate = 6,
};

struct TestVehicleFmuState {
    // Inputs (VR 0..3)
    double throttle = 0.0;
    double brake = 0.0;
    double steer_rad = 0.0;
    double road_mu = 0.95;

    // Outputs (VR 10..18)
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double yaw = 0.0;
    double pitch = 0.0;
    double roll = 0.0;
    double vx = 0.0;
    double vy = 0.0;
    double yaw_rate = 0.0;

    double sim_time = 0.0;
    bool initialized = false;
    TestFaultMode fault_mode = TestFaultMode::kNone;
    int step_count = 0;
    bool in_error_state = false;
    bool in_fatal_state = false;
};

std::atomic<int> g_get_real_after_error_count{0};
std::atomic<int> g_reset_call_count{0};
std::atomic<int> g_prefixed_instantiate_count{0};
std::atomic<int> g_terminate_after_fatal_count{0};
std::atomic<int> g_free_after_fatal_count{0};
std::atomic<int> g_road_mu_set_during_step_count{0};
std::atomic<double> g_last_init_road_mu{0.0};

}  // namespace

extern "C" {

#define FMI2_EXPORT __attribute__((visibility("default")))

FMI2_EXPORT void gs_test_fmu_reset_diagnostics() {
    g_get_real_after_error_count.store(0);
    g_reset_call_count.store(0);
    g_prefixed_instantiate_count.store(0);
    g_terminate_after_fatal_count.store(0);
    g_free_after_fatal_count.store(0);
    g_road_mu_set_during_step_count.store(0);
    g_last_init_road_mu.store(0.0);
}

FMI2_EXPORT int gs_test_fmu_get_real_after_error_count() {
    return g_get_real_after_error_count.load();
}

FMI2_EXPORT int gs_test_fmu_reset_call_count() {
    return g_reset_call_count.load();
}

FMI2_EXPORT int gs_test_fmu_prefixed_instantiate_count() {
    return g_prefixed_instantiate_count.load();
}

FMI2_EXPORT int gs_test_fmu_terminate_after_fatal_count() {
    return g_terminate_after_fatal_count.load();
}

FMI2_EXPORT int gs_test_fmu_free_after_fatal_count() {
    return g_free_after_fatal_count.load();
}

FMI2_EXPORT int gs_test_fmu_road_mu_set_during_step_count() {
    return g_road_mu_set_during_step_count.load();
}

FMI2_EXPORT double gs_test_fmu_last_init_road_mu() {
    return g_last_init_road_mu.load();
}

FMI2_EXPORT fmi2Component fmi2Instantiate(fmi2String instanceName,
                                          fmi2Type fmuType,
                                          fmi2String /*fmuGUID*/,
                                          fmi2String /*fmuResourceLocation*/,
                                          const fmi2CallbackFunctions* /*functions*/,
                                          fmi2Boolean /*visible*/,
                                          fmi2Boolean /*loggingOn*/) {
    if (fmuType != fmi2CoSimulation) {
        return nullptr;
    }
    auto* st = new (std::nothrow) TestVehicleFmuState();
    if (!st) return nullptr;
    if (instanceName) {
        if (std::strcmp(instanceName, "fault_discard_on_step2") == 0) {
            st->fault_mode = TestFaultMode::kDiscardOnStep2;
        } else if (std::strcmp(instanceName, "fault_error_on_step2") == 0) {
            st->fault_mode = TestFaultMode::kErrorOnStep2;
        } else if (std::strcmp(instanceName, "fault_fatal_on_step2") == 0) {
            st->fault_mode = TestFaultMode::kFatalOnStep2;
        } else if (std::strcmp(instanceName, "fault_pending_on_step2") == 0) {
            st->fault_mode = TestFaultMode::kPendingOnStep2;
        } else if (std::strcmp(instanceName, "strict_readonly_outputs") == 0) {
            st->fault_mode = TestFaultMode::kStrictReadOnlyOutputs;
        } else if (std::strcmp(instanceName, "fault_fatal_on_terminate") == 0) {
            st->fault_mode = TestFaultMode::kFatalOnTerminate;
        }
    }
    return st;
}

FMI2_EXPORT fmi2Status fmi2SetupExperiment(fmi2Component c,
                                           fmi2Boolean /*toleranceDefined*/,
                                           fmi2Real /*tolerance*/,
                                           fmi2Real startTime,
                                           fmi2Boolean /*stopTimeDefined*/,
                                           fmi2Real /*stopTime*/) {
    if (!c) return fmi2Error;
    auto* st = static_cast<TestVehicleFmuState*>(c);
    st->sim_time = startTime;
    return fmi2OK;
}

FMI2_EXPORT fmi2Status fmi2EnterInitializationMode(fmi2Component c) {
    if (!c) return fmi2Error;
    return fmi2OK;
}

FMI2_EXPORT fmi2Status fmi2ExitInitializationMode(fmi2Component c) {
    if (!c) return fmi2Error;
    auto* st = static_cast<TestVehicleFmuState*>(c);
    st->initialized = true;
    g_last_init_road_mu.store(st->road_mu);
    return fmi2OK;
}

FMI2_EXPORT fmi2Status fmi2SetReal(fmi2Component c,
                                   const fmi2ValueReference vr[],
                                   size_t nvr,
                                   const fmi2Real value[]) {
    if (!c || (!vr && nvr > 0) || (!value && nvr > 0)) return fmi2Error;
    auto* st = static_cast<TestVehicleFmuState*>(c);
    for (size_t i = 0; i < nvr; ++i) {
        if (st->fault_mode == TestFaultMode::kStrictReadOnlyOutputs && vr[i] >= 10) {
            // Strict FMI 2.0 FMU rejects writing to output variables immediately.
            return fmi2Error;
        }
        switch (vr[i]) {
            case 0: st->throttle = std::clamp(value[i], 0.0, 1.0); break;
            case 1: st->brake = std::clamp(value[i], 0.0, 1.0); break;
            case 2: st->steer_rad = std::clamp(value[i], -0.65, 0.65); break;
            case 3:
                if (st->initialized) {
                    g_road_mu_set_during_step_count.fetch_add(1);
                }
                st->road_mu = std::clamp(value[i], 0.1, 1.5);
                break;
            // Allow seeding initial pose/speed during initialization mode
            case 10: st->x = value[i]; break;
            case 11: st->y = value[i]; break;
            case 12: st->z = value[i]; break;
            case 13: st->yaw = value[i]; break;
            case 14: st->pitch = value[i]; break;
            case 15: st->roll = value[i]; break;
            case 16: st->vx = value[i]; break;
            case 17: st->vy = value[i]; break;
            case 18: st->yaw_rate = value[i]; break;
            default: break;
        }
    }
    return fmi2OK;
}

FMI2_EXPORT fmi2Status fmi2GetReal(fmi2Component c,
                                   const fmi2ValueReference vr[],
                                   size_t nvr,
                                   fmi2Real value[]) {
    if (!c || (!vr && nvr > 0) || (!value && nvr > 0)) return fmi2Error;
    auto* st = static_cast<TestVehicleFmuState*>(c);
    if (st->in_error_state) {
        g_get_real_after_error_count.fetch_add(1);
        return fmi2Error;
    }
    for (size_t i = 0; i < nvr; ++i) {
        switch (vr[i]) {
            case 0: value[i] = st->throttle; break;
            case 1: value[i] = st->brake; break;
            case 2: value[i] = st->steer_rad; break;
            case 3: value[i] = st->road_mu; break;
            case 10: value[i] = st->x; break;
            case 11: value[i] = st->y; break;
            case 12: value[i] = st->z; break;
            case 13: value[i] = st->yaw; break;
            case 14: value[i] = st->pitch; break;
            case 15: value[i] = st->roll; break;
            case 16: value[i] = st->vx; break;
            case 17: value[i] = st->vy; break;
            case 18: value[i] = st->yaw_rate; break;
            default: value[i] = 0.0; break;
        }
    }
    return fmi2OK;
}

FMI2_EXPORT fmi2Status fmi2DoStep(fmi2Component c,
                                  fmi2Real currentCommunicationPoint,
                                  fmi2Real communicationStepSize,
                                  fmi2Boolean /*noSetFMUStatePriorToCurrentPoint*/) {
    if (!c || communicationStepSize < 0.0) return fmi2Error;
    auto* st = static_cast<TestVehicleFmuState*>(c);
    ++st->step_count;

    if (st->step_count == 2) {
        if (st->fault_mode == TestFaultMode::kDiscardOnStep2) {
            return fmi2Discard;
        }
        if (st->fault_mode == TestFaultMode::kErrorOnStep2) {
            st->in_error_state = true;
            return fmi2Error;
        }
        if (st->fault_mode == TestFaultMode::kFatalOnStep2) {
            st->in_error_state = true;
            st->in_fatal_state = true;
            return fmi2Fatal;
        }
        if (st->fault_mode == TestFaultMode::kPendingOnStep2) {
            st->in_error_state = true;
            return fmi2Pending;
        }
    }

    constexpr double kWheelbase = 2.8;
    constexpr double kMaxDriveAccel = 4.5;
    constexpr double kMaxBrakeDecel = 9.0;
    constexpr double kAeroDrag = 0.00025;
    constexpr double kGravity = 9.81;

    const int substeps = std::max(1, static_cast<int>(std::ceil(communicationStepSize * 200.0)));
    const double dt = communicationStepSize / static_cast<double>(substeps);

    for (int s = 0; s < substeps; ++s) {
        double max_mu_accel = st->road_mu * kGravity;
        double a_drive = std::min(st->throttle * kMaxDriveAccel, max_mu_accel);
        double a_brake = std::min(st->brake * kMaxBrakeDecel, max_mu_accel);
        double a_drag = kAeroDrag * st->vx * std::abs(st->vx);

        double ax = a_drive - a_drag;
        if (st->vx > 1e-4) {
            ax -= std::min(a_brake, st->vx / dt);
        } else if (st->brake > 0.01) {
            ax = 0.0;
            st->vx = 0.0;
        }

        double vx_new = std::max(0.0, st->vx + ax * dt);
        double vx_mid = 0.5 * (st->vx + vx_new);

        // Dynamic bicycle yaw rate with realistic understeer gradient
        double k_us = 0.002;
        double r = (vx_mid / (kWheelbase * (1.0 + k_us * vx_mid * vx_mid))) *
                   std::tan(st->steer_rad);
        double ay = vx_mid * r;

        // First-order body pitch (squat/dive) & cornering roll response
        double target_pitch = -0.0045 * ax;  // Nose up (-) on accel, nose down (+) on brake
        double target_roll = 0.0065 * ay;    // Lean right (+) on left turn (+ay)
        st->pitch += (target_pitch - st->pitch) * std::min(1.0, dt * 8.0);
        st->roll += (target_roll - st->roll) * std::min(1.0, dt * 8.0);

        double yaw_mid = st->yaw + 0.5 * r * dt;
        st->x += vx_mid * std::cos(yaw_mid) * dt;
        st->y += vx_mid * std::sin(yaw_mid) * dt;
        st->yaw += r * dt;
        st->vx = vx_new;
        st->vy = 0.0;
        st->yaw_rate = r;
    }

    st->sim_time = currentCommunicationPoint + communicationStepSize;
    return fmi2OK;
}

FMI2_EXPORT fmi2Status fmi2Terminate(fmi2Component c) {
    if (!c) return fmi2Error;
    auto* st = static_cast<TestVehicleFmuState*>(c);
    if (st->in_fatal_state) {
        g_terminate_after_fatal_count.fetch_add(1);
        return fmi2Fatal;
    }
    if (st->fault_mode == TestFaultMode::kFatalOnTerminate) {
        st->in_fatal_state = true;
        return fmi2Fatal;
    }
    return fmi2OK;
}

FMI2_EXPORT fmi2Status fmi2Reset(fmi2Component c) {
    if (!c) return fmi2Error;
    g_reset_call_count.fetch_add(1);
    auto* st = static_cast<TestVehicleFmuState*>(c);
    *st = TestVehicleFmuState{};
    return fmi2OK;
}

FMI2_EXPORT void fmi2FreeInstance(fmi2Component c) {
    if (!c) return;
    auto* st = static_cast<TestVehicleFmuState*>(c);
    if (st->in_fatal_state) {
        g_free_after_fatal_count.fetch_add(1);
    }
    delete st;
}

// Prefixed FMI 2.0 symbol aliases (testing FMI2_FUNCTION_PREFIX = prefixed_test_fmu_)
FMI2_EXPORT fmi2Component prefixed_test_fmu_fmi2Instantiate(fmi2String instanceName,
                                                            fmi2Type fmuType,
                                                            fmi2String fmuGUID,
                                                            fmi2String fmuResourceLocation,
                                                            const fmi2CallbackFunctions* functions,
                                                            fmi2Boolean visible,
                                                            fmi2Boolean loggingOn) {
    g_prefixed_instantiate_count.fetch_add(1);
    return fmi2Instantiate(
        instanceName, fmuType, fmuGUID, fmuResourceLocation, functions, visible, loggingOn);
}

FMI2_EXPORT fmi2Status prefixed_test_fmu_fmi2SetupExperiment(fmi2Component c,
                                                             fmi2Boolean toleranceDefined,
                                                             fmi2Real tolerance,
                                                             fmi2Real startTime,
                                                             fmi2Boolean stopTimeDefined,
                                                             fmi2Real stopTime) {
    return fmi2SetupExperiment(c, toleranceDefined, tolerance, startTime, stopTimeDefined, stopTime);
}

FMI2_EXPORT fmi2Status prefixed_test_fmu_fmi2EnterInitializationMode(fmi2Component c) {
    return fmi2EnterInitializationMode(c);
}

FMI2_EXPORT fmi2Status prefixed_test_fmu_fmi2ExitInitializationMode(fmi2Component c) {
    return fmi2ExitInitializationMode(c);
}

FMI2_EXPORT fmi2Status prefixed_test_fmu_fmi2SetReal(fmi2Component c,
                                                     const fmi2ValueReference vr[],
                                                     size_t nvr,
                                                     const fmi2Real value[]) {
    return fmi2SetReal(c, vr, nvr, value);
}

FMI2_EXPORT fmi2Status prefixed_test_fmu_fmi2GetReal(fmi2Component c,
                                                     const fmi2ValueReference vr[],
                                                     size_t nvr,
                                                     fmi2Real value[]) {
    return fmi2GetReal(c, vr, nvr, value);
}

FMI2_EXPORT fmi2Status prefixed_test_fmu_fmi2DoStep(fmi2Component c,
                                                    fmi2Real currentCommunicationPoint,
                                                    fmi2Real communicationStepSize,
                                                    fmi2Boolean noSetFMUStatePriorToCurrentPoint) {
    return fmi2DoStep(
        c, currentCommunicationPoint, communicationStepSize, noSetFMUStatePriorToCurrentPoint);
}

FMI2_EXPORT fmi2Status prefixed_test_fmu_fmi2Terminate(fmi2Component c) {
    return fmi2Terminate(c);
}

FMI2_EXPORT fmi2Status prefixed_test_fmu_fmi2Reset(fmi2Component c) {
    return fmi2Reset(c);
}

FMI2_EXPORT void prefixed_test_fmu_fmi2FreeInstance(fmi2Component c) {
    fmi2FreeInstance(c);
}

}  // extern "C"
