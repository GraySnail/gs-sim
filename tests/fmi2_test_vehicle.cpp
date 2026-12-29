// Self-contained FMI 2.0 Co-Simulation Test Vehicle FMU shared library (libfmi2_test_vehicle.so).
// Exports standard FMI 2.0 C ABI symbols so test_jolt_and_calibrated_dynamics exercises real
// dlopen() FMU co-simulation end-to-end without any external FMI SDK dependency.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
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

namespace {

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
};

}  // namespace

#define FMI2_EXPORT __attribute__((visibility("default")))

FMI2_EXPORT fmi2Component fmi2Instantiate(fmi2String /*instanceName*/,
                                          fmi2Type fmuType,
                                          fmi2String /*fmuGUID*/,
                                          fmi2String /*fmuResourceLocation*/,
                                          const fmi2CallbackFunctions* /*functions*/,
                                          fmi2Boolean /*visible*/,
                                          fmi2Boolean /*loggingOn*/) {
    if (fmuType != fmi2CoSimulation) {
        return nullptr;
    }
    return new (std::nothrow) TestVehicleFmuState();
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
    static_cast<TestVehicleFmuState*>(c)->initialized = true;
    return fmi2OK;
}

FMI2_EXPORT fmi2Status fmi2SetReal(fmi2Component c,
                                   const fmi2ValueReference vr[],
                                   size_t nvr,
                                   const fmi2Real value[]) {
    if (!c || (!vr && nvr > 0) || (!value && nvr > 0)) return fmi2Error;
    auto* st = static_cast<TestVehicleFmuState*>(c);
    for (size_t i = 0; i < nvr; ++i) {
        switch (vr[i]) {
            case 0: st->throttle = std::clamp(value[i], 0.0, 1.0); break;
            case 1: st->brake = std::clamp(value[i], 0.0, 1.0); break;
            case 2: st->steer_rad = std::clamp(value[i], -0.65, 0.65); break;
            case 3: st->road_mu = std::clamp(value[i], 0.1, 1.5); break;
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
    return fmi2OK;
}

FMI2_EXPORT fmi2Status fmi2Reset(fmi2Component c) {
    if (!c) return fmi2Error;
    auto* st = static_cast<TestVehicleFmuState*>(c);
    *st = TestVehicleFmuState{};
    return fmi2OK;
}

FMI2_EXPORT void fmi2FreeInstance(fmi2Component c) {
    delete static_cast<TestVehicleFmuState*>(c);
}

}  // extern "C"
