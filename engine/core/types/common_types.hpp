#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "engine/core/math/math_types.hpp"
#include "engine/core/time/rational_time.hpp"

namespace gs {

using RunBatchId = uint64_t;

// Stable object identifier + generation counter to prevent slot reuse aliasing.
struct EntityId {
    uint32_t id = 0;
    uint32_t generation = 0;

    bool IsValid() const { return id != 0; }
    bool operator==(const EntityId& o) const { return id == o.id && generation == o.generation; }
    bool operator!=(const EntityId& o) const { return !(*this == o); }
    bool operator<(const EntityId& o) const {
        return id != o.id ? id < o.id : generation < o.generation;
    }
};

// 11 mandatory same-timestamp execution stages (simulation-runtime.md).
enum class ExecutionPhase : uint8_t {
    k01_InputFiltering = 1,
    k02_MotionIntegration = 2,
    k03_ContactSolving = 3,
    k04_AuthoritativeCommit = 4,
    k05_ExternalAndEnvEvents = 5,
    k06_ScenarioAndArbitration = 6,
    k07_ControlLatching = 7,
    k08_StructuralChanges = 8,
    k09_HistoryAndSnapshot = 9,
    k10_SensorTasks = 10,
    k11_OutputAndNotification = 11,
};

enum class SteppingMode : uint8_t {
    kSynchronous = 0,
    kRealTime = 1,
    kFast = 2,
};

enum class CompletionLevel : uint8_t {
    kServerCompleted = 0,
    kDataReceived = 1,
    kCallbackCompleted = 2,
};

enum class LifecycleState : uint8_t {
    kCreated = 0,
    kInitialized = 1,
    kLoadingScene = 2,
    kWarmup = 3,
    kReady = 4,
    kRunning = 5,
    kPaused = 6,
    kStopping = 7,
    kStopped = 8,
    kDestroyed = 9,
    kError = 10,
    kRecovery = 11,
};

enum class SimErrorCode : uint32_t {
    kOk = 0,
    kTimeModeConflict = 1,
    kInvalidFrequency = 2,
    kInvalidPixelLayout = 3,
    kCausalDependency = 4,
    kConfigReferenceMissing = 5,
    kUnsupportedSchemaVersion = 6,
    kMapVersionMismatch = 7,
    kMapAssetMissing = 8,
    kModeMismatch = 9,
    kStepInProgress = 10,
    kStepCancelled = 11,
    kInputNotReady = 12,
    kCheckpointBusy = 13,
    kInvalidState = 14,
    kRealtimeDeadlineExceeded = 15,
    kDeliveryAckTimeout = 16,
    kUnauthorized = 17,
    kRoleConflict = 18,
    kInvalidArgument = 19,
    kBufferPoolExhausted = 20,
    kHardwareCapabilityMissing = 21,
    kNotFound = 22,
};

const char* SimErrorCodeToString(SimErrorCode code);

enum class PixelFormat : uint8_t {
    kRGB24 = 0,
    kRGBA32 = 1,
    kNV12 = 2,
    kYUV420 = 3,
};

enum class MeasurementMode : uint8_t {
    kIdeal = 0,
    kRealistic = 1,
};

enum class MaterialDomain : uint8_t {
    kOptical = 0,
    kLidar = 1,
    kRadar = 2,
    kAcoustic = 3,
    kContact = 4,
};

enum class MaterialCategory : uint8_t {
    kAutomotive = 0,
    kRoad = 1,
    kBuilding = 2,
    kVegetation = 3,
    kTraffic = 4,
};

struct MaterialHandle {
    uint32_t material_id = 0;
    uint32_t version = 1;
    bool IsValid() const { return material_id != 0; }
};

// Analytic or endpoint motion segment for collision detection and independent state sampling.
struct MotionSegment {
    EntityId entity{};
    RationalTime t_start{};
    RationalTime t_end{};
    Transform3f pose_start{};
    Transform3f pose_end{};
    Vec3f vel_start{};
    Vec3f vel_end{};
    Vec3f accel{};
    Vec3f angular_vel{};
    bool has_analytic_eval = false;
    bool is_breakpoint = false;             // Teleport, spawn, or destroy position discontinuity.
    bool has_velocity_discontinuity = false; // Post-impact velocity jump (continuous position, still swept in CCD).
};

enum class CollisionPhase : uint8_t {
    kBegin = 0,
    kStay = 1,
    kEnd = 2,
};

enum class CollisionPolicy : uint8_t {
    kIgnore = 0,
    kDetectOnly = 1,
    kOneWayResponse = 2,
    kTwoWayResponse = 3,
};

struct CollisionEvent {
    RunBatchId run_batch = 0;
    EntityId entity_a{};
    EntityId entity_b{};
    uint32_t part_a = 0;
    uint32_t part_b = 0;
    uint64_t contact_seq = 0;
    CollisionPhase phase = CollisionPhase::kBegin;
    Vec3f contact_point{};
    Vec3f normal_a_to_b{};  // Convention: A -> B.
    float relative_normal_vel = 0.0f;
    MaterialHandle material_a{};
    MaterialHandle material_b{};
    double toi_s = 0.0;
    RationalTime commit_time{};
    bool ccd_exact = true;
    std::optional<float> impulse_ns;
};

enum class ControlDomain : uint8_t {
    kLateral = 0,
    kLongitudinal = 1,
    kGear = 2,
    kParkingBrake = 3,
    kLighting = 4,
};

enum class LateralMode : uint8_t {
    kNone = 0,
    kSteeringWheelAngleRad = 1,
    kFrontWheelAngleRad = 2,
    kCurvatureInvM = 3,
};

enum class LongitudinalMode : uint8_t {
    kNone = 0,
    kTargetAccelMps2 = 1,
    kThrottleBrakePedal = 2,
};

enum class GearRequest : uint8_t {
    kNone = 0,
    kPark = 1,
    kReverse = 2,
    kNeutral = 3,
    kDrive = 4,
};

enum class CommandStatus : uint8_t {
    kReceived = 0,
    kLatched = 1,
    kExecuted = 2,
    kSuperseded = 3,
    kRejected = 4,
};

struct VehicleCommand {
    RunBatchId run_batch = 0;
    EntityId vehicle_id{};
    std::string source;
    uint32_t authority_generation = 1;
    // Optional per-domain generations (indexed by ControlDomain). A 0 entry falls back to scalar authority_generation.
    std::array<uint32_t, 5> domain_authority_generations = {0, 0, 0, 0, 0};
    uint64_t seq = 0;
    uint64_t associated_observation = 0;
    RationalTime requested_effective_time{};
    RationalTime valid_until{};
    bool immediate = false;
    uint32_t field_mask = 0;  // bitmask of (1u << static_cast<uint8_t>(ControlDomain))

    // Lateral
    LateralMode lateral_mode = LateralMode::kNone;
    float lateral_value = 0.0f;
    float lateral_rate_limit = 0.0f;

    // Longitudinal
    LongitudinalMode longitudinal_mode = LongitudinalMode::kNone;
    float target_accel_mps2 = 0.0f;
    float throttle = 0.0f;
    float brake = 0.0f;

    // Gear, parking brake, lighting
    GearRequest gear = GearRequest::kNone;
    bool parking_brake_engage = false;
    uint32_t lighting_mask = 0;
};

struct BufferLease {
    RunBatchId run_batch = 0;
    uint32_t pool_id = 0;
    uint32_t slot_index = 0;
    uint32_t generation = 0;
    uint64_t lease_id = 0;

    bool IsValid() const { return lease_id != 0; }
    bool operator==(const BufferLease& o) const {
        return run_batch == o.run_batch && pool_id == o.pool_id &&
               slot_index == o.slot_index && generation == o.generation &&
               lease_id == o.lease_id;
    }
};

struct SensorSampleHeader {
    RunBatchId run_batch = 0;
    std::string sensor_id;
    uint32_t stream_id = 0;
    uint64_t sample_id = 0;
    uint64_t sequence = 0;
    uint64_t frame_group_id = 0;
    RationalTime sample_time_start{};
    RationalTime sample_time_end{};
    MeasurementMode mode = MeasurementMode::kIdeal;
    uint32_t calibration_version = 1;
    uint32_t schema_version = 1;
    bool valid = true;
    std::string invalid_reason;
    BufferLease lease{};
};

// Deterministic splitmix64-seeded PRNG derived from (seed, sensor_id_hash, seq, index).
class DeterministicRng {
public:
    DeterministicRng(uint64_t scenario_seed, uint64_t stream_key,
                     uint64_t sample_seq, uint64_t sample_index = 0);

    uint64_t NextU64();
    double NextUniform01();      // [0, 1)
    double NextGaussian(double mean = 0.0, double stddev = 1.0);

    static uint64_t HashString(const std::string& s);

private:
    uint64_t state_ = 0;
};

}  // namespace gs
