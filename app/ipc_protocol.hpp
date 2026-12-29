#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

#include "engine/core/math/math_types.hpp"
#include "engine/core/platform/linux_platform.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"
#include "interfaces/hil/hil_pipeline.hpp"
#include "interfaces/network/wire_protocol.hpp"
#include "interfaces/server/sim_server_io.hpp"
#include "interfaces/shared_memory/buffer_lease_pool.hpp"

namespace gs {
namespace ipc {

// Sub-opcodes carried inside WireMessageType::kEventNotice frames so all session
// lifecycle and HIL control RPCs use the standard wire header & WireCodec.
enum class ControlOp : uint16_t {
    kInvalid = 0,
    kLoadConfigReq = 1,
    kLoadConfigResp = 2,
    kStartReq = 3,
    kStartResp = 4,
    kPauseReq = 5,
    kPauseResp = 6,
    kResumeReq = 7,
    kResumeResp = 8,
    kStopReq = 9,
    kStopResp = 10,
    kResetReq = 11,
    kResetResp = 12,
    kDisconnectReq = 13,
    kDisconnectResp = 14,
    kHilGroupManifest = 20,
    kDeliveryAckConfirm = 21,
    kStreamHilReq = 22,
    kStreamHilResp = 23,
    kSetPresetReq = 24,
    kSetPresetResp = 25,
};

constexpr uint32_t kMaxSafeIpcPayloadBytes = 16u * 1024u * 1024u;  // 16 MiB safe wire/SHM cap

enum class WireSampleKind : uint8_t {
    kStandardSample = 0,
    kHilFragment = 1,
};

// Lightweight sensor type mirror for client tools that do not link sim_assets/sim_sensors.
enum class IpcSensorKind : uint8_t {
    kUnknown = 0,
    kChassis = 1,
    kCamera = 2,
    kLidar = 3,
    kRadar = 4,
    kUltrasonic = 5,
    kImu = 6,
    kGnss = 7,
    kGroundTruth = 8,
};

inline const char* IpcSensorKindToString(IpcSensorKind k) {
    switch (k) {
        case IpcSensorKind::kChassis: return "chassis";
        case IpcSensorKind::kCamera: return "camera";
        case IpcSensorKind::kLidar: return "lidar";
        case IpcSensorKind::kRadar: return "radar";
        case IpcSensorKind::kUltrasonic: return "ultrasonic";
        case IpcSensorKind::kImu: return "imu";
        case IpcSensorKind::kGnss: return "gnss";
        case IpcSensorKind::kGroundTruth: return "ground_truth";
        case IpcSensorKind::kUnknown:
        default: return "unknown";
    }
}

// ============================================================================
// Message Payloads
// ============================================================================

struct ConnectReq {
    std::string client_name;
    uint32_t protocol_version = kWireProtocolVersion;
    uint32_t requested_roles = static_cast<uint32_t>(ClientRole::kAdvancingClient);
    bool prefer_shm = true;
    bool hil_mode = false;
};

struct ConnectAck {
    SimErrorCode status = SimErrorCode::kOk;
    uint64_t client_id = 0;
    RunBatchId run_id = 1;
    uint32_t protocol_version = kWireProtocolVersion;
    bool supports_shm = false;
    std::string shm_name;
    uint32_t shm_slot_count = 0;
    uint32_t shm_slot_payload_bytes = 0;
    LifecycleState lifecycle_state = LifecycleState::kCreated;
    std::string error_message;
};

struct AcquireRoleReq {
    uint32_t requested_roles = 0;
    uint32_t control_domain_mask = 0x1Fu;  // All 5 control domains
    std::string source_name;
};

struct AcquireRoleAck {
    SimErrorCode status = SimErrorCode::kOk;
    RunBatchId run_id = 0;
    uint32_t granted_roles = 0;
    uint32_t authority_generation = 0;
    EntityId ego_entity{};
    std::string error_message;
};

struct LoadConfigReq {
    std::string config_path;
    std::string backend_override;
    std::string mode_override;
    float render_scale = 1.0f;
};

struct LifecycleResp {
    SimErrorCode status = SimErrorCode::kOk;
    RunBatchId run_id = 0;
    LifecycleState lifecycle_state = LifecycleState::kCreated;
    EntityId ego_entity{};
    std::string scene;
    std::string active_backend;
    std::string error_message;
};

struct SubscribedStreamInfo {
    uint64_t subscription_id = 0;
    uint32_t stream_id = 0;
    uint32_t generation = 1;
    std::string sensor_id;
    std::string stream_name;
    IpcSensorKind sensor_kind = IpcSensorKind::kUnknown;
    int64_t rate_num = 30;
    int64_t rate_den = 1;
    uint32_t width = 0;
    uint32_t height = 0;
    PixelFormat pixel_format = PixelFormat::kRGB24;
};

struct SubscribeReq {
    std::vector<std::string> sensor_ids;  // "*" for all non-GT, "cameras" for all cameras
    bool hil_mode = false;
    bool include_ground_truth = false;
};

struct SubscribeAckMsg {
    SimErrorCode status = SimErrorCode::kOk;
    RunBatchId run_id = 0;
    std::vector<SubscribedStreamInfo> streams;
    bool has_hil_catalog = false;
    uint32_t hil_sync_group_id = 1;
    uint32_t hil_config_version = 1;
    uint32_t hil_calibration_version = 1;
    bool hil_strict_mode = false;
    bool hil_ptp_hardware_locked = false;
    bool hil_ptp_simulated_local = false;
    HilDeadlineBudget hil_budget{};
    std::vector<HilStreamSpec> hil_streams;
    std::string error_message;
};

struct StepReqMsg {
    uint64_t expected_step = 0;
    uint64_t step_timeout_ms = 5000;
};

struct StepManifestEntry {
    uint32_t stream_id = 0;
    std::string sensor_id;
    uint32_t expected_count = 0;
    std::vector<uint64_t> expected_sequences;
};

struct StepManifestMsg {
    RunBatchId run_id = 0;
    uint64_t request_id = 0;
    uint64_t step_index = 0;
    RationalTime t_start{};
    RationalTime t_end{};
    SimErrorCode status = SimErrorCode::kOk;
    uint32_t total_expected_samples = 0;
    std::vector<StepManifestEntry> streams;
};

struct StepRespMsg {
    RunBatchId run_id = 0;
    uint64_t request_id = 0;
    uint64_t step_index = 0;
    RationalTime t_start{};
    RationalTime t_end{};
    SimErrorCode error = SimErrorCode::kOk;
    uint32_t delivered_samples = 0;
    uint32_t ego_commits_in_step = 0;
    uint64_t total_ego_commits = 0;
    bool lidar_scan_completed = false;
    float ego_x = 0.0f;
    float ego_y = 0.0f;
    float ego_z = 0.0f;
    float ego_vx = 0.0f;
    float ego_vy = 0.0f;
    float ego_vz = 0.0f;
    std::string error_detail;
    double step_wall_ms = 0.0;
    double physics_ms = 0.0;
    double render_gpu_ms = 0.0;
    double sensor_cpu_ms = 0.0;
};

struct BarrierAckMsg {
    RunBatchId run_id = 0;
    uint64_t request_id = 0;
    uint64_t step_index = 0;
    CompletionLevel achieved_level = CompletionLevel::kCallbackCompleted;
    SimErrorCode status = SimErrorCode::kOk;
    uint32_t received_samples = 0;
};

struct SensorSampleMsg {
    SensorSampleHeader header{};
    IpcSensorKind sensor_kind = IpcSensorKind::kUnknown;
    uint32_t width = 0;
    uint32_t height = 0;
    PixelFormat pixel_format = PixelFormat::kRGB24;
    bool payload_in_shm = false;
    uint64_t shm_seq = 0;
    uint32_t payload_bytes = 0;
    uint32_t original_payload_bytes = 0;
    uint32_t checksum = 0;
    std::vector<uint8_t> inline_payload;
};

struct CommandAckMsg {
    SimErrorCode status = SimErrorCode::kOk;
    RunBatchId run_id = 0;
    CommandStatus command_status = CommandStatus::kReceived;
    uint8_t reject_reason = 0;
    uint64_t audit_id = 0;
    std::string detail;
};

struct DeliveryAckConfirmMsg {
    SimErrorCode status = SimErrorCode::kOk;
    RunBatchId run_id = 0;
    uint64_t frame_group_id = 0;
    bool delivery_ok = false;
    bool ack_ok = false;
    int64_t delivery_latency_ns = 0;
    int64_t ack_latency_ns = 0;
    int64_t compute_latency_ns = 0;
    std::string reason;
};

struct StreamHilReqMsg {
    uint32_t num_steps = 3;
    bool realtime_pace = false;
};

struct StreamHilRespMsg {
    SimErrorCode status = SimErrorCode::kOk;
    RunBatchId run_id = 0;
    uint32_t steps_executed = 0;
    uint64_t groups_sent = 0;
    std::string error_detail;
};

struct SetPresetReq {
    std::string preset;
};

struct IpcLidarPoint {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float intensity = 0.0f;
};

struct IpcLidarPayload {
    RunBatchId run_batch = 0;
    uint32_t stream_id = 0;
    uint64_t sample_id = 0;
    uint64_t sequence = 0;
    RationalTime sample_time_end{};
    uint32_t point_count = 0;
    float accumulated_azimuth_deg = 0.0f;
    bool complete = false;
    std::vector<IpcLidarPoint> points;
};

struct IpcRadarDetection {
    float range_m = 0.0f;
    float azimuth_rad = 0.0f;
    float radial_velocity_mps = 0.0f;
    float intensity_db = 0.0f;
};

struct IpcRadarPayload {
    RunBatchId run_batch = 0;
    uint32_t stream_id = 0;
    uint64_t sample_id = 0;
    uint64_t sequence = 0;
    RationalTime sample_time_end{};
    uint32_t detection_count = 0;
    std::vector<IpcRadarDetection> detections;
};

struct IpcChassisWheel {
    uint8_t axle_index = 0;
    uint8_t side = 0;  // 0 = left, 1 = right
    float omega_radps = 0.0f;
    float slip_ratio = 0.0f;
};

struct IpcChassisPayload {
    RunBatchId run_batch = 0;
    uint32_t stream_id = 0;
    uint64_t sample_id = 0;
    uint64_t sequence = 0;
    RationalTime sample_time_end{};
    float speed_mps = 0.0f;
    double odometer_m = 0.0;
    float steering_wheel_angle_rad = 0.0f;
    float brake_pedal = 0.0f;
    bool has_extended = false;
    float throttle_pedal = 0.0f;
    uint8_t actual_gear = 0;
    bool abs_active = false;
    bool esc_active = false;
    bool tcs_active = false;
    std::vector<IpcChassisWheel> wheels;
};

// ============================================================================
// Wire Frame Encoding / Decoding Helpers (explicit little-endian via ByteWriter/ByteReader)
// ============================================================================

inline WireFrame MakeFrame(WireMessageType type,
                           std::vector<uint8_t> payload,
                           uint64_t request_id = 0,
                           RunBatchId run_id = 0,
                           RationalTime sim_time = RationalTime(0, 1)) {
    WireFrame f{};
    f.header.magic = kWireMagic;
    f.header.version = kWireProtocolVersion;
    f.header.msg_type = type;
    f.header.payload_len = static_cast<uint32_t>(payload.size());
    f.header.request_id = request_id;
    f.header.run_id = run_id;
    f.header.sim_time = sim_time;
    f.payload = std::move(payload);
    return f;
}

inline WireFrame MakeControlFrame(ControlOp op,
                                  const std::vector<uint8_t>& body,
                                  uint64_t request_id = 0,
                                  RunBatchId run_id = 0,
                                  RationalTime sim_time = RationalTime(0, 1)) {
    ByteWriter w;
    w.WriteU16(static_cast<uint16_t>(op));
    w.WriteBytes(body);
    return MakeFrame(WireMessageType::kEventNotice, w.TakeBuffer(), request_id, run_id, sim_time);
}

inline bool ParseControlFrame(const WireFrame& frame,
                              ControlOp* op_out,
                              std::vector<uint8_t>* body_out) {
    if (frame.header.msg_type != WireMessageType::kEventNotice || !op_out || !body_out) {
        return false;
    }
    ByteReader r(frame.payload);
    uint16_t raw_op = 0;
    if (!r.ReadU16(&raw_op) || !r.ReadBytes(body_out)) {
        return false;
    }
    *op_out = static_cast<ControlOp>(raw_op);
    return true;
}

inline std::vector<uint8_t> EncodeConnectReq(const ConnectReq& m) {
    ByteWriter w;
    w.WriteString(m.client_name);
    w.WriteU32(m.protocol_version);
    w.WriteU32(m.requested_roles);
    w.WriteU8(m.prefer_shm ? 1u : 0u);
    w.WriteU8(m.hil_mode ? 1u : 0u);
    return w.TakeBuffer();
}

inline bool DecodeConnectReq(const std::vector<uint8_t>& buf, ConnectReq* out) {
    if (!out) return false;
    ByteReader r(buf);
    uint8_t shm = 0, hil = 0;
    if (!r.ReadString(&out->client_name) || !r.ReadU32(&out->protocol_version) ||
        !r.ReadU32(&out->requested_roles) || !r.ReadU8(&shm) || !r.ReadU8(&hil)) {
        return false;
    }
    out->prefer_shm = (shm != 0);
    out->hil_mode = (hil != 0);
    return true;
}

inline std::vector<uint8_t> EncodeConnectAck(const ConnectAck& m) {
    ByteWriter w;
    w.WriteU32(static_cast<uint32_t>(m.status));
    w.WriteU64(m.client_id);
    w.WriteU64(m.run_id);
    w.WriteU32(m.protocol_version);
    w.WriteU8(m.supports_shm ? 1u : 0u);
    w.WriteString(m.shm_name);
    w.WriteU32(m.shm_slot_count);
    w.WriteU32(m.shm_slot_payload_bytes);
    w.WriteU8(static_cast<uint8_t>(m.lifecycle_state));
    w.WriteString(m.error_message);
    return w.TakeBuffer();
}

inline bool DecodeConnectAck(const std::vector<uint8_t>& buf, ConnectAck* out) {
    if (!out) return false;
    ByteReader r(buf);
    uint32_t st = 0;
    uint8_t shm = 0, lc = 0;
    if (!r.ReadU32(&st) || !r.ReadU64(&out->client_id) || !r.ReadU64(&out->run_id) ||
        !r.ReadU32(&out->protocol_version) || !r.ReadU8(&shm) || !r.ReadString(&out->shm_name) ||
        !r.ReadU32(&out->shm_slot_count) || !r.ReadU32(&out->shm_slot_payload_bytes) ||
        !r.ReadU8(&lc) || !r.ReadString(&out->error_message)) {
        return false;
    }
    out->status = static_cast<SimErrorCode>(st);
    out->supports_shm = (shm != 0);
    out->lifecycle_state = static_cast<LifecycleState>(lc);
    return true;
}

inline std::vector<uint8_t> EncodeAcquireRoleReq(const AcquireRoleReq& m) {
    ByteWriter w;
    w.WriteU32(m.requested_roles);
    w.WriteU32(m.control_domain_mask);
    w.WriteString(m.source_name);
    return w.TakeBuffer();
}

inline bool DecodeAcquireRoleReq(const std::vector<uint8_t>& buf, AcquireRoleReq* out) {
    if (!out) return false;
    ByteReader r(buf);
    return r.ReadU32(&out->requested_roles) && r.ReadU32(&out->control_domain_mask) &&
           r.ReadString(&out->source_name);
}

inline std::vector<uint8_t> EncodeAcquireRoleAck(const AcquireRoleAck& m) {
    ByteWriter w;
    w.WriteU32(static_cast<uint32_t>(m.status));
    w.WriteU64(m.run_id);
    w.WriteU32(m.granted_roles);
    w.WriteU32(m.authority_generation);
    w.WriteU32(m.ego_entity.id);
    w.WriteU32(m.ego_entity.generation);
    w.WriteString(m.error_message);
    return w.TakeBuffer();
}

inline bool DecodeAcquireRoleAck(const std::vector<uint8_t>& buf, AcquireRoleAck* out) {
    if (!out) return false;
    ByteReader r(buf);
    uint32_t st = 0;
    if (!r.ReadU32(&st) || !r.ReadU64(&out->run_id) || !r.ReadU32(&out->granted_roles) ||
        !r.ReadU32(&out->authority_generation) || !r.ReadU32(&out->ego_entity.id) ||
        !r.ReadU32(&out->ego_entity.generation) || !r.ReadString(&out->error_message)) {
        return false;
    }
    out->status = static_cast<SimErrorCode>(st);
    return true;
}

inline std::vector<uint8_t> EncodeLoadConfigReq(const LoadConfigReq& m) {
    ByteWriter w;
    w.WriteString(m.config_path);
    w.WriteString(m.backend_override);
    w.WriteString(m.mode_override);
    w.WriteF32(m.render_scale);
    return w.TakeBuffer();
}

inline bool DecodeLoadConfigReq(const std::vector<uint8_t>& buf, LoadConfigReq* out) {
    if (!out) return false;
    ByteReader r(buf);
    return r.ReadString(&out->config_path) && r.ReadString(&out->backend_override) &&
           r.ReadString(&out->mode_override) && r.ReadF32(&out->render_scale);
}

inline std::vector<uint8_t> EncodeLifecycleResp(const LifecycleResp& m) {
    ByteWriter w;
    w.WriteU32(static_cast<uint32_t>(m.status));
    w.WriteU64(m.run_id);
    w.WriteU8(static_cast<uint8_t>(m.lifecycle_state));
    w.WriteU32(m.ego_entity.id);
    w.WriteU32(m.ego_entity.generation);
    w.WriteString(m.scene);
    w.WriteString(m.active_backend);
    w.WriteString(m.error_message);
    return w.TakeBuffer();
}

inline bool DecodeLifecycleResp(const std::vector<uint8_t>& buf, LifecycleResp* out) {
    if (!out) return false;
    ByteReader r(buf);
    uint32_t st = 0;
    uint8_t lc = 0;
    if (!r.ReadU32(&st) || !r.ReadU64(&out->run_id) || !r.ReadU8(&lc) ||
        !r.ReadU32(&out->ego_entity.id) || !r.ReadU32(&out->ego_entity.generation) ||
        !r.ReadString(&out->scene) || !r.ReadString(&out->active_backend) ||
        !r.ReadString(&out->error_message)) {
        return false;
    }
    out->status = static_cast<SimErrorCode>(st);
    out->lifecycle_state = static_cast<LifecycleState>(lc);
    return true;
}

inline std::vector<uint8_t> EncodeSubscribeReq(const SubscribeReq& m) {
    ByteWriter w;
    w.WriteU32(static_cast<uint32_t>(m.sensor_ids.size()));
    for (const auto& s : m.sensor_ids) {
        w.WriteString(s);
    }
    w.WriteU8(m.hil_mode ? 1u : 0u);
    w.WriteU8(m.include_ground_truth ? 1u : 0u);
    return w.TakeBuffer();
}

inline bool DecodeSubscribeReq(const std::vector<uint8_t>& buf, SubscribeReq* out) {
    if (!out) return false;
    ByteReader r(buf);
    uint32_t n = 0;
    if (!r.ReadU32(&n) || n > 1024u) return false;
    out->sensor_ids.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        if (!r.ReadString(&out->sensor_ids[i])) return false;
    }
    uint8_t hil = 0, gt = 0;
    if (!r.ReadU8(&hil) || !r.ReadU8(&gt)) return false;
    out->hil_mode = (hil != 0);
    out->include_ground_truth = (gt != 0);
    return true;
}

inline std::vector<uint8_t> EncodeSubscribeAck(const SubscribeAckMsg& m) {
    ByteWriter w;
    w.WriteU32(static_cast<uint32_t>(m.status));
    w.WriteU64(m.run_id);
    w.WriteU32(static_cast<uint32_t>(m.streams.size()));
    for (const auto& s : m.streams) {
        w.WriteU64(s.subscription_id);
        w.WriteU32(s.stream_id);
        w.WriteU32(s.generation);
        w.WriteString(s.sensor_id);
        w.WriteString(s.stream_name);
        w.WriteU8(static_cast<uint8_t>(s.sensor_kind));
        w.WriteI64(s.rate_num);
        w.WriteI64(s.rate_den);
        w.WriteU32(s.width);
        w.WriteU32(s.height);
        w.WriteU8(static_cast<uint8_t>(s.pixel_format));
    }
    w.WriteU8(m.has_hil_catalog ? 1u : 0u);
    w.WriteU32(m.hil_sync_group_id);
    w.WriteU32(m.hil_config_version);
    w.WriteU32(m.hil_calibration_version);
    w.WriteU8(m.hil_strict_mode ? 1u : 0u);
    w.WriteI64(m.hil_budget.compute_deadline_ns);
    w.WriteI64(m.hil_budget.delivery_deadline_ns);
    w.WriteI64(m.hil_budget.ack_deadline_ns);
    w.WriteI64(m.hil_budget.control_deadline_ns);
    w.WriteU8(m.hil_budget.control_applicable ? 1u : 0u);
    w.WriteI64(m.hil_budget.max_ptp_error_bound_ns);
    w.WriteU32(static_cast<uint32_t>(m.hil_streams.size()));
    for (const auto& hs : m.hil_streams) {
        w.WriteString(hs.camera_id);
        w.WriteU32(hs.stream_id);
        w.WriteU8(hs.bit_index);
        w.WriteI64(hs.rate_num);
        w.WriteI64(hs.rate_den);
        w.WriteRationalTime(hs.phase);
        w.WriteU32(hs.width);
        w.WriteU32(hs.height);
        w.WriteU8(static_cast<uint8_t>(hs.pixel_format));
        w.WriteU32(hs.stride_bytes);
        w.WriteU32(hs.frame_bytes);
        w.WriteU32(hs.priority);
    }
    w.WriteString(m.error_message);
    w.WriteU8(m.hil_ptp_hardware_locked ? 1u : 0u);
    w.WriteU8(m.hil_ptp_simulated_local ? 1u : 0u);
    return w.TakeBuffer();
}

inline bool DecodeSubscribeAck(const std::vector<uint8_t>& buf, SubscribeAckMsg* out) {
    if (!out) return false;
    ByteReader r(buf);
    uint32_t st = 0, count = 0;
    if (!r.ReadU32(&st) || !r.ReadU64(&out->run_id) || !r.ReadU32(&count) || count > 1024u) {
        return false;
    }
    out->status = static_cast<SimErrorCode>(st);
    out->streams.resize(count);
    for (uint32_t i = 0; i < count; ++i) {
        auto& s = out->streams[i];
        uint8_t sk = 0, pf = 0;
        if (!r.ReadU64(&s.subscription_id) || !r.ReadU32(&s.stream_id) ||
            !r.ReadU32(&s.generation) || !r.ReadString(&s.sensor_id) ||
            !r.ReadString(&s.stream_name) || !r.ReadU8(&sk) || !r.ReadI64(&s.rate_num) ||
            !r.ReadI64(&s.rate_den) || !r.ReadU32(&s.width) || !r.ReadU32(&s.height) ||
            !r.ReadU8(&pf)) {
            return false;
        }
        s.sensor_kind = static_cast<IpcSensorKind>(sk);
        s.pixel_format = static_cast<PixelFormat>(pf);
    }
    uint8_t has_cat = 0, strict = 0, ctrl_app = 0;
    uint32_t hcount = 0;
    if (!r.ReadU8(&has_cat) || !r.ReadU32(&out->hil_sync_group_id) ||
        !r.ReadU32(&out->hil_config_version) || !r.ReadU32(&out->hil_calibration_version) ||
        !r.ReadU8(&strict) || !r.ReadI64(&out->hil_budget.compute_deadline_ns) ||
        !r.ReadI64(&out->hil_budget.delivery_deadline_ns) ||
        !r.ReadI64(&out->hil_budget.ack_deadline_ns) ||
        !r.ReadI64(&out->hil_budget.control_deadline_ns) || !r.ReadU8(&ctrl_app) ||
        !r.ReadI64(&out->hil_budget.max_ptp_error_bound_ns) || !r.ReadU32(&hcount) ||
        hcount > 64u) {
        return false;
    }
    out->has_hil_catalog = (has_cat != 0);
    out->hil_strict_mode = (strict != 0);
    out->hil_budget.control_applicable = (ctrl_app != 0);
    out->hil_streams.resize(hcount);
    for (uint32_t i = 0; i < hcount; ++i) {
        auto& hs = out->hil_streams[i];
        uint8_t pf = 0;
        if (!r.ReadString(&hs.camera_id) || !r.ReadU32(&hs.stream_id) ||
            !r.ReadU8(&hs.bit_index) || !r.ReadI64(&hs.rate_num) || !r.ReadI64(&hs.rate_den) ||
            !r.ReadRationalTime(&hs.phase) || !r.ReadU32(&hs.width) || !r.ReadU32(&hs.height) ||
            !r.ReadU8(&pf) || !r.ReadU32(&hs.stride_bytes) || !r.ReadU32(&hs.frame_bytes) ||
            !r.ReadU32(&hs.priority)) {
            return false;
        }
        hs.pixel_format = static_cast<PixelFormat>(pf);
    }
    if (!r.ReadString(&out->error_message)) {
        return false;
    }
    out->hil_ptp_hardware_locked = false;
    out->hil_ptp_simulated_local = false;
    if (r.Remaining() >= 2u) {
        uint8_t hw_ptp = 0, sim_ptp = 0;
        if (r.ReadU8(&hw_ptp) && r.ReadU8(&sim_ptp)) {
            out->hil_ptp_hardware_locked = (hw_ptp != 0);
            out->hil_ptp_simulated_local = (sim_ptp != 0);
        }
    }
    return true;
}

inline std::vector<uint8_t> EncodeStepReq(const StepReqMsg& m) {
    ByteWriter w;
    w.WriteU64(m.expected_step);
    w.WriteU64(m.step_timeout_ms);
    return w.TakeBuffer();
}

inline bool DecodeStepReq(const std::vector<uint8_t>& buf, StepReqMsg* out) {
    if (!out) return false;
    ByteReader r(buf);
    return r.ReadU64(&out->expected_step) && r.ReadU64(&out->step_timeout_ms);
}

inline std::vector<uint8_t> EncodeStepManifest(const StepManifestMsg& m) {
    ByteWriter w;
    w.WriteU64(m.run_id);
    w.WriteU64(m.request_id);
    w.WriteU64(m.step_index);
    w.WriteRationalTime(m.t_start);
    w.WriteRationalTime(m.t_end);
    w.WriteU32(static_cast<uint32_t>(m.status));
    w.WriteU32(m.total_expected_samples);
    w.WriteU32(static_cast<uint32_t>(m.streams.size()));
    for (const auto& e : m.streams) {
        w.WriteU32(e.stream_id);
        w.WriteString(e.sensor_id);
        w.WriteU32(e.expected_count);
        w.WriteU32(static_cast<uint32_t>(e.expected_sequences.size()));
        for (uint64_t seq : e.expected_sequences) {
            w.WriteU64(seq);
        }
    }
    return w.TakeBuffer();
}

inline bool DecodeStepManifest(const std::vector<uint8_t>& buf, StepManifestMsg* out) {
    if (!out) return false;
    ByteReader r(buf);
    uint32_t st = 0, n = 0;
    if (!r.ReadU64(&out->run_id) || !r.ReadU64(&out->request_id) ||
        !r.ReadU64(&out->step_index) || !r.ReadRationalTime(&out->t_start) ||
        !r.ReadRationalTime(&out->t_end) || !r.ReadU32(&st) ||
        !r.ReadU32(&out->total_expected_samples) || !r.ReadU32(&n) || n > 1024u) {
        return false;
    }
    out->status = static_cast<SimErrorCode>(st);
    out->streams.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        auto& e = out->streams[i];
        uint32_t sn = 0;
        if (!r.ReadU32(&e.stream_id) || !r.ReadString(&e.sensor_id) ||
            !r.ReadU32(&e.expected_count) || !r.ReadU32(&sn) || sn > 4096u) {
            return false;
        }
        e.expected_sequences.resize(sn);
        for (uint32_t j = 0; j < sn; ++j) {
            if (!r.ReadU64(&e.expected_sequences[j])) return false;
        }
    }
    return true;
}

inline std::vector<uint8_t> EncodeStepResp(const StepRespMsg& m) {
    ByteWriter w;
    w.WriteU64(m.run_id);
    w.WriteU64(m.request_id);
    w.WriteU64(m.step_index);
    w.WriteRationalTime(m.t_start);
    w.WriteRationalTime(m.t_end);
    w.WriteU32(static_cast<uint32_t>(m.error));
    w.WriteU32(m.delivered_samples);
    w.WriteU32(m.ego_commits_in_step);
    w.WriteU64(m.total_ego_commits);
    w.WriteU8(m.lidar_scan_completed ? 1u : 0u);
    w.WriteF32(m.ego_x);
    w.WriteF32(m.ego_y);
    w.WriteF32(m.ego_z);
    w.WriteF32(m.ego_vx);
    w.WriteF32(m.ego_vy);
    w.WriteF32(m.ego_vz);
    w.WriteString(m.error_detail);
    w.WriteF64(m.step_wall_ms);
    w.WriteF64(m.physics_ms);
    w.WriteF64(m.render_gpu_ms);
    w.WriteF64(m.sensor_cpu_ms);
    return w.TakeBuffer();
}

inline bool DecodeStepResp(const std::vector<uint8_t>& buf, StepRespMsg* out) {
    if (!out) return false;
    ByteReader r(buf);
    uint32_t err = 0;
    uint8_t lidar = 0;
    if (!r.ReadU64(&out->run_id) || !r.ReadU64(&out->request_id) ||
        !r.ReadU64(&out->step_index) || !r.ReadRationalTime(&out->t_start) ||
        !r.ReadRationalTime(&out->t_end) || !r.ReadU32(&err) ||
        !r.ReadU32(&out->delivered_samples) || !r.ReadU32(&out->ego_commits_in_step) ||
        !r.ReadU64(&out->total_ego_commits) || !r.ReadU8(&lidar) || !r.ReadF32(&out->ego_x) ||
        !r.ReadF32(&out->ego_y) || !r.ReadF32(&out->ego_z) || !r.ReadF32(&out->ego_vx) ||
        !r.ReadF32(&out->ego_vy) || !r.ReadF32(&out->ego_vz) ||
        !r.ReadString(&out->error_detail)) {
        return false;
    }
    out->error = static_cast<SimErrorCode>(err);
    out->lidar_scan_completed = (lidar != 0);
    out->step_wall_ms = 0.0;
    out->physics_ms = 0.0;
    out->render_gpu_ms = 0.0;
    out->sensor_cpu_ms = 0.0;
    if (r.Remaining() >= 32u) {
        double sw = 0.0, pm = 0.0, rg = 0.0, sc = 0.0;
        if (r.ReadF64(&sw) && r.ReadF64(&pm) && r.ReadF64(&rg) && r.ReadF64(&sc)) {
            out->step_wall_ms = sw;
            out->physics_ms = pm;
            out->render_gpu_ms = rg;
            out->sensor_cpu_ms = sc;
        }
    }
    return true;
}

inline std::vector<uint8_t> EncodeBarrierAck(const BarrierAckMsg& m) {
    ByteWriter w;
    w.WriteU64(m.run_id);
    w.WriteU64(m.request_id);
    w.WriteU64(m.step_index);
    w.WriteU8(static_cast<uint8_t>(m.achieved_level));
    w.WriteU32(static_cast<uint32_t>(m.status));
    w.WriteU32(m.received_samples);
    return w.TakeBuffer();
}

inline bool DecodeBarrierAck(const std::vector<uint8_t>& buf, BarrierAckMsg* out) {
    if (!out) return false;
    ByteReader r(buf);
    uint8_t lvl = 0;
    uint32_t st = 0;
    if (!r.ReadU64(&out->run_id) || !r.ReadU64(&out->request_id) ||
        !r.ReadU64(&out->step_index) || !r.ReadU8(&lvl) || !r.ReadU32(&st) ||
        !r.ReadU32(&out->received_samples)) {
        return false;
    }
    out->achieved_level = static_cast<CompletionLevel>(lvl);
    out->status = static_cast<SimErrorCode>(st);
    return true;
}

inline std::vector<uint8_t> EncodeStandardSample(const SensorSampleMsg& m) {
    ByteWriter w;
    w.WriteU8(static_cast<uint8_t>(WireSampleKind::kStandardSample));
    w.WriteU64(m.header.run_batch);
    w.WriteString(m.header.sensor_id);
    w.WriteU32(m.header.stream_id);
    w.WriteU64(m.header.sample_id);
    w.WriteU64(m.header.sequence);
    w.WriteU64(m.header.frame_group_id);
    w.WriteRationalTime(m.header.sample_time_start);
    w.WriteRationalTime(m.header.sample_time_end);
    w.WriteU8(static_cast<uint8_t>(m.header.mode));
    w.WriteU32(m.header.calibration_version);
    w.WriteU32(m.header.schema_version);
    w.WriteU8(m.header.valid ? 1u : 0u);
    w.WriteString(m.header.invalid_reason);
    w.WriteBufferLease(m.header.lease);
    w.WriteU8(static_cast<uint8_t>(m.sensor_kind));
    w.WriteU32(m.width);
    w.WriteU32(m.height);
    w.WriteU8(static_cast<uint8_t>(m.pixel_format));
    w.WriteU8(m.payload_in_shm ? 1u : 0u);
    w.WriteU64(m.shm_seq);
    w.WriteU32(m.payload_bytes);
    w.WriteU32(m.original_payload_bytes);
    w.WriteU32(m.checksum);
    w.WriteBytes(m.inline_payload);
    return w.TakeBuffer();
}

inline bool DecodeStandardSample(const std::vector<uint8_t>& buf, SensorSampleMsg* out) {
    if (!out) return false;
    ByteReader r(buf);
    uint8_t kind = 0, mode = 0, valid = 0, sk = 0, pf = 0, shm = 0;
    if (!r.ReadU8(&kind) || kind != static_cast<uint8_t>(WireSampleKind::kStandardSample)) {
        return false;
    }
    if (!r.ReadU64(&out->header.run_batch) || !r.ReadString(&out->header.sensor_id) ||
        !r.ReadU32(&out->header.stream_id) || !r.ReadU64(&out->header.sample_id) ||
        !r.ReadU64(&out->header.sequence) || !r.ReadU64(&out->header.frame_group_id) ||
        !r.ReadRationalTime(&out->header.sample_time_start) ||
        !r.ReadRationalTime(&out->header.sample_time_end) || !r.ReadU8(&mode) ||
        !r.ReadU32(&out->header.calibration_version) || !r.ReadU32(&out->header.schema_version) ||
        !r.ReadU8(&valid) || !r.ReadString(&out->header.invalid_reason) ||
        !r.ReadBufferLease(&out->header.lease) || !r.ReadU8(&sk) || !r.ReadU32(&out->width) ||
        !r.ReadU32(&out->height) || !r.ReadU8(&pf) || !r.ReadU8(&shm) ||
        !r.ReadU64(&out->shm_seq) || !r.ReadU32(&out->payload_bytes) ||
        !r.ReadU32(&out->original_payload_bytes) || !r.ReadU32(&out->checksum) ||
        !r.ReadBytes(&out->inline_payload)) {
        return false;
    }
    out->header.mode = static_cast<MeasurementMode>(mode);
    out->header.valid = (valid != 0);
    out->sensor_kind = static_cast<IpcSensorKind>(sk);
    out->pixel_format = static_cast<PixelFormat>(pf);
    out->payload_in_shm = (shm != 0);
    return true;
}

inline std::vector<uint8_t> EncodeHilGroupManifest(const FrameGroupManifest& m) {
    ByteWriter w;
    w.WriteU64(m.key.run_batch);
    w.WriteU32(m.key.sync_group_id);
    w.WriteU64(m.key.frame_group_id);
    w.WriteRationalTime(m.key.sample_time);
    w.WriteI64(m.release_wall_ns);
    w.WriteU64(m.due_stream_bitmap);
    w.WriteU32(m.pacing_version);
    w.WriteU32(m.config_version);
    w.WriteU32(m.calibration_version);
    return w.TakeBuffer();
}

inline bool DecodeHilGroupManifest(const std::vector<uint8_t>& buf, FrameGroupManifest* out) {
    if (!out) return false;
    ByteReader r(buf);
    return r.ReadU64(&out->key.run_batch) && r.ReadU32(&out->key.sync_group_id) &&
           r.ReadU64(&out->key.frame_group_id) && r.ReadRationalTime(&out->key.sample_time) &&
           r.ReadI64(&out->release_wall_ns) && r.ReadU64(&out->due_stream_bitmap) &&
           r.ReadU32(&out->pacing_version) && r.ReadU32(&out->config_version) &&
           r.ReadU32(&out->calibration_version);
}

inline std::vector<uint8_t> EncodeHilFragment(const HilFrameFragment& f) {
    ByteWriter w;
    w.WriteU8(static_cast<uint8_t>(WireSampleKind::kHilFragment));
    w.WriteU64(f.key.run_batch);
    w.WriteU32(f.key.sync_group_id);
    w.WriteU64(f.key.frame_group_id);
    w.WriteRationalTime(f.key.sample_time);
    w.WriteString(f.camera_id);
    w.WriteU32(f.stream_id);
    w.WriteU64(f.sample_id);
    w.WriteU64(f.stream_seq);
    w.WriteU32(f.pacing_version);
    w.WriteU32(f.config_version);
    w.WriteU32(f.calibration_version);
    w.WriteU64(f.snapshot_id);
    w.WriteU8(static_cast<uint8_t>(f.pixel_format));
    w.WriteU32(f.width);
    w.WriteU32(f.height);
    w.WriteU32(f.stride_bytes);
    w.WriteU32(f.total_bytes);
    w.WriteU32(f.fragment_offset);
    w.WriteU32(f.fragment_length);
    w.WriteU32(f.stream_checksum);
    w.WriteU8(f.sample_valid ? 1u : 0u);
    w.WriteBytes(f.data);
    return w.TakeBuffer();
}

inline bool DecodeHilFragment(const std::vector<uint8_t>& buf, HilFrameFragment* out) {
    if (!out) return false;
    ByteReader r(buf);
    uint8_t kind = 0, pf = 0, valid = 0;
    if (!r.ReadU8(&kind) || kind != static_cast<uint8_t>(WireSampleKind::kHilFragment)) {
        return false;
    }
    if (!r.ReadU64(&out->key.run_batch) || !r.ReadU32(&out->key.sync_group_id) ||
        !r.ReadU64(&out->key.frame_group_id) || !r.ReadRationalTime(&out->key.sample_time) ||
        !r.ReadString(&out->camera_id) || !r.ReadU32(&out->stream_id) ||
        !r.ReadU64(&out->sample_id) || !r.ReadU64(&out->stream_seq) ||
        !r.ReadU32(&out->pacing_version) || !r.ReadU32(&out->config_version) ||
        !r.ReadU32(&out->calibration_version) || !r.ReadU64(&out->snapshot_id) ||
        !r.ReadU8(&pf) || !r.ReadU32(&out->width) || !r.ReadU32(&out->height) ||
        !r.ReadU32(&out->stride_bytes) || !r.ReadU32(&out->total_bytes) ||
        !r.ReadU32(&out->fragment_offset) || !r.ReadU32(&out->fragment_length) ||
        !r.ReadU32(&out->stream_checksum) || !r.ReadU8(&valid) || !r.ReadBytes(&out->data)) {
        return false;
    }
    out->pixel_format = static_cast<PixelFormat>(pf);
    out->sample_valid = (valid != 0);
    return true;
}

inline bool PeekWireSampleKind(const std::vector<uint8_t>& buf, WireSampleKind* out) {
    if (!out || buf.empty()) return false;
    *out = static_cast<WireSampleKind>(buf[0]);
    return true;
}

inline std::vector<uint8_t> EncodeVehicleCommand(const VehicleCommand& c) {
    ByteWriter w;
    w.WriteU64(c.run_batch);
    w.WriteU32(c.vehicle_id.id);
    w.WriteU32(c.vehicle_id.generation);
    w.WriteString(c.source);
    w.WriteU32(c.authority_generation);
    w.WriteU64(c.seq);
    w.WriteU64(c.associated_observation);
    w.WriteRationalTime(c.requested_effective_time);
    w.WriteRationalTime(c.valid_until);
    w.WriteU8(c.immediate ? 1u : 0u);
    w.WriteU32(c.field_mask);
    w.WriteU8(static_cast<uint8_t>(c.lateral_mode));
    w.WriteF32(c.lateral_value);
    w.WriteF32(c.lateral_rate_limit);
    w.WriteU8(static_cast<uint8_t>(c.longitudinal_mode));
    w.WriteF32(c.target_accel_mps2);
    w.WriteF32(c.throttle);
    w.WriteF32(c.brake);
    w.WriteU8(static_cast<uint8_t>(c.gear));
    w.WriteU8(c.parking_brake_engage ? 1u : 0u);
    w.WriteU32(c.lighting_mask);
    return w.TakeBuffer();
}

inline bool DecodeVehicleCommand(const std::vector<uint8_t>& buf, VehicleCommand* out) {
    if (!out) return false;
    ByteReader r(buf);
    uint8_t imm = 0, lat = 0, lon = 0, gear = 0, pbrake = 0;
    if (!r.ReadU64(&out->run_batch) || !r.ReadU32(&out->vehicle_id.id) ||
        !r.ReadU32(&out->vehicle_id.generation) || !r.ReadString(&out->source) ||
        !r.ReadU32(&out->authority_generation) || !r.ReadU64(&out->seq) ||
        !r.ReadU64(&out->associated_observation) ||
        !r.ReadRationalTime(&out->requested_effective_time) ||
        !r.ReadRationalTime(&out->valid_until) || !r.ReadU8(&imm) ||
        !r.ReadU32(&out->field_mask) || !r.ReadU8(&lat) || !r.ReadF32(&out->lateral_value) ||
        !r.ReadF32(&out->lateral_rate_limit) || !r.ReadU8(&lon) ||
        !r.ReadF32(&out->target_accel_mps2) || !r.ReadF32(&out->throttle) ||
        !r.ReadF32(&out->brake) || !r.ReadU8(&gear) || !r.ReadU8(&pbrake) ||
        !r.ReadU32(&out->lighting_mask)) {
        return false;
    }
    out->immediate = (imm != 0);
    out->lateral_mode = static_cast<LateralMode>(lat);
    out->longitudinal_mode = static_cast<LongitudinalMode>(lon);
    out->gear = static_cast<GearRequest>(gear);
    out->parking_brake_engage = (pbrake != 0);
    return true;
}

inline std::vector<uint8_t> EncodeCommandAck(const CommandAckMsg& m) {
    ByteWriter w;
    w.WriteU32(static_cast<uint32_t>(m.status));
    w.WriteU64(m.run_id);
    w.WriteU8(static_cast<uint8_t>(m.command_status));
    w.WriteU8(m.reject_reason);
    w.WriteU64(m.audit_id);
    w.WriteString(m.detail);
    return w.TakeBuffer();
}

inline bool DecodeCommandAck(const std::vector<uint8_t>& buf, CommandAckMsg* out) {
    if (!out) return false;
    ByteReader r(buf);
    uint32_t st = 0;
    uint8_t cst = 0;
    if (!r.ReadU32(&st) || !r.ReadU64(&out->run_id) || !r.ReadU8(&cst) ||
        !r.ReadU8(&out->reject_reason) || !r.ReadU64(&out->audit_id) ||
        !r.ReadString(&out->detail)) {
        return false;
    }
    out->status = static_cast<SimErrorCode>(st);
    out->command_status = static_cast<CommandStatus>(cst);
    return true;
}

inline std::vector<uint8_t> EncodeDeliveryAck(const DeliveryAck& a) {
    ByteWriter w;
    w.WriteU64(a.run_batch);
    w.WriteU64(a.key.run_batch);
    w.WriteU32(a.key.sync_group_id);
    w.WriteU64(a.key.frame_group_id);
    w.WriteRationalTime(a.key.sample_time);
    w.WriteU32(a.pacing_version);
    w.WriteU64(a.due_stream_bitmap);
    w.WriteU64(a.missing_stream_bitmap);
    w.WriteI64(a.available_wall_ns);
    w.WriteU32(a.clock_mapping_version);
    w.WriteI64(a.clock_error_bound_ns);
    w.WriteU8(a.measurement_valid ? 1u : 0u);
    w.WriteU32(static_cast<uint32_t>(a.status));
    w.WriteString(a.reason);
    return w.TakeBuffer();
}

inline bool DecodeDeliveryAck(const std::vector<uint8_t>& buf, DeliveryAck* out) {
    if (!out) return false;
    ByteReader r(buf);
    uint8_t mv = 0;
    uint32_t st = 0;
    if (!r.ReadU64(&out->run_batch) || !r.ReadU64(&out->key.run_batch) ||
        !r.ReadU32(&out->key.sync_group_id) || !r.ReadU64(&out->key.frame_group_id) ||
        !r.ReadRationalTime(&out->key.sample_time) || !r.ReadU32(&out->pacing_version) ||
        !r.ReadU64(&out->due_stream_bitmap) || !r.ReadU64(&out->missing_stream_bitmap) ||
        !r.ReadI64(&out->available_wall_ns) || !r.ReadU32(&out->clock_mapping_version) ||
        !r.ReadI64(&out->clock_error_bound_ns) || !r.ReadU8(&mv) || !r.ReadU32(&st) ||
        !r.ReadString(&out->reason)) {
        return false;
    }
    out->measurement_valid = (mv != 0);
    out->status = static_cast<SimErrorCode>(st);
    return true;
}

inline std::vector<uint8_t> EncodeDeliveryAckConfirm(const DeliveryAckConfirmMsg& m) {
    ByteWriter w;
    w.WriteU32(static_cast<uint32_t>(m.status));
    w.WriteU64(m.run_id);
    w.WriteU64(m.frame_group_id);
    w.WriteU8(m.delivery_ok ? 1u : 0u);
    w.WriteU8(m.ack_ok ? 1u : 0u);
    w.WriteI64(m.delivery_latency_ns);
    w.WriteI64(m.ack_latency_ns);
    w.WriteString(m.reason);
    w.WriteI64(m.compute_latency_ns);
    return w.TakeBuffer();
}

inline bool DecodeDeliveryAckConfirm(const std::vector<uint8_t>& buf, DeliveryAckConfirmMsg* out) {
    if (!out) return false;
    ByteReader r(buf);
    uint32_t st = 0;
    uint8_t dok = 0, aok = 0;
    if (!r.ReadU32(&st) || !r.ReadU64(&out->run_id) || !r.ReadU64(&out->frame_group_id) ||
        !r.ReadU8(&dok) || !r.ReadU8(&aok) || !r.ReadI64(&out->delivery_latency_ns) ||
        !r.ReadI64(&out->ack_latency_ns) || !r.ReadString(&out->reason)) {
        return false;
    }
    out->status = static_cast<SimErrorCode>(st);
    out->delivery_ok = (dok != 0);
    out->ack_ok = (aok != 0);
    out->compute_latency_ns = 0;
    if (r.Remaining() >= 8u) {
        int64_t comp_ns = 0;
        if (r.ReadI64(&comp_ns)) {
            out->compute_latency_ns = comp_ns;
        }
    }
    return true;
}

inline std::vector<uint8_t> EncodeStreamHilReq(const StreamHilReqMsg& m) {
    ByteWriter w;
    w.WriteU32(m.num_steps);
    w.WriteU8(m.realtime_pace ? 1u : 0u);
    return w.TakeBuffer();
}

inline bool DecodeStreamHilReq(const std::vector<uint8_t>& buf, StreamHilReqMsg* out) {
    if (!out) return false;
    ByteReader r(buf);
    uint8_t rt = 0;
    if (!r.ReadU32(&out->num_steps) || !r.ReadU8(&rt)) return false;
    out->realtime_pace = (rt != 0);
    return true;
}

inline std::vector<uint8_t> EncodeStreamHilResp(const StreamHilRespMsg& m) {
    ByteWriter w;
    w.WriteU32(static_cast<uint32_t>(m.status));
    w.WriteU64(m.run_id);
    w.WriteU32(m.steps_executed);
    w.WriteU64(m.groups_sent);
    w.WriteString(m.error_detail);
    return w.TakeBuffer();
}

inline bool DecodeStreamHilResp(const std::vector<uint8_t>& buf, StreamHilRespMsg* out) {
    if (!out) return false;
    ByteReader r(buf);
    uint32_t st = 0;
    if (!r.ReadU32(&st) || !r.ReadU64(&out->run_id) || !r.ReadU32(&out->steps_executed) ||
        !r.ReadU64(&out->groups_sent) || !r.ReadString(&out->error_detail)) {
        return false;
    }
    out->status = static_cast<SimErrorCode>(st);
    return true;
}

inline std::vector<uint8_t> EncodeSetPresetReq(const SetPresetReq& m) {
    ByteWriter w;
    w.WriteString(m.preset);
    return w.TakeBuffer();
}

inline bool DecodeSetPresetReq(const std::vector<uint8_t>& buf, SetPresetReq* out) {
    if (!out) return false;
    ByteReader r(buf);
    return r.ReadString(&out->preset);
}

inline std::vector<uint8_t> EncodeReleaseLease(const BufferLease& lease) {
    ByteWriter w;
    w.WriteBufferLease(lease);
    return w.TakeBuffer();
}

inline bool DecodeReleaseLease(const std::vector<uint8_t>& buf, BufferLease* out) {
    if (!out) return false;
    *out = BufferLease{};
    ByteReader r(buf);
    if (r.ReadBufferLease(out)) {
        return true;
    }
    // Backward-compatible fallback for bare 8-byte lease_id payloads.
    ByteReader r8(buf);
    uint64_t lid = 0;
    if (buf.size() == 8u && r8.ReadU64(&lid)) {
        out->lease_id = lid;
        return true;
    }
    return false;
}

inline bool DecodeLidarPayload(const std::vector<uint8_t>& buf, IpcLidarPayload* out) {
    if (!out) return false;
    *out = IpcLidarPayload{};
    ByteReader r(buf);
    uint8_t complete = 0;
    if (!r.ReadU64(&out->run_batch) || !r.ReadU32(&out->stream_id) ||
        !r.ReadU64(&out->sample_id) || !r.ReadU64(&out->sequence) ||
        !r.ReadRationalTime(&out->sample_time_end) || !r.ReadU32(&out->point_count) ||
        !r.ReadF32(&out->accumulated_azimuth_deg) || !r.ReadU8(&complete)) {
        return false;
    }
    out->complete = (complete != 0);
    // Bound allocation to available bytes (16 bytes per packed float[4] point).
    const size_t avail_points = r.Remaining() / 16u;
    const size_t n = std::min<size_t>(out->point_count, avail_points);
    out->points.resize(n);
    for (size_t i = 0; i < n; ++i) {
        if (!r.ReadF32(&out->points[i].x) || !r.ReadF32(&out->points[i].y) ||
            !r.ReadF32(&out->points[i].z) || !r.ReadF32(&out->points[i].intensity)) {
            return false;
        }
    }
    return true;
}

inline bool DecodeRadarPayload(const std::vector<uint8_t>& buf, IpcRadarPayload* out) {
    if (!out) return false;
    *out = IpcRadarPayload{};
    ByteReader r(buf);
    if (!r.ReadU64(&out->run_batch) || !r.ReadU32(&out->stream_id) ||
        !r.ReadU64(&out->sample_id) || !r.ReadU64(&out->sequence) ||
        !r.ReadRationalTime(&out->sample_time_end) || !r.ReadU32(&out->detection_count)) {
        return false;
    }
    const size_t avail_dets = r.Remaining() / 16u;
    const size_t n = std::min<size_t>(out->detection_count, avail_dets);
    out->detections.resize(n);
    for (size_t i = 0; i < n; ++i) {
        if (!r.ReadF32(&out->detections[i].range_m) ||
            !r.ReadF32(&out->detections[i].azimuth_rad) ||
            !r.ReadF32(&out->detections[i].radial_velocity_mps) ||
            !r.ReadF32(&out->detections[i].intensity_db)) {
            return false;
        }
    }
    return true;
}

inline bool DecodeChassisPayload(const std::vector<uint8_t>& buf, IpcChassisPayload* out) {
    if (!out) return false;
    *out = IpcChassisPayload{};
    ByteReader r(buf);
    if (!r.ReadU64(&out->run_batch) || !r.ReadU32(&out->stream_id) ||
        !r.ReadU64(&out->sample_id) || !r.ReadU64(&out->sequence) ||
        !r.ReadRationalTime(&out->sample_time_end) || !r.ReadF32(&out->speed_mps) ||
        !r.ReadF64(&out->odometer_m) || !r.ReadF32(&out->steering_wheel_angle_rad) ||
        !r.ReadF32(&out->brake_pedal)) {
        return false;
    }
    // Optional extended chassis telemetry (throttle, gear, ABS/ESC/TCS, real wheel speeds/slip).
    if (r.Remaining() >= 10u) {
        float throttle = 0.0f;
        uint8_t gear = 0;
        uint8_t flags = 0;
        uint32_t wcount = 0;
        if (r.ReadF32(&throttle) && r.ReadU8(&gear) && r.ReadU8(&flags) && r.ReadU32(&wcount)) {
            out->has_extended = true;
            out->throttle_pedal = throttle;
            out->actual_gear = gear;
            out->abs_active = (flags & 0x01u) != 0u;
            out->esc_active = (flags & 0x02u) != 0u;
            out->tcs_active = (flags & 0x04u) != 0u;
            const size_t avail_wheels = r.Remaining() / 10u;
            const size_t n = std::min<size_t>(std::min<uint32_t>(wcount, 16u), avail_wheels);
            out->wheels.resize(n);
            for (size_t i = 0; i < n; ++i) {
                if (!r.ReadU8(&out->wheels[i].axle_index) || !r.ReadU8(&out->wheels[i].side) ||
                    !r.ReadF32(&out->wheels[i].omega_radps) ||
                    !r.ReadF32(&out->wheels[i].slip_ratio)) {
                    out->wheels.resize(i);
                    break;
                }
            }
        }
    }
    return true;
}

// ============================================================================
// Connection & Statistics Helpers
// ============================================================================

inline bool ParseTcpEndpoint(const std::string& spec, std::string* host_out, uint16_t* port_out) {
    if (!port_out || spec.empty()) return false;
    std::string host = "127.0.0.1";
    std::string port_str = spec;
    if (spec.front() == '[') {
        size_t rbracket = spec.find(']');
        if (rbracket == std::string::npos || rbracket <= 1u ||
            rbracket + 2u > spec.size() || spec[rbracket + 1u] != ':') {
            return false;
        }
        host = spec.substr(1, rbracket - 1);
        port_str = spec.substr(rbracket + 2);
        if (host.empty() || host.find('[') != std::string::npos ||
            host.find(']') != std::string::npos) {
            return false;
        }
    } else {
        if (spec.find('[') != std::string::npos || spec.find(']') != std::string::npos) {
            return false;
        }
        size_t colon = spec.rfind(':');
        if (colon != std::string::npos) {
            host = spec.substr(0, colon);
            port_str = spec.substr(colon + 1);
            // Reject unbracketed bare IPv6 addresses containing extra colons (require [addr]:port).
            if (host.find(':') != std::string::npos) {
                return false;
            }
        }
    }
    if (port_str.empty()) return false;
    char* end = nullptr;
    long p = std::strtol(port_str.c_str(), &end, 10);
    if (!end || *end != '\0' || p <= 0 || p > 65535) {
        return false;
    }
    if (host_out) *host_out = host.empty() ? "127.0.0.1" : host;
    *port_out = static_cast<uint16_t>(p);
    return true;
}

inline SimErrorCode TcpListen(TcpLoopbackServer* server,
                              const std::string& host,
                              uint16_t port,
                              int backlog = 16) {
    if (!server) return SimErrorCode::kInvalidArgument;
    const std::string effective_host = host.empty() ? "127.0.0.1" : host;
    return server->Listen(effective_host, port, backlog);
}

inline std::unique_ptr<SocketWireTransport> ConnectUdsWithRetry(const std::string& path,
                                                                int timeout_ms = 5000) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (true) {
        auto conn = ConnectUnixDomainSocket(path);
        if (conn) return conn;
        if (std::chrono::steady_clock::now() >= deadline) return nullptr;
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
}

inline std::unique_ptr<SocketWireTransport> ConnectTcpWithRetry(const std::string& host,
                                                                uint16_t port,
                                                                int timeout_ms = 5000) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    const std::string effective_host = host.empty() ? "127.0.0.1" : host;
    while (true) {
        auto now = std::chrono::steady_clock::now();
        int rem_ms = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        if (rem_ms <= 0) rem_ms = 1;
        auto conn = ConnectTcp(effective_host, port, std::min(rem_ms, 500));
        if (conn) return conn;
        if (std::chrono::steady_clock::now() >= deadline) return nullptr;
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
}

inline std::unique_ptr<SocketWireTransport> ConnectTcpWithRetry(uint16_t port,
                                                                int timeout_ms = 5000) {
    return ConnectTcpWithRetry("127.0.0.1", port, timeout_ms);
}

struct LatencyStats {
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double p99_ms = 0.0;
    double max_ms = 0.0;
    double min_ms = 0.0;
    double mean_ms = 0.0;
};

inline LatencyStats ComputeLatencyStats(std::vector<double> samples_ms) {
    LatencyStats st{};
    if (samples_ms.empty()) return st;
    std::sort(samples_ms.begin(), samples_ms.end());
    auto pct = [&](double q) -> double {
        double idx = q * static_cast<double>(samples_ms.size() - 1);
        size_t lo = static_cast<size_t>(std::floor(idx));
        size_t hi = std::min(samples_ms.size() - 1, lo + 1);
        double frac = idx - static_cast<double>(lo);
        return samples_ms[lo] * (1.0 - frac) + samples_ms[hi] * frac;
    };
    st.min_ms = samples_ms.front();
    st.max_ms = samples_ms.back();
    st.p50_ms = pct(0.50);
    st.p95_ms = pct(0.95);
    st.p99_ms = pct(0.99);
    double sum = 0.0;
    for (double v : samples_ms) sum += v;
    st.mean_ms = sum / static_cast<double>(samples_ms.size());
    return st;
}

inline uint32_t PopCount64(uint64_t x) {
    uint32_t c = 0;
    while (x != 0) {
        x &= (x - 1);
        ++c;
    }
    return c;
}

}  // namespace ipc
}  // namespace gs
