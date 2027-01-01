#include "app/ipc_server.hpp"

#include <poll.h>
#include <sys/timex.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "app/ipc_protocol.hpp"
#include "engine/core/platform/linux_platform.hpp"
#include "interfaces/hil/hil_pipeline.hpp"
#include "interfaces/shared_memory/buffer_lease_pool.hpp"

namespace gs {
namespace app {

namespace {

constexpr uint32_t kMaxSafeWireBodyBytes = kWireMaxPayloadBytes - 4096u;
std::atomic<uint64_t> g_shm_server_instance_seq{0};

enum class PollReadState : uint8_t {
    kReady = 0,
    kTimeout = 1,
    kClosedOrError = 2,
};

PollReadState PollSocketReadable(int fd, int timeout_ms) {
    if (fd < 0) return PollReadState::kClosedOrError;
    while (true) {
        struct pollfd pfd {};
        pfd.fd = fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        const int prc = ::poll(&pfd, 1, timeout_ms);
        if (prc > 0) {
            if (pfd.revents & POLLIN) return PollReadState::kReady;
            if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
                return PollReadState::kClosedOrError;
            }
            return PollReadState::kReady;
        }
        if (prc == 0) return PollReadState::kTimeout;
        if (errno == EINTR) continue;
        return PollReadState::kClosedOrError;
    }
}

uint32_t CalcStrideBytes(PixelFormat fmt, uint32_t w) {
    switch (fmt) {
        case PixelFormat::kRGB24: return w * 3u;
        case PixelFormat::kRGBA32: return w * 4u;
        case PixelFormat::kNV12:
        case PixelFormat::kYUV420: return w;
    }
    return w * 3u;
}

uint32_t CalcFrameBytes(PixelFormat fmt, uint32_t w, uint32_t h) {
    if (w == 0 || h == 0) return 0;
    switch (fmt) {
        case PixelFormat::kRGB24: return w * h * 3u;
        case PixelFormat::kRGBA32: return w * h * 4u;
        case PixelFormat::kNV12:
        case PixelFormat::kYUV420: return (w * h * 3u) / 2u;
    }
    return w * h * 3u;
}

ipc::IpcSensorKind MapSensorType(SensorType t) {
    switch (t) {
        case SensorType::kChassis: return ipc::IpcSensorKind::kChassis;
        case SensorType::kCamera: return ipc::IpcSensorKind::kCamera;
        case SensorType::kLidar: return ipc::IpcSensorKind::kLidar;
        case SensorType::kRadar: return ipc::IpcSensorKind::kRadar;
        case SensorType::kUltrasonic: return ipc::IpcSensorKind::kUltrasonic;
        case SensorType::kImu: return ipc::IpcSensorKind::kImu;
        case SensorType::kGnss: return ipc::IpcSensorKind::kGnss;
    }
    return ipc::IpcSensorKind::kUnknown;
}

ipc::IpcSensorKind MapStreamOutputKind(StreamOutputKind k) {
    switch (k) {
        case StreamOutputKind::kColor:
        case StreamOutputKind::kDepth:
        case StreamOutputKind::kSemantic:
        case StreamOutputKind::kInstance:
        case StreamOutputKind::kOpticalFlow: return ipc::IpcSensorKind::kCamera;
        case StreamOutputKind::kPointCloud: return ipc::IpcSensorKind::kLidar;
        case StreamOutputKind::kUltrasonic: return ipc::IpcSensorKind::kUltrasonic;
        case StreamOutputKind::kRadar: return ipc::IpcSensorKind::kRadar;
        case StreamOutputKind::kImu: return ipc::IpcSensorKind::kImu;
        case StreamOutputKind::kGnss: return ipc::IpcSensorKind::kGnss;
        case StreamOutputKind::kChassis: return ipc::IpcSensorKind::kChassis;
        case StreamOutputKind::kGroundTruth: return ipc::IpcSensorKind::kGroundTruth;
    }
    return ipc::IpcSensorKind::kUnknown;
}

bool ParseSteppingModeStr(const std::string& s, SteppingMode* out) {
    if (!out) return false;
    if (s == "synchronous") {
        *out = SteppingMode::kSynchronous;
        return true;
    }
    if (s == "real_time") {
        *out = SteppingMode::kRealTime;
        return true;
    }
    if (s == "fast") {
        *out = SteppingMode::kFast;
        return true;
    }
    return false;
}

bool ParseWeatherPresetStr(const std::string& s, WeatherPreset* out) {
    if (!out) return false;
    if (s == "day" || s == "clear") {
        *out = WeatherPreset::kClear;
        return true;
    }
    if (s == "wet" || s == "rain") {
        *out = WeatherPreset::kRain;
        return true;
    }
    if (s == "sunset" || s == "overcast") {
        *out = WeatherPreset::kOvercast;
        return true;
    }
    if (s == "fog") {
        *out = WeatherPreset::kFog;
        return true;
    }
    if (s == "snow") {
        *out = WeatherPreset::kSnow;
        return true;
    }
    if (s == "night") {
        *out = WeatherPreset::kNight;
        return true;
    }
    return false;
}

struct LocalPtpProbeResult {
    bool hardware_device_present = false;
    bool kernel_clock_synced = false;
    int64_t estimated_error_ns = 10000000LL;  // 10 ms fallback when unsynced
};

LocalPtpProbeResult ProbeLocalPtpClock() {
    LocalPtpProbeResult res{};
    res.hardware_device_present = (::access("/dev/ptp0", F_OK) == 0);
    struct timex tx {};
    tx.modes = 0;
    const int rc = ::adjtimex(&tx);
    if (rc >= 0 && rc != TIME_ERROR && (tx.status & STA_UNSYNC) == 0) {
        res.kernel_clock_synced = true;
        if (tx.esterror >= 0) {
            res.estimated_error_ns = static_cast<int64_t>(tx.esterror) * 1000LL;
        } else {
            res.estimated_error_ns = 0;
        }
    }
    return res;
}

// Compute tightly sized SHM slot payload bytes from cached sensor configuration (so loaded
// headless/low-res runs don't reserve unnecessary multi-MB slots) while preserving enough
// capacity for pre-config connects.
uint32_t ComputeRequiredShmSlotBytes(bool config_loaded,
                                     uint32_t cached_max_camera_frame_bytes,
                                     uint32_t configured_bytes,
                                     uint32_t hard_cap_bytes) {
    const uint32_t safe_cap =
        std::min<uint32_t>(hard_cap_bytes > 0 ? hard_cap_bytes : ipc::kMaxSafeIpcPayloadBytes,
                           kMaxSafeWireBodyBytes);
    if (config_loaded && cached_max_camera_frame_bytes > 0) {
        return std::min<uint32_t>(cached_max_camera_frame_bytes, safe_cap);
    }
    const uint32_t fallback = std::max<uint32_t>(configured_bytes, 65536u);
    return std::min<uint32_t>(fallback, safe_cap);
}

// Encode a HIL frame whose payload was already pushed into the session POSIX SHM ring.
std::vector<uint8_t> EncodeHilShmFrame(const HilFrameFragment& meta, uint64_t shm_seq) {
    ByteWriter w;
    w.WriteU8(kWireSampleKindHilShmFrame);
    w.WriteU64(meta.key.run_batch);
    w.WriteU32(meta.key.sync_group_id);
    w.WriteU64(meta.key.frame_group_id);
    w.WriteRationalTime(meta.key.sample_time);
    w.WriteString(meta.camera_id);
    w.WriteU32(meta.stream_id);
    w.WriteU64(meta.sample_id);
    w.WriteU64(meta.stream_seq);
    w.WriteU32(meta.pacing_version);
    w.WriteU32(meta.config_version);
    w.WriteU32(meta.calibration_version);
    w.WriteU64(meta.snapshot_id);
    w.WriteU8(static_cast<uint8_t>(meta.pixel_format));
    w.WriteU32(meta.width);
    w.WriteU32(meta.height);
    w.WriteU32(meta.stride_bytes);
    w.WriteU32(meta.total_bytes);
    w.WriteU32(meta.stream_checksum);
    w.WriteU8(meta.sample_valid ? 1u : 0u);
    w.WriteU64(shm_seq);
    return w.TakeBuffer();
}

// Serialize full sensor payloads (untruncated camera frames, real LiDAR float[4] points,
// real Radar float[4] detections, extended Chassis wheel speeds, full IMU accel+gyro,
// full GNSS lat/lon/height + ENU velocity + fix status, and full GroundTruth 3D bboxes).
void BuildTransportPayload(const DeliveredSensorRecord& rec,
                           uint32_t safe_max_bytes,
                           std::vector<uint8_t>* out,
                           uint32_t* original_bytes_out) {
    out->clear();
    const uint32_t cap = std::min<uint32_t>(
        safe_max_bytes > 0 ? safe_max_bytes : ipc::kMaxSafeIpcPayloadBytes,
        kMaxSafeWireBodyBytes);

    if (rec.sensor_type == SensorType::kCamera) {
        if (rec.payload.empty()) {
            *original_bytes_out = 0u;
            return;
        }
        *original_bytes_out = static_cast<uint32_t>(rec.payload.size());
        const size_t n = std::min<size_t>(rec.payload.size(), cap);
        out->assign(rec.payload.begin(), rec.payload.begin() + static_cast<std::ptrdiff_t>(n));
        return;
    }

    ByteWriter w;
    w.WriteU64(rec.header.run_batch);
    w.WriteU32(rec.header.stream_id);
    w.WriteU64(rec.header.sample_id);
    w.WriteU64(rec.header.sequence);
    w.WriteRationalTime(rec.header.sample_time_end);

    if (rec.chassis.has_value()) {
        const auto& c = *rec.chassis;
        // Preserved v1 prefix fields
        w.WriteF32(c.body_motion.speed_mps.value.value_or(0.0f));
        w.WriteF64(c.body_motion.odometer_m.value.value_or(0.0));
        w.WriteF32(c.steering.steering_wheel_angle_rad.value.value_or(0.0f));
        w.WriteF32(c.braking_parking.brake_pedal.value.value_or(0.0f));
        // Backward-compatible extended telemetry (real throttle, gear, stability flags, wheel speeds)
        w.WriteF32(c.powertrain.throttle_pedal.value.value_or(0.0f));
        w.WriteU8(static_cast<uint8_t>(
            c.powertrain.actual_gear.value.value_or(GearRequest::kDrive)));
        uint8_t flags = 0u;
        if (c.braking_parking.abs_active.value.value_or(false)) flags |= 0x01u;
        if (c.braking_parking.esc_active.value.value_or(false)) flags |= 0x02u;
        if (c.braking_parking.tcs_active.value.value_or(false)) flags |= 0x04u;
        w.WriteU8(flags);
        const uint32_t wheel_count =
            c.wheels.included ? static_cast<uint32_t>(std::min<size_t>(c.wheels.wheels.size(), 16u))
                              : 0u;
        w.WriteU32(wheel_count);
        for (uint32_t i = 0; i < wheel_count; ++i) {
            const auto& wh = c.wheels.wheels[i];
            w.WriteU8(wh.axle_index);
            w.WriteU8(static_cast<uint8_t>(wh.side));
            w.WriteF32(wh.wheel_omega_radps.value.value_or(0.0f));
            w.WriteF32(wh.slip_ratio.value.value_or(0.0f));
        }
    } else if (rec.lidar.has_value()) {
        const auto& l = *rec.lidar;
        // Preserve header (point_count, accumulated_azimuth_deg, complete) + append real packed
        // float[4] (x, y, z, intensity) point coordinates.
        const uint32_t hdr_overhead = 64u;
        const uint32_t max_pts = (cap > hdr_overhead) ? ((cap - hdr_overhead) / 16u) : 0u;
        const uint32_t pt_count =
            static_cast<uint32_t>(std::min<size_t>(l.points.size(), max_pts));
        w.WriteU32(pt_count);
        w.WriteF32(l.accumulated_azimuth_deg);
        w.WriteU8(l.complete ? 1u : 0u);
        for (uint32_t i = 0; i < pt_count; ++i) {
            const auto& pt = l.points[i];
            w.WriteF32(pt.position_sensor.x);
            w.WriteF32(pt.position_sensor.y);
            w.WriteF32(pt.position_sensor.z);
            w.WriteF32(pt.intensity);
        }
    } else if (rec.imu.has_value()) {
        w.WriteF32(rec.imu->specific_force_sensor.x);
        w.WriteF32(rec.imu->specific_force_sensor.y);
        w.WriteF32(rec.imu->specific_force_sensor.z);
        // Full 6-DOF IMU: include angular_velocity_sensor (gyro rad/s).
        w.WriteF32(rec.imu->angular_velocity_sensor.x);
        w.WriteF32(rec.imu->angular_velocity_sensor.y);
        w.WriteF32(rec.imu->angular_velocity_sensor.z);
    } else if (rec.gnss.has_value()) {
        w.WriteF64(rec.gnss->wgs84.lat_deg);
        w.WriteF64(rec.gnss->wgs84.lon_deg);
        w.WriteF64(rec.gnss->wgs84.height_m);
        // Full GNSS: include ENU antenna velocity, fix status, and validity.
        w.WriteF32(rec.gnss->antenna_velocity_enu_mps.x);
        w.WriteF32(rec.gnss->antenna_velocity_enu_mps.y);
        w.WriteF32(rec.gnss->antenna_velocity_enu_mps.z);
        w.WriteU8(static_cast<uint8_t>(rec.gnss->fix_status));
        w.WriteU8(rec.gnss->valid ? 1u : 0u);
    } else if (rec.radar.has_value()) {
        const auto& rad = *rec.radar;
        // Preserve detection_count header + append real packed float[4]
        // (range_m, azimuth_rad, radial_velocity_mps, intensity_db) records.
        const uint32_t hdr_overhead = 64u;
        const uint32_t max_dets = (cap > hdr_overhead) ? ((cap - hdr_overhead) / 16u) : 0u;
        const uint32_t det_count =
            static_cast<uint32_t>(std::min<size_t>(rad.detections.size(), max_dets));
        w.WriteU32(det_count);
        for (uint32_t i = 0; i < det_count; ++i) {
            const auto& d = rad.detections[i];
            w.WriteF32(d.range_m);
            w.WriteF32(d.azimuth_rad);
            w.WriteF32(d.radial_velocity_mps);
            w.WriteF32(d.intensity_db);
        }
    } else if (rec.ground_truth.has_value()) {
        const auto& gt = *rec.ground_truth;
        w.WriteU64(gt.snapshot_id);
        w.WriteU64(gt.state_version);
        w.WriteU32(gt.origin_version);
        // Bound box count cleanly against payload cap (~128 bytes per box worst-case).
        const uint32_t hdr_overhead = 96u;
        const uint32_t max_boxes = (cap > hdr_overhead) ? ((cap - hdr_overhead) / 96u) : 0u;
        const uint32_t box_count =
            static_cast<uint32_t>(std::min<size_t>(gt.boxes.size(), max_boxes));
        w.WriteU32(box_count);
        for (uint32_t i = 0; i < box_count; ++i) {
            const auto& b = gt.boxes[i];
            w.WriteU32(b.entity.id);
            w.WriteU32(b.entity.generation);
            w.WriteString(b.name);
            w.WriteU32(b.semantic_class_id);
            w.WriteF32(b.pose_world.translation.x);
            w.WriteF32(b.pose_world.translation.y);
            w.WriteF32(b.pose_world.translation.z);
            w.WriteF32(b.pose_world.rotation.x);
            w.WriteF32(b.pose_world.rotation.y);
            w.WriteF32(b.pose_world.rotation.z);
            w.WriteF32(b.pose_world.rotation.w);
            w.WriteF32(b.half_extents.x);
            w.WriteF32(b.half_extents.y);
            w.WriteF32(b.half_extents.z);
            w.WriteF32(b.velocity_world.x);
            w.WriteF32(b.velocity_world.y);
            w.WriteF32(b.velocity_world.z);
            uint8_t bflags = 0u;
            if (b.is_ego) bflags |= 0x01u;
            if (b.is_static) bflags |= 0x02u;
            if (b.occluded) bflags |= 0x04u;
            w.WriteU8(bflags);
        }
    } else if (rec.uss.has_value()) {
        w.WriteF32(rec.uss->range_m);
    } else {
        w.WriteU32(0u);
    }

    *out = w.TakeBuffer();
    *original_bytes_out = static_cast<uint32_t>(out->size());
}

struct ObserverStepBundle {
    uint64_t request_id = 0;
    ipc::StepRespMsg step_resp{};
    AppStepSummary summary{};
};

struct ActiveLeaseRecord {
    uint64_t client_id = 0;
    RunBatchId run_batch = 0;
    uint32_t stream_id = 0;
    uint64_t sample_id = 0;
    uint64_t shm_seq = 0;
    int64_t issued_wall_ns = 0;
};

struct PendingBarrierRecord {
    uint64_t client_id = 0;
    RunBatchId run_id = 0;
    uint64_t request_id = 0;
    uint64_t step_index = 0;
    uint32_t expected_samples = 0;
    int64_t created_wall_ns = 0;
};

struct ClientSession {
    uint64_t session_id = 0;
    bool connected = false;
    std::string client_name;
    uint32_t roles_mask = 0;
    bool hil_mode = false;
    bool subscribed = false;
    bool subscribe_all = false;
    bool include_ground_truth = false;
    bool request_shm_checksum = false;

    bool shm_active = false;
    std::string shm_name;
    ShmRingChannel shm;
    uint64_t next_shm_seq = 1;

    uint64_t next_subscription_id = 1;
    std::unordered_set<uint32_t> subscribed_stream_ids;
    std::unordered_map<uint64_t, uint32_t> sub_id_to_stream;

    // Bounded non-blocking outbound queue + condition_variable for concurrent kObserver sessions.
    std::mutex obs_mu;
    std::condition_variable obs_cv;
    bool obs_stop = false;
    std::deque<std::shared_ptr<const ObserverStepBundle>> obs_queue;
    static constexpr size_t kMaxObserverQueueDepth = 16u;

    bool IsAdvancing() const { return HasRole(roles_mask, ClientRole::kAdvancingClient); }
};

struct BarrierKey {
    uint64_t client_id = 0;
    uint64_t step_index = 0;

    bool operator==(const BarrierKey& o) const {
        return client_id == o.client_id && step_index == o.step_index;
    }
};

struct BarrierKeyHash {
    size_t operator()(const BarrierKey& k) const {
        return std::hash<uint64_t>{}(k.client_id) ^ (std::hash<uint64_t>{}(k.step_index) << 1u);
    }
};

}  // namespace

struct SimIpcServer::SharedState {
    // Strict lock hierarchy: step_exec_mu -> state_mu -> sess->obs_mu.
    // step_exec_mu ONLY serializes SimEngineApp execution/lifecycle mutations (e.g. Vulkan Step).
    // state_mu is a lightweight microsecond lock for heartbeats, leases, barriers, sessions,
    // cached telemetry snapshots, and HIL monitor/EDF state so status queries never stall.
    mutable std::mutex step_exec_mu;
    mutable std::mutex state_mu;

    std::unique_ptr<SimEngineApp> app;
    bool config_loaded = false;
    uint64_t advancing_client_id = 0;
    uint64_t step_counter = 0;

    // Lightweight cached engine snapshots updated under step_exec_mu -> state_mu so heartbeats
    // and non-mutating queries never block behind Vulkan rendering.
    RunBatchId cached_run_batch = 1;
    RationalTime cached_now{0, 1};
    LifecycleState cached_lifecycle_state = LifecycleState::kCreated;
    bool cached_config_loaded = false;
    EntityId cached_ego_entity{};
    std::string cached_scene;
    std::string cached_active_backend;
    uint32_t cached_max_camera_frame_bytes = 0;

    // HIL catalog, persistent EDF sender, dynamic pacing_version, PTP status & deadline monitor.
    HilStreamCatalog hil_catalog{};
    std::unique_ptr<HilDeadlineMonitor> hil_monitor;
    std::unique_ptr<HilEdfSender> hil_edf_sender;
    uint64_t hil_edf_last_reported_shed = 0;
    bool hil_ptp_hardware_locked = false;
    bool hil_ptp_simulated_local = false;
    uint64_t next_hil_group_id = 0;
    uint64_t last_hil_group_id = 0;
    uint32_t hil_pacing_version = 1;
    int64_t hil_cumulative_offset_ns = 0;

    // Active sessions & real lease / barrier tracking (protected by state_mu)
    std::unordered_map<uint64_t, std::shared_ptr<ClientSession>> sessions;
    uint64_t next_lease_id = 1;
    std::unordered_map<uint64_t, ActiveLeaseRecord> active_leases;
    std::unordered_map<uint64_t, std::unordered_set<uint64_t>> active_leases_by_client;
    std::unordered_map<BarrierKey, PendingBarrierRecord, BarrierKeyHash> pending_barriers;
    int64_t last_lease_reclaim_wall_ns = 0;

    void SyncCachedStateLocked() {
        // Caller must hold both step_exec_mu and state_mu.
        cached_config_loaded = config_loaded;
        if (app) {
            cached_run_batch = app->RunBatch();
            cached_now = app->Now();
            cached_lifecycle_state = app->State();
            if (config_loaded) {
                cached_ego_entity = app->EgoEntity();
                cached_scene = app->Config().run.scene;
                cached_active_backend = app->ActiveBackend();
                uint32_t max_fb = 256u * 1024u;
                for (const auto& sc : app->Config().sensors.sensors) {
                    if (sc.type == SensorType::kCamera) {
                        uint32_t w = sc.width > 0 ? static_cast<uint32_t>(sc.width) : 320u;
                        uint32_t h = sc.height > 0 ? static_cast<uint32_t>(sc.height) : 180u;
                        if ((w & 1u) != 0u) ++w;
                        if ((h & 1u) != 0u) ++h;
                        const uint32_t fb = CalcFrameBytes(sc.pixel_format, w, h);
                        if (fb > max_fb) max_fb = fb;
                    }
                }
                cached_max_camera_frame_bytes = (max_fb + 4095u) & ~4095u;
            } else {
                cached_ego_entity = EntityId{};
                cached_scene.clear();
                cached_active_backend.clear();
                cached_max_camera_frame_bytes = 0;
            }
        } else {
            cached_run_batch = 1;
            cached_now = RationalTime(0, 1);
            cached_lifecycle_state = LifecycleState::kCreated;
            cached_ego_entity = EntityId{};
            cached_scene.clear();
            cached_active_backend.clear();
            cached_max_camera_frame_bytes = 0;
        }
    }

    void RebuildHilCatalogLocked(const IpcServerConfig& cfg) {
        // Caller must hold both step_exec_mu and state_mu.
        hil_catalog = HilStreamCatalog{};
        hil_monitor.reset();
        hil_edf_sender = std::make_unique<HilEdfSender>(256u, 192u);
        hil_edf_last_reported_shed = 0;
        hil_ptp_hardware_locked = false;
        hil_ptp_simulated_local = false;
        next_hil_group_id = 0;
        last_hil_group_id = 0;
        hil_pacing_version = 1;
        hil_cumulative_offset_ns = 0;
        if (!app || !config_loaded) return;

        const EffectiveConfig& ecfg = app->Config();
        hil_catalog.run_batch = app->RunBatch();
        hil_catalog.sync_group_id = 1;
        hil_catalog.config_version = ecfg.config_version > 0 ? ecfg.config_version : 1u;
        hil_catalog.calibration_version = 1;
        hil_catalog.strict_mode = ecfg.run.time.strict;

        HilDeadlineBudget budget{};
        if (ecfg.engine.hil_compute_deadline_ms > 0.0) {
            budget.compute_deadline_ns =
                static_cast<int64_t>(std::llround(ecfg.engine.hil_compute_deadline_ms * 1e6));
        } else if (!hil_catalog.strict_mode) {
            // Non-strict local software-loopback HIL bench budget accommodates full
            // un-truncated 1080p multi-camera frames without spurious CI misses.
            budget.compute_deadline_ns = 500000000LL;  // 500 ms
        }
        if (ecfg.engine.hil_delivery_deadline_ms > 0.0) {
            budget.delivery_deadline_ns =
                static_cast<int64_t>(std::llround(ecfg.engine.hil_delivery_deadline_ms * 1e6));
        } else if (!hil_catalog.strict_mode) {
            budget.delivery_deadline_ns = 1000000000LL;  // 1000 ms
        }
        if (ecfg.engine.hil_ack_deadline_ms > 0.0) {
            budget.ack_deadline_ns =
                static_cast<int64_t>(std::llround(ecfg.engine.hil_ack_deadline_ms * 1e6));
        } else if (!hil_catalog.strict_mode) {
            budget.ack_deadline_ns = 1500000000LL;  // 1500 ms
        }
        if (ecfg.engine.hil_control_deadline_ms > 0.0) {
            budget.control_deadline_ns =
                static_cast<int64_t>(std::llround(ecfg.engine.hil_control_deadline_ms * 1e6));
            budget.control_applicable = true;
        } else if (!hil_catalog.strict_mode) {
            budget.control_deadline_ns = 2000000000LL;  // 2000 ms
        }
        if (budget.ack_deadline_ns < budget.delivery_deadline_ns) {
            budget.ack_deadline_ns = budget.delivery_deadline_ns + 5000000LL;
        }
        hil_catalog.budget = budget;

        const auto streams = app->Streams().ListStreams();
        std::unordered_map<std::string, uint32_t> sensor_to_stream;
        for (const auto& s : streams) {
            if (s.output_kind == StreamOutputKind::kColor) {
                sensor_to_stream[s.sensor_id] = s.stream_id;
            }
        }

        uint8_t bit_idx = 0;
        for (const auto& scfg : ecfg.sensors.sensors) {
            if (scfg.type != SensorType::kCamera) continue;
            auto sit = sensor_to_stream.find(scfg.id);
            if (sit == sensor_to_stream.end() || bit_idx >= 64) continue;

            HilStreamSpec hs{};
            hs.camera_id = scfg.id;
            hs.stream_id = sit->second;
            hs.bit_index = bit_idx++;
            if (scfg.frequency_num > 0 && scfg.frequency_den > 0) {
                hs.rate_num = scfg.frequency_num;
                hs.rate_den = scfg.frequency_den;
            } else {
                hs.rate_num =
                    static_cast<int64_t>(scfg.frequency_hz > 0.0 ? scfg.frequency_hz : 30.0);
                hs.rate_den = 1;
            }
            hs.phase = scfg.phase;
            uint32_t w = scfg.width > 0 ? static_cast<uint32_t>(scfg.width) : 320u;
            uint32_t h = scfg.height > 0 ? static_cast<uint32_t>(scfg.height) : 180u;
            if ((w & 1u) != 0u) ++w;
            if ((h & 1u) != 0u) ++h;
            hs.width = w;
            hs.height = h;
            hs.pixel_format = scfg.pixel_format;
            hs.stride_bytes = CalcStrideBytes(hs.pixel_format, hs.width);
            hs.frame_bytes = CalcFrameBytes(hs.pixel_format, hs.width, hs.height);
            hs.priority = hs.bit_index;
            hil_catalog.AddStream(hs);
        }

        const LocalPtpProbeResult ptp_probe = ProbeLocalPtpClock();
        const bool hw_ptp_ok = ptp_probe.hardware_device_present && ptp_probe.kernel_clock_synced &&
                               ptp_probe.estimated_error_ns <= hil_catalog.budget.max_ptp_error_bound_ns;
        hil_ptp_hardware_locked = hw_ptp_ok;

        if (!hil_catalog.Streams().empty() && hil_catalog.Freeze() == SimErrorCode::kOk) {
            hil_monitor = std::make_unique<HilDeadlineMonitor>(hil_catalog);
            PtpClockStatus ptp{};
            ptp.mapping_version = 1;
            ptp.offset_ns = 0;
            if (hil_catalog.strict_mode && !cfg.allow_simulated_ptp_for_local_hil) {
                // Strict HIL mode: report honest hardware PTP lock state (false when no PTP HW).
                ptp.locked = hw_ptp_ok;
                ptp.error_bound_ns =
                    hw_ptp_ok ? ptp_probe.estimated_error_ns
                              : (hil_catalog.budget.max_ptp_error_bound_ns + 1);
                hil_ptp_simulated_local = false;
            } else {
                // Non-strict / local loopback test mode: share local CLOCK_MONOTONIC domain and
                // explicitly flag simulated_local when hardware PTP is absent.
                ptp.locked = true;
                ptp.error_bound_ns = hw_ptp_ok ? ptp_probe.estimated_error_ns : 0;
                hil_ptp_simulated_local = !hw_ptp_ok;
            }
            hil_monitor->SetPtpStatus(ptp);
        }

        app->Metrics().SetGauge("ipc.hil.strict_mode", hil_catalog.strict_mode ? 1.0 : 0.0);
        app->Metrics().SetGauge("ipc.hil.ptp_hardware_locked",
                                hil_ptp_hardware_locked ? 1.0 : 0.0);
        app->Metrics().SetGauge("ipc.hil.ptp_simulated_local",
                                hil_ptp_simulated_local ? 1.0 : 0.0);
    }

    size_t ReclaimClientLeasesStateLocked(uint64_t client_id) {
        auto it = active_leases_by_client.find(client_id);
        if (it == active_leases_by_client.end()) return 0;
        const size_t reclaimed = it->second.size();
        for (uint64_t lid : it->second) {
            active_leases.erase(lid);
        }
        active_leases_by_client.erase(it);
        if (app) {
            app->Metrics().SetGauge("ipc.active_leases",
                                    static_cast<double>(active_leases.size()));
            if (reclaimed > 0) {
                app->Metrics().IncrementCounter("ipc.leases_reclaimed_on_disconnect", reclaimed);
            }
        }
        return reclaimed;
    }

    size_t ReclaimExpiredLeasesStateLocked(int64_t now_ns, int64_t ttl_ns) {
        if (ttl_ns <= 0 || active_leases.empty()) return 0;
        size_t reclaimed = 0;
        for (auto it = active_leases.begin(); it != active_leases.end();) {
            if (now_ns >= it->second.issued_wall_ns &&
                (now_ns - it->second.issued_wall_ns) >= ttl_ns) {
                auto cit = active_leases_by_client.find(it->second.client_id);
                if (cit != active_leases_by_client.end()) {
                    cit->second.erase(it->first);
                    if (cit->second.empty()) active_leases_by_client.erase(cit);
                }
                it = active_leases.erase(it);
                ++reclaimed;
            } else {
                ++it;
            }
        }
        if (reclaimed > 0 && app) {
            app->Metrics().SetGauge("ipc.active_leases",
                                    static_cast<double>(active_leases.size()));
            app->Metrics().IncrementCounter("ipc.leases_reclaimed_expired", reclaimed);
        }
        return reclaimed;
    }

    size_t ReclaimLeasesForOldRunStateLocked(RunBatchId old_run) {
        size_t reclaimed = 0;
        for (auto it = active_leases.begin(); it != active_leases.end();) {
            if (it->second.run_batch == old_run) {
                auto cit = active_leases_by_client.find(it->second.client_id);
                if (cit != active_leases_by_client.end()) {
                    cit->second.erase(it->first);
                    if (cit->second.empty()) active_leases_by_client.erase(cit);
                }
                it = active_leases.erase(it);
                ++reclaimed;
            } else {
                ++it;
            }
        }
        for (auto it = pending_barriers.begin(); it != pending_barriers.end();) {
            if (it->second.run_id == old_run) {
                it = pending_barriers.erase(it);
            } else {
                ++it;
            }
        }
        // Clear any queued observer bundles from the previous run batch (lock order: state_mu -> obs_mu).
        for (auto& kv : sessions) {
            auto& obs = kv.second;
            if (!obs) continue;
            std::lock_guard<std::mutex> olk(obs->obs_mu);
            obs->obs_queue.clear();
        }
        if (app) {
            app->Metrics().SetGauge("ipc.active_leases",
                                    static_cast<double>(active_leases.size()));
            app->Metrics().SetGauge("ipc.pending_barriers",
                                    static_cast<double>(pending_barriers.size()));
        }
        return reclaimed;
    }

    void ClearClientBarriersStateLocked(uint64_t client_id) {
        for (auto it = pending_barriers.begin(); it != pending_barriers.end();) {
            if (it->first.client_id == client_id) {
                it = pending_barriers.erase(it);
            } else {
                ++it;
            }
        }
        if (app) {
            app->Metrics().SetGauge("ipc.pending_barriers",
                                    static_cast<double>(pending_barriers.size()));
        }
    }

    void RefreshWildcardObserverSubscriptionsLocked() {
        // Caller must hold both step_exec_mu and state_mu.
        if (!app || !config_loaded) return;
        const auto all_streams = app->Streams().ListStreams();
        for (auto& kv : sessions) {
            auto& s = kv.second;
            if (!s || !s->subscribed || !s->subscribe_all) continue;
            s->subscribed_stream_ids.clear();
            s->sub_id_to_stream.clear();
            for (const auto& sd : all_streams) {
                if (sd.privileged_ground_truth && !s->include_ground_truth) continue;
                const uint64_t sub_id = s->next_subscription_id++;
                s->subscribed_stream_ids.insert(sd.stream_id);
                s->sub_id_to_stream[sub_id] = sd.stream_id;
            }
        }
    }

    bool HasSubscribedObserversStateLocked(uint64_t source_session_id) const {
        for (const auto& kv : sessions) {
            const auto& obs = kv.second;
            if (!obs || obs->session_id == source_session_id) continue;
            if (obs->connected && obs->subscribed && !obs->IsAdvancing()) {
                return true;
            }
        }
        return false;
    }

    void BroadcastStepToObserversStateLocked(
        uint64_t source_session_id,
        const std::shared_ptr<const ObserverStepBundle>& bundle) {
        if (!bundle) return;
        for (auto& kv : sessions) {
            auto& obs = kv.second;
            if (!obs || obs->session_id == source_session_id) continue;
            if (!obs->connected || !obs->subscribed || obs->IsAdvancing()) continue;
            {
                std::lock_guard<std::mutex> olk(obs->obs_mu);
                if (obs->obs_queue.size() >= ClientSession::kMaxObserverQueueDepth) {
                    obs->obs_queue.pop_front();
                    if (app) app->Metrics().IncrementCounter("ipc.observer_dropped_steps");
                }
                obs->obs_queue.push_back(bundle);
            }
            obs->obs_cv.notify_one();
        }
    }

    void NotifyAllObserversStateLocked() {
        for (auto& kv : sessions) {
            auto& obs = kv.second;
            if (!obs) continue;
            obs->obs_cv.notify_all();
        }
    }

    uint64_t server_instance_id = 0;
};

SimIpcServer::SimIpcServer(const IpcServerConfig& config)
    : config_(config), shared_(std::make_unique<SharedState>()) {
    shared_->server_instance_id =
        g_shm_server_instance_seq.fetch_add(1, std::memory_order_relaxed) + 1u;
    SimEngineAppOptions init_opts = config_.app_options;
    init_opts.enable_ground_truth_stream = true;
    shared_->app = std::make_unique<SimEngineApp>(init_opts);
    shared_->hil_edf_sender = std::make_unique<HilEdfSender>(256u, 192u);
    if (!config_.initial_config_path.empty()) {
        ConfigLoadResult loaded = shared_->app->LoadConfig(config_.initial_config_path);
        if (loaded.ok) {
            shared_->config_loaded = true;
            shared_->RebuildHilCatalogLocked(config_);
        }
    }
    shared_->SyncCachedStateLocked();
}

SimIpcServer::~SimIpcServer() {
    Close();
}

SimErrorCode SimIpcServer::StartListening() {
    if (listening_) return SimErrorCode::kOk;
    SimErrorCode rc = SimErrorCode::kInvalidArgument;
    if (config_.transport == IpcTransportKind::kUnixDomainSocket) {
        rc = uds_server_.Listen(config_.uds_path);
    } else {
        rc = ipc::TcpListen(&tcp_server_, config_.tcp_host, config_.tcp_port);
    }
    if (rc == SimErrorCode::kOk) {
        listening_ = true;
    }
    return rc;
}

uint16_t SimIpcServer::BoundTcpPort() const {
    return tcp_server_.BoundPort();
}

const std::string& SimIpcServer::BoundTcpHost() const {
    return tcp_server_.BoundHost();
}

const std::string& SimIpcServer::BoundUdsPath() const {
    return uds_server_.Path();
}

uint64_t SimIpcServer::ActiveLeaseCount() const {
    std::lock_guard<std::mutex> lk(shared_->state_mu);
    return static_cast<uint64_t>(shared_->active_leases.size());
}

uint64_t SimIpcServer::PendingBarrierCount() const {
    std::lock_guard<std::mutex> lk(shared_->state_mu);
    return static_cast<uint64_t>(shared_->pending_barriers.size());
}

uint32_t SimIpcServer::CurrentHilPacingVersion() const {
    std::lock_guard<std::mutex> lk(shared_->state_mu);
    return shared_->hil_pacing_version;
}

int64_t SimIpcServer::HilEdfLinkFreeNs() const {
    std::lock_guard<std::mutex> lk(shared_->state_mu);
    return shared_->hil_edf_sender ? shared_->hil_edf_sender->LinkFreeNs() : 0;
}

void SimIpcServer::RequestStop() {
    stop_requested_.store(true, std::memory_order_release);
    if (shared_) {
        std::lock_guard<std::mutex> lk(shared_->state_mu);
        shared_->NotifyAllObserversStateLocked();
    }
}

void SimIpcServer::Close() {
    RequestStop();
    uds_server_.Close();
    tcp_server_.Close();
    listening_ = false;
}

SimErrorCode SimIpcServer::Run() {
    if (!listening_) {
        SimErrorCode rc = StartListening();
        if (rc != SimErrorCode::kOk) return rc;
    }

    struct WorkerSlot {
        std::thread thread;
        std::shared_ptr<std::atomic<bool>> finished;
    };

    std::vector<WorkerSlot> workers;
    auto reap_finished_workers = [&]() {
        for (auto it = workers.begin(); it != workers.end();) {
            if (it->finished->load(std::memory_order_acquire)) {
                if (it->thread.joinable()) it->thread.join();
                it = workers.erase(it);
            } else {
                ++it;
            }
        }
    };

    uint64_t next_session_id = 1;
    uint64_t accepted_sessions = 0;

    while (!stop_requested_.load(std::memory_order_acquire)) {
        reap_finished_workers();

        if (config_.max_sessions > 0 && accepted_sessions >= config_.max_sessions) {
            break;
        }

        std::unique_ptr<SocketWireTransport> client;
        if (config_.transport == IpcTransportKind::kUnixDomainSocket) {
            client = uds_server_.Accept(config_.accept_poll_ms);
        } else {
            client = tcp_server_.Accept(config_.accept_poll_ms);
        }
        if (!client) {
            continue;
        }

        const uint64_t sid = next_session_id++;
        ++accepted_sessions;
        auto done_flag = std::make_shared<std::atomic<bool>>(false);
        std::thread t([this, c = std::move(client), sid, done_flag]() mutable {
            HandleSession(std::move(c), sid);
            handled_sessions_.fetch_add(1, std::memory_order_acq_rel);
            done_flag->store(true, std::memory_order_release);
        });
        workers.push_back(WorkerSlot{std::move(t), std::move(done_flag)});
    }

    for (auto& w : workers) {
        if (w.thread.joinable()) {
            w.thread.join();
        }
    }
    workers.clear();
    return SimErrorCode::kOk;
}

void SimIpcServer::HandleSession(std::unique_ptr<SocketWireTransport> transport,
                                 uint64_t session_id) {
    auto sess = std::make_shared<ClientSession>();
    sess->session_id = session_id;
    {
        std::lock_guard<std::mutex> lk(shared_->state_mu);
        shared_->sessions[session_id] = sess;
    }

    const uint32_t safe_wire_cap = std::min<uint32_t>(
        config_.max_inline_payload_bytes > 0 ? config_.max_inline_payload_bytes
                                             : ipc::kMaxSafeIpcPayloadBytes,
        kMaxSafeWireBodyBytes);

    auto maybe_reclaim_expired_leases = [&]() {
        if (config_.lease_ttl_ms <= 0) return;
        const int64_t now_ns = MonotonicNowNs();
        const int64_t ttl_ns = config_.lease_ttl_ms * 1000000LL;
        std::lock_guard<std::mutex> lk(shared_->state_mu);
        if (shared_->active_leases.empty()) return;
        if (now_ns - shared_->last_lease_reclaim_wall_ns < std::min<int64_t>(ttl_ns, 500000000LL)) {
            return;
        }
        shared_->last_lease_reclaim_wall_ns = now_ns;
        const size_t reclaimed = shared_->ReclaimExpiredLeasesStateLocked(now_ns, ttl_ns);
        if (reclaimed > 0) {
            total_reclaimed_leases_.fetch_add(reclaimed, std::memory_order_acq_rel);
        }
    };

    auto register_tracked_lease = [&](SensorSampleHeader& hdr,
                                      RunBatchId run_batch,
                                      uint64_t shm_seq) {
        std::lock_guard<std::mutex> lk(shared_->state_mu);
        const uint64_t lid = shared_->next_lease_id++;
        hdr.lease.run_batch = run_batch;
        hdr.lease.pool_id = static_cast<uint32_t>(session_id & 0xFFFFFFFFu);
        hdr.lease.slot_index = static_cast<uint32_t>(shm_seq & 0xFFFFFFFFu);
        hdr.lease.generation = 1u;
        hdr.lease.lease_id = lid;

        shared_->active_leases[lid] = ActiveLeaseRecord{
            session_id, run_batch, hdr.stream_id, hdr.sample_id, shm_seq, MonotonicNowNs()};
        shared_->active_leases_by_client[session_id].insert(lid);
        if (shared_->app) {
            shared_->app->Metrics().SetGauge("ipc.active_leases",
                                             static_cast<double>(shared_->active_leases.size()));
        }
    };

    auto register_pending_barrier = [&](RunBatchId run_id,
                                        uint64_t request_id,
                                        uint64_t step_index,
                                        uint32_t expected_samples) {
        std::lock_guard<std::mutex> lk(shared_->state_mu);
        shared_->pending_barriers[BarrierKey{session_id, step_index}] = PendingBarrierRecord{
            session_id, run_id, request_id, step_index, expected_samples, MonotonicNowNs()};
        if (shared_->app) {
            shared_->app->Metrics().SetGauge(
                "ipc.pending_barriers", static_cast<double>(shared_->pending_barriers.size()));
        }
    };

    // Push bytes into session SHM ring with bounded backpressure wait and explicit overflow metrics.
    auto push_shm_with_backpressure = [&](const uint8_t* data,
                                          uint32_t len,
                                          uint64_t* seq_out) -> SimErrorCode {
        if (!sess->shm_active || len == 0 || len > sess->shm.SlotPayloadBytes()) {
            return SimErrorCode::kInvalidArgument;
        }
        const uint64_t seq = sess->next_shm_seq;
        SimErrorCode prc = sess->shm.Push(data, len, seq);
        if (prc == SimErrorCode::kOk) {
            sess->next_shm_seq = seq + 1;
            if (seq_out) *seq_out = seq;
            return SimErrorCode::kOk;
        }
        if (prc == SimErrorCode::kBufferPoolExhausted && config_.shm_backpressure_wait_ms > 0) {
            total_shm_backpressure_.fetch_add(1, std::memory_order_acq_rel);
            if (shared_->app) {
                shared_->app->Metrics().IncrementCounter("ipc.shm_backpressure_events");
            }
            const int64_t deadline_ns =
                MonotonicNowNs() +
                static_cast<int64_t>(config_.shm_backpressure_wait_ms) * 1000000LL;
            while (!stop_requested_.load(std::memory_order_acquire) &&
                   MonotonicNowNs() < deadline_ns) {
                std::this_thread::sleep_for(std::chrono::microseconds(250));
                prc = sess->shm.Push(data, len, seq);
                if (prc == SimErrorCode::kOk) {
                    sess->next_shm_seq = seq + 1;
                    if (seq_out) *seq_out = seq;
                    return SimErrorCode::kOk;
                }
                if (prc != SimErrorCode::kBufferPoolExhausted) {
                    break;
                }
            }
        }
        if (prc == SimErrorCode::kBufferPoolExhausted) {
            total_shm_overflows_.fetch_add(1, std::memory_order_acq_rel);
            if (shared_->app) {
                shared_->app->Metrics().IncrementCounter("ipc.shm_overflow_events");
            }
        }
        return prc;
    };

    auto send_standard_sample = [&](const DeliveredSensorRecord& rec,
                                    RunBatchId run_batch,
                                    uint64_t request_id) -> SimErrorCode {
        // Production zero-copy GPU OPAQUE_FD delivery over AF_UNIX SCM_RIGHTS when opted in.
        if (config_.transport == IpcTransportKind::kUnixDomainSocket &&
            config_.enable_external_memory_fd_for_uds &&
            rec.exported_opaque_fd >= 0) {
            SensorSampleHeader ext_hdr = rec.header;
            if (rec.payload.empty()) {
                register_tracked_lease(ext_hdr, run_batch, 0u);
            }
            WireExternalMemoryFdMsg ext{};
            ext.sensor_id = rec.sensor_id;
            ext.stream_id = ext_hdr.stream_id;
            ext.sample_id = ext_hdr.sample_id;
            ext.size_bytes = rec.exported_size_bytes;
            ext.offset_bytes = 0u;
            ext.width = rec.width;
            ext.height = rec.height;
            ext.stride_bytes = rec.exported_stride_bytes;
            ext.pixel_format = rec.pixel_format;
            ext.dedicated_allocation = true;
            ext.is_optimal_image = false;
            ext.has_semaphore_fd = false;
            ext.lease = ext_hdr.lease;

            WireFrame ext_wf = ipc::MakeFrame(WireMessageType::kExternalMemoryFd,
                                              EncodeExternalMemoryFdMsg(ext),
                                              request_id,
                                              run_batch,
                                              ext_hdr.sample_time_end);
            SimErrorCode fd_rc = transport->SendFrameWithFds(ext_wf, {rec.exported_opaque_fd});
            if (fd_rc != SimErrorCode::kOk) {
                return fd_rc;
            }
            total_external_fd_frames_.fetch_add(1u, std::memory_order_relaxed);
            if (shared_->app) {
                shared_->app->Metrics().IncrementCounter("ipc.external_memory_fd_sent");
            }
            // When host readback was skipped (pure GPU OPAQUE_FD consumer), skip SHM/inline copy.
            if (rec.payload.empty()) {
                return SimErrorCode::kOk;
            }
        }

        ipc::SensorSampleMsg sm{};
        sm.header = rec.header;
        sm.sensor_kind = (rec.is_ground_truth ||
                          rec.output_kind == StreamOutputKind::kGroundTruth ||
                          rec.ground_truth.has_value())
                             ? ipc::IpcSensorKind::kGroundTruth
                             : MapSensorType(rec.sensor_type);
        sm.width = rec.width;
        sm.height = rec.height;
        sm.pixel_format = rec.pixel_format;

        uint64_t used_shm_seq = 0;
        const uint32_t cap = std::max<uint32_t>(
            sess->shm_active ? sess->shm.SlotPayloadBytes() : 0u, safe_wire_cap);

        // Zero-copy SHM direct-write fast path for camera frames (avoids extra 6 MB/cam tx_buf copy!).
        if (rec.sensor_type == SensorType::kCamera && !rec.payload.empty() &&
            sess->shm_active && rec.payload.size() <= sess->shm.SlotPayloadBytes() &&
            rec.payload.size() <= cap) {
            const uint32_t cam_bytes = static_cast<uint32_t>(rec.payload.size());
            sm.payload_bytes = cam_bytes;
            sm.original_payload_bytes = cam_bytes;
            SimErrorCode prc = push_shm_with_backpressure(rec.payload.data(), cam_bytes, &used_shm_seq);
            if (prc == SimErrorCode::kOk) {
                sm.payload_in_shm = true;
                sm.shm_seq = used_shm_seq;
                if (config_.enable_shm_checksum || sess->request_shm_checksum) {
                    std::vector<uint8_t> tmp_chk(rec.payload.begin(), rec.payload.end());
                    sm.checksum = HilEdfSender::ComputeChecksum(tmp_chk);
                } else {
                    sm.checksum = 0u;
                }
            } else if (prc == SimErrorCode::kBufferPoolExhausted &&
                       !config_.allow_shm_overflow_inline_fallback) {
                return SimErrorCode::kBufferPoolExhausted;
            } else {
                sm.payload_in_shm = false;
                sm.inline_payload.assign(rec.payload.begin(), rec.payload.end());
                sm.checksum = HilEdfSender::ComputeChecksum(sm.inline_payload);
            }
        } else {
            std::vector<uint8_t> tx_buf;
            uint32_t orig_bytes = 0;
            BuildTransportPayload(rec, cap, &tx_buf, &orig_bytes);
            sm.payload_bytes = static_cast<uint32_t>(tx_buf.size());
            sm.original_payload_bytes = orig_bytes;

            if (sess->shm_active && !tx_buf.empty() &&
                tx_buf.size() <= sess->shm.SlotPayloadBytes()) {
                SimErrorCode prc = push_shm_with_backpressure(
                    tx_buf.data(), static_cast<uint32_t>(tx_buf.size()), &used_shm_seq);
                if (prc == SimErrorCode::kOk) {
                    sm.payload_in_shm = true;
                    sm.shm_seq = used_shm_seq;
                    // Optional full-frame CPU CRC32 over local trusted SHM (off by default).
                    sm.checksum = (config_.enable_shm_checksum || sess->request_shm_checksum)
                                      ? HilEdfSender::ComputeChecksum(tx_buf)
                                      : 0u;
                } else if (prc == SimErrorCode::kBufferPoolExhausted &&
                           !config_.allow_shm_overflow_inline_fallback) {
                    // Explicit backpressure: never silently dump multi-MB frames inline over UDS.
                    return SimErrorCode::kBufferPoolExhausted;
                } else {
                    sm.payload_in_shm = false;
                    sm.checksum = HilEdfSender::ComputeChecksum(tx_buf);
                    sm.inline_payload = std::move(tx_buf);
                }
            } else {
                sm.payload_in_shm = false;
                sm.checksum = HilEdfSender::ComputeChecksum(tx_buf);
                sm.inline_payload = std::move(tx_buf);
            }
        }

        register_tracked_lease(sm.header, run_batch, used_shm_seq);

        WireFrame sf = ipc::MakeFrame(WireMessageType::kSensorSample,
                                      ipc::EncodeStandardSample(sm),
                                      request_id,
                                      run_batch,
                                      rec.header.sample_time_end);
        return transport->SendFrame(sf);
    };

    auto send_step_manifest = [&](const AppStepSummary& summary,
                                  RunBatchId run_id,
                                  uint64_t request_id,
                                  const std::unordered_set<uint32_t>& sub_ids,
                                  uint32_t total_expected) -> SimErrorCode {
        ipc::StepManifestMsg man{};
        man.run_id = run_id;
        man.request_id = request_id;
        man.step_index = summary.step_index;
        man.t_start = summary.t_start;
        man.t_end = summary.t_end;
        man.status = summary.code;
        man.total_expected_samples = total_expected;

        std::map<uint32_t, ipc::StepManifestEntry> by_stream;
        for (const auto& rec : summary.samples) {
            if (!sub_ids.empty() && sub_ids.count(rec.header.stream_id) == 0) {
                continue;
            }
            auto& entry = by_stream[rec.header.stream_id];
            entry.stream_id = rec.header.stream_id;
            entry.sensor_id = rec.sensor_id;
            entry.expected_count += 1;
            entry.expected_sequences.push_back(rec.header.sequence);
        }
        for (auto& kv : by_stream) {
            man.streams.push_back(std::move(kv.second));
        }
        return transport->SendFrame(ipc::MakeFrame(WireMessageType::kStepManifest,
                                                   ipc::EncodeStepManifest(man),
                                                   request_id, run_id, summary.t_end));
    };

    auto emit_hil_groups_for_step = [&](const AppStepSummary& summary,
                                        RunBatchId run_batch,
                                        uint64_t request_id,
                                        int64_t step_start_wall_ns,
                                        int64_t step_done_wall_ns,
                                        const std::unordered_set<uint32_t>& sub_ids,
                                        uint64_t* groups_sent_out) -> SimErrorCode {
        // Build manifests & enqueue into persistent HilEdfSender under state_mu, then send unlocked.
        struct PreparedGroup {
            FrameGroupManifest manifest;
        };
        std::vector<PreparedGroup> prepared_groups;
        std::unordered_map<uint64_t, FrameGroupManifest> manifest_by_group;
        std::unordered_map<uint32_t, HilStreamSpec> spec_by_stream;
        std::vector<const DeliveredSensorRecord*> non_cam_records;
        const int64_t compute_done_ns = std::max<int64_t>(step_done_wall_ns, step_start_wall_ns + 1);

        {
            std::lock_guard<std::mutex> lk(shared_->state_mu);
            if (!shared_->hil_edf_sender) {
                shared_->hil_edf_sender = std::make_unique<HilEdfSender>(256u, 192u);
            }
            std::map<RationalTime, std::vector<const DeliveredSensorRecord*>> cam_groups;
            for (const auto& rec : summary.samples) {
                if (!sub_ids.empty() && sub_ids.count(rec.header.stream_id) == 0) {
                    continue;
                }
                if (rec.sensor_type == SensorType::kCamera &&
                    shared_->hil_catalog.IsFrozen() &&
                    shared_->hil_catalog.FindByStreamId(rec.header.stream_id) != nullptr) {
                    cam_groups[rec.header.sample_time_end].push_back(&rec);
                } else {
                    non_cam_records.push_back(&rec);
                }
            }

            const int64_t enqueue_now = std::max<int64_t>(MonotonicNowNs(), compute_done_ns);
            for (const auto& kv : cam_groups) {
                const RationalTime& sample_time = kv.first;
                const auto& recs = kv.second;

                uint64_t due_bitmap = 0;
                for (const auto* r : recs) {
                    const HilStreamSpec* sp =
                        shared_->hil_catalog.FindByStreamId(r->header.stream_id);
                    if (sp) due_bitmap |= (1ULL << sp->bit_index);
                }
                if (due_bitmap == 0) continue;

                FrameGroupManifest manifest{};
                manifest.key.run_batch = run_batch;
                manifest.key.sync_group_id = shared_->hil_catalog.sync_group_id;
                manifest.key.frame_group_id = ++shared_->next_hil_group_id;
                manifest.key.sample_time = sample_time;
                // Record pre-step wall timestamp + dynamic non-strict cumulative pacing offset.
                manifest.release_wall_ns = step_start_wall_ns + shared_->hil_cumulative_offset_ns;
                manifest.due_stream_bitmap = due_bitmap;
                manifest.pacing_version = shared_->hil_pacing_version;
                manifest.config_version = shared_->hil_catalog.config_version;
                manifest.calibration_version = shared_->hil_catalog.calibration_version;
                shared_->last_hil_group_id = manifest.key.frame_group_id;

                if (shared_->hil_monitor) {
                    shared_->hil_monitor->RecordGroupScheduled(manifest);
                    shared_->hil_monitor->MarkGroupReleased(manifest.key.frame_group_id);
                    shared_->hil_monitor->RecordComputeDone(manifest.key.frame_group_id,
                                                            compute_done_ns);
                }

                prepared_groups.push_back(PreparedGroup{manifest});
                manifest_by_group[manifest.key.frame_group_id] = manifest;

                for (const auto* r : recs) {
                    const HilStreamSpec* sp =
                        shared_->hil_catalog.FindByStreamId(r->header.stream_id);
                    if (!sp) continue;
                    spec_by_stream[sp->stream_id] = *sp;

                    std::vector<uint8_t> frame_payload;
                    uint32_t orig_bytes = 0;
                    const bool valid_cam_frame = r->header.valid && !r->payload.empty();
                    if (valid_cam_frame) {
                        BuildTransportPayload(*r, safe_wire_cap, &frame_payload, &orig_bytes);
                    }

                    HilSendTask task{};
                    task.frame_group_id = manifest.key.frame_group_id;
                    task.stream_id = sp->stream_id;
                    task.camera_id = sp->camera_id;
                    task.sample_id = r->header.sample_id;
                    task.stream_seq = r->header.sequence;
                    task.deadline_ns =
                        manifest.release_wall_ns + shared_->hil_catalog.budget.delivery_deadline_ns;
                    task.priority = sp->priority;
                    task.ready_wall_ns = compute_done_ns;
                    task.lease = r->header.lease;
                    task.sample_valid = valid_cam_frame && !frame_payload.empty();
                    task.payload = std::move(frame_payload);

                    if (shared_->hil_edf_sender->HighWatermarkReached() && shared_->app) {
                        shared_->app->Metrics().IncrementCounter("ipc.hil.edf_high_watermark_hits");
                    }
                    SimErrorCode eq_rc =
                        shared_->hil_edf_sender->Enqueue(std::move(task), enqueue_now);
                    if (eq_rc != SimErrorCode::kOk && shared_->app) {
                        shared_->app->Metrics().IncrementCounter("ipc.hil.edf_queue_drops");
                    }
                }
            }
        }

        // Send all FrameGroupManifest headers first so the receiver registers every group
        // before EDF-scheduled stream fragments arrive.
        for (const auto& pg : prepared_groups) {
            WireFrame mf = ipc::MakeControlFrame(ipc::ControlOp::kHilGroupManifest,
                                                 ipc::EncodeHilGroupManifest(pg.manifest),
                                                 request_id,
                                                 pg.manifest.key.run_batch,
                                                 pg.manifest.key.sample_time);
            SimErrorCode s_rc = transport->SendFrame(mf);
            if (s_rc != SimErrorCode::kOk) return s_rc;
            if (groups_sent_out) ++(*groups_sent_out);
        }

        // Dispatch camera streams via persistent HilEdfSender (preserving link_free_ns_ and
        // watermark across steps while shedding expired tasks).
        const uint32_t mtu = std::max<uint32_t>(1024u, config_.hil_mtu_bytes);
        std::vector<HilSendRecord> dispatched;
        uint64_t new_shed_count = 0;
        {
            std::lock_guard<std::mutex> lk(shared_->state_mu);
            if (shared_->hil_edf_sender) {
                HilSendRecord send_rec{};
                while (shared_->hil_edf_sender->DispatchNext(
                    std::max<int64_t>(MonotonicNowNs(), compute_done_ns), &send_rec)) {
                    dispatched.push_back(std::move(send_rec));
                }
                const uint64_t total_shed = shared_->hil_edf_sender->ShedExpiredCount();
                if (total_shed > shared_->hil_edf_last_reported_shed) {
                    new_shed_count = total_shed - shared_->hil_edf_last_reported_shed;
                    shared_->hil_edf_last_reported_shed = total_shed;
                }
                if (shared_->app) {
                    shared_->app->Metrics().SetGauge(
                        "ipc.hil.edf_link_free_ns",
                        static_cast<double>(shared_->hil_edf_sender->LinkFreeNs()));
                }
            }
        }

        for (const auto& send_rec : dispatched) {
            auto mit = manifest_by_group.find(send_rec.task.frame_group_id);
            auto sit = spec_by_stream.find(send_rec.task.stream_id);
            if (mit == manifest_by_group.end() || sit == spec_by_stream.end()) continue;

            if (!send_rec.task.sample_valid || send_rec.task.payload.empty()) {
                // Propagate explicit sample_valid = false (never inject fake 4096-byte patterns).
                HilFrameFragment inv = HilEdfSender::MakeInvalidFragment(
                    mit->second, sit->second, send_rec.task.sample_id, send_rec.task.stream_seq,
                    send_rec.task.sample_id);
                WireFrame ff = ipc::MakeFrame(WireMessageType::kSensorSample,
                                              ipc::EncodeHilFragment(inv),
                                              request_id,
                                              mit->second.key.run_batch,
                                              mit->second.key.sample_time);
                SimErrorCode s_rc = transport->SendFrame(ff);
                if (s_rc != SimErrorCode::kOk) return s_rc;
                continue;
            }

            // Local SHM fast-path for HIL camera frames when receiver opted into SHM over UDS.
            if (sess->shm_active && send_rec.task.payload.size() <= sess->shm.SlotPayloadBytes()) {
                uint64_t shm_seq = 0;
                SimErrorCode prc = push_shm_with_backpressure(
                    send_rec.task.payload.data(),
                    static_cast<uint32_t>(send_rec.task.payload.size()),
                    &shm_seq);
                if (prc == SimErrorCode::kOk) {
                    HilFrameFragment meta{};
                    meta.key = mit->second.key;
                    meta.camera_id = sit->second.camera_id;
                    meta.stream_id = sit->second.stream_id;
                    meta.sample_id = send_rec.task.sample_id;
                    meta.stream_seq = send_rec.task.stream_seq;
                    meta.pacing_version = mit->second.pacing_version;
                    meta.config_version = mit->second.config_version;
                    meta.calibration_version = mit->second.calibration_version;
                    meta.snapshot_id = send_rec.task.sample_id;
                    meta.pixel_format = sit->second.pixel_format;
                    meta.width = sit->second.width;
                    meta.height = sit->second.height;
                    meta.stride_bytes = sit->second.stride_bytes;
                    meta.total_bytes = static_cast<uint32_t>(send_rec.task.payload.size());
                    meta.stream_checksum =
                        (config_.enable_shm_checksum || sess->request_shm_checksum)
                            ? HilEdfSender::ComputeChecksum(send_rec.task.payload)
                            : 0u;
                    meta.sample_valid = true;

                    WireFrame ff = ipc::MakeFrame(WireMessageType::kSensorSample,
                                                  EncodeHilShmFrame(meta, shm_seq),
                                                  request_id,
                                                  mit->second.key.run_batch,
                                                  mit->second.key.sample_time);
                    SimErrorCode s_rc = transport->SendFrame(ff);
                    if (s_rc != SimErrorCode::kOk) return s_rc;
                    continue;
                }
            }

            auto frags = HilEdfSender::FragmentPayload(
                mit->second, sit->second, send_rec.task.sample_id, send_rec.task.stream_seq,
                send_rec.task.sample_id, send_rec.task.payload, mtu);

            for (const auto& frag : frags) {
                WireFrame ff = ipc::MakeFrame(WireMessageType::kSensorSample,
                                              ipc::EncodeHilFragment(frag),
                                              request_id,
                                              mit->second.key.run_batch,
                                              mit->second.key.sample_time);
                SimErrorCode s_rc = transport->SendFrame(ff);
                if (s_rc != SimErrorCode::kOk) return s_rc;
            }
        }

        if (new_shed_count > 0 && shared_->app) {
            shared_->app->Metrics().IncrementCounter("ipc.hil.edf_shed_expired", new_shed_count);
        }

        for (const auto* r : non_cam_records) {
            SimErrorCode s_rc = send_standard_sample(*r, run_batch, request_id);
            if (s_rc != SimErrorCode::kOk) return s_rc;
        }
        return SimErrorCode::kOk;
    };

    auto execute_step_exec_locked = [&](uint64_t req_id,
                                        ipc::StepRespMsg* sresp_out,
                                        AppStepSummary* summary_out,
                                        int64_t* step_start_ns_out,
                                        int64_t* step_done_ns_out) {
        // Caller holds step_exec_mu ONLY (NOT state_mu!) so heartbeats & status queries never
        // stall while SimEngineApp::Step() / Vulkan renders!
        const uint64_t gpu_frames_before =
            shared_->app->Metrics().GetCounter("gpu.frames_rendered");
        const auto gstats_before =
            shared_->app->Metrics().GetWindowStats("gpu.frame_group_total_ms");
        const auto pstats_before = shared_->app->Metrics().GetWindowStats("physics.step_ms");
        const auto sstats_before = shared_->app->Metrics().GetWindowStats("sensors.cpu_ms");
        const auto lidar_gpu_before =
            shared_->app->Metrics().GetWindowStats("sensors.lidar.gpu_ms");
        const auto radar_gpu_before =
            shared_->app->Metrics().GetWindowStats("sensors.radar.gpu_ms");

        const int64_t t_start_ns = MonotonicNowNs();
        AppStepSummary summary =
            (shared_->app->Config().run.time.mode == SteppingMode::kSynchronous)
                ? shared_->app->Step()
                : shared_->app->RunAutoInterval();
        const int64_t t_done_ns = MonotonicNowNs();

        const double step_wall_ms =
            static_cast<double>(std::max<int64_t>(0, t_done_ns - t_start_ns)) / 1e6;
        const uint64_t gpu_frames_after =
            shared_->app->Metrics().GetCounter("gpu.frames_rendered");

        auto extract_step_metric = [](const WindowStats& before, const WindowStats& after,
                                      bool allow_mean_fallback) -> double {
            if (after.count > before.count) {
                if (after.count == before.count + 1u) {
                    const double delta =
                        after.mean * static_cast<double>(after.count) -
                        before.mean * static_cast<double>(before.count);
                    if (std::isfinite(delta) && delta >= 0.0) return delta;
                }
                return after.mean;
            }
            return (allow_mean_fallback && after.count > 0) ? after.mean : 0.0;
        };

        double render_gpu_ms = 0.0;
        if (gpu_frames_after > gpu_frames_before) {
            const auto gstats_after =
                shared_->app->Metrics().GetWindowStats("gpu.frame_group_total_ms");
            render_gpu_ms = extract_step_metric(gstats_before, gstats_after, true);
        }
        render_gpu_ms += extract_step_metric(
            lidar_gpu_before, shared_->app->Metrics().GetWindowStats("sensors.lidar.gpu_ms"), false);
        render_gpu_ms += extract_step_metric(
            radar_gpu_before, shared_->app->Metrics().GetWindowStats("sensors.radar.gpu_ms"), false);

        const auto pstats_after = shared_->app->Metrics().GetWindowStats("physics.step_ms");
        const auto sstats_after = shared_->app->Metrics().GetWindowStats("sensors.cpu_ms");
        double physics_ms = extract_step_metric(pstats_before, pstats_after, true);
        double sensor_cpu_ms = extract_step_metric(sstats_before, sstats_after, true);

        // When SimEngineApp does not emit separate physics.step_ms / sensors.cpu_ms window
        // samples, derive measured non-GPU CPU attribution from actual step_wall_ms - render_gpu_ms.
        const double non_gpu_ms = std::max(0.0, step_wall_ms - render_gpu_ms);
        if (physics_ms <= 0.0 && sensor_cpu_ms <= 0.0 && non_gpu_ms > 0.0) {
            const bool has_phys = (summary.ego_commits_in_step > 0);
            const bool has_sens = (!summary.samples.empty());
            if (has_phys && has_sens) {
                // Weight by actual work performed in this step (commits vs sensor records).
                const double phys_weight = static_cast<double>(summary.ego_commits_in_step);
                const double sens_weight = static_cast<double>(summary.samples.size()) * 2.0;
                const double denom = phys_weight + sens_weight;
                physics_ms = non_gpu_ms * (phys_weight / denom);
                sensor_cpu_ms = non_gpu_ms * (sens_weight / denom);
            } else if (has_phys) {
                physics_ms = non_gpu_ms;
            } else if (has_sens) {
                sensor_cpu_ms = non_gpu_ms;
            }
        } else if (physics_ms <= 0.0 && summary.ego_commits_in_step > 0 &&
                   non_gpu_ms > sensor_cpu_ms) {
            physics_ms = non_gpu_ms - sensor_cpu_ms;
        } else if (sensor_cpu_ms <= 0.0 && !summary.samples.empty() && non_gpu_ms > physics_ms) {
            sensor_cpu_ms = non_gpu_ms - physics_ms;
        }

        ipc::StepRespMsg sresp{};
        sresp.run_id = shared_->app->RunBatch();
        sresp.request_id = req_id;
        sresp.step_index = summary.step_index;
        sresp.t_start = summary.t_start;
        sresp.t_end = summary.t_end;
        sresp.error = summary.code;
        sresp.error_detail = summary.error;
        sresp.ego_commits_in_step = summary.ego_commits_in_step;
        sresp.total_ego_commits = summary.total_ego_commits;
        sresp.lidar_scan_completed = summary.lidar_scan_completed;
        sresp.ego_x = summary.ego_state_at_step_end.pose.translation.x;
        sresp.ego_y = summary.ego_state_at_step_end.pose.translation.y;
        sresp.ego_z = summary.ego_state_at_step_end.pose.translation.z;
        sresp.ego_vx = summary.ego_state_at_step_end.velocity.x;
        sresp.ego_vy = summary.ego_state_at_step_end.velocity.y;
        sresp.ego_vz = summary.ego_state_at_step_end.velocity.z;
        sresp.step_wall_ms = step_wall_ms;
        sresp.physics_ms = physics_ms;
        sresp.render_gpu_ms = render_gpu_ms;
        sresp.sensor_cpu_ms = sensor_cpu_ms;

        {
            std::lock_guard<std::mutex> slk(shared_->state_mu);
            if (summary.code == SimErrorCode::kOk) {
                ++shared_->step_counter;
            }
            shared_->SyncCachedStateLocked();
        }

        *sresp_out = std::move(sresp);
        *summary_out = std::move(summary);
        *step_start_ns_out = t_start_ns;
        *step_done_ns_out = t_done_ns;
    };

    auto dispatch_observer_bundle = [&](const std::shared_ptr<const ObserverStepBundle>& bundle)
        -> bool {
        if (!bundle) return true;
        std::unordered_set<uint32_t> sub_ids;
        RunBatchId cur_run = 0;
        {
            std::lock_guard<std::mutex> lk(shared_->state_mu);
            sub_ids = sess->subscribed_stream_ids;
            cur_run = shared_->cached_run_batch;
        }
        // Drop any stale observer bundle from a previous run batch (e.g. raced with Reset/Reload).
        if (cur_run != 0 && bundle->step_resp.run_id != cur_run) {
            return true;
        }

        uint32_t sent_count = 0;
        for (const auto& rec : bundle->summary.samples) {
            if (stop_requested_.load(std::memory_order_acquire)) {
                return false;
            }
            if (!sub_ids.empty() && sub_ids.count(rec.header.stream_id) == 0) {
                continue;
            }
            if (send_standard_sample(rec, bundle->step_resp.run_id, bundle->request_id) !=
                SimErrorCode::kOk) {
                return false;
            }
            ++sent_count;
        }
        if (send_step_manifest(bundle->summary, bundle->step_resp.run_id, bundle->request_id,
                               sub_ids, sent_count) != SimErrorCode::kOk) {
            return false;
        }
        ipc::StepRespMsg obs_resp = bundle->step_resp;
        obs_resp.delivered_samples = sent_count;
        register_pending_barrier(obs_resp.run_id, bundle->request_id, obs_resp.step_index,
                                 sent_count);
        return transport->SendFrame(ipc::MakeFrame(WireMessageType::kStepResponse,
                                                   ipc::EncodeStepResp(obs_resp),
                                                   bundle->request_id, obs_resp.run_id,
                                                   obs_resp.t_end)) == SimErrorCode::kOk;
    };

    // Dedicated condition_variable-driven observer sender thread (eliminates 5 ms poll jitter).
    std::atomic<bool> obs_pump_failed{false};
    std::thread obs_pump_thread;
    auto ensure_observer_pump_started = [&]() {
        if (obs_pump_thread.joinable() || sess->IsAdvancing()) return;
        obs_pump_thread = std::thread([&]() {
            while (!stop_requested_.load(std::memory_order_acquire) && transport->IsOpen()) {
                std::shared_ptr<const ObserverStepBundle> bundle;
                {
                    std::unique_lock<std::mutex> olk(sess->obs_mu);
                    sess->obs_cv.wait(olk, [&]() {
                        return !sess->obs_queue.empty() || sess->obs_stop ||
                               stop_requested_.load(std::memory_order_acquire);
                    });
                    if (sess->obs_stop || stop_requested_.load(std::memory_order_acquire)) {
                        break;
                    }
                    bundle = std::move(sess->obs_queue.front());
                    sess->obs_queue.pop_front();
                }
                if (!dispatch_observer_bundle(bundle)) {
                    obs_pump_failed.store(true, std::memory_order_release);
                    break;
                }
            }
        });
    };

    const int idle_poll_ms =
        std::min<int>(50, config_.accept_poll_ms > 0 ? config_.accept_poll_ms : 50);

    bool session_done = false;
    while (!session_done && !stop_requested_.load(std::memory_order_acquire) &&
           !obs_pump_failed.load(std::memory_order_acquire) && transport->IsOpen()) {
        maybe_reclaim_expired_leases();

        // Poll socket readiness in short slices without reading partial wire bytes so the
        // TCP/UDS frame stream can never desynchronize and RequestStop() exits promptly.
        const PollReadState prs = PollSocketReadable(transport->Fd(), idle_poll_ms);
        if (prs == PollReadState::kTimeout) {
            continue;
        }
        if (prs == PollReadState::kClosedOrError) {
            break;
        }

        WireFrame req{};
        SimErrorCode rrc = transport->RecvFrame(&req, config_.client_recv_timeout_ms);
        if (rrc != SimErrorCode::kOk) {
            // Any mid-frame timeout or I/O failure leaves stream boundaries indeterminate: abort cleanly.
            break;
        }

        const uint64_t req_id = req.header.request_id;
        RunBatchId active_run = 1;
        {
            std::lock_guard<std::mutex> lk(shared_->state_mu);
            active_run = shared_->cached_run_batch;
        }

        switch (req.header.msg_type) {
            case WireMessageType::kConnect: {
                ipc::ConnectReq creq{};
                ipc::ConnectAck cack{};
                cack.protocol_version = kWireProtocolVersion;
                cack.client_id = session_id;

                if (!ipc::DecodeConnectReq(req.payload, &creq)) {
                    std::lock_guard<std::mutex> lk(shared_->state_mu);
                    cack.run_id = shared_->cached_run_batch;
                    cack.lifecycle_state = shared_->cached_lifecycle_state;
                    cack.status = SimErrorCode::kInvalidArgument;
                    cack.error_message = "Malformed Connect request";
                } else if (creq.protocol_version != kWireProtocolVersion) {
                    std::lock_guard<std::mutex> lk(shared_->state_mu);
                    cack.run_id = shared_->cached_run_batch;
                    cack.lifecycle_state = shared_->cached_lifecycle_state;
                    cack.status = SimErrorCode::kUnsupportedSchemaVersion;
                    cack.error_message = "Unsupported protocol version";
                } else {
                    // Detect optional trailing SHM checksum opt-in byte or legacy gs_sim_client CLI.
                    bool req_shm_crc = (creq.client_name == "gs_sim_client");
                    const size_t base_len = ipc::EncodeConnectReq(creq).size();
                    if (req.payload.size() > base_len && req.payload[base_len] != 0u) {
                        req_shm_crc = true;
                    }

                    uint32_t req_shm_bytes = config_.shm_slot_payload_bytes;
                    uint64_t srv_inst_id = 0;
                    bool connect_ok = true;
                    {
                        std::lock_guard<std::mutex> lk(shared_->state_mu);
                        cack.run_id = shared_->cached_run_batch;
                        cack.lifecycle_state = shared_->cached_lifecycle_state;
                        srv_inst_id = shared_->server_instance_id;

                        if (sess->connected) {
                            connect_ok = false;
                            cack.status = SimErrorCode::kInvalidState;
                            cack.error_message = "Session is already connected";
                        } else if (HasRole(creq.requested_roles, ClientRole::kAdvancingClient)) {
                            if (shared_->advancing_client_id != 0 &&
                                shared_->advancing_client_id != session_id) {
                                connect_ok = false;
                                cack.status = SimErrorCode::kRoleConflict;
                                cack.error_message =
                                    "Another kAdvancingClient session is already active";
                            } else {
                                shared_->advancing_client_id = session_id;
                            }
                        }

                        if (connect_ok) {
                            sess->connected = true;
                            sess->client_name = creq.client_name.empty()
                                                    ? ("client_" + std::to_string(session_id))
                                                    : creq.client_name;
                            sess->roles_mask = creq.requested_roles;
                            sess->hil_mode = creq.hil_mode;
                            sess->request_shm_checksum = req_shm_crc;
                            req_shm_bytes = ComputeRequiredShmSlotBytes(
                                shared_->cached_config_loaded,
                                shared_->cached_max_camera_frame_bytes,
                                config_.shm_slot_payload_bytes, safe_wire_cap);
                        }
                    }

                    if (connect_ok) {
                        const bool is_uds =
                            (config_.transport == IpcTransportKind::kUnixDomainSocket);
                        if (creq.prefer_shm && is_uds && config_.enable_shm_for_uds) {
                            std::string shm_name = "/gs_sim_" + std::to_string(::getpid()) + "_" +
                                                   std::to_string(srv_inst_id) + "_" +
                                                   std::to_string(session_id);
                            uint32_t desired_slots = std::max<uint32_t>(4u, config_.shm_slot_count);
                            if (config_.max_shm_bytes_per_client > 0 && req_shm_bytes > 0) {
                                const uint64_t budget_slots =
                                    config_.max_shm_bytes_per_client / req_shm_bytes;
                                desired_slots = static_cast<uint32_t>(std::max<uint64_t>(
                                    4u, std::min<uint64_t>(desired_slots, budget_slots)));
                            }
                            uint32_t candidate_slots[4] = {
                                desired_slots,
                                std::min<uint32_t>(desired_slots, 16u),
                                std::min<uint32_t>(desired_slots, 8u),
                                4u};
                            SimErrorCode shm_rc = SimErrorCode::kInvalidState;
                            uint32_t actual_slots = 0;
                            uint32_t prev_tried = 0;
                            for (uint32_t sc : candidate_slots) {
                                if (sc == prev_tried) continue;
                                prev_tried = sc;
                                shm_rc = sess->shm.Create(shm_name, sc, req_shm_bytes);
                                if (shm_rc == SimErrorCode::kOk) {
                                    actual_slots = sc;
                                    break;
                                }
                            }
                            if (shm_rc == SimErrorCode::kOk) {
                                sess->shm_active = true;
                                sess->shm_name = shm_name;
                                cack.supports_shm = true;
                                cack.shm_name = shm_name;
                                cack.shm_slot_count = actual_slots;
                                cack.shm_slot_payload_bytes = req_shm_bytes;
                            }
                        }
                        cack.status = SimErrorCode::kOk;
                    }
                }

                transport->SendFrame(ipc::MakeFrame(WireMessageType::kConnectAck,
                                                    ipc::EncodeConnectAck(cack),
                                                    req_id, cack.run_id));
                if (cack.status == SimErrorCode::kRoleConflict) {
                    session_done = true;
                }
                break;
            }

            case WireMessageType::kAcquireRole: {
                ipc::AcquireRoleReq areq{};
                ipc::AcquireRoleAck aack{};
                if (!ipc::DecodeAcquireRoleReq(req.payload, &areq)) {
                    std::lock_guard<std::mutex> slk(shared_->state_mu);
                    aack.run_id = shared_->cached_run_batch;
                    aack.status = SimErrorCode::kInvalidArgument;
                    aack.error_message = "Malformed AcquireRole request";
                } else {
                    const bool needs_app_ctrl =
                        HasRole(areq.requested_roles, ClientRole::kControlClient);
                    std::unique_lock<std::mutex> elk(shared_->step_exec_mu, std::defer_lock);
                    if (needs_app_ctrl) {
                        elk.lock();
                    }
                    std::lock_guard<std::mutex> slk(shared_->state_mu);
                    active_run = needs_app_ctrl
                                     ? (shared_->app ? shared_->app->RunBatch() : 1)
                                     : shared_->cached_run_batch;
                    aack.run_id = active_run;
                    if (!sess->connected) {
                        aack.status = SimErrorCode::kInvalidState;
                        aack.error_message = "Must complete Connect before AcquireRole";
                    } else if (req.header.run_id != 0 && req.header.run_id != active_run) {
                        aack.status = SimErrorCode::kInvalidState;
                        aack.error_message = "Stale run_id in AcquireRole";
                    } else if (HasRole(areq.requested_roles, ClientRole::kAdvancingClient) &&
                               shared_->advancing_client_id != 0 &&
                               shared_->advancing_client_id != session_id) {
                        aack.status = SimErrorCode::kRoleConflict;
                        aack.error_message =
                            "Another kAdvancingClient session already holds advancing role";
                    } else {
                        if (HasRole(areq.requested_roles, ClientRole::kAdvancingClient)) {
                            shared_->advancing_client_id = session_id;
                        }
                        sess->roles_mask |= areq.requested_roles;
                        aack.granted_roles = sess->roles_mask;
                        aack.status = SimErrorCode::kOk;
                        if (shared_->cached_config_loaded) {
                            aack.ego_entity = shared_->cached_ego_entity;
                            if (needs_app_ctrl && shared_->app) {
                                aack.ego_entity = shared_->app->EgoEntity();
                                std::string src = areq.source_name.empty() ? sess->client_name
                                                                           : areq.source_name;
                                uint32_t mask = areq.control_domain_mask != 0
                                                    ? areq.control_domain_mask
                                                    : kAllControlDomainsMask;
                                aack.authority_generation =
                                    shared_->app->GrantEgoControlAuthority(src, mask);
                            }
                        }
                    }
                }
                transport->SendFrame(ipc::MakeFrame(WireMessageType::kAcquireRoleAck,
                                                    ipc::EncodeAcquireRoleAck(aack),
                                                    req_id, aack.run_id));
                break;
            }

            case WireMessageType::kSubscribe: {
                ipc::SubscribeReq sreq{};
                ipc::SubscribeAckMsg sack{};
                bool should_start_obs_pump = false;
                {
                    std::lock_guard<std::mutex> elk(shared_->step_exec_mu);
                    std::lock_guard<std::mutex> slk(shared_->state_mu);
                    active_run = shared_->app ? shared_->app->RunBatch() : 1;
                    sack.run_id = active_run;

                    if (!sess->connected) {
                        sack.status = SimErrorCode::kInvalidState;
                        sack.error_message = "Must complete Connect before Subscribe";
                    } else if (!ipc::DecodeSubscribeReq(req.payload, &sreq)) {
                        sack.status = SimErrorCode::kInvalidArgument;
                        sack.error_message = "Malformed Subscribe request";
                    } else if (!shared_->config_loaded || !shared_->app) {
                        sack.status = SimErrorCode::kInvalidState;
                        sack.error_message = "Config/Scene must be loaded before Subscribe";
                    } else if (req.header.run_id != 0 && req.header.run_id != active_run) {
                        sack.status = SimErrorCode::kInvalidState;
                        sack.error_message = "Stale run_id in Subscribe";
                    } else {
                        if (sreq.hil_mode) {
                            sess->hil_mode = true;
                        }
                        bool want_all = false;
                        bool want_cameras = false;
                        std::unordered_set<std::string> explicit_ids;
                        for (const auto& id : sreq.sensor_ids) {
                            if (id == "*") want_all = true;
                            else if (id == "cameras") want_cameras = true;
                            else explicit_ids.insert(id);
                        }
                        if (sreq.sensor_ids.empty()) {
                            want_all = !sess->hil_mode;
                            want_cameras = sess->hil_mode;
                        }

                        std::unordered_map<std::string, const SensorConfig*> cfg_map;
                        for (const auto& sc : shared_->app->Config().sensors.sensors) {
                            cfg_map[sc.id] = &sc;
                        }

                        sess->subscribed_stream_ids.clear();
                        sess->sub_id_to_stream.clear();
                        sess->subscribe_all = want_all;
                        sess->include_ground_truth = sreq.include_ground_truth;
                        sess->subscribed = true;

                        const auto all_streams = shared_->app->Streams().ListStreams();
                        for (const auto& sd : all_streams) {
                            if (sd.privileged_ground_truth && !sreq.include_ground_truth) {
                                continue;
                            }
                            const bool is_cam = (sd.output_kind == StreamOutputKind::kColor);
                            const bool match =
                                want_all || (want_cameras && is_cam) ||
                                (explicit_ids.count(sd.sensor_id) > 0) ||
                                (explicit_ids.count(sd.stream_name) > 0);
                            if (!match) continue;

                            uint64_t sub_id = sess->next_subscription_id++;
                            sess->subscribed_stream_ids.insert(sd.stream_id);
                            sess->sub_id_to_stream[sub_id] = sd.stream_id;

                            ipc::SubscribedStreamInfo info{};
                            info.subscription_id = sub_id;
                            info.stream_id = sd.stream_id;
                            info.generation = 1;
                            info.sensor_id = sd.sensor_id;
                            info.stream_name = sd.stream_name;
                            info.sensor_kind = MapStreamOutputKind(sd.output_kind);
                            auto cit = cfg_map.find(sd.sensor_id);
                            if (cit != cfg_map.end()) {
                                const SensorConfig* sc = cit->second;
                                info.rate_num = sc->frequency_num > 0
                                                    ? sc->frequency_num
                                                    : static_cast<int64_t>(sc->frequency_hz);
                                info.rate_den = sc->frequency_den > 0 ? sc->frequency_den : 1;
                                info.width = sc->width > 0 ? static_cast<uint32_t>(sc->width) : 0u;
                                info.height =
                                    sc->height > 0 ? static_cast<uint32_t>(sc->height) : 0u;
                                info.pixel_format = sc->pixel_format;
                            }
                            sack.streams.push_back(std::move(info));
                        }

                        if (shared_->hil_catalog.IsFrozen()) {
                            sack.has_hil_catalog = true;
                            sack.hil_sync_group_id = shared_->hil_catalog.sync_group_id;
                            sack.hil_config_version = shared_->hil_catalog.config_version;
                            sack.hil_calibration_version =
                                shared_->hil_catalog.calibration_version;
                            sack.hil_strict_mode = shared_->hil_catalog.strict_mode;
                            sack.hil_ptp_hardware_locked = shared_->hil_ptp_hardware_locked;
                            sack.hil_ptp_simulated_local = shared_->hil_ptp_simulated_local;
                            sack.hil_budget = shared_->hil_catalog.budget;
                            sack.hil_streams = shared_->hil_catalog.Streams();
                        }
                        sack.status = SimErrorCode::kOk;
                        should_start_obs_pump = !sess->IsAdvancing();
                    }
                }

                transport->SendFrame(ipc::MakeFrame(WireMessageType::kSubscribeAck,
                                                    ipc::EncodeSubscribeAck(sack),
                                                    req_id, sack.run_id));
                if (should_start_obs_pump) {
                    ensure_observer_pump_started();
                }
                break;
            }

            case WireMessageType::kUnsubscribe: {
                ByteReader r(req.payload);
                uint64_t sub_id = 0;
                ipc::SubscribeAckMsg sack{};
                {
                    std::lock_guard<std::mutex> slk(shared_->state_mu);
                    sack.run_id = shared_->cached_run_batch;
                    if (!sess->connected) {
                        sack.status = SimErrorCode::kInvalidState;
                        sack.error_message = "Must complete Connect before Unsubscribe";
                    } else {
                        if (r.ReadU64(&sub_id)) {
                            auto it = sess->sub_id_to_stream.find(sub_id);
                            if (it != sess->sub_id_to_stream.end()) {
                                sess->subscribed_stream_ids.erase(it->second);
                                sess->sub_id_to_stream.erase(it);
                            }
                        }
                        sack.status = SimErrorCode::kOk;
                    }
                }
                transport->SendFrame(ipc::MakeFrame(WireMessageType::kSubscribeAck,
                                                    ipc::EncodeSubscribeAck(sack),
                                                    req_id, sack.run_id));
                break;
            }

            case WireMessageType::kStepRequest: {
                ipc::StepReqMsg sreq{};
                ipc::StepRespMsg sresp{};
                sresp.request_id = req_id;
                AppStepSummary summary{};
                int64_t step_start_ns = 0;
                int64_t step_done_ns = 0;
                std::unordered_set<uint32_t> sub_ids;
                bool step_executed = false;

                {
                    // Serialize engine execution under step_exec_mu ONLY; keep state_mu unlocked
                    // across SimEngineApp::Step() so heartbeats & status queries never block!
                    std::lock_guard<std::mutex> elk(shared_->step_exec_mu);
                    bool can_step = false;
                    {
                        std::lock_guard<std::mutex> slk(shared_->state_mu);
                        active_run = shared_->app ? shared_->app->RunBatch() : 1;
                        sresp.run_id = active_run;
                        sub_ids = sess->subscribed_stream_ids;

                        if (!sess->connected) {
                            sresp.error = SimErrorCode::kInvalidState;
                            sresp.error_detail = "Must complete Connect before StepRequest";
                        } else if (!ipc::DecodeStepReq(req.payload, &sreq)) {
                            sresp.error = SimErrorCode::kInvalidArgument;
                            sresp.error_detail = "Malformed StepRequest";
                        } else if (!sess->IsAdvancing()) {
                            sresp.error = SimErrorCode::kRoleConflict;
                            sresp.error_detail = "Observer client cannot advance simulation";
                        } else if (!shared_->config_loaded || !shared_->app) {
                            sresp.error = SimErrorCode::kInvalidState;
                            sresp.error_detail = "Config/Scene not loaded";
                        } else if (req.header.run_id != 0 && req.header.run_id != active_run) {
                            sresp.error = SimErrorCode::kInvalidState;
                            sresp.error_detail = "Stale run_id rejected on StepRequest";
                        } else {
                            can_step = true;
                        }
                    }

                    if (can_step) {
                        if (shared_->app->State() == LifecycleState::kReady) {
                            SimErrorCode start_rc = shared_->app->Start();
                            if (start_rc != SimErrorCode::kOk) {
                                sresp.error = start_rc;
                                sresp.error_detail = shared_->app->LastError();
                            }
                        }

                        if (sresp.error == SimErrorCode::kOk) {
                            execute_step_exec_locked(req_id, &sresp, &summary, &step_start_ns,
                                                     &step_done_ns);
                            step_executed = (summary.code == SimErrorCode::kOk);
                            if (step_executed) {
                                std::lock_guard<std::mutex> slk(shared_->state_mu);
                                if (shared_->HasSubscribedObserversStateLocked(session_id)) {
                                    auto bundle = std::make_shared<ObserverStepBundle>();
                                    bundle->request_id = req_id;
                                    bundle->step_resp = sresp;
                                    bundle->summary = summary;
                                    shared_->BroadcastStepToObserversStateLocked(session_id,
                                                                                 bundle);
                                }
                            }
                        }
                    }
                }

                if (step_executed) {
                    uint32_t sent_sample_count = 0;
                    if (sess->hil_mode) {
                        uint64_t gsent = 0;
                        SimErrorCode hrc = emit_hil_groups_for_step(
                            summary, sresp.run_id, req_id, step_start_ns, step_done_ns, sub_ids,
                            &gsent);
                        if (hrc != SimErrorCode::kOk) {
                            session_done = true;
                            break;
                        }
                        for (const auto& rec : summary.samples) {
                            if (sub_ids.empty() || sub_ids.count(rec.header.stream_id) > 0) {
                                ++sent_sample_count;
                            }
                        }
                    } else {
                        for (const auto& rec : summary.samples) {
                            if (!sub_ids.empty() && sub_ids.count(rec.header.stream_id) == 0) {
                                continue;
                            }
                            SimErrorCode src = send_standard_sample(rec, sresp.run_id, req_id);
                            if (src == SimErrorCode::kBufferPoolExhausted) {
                                // Explicit backpressure error surfaced to caller instead of silent drop.
                                sresp.error = SimErrorCode::kBufferPoolExhausted;
                                sresp.error_detail =
                                    "SHM ring buffer pool exhausted (backpressure)";
                                break;
                            }
                            if (src != SimErrorCode::kOk) {
                                session_done = true;
                                break;
                            }
                            ++sent_sample_count;
                        }
                        if (session_done) break;
                    }

                    sresp.delivered_samples = sent_sample_count;
                    if (send_step_manifest(summary, sresp.run_id, req_id, sub_ids,
                                           sent_sample_count) != SimErrorCode::kOk) {
                        session_done = true;
                        break;
                    }
                    // HIL clients confirm via DeliveryAck rather than BarrierAck; avoid leaking
                    // unbounded pending_barriers entries in HIL mode.
                    if (!sess->hil_mode) {
                        register_pending_barrier(sresp.run_id, req_id, summary.step_index,
                                                 sent_sample_count);
                    }
                }

                transport->SendFrame(ipc::MakeFrame(WireMessageType::kStepResponse,
                                                    ipc::EncodeStepResp(sresp),
                                                    req_id, sresp.run_id, sresp.t_end));
                break;
            }

            case WireMessageType::kBarrierAck: {
                ipc::BarrierAckMsg back{};
                if (sess->connected && ipc::DecodeBarrierAck(req.payload, &back)) {
                    std::lock_guard<std::mutex> slk(shared_->state_mu);
                    const RunBatchId cur_run = shared_->cached_run_batch;
                    if (back.run_id != 0 && back.run_id != cur_run) {
                        if (shared_->app) {
                            shared_->app->Metrics().IncrementCounter("ipc.barrier_acks_stale");
                        }
                    } else {
                        auto bit =
                            shared_->pending_barriers.find(BarrierKey{session_id, back.step_index});
                        if (bit != shared_->pending_barriers.end()) {
                            const bool mismatch =
                                (back.received_samples != bit->second.expected_samples) ||
                                (back.status != SimErrorCode::kOk);
                            shared_->pending_barriers.erase(bit);
                            if (mismatch && shared_->app) {
                                shared_->app->Metrics().IncrementCounter(
                                    "ipc.barrier_ack_mismatches");
                            }
                        }
                        total_barrier_acks_.fetch_add(1, std::memory_order_acq_rel);
                        if (shared_->app) {
                            shared_->app->Metrics().IncrementCounter("ipc.barrier_acks");
                            shared_->app->Metrics().SetGauge(
                                "ipc.pending_barriers",
                                static_cast<double>(shared_->pending_barriers.size()));
                        }
                    }
                }
                break;
            }

            case WireMessageType::kReleaseLease: {
                BufferLease lease{};
                if (sess->connected && ipc::DecodeReleaseLease(req.payload, &lease) &&
                    lease.lease_id != 0) {
                    std::lock_guard<std::mutex> slk(shared_->state_mu);
                    auto lit = shared_->active_leases.find(lease.lease_id);
                    if (lit != shared_->active_leases.end() &&
                        lit->second.client_id == session_id &&
                        (lease.run_batch == 0 || lit->second.run_batch == lease.run_batch)) {
                        shared_->active_leases.erase(lit);
                        auto cit = shared_->active_leases_by_client.find(session_id);
                        if (cit != shared_->active_leases_by_client.end()) {
                            cit->second.erase(lease.lease_id);
                            if (cit->second.empty()) {
                                shared_->active_leases_by_client.erase(cit);
                            }
                        }
                        total_lease_releases_.fetch_add(1, std::memory_order_acq_rel);
                        if (shared_->app) {
                            shared_->app->Metrics().IncrementCounter("ipc.lease_releases");
                            shared_->app->Metrics().SetGauge(
                                "ipc.active_leases",
                                static_cast<double>(shared_->active_leases.size()));
                        }
                    } else if (shared_->app) {
                        shared_->app->Metrics().IncrementCounter("ipc.lease_release_rejected");
                    }
                }
                break;
            }

            case WireMessageType::kVehicleCommand: {
                VehicleCommand cmd{};
                ipc::CommandAckMsg cack{};
                RationalTime now_t(0, 1);

                {
                    std::lock_guard<std::mutex> elk(shared_->step_exec_mu);
                    bool can_submit = false;
                    {
                        std::lock_guard<std::mutex> slk(shared_->state_mu);
                        active_run = shared_->app ? shared_->app->RunBatch() : 1;
                        now_t = shared_->app ? shared_->app->Now() : RationalTime(0, 1);
                        cack.run_id = active_run;

                        if (!sess->connected) {
                            cack.status = SimErrorCode::kInvalidState;
                            cack.command_status = CommandStatus::kRejected;
                            cack.detail = "Must complete Connect before VehicleCommand";
                        } else if (!ipc::DecodeVehicleCommand(req.payload, &cmd)) {
                            cack.status = SimErrorCode::kInvalidArgument;
                            cack.command_status = CommandStatus::kRejected;
                            cack.detail = "Malformed VehicleCommand";
                        } else if (!HasRole(sess->roles_mask, ClientRole::kControlClient) &&
                                   !sess->IsAdvancing()) {
                            cack.status = SimErrorCode::kRoleConflict;
                            cack.command_status = CommandStatus::kRejected;
                            cack.detail = "Observer client cannot submit VehicleCommand";
                        } else if (!shared_->config_loaded || !shared_->app) {
                            cack.status = SimErrorCode::kInvalidState;
                            cack.command_status = CommandStatus::kRejected;
                            cack.detail = "Config/Scene not loaded";
                        } else if ((req.header.run_id != 0 && req.header.run_id != active_run) ||
                                   (cmd.run_batch != 0 && cmd.run_batch != active_run)) {
                            cack.status = SimErrorCode::kInvalidState;
                            cack.command_status = CommandStatus::kRejected;
                            cack.reject_reason =
                                static_cast<uint8_t>(CommandRejectReason::kRunBatchMismatch);
                            cack.detail = "Stale run_id / run_batch rejected after Reset";
                        } else {
                            can_submit = true;
                        }
                    }

                    if (can_submit) {
                        if (cmd.run_batch == 0) cmd.run_batch = active_run;
                        if (!cmd.vehicle_id.IsValid()) cmd.vehicle_id = shared_->app->EgoEntity();
                        CommandSubmitResult sr = shared_->app->SubmitEgoControl(cmd);
                        cack.command_status = sr.status;
                        cack.reject_reason = static_cast<uint8_t>(sr.reject_reason);
                        cack.audit_id = sr.audit_id;
                        cack.detail = sr.reject_detail;
                        if (sr.status == CommandStatus::kRejected) {
                            cack.status =
                                (sr.reject_reason == CommandRejectReason::kRunBatchMismatch)
                                    ? SimErrorCode::kInvalidState
                                    : SimErrorCode::kInvalidArgument;
                        } else {
                            cack.status = SimErrorCode::kOk;
                            // Wire closed-loop HIL control deadline monitoring when command accepted.
                            std::lock_guard<std::mutex> slk(shared_->state_mu);
                            if (shared_->hil_monitor) {
                                const uint64_t target_gid = cmd.associated_observation != 0
                                                                ? cmd.associated_observation
                                                                : shared_->last_hil_group_id;
                                if (target_gid != 0) {
                                    shared_->hil_monitor->RecordControlEffective(
                                        target_gid, MonotonicNowNs());
                                    if (shared_->app) {
                                        shared_->app->Metrics().IncrementCounter(
                                            "ipc.hil.control_effective_recorded");
                                    }
                                }
                            }
                        }
                    }
                }

                transport->SendFrame(ipc::MakeFrame(WireMessageType::kCommandAck,
                                                    ipc::EncodeCommandAck(cack),
                                                    req_id, cack.run_id, now_t));
                break;
            }

            case WireMessageType::kDeliveryAck: {
                DeliveryAck dack{};
                ipc::DeliveryAckConfirmMsg conf{};

                {
                    std::lock_guard<std::mutex> slk(shared_->state_mu);
                    active_run = shared_->cached_run_batch;
                    conf.run_id = active_run;

                    if (!sess->connected) {
                        conf.status = SimErrorCode::kInvalidState;
                        conf.reason = "Must complete Connect before DeliveryAck";
                    } else if (!ipc::DecodeDeliveryAck(req.payload, &dack)) {
                        conf.status = SimErrorCode::kInvalidArgument;
                        conf.reason = "Malformed DeliveryAck";
                    } else if (dack.run_batch != active_run) {
                        conf.status = SimErrorCode::kInvalidState;
                        conf.frame_group_id = dack.key.frame_group_id;
                        conf.reason = "Stale run_batch in DeliveryAck";
                    } else {
                        conf.frame_group_id = dack.key.frame_group_id;
                        const int64_t recv_ns = MonotonicNowNs();
                        if (shared_->hil_monitor) {
                            shared_->hil_monitor->RecordDeliveryAck(dack, recv_ns);
                            auto verdict =
                                shared_->hil_monitor->GetVerdict(dack.key.frame_group_id);
                            if (verdict.has_value()) {
                                conf.status = verdict->status;
                                conf.delivery_ok = verdict->delivery_ok;
                                conf.ack_ok = verdict->ack_ok;
                                conf.delivery_latency_ns = verdict->delivery_latency_ns;
                                conf.ack_latency_ns = verdict->ack_latency_ns;
                                conf.compute_latency_ns = verdict->compute_latency_ns;
                                conf.reason = verdict->reason;
                            } else {
                                conf.status = SimErrorCode::kNotFound;
                                conf.reason = "Unknown frame_group_id";
                            }
                        } else {
                            conf.status = dack.status;
                            conf.delivery_ok = (dack.status == SimErrorCode::kOk);
                            conf.ack_ok = true;
                            conf.reason = dack.reason;
                        }
                        total_delivery_acks_.fetch_add(1, std::memory_order_acq_rel);
                        if (shared_->app) {
                            shared_->app->Metrics().IncrementCounter("ipc.hil.delivery_acks");
                        }
                    }
                }

                transport->SendFrame(ipc::MakeControlFrame(ipc::ControlOp::kDeliveryAckConfirm,
                                                           ipc::EncodeDeliveryAckConfirm(conf),
                                                           req_id, conf.run_id));
                break;
            }

            case WireMessageType::kPacingUpdate: {
                WirePacingUpdateMsg pmsg{};
                WirePacingUpdateMsg reply{};
                {
                    std::lock_guard<std::mutex> slk(shared_->state_mu);
                    active_run = shared_->cached_run_batch;
                    reply.run_batch = active_run;
                    reply.pacing_version = shared_->hil_pacing_version;
                    reply.first_affected_unreleased_group_id = shared_->next_hil_group_id + 1;
                    reply.cumulative_offset_ns = shared_->hil_cumulative_offset_ns;

                    if (sess->connected && DecodePacingUpdateMsg(req.payload, &pmsg)) {
                        PacingUpdate upd{};
                        upd.run_batch = pmsg.run_batch != 0 ? pmsg.run_batch : active_run;
                        upd.pacing_version = pmsg.pacing_version;
                        upd.first_affected_unreleased_group_id =
                            pmsg.first_affected_unreleased_group_id != 0
                                ? pmsg.first_affected_unreleased_group_id
                                : (shared_->next_hil_group_id + 1);
                        upd.cumulative_offset_ns = pmsg.cumulative_offset_ns;

                        SimErrorCode prc = SimErrorCode::kOk;
                        bool dup = false;
                        if (shared_->hil_monitor) {
                            PacingApplyResult pres = shared_->hil_monitor->ApplyPacingUpdate(upd);
                            prc = pres.status;
                            dup = pres.duplicate_ignored;
                        } else if (upd.run_batch != active_run ||
                                   upd.pacing_version < shared_->hil_pacing_version) {
                            prc = SimErrorCode::kInvalidState;
                        }
                        if (prc == SimErrorCode::kOk && !dup) {
                            shared_->hil_pacing_version = upd.pacing_version;
                            shared_->hil_cumulative_offset_ns = upd.cumulative_offset_ns;
                            reply.pacing_version = shared_->hil_pacing_version;
                            reply.first_affected_unreleased_group_id =
                                upd.first_affected_unreleased_group_id;
                            reply.cumulative_offset_ns = shared_->hil_cumulative_offset_ns;
                            if (shared_->app) {
                                shared_->app->Metrics().IncrementCounter("ipc.hil.pacing_updates");
                                shared_->app->Metrics().SetGauge(
                                    "ipc.hil.pacing_version",
                                    static_cast<double>(shared_->hil_pacing_version));
                            }
                        }
                    }
                }
                transport->SendFrame(ipc::MakeFrame(WireMessageType::kPacingUpdate,
                                                    EncodePacingUpdateMsg(reply),
                                                    req_id, reply.run_batch));
                break;
            }

            case WireMessageType::kCheckpointRequest: {
                WireCheckpointReq creq{};
                WireCheckpointResp cresp{};
                {
                    std::lock_guard<std::mutex> elk(shared_->step_exec_mu);
                    bool can_cp = false;
                    {
                        std::lock_guard<std::mutex> slk(shared_->state_mu);
                        cresp.run_id = shared_->cached_run_batch;
                        if (!sess->connected) {
                            cresp.status = SimErrorCode::kInvalidState;
                            cresp.error_message = "Must complete Connect before Checkpoint";
                        } else if (!DecodeCheckpointReq(req.payload, &creq)) {
                            cresp.status = SimErrorCode::kInvalidArgument;
                            cresp.error_message = "Malformed Checkpoint request";
                        } else if (!shared_->config_loaded || !shared_->app) {
                            cresp.status = SimErrorCode::kInvalidState;
                            cresp.error_message = "Config/Scene not loaded";
                        } else {
                            can_cp = true;
                        }
                    }
                    if (can_cp) {
                        CheckpointData cp{};
                        SimErrorCode rc = shared_->app->Checkpoint(&cp);
                        cresp.status = rc;
                        cresp.run_id = shared_->app->RunBatch();
                        cresp.step_index = cp.step_index;
                        cresp.logical_time = cp.logical_time;
                        cresp.is_binary = creq.binary_format;
                        if (rc == SimErrorCode::kOk) {
                            if (creq.binary_format) {
                                cresp.checkpoint_bytes = cp.ToBinary();
                            } else {
                                const std::string j = cp.ToJson();
                                cresp.checkpoint_bytes.assign(j.begin(), j.end());
                            }
                        } else {
                            cresp.error_message = shared_->app->LastError();
                        }
                    }
                }
                transport->SendFrame(ipc::MakeFrame(WireMessageType::kCheckpointResponse,
                                                    EncodeCheckpointResp(cresp),
                                                    req_id, cresp.run_id, cresp.logical_time));
                break;
            }

            case WireMessageType::kRestoreCheckpointRequest: {
                WireRestoreCheckpointReq rreq{};
                WireRestoreCheckpointResp rresp{};
                {
                    std::lock_guard<std::mutex> elk(shared_->step_exec_mu);
                    bool can_restore = false;
                    {
                        std::lock_guard<std::mutex> slk(shared_->state_mu);
                        rresp.run_id = shared_->cached_run_batch;
                        rresp.lifecycle_state = shared_->cached_lifecycle_state;
                        if (!sess->connected) {
                            rresp.status = SimErrorCode::kInvalidState;
                            rresp.error_message = "Must complete Connect before RestoreCheckpoint";
                        } else if (!sess->IsAdvancing()) {
                            rresp.status = SimErrorCode::kRoleConflict;
                            rresp.error_message = "Observer client cannot restore checkpoint";
                        } else if (!DecodeRestoreCheckpointReq(req.payload, &rreq)) {
                            rresp.status = SimErrorCode::kInvalidArgument;
                            rresp.error_message = "Malformed RestoreCheckpoint request";
                        } else if (!shared_->config_loaded || !shared_->app) {
                            rresp.status = SimErrorCode::kInvalidState;
                            rresp.error_message = "Config/Scene not loaded";
                        } else {
                            can_restore = true;
                        }
                    }
                    if (can_restore) {
                        std::string parse_err;
                        std::optional<CheckpointData> parsed;
                        if (rreq.is_binary) {
                            parsed = CheckpointData::FromBinary(rreq.checkpoint_bytes, &parse_err);
                        } else {
                            std::string json_str(rreq.checkpoint_bytes.begin(),
                                                 rreq.checkpoint_bytes.end());
                            parsed = CheckpointData::FromJson(json_str, &parse_err);
                        }
                        if (!parsed.has_value()) {
                            rresp.status = SimErrorCode::kInvalidArgument;
                            rresp.error_message = parse_err.empty()
                                                      ? "Invalid checkpoint payload"
                                                      : parse_err;
                        } else {
                            const RunBatchId old_run = shared_->app->RunBatch();
                            const bool was_running =
                                (shared_->app->State() == LifecycleState::kRunning);
                            SimErrorCode rc = SimErrorCode::kOk;
                            if (was_running) {
                                rc = shared_->app->Pause();
                            }
                            if (rc == SimErrorCode::kOk) {
                                rc = shared_->app->RestoreCheckpoint(*parsed);
                            }
                            if (rc == SimErrorCode::kOk && was_running &&
                                shared_->app->State() == LifecycleState::kPaused) {
                                rc = shared_->app->Resume();
                            }
                            rresp.status = rc;
                            if (rc == SimErrorCode::kOk) {
                                std::lock_guard<std::mutex> slk(shared_->state_mu);
                                const size_t reclaimed =
                                    shared_->ReclaimLeasesForOldRunStateLocked(old_run);
                                total_reclaimed_leases_.fetch_add(reclaimed,
                                                                  std::memory_order_acq_rel);
                                shared_->step_counter = parsed->step_index;
                                shared_->RebuildHilCatalogLocked(config_);
                                shared_->RefreshWildcardObserverSubscriptionsLocked();
                                shared_->SyncCachedStateLocked();
                                rresp.run_id = shared_->cached_run_batch;
                                rresp.step_index = shared_->step_counter;
                                rresp.logical_time = shared_->cached_now;
                                rresp.lifecycle_state = shared_->cached_lifecycle_state;
                            } else {
                                rresp.error_message = shared_->app->LastError();
                                rresp.run_id = shared_->app->RunBatch();
                                rresp.logical_time = shared_->app->Now();
                                rresp.lifecycle_state = shared_->app->State();
                            }
                        }
                    }
                }
                transport->SendFrame(ipc::MakeFrame(WireMessageType::kRestoreCheckpointResponse,
                                                    EncodeRestoreCheckpointResp(rresp),
                                                    req_id, rresp.run_id, rresp.logical_time));
                break;
            }

            case WireMessageType::kHeartbeat: {
                // Lightweight state_mu ONLY: guaranteed never to stall behind SimEngineApp::Step().
                RationalTime now_t(0, 1);
                {
                    std::lock_guard<std::mutex> slk(shared_->state_mu);
                    active_run = shared_->cached_run_batch;
                    now_t = shared_->cached_now;
                }
                transport->SendFrame(
                    ipc::MakeFrame(WireMessageType::kHeartbeat, {}, req_id, active_run, now_t));
                break;
            }

            case WireMessageType::kEventNotice: {
                ipc::ControlOp op = ipc::ControlOp::kInvalid;
                std::vector<uint8_t> body;
                if (!ipc::ParseControlFrame(req, &op, &body)) {
                    break;
                }

                auto build_lc_resp_locked = [&](SimErrorCode code,
                                                const std::string& err_msg = "") {
                    ipc::LifecycleResp resp{};
                    resp.status = code;
                    resp.run_id = shared_->app ? shared_->app->RunBatch() : 0;
                    resp.lifecycle_state =
                        shared_->app ? shared_->app->State() : LifecycleState::kCreated;
                    if (shared_->config_loaded && shared_->app) {
                        resp.ego_entity = shared_->app->EgoEntity();
                        resp.scene = shared_->app->Config().run.scene;
                        resp.active_backend = shared_->app->ActiveBackend();
                    }
                    resp.error_message = err_msg;
                    return resp;
                };

                auto send_lc_resp = [&](ipc::ControlOp resp_op, const ipc::LifecycleResp& resp,
                                        RationalTime now_t) {
                    transport->SendFrame(ipc::MakeControlFrame(
                        resp_op, ipc::EncodeLifecycleResp(resp), req_id, resp.run_id, now_t));
                };

                switch (op) {
                    case ipc::ControlOp::kLoadConfigReq: {
                        ipc::LoadConfigReq lreq{};
                        ipc::LifecycleResp resp{};
                        RationalTime now_t(0, 1);
                        {
                            std::lock_guard<std::mutex> elk(shared_->step_exec_mu);
                            std::lock_guard<std::mutex> slk(shared_->state_mu);
                            if (!sess->connected) {
                                resp = build_lc_resp_locked(
                                    SimErrorCode::kInvalidState,
                                    "Must complete Connect before LoadConfig");
                            } else if (!ipc::DecodeLoadConfigReq(body, &lreq)) {
                                resp = build_lc_resp_locked(SimErrorCode::kInvalidArgument,
                                                            "Malformed LoadConfig request");
                            } else if (!sess->IsAdvancing()) {
                                resp = build_lc_resp_locked(
                                    SimErrorCode::kRoleConflict,
                                    "Observer client cannot load configuration");
                            } else if (lreq.config_path.empty()) {
                                if (shared_->config_loaded) {
                                    resp = build_lc_resp_locked(SimErrorCode::kOk);
                                } else {
                                    resp = build_lc_resp_locked(
                                        SimErrorCode::kInvalidArgument,
                                        "Empty config_path and no preloaded config");
                                }
                            } else {
                                SimEngineAppOptions opts = config_.app_options;
                                opts.enable_ground_truth_stream = true;
                                if (!lreq.backend_override.empty()) {
                                    opts.backend_override = lreq.backend_override;
                                }
                                if (lreq.render_scale > 0.0f) {
                                    opts.render_scale = lreq.render_scale;
                                }
                                bool mode_ok = true;
                                if (!lreq.mode_override.empty()) {
                                    SteppingMode m{};
                                    if (!ParseSteppingModeStr(lreq.mode_override, &m)) {
                                        mode_ok = false;
                                        resp = build_lc_resp_locked(SimErrorCode::kInvalidArgument,
                                                                    "Invalid mode_override");
                                    } else {
                                        opts.mode_override = m;
                                    }
                                }
                                if (mode_ok) {
                                    if (shared_->app) {
                                        const size_t reclaimed =
                                            shared_->ReclaimLeasesForOldRunStateLocked(
                                                shared_->app->RunBatch());
                                        total_reclaimed_leases_.fetch_add(
                                            reclaimed, std::memory_order_acq_rel);
                                    }
                                    shared_->app = std::make_unique<SimEngineApp>(opts);
                                    ConfigLoadResult loaded =
                                        shared_->app->LoadConfig(lreq.config_path);
                                    if (!loaded.ok) {
                                        shared_->config_loaded = false;
                                        SimErrorCode err_code =
                                            loaded.diagnostics.empty()
                                                ? SimErrorCode::kInvalidArgument
                                                : loaded.diagnostics.front().code;
                                        std::string msg =
                                            loaded.diagnostics.empty()
                                                ? shared_->app->LastError()
                                                : loaded.diagnostics.front().message;
                                        resp = build_lc_resp_locked(err_code, msg);
                                    } else {
                                        shared_->config_loaded = true;
                                        sess->subscribed_stream_ids.clear();
                                        sess->sub_id_to_stream.clear();
                                        shared_->step_counter = 0;
                                        shared_->RebuildHilCatalogLocked(config_);
                                        shared_->RefreshWildcardObserverSubscriptionsLocked();
                                        resp = build_lc_resp_locked(SimErrorCode::kOk);
                                    }
                                    shared_->SyncCachedStateLocked();
                                }
                            }
                            now_t = shared_->app ? shared_->app->Now() : RationalTime(0, 1);
                        }
                        send_lc_resp(ipc::ControlOp::kLoadConfigResp, resp, now_t);
                        break;
                    }

                    case ipc::ControlOp::kStartReq: {
                        ipc::LifecycleResp resp{};
                        RationalTime now_t(0, 1);
                        {
                            std::lock_guard<std::mutex> elk(shared_->step_exec_mu);
                            std::lock_guard<std::mutex> slk(shared_->state_mu);
                            if (!sess->connected) {
                                resp = build_lc_resp_locked(SimErrorCode::kInvalidState,
                                                            "Must complete Connect before Start");
                            } else if (!sess->IsAdvancing()) {
                                resp = build_lc_resp_locked(SimErrorCode::kRoleConflict,
                                                            "Observer client cannot start sim");
                            } else if (!shared_->config_loaded || !shared_->app) {
                                resp = build_lc_resp_locked(SimErrorCode::kInvalidState,
                                                            "Config/Scene not loaded");
                            } else {
                                SimErrorCode rc = shared_->app->Start();
                                shared_->SyncCachedStateLocked();
                                resp = build_lc_resp_locked(
                                    rc, rc == SimErrorCode::kOk ? "" : shared_->app->LastError());
                            }
                            now_t = shared_->app ? shared_->app->Now() : RationalTime(0, 1);
                        }
                        send_lc_resp(ipc::ControlOp::kStartResp, resp, now_t);
                        break;
                    }

                    case ipc::ControlOp::kPauseReq: {
                        ipc::LifecycleResp resp{};
                        RationalTime now_t(0, 1);
                        {
                            std::lock_guard<std::mutex> elk(shared_->step_exec_mu);
                            std::lock_guard<std::mutex> slk(shared_->state_mu);
                            if (!sess->connected) {
                                resp = build_lc_resp_locked(SimErrorCode::kInvalidState,
                                                            "Must complete Connect before Pause");
                            } else if (!sess->IsAdvancing()) {
                                resp = build_lc_resp_locked(SimErrorCode::kRoleConflict,
                                                            "Observer client cannot pause sim");
                            } else {
                                SimErrorCode rc = shared_->app ? shared_->app->Pause()
                                                               : SimErrorCode::kInvalidState;
                                shared_->SyncCachedStateLocked();
                                resp = build_lc_resp_locked(rc);
                            }
                            now_t = shared_->app ? shared_->app->Now() : RationalTime(0, 1);
                        }
                        send_lc_resp(ipc::ControlOp::kPauseResp, resp, now_t);
                        break;
                    }

                    case ipc::ControlOp::kResumeReq: {
                        ipc::LifecycleResp resp{};
                        RationalTime now_t(0, 1);
                        {
                            std::lock_guard<std::mutex> elk(shared_->step_exec_mu);
                            std::lock_guard<std::mutex> slk(shared_->state_mu);
                            if (!sess->connected) {
                                resp = build_lc_resp_locked(SimErrorCode::kInvalidState,
                                                            "Must complete Connect before Resume");
                            } else if (!sess->IsAdvancing()) {
                                resp = build_lc_resp_locked(SimErrorCode::kRoleConflict,
                                                            "Observer client cannot resume sim");
                            } else {
                                SimErrorCode rc = shared_->app ? shared_->app->Resume()
                                                               : SimErrorCode::kInvalidState;
                                shared_->SyncCachedStateLocked();
                                resp = build_lc_resp_locked(rc);
                            }
                            now_t = shared_->app ? shared_->app->Now() : RationalTime(0, 1);
                        }
                        send_lc_resp(ipc::ControlOp::kResumeResp, resp, now_t);
                        break;
                    }

                    case ipc::ControlOp::kStopReq: {
                        ipc::LifecycleResp resp{};
                        RationalTime now_t(0, 1);
                        {
                            std::lock_guard<std::mutex> elk(shared_->step_exec_mu);
                            std::lock_guard<std::mutex> slk(shared_->state_mu);
                            if (!sess->connected) {
                                resp = build_lc_resp_locked(SimErrorCode::kInvalidState,
                                                            "Must complete Connect before Stop");
                            } else if (!sess->IsAdvancing()) {
                                resp = build_lc_resp_locked(SimErrorCode::kRoleConflict,
                                                            "Observer client cannot stop sim");
                            } else {
                                SimErrorCode rc =
                                    shared_->app ? shared_->app->Stop() : SimErrorCode::kOk;
                                shared_->SyncCachedStateLocked();
                                resp = build_lc_resp_locked(rc);
                            }
                            now_t = shared_->app ? shared_->app->Now() : RationalTime(0, 1);
                        }
                        send_lc_resp(ipc::ControlOp::kStopResp, resp, now_t);
                        break;
                    }

                    case ipc::ControlOp::kResetReq: {
                        ipc::LifecycleResp resp{};
                        RationalTime now_t(0, 1);
                        {
                            std::lock_guard<std::mutex> elk(shared_->step_exec_mu);
                            std::lock_guard<std::mutex> slk(shared_->state_mu);
                            if (!sess->connected) {
                                resp = build_lc_resp_locked(SimErrorCode::kInvalidState,
                                                            "Must complete Connect before Reset");
                            } else if (!sess->IsAdvancing()) {
                                resp = build_lc_resp_locked(SimErrorCode::kRoleConflict,
                                                            "Observer client cannot reset sim");
                            } else if (!shared_->config_loaded || !shared_->app) {
                                resp = build_lc_resp_locked(SimErrorCode::kInvalidState,
                                                            "Config/Scene not loaded");
                            } else {
                                const RunBatchId old_run = shared_->app->RunBatch();
                                SimErrorCode rc = shared_->app->Reset();
                                if (rc == SimErrorCode::kOk) {
                                    const size_t reclaimed =
                                        shared_->ReclaimLeasesForOldRunStateLocked(old_run);
                                    total_reclaimed_leases_.fetch_add(reclaimed,
                                                                      std::memory_order_acq_rel);
                                    shared_->step_counter = 0;
                                    shared_->RebuildHilCatalogLocked(config_);
                                }
                                shared_->SyncCachedStateLocked();
                                resp = build_lc_resp_locked(
                                    rc, rc == SimErrorCode::kOk ? "" : shared_->app->LastError());
                            }
                            now_t = shared_->app ? shared_->app->Now() : RationalTime(0, 1);
                        }
                        send_lc_resp(ipc::ControlOp::kResetResp, resp, now_t);
                        break;
                    }

                    case ipc::ControlOp::kSetPresetReq: {
                        ipc::SetPresetReq preq{};
                        ipc::LifecycleResp resp{};
                        RationalTime now_t(0, 1);
                        {
                            std::lock_guard<std::mutex> elk(shared_->step_exec_mu);
                            std::lock_guard<std::mutex> slk(shared_->state_mu);
                            WeatherPreset wp = WeatherPreset::kClear;
                            if (!sess->connected) {
                                resp = build_lc_resp_locked(
                                    SimErrorCode::kInvalidState,
                                    "Must complete Connect before SetPreset");
                            } else if (!ipc::DecodeSetPresetReq(body, &preq) ||
                                       !ParseWeatherPresetStr(preq.preset, &wp)) {
                                resp = build_lc_resp_locked(
                                    SimErrorCode::kInvalidArgument,
                                    "Unsupported weather preset (use day/wet/sunset/night/fog/snow)");
                            } else if (!sess->IsAdvancing()) {
                                resp = build_lc_resp_locked(
                                    SimErrorCode::kRoleConflict,
                                    "Observer client cannot change weather preset");
                            } else if (!shared_->config_loaded || !shared_->app) {
                                resp = build_lc_resp_locked(SimErrorCode::kInvalidState,
                                                            "Config/Scene not loaded");
                            } else {
                                shared_->app->SetWeatherPreset(wp);
                                resp = build_lc_resp_locked(SimErrorCode::kOk);
                            }
                            now_t = shared_->app ? shared_->app->Now() : RationalTime(0, 1);
                        }
                        send_lc_resp(ipc::ControlOp::kSetPresetResp, resp, now_t);
                        break;
                    }

                    case ipc::ControlOp::kStreamHilReq: {
                        ipc::StreamHilReqMsg hreq{};
                        ipc::StreamHilRespMsg hresp{};
                        bool can_run = false;
                        std::unordered_set<uint32_t> sub_ids;
                        {
                            std::lock_guard<std::mutex> elk(shared_->step_exec_mu);
                            std::lock_guard<std::mutex> slk(shared_->state_mu);
                            active_run = shared_->app ? shared_->app->RunBatch() : 1;
                            hresp.run_id = active_run;
                            sub_ids = sess->subscribed_stream_ids;
                            if (!sess->connected) {
                                hresp.status = SimErrorCode::kInvalidState;
                                hresp.error_detail = "Must complete Connect before StreamHilReq";
                            } else if (!ipc::DecodeStreamHilReq(body, &hreq)) {
                                hresp.status = SimErrorCode::kInvalidArgument;
                                hresp.error_detail = "Malformed StreamHilReq";
                            } else if (!sess->IsAdvancing()) {
                                hresp.status = SimErrorCode::kRoleConflict;
                                hresp.error_detail = "Observer client cannot drive StreamHilReq";
                            } else if (!shared_->config_loaded || !shared_->app) {
                                hresp.status = SimErrorCode::kInvalidState;
                                hresp.error_detail = "Config/Scene not loaded";
                            } else if (req.header.run_id != 0 && req.header.run_id != active_run) {
                                hresp.status = SimErrorCode::kInvalidState;
                                hresp.error_detail = "Stale run_id in StreamHilReq";
                            } else {
                                if (shared_->app->State() == LifecycleState::kReady) {
                                    shared_->app->Start();
                                    shared_->SyncCachedStateLocked();
                                }
                                sess->hil_mode = true;
                                can_run = true;
                            }
                        }

                        if (can_run) {
                            for (uint32_t i = 0; i < hreq.num_steps; ++i) {
                                if (stop_requested_.load(std::memory_order_acquire) ||
                                    !transport->IsOpen()) {
                                    session_done = true;
                                    break;
                                }

                                ipc::StepRespMsg sresp{};
                                AppStepSummary summary{};
                                int64_t step_start_ns = 0;
                                int64_t step_done_ns = 0;
                                {
                                    std::lock_guard<std::mutex> elk(shared_->step_exec_mu);
                                    execute_step_exec_locked(req_id, &sresp, &summary,
                                                             &step_start_ns, &step_done_ns);
                                    if (summary.code == SimErrorCode::kOk) {
                                        std::lock_guard<std::mutex> slk(shared_->state_mu);
                                        if (shared_->HasSubscribedObserversStateLocked(
                                                session_id)) {
                                            auto bundle = std::make_shared<ObserverStepBundle>();
                                            bundle->request_id = req_id;
                                            bundle->step_resp = sresp;
                                            bundle->summary = summary;
                                            shared_->BroadcastStepToObserversStateLocked(
                                                session_id, bundle);
                                        }
                                    }
                                }
                                if (summary.code != SimErrorCode::kOk) {
                                    hresp.status = summary.code;
                                    hresp.error_detail = summary.error;
                                    break;
                                }

                                uint64_t gsent = 0;
                                SimErrorCode erc = emit_hil_groups_for_step(
                                    summary, sresp.run_id, req_id, step_start_ns, step_done_ns,
                                    sub_ids, &gsent);
                                if (erc != SimErrorCode::kOk) {
                                    hresp.status = erc;
                                    session_done = true;
                                    break;
                                }

                                ipc::StepRespMsg delim = sresp;
                                delim.delivered_samples = static_cast<uint32_t>(gsent);
                                if (transport->SendFrame(ipc::MakeFrame(
                                        WireMessageType::kStepResponse,
                                        ipc::EncodeStepResp(delim),
                                        req_id, delim.run_id, summary.t_end)) !=
                                    SimErrorCode::kOk) {
                                    session_done = true;
                                    break;
                                }

                                for (uint64_t g = 0; g < gsent; ++g) {
                                    const int64_t ack_deadline_ns =
                                        MonotonicNowNs() + 5000LL * 1000000LL;
                                    PollReadState ack_poll = PollReadState::kTimeout;
                                    while (!stop_requested_.load(std::memory_order_acquire) &&
                                           transport->IsOpen()) {
                                        const int64_t rem_ns = ack_deadline_ns - MonotonicNowNs();
                                        if (rem_ns <= 0) {
                                            ack_poll = PollReadState::kTimeout;
                                            break;
                                        }
                                        const int slice_ms = static_cast<int>(
                                            std::min<int64_t>(50, (rem_ns + 999999LL) / 1000000LL));
                                        ack_poll = PollSocketReadable(transport->Fd(),
                                                                      std::max<int>(1, slice_ms));
                                        if (ack_poll != PollReadState::kTimeout) {
                                            break;
                                        }
                                    }
                                    if (stop_requested_.load(std::memory_order_acquire)) {
                                        session_done = true;
                                        break;
                                    }
                                    if (ack_poll != PollReadState::kReady) {
                                        hresp.status = (ack_poll == PollReadState::kTimeout)
                                                           ? SimErrorCode::kDeliveryAckTimeout
                                                           : SimErrorCode::kInvalidState;
                                        hresp.error_detail =
                                            "Missing DeliveryAck during HIL stream";
                                        session_done = true;
                                        break;
                                    }

                                    WireFrame ack_frame{};
                                    SimErrorCode arc = transport->RecvFrame(&ack_frame, 5000);
                                    if (arc != SimErrorCode::kOk ||
                                        ack_frame.header.msg_type !=
                                            WireMessageType::kDeliveryAck) {
                                        hresp.status = (arc == SimErrorCode::kOk)
                                                           ? SimErrorCode::kInvalidArgument
                                                           : arc;
                                        hresp.error_detail = "Missing DeliveryAck during HIL stream";
                                        session_done = true;
                                        break;
                                    }
                                    DeliveryAck dack{};
                                    ipc::DeliveryAckConfirmMsg conf{};
                                    {
                                        std::lock_guard<std::mutex> slk(shared_->state_mu);
                                        const RunBatchId cur_run = shared_->cached_run_batch;
                                        conf.run_id = cur_run;
                                        if (!ipc::DecodeDeliveryAck(ack_frame.payload, &dack)) {
                                            conf.status = SimErrorCode::kInvalidArgument;
                                            conf.reason = "Malformed DeliveryAck";
                                        } else if (dack.run_batch != cur_run) {
                                            conf.status = SimErrorCode::kInvalidState;
                                            conf.frame_group_id = dack.key.frame_group_id;
                                            conf.reason = "Stale run_batch in DeliveryAck";
                                        } else {
                                            conf.frame_group_id = dack.key.frame_group_id;
                                            const int64_t recv_ns = MonotonicNowNs();
                                            if (shared_->hil_monitor) {
                                                shared_->hil_monitor->RecordDeliveryAck(dack,
                                                                                        recv_ns);
                                                auto verdict = shared_->hil_monitor->GetVerdict(
                                                    dack.key.frame_group_id);
                                                if (verdict.has_value()) {
                                                    conf.status = verdict->status;
                                                    conf.delivery_ok = verdict->delivery_ok;
                                                    conf.ack_ok = verdict->ack_ok;
                                                    conf.delivery_latency_ns =
                                                        verdict->delivery_latency_ns;
                                                    conf.ack_latency_ns = verdict->ack_latency_ns;
                                                    conf.compute_latency_ns =
                                                        verdict->compute_latency_ns;
                                                    conf.reason = verdict->reason;
                                                }
                                            }
                                            total_delivery_acks_.fetch_add(
                                                1, std::memory_order_acq_rel);
                                            if (shared_->app) {
                                                shared_->app->Metrics().IncrementCounter(
                                                    "ipc.hil.delivery_acks");
                                            }
                                        }
                                    }
                                    if (transport->SendFrame(ipc::MakeControlFrame(
                                            ipc::ControlOp::kDeliveryAckConfirm,
                                            ipc::EncodeDeliveryAckConfirm(conf),
                                            ack_frame.header.request_id, conf.run_id)) !=
                                        SimErrorCode::kOk) {
                                        session_done = true;
                                        break;
                                    }
                                }
                                if (session_done) break;
                                ++hresp.steps_executed;
                                hresp.groups_sent += gsent;
                                if (hreq.realtime_pace) {
                                    int64_t dur_ns =
                                        (summary.t_end - summary.t_start).ToNanosecondsFloor();
                                    if (dur_ns > 0) {
                                        const int64_t target_ns = step_start_ns + dur_ns;
                                        while (!stop_requested_.load(std::memory_order_acquire)) {
                                            const int64_t rem_ns = target_ns - MonotonicNowNs();
                                            if (rem_ns <= 0) break;
                                            const int64_t slice_ns =
                                                std::min<int64_t>(rem_ns, 20LL * 1000000LL);
                                            SleepUntilMonotonicNs(MonotonicNowNs() + slice_ns);
                                        }
                                    }
                                }
                            }
                        }
                        if (!session_done) {
                            transport->SendFrame(ipc::MakeControlFrame(
                                ipc::ControlOp::kStreamHilResp,
                                ipc::EncodeStreamHilResp(hresp),
                                req_id, hresp.run_id));
                        }
                        break;
                    }

                    case ipc::ControlOp::kDisconnectReq: {
                        ipc::LifecycleResp resp{};
                        RationalTime now_t(0, 1);
                        {
                            std::lock_guard<std::mutex> elk(shared_->step_exec_mu);
                            std::lock_guard<std::mutex> slk(shared_->state_mu);
                            if (sess->IsAdvancing() && shared_->app &&
                                (shared_->app->State() == LifecycleState::kRunning ||
                                 shared_->app->State() == LifecycleState::kPaused ||
                                 shared_->app->State() == LifecycleState::kReady)) {
                                shared_->app->Stop();
                                shared_->SyncCachedStateLocked();
                            }
                            resp = build_lc_resp_locked(SimErrorCode::kOk);
                            now_t = shared_->app ? shared_->app->Now() : RationalTime(0, 1);
                        }
                        send_lc_resp(ipc::ControlOp::kDisconnectResp, resp, now_t);
                        session_done = true;
                        break;
                    }

                    default:
                        break;
                }
                break;
            }

            default:
                break;
        }
    }

    // Stop and join condition_variable observer pump thread BEFORE tearing down SHM/transport.
    {
        std::lock_guard<std::mutex> olk(sess->obs_mu);
        sess->obs_stop = true;
    }
    sess->obs_cv.notify_all();
    if (obs_pump_thread.joinable()) {
        obs_pump_thread.join();
    }

    // Reclaim any remaining leases, pending barriers, and advancing role cleanly on disconnect.
    {
        std::lock_guard<std::mutex> elk(shared_->step_exec_mu);
        std::lock_guard<std::mutex> slk(shared_->state_mu);
        const size_t reclaimed = shared_->ReclaimClientLeasesStateLocked(session_id);
        if (reclaimed > 0) {
            total_reclaimed_leases_.fetch_add(reclaimed, std::memory_order_acq_rel);
        }
        shared_->ClearClientBarriersStateLocked(session_id);

        if (shared_->advancing_client_id == session_id) {
            shared_->advancing_client_id = 0;
            if (shared_->app && (shared_->app->State() == LifecycleState::kRunning ||
                                 shared_->app->State() == LifecycleState::kPaused)) {
                shared_->app->Stop();
                shared_->SyncCachedStateLocked();
            }
        }
        shared_->sessions.erase(session_id);
    }

    sess->shm.Close();
    transport->Close();
}

}  // namespace app
}  // namespace gs
