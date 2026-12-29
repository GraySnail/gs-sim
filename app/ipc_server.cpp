#include "app/ipc_server.hpp"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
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

// Build a deterministic compact payload for wire / POSIX SHM transmission.
void BuildTransportPayload(const DeliveredSensorRecord& rec,
                           uint32_t max_bytes,
                           std::vector<uint8_t>* out,
                           uint32_t* original_bytes_out) {
    out->clear();
    if (!rec.payload.empty()) {
        *original_bytes_out = static_cast<uint32_t>(rec.payload.size());
        const size_t n = std::min<size_t>(rec.payload.size(), max_bytes);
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
        w.WriteF32(c.body_motion.speed_mps.value.value_or(0.0f));
        w.WriteF64(c.body_motion.odometer_m.value.value_or(0.0));
        w.WriteF32(c.steering.steering_wheel_angle_rad.value.value_or(0.0f));
        w.WriteF32(c.braking_parking.brake_pedal.value.value_or(0.0f));
    } else if (rec.lidar.has_value()) {
        const auto& l = *rec.lidar;
        w.WriteU32(static_cast<uint32_t>(l.points.size()));
        w.WriteF32(l.accumulated_azimuth_deg);
        w.WriteU8(l.complete ? 1u : 0u);
    } else if (rec.imu.has_value()) {
        w.WriteF32(rec.imu->specific_force_sensor.x);
        w.WriteF32(rec.imu->specific_force_sensor.y);
        w.WriteF32(rec.imu->specific_force_sensor.z);
    } else if (rec.gnss.has_value()) {
        w.WriteF64(rec.gnss->wgs84.lat_deg);
        w.WriteF64(rec.gnss->wgs84.lon_deg);
        w.WriteF64(rec.gnss->wgs84.height_m);
    } else if (rec.radar.has_value()) {
        w.WriteU32(static_cast<uint32_t>(rec.radar->detections.size()));
    } else if (rec.uss.has_value()) {
        w.WriteF32(rec.uss->range_m);
    } else {
        w.WriteU32(0u);
    }
    *out = w.TakeBuffer();
    *original_bytes_out = static_cast<uint32_t>(out->size());
}

struct SessionState {
    uint64_t session_id = 0;
    bool connected = false;
    std::string client_name;
    uint32_t roles_mask = 0;
    bool hil_mode = false;
    bool shm_active = false;
    std::string shm_name;
    ShmRingChannel shm;
    uint64_t next_shm_seq = 1;

    std::unique_ptr<SimEngineApp> app;
    bool config_loaded = false;

    uint64_t next_subscription_id = 1;
    std::unordered_set<uint32_t> subscribed_stream_ids;
    std::unordered_map<uint64_t, uint32_t> sub_id_to_stream;

    // HIL catalog & deadline monitor synced with app->RunBatch()
    HilStreamCatalog hil_catalog{};
    std::unique_ptr<HilDeadlineMonitor> hil_monitor;
    uint64_t next_hil_group_id = 0;
    uint64_t step_counter = 0;

    void RebuildHilCatalog() {
        hil_catalog = HilStreamCatalog{};
        hil_monitor.reset();
        next_hil_group_id = 0;
        if (!app || !config_loaded) return;

        hil_catalog.run_batch = app->RunBatch();
        hil_catalog.sync_group_id = 1;
        hil_catalog.config_version = app->Config().config_version > 0
                                         ? app->Config().config_version
                                         : 1u;
        hil_catalog.calibration_version = 1;
        hil_catalog.strict_mode = false;
        hil_catalog.budget = HilDeadlineBudget{};

        const auto streams = app->Streams().ListStreams();
        std::unordered_map<std::string, uint32_t> sensor_to_stream;
        for (const auto& s : streams) {
            if (s.output_kind == StreamOutputKind::kColor) {
                sensor_to_stream[s.sensor_id] = s.stream_id;
            }
        }

        uint8_t bit_idx = 0;
        for (const auto& scfg : app->Config().sensors.sensors) {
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
                hs.rate_num = static_cast<int64_t>(scfg.frequency_hz > 0.0 ? scfg.frequency_hz : 30.0);
                hs.rate_den = 1;
            }
            hs.phase = scfg.phase;
            uint32_t w = scfg.width > 0 ? scfg.width : 320u;
            uint32_t h = scfg.height > 0 ? scfg.height : 180u;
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

        if (!hil_catalog.Streams().empty()) {
            if (hil_catalog.Freeze() == SimErrorCode::kOk) {
                hil_monitor = std::make_unique<HilDeadlineMonitor>(hil_catalog);
                PtpClockStatus ptp{};
                ptp.locked = true;
                ptp.mapping_version = 1;
                ptp.offset_ns = 0;
                ptp.error_bound_ns = 0;
                hil_monitor->SetPtpStatus(ptp);
            }
        }
    }
};

}  // namespace

SimIpcServer::SimIpcServer(const IpcServerConfig& config) : config_(config) {}

SimIpcServer::~SimIpcServer() {
    Close();
}

SimErrorCode SimIpcServer::StartListening() {
    if (listening_) return SimErrorCode::kOk;
    SimErrorCode rc = SimErrorCode::kInvalidArgument;
    if (config_.transport == IpcTransportKind::kUnixDomainSocket) {
        rc = uds_server_.Listen(config_.uds_path);
    } else {
        rc = tcp_server_.Listen(config_.tcp_port);
    }
    if (rc == SimErrorCode::kOk) {
        listening_ = true;
    }
    return rc;
}

uint16_t SimIpcServer::BoundTcpPort() const {
    return tcp_server_.BoundPort();
}

const std::string& SimIpcServer::BoundUdsPath() const {
    return uds_server_.Path();
}

void SimIpcServer::RequestStop() {
    stop_requested_.store(true, std::memory_order_release);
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

    uint64_t next_session_id = 1;
    while (!stop_requested_.load(std::memory_order_acquire)) {
        if (config_.max_sessions > 0 &&
            handled_sessions_.load(std::memory_order_acquire) >= config_.max_sessions) {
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

        HandleSession(std::move(client), next_session_id++);
        handled_sessions_.fetch_add(1, std::memory_order_acq_rel);
    }

    return SimErrorCode::kOk;
}

void SimIpcServer::HandleSession(std::unique_ptr<SocketWireTransport> transport,
                                 uint64_t session_id) {
    SessionState sess{};
    sess.session_id = session_id;
    sess.app = std::make_unique<SimEngineApp>(config_.app_options);

    if (!config_.initial_config_path.empty()) {
        ConfigLoadResult loaded = sess.app->LoadConfig(config_.initial_config_path);
        if (loaded.ok) {
            sess.config_loaded = true;
            sess.RebuildHilCatalog();
        }
    }

    auto send_standard_sample = [&](const DeliveredSensorRecord& rec,
                                    uint64_t request_id) -> SimErrorCode {
        ipc::SensorSampleMsg sm{};
        sm.header = rec.header;
        sm.sensor_kind = MapSensorType(rec.sensor_type);
        sm.width = rec.width;
        sm.height = rec.height;
        sm.pixel_format = rec.pixel_format;

        std::vector<uint8_t> tx_buf;
        uint32_t orig_bytes = 0;
        const uint32_t cap = sess.shm_active ? config_.shm_slot_payload_bytes : 65536u;
        BuildTransportPayload(rec, cap, &tx_buf, &orig_bytes);
        sm.payload_bytes = static_cast<uint32_t>(tx_buf.size());
        sm.original_payload_bytes = orig_bytes;
        sm.checksum = HilEdfSender::ComputeChecksum(tx_buf);

        if (sess.shm_active && !tx_buf.empty() &&
            tx_buf.size() <= sess.shm.SlotPayloadBytes()) {
            const uint64_t seq = sess.next_shm_seq++;
            SimErrorCode prc = sess.shm.Push(tx_buf.data(),
                                             static_cast<uint32_t>(tx_buf.size()), seq);
            if (prc == SimErrorCode::kOk) {
                sm.payload_in_shm = true;
                sm.shm_seq = seq;
            } else {
                sm.payload_in_shm = false;
                sm.inline_payload = std::move(tx_buf);
            }
        } else {
            sm.payload_in_shm = false;
            sm.inline_payload = std::move(tx_buf);
        }

        WireFrame sf = ipc::MakeFrame(WireMessageType::kSensorSample,
                                      ipc::EncodeStandardSample(sm),
                                      request_id,
                                      sess.app->RunBatch(),
                                      rec.header.sample_time_end);
        return transport->SendFrame(sf);
    };

    auto emit_hil_groups_for_step = [&](const AppStepSummary& summary,
                                        uint64_t request_id,
                                        uint64_t* groups_sent_out) -> SimErrorCode {
        // Group subscribed camera samples chronologically by exact RationalTime sample_time_end.
        std::map<RationalTime, std::vector<const DeliveredSensorRecord*>> cam_groups;
        std::vector<const DeliveredSensorRecord*> non_cam_records;

        for (const auto& rec : summary.samples) {
            if (!sess.subscribed_stream_ids.empty() &&
                sess.subscribed_stream_ids.count(rec.header.stream_id) == 0) {
                continue;
            }
            if (rec.sensor_type == SensorType::kCamera &&
                sess.hil_catalog.IsFrozen() &&
                sess.hil_catalog.FindByStreamId(rec.header.stream_id) != nullptr) {
                cam_groups[rec.header.sample_time_end].push_back(&rec);
            } else {
                non_cam_records.push_back(&rec);
            }
        }

        for (const auto& kv : cam_groups) {
            const RationalTime& sample_time = kv.first;
            const auto& recs = kv.second;

            uint64_t due_bitmap = 0;
            for (const auto* r : recs) {
                const HilStreamSpec* sp = sess.hil_catalog.FindByStreamId(r->header.stream_id);
                if (sp) due_bitmap |= (1ULL << sp->bit_index);
            }
            if (due_bitmap == 0) continue;

            FrameGroupManifest manifest{};
            manifest.key.run_batch = sess.app->RunBatch();
            manifest.key.sync_group_id = sess.hil_catalog.sync_group_id;
            manifest.key.frame_group_id = ++sess.next_hil_group_id;
            manifest.key.sample_time = sample_time;
            manifest.release_wall_ns = MonotonicNowNs();
            manifest.due_stream_bitmap = due_bitmap;
            manifest.pacing_version = 1;
            manifest.config_version = sess.hil_catalog.config_version;
            manifest.calibration_version = sess.hil_catalog.calibration_version;

            if (sess.hil_monitor) {
                sess.hil_monitor->RecordGroupScheduled(manifest);
                sess.hil_monitor->MarkGroupReleased(manifest.key.frame_group_id);
                sess.hil_monitor->RecordComputeDone(manifest.key.frame_group_id,
                                                    manifest.release_wall_ns);
            }

            WireFrame mf = ipc::MakeControlFrame(ipc::ControlOp::kHilGroupManifest,
                                                 ipc::EncodeHilGroupManifest(manifest),
                                                 request_id,
                                                 manifest.key.run_batch,
                                                 sample_time);
            SimErrorCode s_rc = transport->SendFrame(mf);
            if (s_rc != SimErrorCode::kOk) return s_rc;

            for (const auto* r : recs) {
                const HilStreamSpec* sp = sess.hil_catalog.FindByStreamId(r->header.stream_id);
                if (!sp) continue;

                std::vector<uint8_t> frame_payload;
                uint32_t orig_bytes = 0;
                BuildTransportPayload(*r, 65536u, &frame_payload, &orig_bytes);
                if (frame_payload.empty()) {
                    frame_payload.assign(4096u, static_cast<uint8_t>(r->header.sequence & 0xFFu));
                }

                const uint32_t mtu = std::max<uint32_t>(1024u, config_.hil_mtu_bytes);
                auto frags = HilEdfSender::FragmentPayload(
                    manifest, *sp, r->header.sample_id, r->header.sequence,
                    r->header.sample_id, frame_payload, mtu);

                for (const auto& frag : frags) {
                    WireFrame ff = ipc::MakeFrame(WireMessageType::kSensorSample,
                                                  ipc::EncodeHilFragment(frag),
                                                  request_id,
                                                  manifest.key.run_batch,
                                                  sample_time);
                    s_rc = transport->SendFrame(ff);
                    if (s_rc != SimErrorCode::kOk) return s_rc;
                }
            }

            if (groups_sent_out) ++(*groups_sent_out);
        }

        for (const auto* r : non_cam_records) {
            SimErrorCode s_rc = send_standard_sample(*r, request_id);
            if (s_rc != SimErrorCode::kOk) return s_rc;
        }
        return SimErrorCode::kOk;
    };

    bool session_done = false;
    while (!session_done && !stop_requested_.load(std::memory_order_acquire) &&
           transport->IsOpen()) {
        WireFrame req{};
        SimErrorCode rrc = transport->RecvFrame(&req, config_.client_recv_timeout_ms);
        if (rrc == SimErrorCode::kDeliveryAckTimeout) {
            continue;
        }
        if (rrc != SimErrorCode::kOk) {
            break;
        }

        const uint64_t req_id = req.header.request_id;
        const RunBatchId active_run = sess.app ? sess.app->RunBatch() : 1;

        switch (req.header.msg_type) {
            case WireMessageType::kConnect: {
                ipc::ConnectReq creq{};
                ipc::ConnectAck cack{};
                cack.protocol_version = kWireProtocolVersion;
                cack.client_id = session_id;
                cack.run_id = active_run;
                cack.lifecycle_state = sess.app ? sess.app->State() : LifecycleState::kCreated;

                if (!ipc::DecodeConnectReq(req.payload, &creq)) {
                    cack.status = SimErrorCode::kInvalidArgument;
                    cack.error_message = "Malformed Connect request";
                } else if (creq.protocol_version != kWireProtocolVersion) {
                    cack.status = SimErrorCode::kUnsupportedSchemaVersion;
                    cack.error_message = "Unsupported protocol version";
                } else {
                    sess.connected = true;
                    sess.client_name = creq.client_name.empty()
                                           ? ("client_" + std::to_string(session_id))
                                           : creq.client_name;
                    sess.roles_mask = creq.requested_roles;
                    sess.hil_mode = creq.hil_mode;

                    const bool is_uds =
                        (config_.transport == IpcTransportKind::kUnixDomainSocket);
                    if (creq.prefer_shm && is_uds && config_.enable_shm_for_uds) {
                        std::string shm_name = "/gs_sim_" + std::to_string(::getpid()) +
                                               "_" + std::to_string(session_id);
                        SimErrorCode shm_rc = sess.shm.Create(
                            shm_name, config_.shm_slot_count, config_.shm_slot_payload_bytes);
                        if (shm_rc == SimErrorCode::kOk) {
                            sess.shm_active = true;
                            sess.shm_name = shm_name;
                            cack.supports_shm = true;
                            cack.shm_name = shm_name;
                            cack.shm_slot_count = config_.shm_slot_count;
                            cack.shm_slot_payload_bytes = config_.shm_slot_payload_bytes;
                        }
                    }
                    cack.status = SimErrorCode::kOk;
                }

                transport->SendFrame(ipc::MakeFrame(WireMessageType::kConnectAck,
                                                    ipc::EncodeConnectAck(cack),
                                                    req_id, cack.run_id));
                break;
            }

            case WireMessageType::kAcquireRole: {
                ipc::AcquireRoleReq areq{};
                ipc::AcquireRoleAck aack{};
                aack.run_id = active_run;
                if (!ipc::DecodeAcquireRoleReq(req.payload, &areq)) {
                    aack.status = SimErrorCode::kInvalidArgument;
                    aack.error_message = "Malformed AcquireRole request";
                } else if (req.header.run_id != 0 && req.header.run_id != active_run) {
                    aack.status = SimErrorCode::kInvalidState;
                    aack.error_message = "Stale run_id in AcquireRole";
                } else {
                    sess.roles_mask |= areq.requested_roles;
                    aack.granted_roles = sess.roles_mask;
                    aack.status = SimErrorCode::kOk;
                    if (sess.config_loaded && sess.app) {
                        aack.ego_entity = sess.app->EgoEntity();
                        if (HasRole(areq.requested_roles, ClientRole::kControlClient)) {
                            std::string src = areq.source_name.empty() ? sess.client_name
                                                                       : areq.source_name;
                            uint32_t mask = areq.control_domain_mask != 0
                                                ? areq.control_domain_mask
                                                : kAllControlDomainsMask;
                            aack.authority_generation =
                                sess.app->GrantEgoControlAuthority(src, mask);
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
                sack.run_id = active_run;

                if (!ipc::DecodeSubscribeReq(req.payload, &sreq)) {
                    sack.status = SimErrorCode::kInvalidArgument;
                    sack.error_message = "Malformed Subscribe request";
                } else if (!sess.config_loaded || !sess.app) {
                    sack.status = SimErrorCode::kInvalidState;
                    sack.error_message = "Config/Scene must be loaded before Subscribe";
                } else if (req.header.run_id != 0 && req.header.run_id != active_run) {
                    sack.status = SimErrorCode::kInvalidState;
                    sack.error_message = "Stale run_id in Subscribe";
                } else {
                    if (sreq.hil_mode) {
                        sess.hil_mode = true;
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
                        want_all = !sess.hil_mode;
                        want_cameras = sess.hil_mode;
                    }

                    // Build sensor config lookup for rates & camera geometry.
                    std::unordered_map<std::string, const SensorConfig*> cfg_map;
                    for (const auto& sc : sess.app->Config().sensors.sensors) {
                        cfg_map[sc.id] = &sc;
                    }

                    sess.subscribed_stream_ids.clear();
                    sess.sub_id_to_stream.clear();

                    const auto all_streams = sess.app->Streams().ListStreams();
                    for (const auto& sd : all_streams) {
                        if (sd.privileged_ground_truth && !sreq.include_ground_truth) {
                            continue;
                        }
                        const bool is_cam = (sd.output_kind == StreamOutputKind::kColor);
                        const bool match =
                            want_all ||
                            (want_cameras && is_cam) ||
                            (explicit_ids.count(sd.sensor_id) > 0) ||
                            (explicit_ids.count(sd.stream_name) > 0);
                        if (!match) continue;

                        uint64_t sub_id = sess.next_subscription_id++;
                        sess.subscribed_stream_ids.insert(sd.stream_id);
                        sess.sub_id_to_stream[sub_id] = sd.stream_id;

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
                            info.width = sc->width;
                            info.height = sc->height;
                            info.pixel_format = sc->pixel_format;
                        }
                        sack.streams.push_back(std::move(info));
                    }

                    if (sess.hil_catalog.IsFrozen()) {
                        sack.has_hil_catalog = true;
                        sack.hil_sync_group_id = sess.hil_catalog.sync_group_id;
                        sack.hil_config_version = sess.hil_catalog.config_version;
                        sack.hil_calibration_version = sess.hil_catalog.calibration_version;
                        sack.hil_strict_mode = sess.hil_catalog.strict_mode;
                        sack.hil_budget = sess.hil_catalog.budget;
                        sack.hil_streams = sess.hil_catalog.Streams();
                    }
                    sack.status = SimErrorCode::kOk;
                }

                transport->SendFrame(ipc::MakeFrame(WireMessageType::kSubscribeAck,
                                                    ipc::EncodeSubscribeAck(sack),
                                                    req_id, sack.run_id));
                break;
            }

            case WireMessageType::kUnsubscribe: {
                ByteReader r(req.payload);
                uint64_t sub_id = 0;
                if (r.ReadU64(&sub_id)) {
                    auto it = sess.sub_id_to_stream.find(sub_id);
                    if (it != sess.sub_id_to_stream.end()) {
                        sess.subscribed_stream_ids.erase(it->second);
                        sess.sub_id_to_stream.erase(it);
                    }
                }
                ipc::SubscribeAckMsg sack{};
                sack.status = SimErrorCode::kOk;
                sack.run_id = active_run;
                transport->SendFrame(ipc::MakeFrame(WireMessageType::kSubscribeAck,
                                                    ipc::EncodeSubscribeAck(sack),
                                                    req_id, sack.run_id));
                break;
            }

            case WireMessageType::kStepRequest: {
                ipc::StepReqMsg sreq{};
                ipc::StepRespMsg sresp{};
                sresp.run_id = active_run;
                sresp.request_id = req_id;

                if (!ipc::DecodeStepReq(req.payload, &sreq)) {
                    sresp.error = SimErrorCode::kInvalidArgument;
                    sresp.error_detail = "Malformed StepRequest";
                } else if (!sess.config_loaded || !sess.app) {
                    sresp.error = SimErrorCode::kInvalidState;
                    sresp.error_detail = "Config/Scene not loaded";
                } else if (req.header.run_id != 0 && req.header.run_id != active_run) {
                    sresp.error = SimErrorCode::kInvalidState;
                    sresp.error_detail = "Stale run_id rejected on StepRequest";
                } else {
                    if (sess.app->State() == LifecycleState::kReady) {
                        SimErrorCode start_rc = sess.app->Start();
                        if (start_rc != SimErrorCode::kOk) {
                            sresp.error = start_rc;
                            sresp.error_detail = sess.app->LastError();
                        }
                    }

                    if (sresp.error == SimErrorCode::kOk) {
                        AppStepSummary summary =
                            (sess.app->Config().run.time.mode == SteppingMode::kSynchronous)
                                ? sess.app->Step()
                                : sess.app->RunAutoInterval();

                        sresp.run_id = sess.app->RunBatch();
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

                        if (summary.code == SimErrorCode::kOk) {
                            ++sess.step_counter;
                            uint32_t sent_sample_count = 0;

                            if (sess.hil_mode) {
                                uint64_t gsent = 0;
                                SimErrorCode hrc = emit_hil_groups_for_step(summary, req_id, &gsent);
                                if (hrc != SimErrorCode::kOk) {
                                    session_done = true;
                                    break;
                                }
                                for (const auto& rec : summary.samples) {
                                    if (sess.subscribed_stream_ids.empty() ||
                                        sess.subscribed_stream_ids.count(rec.header.stream_id) > 0) {
                                        ++sent_sample_count;
                                    }
                                }
                            } else {
                                for (const auto& rec : summary.samples) {
                                    if (!sess.subscribed_stream_ids.empty() &&
                                        sess.subscribed_stream_ids.count(rec.header.stream_id) == 0) {
                                        continue;
                                    }
                                    SimErrorCode src = send_standard_sample(rec, req_id);
                                    if (src != SimErrorCode::kOk) {
                                        session_done = true;
                                        break;
                                    }
                                    ++sent_sample_count;
                                }
                                if (session_done) break;
                            }

                            sresp.delivered_samples = sent_sample_count;

                            // Build & send StepManifest
                            ipc::StepManifestMsg man{};
                            man.run_id = sresp.run_id;
                            man.request_id = req_id;
                            man.step_index = summary.step_index;
                            man.t_start = summary.t_start;
                            man.t_end = summary.t_end;
                            man.status = summary.code;
                            man.total_expected_samples = sent_sample_count;

                            std::map<uint32_t, ipc::StepManifestEntry> by_stream;
                            for (const auto& rec : summary.samples) {
                                if (!sess.subscribed_stream_ids.empty() &&
                                    sess.subscribed_stream_ids.count(rec.header.stream_id) == 0) {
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

                            transport->SendFrame(ipc::MakeFrame(WireMessageType::kStepManifest,
                                                                ipc::EncodeStepManifest(man),
                                                                req_id, sresp.run_id,
                                                                summary.t_end));
                        }
                    }
                }

                transport->SendFrame(ipc::MakeFrame(WireMessageType::kStepResponse,
                                                    ipc::EncodeStepResp(sresp),
                                                    req_id, sresp.run_id, sresp.t_end));
                break;
            }

            case WireMessageType::kBarrierAck: {
                ipc::BarrierAckMsg back{};
                if (ipc::DecodeBarrierAck(req.payload, &back) && sess.app) {
                    sess.app->Metrics().IncrementCounter("ipc.barrier_acks");
                }
                break;
            }

            case WireMessageType::kReleaseLease: {
                // Leases on server IoBridge are released upon publish; cross-process SHM
                // slots are reclaimed via ShmRingChannel::Pop. Track metric cleanly.
                if (sess.app) {
                    sess.app->Metrics().IncrementCounter("ipc.lease_releases");
                }
                break;
            }

            case WireMessageType::kVehicleCommand: {
                VehicleCommand cmd{};
                ipc::CommandAckMsg cack{};
                cack.run_id = active_run;

                if (!ipc::DecodeVehicleCommand(req.payload, &cmd)) {
                    cack.status = SimErrorCode::kInvalidArgument;
                    cack.command_status = CommandStatus::kRejected;
                    cack.detail = "Malformed VehicleCommand";
                } else if (!sess.config_loaded || !sess.app) {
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
                    if (cmd.run_batch == 0) cmd.run_batch = active_run;
                    if (!cmd.vehicle_id.IsValid()) cmd.vehicle_id = sess.app->EgoEntity();
                    CommandSubmitResult sr = sess.app->SubmitEgoControl(cmd);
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
                    }
                }

                transport->SendFrame(ipc::MakeFrame(WireMessageType::kCommandAck,
                                                    ipc::EncodeCommandAck(cack),
                                                    req_id, cack.run_id,
                                                    sess.app ? sess.app->Now() : RationalTime(0, 1)));
                break;
            }

            case WireMessageType::kDeliveryAck: {
                DeliveryAck dack{};
                ipc::DeliveryAckConfirmMsg conf{};
                conf.run_id = active_run;

                if (!ipc::DecodeDeliveryAck(req.payload, &dack)) {
                    conf.status = SimErrorCode::kInvalidArgument;
                    conf.reason = "Malformed DeliveryAck";
                } else if (dack.run_batch != active_run) {
                    conf.status = SimErrorCode::kInvalidState;
                    conf.frame_group_id = dack.key.frame_group_id;
                    conf.reason = "Stale run_batch in DeliveryAck";
                } else {
                    conf.frame_group_id = dack.key.frame_group_id;
                    const int64_t recv_ns = MonotonicNowNs();
                    if (sess.hil_monitor) {
                        sess.hil_monitor->RecordDeliveryAck(dack, recv_ns);
                        auto verdict = sess.hil_monitor->GetVerdict(dack.key.frame_group_id);
                        if (verdict.has_value()) {
                            conf.status = verdict->status;
                            conf.delivery_ok = verdict->delivery_ok;
                            conf.ack_ok = verdict->ack_ok;
                            conf.delivery_latency_ns = verdict->delivery_latency_ns;
                            conf.ack_latency_ns = verdict->ack_latency_ns;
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
                    if (sess.app) {
                        sess.app->Metrics().IncrementCounter("ipc.hil.delivery_acks");
                    }
                }

                transport->SendFrame(ipc::MakeControlFrame(
                    ipc::ControlOp::kDeliveryAckConfirm,
                    ipc::EncodeDeliveryAckConfirm(conf),
                    req_id, conf.run_id));
                break;
            }

            case WireMessageType::kHeartbeat: {
                transport->SendFrame(ipc::MakeFrame(
                    WireMessageType::kHeartbeat, {}, req_id, active_run,
                    sess.app ? sess.app->Now() : RationalTime(0, 1)));
                break;
            }

            case WireMessageType::kEventNotice: {
                ipc::ControlOp op = ipc::ControlOp::kInvalid;
                std::vector<uint8_t> body;
                if (!ipc::ParseControlFrame(req, &op, &body)) {
                    break;
                }

                auto send_lc_resp = [&](ipc::ControlOp resp_op, SimErrorCode code,
                                        const std::string& err_msg = "") {
                    ipc::LifecycleResp resp{};
                    resp.status = code;
                    resp.run_id = sess.app ? sess.app->RunBatch() : 0;
                    resp.lifecycle_state = sess.app ? sess.app->State() : LifecycleState::kCreated;
                    if (sess.config_loaded && sess.app) {
                        resp.ego_entity = sess.app->EgoEntity();
                        resp.scene = sess.app->Config().run.scene;
                        resp.active_backend = sess.app->ActiveBackend();
                    }
                    resp.error_message = err_msg;
                    transport->SendFrame(ipc::MakeControlFrame(
                        resp_op, ipc::EncodeLifecycleResp(resp), req_id, resp.run_id,
                        sess.app ? sess.app->Now() : RationalTime(0, 1)));
                };

                switch (op) {
                    case ipc::ControlOp::kLoadConfigReq: {
                        ipc::LoadConfigReq lreq{};
                        if (!ipc::DecodeLoadConfigReq(body, &lreq)) {
                            send_lc_resp(ipc::ControlOp::kLoadConfigResp,
                                         SimErrorCode::kInvalidArgument,
                                         "Malformed LoadConfig request");
                            break;
                        }
                        if (lreq.config_path.empty()) {
                            if (sess.config_loaded) {
                                send_lc_resp(ipc::ControlOp::kLoadConfigResp, SimErrorCode::kOk);
                            } else {
                                send_lc_resp(ipc::ControlOp::kLoadConfigResp,
                                             SimErrorCode::kInvalidArgument,
                                             "Empty config_path and no preloaded config");
                            }
                            break;
                        }

                        SimEngineAppOptions opts = config_.app_options;
                        if (!lreq.backend_override.empty()) {
                            opts.backend_override = lreq.backend_override;
                        }
                        if (lreq.render_scale > 0.0f) {
                            opts.render_scale = lreq.render_scale;
                        }
                        if (!lreq.mode_override.empty()) {
                            SteppingMode m{};
                            if (!ParseSteppingModeStr(lreq.mode_override, &m)) {
                                send_lc_resp(ipc::ControlOp::kLoadConfigResp,
                                             SimErrorCode::kInvalidArgument,
                                             "Invalid mode_override");
                                break;
                            }
                            opts.mode_override = m;
                        }

                        sess.app = std::make_unique<SimEngineApp>(opts);
                        ConfigLoadResult loaded = sess.app->LoadConfig(lreq.config_path);
                        if (!loaded.ok) {
                            sess.config_loaded = false;
                            SimErrorCode err_code = loaded.diagnostics.empty()
                                                        ? SimErrorCode::kInvalidArgument
                                                        : loaded.diagnostics.front().code;
                            std::string msg = loaded.diagnostics.empty()
                                                  ? sess.app->LastError()
                                                  : loaded.diagnostics.front().message;
                            send_lc_resp(ipc::ControlOp::kLoadConfigResp, err_code, msg);
                        } else {
                            sess.config_loaded = true;
                            sess.subscribed_stream_ids.clear();
                            sess.sub_id_to_stream.clear();
                            sess.step_counter = 0;
                            sess.RebuildHilCatalog();
                            send_lc_resp(ipc::ControlOp::kLoadConfigResp, SimErrorCode::kOk);
                        }
                        break;
                    }

                    case ipc::ControlOp::kStartReq: {
                        if (!sess.config_loaded || !sess.app) {
                            send_lc_resp(ipc::ControlOp::kStartResp,
                                         SimErrorCode::kInvalidState,
                                         "Config/Scene not loaded");
                            break;
                        }
                        SimErrorCode rc = sess.app->Start();
                        send_lc_resp(ipc::ControlOp::kStartResp, rc,
                                     rc == SimErrorCode::kOk ? "" : sess.app->LastError());
                        break;
                    }

                    case ipc::ControlOp::kPauseReq: {
                        SimErrorCode rc = sess.app ? sess.app->Pause() : SimErrorCode::kInvalidState;
                        send_lc_resp(ipc::ControlOp::kPauseResp, rc);
                        break;
                    }

                    case ipc::ControlOp::kResumeReq: {
                        SimErrorCode rc = sess.app ? sess.app->Resume() : SimErrorCode::kInvalidState;
                        send_lc_resp(ipc::ControlOp::kResumeResp, rc);
                        break;
                    }

                    case ipc::ControlOp::kStopReq: {
                        SimErrorCode rc = sess.app ? sess.app->Stop() : SimErrorCode::kOk;
                        send_lc_resp(ipc::ControlOp::kStopResp, rc);
                        break;
                    }

                    case ipc::ControlOp::kResetReq: {
                        if (!sess.config_loaded || !sess.app) {
                            send_lc_resp(ipc::ControlOp::kResetResp,
                                         SimErrorCode::kInvalidState,
                                         "Config/Scene not loaded");
                            break;
                        }
                        SimErrorCode rc = sess.app->Reset();
                        if (rc == SimErrorCode::kOk) {
                            sess.step_counter = 0;
                            sess.RebuildHilCatalog();
                        }
                        send_lc_resp(ipc::ControlOp::kResetResp, rc,
                                     rc == SimErrorCode::kOk ? "" : sess.app->LastError());
                        break;
                    }

                    case ipc::ControlOp::kStreamHilReq: {
                        ipc::StreamHilReqMsg hreq{};
                        ipc::StreamHilRespMsg hresp{};
                        hresp.run_id = active_run;
                        if (!ipc::DecodeStreamHilReq(body, &hreq)) {
                            hresp.status = SimErrorCode::kInvalidArgument;
                            hresp.error_detail = "Malformed StreamHilReq";
                        } else if (!sess.config_loaded || !sess.app) {
                            hresp.status = SimErrorCode::kInvalidState;
                            hresp.error_detail = "Config/Scene not loaded";
                        } else if (req.header.run_id != 0 && req.header.run_id != active_run) {
                            hresp.status = SimErrorCode::kInvalidState;
                            hresp.error_detail = "Stale run_id in StreamHilReq";
                        } else {
                            if (sess.app->State() == LifecycleState::kReady) {
                                sess.app->Start();
                            }
                            sess.hil_mode = true;
                            for (uint32_t i = 0; i < hreq.num_steps; ++i) {
                                int64_t step_t0 = MonotonicNowNs();
                                AppStepSummary summary =
                                    (sess.app->Config().run.time.mode == SteppingMode::kSynchronous)
                                        ? sess.app->Step()
                                        : sess.app->RunAutoInterval();
                                if (summary.code != SimErrorCode::kOk) {
                                    hresp.status = summary.code;
                                    hresp.error_detail = summary.error;
                                    break;
                                }
                                uint64_t gsent = 0;
                                SimErrorCode erc = emit_hil_groups_for_step(summary, req_id, &gsent);
                                if (erc != SimErrorCode::kOk) {
                                    hresp.status = erc;
                                    session_done = true;
                                    break;
                                }
                                // Send per-step delimiter so receiver flushes all DeliveryAcks
                                // for this step cleanly without interleaving fragments.
                                ipc::StepRespMsg delim{};
                                delim.run_id = sess.app->RunBatch();
                                delim.request_id = req_id;
                                delim.step_index = summary.step_index;
                                delim.t_start = summary.t_start;
                                delim.t_end = summary.t_end;
                                delim.error = SimErrorCode::kOk;
                                delim.delivered_samples = static_cast<uint32_t>(gsent);
                                if (transport->SendFrame(ipc::MakeFrame(
                                        WireMessageType::kStepResponse,
                                        ipc::EncodeStepResp(delim),
                                        req_id, delim.run_id, summary.t_end)) !=
                                    SimErrorCode::kOk) {
                                    session_done = true;
                                    break;
                                }
                                // Receive and confirm DeliveryAcks for groups emitted in this step
                                // immediately so ack_deadline_ns is met during real-time streaming.
                                for (uint64_t g = 0; g < gsent; ++g) {
                                    WireFrame ack_frame{};
                                    SimErrorCode arc = transport->RecvFrame(&ack_frame, 5000);
                                    if (arc != SimErrorCode::kOk ||
                                        ack_frame.header.msg_type != WireMessageType::kDeliveryAck) {
                                        hresp.status = (arc == SimErrorCode::kOk)
                                                           ? SimErrorCode::kInvalidArgument
                                                           : arc;
                                        hresp.error_detail = "Missing DeliveryAck during HIL stream";
                                        session_done = true;
                                        break;
                                    }
                                    DeliveryAck dack{};
                                    ipc::DeliveryAckConfirmMsg conf{};
                                    conf.run_id = sess.app->RunBatch();
                                    if (!ipc::DecodeDeliveryAck(ack_frame.payload, &dack)) {
                                        conf.status = SimErrorCode::kInvalidArgument;
                                        conf.reason = "Malformed DeliveryAck";
                                    } else {
                                        conf.frame_group_id = dack.key.frame_group_id;
                                        const int64_t recv_ns = MonotonicNowNs();
                                        if (sess.hil_monitor) {
                                            sess.hil_monitor->RecordDeliveryAck(dack, recv_ns);
                                            auto verdict = sess.hil_monitor->GetVerdict(
                                                dack.key.frame_group_id);
                                            if (verdict.has_value()) {
                                                conf.status = verdict->status;
                                                conf.delivery_ok = verdict->delivery_ok;
                                                conf.ack_ok = verdict->ack_ok;
                                                conf.delivery_latency_ns =
                                                    verdict->delivery_latency_ns;
                                                conf.ack_latency_ns = verdict->ack_latency_ns;
                                                conf.reason = verdict->reason;
                                            }
                                        }
                                        total_delivery_acks_.fetch_add(1, std::memory_order_acq_rel);
                                    }
                                    transport->SendFrame(ipc::MakeControlFrame(
                                        ipc::ControlOp::kDeliveryAckConfirm,
                                        ipc::EncodeDeliveryAckConfirm(conf),
                                        ack_frame.header.request_id, conf.run_id));
                                }
                                if (session_done) break;
                                ++hresp.steps_executed;
                                hresp.groups_sent += gsent;
                                if (hreq.realtime_pace) {
                                    int64_t dur_ns = (summary.t_end - summary.t_start).ToNanosecondsFloor();
                                    if (dur_ns > 0) {
                                        SleepUntilMonotonicNs(step_t0 + dur_ns);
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
                        if (sess.app && (sess.app->State() == LifecycleState::kRunning ||
                                         sess.app->State() == LifecycleState::kPaused ||
                                         sess.app->State() == LifecycleState::kReady)) {
                            sess.app->Stop();
                        }
                        send_lc_resp(ipc::ControlOp::kDisconnectResp, SimErrorCode::kOk);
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

    if (sess.app && (sess.app->State() == LifecycleState::kRunning ||
                     sess.app->State() == LifecycleState::kPaused)) {
        sess.app->Stop();
    }
    sess.shm.Close();
    transport->Close();
}

}  // namespace app
}  // namespace gs
