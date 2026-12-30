#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "app/ipc_protocol.hpp"
#include "interfaces/hil/hil_pipeline.hpp"
#include "interfaces/shared_memory/buffer_lease_pool.hpp"

namespace {

void PrintUsage(const char* prog) {
    std::cout << "Usage: " << prog << " (--uds <path> | --tcp <host:port>) [options]\n"
              << "\n"
              << "Standalone C++17 HIL Multi-Camera Frame-Group Receiver Bench (zero GPU deps).\n"
              << "Options:\n"
              << "  --uds <socket_path>          Connect via Linux AF_UNIX socket\n"
              << "  --tcp <host:port>            Connect via TCP endpoint (e.g. 127.0.0.1:9000)\n"
              << "  --config <path>              Load run.yaml on server before streaming\n"
              << "  --steps <N>                  Number of simulation steps to stream (default: 3)\n"
              << "  --realtime                   Use server-pushed HIL streaming mode\n"
              << "  --prefer-shm                 Use local POSIX SHM zero-copy ring over UDS\n"
              << "  --connect-timeout-ms <ms>    Connection retry timeout (default: 5000)\n"
              << "  --help                       Show this help message\n";
}

bool DecodeHilShmFrame(const std::vector<uint8_t>& buf,
                       gs::HilFrameFragment* meta_out,
                       uint64_t* shm_seq_out) {
    if (!meta_out || !shm_seq_out) return false;
    gs::ByteReader r(buf);
    uint8_t kind = 0;
    uint8_t pf = 0;
    uint8_t valid = 0;
    if (!r.ReadU8(&kind) || kind != gs::kWireSampleKindHilShmFrame) return false;
    if (!r.ReadU64(&meta_out->key.run_batch) ||
        !r.ReadU32(&meta_out->key.sync_group_id) ||
        !r.ReadU64(&meta_out->key.frame_group_id) ||
        !r.ReadRationalTime(&meta_out->key.sample_time) ||
        !r.ReadString(&meta_out->camera_id) ||
        !r.ReadU32(&meta_out->stream_id) ||
        !r.ReadU64(&meta_out->sample_id) ||
        !r.ReadU64(&meta_out->stream_seq) ||
        !r.ReadU32(&meta_out->pacing_version) ||
        !r.ReadU32(&meta_out->config_version) ||
        !r.ReadU32(&meta_out->calibration_version) ||
        !r.ReadU64(&meta_out->snapshot_id) ||
        !r.ReadU8(&pf) ||
        !r.ReadU32(&meta_out->width) ||
        !r.ReadU32(&meta_out->height) ||
        !r.ReadU32(&meta_out->stride_bytes) ||
        !r.ReadU32(&meta_out->total_bytes) ||
        !r.ReadU32(&meta_out->stream_checksum) ||
        !r.ReadU8(&valid) ||
        !r.ReadU64(shm_seq_out)) {
        return false;
    }
    meta_out->pixel_format = static_cast<gs::PixelFormat>(pf);
    meta_out->fragment_offset = 0;
    meta_out->fragment_length = meta_out->total_bytes;
    meta_out->sample_valid = (valid != 0u);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::string uds_path;
    std::string tcp_spec;
    std::string config_path;
    uint32_t num_steps = 3;
    bool realtime_stream = false;
    bool prefer_shm = false;
    int connect_timeout_ms = 5000;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto require_val = [&](const std::string& flag) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Error: missing value for " << flag << "\n";
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            PrintUsage(argv[0]);
            return 0;
        } else if (arg == "--uds") {
            const char* v = require_val(arg);
            if (!v) return 2;
            uds_path = v;
        } else if (arg == "--tcp") {
            const char* v = require_val(arg);
            if (!v) return 2;
            tcp_spec = v;
        } else if (arg == "--config") {
            const char* v = require_val(arg);
            if (!v) return 2;
            config_path = v;
        } else if (arg == "--steps") {
            const char* v = require_val(arg);
            if (!v) return 2;
            long n = std::strtol(v, nullptr, 10);
            if (n <= 0) {
                std::cerr << "Error: --steps must be positive\n";
                return 2;
            }
            num_steps = static_cast<uint32_t>(n);
        } else if (arg == "--realtime") {
            realtime_stream = true;
        } else if (arg == "--prefer-shm") {
            prefer_shm = true;
        } else if (arg == "--connect-timeout-ms") {
            const char* v = require_val(arg);
            if (!v) return 2;
            connect_timeout_ms = static_cast<int>(std::strtol(v, nullptr, 10));
            if (connect_timeout_ms <= 0) connect_timeout_ms = 5000;
        } else {
            std::cerr << "Error: unknown argument: " << arg << "\n";
            PrintUsage(argv[0]);
            return 2;
        }
    }

    if (uds_path.empty() == tcp_spec.empty()) {
        std::cerr << "Error: specify exactly one of --uds <path> or --tcp <host:port>\n";
        PrintUsage(argv[0]);
        return 2;
    }

    std::unique_ptr<gs::SocketWireTransport> conn;
    const bool using_uds = !uds_path.empty();
    if (using_uds) {
        conn = gs::ipc::ConnectUdsWithRetry(uds_path, connect_timeout_ms);
    } else {
        std::string host;
        uint16_t port = 0;
        if (!gs::ipc::ParseTcpEndpoint(tcp_spec, &host, &port)) {
            std::cerr << "Error: invalid --tcp endpoint '" << tcp_spec << "'\n";
            return 2;
        }
        conn = gs::ipc::ConnectTcpWithRetry(host, port, connect_timeout_ms);
    }

    if (!conn) {
        std::cerr << "[gs_sim_hil_receiver] Failed to connect to server\n";
        return 1;
    }

    uint64_t next_req_id = 1;

    // 1. Handshake in HIL mode
    gs::ipc::ConnectReq creq{};
    creq.client_name = "gs_sim_hil_receiver";
    creq.protocol_version = gs::kWireProtocolVersion;
    creq.requested_roles = static_cast<uint32_t>(gs::ClientRole::kAdvancingClient);
    creq.prefer_shm = using_uds && prefer_shm;
    creq.hil_mode = true;

    if (conn->SendFrame(gs::ipc::MakeFrame(gs::WireMessageType::kConnect,
                                           gs::ipc::EncodeConnectReq(creq),
                                           next_req_id++)) != gs::SimErrorCode::kOk) {
        std::cerr << "[gs_sim_hil_receiver] Failed to send Connect\n";
        return 1;
    }

    gs::WireFrame resp_frame{};
    gs::ipc::ConnectAck cack{};
    if (conn->RecvFrame(&resp_frame, 5000) != gs::SimErrorCode::kOk ||
        resp_frame.header.msg_type != gs::WireMessageType::kConnectAck ||
        !gs::ipc::DecodeConnectAck(resp_frame.payload, &cack) ||
        cack.status != gs::SimErrorCode::kOk) {
        std::cerr << "[gs_sim_hil_receiver] Connect failed: " << cack.error_message << "\n";
        return 1;
    }
    gs::RunBatchId run_id = cack.run_id;

    gs::ShmRingChannel shm_ring;
    bool shm_attached = false;
    if (cack.supports_shm && !cack.shm_name.empty()) {
        if (shm_ring.Open(cack.shm_name) == gs::SimErrorCode::kOk) {
            shm_attached = true;
        } else {
            std::cerr << "[gs_sim_hil_receiver] Failed to open SHM ring " << cack.shm_name << "\n";
            return 1;
        }
    }

    // 2. Optional LoadConfig
    if (!config_path.empty()) {
        gs::ipc::LoadConfigReq lreq{};
        lreq.config_path = config_path;
        if (conn->SendFrame(gs::ipc::MakeControlFrame(
                gs::ipc::ControlOp::kLoadConfigReq, gs::ipc::EncodeLoadConfigReq(lreq),
                next_req_id++, run_id)) != gs::SimErrorCode::kOk) {
            std::cerr << "[gs_sim_hil_receiver] Failed to send LoadConfig\n";
            return 1;
        }
        gs::ipc::ControlOp op = gs::ipc::ControlOp::kInvalid;
        std::vector<uint8_t> body;
        gs::ipc::LifecycleResp lresp{};
        if (conn->RecvFrame(&resp_frame, 10000) != gs::SimErrorCode::kOk ||
            !gs::ipc::ParseControlFrame(resp_frame, &op, &body) ||
            op != gs::ipc::ControlOp::kLoadConfigResp ||
            !gs::ipc::DecodeLifecycleResp(body, &lresp) ||
            lresp.status != gs::SimErrorCode::kOk ||
            lresp.lifecycle_state != gs::LifecycleState::kReady) {
            std::cerr << "[gs_sim_hil_receiver] LoadConfig failed: " << lresp.error_message << "\n";
            return 1;
        }
        run_id = lresp.run_id;
    }

    // 3. Subscribe to camera streams in HIL mode & receive frozen HilStreamCatalog
    gs::ipc::SubscribeReq sub_req{};
    sub_req.sensor_ids = {"cameras"};
    sub_req.hil_mode = true;
    if (conn->SendFrame(gs::ipc::MakeFrame(gs::WireMessageType::kSubscribe,
                                           gs::ipc::EncodeSubscribeReq(sub_req),
                                           next_req_id++, run_id)) != gs::SimErrorCode::kOk) {
        std::cerr << "[gs_sim_hil_receiver] Failed to send Subscribe\n";
        return 1;
    }
    gs::ipc::SubscribeAckMsg sub_ack{};
    if (conn->RecvFrame(&resp_frame, 5000) != gs::SimErrorCode::kOk ||
        resp_frame.header.msg_type != gs::WireMessageType::kSubscribeAck ||
        !gs::ipc::DecodeSubscribeAck(resp_frame.payload, &sub_ack) ||
        sub_ack.status != gs::SimErrorCode::kOk ||
        !sub_ack.has_hil_catalog || sub_ack.hil_streams.empty()) {
        std::cerr << "[gs_sim_hil_receiver] Subscribe / HIL catalog failed: "
                  << sub_ack.error_message << "\n";
        return 1;
    }

    gs::HilStreamCatalog catalog{};
    catalog.run_batch = sub_ack.run_id;
    catalog.sync_group_id = sub_ack.hil_sync_group_id;
    catalog.config_version = sub_ack.hil_config_version;
    catalog.calibration_version = sub_ack.hil_calibration_version;
    catalog.strict_mode = sub_ack.hil_strict_mode;
    catalog.budget = sub_ack.hil_budget;
    for (const auto& hs : sub_ack.hil_streams) {
        if (catalog.AddStream(hs) != gs::SimErrorCode::kOk) {
            std::cerr << "[gs_sim_hil_receiver] Failed to add HIL stream " << hs.camera_id << "\n";
            return 1;
        }
    }
    if (catalog.Freeze() != gs::SimErrorCode::kOk) {
        std::cerr << "[gs_sim_hil_receiver] Failed to freeze HilStreamCatalog\n";
        return 1;
    }

    gs::HilFrameAssembler assembler(catalog, 64);
    gs::HilDeadlineMonitor monitor(catalog);
    gs::PtpClockStatus ptp{};
    ptp.mapping_version = 1;
    ptp.offset_ns = 0;
    if (catalog.strict_mode && !sub_ack.hil_ptp_simulated_local) {
        ptp.locked = sub_ack.hil_ptp_hardware_locked;
        ptp.error_bound_ns =
            ptp.locked ? 0 : (catalog.budget.max_ptp_error_bound_ns + 1);
    } else {
        ptp.locked = true;
        ptp.error_bound_ns = 0;
    }
    assembler.SetPtpStatus(ptp);
    monitor.SetPtpStatus(ptp);

    const char* ptp_mode_str =
        sub_ack.hil_ptp_hardware_locked
            ? "hardware-locked"
            : (sub_ack.hil_ptp_simulated_local ? "simulated-local" : "unlocked");
    std::cout << "[gs_sim_hil_receiver] Frozen HIL catalog: run_id=" << catalog.run_batch
              << " cameras=" << catalog.Streams().size()
              << " strict=" << (catalog.strict_mode ? "true" : "false")
              << " ptp=" << ptp_mode_str
              << " transport=" << (using_uds ? (shm_attached ? "UDS+SHM" : "UDS") : "TCP") << "\n";

    // 4. Start Simulation
    if (conn->SendFrame(gs::ipc::MakeControlFrame(
            gs::ipc::ControlOp::kStartReq, {}, next_req_id++, run_id)) != gs::SimErrorCode::kOk) {
        std::cerr << "[gs_sim_hil_receiver] Failed to send Start\n";
        return 1;
    }
    {
        gs::ipc::ControlOp op = gs::ipc::ControlOp::kInvalid;
        std::vector<uint8_t> body;
        gs::ipc::LifecycleResp sresp{};
        if (conn->RecvFrame(&resp_frame, 5000) != gs::SimErrorCode::kOk ||
            !gs::ipc::ParseControlFrame(resp_frame, &op, &body) ||
            op != gs::ipc::ControlOp::kStartResp ||
            !gs::ipc::DecodeLifecycleResp(body, &sresp) ||
            sresp.status != gs::SimErrorCode::kOk) {
            std::cerr << "[gs_sim_hil_receiver] Start failed: " << sresp.error_message << "\n";
            return 1;
        }
    }

    // Tracking counters for HIL bench report.
    uint64_t expected_groups = 0;
    uint64_t assembled_groups = 0;
    uint64_t multi_cam_groups = 0;
    uint64_t torn_or_mixed_groups = 0;
    uint64_t fragments_ingested = 0;
    uint64_t shm_frames_ingested = 0;
    uint64_t delivery_acks_sent = 0;
    uint64_t delivery_acks_confirmed = 0;
    uint64_t pending_ack_confirms = 0;
    uint64_t server_deadline_misses = 0;
    std::vector<double> e2e_latencies_ms;
    std::unordered_map<uint64_t, gs::DeliveryAck> inflight_acks;

    auto handle_ack_confirm = [&](const std::vector<uint8_t>& cbody) -> bool {
        gs::ipc::DeliveryAckConfirmMsg conf{};
        if (!gs::ipc::DecodeDeliveryAckConfirm(cbody, &conf)) {
            std::cerr << "[gs_sim_hil_receiver] Failed to decode DeliveryAckConfirm\n";
            return false;
        }
        auto it = inflight_acks.find(conf.frame_group_id);
        if (it != inflight_acks.end()) {
            monitor.RecordDeliveryAck(it->second, gs::MonotonicNowNs());
            inflight_acks.erase(it);
        }
        if (pending_ack_confirms > 0) {
            --pending_ack_confirms;
        }
        if (conf.status == gs::SimErrorCode::kOk && conf.delivery_ok && conf.ack_ok) {
            ++delivery_acks_confirmed;
        } else {
            ++server_deadline_misses;
        }
        return true;
    };

    // Immediately dispatch DeliveryAck upon FrameGroup completion (without blocking mid-step)
    // and recycle completed group buffers back to the slab pool.
    auto drain_assembler = [&]() -> bool {
        auto groups = assembler.TakeDeliveredGroups();
        for (auto& g : groups) {
            ++assembled_groups;
            const uint32_t expected_streams = gs::ipc::PopCount64(g.due_stream_bitmap);
            bool torn = (g.key.run_batch != run_id) ||
                        (g.streams.size() != expected_streams);
            uint64_t observed_bits = 0;
            for (const auto& kv : g.streams) {
                const auto* sp = catalog.FindByStreamId(kv.first);
                if (!sp || kv.second.data.empty()) {
                    torn = true;
                } else {
                    observed_bits |= (1ULL << sp->bit_index);
                }
            }
            if (observed_bits != g.due_stream_bitmap) {
                torn = true;
            }
            if (torn) {
                ++torn_or_mixed_groups;
            }
            if (g.streams.size() >= 2) {
                ++multi_cam_groups;
            }

            const double lat_ms =
                static_cast<double>(g.available_wall_ns - g.release_wall_ns) / 1e6;
            e2e_latencies_ms.push_back(lat_ms >= 0.0 ? lat_ms : 0.0);

            std::cout << "  [FrameGroup #" << g.key.frame_group_id
                      << "] t=" << g.key.sample_time.ToString()
                      << " streams=" << g.streams.size()
                      << " bitmap=0x" << std::hex << g.due_stream_bitmap << std::dec
                      << " e2e_latency=" << std::fixed << std::setprecision(3) << lat_ms << " ms"
                      << " torn=" << (torn ? "YES" : "no") << "\n";

            // Return stream buffers to the assembler's pre-allocated slab pool for reuse.
            assembler.RecycleFrameGroup(std::move(g));
        }

        auto new_acks = assembler.TakeDeliveryAcks();
        for (auto& ack : new_acks) {
            if (conn->SendFrame(gs::ipc::MakeFrame(gs::WireMessageType::kDeliveryAck,
                                                   gs::ipc::EncodeDeliveryAck(ack),
                                                   next_req_id++, run_id,
                                                   ack.key.sample_time)) != gs::SimErrorCode::kOk) {
                std::cerr << "[gs_sim_hil_receiver] Failed to send immediate DeliveryAck\n";
                return false;
            }
            ++delivery_acks_sent;
            ++pending_ack_confirms;
            inflight_acks[ack.key.frame_group_id] = std::move(ack);
        }
        return true;
    };

    auto drain_ack_confirms = [&]() -> bool {
        while (pending_ack_confirms > 0) {
            gs::WireFrame cframe{};
            gs::ipc::ControlOp cop = gs::ipc::ControlOp::kInvalid;
            std::vector<uint8_t> cbody;
            if (conn->RecvFrame(&cframe, 5000) != gs::SimErrorCode::kOk ||
                !gs::ipc::ParseControlFrame(cframe, &cop, &cbody) ||
                cop != gs::ipc::ControlOp::kDeliveryAckConfirm) {
                std::cerr << "[gs_sim_hil_receiver] Failed to receive DeliveryAckConfirm\n";
                return false;
            }
            if (!handle_ack_confirm(cbody)) return false;
        }
        return true;
    };

    auto process_incoming_hil_frame = [&](const gs::WireFrame& frame) -> bool {
        if (frame.header.msg_type == gs::WireMessageType::kPacingUpdate) {
            gs::WirePacingUpdateMsg pmsg{};
            if (!gs::DecodePacingUpdateMsg(frame.payload, &pmsg)) return false;
            gs::PacingUpdate upd{};
            upd.run_batch = pmsg.run_batch;
            upd.pacing_version = pmsg.pacing_version;
            upd.first_affected_unreleased_group_id = pmsg.first_affected_unreleased_group_id;
            upd.cumulative_offset_ns = pmsg.cumulative_offset_ns;
            assembler.ApplyPacingUpdate(upd);
            monitor.ApplyPacingUpdate(upd);
            return true;
        }
        if (frame.header.msg_type == gs::WireMessageType::kEventNotice) {
            gs::ipc::ControlOp op = gs::ipc::ControlOp::kInvalid;
            std::vector<uint8_t> body;
            if (!gs::ipc::ParseControlFrame(frame, &op, &body)) return false;
            if (op == gs::ipc::ControlOp::kHilGroupManifest) {
                gs::FrameGroupManifest man{};
                if (!gs::ipc::DecodeHilGroupManifest(body, &man)) return false;
                if (assembler.RegisterExpectedGroup(man) != gs::SimErrorCode::kOk) return false;
                assembler.MarkGroupReleased(man.key.frame_group_id, man.release_wall_ns);
                monitor.RecordGroupScheduled(man);
                monitor.MarkGroupReleased(man.key.frame_group_id);
                ++expected_groups;
                return true;
            }
            if (op == gs::ipc::ControlOp::kDeliveryAckConfirm) {
                return handle_ack_confirm(body);
            }
            return true;
        }
        if (frame.header.msg_type == gs::WireMessageType::kSensorSample) {
            if (!frame.payload.empty() && frame.payload[0] == gs::kWireSampleKindHilShmFrame) {
                gs::HilFrameFragment meta{};
                uint64_t shm_seq = 0;
                if (!DecodeHilShmFrame(frame.payload, &meta, &shm_seq) || !shm_attached) {
                    std::cerr << "[gs_sim_hil_receiver] Invalid SHM HIL frame or SHM not open\n";
                    return false;
                }
                gs::ShmSpan span{};
                if (shm_ring.Peek(&span) != gs::SimErrorCode::kOk) {
                    std::cerr << "[gs_sim_hil_receiver] SHM Peek failed for seq " << shm_seq << "\n";
                    return false;
                }
                gs::SimErrorCode irc = assembler.IngestFragmentView(
                    meta, span.data, span.size, gs::MonotonicNowNs());
                shm_ring.Release(span);
                if (irc != gs::SimErrorCode::kOk) {
                    std::cerr << "[gs_sim_hil_receiver] IngestFragmentView(SHM) failed: "
                              << gs::SimErrorCodeToString(irc) << "\n";
                    return false;
                }
                ++fragments_ingested;
                ++shm_frames_ingested;
                return drain_assembler();
            }

            gs::ipc::WireSampleKind kind{};
            if (gs::ipc::PeekWireSampleKind(frame.payload, &kind) &&
                kind == gs::ipc::WireSampleKind::kHilFragment) {
                gs::HilFrameFragment frag{};
                if (!gs::ipc::DecodeHilFragment(frame.payload, &frag)) return false;
                gs::SimErrorCode irc = assembler.IngestFragment(frag, gs::MonotonicNowNs());
                if (irc != gs::SimErrorCode::kOk) {
                    std::cerr << "[gs_sim_hil_receiver] IngestFragment failed: "
                              << gs::SimErrorCodeToString(irc) << "\n";
                    return false;
                }
                ++fragments_ingested;
                return drain_assembler();
            }
            return true;
        }
        return true;
    };

    // 5. Receive HIL streams across steps
    if (realtime_stream) {
        gs::ipc::StreamHilReqMsg hreq{};
        hreq.num_steps = num_steps;
        hreq.realtime_pace = true;
        if (conn->SendFrame(gs::ipc::MakeControlFrame(
                gs::ipc::ControlOp::kStreamHilReq, gs::ipc::EncodeStreamHilReq(hreq),
                next_req_id++, run_id)) != gs::SimErrorCode::kOk) {
            std::cerr << "[gs_sim_hil_receiver] Failed to send StreamHilReq\n";
            return 1;
        }
        bool stream_done = false;
        while (!stream_done) {
            gs::WireFrame frame{};
            if (conn->RecvFrame(&frame, 10000) != gs::SimErrorCode::kOk) {
                std::cerr << "[gs_sim_hil_receiver] Receive error during HIL stream\n";
                return 1;
            }
            if (frame.header.msg_type == gs::WireMessageType::kEventNotice) {
                gs::ipc::ControlOp op = gs::ipc::ControlOp::kInvalid;
                std::vector<uint8_t> body;
                if (gs::ipc::ParseControlFrame(frame, &op, &body) &&
                    op == gs::ipc::ControlOp::kStreamHilResp) {
                    gs::ipc::StreamHilRespMsg sresp{};
                    if (!gs::ipc::DecodeStreamHilResp(body, &sresp) ||
                        sresp.status != gs::SimErrorCode::kOk) {
                        std::cerr << "[gs_sim_hil_receiver] StreamHil failed: "
                                  << sresp.error_detail << "\n";
                        return 1;
                    }
                    stream_done = true;
                    continue;
                }
            }
            if (frame.header.msg_type == gs::WireMessageType::kStepResponse) {
                if (!drain_ack_confirms()) return 1;
                continue;
            }
            if (!process_incoming_hil_frame(frame)) {
                return 1;
            }
        }
        if (!drain_ack_confirms()) return 1;
    } else {
        for (uint32_t step = 1; step <= num_steps; ++step) {
            const uint64_t step_req_id = next_req_id++;
            gs::ipc::StepReqMsg sreq{};
            sreq.expected_step = step;
            sreq.step_timeout_ms = 5000;
            if (conn->SendFrame(gs::ipc::MakeFrame(gs::WireMessageType::kStepRequest,
                                                   gs::ipc::EncodeStepReq(sreq),
                                                   step_req_id, run_id)) != gs::SimErrorCode::kOk) {
                std::cerr << "[gs_sim_hil_receiver] Failed to send StepRequest\n";
                return 1;
            }

            bool got_step_resp = false;
            gs::ipc::StepRespMsg sresp{};
            while (!got_step_resp) {
                gs::WireFrame frame{};
                if (conn->RecvFrame(&frame, 10000) != gs::SimErrorCode::kOk) {
                    std::cerr << "[gs_sim_hil_receiver] Receive error on step " << step << "\n";
                    return 1;
                }
                if (frame.header.msg_type == gs::WireMessageType::kStepResponse) {
                    if (!gs::ipc::DecodeStepResp(frame.payload, &sresp)) {
                        std::cerr << "[gs_sim_hil_receiver] Failed to decode StepResponse\n";
                        return 1;
                    }
                    got_step_resp = true;
                } else if (frame.header.msg_type == gs::WireMessageType::kStepManifest) {
                    // Manifest handled cleanly; HIL assembly is driven by FrameGroupManifest.
                } else {
                    if (!process_incoming_hil_frame(frame)) {
                        return 1;
                    }
                }
            }

            if (sresp.error != gs::SimErrorCode::kOk) {
                std::cerr << "[gs_sim_hil_receiver] Step " << step << " error: "
                          << gs::SimErrorCodeToString(sresp.error) << "\n";
                return 1;
            }

            // Collect DeliveryAckConfirm frames for the DeliveryAcks already dispatched immediately.
            if (!drain_ack_confirms()) return 1;
        }
    }

    assembler.CheckTimeouts(gs::MonotonicNowNs());
    if (!drain_assembler()) return 1;
    if (!drain_ack_confirms()) return 1;

    // 6. Stop & Disconnect cleanly
    conn->SendFrame(gs::ipc::MakeControlFrame(
        gs::ipc::ControlOp::kStopReq, {}, next_req_id++, run_id));
    conn->RecvFrame(&resp_frame, 5000);

    conn->SendFrame(gs::ipc::MakeControlFrame(
        gs::ipc::ControlOp::kDisconnectReq, {}, next_req_id++, run_id));
    conn->RecvFrame(&resp_frame, 5000);
    shm_ring.Close();
    conn->Close();

    const gs::HilDeadlineSummary dsum = monitor.GetSummary();
    const gs::ipc::LatencyStats lstats = gs::ipc::ComputeLatencyStats(e2e_latencies_ms);
    const double completeness_pct =
        expected_groups > 0
            ? (100.0 * static_cast<double>(assembled_groups) / static_cast<double>(expected_groups))
            : 0.0;
    const uint64_t total_deadline_misses =
        dsum.delivery_misses + dsum.ack_timeouts + server_deadline_misses;

    std::cout << "[gs_sim_hil_receiver] Summary:\n"
              << "  expected_groups=" << expected_groups
              << " assembled_groups=" << assembled_groups
              << " multi_cam_groups=" << multi_cam_groups
              << " fragments=" << fragments_ingested
              << " shm_frames=" << shm_frames_ingested
              << " pool_hits=" << assembler.BufferPoolHits() << "\n"
              << std::fixed << std::setprecision(1)
              << "  completeness=" << completeness_pct << "%"
              << " torn_groups=" << torn_or_mixed_groups
              << " delivery_acks_sent=" << delivery_acks_sent
              << " delivery_acks_confirmed=" << delivery_acks_confirmed
              << " deadline_misses=" << total_deadline_misses << "\n"
              << std::setprecision(3)
              << "  latency_ms: P50=" << lstats.p50_ms
              << " P95=" << lstats.p95_ms
              << " P99=" << lstats.p99_ms
              << " Max=" << lstats.max_ms << "\n";

    if (expected_groups == 0 || assembled_groups != expected_groups ||
        torn_or_mixed_groups != 0 || delivery_acks_confirmed != expected_groups) {
        std::cerr << "[gs_sim_hil_receiver] Verification failed!\n";
        return 1;
    }
    return 0;
}
