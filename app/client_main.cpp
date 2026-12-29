#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "app/ipc_protocol.hpp"

namespace {

void PrintUsage(const char* prog) {
    std::cout << "Usage: " << prog << " (--uds <path> | --tcp <host:port>) [options]\n"
              << "\n"
              << "Standalone C++17 gs-sim IPC client (zero Vulkan/GPU dependencies).\n"
              << "Options:\n"
              << "  --uds <socket_path>          Connect via Linux AF_UNIX socket\n"
              << "  --tcp <host:port>            Connect via TCP endpoint (e.g. 127.0.0.1:9000)\n"
              << "  --config <path>              Load run.yaml on server before stepping\n"
              << "  --steps <N>                  Number of synchronous steps to execute (default: 3)\n"
              << "  --brake <0..1>               Submit closed-loop longitudinal brake command on step 2\n"
              << "  --steer <rad>                Submit closed-loop steering wheel command on step 2\n"
              << "  --no-shm                     Disable POSIX shared memory ring even over UDS\n"
              << "  --connect-timeout-ms <ms>    Connection retry timeout (default: 5000)\n"
              << "  --help                       Show this help message\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string uds_path;
    std::string tcp_spec;
    std::string config_path;
    uint32_t num_steps = 3;
    bool has_brake = false;
    float brake_val = 0.0f;
    bool has_steer = false;
    float steer_val = 0.0f;
    bool disable_shm = false;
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
        } else if (arg == "--brake") {
            const char* v = require_val(arg);
            if (!v) return 2;
            brake_val = std::strtof(v, nullptr);
            if (!std::isfinite(brake_val) || brake_val < 0.0f || brake_val > 1.0f) {
                std::cerr << "Error: --brake must be in [0.0, 1.0]\n";
                return 2;
            }
            has_brake = true;
        } else if (arg == "--steer") {
            const char* v = require_val(arg);
            if (!v) return 2;
            steer_val = std::strtof(v, nullptr);
            if (!std::isfinite(steer_val)) {
                std::cerr << "Error: --steer must be finite\n";
                return 2;
            }
            has_steer = true;
        } else if (arg == "--no-shm") {
            disable_shm = true;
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
    bool using_uds = !uds_path.empty();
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
        std::cerr << "[gs_sim_client] Failed to connect to server\n";
        return 1;
    }

    uint64_t next_req_id = 1;
    const std::string client_name = "gs_sim_client";

    // 1. Connect & Capability Handshake
    gs::ipc::ConnectReq creq{};
    creq.client_name = client_name;
    creq.protocol_version = gs::kWireProtocolVersion;
    creq.requested_roles = gs::ClientRole::kAdvancingClient | gs::ClientRole::kControlClient;
    creq.prefer_shm = using_uds && !disable_shm;
    creq.hil_mode = false;

    if (conn->SendFrame(gs::ipc::MakeFrame(gs::WireMessageType::kConnect,
                                           gs::ipc::EncodeConnectReq(creq),
                                           next_req_id++)) != gs::SimErrorCode::kOk) {
        std::cerr << "[gs_sim_client] Failed to send Connect\n";
        return 1;
    }

    gs::WireFrame resp_frame{};
    if (conn->RecvFrame(&resp_frame, 5000) != gs::SimErrorCode::kOk ||
        resp_frame.header.msg_type != gs::WireMessageType::kConnectAck) {
        std::cerr << "[gs_sim_client] Failed to receive ConnectAck\n";
        return 1;
    }
    gs::ipc::ConnectAck cack{};
    if (!gs::ipc::DecodeConnectAck(resp_frame.payload, &cack) ||
        cack.status != gs::SimErrorCode::kOk) {
        std::cerr << "[gs_sim_client] Connect rejected: " << cack.error_message << "\n";
        return 1;
    }

    gs::RunBatchId run_id = cack.run_id;
    gs::ShmRingChannel shm;
    bool shm_open = false;
    if (cack.supports_shm && !cack.shm_name.empty()) {
        if (shm.Open(cack.shm_name) != gs::SimErrorCode::kOk) {
            std::cerr << "[gs_sim_client] Failed to open POSIX SHM ring: " << cack.shm_name << "\n";
            return 1;
        }
        shm_open = true;
    }

    std::cout << "[gs_sim_client] Connected client_id=" << cack.client_id
              << " run_id=" << run_id
              << " transport=" << (using_uds ? "UDS" : "TCP")
              << " shm=" << (shm_open ? cack.shm_name : "disabled") << "\n";

    // 2. Load Config/Scene (Ready)
    gs::EntityId ego_entity{};
    if (!config_path.empty()) {
        gs::ipc::LoadConfigReq lreq{};
        lreq.config_path = config_path;
        if (conn->SendFrame(gs::ipc::MakeControlFrame(
                gs::ipc::ControlOp::kLoadConfigReq, gs::ipc::EncodeLoadConfigReq(lreq),
                next_req_id++, run_id)) != gs::SimErrorCode::kOk) {
            std::cerr << "[gs_sim_client] Failed to send LoadConfig\n";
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
            std::cerr << "[gs_sim_client] LoadConfig failed: " << lresp.error_message << "\n";
            return 1;
        }
        run_id = lresp.run_id;
        ego_entity = lresp.ego_entity;
        std::cout << "[gs_sim_client] Loaded scene='" << lresp.scene
                  << "' backend='" << lresp.active_backend
                  << "' state=Ready run_id=" << run_id << "\n";
    }

    // 3. Subscribe Streams ("*" = all non-GT sensor streams)
    gs::ipc::SubscribeReq sub_req{};
    sub_req.sensor_ids = {"*"};
    sub_req.hil_mode = false;
    if (conn->SendFrame(gs::ipc::MakeFrame(gs::WireMessageType::kSubscribe,
                                           gs::ipc::EncodeSubscribeReq(sub_req),
                                           next_req_id++, run_id)) != gs::SimErrorCode::kOk) {
        std::cerr << "[gs_sim_client] Failed to send Subscribe\n";
        return 1;
    }
    gs::ipc::SubscribeAckMsg sub_ack{};
    if (conn->RecvFrame(&resp_frame, 5000) != gs::SimErrorCode::kOk ||
        resp_frame.header.msg_type != gs::WireMessageType::kSubscribeAck ||
        !gs::ipc::DecodeSubscribeAck(resp_frame.payload, &sub_ack) ||
        sub_ack.status != gs::SimErrorCode::kOk ||
        sub_ack.streams.empty()) {
        std::cerr << "[gs_sim_client] Subscribe failed: " << sub_ack.error_message << "\n";
        return 1;
    }
    std::cout << "[gs_sim_client] Subscribed to " << sub_ack.streams.size() << " streams\n";

    // 4. Acquire Control Authority
    gs::ipc::AcquireRoleReq areq{};
    areq.requested_roles = gs::ClientRole::kAdvancingClient | gs::ClientRole::kControlClient;
    areq.control_domain_mask = 0x1Fu;
    areq.source_name = client_name;
    if (conn->SendFrame(gs::ipc::MakeFrame(gs::WireMessageType::kAcquireRole,
                                           gs::ipc::EncodeAcquireRoleReq(areq),
                                           next_req_id++, run_id)) != gs::SimErrorCode::kOk) {
        std::cerr << "[gs_sim_client] Failed to send AcquireRole\n";
        return 1;
    }
    gs::ipc::AcquireRoleAck aack{};
    if (conn->RecvFrame(&resp_frame, 5000) != gs::SimErrorCode::kOk ||
        resp_frame.header.msg_type != gs::WireMessageType::kAcquireRoleAck ||
        !gs::ipc::DecodeAcquireRoleAck(resp_frame.payload, &aack) ||
        aack.status != gs::SimErrorCode::kOk) {
        std::cerr << "[gs_sim_client] AcquireRole failed: " << aack.error_message << "\n";
        return 1;
    }
    if (aack.ego_entity.IsValid()) ego_entity = aack.ego_entity;
    const uint32_t authority_gen = aack.authority_generation;

    // 5. Start Simulation (Ready -> Running)
    if (conn->SendFrame(gs::ipc::MakeControlFrame(
            gs::ipc::ControlOp::kStartReq, {}, next_req_id++, run_id)) != gs::SimErrorCode::kOk) {
        std::cerr << "[gs_sim_client] Failed to send Start\n";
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
            std::cerr << "[gs_sim_client] Start failed: " << sresp.error_message << "\n";
            return 1;
        }
    }

    // 6. Execute synchronous steps (+ optional closed-loop control on step 2)
    uint64_t total_samples = 0;
    uint64_t total_shm_samples = 0;
    uint64_t total_payload_bytes = 0;
    uint64_t cmd_seq = 0;
    bool control_accepted = false;

    for (uint32_t step = 1; step <= num_steps; ++step) {
        if (step == 2 && (has_brake || has_steer)) {
            gs::VehicleCommand cmd{};
            cmd.run_batch = run_id;
            cmd.vehicle_id = ego_entity;
            cmd.source = client_name;
            cmd.authority_generation = authority_gen;
            cmd.seq = ++cmd_seq;
            cmd.immediate = true;
            cmd.valid_until = gs::RationalTime(10, 1);
            if (has_brake) {
                cmd.field_mask |= (1u << static_cast<uint8_t>(gs::ControlDomain::kLongitudinal));
                cmd.longitudinal_mode = gs::LongitudinalMode::kThrottleBrakePedal;
                cmd.throttle = 0.0f;
                cmd.brake = brake_val;
            }
            if (has_steer) {
                cmd.field_mask |= (1u << static_cast<uint8_t>(gs::ControlDomain::kLateral));
                cmd.lateral_mode = gs::LateralMode::kSteeringWheelAngleRad;
                cmd.lateral_value = steer_val;
            }

            if (conn->SendFrame(gs::ipc::MakeFrame(gs::WireMessageType::kVehicleCommand,
                                                   gs::ipc::EncodeVehicleCommand(cmd),
                                                   next_req_id++, run_id)) != gs::SimErrorCode::kOk) {
                std::cerr << "[gs_sim_client] Failed to send VehicleCommand\n";
                return 1;
            }
            gs::ipc::CommandAckMsg cmd_ack{};
            if (conn->RecvFrame(&resp_frame, 5000) != gs::SimErrorCode::kOk ||
                resp_frame.header.msg_type != gs::WireMessageType::kCommandAck ||
                !gs::ipc::DecodeCommandAck(resp_frame.payload, &cmd_ack) ||
                cmd_ack.status != gs::SimErrorCode::kOk ||
                cmd_ack.command_status == gs::CommandStatus::kRejected) {
                std::cerr << "[gs_sim_client] VehicleCommand rejected: " << cmd_ack.detail << "\n";
                return 1;
            }
            control_accepted = true;
            std::cout << "[gs_sim_client] Submitted closed-loop control on step 2 (brake="
                      << brake_val << ", steer=" << steer_val
                      << ", audit_id=" << cmd_ack.audit_id << ") -> Accepted\n";
        }

        const uint64_t step_req_id = next_req_id++;
        gs::ipc::StepReqMsg sreq{};
        sreq.expected_step = step;
        sreq.step_timeout_ms = 5000;
        if (conn->SendFrame(gs::ipc::MakeFrame(gs::WireMessageType::kStepRequest,
                                               gs::ipc::EncodeStepReq(sreq),
                                               step_req_id, run_id)) != gs::SimErrorCode::kOk) {
            std::cerr << "[gs_sim_client] Failed to send StepRequest " << step << "\n";
            return 1;
        }

        uint32_t step_samples = 0;
        uint32_t step_shm_samples = 0;
        bool got_manifest = false;
        gs::ipc::StepManifestMsg manifest{};
        bool got_step_resp = false;
        gs::ipc::StepRespMsg step_resp{};
        std::vector<gs::BufferLease> step_leases;

        while (!got_step_resp) {
            gs::WireFrame frame{};
            if (conn->RecvFrame(&frame, 10000) != gs::SimErrorCode::kOk) {
                std::cerr << "[gs_sim_client] Receive error during step " << step << "\n";
                return 1;
            }
            if (frame.header.msg_type == gs::WireMessageType::kSensorSample) {
                gs::ipc::SensorSampleMsg sm{};
                if (!gs::ipc::DecodeStandardSample(frame.payload, &sm)) {
                    std::cerr << "[gs_sim_client] Failed to decode SensorSample\n";
                    return 1;
                }
                std::vector<uint8_t> payload;
                if (sm.payload_in_shm) {
                    if (!shm_open) {
                        std::cerr << "[gs_sim_client] Received SHM sample without open SHM ring\n";
                        return 1;
                    }
                    uint64_t popped_seq = 0;
                    if (shm.Pop(&payload, &popped_seq) != gs::SimErrorCode::kOk) {
                        std::cerr << "[gs_sim_client] ShmRingChannel::Pop failed\n";
                        return 1;
                    }
                    if (popped_seq != sm.shm_seq || payload.size() != sm.payload_bytes) {
                        std::cerr << "[gs_sim_client] SHM seq/size mismatch\n";
                        return 1;
                    }
                    ++step_shm_samples;
                    ++total_shm_samples;
                } else {
                    payload = std::move(sm.inline_payload);
                }

                const uint32_t actual_crc = gs::HilEdfSender::ComputeChecksum(payload);
                if (actual_crc != sm.checksum) {
                    std::cerr << "[gs_sim_client] Payload checksum mismatch for sensor "
                              << sm.header.sensor_id << "\n";
                    return 1;
                }
                if (sm.header.lease.IsValid()) {
                    step_leases.push_back(sm.header.lease);
                }
                total_payload_bytes += payload.size();
                ++step_samples;
            } else if (frame.header.msg_type == gs::WireMessageType::kStepManifest) {
                if (!gs::ipc::DecodeStepManifest(frame.payload, &manifest)) {
                    std::cerr << "[gs_sim_client] Failed to decode StepManifest\n";
                    return 1;
                }
                got_manifest = true;
            } else if (frame.header.msg_type == gs::WireMessageType::kStepResponse) {
                if (!gs::ipc::DecodeStepResp(frame.payload, &step_resp)) {
                    std::cerr << "[gs_sim_client] Failed to decode StepResponse\n";
                    return 1;
                }
                got_step_resp = true;
            }
        }

        if (step_resp.error != gs::SimErrorCode::kOk) {
            std::cerr << "[gs_sim_client] Step " << step << " failed: "
                      << gs::SimErrorCodeToString(step_resp.error)
                      << " (" << step_resp.error_detail << ")\n";
            return 1;
        }
        if (!got_manifest || step_samples != step_resp.delivered_samples ||
            step_samples != manifest.total_expected_samples) {
            std::cerr << "[gs_sim_client] Sample count mismatch on step " << step
                      << ": received=" << step_samples
                      << " resp=" << step_resp.delivered_samples
                      << " manifest=" << manifest.total_expected_samples << "\n";
            return 1;
        }

        // Release consumed sample leases explicitly so server tracks reclamation cleanly.
        for (const auto& lease : step_leases) {
            conn->SendFrame(gs::ipc::MakeFrame(gs::WireMessageType::kReleaseLease,
                                               gs::ipc::EncodeReleaseLease(lease),
                                               next_req_id++, run_id, step_resp.t_end));
        }

        // Send BarrierAck confirming CallbackCompleted for this step.
        gs::ipc::BarrierAckMsg back{};
        back.run_id = run_id;
        back.request_id = step_req_id;
        back.step_index = step_resp.step_index;
        back.achieved_level = gs::CompletionLevel::kCallbackCompleted;
        back.status = gs::SimErrorCode::kOk;
        back.received_samples = step_samples;
        conn->SendFrame(gs::ipc::MakeFrame(gs::WireMessageType::kBarrierAck,
                                           gs::ipc::EncodeBarrierAck(back),
                                           step_req_id, run_id, step_resp.t_end));

        total_samples += step_samples;
        std::cout << "  Step " << step_resp.step_index
                  << " [" << step_resp.t_start.ToString() << " -> " << step_resp.t_end.ToString() << "]"
                  << " samples=" << step_samples
                  << " shm=" << step_shm_samples
                  << " ego_commits=" << step_resp.ego_commits_in_step
                  << " (total=" << step_resp.total_ego_commits << ")"
                  << " ego_x=" << std::fixed << std::setprecision(4) << step_resp.ego_x << "m"
                  << " ego_vx=" << std::setprecision(2) << step_resp.ego_vx << "m/s"
                  << " lidar_complete=" << (step_resp.lidar_scan_completed ? "yes" : "no")
                  << "\n";
    }

    // 7. Stop & Disconnect cleanly
    conn->SendFrame(gs::ipc::MakeControlFrame(
        gs::ipc::ControlOp::kStopReq, {}, next_req_id++, run_id));
    conn->RecvFrame(&resp_frame, 5000);

    conn->SendFrame(gs::ipc::MakeControlFrame(
        gs::ipc::ControlOp::kDisconnectReq, {}, next_req_id++, run_id));
    conn->RecvFrame(&resp_frame, 5000);

    shm.Close();
    conn->Close();

    std::cout << "[gs_sim_client] Completed " << num_steps
              << " steps | total_samples=" << total_samples
              << " | shm_samples=" << total_shm_samples
              << " | payload_bytes=" << total_payload_bytes
              << " | control_accepted=" << (control_accepted ? "yes" : "no")
              << "\n";
    return 0;
}
