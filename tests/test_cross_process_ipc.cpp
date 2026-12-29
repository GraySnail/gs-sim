#include <gtest/gtest.h>

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "app/ipc_protocol.hpp"
#include "interfaces/network/wire_protocol.hpp"
#include "interfaces/shared_memory/buffer_lease_pool.hpp"

using namespace gs;
namespace fs = std::filesystem;

namespace {

#ifndef GS_BIN_DIR
#define GS_BIN_DIR "."
#endif

#ifndef GS_SOURCE_DIR
#define GS_SOURCE_DIR "."
#endif

std::string BinPath(const std::string& name) {
    return (fs::path(GS_BIN_DIR) / name).string();
}

std::string RunYamlPath() {
    return (fs::path(GS_SOURCE_DIR) / "docs/examples/run.yaml").string();
}

struct ScopedSocketPath {
    std::string path;
    explicit ScopedSocketPath(const std::string& tag) {
        path = "/tmp/gs_sim_ipc_test_" + tag + "_" + std::to_string(::getpid()) + ".sock";
        ::unlink(path.c_str());
    }
    ~ScopedSocketPath() {
        ::unlink(path.c_str());
    }
};

// Spawns a real Linux OS child process via fork/execv with async stdout+stderr capture.
class ChildProcess {
public:
    ChildProcess() = default;
    ~ChildProcess() { TerminateAndJoin(); }

    ChildProcess(const ChildProcess&) = delete;
    ChildProcess& operator=(const ChildProcess&) = delete;

    bool Start(const std::vector<std::string>& args) {
        if (args.empty()) return false;
        int pipefd[2];
        if (::pipe(pipefd) != 0) return false;

        pid_t pid = ::fork();
        if (pid < 0) {
            ::close(pipefd[0]);
            ::close(pipefd[1]);
            return false;
        }
        if (pid == 0) {
            // Child process: redirect stdout & stderr to pipe write end.
            ::close(pipefd[0]);
            ::dup2(pipefd[1], STDOUT_FILENO);
            ::dup2(pipefd[1], STDERR_FILENO);
            ::close(pipefd[1]);

            std::vector<char*> argv;
            argv.reserve(args.size() + 1);
            for (const auto& a : args) {
                argv.push_back(const_cast<char*>(a.c_str()));
            }
            argv.push_back(nullptr);
            ::execv(args[0].c_str(), argv.data());
            ::_exit(127);
        }

        // Parent process: close write end and drain read end on background thread.
        ::close(pipefd[1]);
        pid_ = pid;
        read_fd_ = pipefd[0];
        reader_thread_ = std::thread([this]() {
            char buf[1024];
            while (true) {
                ssize_t n = ::read(read_fd_, buf, sizeof(buf));
                if (n > 0) {
                    std::lock_guard<std::mutex> lock(mu_);
                    output_.append(buf, static_cast<size_t>(n));
                } else {
                    break;
                }
            }
            ::close(read_fd_);
            read_fd_ = -1;
        });
        return true;
    }

    bool WaitForOutputContains(const std::string& needle, int timeout_ms = 5000) {
        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (std::chrono::steady_clock::now() < deadline) {
            {
                std::lock_guard<std::mutex> lock(mu_);
                if (output_.find(needle) != std::string::npos) return true;
            }
            if (IsExited()) return false;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        std::lock_guard<std::mutex> lock(mu_);
        return output_.find(needle) != std::string::npos;
    }

    bool WaitForExit(int* exit_code_out, int timeout_ms = 15000) {
        if (pid_ <= 0) {
            if (exit_code_out) *exit_code_out = exit_code_;
            return true;
        }
        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (true) {
            int status = 0;
            pid_t r = ::waitpid(pid_, &status, WNOHANG);
            if (r == pid_) {
                pid_ = -1;
                if (WIFEXITED(status)) {
                    exit_code_ = WEXITSTATUS(status);
                } else if (WIFSIGNALED(status)) {
                    exit_code_ = -WTERMSIG(status);
                } else {
                    exit_code_ = -1;
                }
                if (reader_thread_.joinable()) reader_thread_.join();
                if (exit_code_out) *exit_code_out = exit_code_;
                return true;
            }
            if (r < 0) {
                pid_ = -1;
                if (reader_thread_.joinable()) reader_thread_.join();
                if (exit_code_out) *exit_code_out = -1;
                return false;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }

    void TerminateAndJoin() {
        if (pid_ > 0) {
            ::kill(pid_, SIGTERM);
            int code = 0;
            if (!WaitForExit(&code, 2000)) {
                ::kill(pid_, SIGKILL);
                WaitForExit(&code, 2000);
            }
        }
        if (reader_thread_.joinable()) {
            reader_thread_.join();
        }
    }

    std::string Output() const {
        std::lock_guard<std::mutex> lock(mu_);
        return output_;
    }

private:
    bool IsExited() {
        if (pid_ <= 0) return true;
        int status = 0;
        pid_t r = ::waitpid(pid_, &status, WNOHANG);
        if (r == pid_) {
            pid_ = -1;
            exit_code_ = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
            return true;
        }
        return false;
    }

    pid_t pid_ = -1;
    int read_fd_ = -1;
    int exit_code_ = -1;
    std::thread reader_thread_;
    mutable std::mutex mu_;
    std::string output_;
};

// Parse "Step <k> ... samples=<N>" lines from gs_sim_client output.
std::vector<uint32_t> ParseStepSampleCounts(const std::string& output) {
    std::vector<uint32_t> counts;
    std::regex re(R"(Step\s+\d+\s+\[[^\]]+\]\s+samples=(\d+))");
    auto begin = std::sregex_iterator(output.begin(), output.end(), re);
    auto end = std::sregex_iterator();
    for (auto it = begin; it != end; ++it) {
        counts.push_back(static_cast<uint32_t>(std::stoul((*it)[1].str())));
    }
    return counts;
}

uint16_t ParseListeningTcpPort(const std::string& output) {
    std::regex re(R"(Listening TCP 127\.0\.0\.1:(\d+))");
    std::smatch m;
    if (std::regex_search(output, m, re)) {
        return static_cast<uint16_t>(std::stoul(m[1].str()));
    }
    return 0;
}

}  // namespace

// ============================================================================
// Test 1: Multi-Process UDS + POSIX SHM Synchronous Stepping & Control
// ============================================================================

TEST(CrossProcessIpcTest, UdsCrossProcessSyncStepAndControl) {
    ASSERT_TRUE(fs::exists(BinPath("gs_sim_nogpu"))) << "Missing " << BinPath("gs_sim_nogpu");
    ASSERT_TRUE(fs::exists(BinPath("gs_sim_client"))) << "Missing " << BinPath("gs_sim_client");
    ASSERT_TRUE(fs::exists(RunYamlPath())) << "Missing " << RunYamlPath();

    ScopedSocketPath sock("uds_sync");

    // Child Process 1: gs_sim_nogpu server on AF_UNIX socket
    ChildProcess server;
    ASSERT_TRUE(server.Start({
        BinPath("gs_sim_nogpu"),
        "--serve-uds", sock.path,
        "--max-sessions", "1",
    }));
    ASSERT_TRUE(server.WaitForOutputContains("Listening UDS", 5000))
        << "Server output:\n" << server.Output();

    // Child Process 2: standalone gs_sim_client over AF_UNIX + POSIX SHM
    ChildProcess client;
    ASSERT_TRUE(client.Start({
        BinPath("gs_sim_client"),
        "--uds", sock.path,
        "--config", RunYamlPath(),
        "--steps", "3",
        "--brake", "0.5",
    }));

    int client_rc = -1;
    int server_rc = -1;
    ASSERT_TRUE(client.WaitForExit(&client_rc, 15000)) << "Client hung:\n" << client.Output();
    ASSERT_TRUE(server.WaitForExit(&server_rc, 10000)) << "Server hung:\n" << server.Output();

    const std::string client_out = client.Output();
    const std::string server_out = server.Output();

    EXPECT_EQ(client_rc, 0) << "Client failed:\n" << client_out << "\nServer:\n" << server_out;
    EXPECT_EQ(server_rc, 0) << "Server failed:\n" << server_out;

    // Verify exact 4, 5, 7 samples across Steps 1..3 (P1-5 baseline)
    auto step_counts = ParseStepSampleCounts(client_out);
    ASSERT_EQ(step_counts.size(), 3u) << "Client output:\n" << client_out;
    EXPECT_EQ(step_counts[0], 4u);
    EXPECT_EQ(step_counts[1], 5u);
    EXPECT_EQ(step_counts[2], 7u);

    // Verify POSIX SHM delivery, LiDAR completion, and closed-loop control acceptance
    EXPECT_NE(client_out.find("shm=/gs_sim_"), std::string::npos) << client_out;
    EXPECT_NE(client_out.find("total_samples=16"), std::string::npos) << client_out;
    EXPECT_NE(client_out.find("shm_samples=16"), std::string::npos) << client_out;
    EXPECT_NE(client_out.find("control_accepted=yes"), std::string::npos) << client_out;
    EXPECT_NE(client_out.find("lidar_complete=yes"), std::string::npos) << client_out;
    EXPECT_NE(server_out.find("sessions=1"), std::string::npos) << server_out;
}

// ============================================================================
// Test 2: Multi-Process TCP HIL Multi-Camera Receiver & DeliveryAck Round-Trip
// ============================================================================

TEST(CrossProcessIpcTest, TcpCrossProcessHilReceiverAndDeliveryAck) {
    ASSERT_TRUE(fs::exists(BinPath("gs_sim_nogpu"))) << "Missing " << BinPath("gs_sim_nogpu");
    ASSERT_TRUE(fs::exists(BinPath("gs_sim_hil_receiver")))
        << "Missing " << BinPath("gs_sim_hil_receiver");
    ASSERT_TRUE(fs::exists(RunYamlPath())) << "Missing " << RunYamlPath();

    // Child Process 1: gs_sim_nogpu server on ephemeral TCP port (0)
    ChildProcess server;
    ASSERT_TRUE(server.Start({
        BinPath("gs_sim_nogpu"),
        "--serve-tcp", "0",
        "--max-sessions", "1",
    }));
    ASSERT_TRUE(server.WaitForOutputContains("Listening TCP 127.0.0.1:", 5000))
        << "Server output:\n" << server.Output();

    const uint16_t bound_port = ParseListeningTcpPort(server.Output());
    ASSERT_GT(bound_port, 0u) << "Failed to parse bound TCP port from:\n" << server.Output();

    // Child Process 2: standalone gs_sim_hil_receiver over TCP
    ChildProcess receiver;
    ASSERT_TRUE(receiver.Start({
        BinPath("gs_sim_hil_receiver"),
        "--tcp", "127.0.0.1:" + std::to_string(bound_port),
        "--config", RunYamlPath(),
        "--steps", "3",
    }));

    int recv_rc = -1;
    int server_rc = -1;
    ASSERT_TRUE(receiver.WaitForExit(&recv_rc, 15000)) << "Receiver hung:\n" << receiver.Output();
    ASSERT_TRUE(server.WaitForExit(&server_rc, 10000)) << "Server hung:\n" << server.Output();

    const std::string recv_out = receiver.Output();
    const std::string server_out = server.Output();

    EXPECT_EQ(recv_rc, 0) << "HIL Receiver failed:\n" << recv_out << "\nServer:\n" << server_out;
    EXPECT_EQ(server_rc, 0) << "Server failed:\n" << server_out;

    // Across 3 steps of docs/examples/run.yaml (front 30 Hz + rear 20 Hz):
    // Group 1 (t=1/30: front), Group 2 (t=1/20: rear), Group 3 (t=1/15: front),
    // Group 4 (t=1/10: front + rear multi-cam synchronized group).
    EXPECT_NE(recv_out.find("expected_groups=4"), std::string::npos) << recv_out;
    EXPECT_NE(recv_out.find("assembled_groups=4"), std::string::npos) << recv_out;
    EXPECT_NE(recv_out.find("multi_cam_groups=1"), std::string::npos) << recv_out;
    EXPECT_NE(recv_out.find("completeness=100.0%"), std::string::npos) << recv_out;
    EXPECT_NE(recv_out.find("torn_groups=0"), std::string::npos) << recv_out;
    EXPECT_NE(recv_out.find("delivery_acks_sent=4"), std::string::npos) << recv_out;
    EXPECT_NE(recv_out.find("delivery_acks_confirmed=4"), std::string::npos) << recv_out;
    EXPECT_NE(recv_out.find("deadline_misses=0"), std::string::npos) << recv_out;
    EXPECT_NE(recv_out.find("latency_ms: P50="), std::string::npos) << recv_out;
    EXPECT_NE(server_out.find("delivery_acks=4"), std::string::npos) << server_out;
}

// ============================================================================
// Test 3: Direct UDS Control & Reset Run-Batch Isolation (Stale run_id Rejection)
// ============================================================================

TEST(CrossProcessIpcTest, InProcessUdsControlAndResetIsolation) {
    ASSERT_TRUE(fs::exists(BinPath("gs_sim_nogpu"))) << "Missing " << BinPath("gs_sim_nogpu");
    ASSERT_TRUE(fs::exists(RunYamlPath())) << "Missing " << RunYamlPath();

    ScopedSocketPath sock("uds_reset");

    ChildProcess server;
    ASSERT_TRUE(server.Start({
        BinPath("gs_sim_nogpu"),
        "--serve-uds", sock.path,
        "--max-sessions", "1",
    }));
    ASSERT_TRUE(server.WaitForOutputContains("Listening UDS", 5000))
        << "Server output:\n" << server.Output();

    // Connect directly via ConnectUnixDomainSocket (retry briefly until socket ready).
    std::unique_ptr<SocketWireTransport> conn;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!conn && std::chrono::steady_clock::now() < deadline) {
        conn = ConnectUnixDomainSocket(sock.path);
        if (!conn) std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    ASSERT_NE(conn, nullptr) << "Failed to connect via ConnectUnixDomainSocket";

    uint64_t req_id = 1;
    WireFrame rf{};

    // 1. Handshake
    ipc::ConnectReq creq{};
    creq.client_name = "reset_isolation_test";
    creq.requested_roles = ClientRole::kAdvancingClient | ClientRole::kControlClient;
    creq.prefer_shm = true;
    ASSERT_EQ(conn->SendFrame(ipc::MakeFrame(WireMessageType::kConnect,
                                             ipc::EncodeConnectReq(creq), req_id++)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    ASSERT_EQ(rf.header.msg_type, WireMessageType::kConnectAck);
    ipc::ConnectAck cack{};
    ASSERT_TRUE(ipc::DecodeConnectAck(rf.payload, &cack));
    ASSERT_EQ(cack.status, SimErrorCode::kOk);
    ASSERT_TRUE(cack.supports_shm);

    ShmRingChannel shm;
    ASSERT_EQ(shm.Open(cack.shm_name), SimErrorCode::kOk);

    // 2. Load Config -> Ready
    ipc::LoadConfigReq lreq{};
    lreq.config_path = RunYamlPath();
    ASSERT_EQ(conn->SendFrame(ipc::MakeControlFrame(
                  ipc::ControlOp::kLoadConfigReq, ipc::EncodeLoadConfigReq(lreq), req_id++)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 10000), SimErrorCode::kOk);
    ipc::ControlOp op = ipc::ControlOp::kInvalid;
    std::vector<uint8_t> body;
    ipc::LifecycleResp lresp{};
    ASSERT_TRUE(ipc::ParseControlFrame(rf, &op, &body));
    ASSERT_EQ(op, ipc::ControlOp::kLoadConfigResp);
    ASSERT_TRUE(ipc::DecodeLifecycleResp(body, &lresp));
    ASSERT_EQ(lresp.status, SimErrorCode::kOk);
    ASSERT_EQ(lresp.lifecycle_state, LifecycleState::kReady);
    const RunBatchId run1 = lresp.run_id;
    ASSERT_GE(run1, 1u);

    // 3. Subscribe & Acquire Control Authority on run1
    ipc::SubscribeReq sub_req{};
    sub_req.sensor_ids = {"*"};
    ASSERT_EQ(conn->SendFrame(ipc::MakeFrame(WireMessageType::kSubscribe,
                                             ipc::EncodeSubscribeReq(sub_req), req_id++, run1)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    ASSERT_EQ(rf.header.msg_type, WireMessageType::kSubscribeAck);

    ipc::AcquireRoleReq areq{};
    areq.requested_roles = ClientRole::kAdvancingClient | ClientRole::kControlClient;
    areq.control_domain_mask = 0x1Fu;
    areq.source_name = "reset_isolation_test";
    ASSERT_EQ(conn->SendFrame(ipc::MakeFrame(WireMessageType::kAcquireRole,
                                             ipc::EncodeAcquireRoleReq(areq), req_id++, run1)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    ipc::AcquireRoleAck aack1{};
    ASSERT_TRUE(ipc::DecodeAcquireRoleAck(rf.payload, &aack1));
    ASSERT_EQ(aack1.status, SimErrorCode::kOk);
    ASSERT_GT(aack1.authority_generation, 0u);

    // 4. Start run1
    ASSERT_EQ(conn->SendFrame(ipc::MakeControlFrame(ipc::ControlOp::kStartReq, {}, req_id++, run1)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    ASSERT_TRUE(ipc::ParseControlFrame(rf, &op, &body));
    ASSERT_EQ(op, ipc::ControlOp::kStartResp);

    // 5. Submit valid VehicleCommand on run1 -> Accepted
    VehicleCommand cmd1{};
    cmd1.run_batch = run1;
    cmd1.vehicle_id = aack1.ego_entity;
    cmd1.source = "reset_isolation_test";
    cmd1.authority_generation = aack1.authority_generation;
    cmd1.seq = 1;
    cmd1.immediate = true;
    cmd1.valid_until = RationalTime(10, 1);
    cmd1.field_mask = (1u << static_cast<uint8_t>(ControlDomain::kLongitudinal));
    cmd1.longitudinal_mode = LongitudinalMode::kThrottleBrakePedal;
    cmd1.brake = 0.4f;

    ASSERT_EQ(conn->SendFrame(ipc::MakeFrame(WireMessageType::kVehicleCommand,
                                             ipc::EncodeVehicleCommand(cmd1), req_id++, run1)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    ASSERT_EQ(rf.header.msg_type, WireMessageType::kCommandAck);
    ipc::CommandAckMsg cmd_ack1{};
    ASSERT_TRUE(ipc::DecodeCommandAck(rf.payload, &cmd_ack1));
    EXPECT_EQ(cmd_ack1.status, SimErrorCode::kOk) << cmd_ack1.detail;
    EXPECT_NE(cmd_ack1.command_status, CommandStatus::kRejected);
    EXPECT_EQ(cmd_ack1.run_id, run1);

    // 6. Execute Step 1 on run1 and drain 4 SHM samples
    auto run_one_step = [&](RunBatchId rid, ipc::StepRespMsg* resp_out, uint32_t* samples_out) {
        ipc::StepReqMsg sreq{};
        sreq.expected_step = 1;
        ASSERT_EQ(conn->SendFrame(ipc::MakeFrame(WireMessageType::kStepRequest,
                                                 ipc::EncodeStepReq(sreq), req_id++, rid)),
                  SimErrorCode::kOk);
        uint32_t count = 0;
        bool done = false;
        while (!done) {
            ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
            if (rf.header.msg_type == WireMessageType::kSensorSample) {
                ipc::SensorSampleMsg sm{};
                ASSERT_TRUE(ipc::DecodeStandardSample(rf.payload, &sm));
                if (sm.payload_in_shm) {
                    std::vector<uint8_t> buf;
                    uint64_t seq = 0;
                    ASSERT_EQ(shm.Pop(&buf, &seq), SimErrorCode::kOk);
                    EXPECT_EQ(seq, sm.shm_seq);
                }
                ++count;
            } else if (rf.header.msg_type == WireMessageType::kStepResponse) {
                ASSERT_TRUE(ipc::DecodeStepResp(rf.payload, resp_out));
                done = true;
            }
        }
        if (samples_out) *samples_out = count;
    };

    ipc::StepRespMsg step1_resp{};
    uint32_t step1_samples = 0;
    run_one_step(run1, &step1_resp, &step1_samples);
    EXPECT_EQ(step1_resp.error, SimErrorCode::kOk);
    EXPECT_EQ(step1_samples, 4u);

    // 7. Reset -> MUST increment run_id and return to Ready!
    ASSERT_EQ(conn->SendFrame(ipc::MakeControlFrame(ipc::ControlOp::kResetReq, {}, req_id++, run1)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    ASSERT_TRUE(ipc::ParseControlFrame(rf, &op, &body));
    ASSERT_EQ(op, ipc::ControlOp::kResetResp);
    ipc::LifecycleResp reset_resp{};
    ASSERT_TRUE(ipc::DecodeLifecycleResp(body, &reset_resp));
    ASSERT_EQ(reset_resp.status, SimErrorCode::kOk) << reset_resp.error_message;
    EXPECT_EQ(reset_resp.lifecycle_state, LifecycleState::kReady);
    const RunBatchId run2 = reset_resp.run_id;
    EXPECT_EQ(run2, run1 + 1u);

    // 8. Start run2
    ASSERT_EQ(conn->SendFrame(ipc::MakeControlFrame(ipc::ControlOp::kStartReq, {}, req_id++, run2)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    ASSERT_TRUE(ipc::ParseControlFrame(rf, &op, &body));
    ASSERT_EQ(op, ipc::ControlOp::kStartResp);

    // 9. Submit STALE VehicleCommand carrying old run_id (run1) -> MUST BE REJECTED!
    VehicleCommand stale_cmd = cmd1;
    stale_cmd.run_batch = run1;
    stale_cmd.seq = 2;
    ASSERT_EQ(conn->SendFrame(ipc::MakeFrame(WireMessageType::kVehicleCommand,
                                             ipc::EncodeVehicleCommand(stale_cmd),
                                             req_id++, run1)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    ASSERT_EQ(rf.header.msg_type, WireMessageType::kCommandAck);
    ipc::CommandAckMsg stale_ack{};
    ASSERT_TRUE(ipc::DecodeCommandAck(rf.payload, &stale_ack));
    EXPECT_EQ(stale_ack.status, SimErrorCode::kInvalidState);
    EXPECT_EQ(stale_ack.command_status, CommandStatus::kRejected);
    EXPECT_EQ(stale_ack.run_id, run2);

    // 10. Submit STALE StepRequest carrying old run_id (run1) -> MUST BE REJECTED!
    ipc::StepRespMsg stale_step_resp{};
    uint32_t stale_step_samples = 0;
    run_one_step(run1, &stale_step_resp, &stale_step_samples);
    EXPECT_EQ(stale_step_resp.error, SimErrorCode::kInvalidState);
    EXPECT_EQ(stale_step_samples, 0u);

    // 11. Re-acquire authority on run2 and verify fresh VehicleCommand + Step succeed!
    ASSERT_EQ(conn->SendFrame(ipc::MakeFrame(WireMessageType::kAcquireRole,
                                             ipc::EncodeAcquireRoleReq(areq), req_id++, run2)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    ipc::AcquireRoleAck aack2{};
    ASSERT_TRUE(ipc::DecodeAcquireRoleAck(rf.payload, &aack2));
    ASSERT_EQ(aack2.status, SimErrorCode::kOk);

    VehicleCommand cmd2 = cmd1;
    cmd2.run_batch = run2;
    cmd2.vehicle_id = aack2.ego_entity;
    cmd2.authority_generation = aack2.authority_generation;
    cmd2.seq = 1;
    ASSERT_EQ(conn->SendFrame(ipc::MakeFrame(WireMessageType::kVehicleCommand,
                                             ipc::EncodeVehicleCommand(cmd2), req_id++, run2)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    ipc::CommandAckMsg cmd_ack2{};
    ASSERT_TRUE(ipc::DecodeCommandAck(rf.payload, &cmd_ack2));
    EXPECT_EQ(cmd_ack2.status, SimErrorCode::kOk) << cmd_ack2.detail;
    EXPECT_NE(cmd_ack2.command_status, CommandStatus::kRejected);
    EXPECT_EQ(cmd_ack2.run_id, run2);

    ipc::StepRespMsg run2_step1{};
    uint32_t run2_samples = 0;
    run_one_step(run2, &run2_step1, &run2_samples);
    EXPECT_EQ(run2_step1.error, SimErrorCode::kOk);
    EXPECT_EQ(run2_step1.run_id, run2);
    EXPECT_EQ(run2_samples, 4u);

    // 12. Stop & Disconnect cleanly
    ASSERT_EQ(conn->SendFrame(ipc::MakeControlFrame(ipc::ControlOp::kStopReq, {}, req_id++, run2)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);

    ASSERT_EQ(conn->SendFrame(
                  ipc::MakeControlFrame(ipc::ControlOp::kDisconnectReq, {}, req_id++, run2)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);

    shm.Close();
    conn->Close();

    int server_rc = -1;
    ASSERT_TRUE(server.WaitForExit(&server_rc, 10000)) << "Server hung:\n" << server.Output();
    EXPECT_EQ(server_rc, 0) << server.Output();
}
