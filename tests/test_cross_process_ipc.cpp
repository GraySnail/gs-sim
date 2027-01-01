#include <gtest/gtest.h>

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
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

// ============================================================================
// Test 4: >64 KiB Full Camera Payloads & Real LiDAR Point Cloud (No Truncation)
// ============================================================================

TEST(CrossProcessIpcTest, FullCameraPayloadOver64KiBAndRealLidarPointsNoTruncation) {
    ASSERT_TRUE(fs::exists(BinPath("gs_sim_nogpu"))) << "Missing " << BinPath("gs_sim_nogpu");
    ASSERT_TRUE(fs::exists(RunYamlPath())) << "Missing " << RunYamlPath();

    ScopedSocketPath sock("uds_full_payload");

    ChildProcess server;
    ASSERT_TRUE(server.Start({
        BinPath("gs_sim_nogpu"),
        "--serve-uds", sock.path,
        "--max-sessions", "1",
    }));
    ASSERT_TRUE(server.WaitForOutputContains("Listening UDS", 5000))
        << "Server output:\n" << server.Output();

    auto conn = ipc::ConnectUdsWithRetry(sock.path, 5000);
    ASSERT_NE(conn, nullptr);

    uint64_t req_id = 1;
    WireFrame rf{};

    // Handshake with POSIX SHM enabled
    ipc::ConnectReq creq{};
    creq.client_name = "full_payload_test";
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
    EXPECT_GT(cack.shm_slot_payload_bytes, 65536u);

    ShmRingChannel shm;
    ASSERT_EQ(shm.Open(cack.shm_name), SimErrorCode::kOk);

    // Load docs/examples/run.yaml (1920x1080 RGB24 front + 1280x1080 NV12 rear + LiDAR + Chassis)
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
    const RunBatchId run_id = lresp.run_id;

    ipc::SubscribeReq sub_req{};
    sub_req.sensor_ids = {"*"};
    ASSERT_EQ(conn->SendFrame(ipc::MakeFrame(WireMessageType::kSubscribe,
                                             ipc::EncodeSubscribeReq(sub_req), req_id++, run_id)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    ASSERT_EQ(rf.header.msg_type, WireMessageType::kSubscribeAck);

    ASSERT_EQ(conn->SendFrame(ipc::MakeControlFrame(ipc::ControlOp::kStartReq, {}, req_id++, run_id)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);

    uint32_t front_cam_full_frames = 0;
    uint32_t rear_cam_full_frames = 0;
    uint32_t lidar_scans_decoded = 0;
    uint32_t chassis_with_wheels = 0;

    for (uint32_t step = 1; step <= 3; ++step) {
        const uint64_t step_req_id = req_id++;
        ipc::StepReqMsg sreq{};
        sreq.expected_step = step;
        ASSERT_EQ(conn->SendFrame(ipc::MakeFrame(WireMessageType::kStepRequest,
                                                 ipc::EncodeStepReq(sreq), step_req_id, run_id)),
                  SimErrorCode::kOk);

        bool done = false;
        ipc::StepRespMsg step_resp{};
        uint32_t step_samples = 0;
        std::vector<BufferLease> leases;
        while (!done) {
            ASSERT_EQ(conn->RecvFrame(&rf, 10000), SimErrorCode::kOk);
            if (rf.header.msg_type == WireMessageType::kSensorSample) {
                ipc::SensorSampleMsg sm{};
                ASSERT_TRUE(ipc::DecodeStandardSample(rf.payload, &sm));
                std::vector<uint8_t> payload;
                if (sm.payload_in_shm) {
                    uint64_t popped_seq = 0;
                    ASSERT_EQ(shm.Pop(&payload, &popped_seq), SimErrorCode::kOk);
                    EXPECT_EQ(popped_seq, sm.shm_seq);
                } else {
                    payload = std::move(sm.inline_payload);
                }
                EXPECT_EQ(payload.size(), sm.payload_bytes);
                EXPECT_EQ(payload.size(), sm.original_payload_bytes)
                    << "Payload silently truncated for sensor " << sm.header.sensor_id;
                if (sm.payload_in_shm) {
                    EXPECT_EQ(sm.checksum, 0u);
                } else {
                    EXPECT_EQ(HilEdfSender::ComputeChecksum(payload), sm.checksum);
                }
                EXPECT_TRUE(sm.header.lease.IsValid());
                leases.push_back(sm.header.lease);

                if (sm.sensor_kind == ipc::IpcSensorKind::kCamera) {
                    EXPECT_GT(payload.size(), 65536u);
                    if (sm.header.sensor_id == "front") {
                        EXPECT_EQ(payload.size(), 1920u * 1080u * 3u);
                        ++front_cam_full_frames;
                    } else if (sm.header.sensor_id == "rear") {
                        EXPECT_EQ(payload.size(), (1280u * 1080u * 3u) / 2u);
                        ++rear_cam_full_frames;
                    }
                } else if (sm.sensor_kind == ipc::IpcSensorKind::kLidar) {
                    // Must carry real packed float[4] points, never a 9-byte stub!
                    EXPECT_GT(payload.size(), 64u);
                    ipc::IpcLidarPayload lp{};
                    ASSERT_TRUE(ipc::DecodeLidarPayload(payload, &lp));
                    EXPECT_TRUE(lp.complete);
                    ASSERT_GT(lp.point_count, 0u);
                    EXPECT_EQ(lp.points.size(), lp.point_count);
                    bool any_nonzero_real = false;
                    bool all_fake_12m_circle = true;
                    for (const auto& pt : lp.points) {
                        EXPECT_TRUE(std::isfinite(pt.x));
                        EXPECT_TRUE(std::isfinite(pt.y));
                        EXPECT_TRUE(std::isfinite(pt.z));
                        EXPECT_TRUE(std::isfinite(pt.intensity));
                        const float r = std::hypot(pt.x, pt.y);
                        if (r > 0.1f || std::abs(pt.z) > 0.1f) any_nonzero_real = true;
                        if (std::abs(r - 12.0f) > 0.05f || std::abs(pt.z - (-1.2f)) > 0.05f) {
                            all_fake_12m_circle = false;
                        }
                    }
                    EXPECT_TRUE(any_nonzero_real);
                    EXPECT_FALSE(all_fake_12m_circle);
                    ++lidar_scans_decoded;
                } else if (sm.sensor_kind == ipc::IpcSensorKind::kChassis) {
                    ipc::IpcChassisPayload ch{};
                    ASSERT_TRUE(ipc::DecodeChassisPayload(payload, &ch));
                    EXPECT_TRUE(ch.has_extended);
                    if (ch.wheels.size() == 4u) {
                        ++chassis_with_wheels;
                    }
                }
                ++step_samples;
            } else if (rf.header.msg_type == WireMessageType::kStepResponse) {
                ASSERT_TRUE(ipc::DecodeStepResp(rf.payload, &step_resp));
                done = true;
            }
        }
        EXPECT_EQ(step_resp.error, SimErrorCode::kOk);
        EXPECT_GT(step_resp.step_wall_ms, 0.0);

        for (const auto& l : leases) {
            ASSERT_EQ(conn->SendFrame(ipc::MakeFrame(WireMessageType::kReleaseLease,
                                                     ipc::EncodeReleaseLease(l), req_id++, run_id,
                                                     step_resp.t_end)),
                      SimErrorCode::kOk);
        }
        ipc::BarrierAckMsg back{};
        back.run_id = run_id;
        back.request_id = step_req_id;
        back.step_index = step_resp.step_index;
        back.achieved_level = CompletionLevel::kCallbackCompleted;
        back.status = SimErrorCode::kOk;
        back.received_samples = step_samples;
        ASSERT_EQ(conn->SendFrame(ipc::MakeFrame(WireMessageType::kBarrierAck,
                                                 ipc::EncodeBarrierAck(back), step_req_id, run_id,
                                                 step_resp.t_end)),
                  SimErrorCode::kOk);
    }

    EXPECT_EQ(front_cam_full_frames, 3u);
    EXPECT_EQ(rear_cam_full_frames, 2u);
    EXPECT_EQ(lidar_scans_decoded, 1u);
    EXPECT_GT(chassis_with_wheels, 0u);

    ASSERT_EQ(conn->SendFrame(ipc::MakeControlFrame(ipc::ControlOp::kStopReq, {}, req_id++, run_id)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    ASSERT_EQ(conn->SendFrame(
                  ipc::MakeControlFrame(ipc::ControlOp::kDisconnectReq, {}, req_id++, run_id)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);

    shm.Close();
    conn->Close();

    int server_rc = -1;
    ASSERT_TRUE(server.WaitForExit(&server_rc, 10000)) << "Server hung:\n" << server.Output();
    EXPECT_EQ(server_rc, 0) << server.Output();
}

// ============================================================================
// Test 5: Pre-Step release_wall_ns -> Positive HIL compute_latency_ns > 0
// ============================================================================

TEST(CrossProcessIpcTest, HilComputeLatencyPositiveAndPreStepReleaseWallNs) {
    ASSERT_TRUE(fs::exists(BinPath("gs_sim_nogpu"))) << "Missing " << BinPath("gs_sim_nogpu");
    ASSERT_TRUE(fs::exists(RunYamlPath())) << "Missing " << RunYamlPath();

    ChildProcess server;
    ASSERT_TRUE(server.Start({
        BinPath("gs_sim_nogpu"),
        "--serve-tcp", "0",
        "--max-sessions", "1",
    }));
    ASSERT_TRUE(server.WaitForOutputContains("Listening TCP 127.0.0.1:", 5000))
        << "Server output:\n" << server.Output();

    const uint16_t bound_port = ParseListeningTcpPort(server.Output());
    ASSERT_GT(bound_port, 0u);

    // Connect using host+port overload of ConnectTcpWithRetry
    auto conn = ipc::ConnectTcpWithRetry("127.0.0.1", bound_port, 5000);
    ASSERT_NE(conn, nullptr);

    uint64_t req_id = 1;
    WireFrame rf{};

    ipc::ConnectReq creq{};
    creq.client_name = "hil_compute_latency_test";
    creq.requested_roles = static_cast<uint32_t>(ClientRole::kAdvancingClient);
    creq.prefer_shm = false;
    creq.hil_mode = true;
    ASSERT_EQ(conn->SendFrame(ipc::MakeFrame(WireMessageType::kConnect,
                                             ipc::EncodeConnectReq(creq), req_id++)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    ipc::ConnectAck cack{};
    ASSERT_TRUE(ipc::DecodeConnectAck(rf.payload, &cack));
    ASSERT_EQ(cack.status, SimErrorCode::kOk);
    RunBatchId run_id = cack.run_id;

    ipc::LoadConfigReq lreq{};
    lreq.config_path = RunYamlPath();
    ASSERT_EQ(conn->SendFrame(ipc::MakeControlFrame(
                  ipc::ControlOp::kLoadConfigReq, ipc::EncodeLoadConfigReq(lreq), req_id++, run_id)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 10000), SimErrorCode::kOk);
    ipc::ControlOp op = ipc::ControlOp::kInvalid;
    std::vector<uint8_t> body;
    ipc::LifecycleResp lresp{};
    ASSERT_TRUE(ipc::ParseControlFrame(rf, &op, &body));
    ASSERT_EQ(op, ipc::ControlOp::kLoadConfigResp);
    ASSERT_TRUE(ipc::DecodeLifecycleResp(body, &lresp));
    ASSERT_EQ(lresp.status, SimErrorCode::kOk);
    run_id = lresp.run_id;

    ipc::SubscribeReq sub_req{};
    sub_req.sensor_ids = {"cameras"};
    sub_req.hil_mode = true;
    ASSERT_EQ(conn->SendFrame(ipc::MakeFrame(WireMessageType::kSubscribe,
                                             ipc::EncodeSubscribeReq(sub_req), req_id++, run_id)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    ipc::SubscribeAckMsg sub_ack{};
    ASSERT_TRUE(ipc::DecodeSubscribeAck(rf.payload, &sub_ack));
    ASSERT_EQ(sub_ack.status, SimErrorCode::kOk);
    ASSERT_TRUE(sub_ack.has_hil_catalog);

    HilStreamCatalog catalog{};
    catalog.run_batch = sub_ack.run_id;
    catalog.sync_group_id = sub_ack.hil_sync_group_id;
    catalog.config_version = sub_ack.hil_config_version;
    catalog.calibration_version = sub_ack.hil_calibration_version;
    catalog.strict_mode = sub_ack.hil_strict_mode;
    catalog.budget = sub_ack.hil_budget;
    for (const auto& hs : sub_ack.hil_streams) {
        ASSERT_EQ(catalog.AddStream(hs), SimErrorCode::kOk);
    }
    ASSERT_EQ(catalog.Freeze(), SimErrorCode::kOk);

    HilFrameAssembler assembler(catalog, 64);
    PtpClockStatus ptp{};
    ptp.locked = true;
    ptp.mapping_version = 1;
    ptp.offset_ns = 0;
    ptp.error_bound_ns = 0;
    assembler.SetPtpStatus(ptp);

    ASSERT_EQ(conn->SendFrame(ipc::MakeControlFrame(ipc::ControlOp::kStartReq, {}, req_id++, run_id)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);

    uint32_t confirmed_groups = 0;
    uint32_t full_resolution_streams_verified = 0;

    for (uint32_t step = 1; step <= 3; ++step) {
        ipc::StepReqMsg sreq{};
        sreq.expected_step = step;
        ASSERT_EQ(conn->SendFrame(ipc::MakeFrame(WireMessageType::kStepRequest,
                                                 ipc::EncodeStepReq(sreq), req_id++, run_id)),
                  SimErrorCode::kOk);

        bool got_step_resp = false;
        while (!got_step_resp) {
            ASSERT_EQ(conn->RecvFrame(&rf, 10000), SimErrorCode::kOk);
            if (rf.header.msg_type == WireMessageType::kEventNotice) {
                ipc::ControlOp cop = ipc::ControlOp::kInvalid;
                std::vector<uint8_t> cbody;
                ASSERT_TRUE(ipc::ParseControlFrame(rf, &cop, &cbody));
                if (cop == ipc::ControlOp::kHilGroupManifest) {
                    FrameGroupManifest man{};
                    ASSERT_TRUE(ipc::DecodeHilGroupManifest(cbody, &man));
                    ASSERT_EQ(assembler.RegisterExpectedGroup(man), SimErrorCode::kOk);
                    ASSERT_EQ(assembler.MarkGroupReleased(man.key.frame_group_id,
                                                          man.release_wall_ns),
                              SimErrorCode::kOk);
                }
            } else if (rf.header.msg_type == WireMessageType::kSensorSample) {
                ipc::WireSampleKind kind{};
                ASSERT_TRUE(ipc::PeekWireSampleKind(rf.payload, &kind));
                if (kind == ipc::WireSampleKind::kHilFragment) {
                    HilFrameFragment frag{};
                    ASSERT_TRUE(ipc::DecodeHilFragment(rf.payload, &frag));
                    ASSERT_EQ(assembler.IngestFragment(frag, MonotonicNowNs()), SimErrorCode::kOk);
                }
            } else if (rf.header.msg_type == WireMessageType::kStepResponse) {
                ipc::StepRespMsg sresp{};
                ASSERT_TRUE(ipc::DecodeStepResp(rf.payload, &sresp));
                EXPECT_EQ(sresp.error, SimErrorCode::kOk);
                got_step_resp = true;
            }
        }

        auto delivered = assembler.TakeDeliveredGroups();
        for (const auto& g : delivered) {
            for (const auto& skv : g.streams) {
                EXPECT_GT(skv.second.data.size(), 65536u);
                if (skv.second.camera_id == "front") {
                    EXPECT_EQ(skv.second.data.size(), 1920u * 1080u * 3u);
                    ++full_resolution_streams_verified;
                } else if (skv.second.camera_id == "rear") {
                    EXPECT_EQ(skv.second.data.size(), (1280u * 1080u * 3u) / 2u);
                    ++full_resolution_streams_verified;
                }
            }
        }

        auto acks = assembler.TakeDeliveryAcks();
        for (const auto& ack : acks) {
            ASSERT_EQ(conn->SendFrame(ipc::MakeFrame(WireMessageType::kDeliveryAck,
                                                     ipc::EncodeDeliveryAck(ack), req_id++, run_id,
                                                     ack.key.sample_time)),
                      SimErrorCode::kOk);
            ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
            ipc::ControlOp cop = ipc::ControlOp::kInvalid;
            std::vector<uint8_t> cbody;
            ipc::DeliveryAckConfirmMsg conf{};
            ASSERT_TRUE(ipc::ParseControlFrame(rf, &cop, &cbody));
            ASSERT_EQ(cop, ipc::ControlOp::kDeliveryAckConfirm);
            ASSERT_TRUE(ipc::DecodeDeliveryAckConfirm(cbody, &conf));
            EXPECT_EQ(conf.status, SimErrorCode::kOk) << conf.reason;
            EXPECT_TRUE(conf.delivery_ok);
            EXPECT_TRUE(conf.ack_ok);
            EXPECT_GT(conf.compute_latency_ns, 0)
                << "compute_latency_ns must reflect real pre-step compute time (never hardcoded 0)";
            EXPECT_GE(conf.delivery_latency_ns, conf.compute_latency_ns);
            ++confirmed_groups;
        }
    }

    EXPECT_EQ(confirmed_groups, 4u);
    EXPECT_EQ(full_resolution_streams_verified, 5u);

    ASSERT_EQ(conn->SendFrame(ipc::MakeControlFrame(ipc::ControlOp::kStopReq, {}, req_id++, run_id)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    ASSERT_EQ(conn->SendFrame(
                  ipc::MakeControlFrame(ipc::ControlOp::kDisconnectReq, {}, req_id++, run_id)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    conn->Close();

    int server_rc = -1;
    ASSERT_TRUE(server.WaitForExit(&server_rc, 10000)) << "Server hung:\n" << server.Output();
    EXPECT_EQ(server_rc, 0) << server.Output();
}

// ============================================================================
// Test 6: Concurrent kAdvancingClient + kObserver Sharing, Role Conflict &
//         Synchronized Sample Broadcast + BarrierAck / ReleaseLease Tracking
// ============================================================================

TEST(CrossProcessIpcTest, ConcurrentAdvancingAndObserverClientsWithLeaseAndBarrierTracking) {
    ASSERT_TRUE(fs::exists(BinPath("gs_sim_nogpu"))) << "Missing " << BinPath("gs_sim_nogpu");
    ASSERT_TRUE(fs::exists(RunYamlPath())) << "Missing " << RunYamlPath();

    ScopedSocketPath sock("uds_multi_client");

    // 3 sessions: advancing client + rejected duplicate advancing client + concurrent observer
    ChildProcess server;
    ASSERT_TRUE(server.Start({
        BinPath("gs_sim_nogpu"),
        "--serve-uds", sock.path,
        "--max-sessions", "3",
    }));
    ASSERT_TRUE(server.WaitForOutputContains("Listening UDS", 5000))
        << "Server output:\n" << server.Output();

    // 1. Connect primary advancing client
    auto adv_conn = ipc::ConnectUdsWithRetry(sock.path, 5000);
    ASSERT_NE(adv_conn, nullptr);

    uint64_t adv_req = 1;
    WireFrame rf{};
    ipc::ConnectReq adv_creq{};
    adv_creq.client_name = "advancing_client";
    adv_creq.requested_roles = ClientRole::kAdvancingClient | ClientRole::kControlClient;
    adv_creq.prefer_shm = true;
    ASSERT_EQ(adv_conn->SendFrame(ipc::MakeFrame(WireMessageType::kConnect,
                                                 ipc::EncodeConnectReq(adv_creq), adv_req++)),
              SimErrorCode::kOk);
    ASSERT_EQ(adv_conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    ipc::ConnectAck adv_cack{};
    ASSERT_TRUE(ipc::DecodeConnectAck(rf.payload, &adv_cack));
    ASSERT_EQ(adv_cack.status, SimErrorCode::kOk);
    ASSERT_TRUE(adv_cack.supports_shm);
    ShmRingChannel adv_shm;
    ASSERT_EQ(adv_shm.Open(adv_cack.shm_name), SimErrorCode::kOk);

    // Load config, subscribe, and start on advancing client
    ipc::LoadConfigReq lreq{};
    lreq.config_path = RunYamlPath();
    ASSERT_EQ(adv_conn->SendFrame(ipc::MakeControlFrame(
                  ipc::ControlOp::kLoadConfigReq, ipc::EncodeLoadConfigReq(lreq), adv_req++)),
              SimErrorCode::kOk);
    ASSERT_EQ(adv_conn->RecvFrame(&rf, 10000), SimErrorCode::kOk);
    ipc::ControlOp op = ipc::ControlOp::kInvalid;
    std::vector<uint8_t> body;
    ipc::LifecycleResp lresp{};
    ASSERT_TRUE(ipc::ParseControlFrame(rf, &op, &body));
    ASSERT_EQ(op, ipc::ControlOp::kLoadConfigResp);
    ASSERT_TRUE(ipc::DecodeLifecycleResp(body, &lresp));
    ASSERT_EQ(lresp.status, SimErrorCode::kOk);
    const RunBatchId run_id = lresp.run_id;

    ipc::SubscribeReq sub_req{};
    sub_req.sensor_ids = {"*"};
    ASSERT_EQ(adv_conn->SendFrame(ipc::MakeFrame(WireMessageType::kSubscribe,
                                                 ipc::EncodeSubscribeReq(sub_req), adv_req++,
                                                 run_id)),
              SimErrorCode::kOk);
    ASSERT_EQ(adv_conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    ASSERT_EQ(rf.header.msg_type, WireMessageType::kSubscribeAck);

    ASSERT_EQ(adv_conn->SendFrame(
                  ipc::MakeControlFrame(ipc::ControlOp::kStartReq, {}, adv_req++, run_id)),
              SimErrorCode::kOk);
    ASSERT_EQ(adv_conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);

    // 2. Verify a second concurrent kAdvancingClient is rejected with kRoleConflict
    {
        auto dup_conn = ipc::ConnectUdsWithRetry(sock.path, 5000);
        ASSERT_NE(dup_conn, nullptr);
        ipc::ConnectReq dup_creq{};
        dup_creq.client_name = "duplicate_advancing";
        dup_creq.requested_roles = static_cast<uint32_t>(ClientRole::kAdvancingClient);
        dup_creq.prefer_shm = false;
        ASSERT_EQ(dup_conn->SendFrame(ipc::MakeFrame(WireMessageType::kConnect,
                                                     ipc::EncodeConnectReq(dup_creq), 1)),
                  SimErrorCode::kOk);
        WireFrame dup_rf{};
        ASSERT_EQ(dup_conn->RecvFrame(&dup_rf, 5000), SimErrorCode::kOk);
        ASSERT_EQ(dup_rf.header.msg_type, WireMessageType::kConnectAck);
        ipc::ConnectAck dup_cack{};
        ASSERT_TRUE(ipc::DecodeConnectAck(dup_rf.payload, &dup_cack));
        EXPECT_EQ(dup_cack.status, SimErrorCode::kRoleConflict);
        dup_conn->Close();
    }

    // 3. Connect concurrent kObserver client sharing the same SimEngineApp
    auto obs_conn = ipc::ConnectUdsWithRetry(sock.path, 5000);
    ASSERT_NE(obs_conn, nullptr);
    uint64_t obs_req = 1;
    ipc::ConnectReq obs_creq{};
    obs_creq.client_name = "passive_observer";
    obs_creq.requested_roles = static_cast<uint32_t>(ClientRole::kObserver);
    obs_creq.prefer_shm = true;
    ASSERT_EQ(obs_conn->SendFrame(ipc::MakeFrame(WireMessageType::kConnect,
                                                 ipc::EncodeConnectReq(obs_creq), obs_req++)),
              SimErrorCode::kOk);
    WireFrame obs_rf{};
    ASSERT_EQ(obs_conn->RecvFrame(&obs_rf, 5000), SimErrorCode::kOk);
    ipc::ConnectAck obs_cack{};
    ASSERT_TRUE(ipc::DecodeConnectAck(obs_rf.payload, &obs_cack));
    ASSERT_EQ(obs_cack.status, SimErrorCode::kOk);
    ASSERT_TRUE(obs_cack.supports_shm);
    EXPECT_EQ(obs_cack.run_id, run_id);
    ShmRingChannel obs_shm;
    ASSERT_EQ(obs_shm.Open(obs_cack.shm_name), SimErrorCode::kOk);

    // Observer subscribes to "*"
    ASSERT_EQ(obs_conn->SendFrame(ipc::MakeFrame(WireMessageType::kSubscribe,
                                                 ipc::EncodeSubscribeReq(sub_req), obs_req++,
                                                 run_id)),
              SimErrorCode::kOk);
    ASSERT_EQ(obs_conn->RecvFrame(&obs_rf, 5000), SimErrorCode::kOk);
    ipc::SubscribeAckMsg obs_sub_ack{};
    ASSERT_TRUE(ipc::DecodeSubscribeAck(obs_rf.payload, &obs_sub_ack));
    ASSERT_EQ(obs_sub_ack.status, SimErrorCode::kOk);
    ASSERT_FALSE(obs_sub_ack.streams.empty());

    // Observer attempting to advance simulation MUST be rejected with kRoleConflict
    {
        ipc::StepReqMsg bad_step{};
        bad_step.expected_step = 1;
        ASSERT_EQ(obs_conn->SendFrame(ipc::MakeFrame(WireMessageType::kStepRequest,
                                                     ipc::EncodeStepReq(bad_step), obs_req++,
                                                     run_id)),
                  SimErrorCode::kOk);
        ASSERT_EQ(obs_conn->RecvFrame(&obs_rf, 5000), SimErrorCode::kOk);
        ASSERT_EQ(obs_rf.header.msg_type, WireMessageType::kStepResponse);
        ipc::StepRespMsg bad_resp{};
        ASSERT_TRUE(ipc::DecodeStepResp(obs_rf.payload, &bad_resp));
        EXPECT_EQ(bad_resp.error, SimErrorCode::kRoleConflict);
    }

    // 4. Drive 3 steps on advancing client while observer concurrently receives broadcast steps
    std::vector<uint32_t> obs_step_counts;
    std::vector<uint64_t> obs_step_indices;
    std::vector<std::string> obs_sensor_seq_log;
    std::atomic<bool> obs_ok{true};

    std::thread obs_thread([&]() {
        for (uint32_t s = 0; s < 3; ++s) {
            uint32_t count = 0;
            bool got_resp = false;
            ipc::StepRespMsg sresp{};
            std::vector<BufferLease> leases;
            while (!got_resp) {
                WireFrame frame{};
                if (obs_conn->RecvFrame(&frame, 10000) != SimErrorCode::kOk) {
                    obs_ok.store(false);
                    return;
                }
                if (frame.header.msg_type == WireMessageType::kSensorSample) {
                    ipc::SensorSampleMsg sm{};
                    if (!ipc::DecodeStandardSample(frame.payload, &sm)) {
                        obs_ok.store(false);
                        return;
                    }
                    std::vector<uint8_t> payload;
                    if (sm.payload_in_shm) {
                        uint64_t seq = 0;
                        if (obs_shm.Pop(&payload, &seq) != SimErrorCode::kOk || seq != sm.shm_seq) {
                            obs_ok.store(false);
                            return;
                        }
                    } else {
                        payload = std::move(sm.inline_payload);
                    }
                    const bool crc_ok = sm.payload_in_shm
                                            ? (sm.checksum == 0u ||
                                               HilEdfSender::ComputeChecksum(payload) == sm.checksum)
                                            : (HilEdfSender::ComputeChecksum(payload) == sm.checksum);
                    if (!crc_ok || !sm.header.lease.IsValid()) {
                        obs_ok.store(false);
                        return;
                    }
                    leases.push_back(sm.header.lease);
                    obs_sensor_seq_log.push_back(sm.header.sensor_id + "#" +
                                                 std::to_string(sm.header.sequence));
                    ++count;
                } else if (frame.header.msg_type == WireMessageType::kStepResponse) {
                    if (!ipc::DecodeStepResp(frame.payload, &sresp)) {
                        obs_ok.store(false);
                        return;
                    }
                    got_resp = true;
                }
            }
            for (const auto& l : leases) {
                obs_conn->SendFrame(ipc::MakeFrame(WireMessageType::kReleaseLease,
                                                   ipc::EncodeReleaseLease(l), obs_req++, run_id,
                                                   sresp.t_end));
            }
            ipc::BarrierAckMsg back{};
            back.run_id = run_id;
            back.request_id = sresp.request_id;
            back.step_index = sresp.step_index;
            back.achieved_level = CompletionLevel::kCallbackCompleted;
            back.status = SimErrorCode::kOk;
            back.received_samples = count;
            obs_conn->SendFrame(ipc::MakeFrame(WireMessageType::kBarrierAck,
                                               ipc::EncodeBarrierAck(back), sresp.request_id,
                                               run_id, sresp.t_end));
            obs_step_counts.push_back(count);
            obs_step_indices.push_back(sresp.step_index);
        }
    });
    struct ObserverThreadGuard {
        std::thread& t;
        SocketWireTransport* conn;
        ~ObserverThreadGuard() {
            if (t.joinable()) {
                if (conn) conn->Close();
                t.join();
            }
        }
    } obs_guard{obs_thread, obs_conn.get()};

    std::vector<uint32_t> adv_step_counts;
    std::vector<uint64_t> adv_step_indices;
    std::vector<std::string> adv_sensor_seq_log;

    for (uint32_t step = 1; step <= 3; ++step) {
        const uint64_t step_req_id = adv_req++;
        ipc::StepReqMsg sreq{};
        sreq.expected_step = step;
        ASSERT_EQ(adv_conn->SendFrame(ipc::MakeFrame(WireMessageType::kStepRequest,
                                                     ipc::EncodeStepReq(sreq), step_req_id,
                                                     run_id)),
                  SimErrorCode::kOk);
        uint32_t count = 0;
        bool got_resp = false;
        ipc::StepRespMsg sresp{};
        std::vector<BufferLease> leases;
        while (!got_resp) {
            ASSERT_EQ(adv_conn->RecvFrame(&rf, 10000), SimErrorCode::kOk);
            if (rf.header.msg_type == WireMessageType::kSensorSample) {
                ipc::SensorSampleMsg sm{};
                ASSERT_TRUE(ipc::DecodeStandardSample(rf.payload, &sm));
                std::vector<uint8_t> payload;
                if (sm.payload_in_shm) {
                    uint64_t seq = 0;
                    ASSERT_EQ(adv_shm.Pop(&payload, &seq), SimErrorCode::kOk);
                    EXPECT_EQ(seq, sm.shm_seq);
                } else {
                    payload = std::move(sm.inline_payload);
                }
                if (sm.payload_in_shm) {
                    EXPECT_EQ(sm.checksum, 0u);
                } else {
                    EXPECT_EQ(HilEdfSender::ComputeChecksum(payload), sm.checksum);
                }
                EXPECT_TRUE(sm.header.lease.IsValid());
                leases.push_back(sm.header.lease);
                adv_sensor_seq_log.push_back(sm.header.sensor_id + "#" +
                                             std::to_string(sm.header.sequence));
                ++count;
            } else if (rf.header.msg_type == WireMessageType::kStepResponse) {
                ASSERT_TRUE(ipc::DecodeStepResp(rf.payload, &sresp));
                got_resp = true;
            }
        }
        EXPECT_EQ(sresp.error, SimErrorCode::kOk);
        for (const auto& l : leases) {
            ASSERT_EQ(adv_conn->SendFrame(ipc::MakeFrame(WireMessageType::kReleaseLease,
                                                         ipc::EncodeReleaseLease(l), adv_req++,
                                                         run_id, sresp.t_end)),
                      SimErrorCode::kOk);
        }
        ipc::BarrierAckMsg back{};
        back.run_id = run_id;
        back.request_id = step_req_id;
        back.step_index = sresp.step_index;
        back.achieved_level = CompletionLevel::kCallbackCompleted;
        back.status = SimErrorCode::kOk;
        back.received_samples = count;
        ASSERT_EQ(adv_conn->SendFrame(ipc::MakeFrame(WireMessageType::kBarrierAck,
                                                     ipc::EncodeBarrierAck(back), step_req_id,
                                                     run_id, sresp.t_end)),
                  SimErrorCode::kOk);
        adv_step_counts.push_back(count);
        adv_step_indices.push_back(sresp.step_index);
    }

    obs_thread.join();
    ASSERT_TRUE(obs_ok.load()) << "Observer thread failed while receiving synchronized broadcast";

    // Both clients must have received identical synchronized samples [4, 5, 7]
    const std::vector<uint32_t> expected_counts = {4u, 5u, 7u};
    EXPECT_EQ(adv_step_counts, expected_counts);
    EXPECT_EQ(obs_step_counts, expected_counts);
    EXPECT_EQ(obs_step_indices, adv_step_indices);
    EXPECT_EQ(obs_sensor_seq_log, adv_sensor_seq_log);

    // Clean disconnect of observer first (must NOT stop simulation), then advancing client
    ASSERT_EQ(obs_conn->SendFrame(
                  ipc::MakeControlFrame(ipc::ControlOp::kDisconnectReq, {}, obs_req++, run_id)),
              SimErrorCode::kOk);
    ASSERT_EQ(obs_conn->RecvFrame(&obs_rf, 5000), SimErrorCode::kOk);
    obs_shm.Close();
    obs_conn->Close();

    ASSERT_EQ(adv_conn->SendFrame(
                  ipc::MakeControlFrame(ipc::ControlOp::kStopReq, {}, adv_req++, run_id)),
              SimErrorCode::kOk);
    ASSERT_EQ(adv_conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    ASSERT_EQ(adv_conn->SendFrame(
                  ipc::MakeControlFrame(ipc::ControlOp::kDisconnectReq, {}, adv_req++, run_id)),
              SimErrorCode::kOk);
    ASSERT_EQ(adv_conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    adv_shm.Close();
    adv_conn->Close();

    int server_rc = -1;
    ASSERT_TRUE(server.WaitForExit(&server_rc, 10000)) << "Server hung:\n" << server.Output();
    EXPECT_EQ(server_rc, 0) << server.Output();
    EXPECT_NE(server.Output().find("sessions=3"), std::string::npos) << server.Output();
}

// ============================================================================
// Test 6 (T3-1): Full IMU gyro + GNSS vel/fix + GroundTruth 3D bboxes,
//                Real StepRespMsg physics_ms/sensor_cpu_ms Telemetry,
//                Checkpoint/RestoreCheckpoint RPC & Dynamic PacingUpdate
// ============================================================================
TEST(CrossProcessIpcTest, CompleteSensorSerializationImuGnssGroundTruthTelemetryAndCheckpointRpc) {
    // Write a temporary config directory extending docs/examples with IMU & GNSS sensors.
    const fs::path tmp_dir =
        fs::temp_directory_path() / ("gs_sim_ipc_full_sensors_" + std::to_string(::getpid()));
    fs::remove_all(tmp_dir);
    ASSERT_TRUE(fs::create_directories(tmp_dir));
    struct DirCleanup {
        fs::path p;
        ~DirCleanup() { std::error_code ec; fs::remove_all(p, ec); }
    } cleanup{tmp_dir};

    const fs::path ex_dir = fs::path(GS_SOURCE_DIR) / "docs/examples";
    fs::copy_file(ex_dir / "engine.yaml", tmp_dir / "engine.yaml",
                  fs::copy_options::overwrite_existing);
    fs::copy_file(ex_dir / "rig.yaml", tmp_dir / "rig.yaml",
                  fs::copy_options::overwrite_existing);
    fs::copy_file(ex_dir / "run.yaml", tmp_dir / "run.yaml",
                  fs::copy_options::overwrite_existing);
    {
        std::ofstream sf(tmp_dir / "sensors.yaml");
        sf << "schema_version: 1\n"
           << "sensors:\n"
           << "  chassis:\n"
           << "    type: chassis\n"
           << "    frequency_hz: 100\n"
           << "    phase_s: 0\n"
           << "    measurement: ideal\n"
           << "    fields: all\n"
           << "  imu0:\n"
           << "    type: imu\n"
           << "    calibration: builtin/imu\n"
           << "    frequency_hz: 100\n"
           << "    phase_s: 0\n"
           << "    measurement: ideal\n"
           << "  gnss0:\n"
           << "    type: gnss\n"
           << "    calibration: builtin/gnss\n"
           << "    frequency_hz: 30\n"
           << "    phase_s: 0\n"
           << "    measurement: ideal\n";
    }

    ScopedSocketPath sock("full_sensors_cp");
    ChildProcess server;
    ASSERT_TRUE(server.Start({BinPath("gs_sim_nogpu"), "--serve-uds", sock.path, "--config",
                              (tmp_dir / "run.yaml").string(), "--max-sessions", "1"}));
    ASSERT_TRUE(server.WaitForOutputContains("Listening UDS", 5000)) << server.Output();

    auto conn = ipc::ConnectUdsWithRetry(sock.path, 5000);
    ASSERT_NE(conn, nullptr);

    uint64_t req_id = 1;
    ipc::ConnectReq creq{};
    creq.client_name = "full_sensor_test";
    creq.protocol_version = kWireProtocolVersion;
    creq.requested_roles = static_cast<uint32_t>(ClientRole::kAdvancingClient) |
                           static_cast<uint32_t>(ClientRole::kControlClient) |
                           static_cast<uint32_t>(ClientRole::kExternalEvaluator);
    creq.prefer_shm = true;
    ASSERT_EQ(conn->SendFrame(ipc::MakeFrame(WireMessageType::kConnect,
                                             ipc::EncodeConnectReq(creq), req_id++)),
              SimErrorCode::kOk);
    WireFrame rf{};
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    ipc::ConnectAck cack{};
    ASSERT_TRUE(ipc::DecodeConnectAck(rf.payload, &cack));
    ASSERT_EQ(cack.status, SimErrorCode::kOk);
    const RunBatchId run_id = cack.run_id;

    ShmRingChannel shm;
    ASSERT_TRUE(cack.supports_shm);
    ASSERT_EQ(shm.Open(cack.shm_name), SimErrorCode::kOk);

    ipc::SubscribeReq sub_req{};
    sub_req.sensor_ids = {"*"};
    sub_req.include_ground_truth = true;
    ASSERT_EQ(conn->SendFrame(ipc::MakeFrame(WireMessageType::kSubscribe,
                                             ipc::EncodeSubscribeReq(sub_req), req_id++, run_id)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    ipc::SubscribeAckMsg sack{};
    ASSERT_TRUE(ipc::DecodeSubscribeAck(rf.payload, &sack));
    ASSERT_EQ(sack.status, SimErrorCode::kOk);

    // Execute 2 steps and decode IMU (with gyro), GNSS (with vel & fix), and GroundTruth 3D bboxes.
    uint32_t imu_samples = 0;
    uint32_t gnss_samples = 0;
    uint32_t gt_samples = 0;
    RationalTime time_at_step2{0, 1};

    auto run_one_step = [&](uint64_t expected_step, ipc::StepRespMsg* out_resp) {
        const uint64_t sreq_id = req_id++;
        ipc::StepReqMsg sreq{};
        sreq.expected_step = expected_step;
        ASSERT_EQ(conn->SendFrame(ipc::MakeFrame(WireMessageType::kStepRequest,
                                                 ipc::EncodeStepReq(sreq), sreq_id, run_id)),
                  SimErrorCode::kOk);
        bool got_resp = false;
        uint32_t rx_count = 0;
        std::vector<BufferLease> leases;
        while (!got_resp) {
            ASSERT_EQ(conn->RecvFrame(&rf, 10000), SimErrorCode::kOk);
            if (rf.header.msg_type == WireMessageType::kSensorSample) {
                ipc::SensorSampleMsg sm{};
                ASSERT_TRUE(ipc::DecodeStandardSample(rf.payload, &sm));
                ShmSpan span{};
                const uint8_t* ptr = nullptr;
                size_t sz = 0;
                bool used_shm = false;
                if (sm.payload_in_shm) {
                    ASSERT_EQ(shm.Peek(&span), SimErrorCode::kOk);
                    EXPECT_EQ(span.seq, sm.shm_seq);
                    ptr = span.data;
                    sz = span.size;
                    used_shm = true;
                } else {
                    ptr = sm.inline_payload.data();
                    sz = sm.inline_payload.size();
                }

                if (sm.sensor_kind == ipc::IpcSensorKind::kImu) {
                    WireImuPayload imu{};
                    ASSERT_TRUE(DecodeWireImuPayload(ptr, sz, &imu));
                    EXPECT_TRUE(imu.has_gyro);
                    EXPECT_TRUE(std::isfinite(imu.accel_z));
                    EXPECT_TRUE(std::isfinite(imu.gyro_x));
                    EXPECT_TRUE(std::isfinite(imu.gyro_y));
                    EXPECT_TRUE(std::isfinite(imu.gyro_z));
                    ++imu_samples;
                } else if (sm.sensor_kind == ipc::IpcSensorKind::kGnss) {
                    WireGnssPayload gnss{};
                    ASSERT_TRUE(DecodeWireGnssPayload(ptr, sz, &gnss));
                    EXPECT_TRUE(gnss.has_velocity_and_fix);
                    // builtin/straight_road_v1 has no georef -> GnssFixStatus::kNoGeoref (1).
                    EXPECT_EQ(gnss.fix_status, 1u);
                    EXPECT_FALSE(gnss.valid);
                    EXPECT_TRUE(std::isfinite(gnss.lat_deg));
                    EXPECT_TRUE(std::isfinite(gnss.lon_deg));
                    EXPECT_TRUE(std::isfinite(gnss.vel_east_mps));
                    EXPECT_TRUE(std::isfinite(gnss.vel_north_mps));
                    EXPECT_TRUE(std::isfinite(gnss.vel_up_mps));
                    ++gnss_samples;
                } else if (sm.sensor_kind == ipc::IpcSensorKind::kGroundTruth) {
                    WireGroundTruthPayload gt{};
                    ASSERT_TRUE(DecodeWireGroundTruthPayload(ptr, sz, &gt));
                    ASSERT_FALSE(gt.boxes.empty());
                    bool found_ego = false;
                    for (const auto& b : gt.boxes) {
                        EXPECT_GT(b.half_extent_x, 0.0f);
                        EXPECT_GT(b.half_extent_y, 0.0f);
                        EXPECT_GT(b.half_extent_z, 0.0f);
                        if (b.is_ego) found_ego = true;
                    }
                    EXPECT_TRUE(found_ego);
                    ++gt_samples;
                }

                if (used_shm) shm.Release(span);
                leases.push_back(sm.header.lease);
                ++rx_count;
            } else if (rf.header.msg_type == WireMessageType::kStepResponse) {
                ASSERT_TRUE(ipc::DecodeStepResp(rf.payload, out_resp));
                got_resp = true;
            }
        }
        EXPECT_EQ(out_resp->error, SimErrorCode::kOk);
        for (const auto& l : leases) {
            ASSERT_EQ(conn->SendFrame(ipc::MakeFrame(WireMessageType::kReleaseLease,
                                                     ipc::EncodeReleaseLease(l), req_id++, run_id)),
                      SimErrorCode::kOk);
        }
        ipc::BarrierAckMsg back{};
        back.run_id = out_resp->run_id;
        back.request_id = sreq_id;
        back.step_index = out_resp->step_index;
        back.received_samples = rx_count;
        back.status = SimErrorCode::kOk;
        ASSERT_EQ(conn->SendFrame(ipc::MakeFrame(WireMessageType::kBarrierAck,
                                                 ipc::EncodeBarrierAck(back), sreq_id,
                                                 out_resp->run_id, out_resp->t_end)),
                  SimErrorCode::kOk);
    };

    ipc::StepRespMsg sr1{}, sr2{};
    run_one_step(1, &sr1);
    run_one_step(2, &sr2);
    time_at_step2 = sr2.t_end;

    EXPECT_GT(sr1.step_wall_ms, 0.0);
    EXPECT_GT(sr1.physics_ms, 0.0);
    EXPECT_GT(sr1.sensor_cpu_ms, 0.0);
    EXPECT_GE(imu_samples, 6u);
    EXPECT_GE(gnss_samples, 2u);
    EXPECT_GE(gt_samples, 2u);

    // Dynamic PacingUpdate RPC advances server pacing_version from 1 -> 2.
    WirePacingUpdateMsg pmsg{};
    pmsg.run_batch = run_id;
    pmsg.pacing_version = 2;
    pmsg.first_affected_unreleased_group_id = 1;
    pmsg.cumulative_offset_ns = 5000000LL;
    ASSERT_EQ(conn->SendFrame(ipc::MakeFrame(WireMessageType::kPacingUpdate,
                                             EncodePacingUpdateMsg(pmsg), req_id++, run_id)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    ASSERT_EQ(rf.header.msg_type, WireMessageType::kPacingUpdate);
    WirePacingUpdateMsg preply{};
    ASSERT_TRUE(DecodePacingUpdateMsg(rf.payload, &preply));
    EXPECT_EQ(preply.pacing_version, 2u);
    EXPECT_EQ(preply.cumulative_offset_ns, 5000000LL);

    // Checkpoint RPC at step 2 -> step to step 3 -> RestoreCheckpoint RPC -> step again gives step 3!
    WireCheckpointReq cp_req{};
    cp_req.binary_format = true;
    ASSERT_EQ(conn->SendFrame(ipc::MakeFrame(WireMessageType::kCheckpointRequest,
                                             EncodeCheckpointReq(cp_req), req_id++, run_id)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    ASSERT_EQ(rf.header.msg_type, WireMessageType::kCheckpointResponse);
    WireCheckpointResp cp_resp{};
    ASSERT_TRUE(DecodeCheckpointResp(rf.payload, &cp_resp));
    ASSERT_EQ(cp_resp.status, SimErrorCode::kOk);
    EXPECT_EQ(cp_resp.step_index, 2u);
    EXPECT_EQ(cp_resp.logical_time, time_at_step2);
    ASSERT_FALSE(cp_resp.checkpoint_bytes.empty());

    ipc::StepRespMsg sr3{};
    run_one_step(3, &sr3);
    EXPECT_EQ(sr3.step_index, 3u);
    EXPECT_GT(sr3.t_end, time_at_step2);

    WireRestoreCheckpointReq rc_req{};
    rc_req.is_binary = true;
    rc_req.checkpoint_bytes = cp_resp.checkpoint_bytes;
    ASSERT_EQ(conn->SendFrame(ipc::MakeFrame(WireMessageType::kRestoreCheckpointRequest,
                                             EncodeRestoreCheckpointReq(rc_req), req_id++, run_id)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    ASSERT_EQ(rf.header.msg_type, WireMessageType::kRestoreCheckpointResponse);
    WireRestoreCheckpointResp rc_resp{};
    ASSERT_TRUE(DecodeRestoreCheckpointResp(rf.payload, &rc_resp));
    ASSERT_EQ(rc_resp.status, SimErrorCode::kOk);
    EXPECT_EQ(rc_resp.step_index, 2u);
    EXPECT_EQ(rc_resp.logical_time, time_at_step2);

    // Heartbeat must succeed immediately using state_mu cached snapshot.
    ASSERT_EQ(conn->SendFrame(ipc::MakeFrame(WireMessageType::kHeartbeat, {}, req_id++,
                                             rc_resp.run_id)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    ASSERT_EQ(rf.header.msg_type, WireMessageType::kHeartbeat);

    ASSERT_EQ(conn->SendFrame(ipc::MakeControlFrame(ipc::ControlOp::kDisconnectReq, {}, req_id++,
                                                    rc_resp.run_id)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    shm.Close();
    conn->Close();

    int server_rc = -1;
    ASSERT_TRUE(server.WaitForExit(&server_rc, 10000)) << server.Output();
    EXPECT_EQ(server_rc, 0) << server.Output();
}

// ============================================================================
// Test 7 (T3-4): gs_sim_hil_receiver --prefer-shm Zero-Copy SHM & Immediate DeliveryAck
// ============================================================================
TEST(CrossProcessIpcTest, UdsHilReceiverPreferShmImmediateAckAndSlabReuse) {
    ScopedSocketPath sock("hil_shm");
    ChildProcess server;
    ASSERT_TRUE(
        server.Start({BinPath("gs_sim_nogpu"), "--serve-uds", sock.path, "--max-sessions", "1"}));
    ASSERT_TRUE(server.WaitForOutputContains("Listening UDS", 5000)) << server.Output();

    ChildProcess receiver;
    ASSERT_TRUE(receiver.Start({BinPath("gs_sim_hil_receiver"), "--uds", sock.path, "--config",
                                RunYamlPath(), "--steps", "3", "--prefer-shm"}));

    int rx_rc = -1;
    ASSERT_TRUE(receiver.WaitForExit(&rx_rc, 15000)) << receiver.Output();
    EXPECT_EQ(rx_rc, 0) << "HIL SHM receiver failed:\n" << receiver.Output()
                        << "\nServer:\n" << server.Output();
    EXPECT_NE(receiver.Output().find("transport=UDS+SHM"), std::string::npos) << receiver.Output();
    EXPECT_NE(receiver.Output().find("completeness=100.0%"), std::string::npos) << receiver.Output();
    EXPECT_NE(receiver.Output().find("torn_groups=0"), std::string::npos) << receiver.Output();
    EXPECT_NE(receiver.Output().find("deadline_misses=0"), std::string::npos) << receiver.Output();
    EXPECT_EQ(receiver.Output().find("shm_frames=0"), std::string::npos) << receiver.Output();
    EXPECT_EQ(receiver.Output().find("pool_hits=0"), std::string::npos) << receiver.Output();

    int server_rc = -1;
    ASSERT_TRUE(server.WaitForExit(&server_rc, 10000)) << server.Output();
    EXPECT_EQ(server_rc, 0) << server.Output();
}

// ============================================================================
// Test 8: End-to-End Real Vulkan OPAQUE_FD -> SimEngineApp -> SimIpcServer
//         UDS SCM_RIGHTS Zero-Copy Delivery (skips gracefully in nogpu builds)
// ============================================================================
TEST(CrossProcessIpcTest, UdsRealVulkanOpaqueFdScmRightsZeroCopyDelivery) {
    const std::string gpu_server_bin = BinPath("gs_sim_server");
    if (!fs::exists(gpu_server_bin)) {
        GTEST_SKIP() << "gs_sim_server not built (GS_BUILD_GPU=OFF)";
    }

    ScopedSocketPath sock("vulkan_opaque_fd");
    ChildProcess server;
    ASSERT_TRUE(server.Start({
        gpu_server_bin,
        "--serve-uds", sock.path,
        "--max-sessions", "1",
        "--backend", "vulkan",
        "--quality", "photoreal",
        "--rt-spp", "1",
        "--render-scale", "0.1",
        "--enable-uds-external-fd",
        "--skip-camera-host-readback",
    }));
    ASSERT_TRUE(server.WaitForOutputContains("Listening UDS", 10000))
        << "Server output:\n" << server.Output();

    auto conn = ipc::ConnectUdsWithRetry(sock.path, 5000);
    ASSERT_NE(conn, nullptr);

    uint64_t req_id = 1;
    WireFrame rf{};
    ipc::ConnectReq creq{};
    creq.client_name = "opaque_fd_client";
    creq.requested_roles = static_cast<uint32_t>(ClientRole::kAdvancingClient);
    creq.prefer_shm = true;
    ASSERT_EQ(conn->SendFrame(ipc::MakeFrame(WireMessageType::kConnect,
                                             ipc::EncodeConnectReq(creq), req_id++)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    ipc::ConnectAck cack{};
    ASSERT_TRUE(ipc::DecodeConnectAck(rf.payload, &cack));
    ASSERT_EQ(cack.status, SimErrorCode::kOk);

    const fs::path tmp_run_yaml =
        fs::temp_directory_path() / ("gs_sim_opaque_fd_run_" + std::to_string(::getpid()) + ".yaml");
    {
        std::ofstream ofs(tmp_run_yaml);
        ASSERT_TRUE(ofs.is_open());
        ofs << "schema_version: 1\n"
            << "run:\n"
            << "  engine_config: " << (fs::path(GS_SOURCE_DIR) / "docs/examples/engine.yaml").string() << "\n"
            << "  rig_config: " << (fs::path(GS_SOURCE_DIR) / "docs/examples/rig.yaml").string() << "\n"
            << "  use_case: sil\n"
            << "  scene: builtin/straight_road\n"
            << "  map_package: builtin/straight_road_v1\n"
            << "  time:\n"
            << "    mode: synchronous\n"
            << "    step_period: {num: 1, den: 30}\n"
            << "    completion: CallbackCompleted\n"
            << "    step_timeout_ms: 120000\n"
            << "  seed: 42\n";
    }
    struct ScopedFileCleanup {
        fs::path p;
        ~ScopedFileCleanup() {
            std::error_code ec;
            fs::remove(p, ec);
        }
    } run_yaml_cleanup{tmp_run_yaml};

    ipc::LoadConfigReq lreq{};
    lreq.config_path = tmp_run_yaml.string();
    ASSERT_EQ(conn->SendFrame(ipc::MakeControlFrame(
                  ipc::ControlOp::kLoadConfigReq, ipc::EncodeLoadConfigReq(lreq), req_id++)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 30000), SimErrorCode::kOk);
    ipc::ControlOp op = ipc::ControlOp::kInvalid;
    std::vector<uint8_t> body;
    ipc::LifecycleResp lresp{};
    ASSERT_TRUE(ipc::ParseControlFrame(rf, &op, &body));
    ASSERT_EQ(op, ipc::ControlOp::kLoadConfigResp);
    ASSERT_TRUE(ipc::DecodeLifecycleResp(body, &lresp));
    if (lresp.status == SimErrorCode::kHardwareCapabilityMissing) {
        conn->SendFrame(ipc::MakeControlFrame(ipc::ControlOp::kDisconnectReq, {}, req_id++, 0));
        conn->RecvFrame(&rf, 2000);
        conn->Close();
        int skip_rc = -1;
        server.WaitForExit(&skip_rc, 5000);
        GTEST_SKIP() << "gs_sim_server built without Vulkan support (GS_BUILD_GPU=OFF)";
    }
    ASSERT_EQ(lresp.status, SimErrorCode::kOk);
    const RunBatchId run_id = lresp.run_id;

    ipc::SubscribeReq sub_req{};
    sub_req.sensor_ids = {"front"};
    ASSERT_EQ(conn->SendFrame(ipc::MakeFrame(WireMessageType::kSubscribe,
                                             ipc::EncodeSubscribeReq(sub_req), req_id++, run_id)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    ASSERT_EQ(rf.header.msg_type, WireMessageType::kSubscribeAck);

    ASSERT_EQ(conn->SendFrame(ipc::MakeControlFrame(ipc::ControlOp::kStartReq, {}, req_id++, run_id)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);

    ipc::StepReqMsg sreq{};
    sreq.expected_step = 1;
    sreq.step_timeout_ms = 30000;
    ASSERT_EQ(conn->SendFrame(ipc::MakeFrame(WireMessageType::kStepRequest,
                                             ipc::EncodeStepReq(sreq), req_id++, run_id)),
              SimErrorCode::kOk);

    bool got_ext_fd = false;
    bool got_step_resp = false;
    uint32_t ext_width = 0;
    uint32_t ext_height = 0;
    uint64_t ext_size = 0;
    for (int i = 0; i < 32 && !got_step_resp; ++i) {
        std::vector<int> rx_fds;
        ASSERT_EQ(conn->RecvFrameWithFds(&rf, &rx_fds, 30000), SimErrorCode::kOk);
        if (rf.header.msg_type == WireMessageType::kExternalMemoryFd) {
            WireExternalMemoryFdMsg ext{};
            ASSERT_TRUE(DecodeExternalMemoryFdMsg(rf.payload, &ext));
            ASSERT_EQ(rx_fds.size(), 1u);
            ASSERT_GE(rx_fds[0], 0);
            struct stat st{};
            EXPECT_EQ(::fstat(rx_fds[0], &st), 0) << "SCM_RIGHTS FD must be a valid kernel descriptor";
            ::close(rx_fds[0]);

            EXPECT_EQ(ext.sensor_id, "front");
            EXPECT_GT(ext.width, 0u);
            EXPECT_GT(ext.height, 0u);
            EXPECT_EQ(ext.size_bytes, static_cast<uint64_t>(ext.width) * ext.height * 3u);
            EXPECT_TRUE(ext.dedicated_allocation);
            ext_width = ext.width;
            ext_height = ext.height;
            ext_size = ext.size_bytes;
            got_ext_fd = true;
        } else {
            for (int fd : rx_fds) {
                if (fd >= 0) ::close(fd);
            }
            if (rf.header.msg_type == WireMessageType::kStepResponse) {
                ipc::StepRespMsg sr{};
                ASSERT_TRUE(ipc::DecodeStepResp(rf.payload, &sr));
                EXPECT_EQ(sr.error, SimErrorCode::kOk);
                got_step_resp = true;
            }
        }
    }

    EXPECT_TRUE(got_step_resp);
    EXPECT_TRUE(got_ext_fd) << "Expected real Vulkan OPAQUE_FD frame over UDS SCM_RIGHTS! "
                            << "Server output:\n" << server.Output();
    EXPECT_GT(ext_width, 0u);
    EXPECT_GT(ext_height, 0u);
    EXPECT_GT(ext_size, 0u);

    ASSERT_EQ(conn->SendFrame(ipc::MakeControlFrame(ipc::ControlOp::kDisconnectReq, {}, req_id++, run_id)),
              SimErrorCode::kOk);
    ASSERT_EQ(conn->RecvFrame(&rf, 5000), SimErrorCode::kOk);
    conn->Close();

    int server_rc = -1;
    ASSERT_TRUE(server.WaitForExit(&server_rc, 10000)) << server.Output();
    EXPECT_EQ(server_rc, 0) << server.Output();
}
