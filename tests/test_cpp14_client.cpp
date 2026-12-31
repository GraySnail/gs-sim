// Strictly compiled with -std=c++14 to verify C ABI + C++14 thin client wrapper compatibility.

#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "interfaces/c_api/gs_sim_c_api.h"
#include "interfaces/cpp/gs_sim_cpp14.hpp"

static_assert(__cplusplus == 201402L, "test_cpp14_client MUST be compiled as C++14");

namespace {

int g_failures = 0;

void Check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "[FAIL] line " << line << ": " << expr << std::endl;
        ++g_failures;
    }
}

#define CHECK(expr) Check((expr), #expr, __LINE__)

struct RawCSampleCounter {
    std::atomic<uint32_t> count;
    std::atomic<uint64_t> last_seq;
    RawCSampleCounter() : count(0), last_seq(0) {}
};

void RawCSampleCb(const gs_sim_sample_view_t* view, void* user_data) {
    if (!view || !user_data) return;
    RawCSampleCounter* ctr = static_cast<RawCSampleCounter*>(user_data);
    if (view->struct_size == sizeof(gs_sim_sample_view_t) &&
        view->abi_version == GS_SIM_C_ABI_VERSION && view->valid != 0u) {
        ctr->last_seq.store(view->sequence);
        ctr->count.fetch_add(1);
    }
}

void TestRawCAbiVersioningAndValidation() {
    CHECK(gs_sim_get_abi_version() == GS_SIM_C_ABI_VERSION);
    CHECK(std::strcmp(gs_sim_error_to_string(GS_SIM_OK), "OK") == 0);
    CHECK(std::strcmp(gs_sim_error_to_string(GS_SIM_ERR_ROLE_CONFLICT), "ROLE_CONFLICT") == 0);

    // Wrong abi_version must be rejected explicitly.
    gs_sim_server_config_t bad_cfg;
    std::memset(&bad_cfg, 0, sizeof(bad_cfg));
    bad_cfg.struct_size = static_cast<uint32_t>(sizeof(bad_cfg));
    bad_cfg.abi_version = 999u;
    bad_cfg.step_period.num = 1;
    bad_cfg.step_period.den = 30;
    gs_sim_server_t* bad_srv = nullptr;
    CHECK(gs_sim_server_create(&bad_cfg, &bad_srv) == GS_SIM_ERR_UNSUPPORTED_VERSION);
    CHECK(bad_srv == nullptr);

    // Valid C ABI end-to-end flow.
    gs_sim_server_config_t scfg;
    std::memset(&scfg, 0, sizeof(scfg));
    scfg.struct_size = static_cast<uint32_t>(sizeof(scfg));
    scfg.abi_version = GS_SIM_C_ABI_VERSION;
    scfg.stepping_mode = GS_SIM_STEP_MODE_SYNCHRONOUS;
    scfg.step_period.num = 1;
    scfg.step_period.den = 30;
    scfg.default_completion_level = GS_SIM_COMPLETION_CALLBACK_COMPLETED;
    scfg.buffer_pool_slots = 4;
    scfg.buffer_slot_bytes = 512;

    gs_sim_server_t* srv = nullptr;
    CHECK(gs_sim_server_create(&scfg, &srv) == GS_SIM_OK);
    CHECK(srv != nullptr);

    gs_sim_stream_desc_t sdesc;
    std::memset(&sdesc, 0, sizeof(sdesc));
    sdesc.struct_size = static_cast<uint32_t>(sizeof(sdesc));
    sdesc.abi_version = GS_SIM_C_ABI_VERSION;
    sdesc.stream_id = 1;
    sdesc.sensor_id = "front";
    sdesc.rate_num = 30;
    sdesc.rate_den = 1;
    sdesc.phase.num = 0;
    sdesc.phase.den = 1;
    CHECK(gs_sim_server_register_stream(srv, &sdesc) == GS_SIM_OK);
    CHECK(gs_sim_server_start(srv) == GS_SIM_OK);

    gs_sim_client_config_t ccfg;
    std::memset(&ccfg, 0, sizeof(ccfg));
    ccfg.struct_size = static_cast<uint32_t>(sizeof(ccfg));
    ccfg.abi_version = GS_SIM_C_ABI_VERSION;
    ccfg.roles_mask = GS_SIM_ROLE_ADVANCING_CLIENT;
    ccfg.completion_level = GS_SIM_COMPLETION_CALLBACK_COMPLETED;
    ccfg.default_step_timeout_ms = 2000;
    ccfg.max_buffered_samples = 16;

    gs_sim_client_t* cli = nullptr;
    CHECK(gs_sim_client_create(&ccfg, &cli) == GS_SIM_OK);
    uint64_t cid = 0, rid = 0;
    CHECK(gs_sim_client_connect_inproc(cli, srv, &cid, &rid) == GS_SIM_OK);
    CHECK(cid > 0 && rid == 1u);

    RawCSampleCounter counter;
    gs_sim_subscription_ack_t sack;
    std::memset(&sack, 0, sizeof(sack));
    sack.struct_size = static_cast<uint32_t>(sizeof(sack));
    sack.abi_version = GS_SIM_C_ABI_VERSION;
    CHECK(gs_sim_client_subscribe_sensor(cli, "front", &RawCSampleCb, &counter, &sack) ==
          GS_SIM_OK);
    CHECK(sack.first_expected_sequence == 1u);

    gs_sim_step_result_t sres;
    std::memset(&sres, 0, sizeof(sres));
    sres.struct_size = static_cast<uint32_t>(sizeof(sres));
    sres.abi_version = GS_SIM_C_ABI_VERSION;
    CHECK(gs_sim_client_step(cli, nullptr, &sres) == GS_SIM_OK);
    CHECK(sres.step_index == 1u);
    CHECK(sres.total_expected_samples == 1u);
    CHECK(counter.count.load() == 1u);
    CHECK(counter.last_seq.load() == 1u);

    gs_sim_client_destroy(cli);
    gs_sim_server_destroy(srv);
}

void TestCpp14WrapperEndToEnd() {
    gs::cpp14::Server server(gs::cpp14::RationalTime(1, 30));
    CHECK(server.IsValid());

    gs::cpp14::StreamDesc front;
    front.stream_id = 1;
    front.sensor_id = "front";
    front.rate_num = 30;
    front.rate_den = 1;
    CHECK(server.RegisterStream(front) == GS_SIM_OK);

    gs::cpp14::StreamDesc chassis;
    chassis.stream_id = 2;
    chassis.sensor_id = "chassis";
    chassis.rate_num = 100;
    chassis.rate_den = 1;
    CHECK(server.RegisterStream(chassis) == GS_SIM_OK);

    gs::cpp14::StreamDesc gt;
    gt.stream_id = 3;
    gt.sensor_id = "gt_truth";
    gt.rate_num = 30;
    gt.rate_den = 1;
    gt.is_ground_truth = true;
    CHECK(server.RegisterStream(gt) == GS_SIM_OK);

    CHECK(server.Start() == GS_SIM_OK);

    gs::cpp14::Client client(GS_SIM_ROLE_ADVANCING_CLIENT | GS_SIM_ROLE_CONTROL_CLIENT,
                             GS_SIM_COMPLETION_CALLBACK_COMPLETED);
    CHECK(client.IsValid());
    CHECK(client.Connect(server) == GS_SIM_OK);

    // GT isolation enforced across C ABI too.
    gs::cpp14::SubscriptionAck gt_ack =
        client.SubscribeSensor("gt_truth", [](const gs::cpp14::Sample&) {});
    CHECK(gt_ack.status == GS_SIM_ERR_UNAUTHORIZED);

    std::atomic<uint32_t> front_count(0);
    std::atomic<uint32_t> chassis_count(0);
    gs::cpp14::SubscriptionAck f_ack = client.SubscribeSensor(
        "front", [&](const gs::cpp14::Sample& s) {
            if (s.valid && s.sensor_id == "front") {
                front_count.fetch_add(1);
            }
        });
    gs::cpp14::SubscriptionAck c_ack = client.SubscribeSensor(
        "chassis", [&](const gs::cpp14::Sample& s) {
            if (s.valid && s.sensor_id == "chassis") {
                chassis_count.fetch_add(1);
            }
        });
    CHECK(f_ack.Ok());
    CHECK(c_ack.Ok());

    // Acquire control & submit vehicle command via C++14 wrapper.
    CHECK(client.AcquireControl(1u, 1u, GS_SIM_CTRL_DOMAIN_LATERAL) == GS_SIM_OK);
    gs::cpp14::VehicleCommand cmd;
    cmd.run_id = client.RunId();
    cmd.vehicle_id = 1u;
    cmd.vehicle_generation = 1u;
    cmd.source = "cpp14_ctrl";
    cmd.seq = 1u;
    cmd.field_mask = GS_SIM_CTRL_DOMAIN_LATERAL;
    cmd.steering_angle_rad = 0.15f;
    CHECK(client.SubmitControl(cmd) == GS_SIM_OK);

    // Run 3 synchronous steps: front = 3 samples, chassis = 3 + 3 + 4 = 10 samples!
    gs::cpp14::StepResult r1 = client.Step();
    gs::cpp14::StepResult r2 = client.Step();
    gs::cpp14::StepResult r3 = client.Step();
    CHECK(r1.Ok() && r1.total_expected_samples == 4u);
    CHECK(r2.Ok() && r2.total_expected_samples == 4u);
    CHECK(r3.Ok() && r3.total_expected_samples == 5u);
    CHECK(front_count.load() == 3u);
    CHECK(chassis_count.load() == 10u);

    gs::cpp14::RationalTime t = server.GetTime();
    CHECK(t.num == 1 && t.den == 10);  // 100 ms exact!

    // Reset increments run_id cleanly.
    uint64_t old_run = server.GetRunId();
    CHECK(server.Reset() == GS_SIM_OK);
    CHECK(server.GetRunId() == old_run + 1u);
}

void TestNewCAbiFunctionsAndCpp14CallbackCleanupAndFailurePropagation() {
    // 1. Forward-compatible struct_size validation (larger v1.x struct accepted, tiny struct rejected).
    {
        struct ExtendedServerConfig {
            gs_sim_server_config_t base;
            uint64_t future_field1;
            uint64_t future_field2;
        };
        ExtendedServerConfig ext;
        std::memset(&ext, 0, sizeof(ext));
        ext.base.struct_size = static_cast<uint32_t>(sizeof(ext));
        ext.base.abi_version = GS_SIM_C_ABI_VERSION;
        ext.base.stepping_mode = GS_SIM_STEP_MODE_SYNCHRONOUS;
        ext.base.step_period.num = 1;
        ext.base.step_period.den = 30;
        ext.base.default_completion_level = GS_SIM_COMPLETION_CALLBACK_COMPLETED;

        gs_sim_server_t* srv = nullptr;
        CHECK(gs_sim_server_create(&ext.base, &srv) == GS_SIM_OK);
        CHECK(srv != nullptr);
        gs_sim_server_destroy(srv);

        gs_sim_server_config_t tiny;
        std::memset(&tiny, 0, sizeof(tiny));
        tiny.struct_size = 8u;
        tiny.abi_version = GS_SIM_C_ABI_VERSION;
        gs_sim_server_t* tiny_srv = nullptr;
        CHECK(gs_sim_server_create(&tiny, &tiny_srv) == GS_SIM_ERR_UNSUPPORTED_VERSION);
        CHECK(tiny_srv == nullptr);
    }

    // 2. New C ABI lifecycle/lease/endpoint functions & C++14 callback cleanup + failure propagation.
    gs::cpp14::Server server(gs::cpp14::RationalTime(1, 30));
    CHECK(server.IsValid());
    gs::cpp14::StreamDesc cam;
    cam.stream_id = 1;
    cam.sensor_id = "front";
    cam.rate_num = 30;
    cam.rate_den = 1;
    CHECK(server.RegisterStream(cam) == GS_SIM_OK);
    CHECK(server.Start() == GS_SIM_OK);

    gs::cpp14::Client client(GS_SIM_ROLE_ADVANCING_CLIENT, GS_SIM_COMPLETION_CALLBACK_COMPLETED);
    CHECK(client.Connect(server) == GS_SIM_OK);

    // Pause / Resume via client handle.
    CHECK(client.Pause() == GS_SIM_OK);
    CHECK(client.Resume() == GS_SIM_OK);

    // ReleaseLease validates invalid lease cleanly.
    gs::cpp14::BufferLease bad_lease;
    CHECK(client.ReleaseLease(bad_lease) == GS_SIM_ERR_INVALID_ARGUMENT);

    // Subscribe + Unsubscribe cleans up CallbackBox (no memory leak).
    gs::cpp14::SubscriptionAck sub =
        client.SubscribeSensor("front", [](const gs::cpp14::Sample&) {});
    CHECK(sub.Ok());
    CHECK(client.ActiveCallbackBoxCount() == 1u);
    CHECK(client.Unsubscribe(sub.subscription_id) == GS_SIM_OK);
    CHECK(client.ActiveCallbackBoxCount() == 0u);

    // Callback exception is caught at C++14 trampoline and propagated as Step failure across C ABI!
    gs::cpp14::SubscriptionAck throw_sub = client.SubscribeSensor(
        "front", [](const gs::cpp14::Sample&) { throw std::runtime_error("sensor cb failure"); });
    CHECK(throw_sub.Ok());
    CHECK(client.ActiveCallbackBoxCount() == 1u);

    gs::cpp14::StepResult fail_res = client.Step();
    CHECK(!fail_res.Ok());
    CHECK(fail_res.status == GS_SIM_ERR_INVALID_STATE);
    CHECK(client.CallbackFailureCount() >= 1u);

    // Client-triggered Reset increments server run_id.
    uint64_t before_reset_run = server.GetRunId();
    CHECK(client.Reset() == GS_SIM_OK);
    CHECK(server.GetRunId() == before_reset_run + 1u);
    CHECK(client.Disconnect() == GS_SIM_OK);
    CHECK(client.ActiveCallbackBoxCount() == 0u);

    // Endpoint validation via gs_sim_client_connect_endpoint.
    gs::cpp14::Client ep_cli(GS_SIM_ROLE_OBSERVER);
    CHECK(ep_cli.ConnectEndpoint("badscheme://foo") == GS_SIM_ERR_INVALID_ARGUMENT);
    CHECK(ep_cli.ConnectEndpoint("unix:///tmp/gs_sim_nonexistent_endpoint_test.sock") ==
          GS_SIM_ERR_NOT_FOUND);
}

struct RemoteSampleStats {
    std::atomic<uint32_t> front_count;
    std::atomic<uint32_t> chassis_count;
    std::atomic<uint32_t> front_bytes;
    RemoteSampleStats() : front_count(0), chassis_count(0), front_bytes(0) {}
};

void RemoteFrontCb(const gs_sim_sample_view_t* view, void* user_data) {
    if (!view || !user_data) return;
    RemoteSampleStats* st = static_cast<RemoteSampleStats*>(user_data);
    if (view->valid != 0u && view->data != nullptr && view->data_size > 0u) {
        st->front_bytes.store(view->data_size);
        st->front_count.fetch_add(1u);
    }
}

void RemoteChassisCb(const gs_sim_sample_view_t* view, void* user_data) {
    if (!view || !user_data) return;
    RemoteSampleStats* st = static_cast<RemoteSampleStats*>(user_data);
    if (view->valid != 0u && view->data != nullptr && view->data_size > 0u) {
        st->chassis_count.fetch_add(1u);
    }
}

void TestRemoteUdsEndpointCAbiHandshakeStepControlAndCheckpoint() {
    // Locate gs_sim_nogpu from the active CMake build directory first, then relative fallbacks.
    std::string server_bin;
#ifdef GS_NOGPU_BIN_PATH
    if (::access(GS_NOGPU_BIN_PATH, X_OK) == 0) {
        server_bin = GS_NOGPU_BIN_PATH;
    }
#endif
    if (server_bin.empty()) {
        const char* candidates[3] = {
            "./app/gs_sim_nogpu",
            "../app/gs_sim_nogpu",
            "./build/app/gs_sim_nogpu"
        };
        for (int i = 0; i < 3; ++i) {
            if (::access(candidates[i], X_OK) == 0) {
                server_bin = candidates[i];
                break;
            }
        }
    }
    if (server_bin.empty() || ::access("docs/examples/run.yaml", R_OK) != 0) {
        return;  // Server binary not built yet in standalone unit-only invocation.
    }

    const std::string sock_path =
        "/tmp/gs_sim_cpp14_cabi_" + std::to_string(::getpid()) + ".sock";
    ::unlink(sock_path.c_str());

    pid_t pid = ::fork();
    CHECK(pid >= 0);
    if (pid == 0) {
        std::vector<char*> argv;
        std::string a0 = server_bin;
        std::string a1 = "--serve-uds";
        std::string a2 = sock_path;
        std::string a3 = "--config";
        std::string a4 = "docs/examples/run.yaml";
        std::string a5 = "--max-sessions";
        std::string a6 = "1";
        argv.push_back(&a0[0]);
        argv.push_back(&a1[0]);
        argv.push_back(&a2[0]);
        argv.push_back(&a3[0]);
        argv.push_back(&a4[0]);
        argv.push_back(&a5[0]);
        argv.push_back(&a6[0]);
        argv.push_back(nullptr);
        ::execv(server_bin.c_str(), argv.data());
        ::_exit(127);
    }

    gs_sim_client_config_t ccfg;
    std::memset(&ccfg, 0, sizeof(ccfg));
    ccfg.struct_size = static_cast<uint32_t>(sizeof(ccfg));
    ccfg.abi_version = GS_SIM_C_ABI_VERSION;
    ccfg.roles_mask = GS_SIM_ROLE_ADVANCING_CLIENT | GS_SIM_ROLE_CONTROL_CLIENT;
    ccfg.completion_level = GS_SIM_COMPLETION_CALLBACK_COMPLETED;
    ccfg.default_step_timeout_ms = 5000;
    ccfg.max_buffered_samples = 32;

    gs_sim_client_t* cli = nullptr;
    CHECK(gs_sim_client_create(&ccfg, &cli) == GS_SIM_OK);
    CHECK(cli != nullptr);

    const std::string ep = "unix://" + sock_path;
    uint64_t cid = 0;
    uint64_t rid = 0;
    uint32_t conn_rc = GS_SIM_ERR_NOT_FOUND;
    for (int attempt = 0; attempt < 100; ++attempt) {
        conn_rc = gs_sim_client_connect_endpoint(cli, ep.c_str(), &cid, &rid);
        if (conn_rc == GS_SIM_OK) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    CHECK(conn_rc == GS_SIM_OK);
    CHECK(cid >= 1u);
    CHECK(rid >= 1u);

    if (conn_rc == GS_SIM_OK) {
        // GT subscription without EXTERNAL_EVALUATOR role must fail cleanly.
        gs_sim_subscription_ack_t gt_ack;
        std::memset(&gt_ack, 0, sizeof(gt_ack));
        gt_ack.struct_size = static_cast<uint32_t>(sizeof(gt_ack));
        gt_ack.abi_version = GS_SIM_C_ABI_VERSION;
        CHECK(gs_sim_client_subscribe_sensor(cli, "ground_truth", nullptr, nullptr, &gt_ack) ==
              GS_SIM_ERR_UNAUTHORIZED);

        RemoteSampleStats stats;
        gs_sim_subscription_ack_t fack;
        std::memset(&fack, 0, sizeof(fack));
        fack.struct_size = static_cast<uint32_t>(sizeof(fack));
        fack.abi_version = GS_SIM_C_ABI_VERSION;
        CHECK(gs_sim_client_subscribe_sensor(cli, "front", &RemoteFrontCb, &stats, &fack) ==
              GS_SIM_OK);
        CHECK(fack.stream_id > 0u);

        gs_sim_subscription_ack_t cack;
        std::memset(&cack, 0, sizeof(cack));
        cack.struct_size = static_cast<uint32_t>(sizeof(cack));
        cack.abi_version = GS_SIM_C_ABI_VERSION;
        CHECK(gs_sim_client_subscribe_sensor(cli, "chassis", &RemoteChassisCb, &stats, &cack) ==
              GS_SIM_OK);
        CHECK(cack.stream_id > 0u);

        // Acquire & submit Ego control over remote UDS C ABI.
        CHECK(gs_sim_client_acquire_control(cli, 0u, 0u,
                                            GS_SIM_CTRL_DOMAIN_LATERAL |
                                                GS_SIM_CTRL_DOMAIN_LONGITUDINAL) == GS_SIM_OK);
        gs_sim_vehicle_cmd_t cmd;
        std::memset(&cmd, 0, sizeof(cmd));
        cmd.struct_size = static_cast<uint32_t>(sizeof(cmd));
        cmd.abi_version = GS_SIM_C_ABI_VERSION;
        cmd.run_id = rid;
        cmd.source = "gs_sim_c_api";
        cmd.seq = 1u;
        cmd.field_mask = GS_SIM_CTRL_DOMAIN_LATERAL | GS_SIM_CTRL_DOMAIN_LONGITUDINAL;
        cmd.steering_angle_rad = 0.05f;
        cmd.target_accel_mps2 = 1.2f;
        CHECK(gs_sim_client_submit_control(cli, &cmd) == GS_SIM_OK);

        // Step 1 and Step 2 over zero-copy SHM ring.
        gs_sim_step_result_t sres;
        std::memset(&sres, 0, sizeof(sres));
        sres.struct_size = static_cast<uint32_t>(sizeof(sres));
        sres.abi_version = GS_SIM_C_ABI_VERSION;
        CHECK(gs_sim_client_step(cli, nullptr, &sres) == GS_SIM_OK);
        CHECK(sres.step_index == 1u);
        CHECK(gs_sim_client_step(cli, nullptr, &sres) == GS_SIM_OK);
        CHECK(sres.step_index == 2u);
        CHECK(stats.front_count.load() == 2u);
        CHECK(stats.front_bytes.load() == 1920u * 1080u * 3u);
        CHECK(stats.chassis_count.load() >= 6u);

        // Checkpoint at step 2 -> step to 3 -> restore checkpoint -> next step is 3 again!
        uint8_t* cp_data = nullptr;
        uint32_t cp_size = 0;
        CHECK(gs_sim_client_checkpoint(cli, &cp_data, &cp_size) == GS_SIM_OK);
        CHECK(cp_data != nullptr && cp_size > 0u);

        CHECK(gs_sim_client_step(cli, nullptr, &sres) == GS_SIM_OK);
        CHECK(sres.step_index == 3u);

        if (cp_data != nullptr && cp_size > 0u) {
            CHECK(gs_sim_client_restore_checkpoint(cli, cp_data, cp_size) == GS_SIM_OK);
            gs_sim_free_buffer(cp_data);
            CHECK(gs_sim_client_step(cli, nullptr, &sres) == GS_SIM_OK);
            CHECK(sres.step_index == 3u);
        }

        // Lifecycle operations over remote C ABI.
        CHECK(gs_sim_client_pause(cli) == GS_SIM_OK);
        CHECK(gs_sim_client_resume(cli) == GS_SIM_OK);
        CHECK(gs_sim_client_reset(cli) == GS_SIM_OK);

        // Poll samples with short timeout returns cleanly with 0 samples when idle.
        uint32_t polled = 99u;
        CHECK(gs_sim_client_poll_samples(cli, 10u, &polled) == GS_SIM_OK);
        CHECK(polled == 0u);

        CHECK(gs_sim_client_disconnect(cli) == GS_SIM_OK);
    }

    gs_sim_client_destroy(cli);

    int status = 0;
    bool exited = false;
    for (int i = 0; i < 100; ++i) {
        pid_t w = ::waitpid(pid, &status, WNOHANG);
        if (w == pid) {
            exited = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (!exited) {
        ::kill(pid, SIGKILL);
        ::waitpid(pid, &status, 0);
    }
    CHECK(exited);
    if (exited) {
        CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
    ::unlink(sock_path.c_str());
}

}  // namespace

int main() {
    TestRawCAbiVersioningAndValidation();
    TestCpp14WrapperEndToEnd();
    TestNewCAbiFunctionsAndCpp14CallbackCleanupAndFailurePropagation();
    TestRemoteUdsEndpointCAbiHandshakeStepControlAndCheckpoint();
    if (g_failures > 0) {
        std::cerr << "test_cpp14_client FAILED with " << g_failures << " failures.\n";
        return 1;
    }
    std::cout << "[PASS] test_cpp14_client (compiled strictly with C++14, __cplusplus="
              << __cplusplus << ")\n";
    return 0;
}
