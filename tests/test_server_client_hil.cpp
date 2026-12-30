#include <fcntl.h>
#include <gtest/gtest.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "engine/core/time/rational_time.hpp"
#include "interfaces/client/sim_client_sdk.hpp"
#include "interfaces/hil/hil_pipeline.hpp"
#include "interfaces/network/wire_protocol.hpp"
#include "interfaces/server/sim_server_io.hpp"
#include "interfaces/shared_memory/buffer_lease_pool.hpp"

using namespace gs;

// ============================================================================
// P0-3: BufferLease lifecycle, Reset retired pool, HW fence, budget & SHM ring
// ============================================================================

TEST(BufferLeasePoolTest, P0_3_ResetRetiredPoolDelayedDuplicateReleaseAndHwFence) {
    VirtualWallClock clock(1000000000LL);
    // 2 slots x 1024 bytes = 2048 bytes per pool; retired budget = 4096 bytes (allows 1 retired pool).
    BufferLeasePoolManager mgr(/*num_slots=*/2, /*slot_size_bytes=*/1024,
                               /*retired_byte_budget=*/4096, /*initial_run_batch=*/1, &clock);

    // 1. Normal lifecycle: Free -> Writing -> Ready -> InUse (2 consumers + HW fence)
    WriteSlotHandle wh;
    ASSERT_EQ(mgr.AcquireForWrite(&wh), SimErrorCode::kOk);
    EXPECT_EQ(wh.slot_index, 0u);
    EXPECT_EQ(wh.generation, 1u);
    uint32_t old_pool_id = wh.pool_id;
    std::memset(wh.data, 0xAB, 64);

    BufferSlotState st;
    uint32_t gen = 0;
    size_t leases = 0;
    bool hw_busy = false;
    ASSERT_TRUE(mgr.GetSlotInfo(old_pool_id, 0, &st, &gen, &leases, &hw_busy));
    EXPECT_EQ(st, BufferSlotState::kWriting);

    ASSERT_EQ(mgr.CommitWrite(wh, 64, /*hw_fence_pending=*/true), SimErrorCode::kOk);
    ASSERT_TRUE(mgr.GetSlotInfo(old_pool_id, 0, &st, &gen, &leases, &hw_busy));
    EXPECT_EQ(st, BufferSlotState::kReady);
    EXPECT_TRUE(hw_busy);

    BufferLease lease_a, lease_b;
    ASSERT_EQ(mgr.GrantLease(wh, "consumer_a", &lease_a), SimErrorCode::kOk);
    ASSERT_EQ(mgr.GrantLease(wh, "consumer_b", &lease_b), SimErrorCode::kOk);
    ASSERT_TRUE(mgr.GetSlotInfo(old_pool_id, 0, &st, &gen, &leases, &hw_busy));
    EXPECT_EQ(st, BufferSlotState::kInUse);
    EXPECT_EQ(leases, 2u);

    // Release consumer_a -> slot still InUse with 1 lease.
    ASSERT_EQ(mgr.ReleaseLease(lease_a, "consumer_a"), SimErrorCode::kOk);
    ASSERT_TRUE(mgr.GetSlotInfo(old_pool_id, 0, &st, &gen, &leases, &hw_busy));
    EXPECT_EQ(leases, 1u);
    EXPECT_EQ(st, BufferSlotState::kInUse);

    // 2. Reset while consumer_b still holds slot 0 AND DMA HW fence is pending!
    clock.AdvanceByNs(5000000LL);
    ASSERT_EQ(mgr.RetireOnReset(/*new_run_batch=*/2), SimErrorCode::kOk);
    EXPECT_EQ(mgr.RetiredPoolCount(), 1u);
    EXPECT_EQ(mgr.RetiredPoolBytes(), 2048u);
    EXPECT_EQ(mgr.ActiveRunBatch(), 2u);
    uint32_t new_pool_id = mgr.ActivePoolId();
    EXPECT_NE(new_pool_id, old_pool_id);

    // New pool reuses identical slot_index == 0!
    WriteSlotHandle new_wh;
    ASSERT_EQ(mgr.AcquireForWrite(&new_wh), SimErrorCode::kOk);
    EXPECT_EQ(new_wh.slot_index, 0u);
    EXPECT_EQ(new_wh.pool_id, new_pool_id);
    std::memset(new_wh.data, 0xCD, 32);
    ASSERT_EQ(mgr.CommitWrite(new_wh, 32, false), SimErrorCode::kOk);
    BufferLease new_lease;
    ASSERT_EQ(mgr.GrantLease(new_wh, "new_consumer", &new_lease), SimErrorCode::kOk);

    // Forged / mismatched leases must NOT affect either pool!
    BufferLease forged = new_lease;
    forged.lease_id += 9999;
    EXPECT_EQ(mgr.ReleaseLease(forged, "new_consumer"), SimErrorCode::kInvalidArgument);
    BufferLease wrong_holder = lease_b;
    EXPECT_EQ(mgr.ReleaseLease(wrong_holder, "wrong_holder"), SimErrorCode::kInvalidArgument);

    // Verify new pool slot 0 is completely unaffected.
    ASSERT_TRUE(mgr.GetSlotInfo(new_pool_id, 0, &st, &gen, &leases, &hw_busy));
    EXPECT_EQ(leases, 1u);

    // Diagnostics report retired holder & age.
    auto diag = mgr.GetRetiredDiagnostics();
    EXPECT_EQ(diag.retired_pool_count, 1u);
    EXPECT_EQ(diag.pending_hw_fences, 1u);
    ASSERT_EQ(diag.outstanding_leases.size(), 1u);
    EXPECT_EQ(diag.outstanding_leases[0].holder_id, "consumer_b");
    EXPECT_EQ(diag.oldest_lease_age_ns, 5000000LL);

    // 3. Delayed old Release routes to retired pool; duplicate release is idempotent;
    //    retired pool is NOT destroyed yet because HW fence is still pending!
    ASSERT_EQ(mgr.ReleaseLease(lease_b, "consumer_b"), SimErrorCode::kOk);
    ASSERT_EQ(mgr.ReleaseLease(lease_b, "consumer_b"), SimErrorCode::kOk);  // Duplicate idempotent
    EXPECT_EQ(mgr.RetiredPoolCount(), 1u);
    EXPECT_EQ(mgr.RetiredPoolsDestroyedCount(), 0u);

    // New pool slot 0 still untouched.
    ASSERT_TRUE(mgr.GetSlotInfo(new_pool_id, 0, &st, &gen, &leases, &hw_busy));
    EXPECT_EQ(leases, 1u);

    // 4. Delayed DMA/HW completion arrives -> retired pool is destroyed EXACTLY ONCE!
    ASSERT_EQ(mgr.MarkHardwareDone(/*run_batch=*/1, old_pool_id, 0, 1), SimErrorCode::kOk);
    EXPECT_EQ(mgr.RetiredPoolCount(), 0u);
    EXPECT_EQ(mgr.RetiredPoolBytes(), 0u);
    EXPECT_EQ(mgr.RetiredPoolsDestroyedCount(), 1u);

    // Late duplicate release even after retired pool destruction remains safely idempotent!
    EXPECT_EQ(mgr.ReleaseLease(lease_b, "consumer_b"), SimErrorCode::kOk);

    // 5. Release new_lease -> slot returns to Free with generation incremented (1 -> 2).
    ASSERT_EQ(mgr.ReleaseLease(new_lease, "new_consumer"), SimErrorCode::kOk);
    ASSERT_TRUE(mgr.GetSlotInfo(new_pool_id, 0, &st, &gen, &leases, &hw_busy));
    EXPECT_EQ(st, BufferSlotState::kFree);
    EXPECT_EQ(gen, 2u);
}

TEST(BufferLeasePoolTest, P0_3_RetiredPoolBudgetBlocksNewRunStart) {
    // 1 pool = 2 * 1024 = 2048 bytes; budget = 2048 bytes => 1 retired pool blocks new run!
    BufferLeasePoolManager mgr(2, 1024, /*retired_byte_budget=*/2048, 1);

    WriteSlotHandle wh;
    ASSERT_EQ(mgr.AcquireForWrite(&wh), SimErrorCode::kOk);
    ASSERT_EQ(mgr.CommitWrite(wh, 16, false), SimErrorCode::kOk);
    BufferLease lease;
    ASSERT_EQ(mgr.GrantLease(wh, "stuck_consumer", &lease), SimErrorCode::kOk);

    // Reset retires pool 1 (2048 bytes >= 2048 budget) -> blocks new batch start!
    EXPECT_EQ(mgr.RetireOnReset(2), SimErrorCode::kBufferPoolExhausted);
    EXPECT_FALSE(mgr.HasActivePool());
    EXPECT_EQ(mgr.RetiredPoolCount(), 1u);

    // Once stuck consumer releases, retired pool drains and new batch can activate.
    ASSERT_EQ(mgr.ReleaseLease(lease, "stuck_consumer"), SimErrorCode::kOk);
    EXPECT_EQ(mgr.RetiredPoolCount(), 0u);
    EXPECT_EQ(mgr.TryActivateNewBatch(2), SimErrorCode::kOk);
    EXPECT_TRUE(mgr.HasActivePool());
    EXPECT_EQ(mgr.ActiveRunBatch(), 2u);
}

TEST(ShmRingChannelTest, PosixSharedMemoryRoundTripAndCapacity) {
    std::string shm_name = "/gs_sim_test_ring_" + std::to_string(::getpid());
    ShmRingChannel producer;
    ASSERT_EQ(producer.Create(shm_name, /*slot_count=*/2, /*slot_payload_bytes=*/64),
              SimErrorCode::kOk);

    ShmRingChannel consumer;
    ASSERT_EQ(consumer.Open(shm_name), SimErrorCode::kOk);
    EXPECT_EQ(consumer.SlotCount(), 2u);
    EXPECT_EQ(consumer.SlotPayloadBytes(), 64u);

    const char* msg1 = "hello_shm_1";
    const char* msg2 = "hello_shm_2";
    const char* msg3 = "overflow";
    ASSERT_EQ(producer.Push(msg1, static_cast<uint32_t>(std::strlen(msg1)), 10), SimErrorCode::kOk);
    ASSERT_EQ(producer.Push(msg2, static_cast<uint32_t>(std::strlen(msg2)), 11), SimErrorCode::kOk);
    EXPECT_EQ(producer.Push(msg3, static_cast<uint32_t>(std::strlen(msg3)), 12),
              SimErrorCode::kBufferPoolExhausted);

    std::vector<uint8_t> out;
    uint64_t seq = 0;
    ASSERT_EQ(consumer.Pop(&out, &seq), SimErrorCode::kOk);
    EXPECT_EQ(seq, 10u);
    EXPECT_EQ(std::string(out.begin(), out.end()), "hello_shm_1");

    // Slot freed -> msg3 can now be pushed!
    ASSERT_EQ(producer.Push(msg3, static_cast<uint32_t>(std::strlen(msg3)), 12), SimErrorCode::kOk);
    ASSERT_EQ(consumer.Pop(&out, &seq), SimErrorCode::kOk);
    EXPECT_EQ(seq, 11u);
    ASSERT_EQ(consumer.Pop(&out, &seq), SimErrorCode::kOk);
    EXPECT_EQ(seq, 12u);
    EXPECT_EQ(std::string(out.begin(), out.end()), "overflow");
    EXPECT_EQ(consumer.Pop(&out, &seq), SimErrorCode::kNotFound);

    consumer.Close();
    producer.Close();
}

// ============================================================================
// Wire Protocol: Little-endian framing + In-Process, UDS (AF_UNIX), and TCP
// ============================================================================

TEST(WireProtocolTest, FramingAndUnixDomainSocketAndTcpRoundTrip) {
    // 1. Explicit little-endian ByteWriter / ByteReader & WireCodec
    ByteWriter w;
    w.WriteU32(0x12345678u);
    w.WriteRationalTime(RationalTime(1, 30));
    BufferLease lease{7, 2, 3, 4, 999};
    w.WriteBufferLease(lease);
    w.WriteString("front_camera");

    WireFrame tx;
    tx.header.msg_type = WireMessageType::kSensorSample;
    tx.header.request_id = 42;
    tx.header.run_id = 7;
    tx.header.sim_time = RationalTime(1, 30);
    tx.payload = w.TakeBuffer();

    // Verify wire magic bytes are little-endian "GSSM" (0x4753534D -> 4D 53 53 47).
    std::vector<uint8_t> raw;
    ASSERT_TRUE(WireCodec::EncodeFrame(tx, &raw));
    EXPECT_EQ(raw[0], 0x4Du);
    EXPECT_EQ(raw[1], 0x53u);
    EXPECT_EQ(raw[2], 0x53u);
    EXPECT_EQ(raw[3], 0x47u);

    // 2. In-process pipe round-trip
    auto pipe = InProcessPipeTransport::CreatePair();
    ASSERT_EQ(pipe.first->SendFrame(tx), SimErrorCode::kOk);
    WireFrame rx_pipe;
    ASSERT_EQ(pipe.second->RecvFrame(&rx_pipe, 1000), SimErrorCode::kOk);
    EXPECT_EQ(rx_pipe.header.msg_type, WireMessageType::kSensorSample);
    EXPECT_EQ(rx_pipe.header.request_id, 42u);
    EXPECT_EQ(rx_pipe.header.sim_time, RationalTime(1, 30));

    // 3. Linux Unix Domain Socket (AF_UNIX) round-trip
    std::string uds_path = "/tmp/gs_sim_uds_test_" + std::to_string(::getpid()) + ".sock";
    UnixDomainSocketServer uds_server;
    ASSERT_EQ(uds_server.Listen(uds_path), SimErrorCode::kOk);

    std::unique_ptr<SocketWireTransport> server_ep;
    std::thread accept_t([&]() { server_ep = uds_server.Accept(2000); });
    auto client_ep = ConnectUnixDomainSocket(uds_path);
    accept_t.join();
    ASSERT_NE(client_ep, nullptr);
    ASSERT_NE(server_ep, nullptr);

    ASSERT_EQ(client_ep->SendFrame(tx), SimErrorCode::kOk);
    WireFrame rx_uds;
    ASSERT_EQ(server_ep->RecvFrame(&rx_uds, 2000), SimErrorCode::kOk);
    EXPECT_EQ(rx_uds.header.request_id, 42u);
    EXPECT_EQ(rx_uds.header.run_id, 7u);
    EXPECT_EQ(rx_uds.header.sim_time, RationalTime(1, 30));

    ByteReader r(rx_uds.payload);
    uint32_t val = 0;
    RationalTime rt;
    BufferLease rx_lease;
    std::string name;
    ASSERT_TRUE(r.ReadU32(&val));
    ASSERT_TRUE(r.ReadRationalTime(&rt));
    ASSERT_TRUE(r.ReadBufferLease(&rx_lease));
    ASSERT_TRUE(r.ReadString(&name));
    EXPECT_EQ(val, 0x12345678u);
    EXPECT_EQ(rt, RationalTime(1, 30));
    EXPECT_EQ(rx_lease, lease);
    EXPECT_EQ(name, "front_camera");

    // 4. TCP loopback round-trip
    TcpLoopbackServer tcp_server;
    ASSERT_EQ(tcp_server.Listen(0), SimErrorCode::kOk);
    ASSERT_GT(tcp_server.BoundPort(), 0u);

    std::unique_ptr<SocketWireTransport> tcp_srv_ep;
    std::thread tcp_acc([&]() { tcp_srv_ep = tcp_server.Accept(2000); });
    auto tcp_cli_ep = ConnectTcpLoopback(tcp_server.BoundPort());
    tcp_acc.join();
    ASSERT_NE(tcp_cli_ep, nullptr);
    ASSERT_NE(tcp_srv_ep, nullptr);

    ASSERT_EQ(tcp_cli_ep->SendFrame(tx), SimErrorCode::kOk);
    WireFrame rx_tcp;
    ASSERT_EQ(tcp_srv_ep->RecvFrame(&rx_tcp, 2000), SimErrorCode::kOk);
    EXPECT_EQ(rx_tcp.header.request_id, 42u);
    EXPECT_EQ(rx_tcp.payload, tx.payload);
}

// ============================================================================
// P0-4: 2-slot 4-sample reuse, 7,8,8,10 missing 9, 3 completion levels,
//       data-before-manifest, idempotency, input_fence, roles & observer isolation
// ============================================================================

TEST(SyncBarrierTest, P0_4_TwoSlotFourSampleDeliveryDelayedManifestAndMissingSeq9) {
    // 2 transport slots ONLY, delivering 4 chassis samples (7, 8, 9, 10) while manifest is delayed
    // and callback #10 is intentionally blocked!
    BufferLeasePoolManager pool(/*num_slots=*/2, /*slot_size_bytes=*/128,
                                /*retired_byte_budget=*/4096, /*initial_run_batch=*/1);

    ClientSdkConfig cfg;
    cfg.roles_mask = static_cast<uint32_t>(ClientRole::kAdvancingClient);
    cfg.completion_level = CompletionLevel::kCallbackCompleted;
    SimClientSdk sdk(cfg);
    sdk.AttachStandalonePool(&pool, /*run_id=*/1, "client_1", /*client_id=*/1);

    std::mutex cb_mu;
    std::condition_variable cb_cv;
    bool block_seq10 = true;
    bool seq10_entered = false;
    std::vector<uint64_t> delivered_seqs;

    sdk.RegisterStandaloneSubscription(
        /*stream_id=*/3, /*sub_id=*/100, /*gen=*/1, /*first_expected_seq=*/7,
        [&](const DeliveredSample& s) {
            if (s.header.sequence == 10) {
                std::unique_lock<std::mutex> lk(cb_mu);
                seq10_entered = true;
                cb_cv.notify_all();
                cb_cv.wait(lk, [&]() { return !block_seq10; });
            }
            std::lock_guard<std::mutex> lk(cb_mu);
            delivered_seqs.push_back(s.header.sequence);
        });

    auto push_via_2slot_pool = [&](uint64_t seq) {
        WriteSlotHandle wh;
        ASSERT_EQ(pool.AcquireForWrite(&wh), SimErrorCode::kOk);
        uint64_t payload_val = seq * 100;
        std::memcpy(wh.data, &payload_val, sizeof(payload_val));
        ASSERT_EQ(pool.CommitWrite(wh, sizeof(payload_val), false), SimErrorCode::kOk);
        BufferLease lease;
        ASSERT_EQ(pool.GrantLease(wh, "client_1", &lease), SimErrorCode::kOk);

        DeliveredSample ds;
        ds.header.run_batch = 1;
        ds.header.sensor_id = "chassis";
        ds.header.stream_id = 3;
        ds.header.sequence = seq;
        ds.header.lease = lease;
        ds.subscription_id = 100;
        ds.subscription_generation = 1;
        sdk.OnSamplePushed(ds);
    };

    // Push 7, 8, duplicate 8, 10 (MISSING 9!) using only 2 pool slots before manifest arrives!
    push_via_2slot_pool(7);
    push_via_2slot_pool(8);
    push_via_2slot_pool(8);   // Duplicate! Must NOT mask missing 9 or re-invoke callback.
    push_via_2slot_pool(10);  // Out-of-order! Pool slots 0 & 1 reused cleanly!

    // All 2 pool slots must already be Free (BufferReleased decoupled from callback/manifest!).
    EXPECT_EQ(pool.FreeSlotCount(), 2u);
    EXPECT_TRUE(sdk.IsBufferReleased(1, 3, 7));
    EXPECT_TRUE(sdk.IsBufferReleased(1, 3, 8));
    EXPECT_TRUE(sdk.IsBufferReleased(1, 3, 10));
    EXPECT_EQ(sdk.DuplicateSamplesIgnored(), 1u);

    // Delayed StepCompletionManifest expecting {7, 8, 9, 10} arrives now!
    StepCompletionManifest manifest;
    manifest.run_id = 1;
    manifest.request_id = 3;
    manifest.step_index = 3;
    manifest.participant_client_id = 1;
    manifest.server_status = SimErrorCode::kOk;
    StreamExpectation exp;
    exp.sensor_id = "chassis";
    exp.stream_id = 3;
    exp.subscription_id = 100;
    exp.generation = 1;
    exp.expected_count = 4;
    exp.expected_sequences = {7, 8, 9, 10};
    manifest.streams.push_back(exp);

    sdk.OnStepManifest(manifest);

    // Receiving 7, 8, 8, 10 MUST flag missing 9; NEITHER DataReceived NOR CallbackCompleted succeeds!
    auto chk_missing = sdk.CheckManifestStatus(manifest);
    EXPECT_FALSE(chk_missing.data_received_complete);
    EXPECT_FALSE(chk_missing.callback_completed_complete);
    ASSERT_EQ(chk_missing.missing_received[3].size(), 1u);
    EXPECT_EQ(chk_missing.missing_received[3][0], 9u);

    // Now push missing sample 9 through the SAME 2-slot pool!
    push_via_2slot_pool(9);
    EXPECT_EQ(pool.FreeSlotCount(), 2u);

    // Wait until callback #10 is entered & blocked.
    {
        std::unique_lock<std::mutex> lk(cb_mu);
        ASSERT_TRUE(cb_cv.wait_for(lk, std::chrono::seconds(2), [&]() { return seq10_entered; }));
    }

    // While callback #10 is still blocked: DataReceived IS COMPLETE, CallbackCompleted is NOT!
    auto chk_mid = sdk.CheckManifestStatus(manifest);
    EXPECT_TRUE(chk_mid.data_received_complete);
    EXPECT_FALSE(chk_mid.callback_completed_complete);
    EXPECT_TRUE(sdk.IsSampleReceived(1, 3, 9));
    EXPECT_TRUE(sdk.IsSampleReceived(1, 3, 10));
    EXPECT_TRUE(sdk.IsCallbackCompleted(1, 3, 9));
    EXPECT_FALSE(sdk.IsCallbackCompleted(1, 3, 10));

    // Unblock callback #10 -> CallbackCompleted now succeeds with exact ascending order {7,8,9,10}!
    {
        std::lock_guard<std::mutex> lk(cb_mu);
        block_seq10 = false;
    }
    cb_cv.notify_all();

    ASSERT_TRUE(sdk.WaitForManifestLevel(manifest, CompletionLevel::kCallbackCompleted, 2000));
    auto chk_done = sdk.CheckManifestStatus(manifest);
    EXPECT_TRUE(chk_done.data_received_complete);
    EXPECT_TRUE(chk_done.callback_completed_complete);
    EXPECT_EQ(delivered_seqs, (std::vector<uint64_t>{7, 8, 9, 10}));
}

TEST(SyncBarrierTest, P0_4_ThreeCompletionLevelsMixedRatesRolesAndObserverIsolation) {
    // 4-stream mixed-rate scenario from docs/server-client.md:
    // Front 30 Hz, Rear 20 Hz, Chassis 100 Hz, LiDAR 10 Hz (cross-step) -> Steps 1/2/3 = 4, 5, 7!
    ServerConfig scfg;
    scfg.stepping_mode = SteppingMode::kSynchronous;
    scfg.step_period = RationalTime(1, 30);
    scfg.buffer_pool_slots = 2;  // Tight 2-slot pool proves slot reuse on every step!
    SimServerIo server(scfg);

    ASSERT_EQ(server.RegisterStream({1, "front", "rgb", 30, 1, {0, 1}, false, false, false, 1, 1}),
              SimErrorCode::kOk);
    ASSERT_EQ(server.RegisterStream({2, "rear", "rgb", 20, 1, {0, 1}, false, false, false, 1, 1}),
              SimErrorCode::kOk);
    ASSERT_EQ(
        server.RegisterStream({3, "chassis", "state", 100, 1, {0, 1}, false, false, false, 1, 1}),
        SimErrorCode::kOk);
    ASSERT_EQ(server.RegisterStream({4, "lidar", "scan", 10, 1, {0, 1}, true, false, false, 1, 1}),
              SimErrorCode::kOk);
    ASSERT_EQ(
        server.RegisterStream({5, "gt_boxes", "gt", 30, 1, {0, 1}, false, false, true, 1, 1}),
        SimErrorCode::kOk);
    ASSERT_EQ(server.Start(), SimErrorCode::kOk);

    // Connect Advancing + Control client
    ClientSdkConfig adv_cfg;
    adv_cfg.roles_mask = ClientRole::kAdvancingClient | ClientRole::kControlClient;
    adv_cfg.completion_level = CompletionLevel::kCallbackCompleted;
    SimClientSdk adv_client(adv_cfg);
    auto adv_sess = adv_client.Connect(&server);
    ASSERT_EQ(adv_sess.error, SimErrorCode::kOk);

    // Role conflict: second AdvancingClient MUST be rejected!
    ClientSdkConfig adv2_cfg;
    adv2_cfg.roles_mask = static_cast<uint32_t>(ClientRole::kAdvancingClient);
    SimClientSdk adv2(adv2_cfg);
    EXPECT_EQ(adv2.Connect(&server).error, SimErrorCode::kRoleConflict);

    // Strict GT isolation: Advancing/Control client cannot subscribe to GT stream!
    EXPECT_EQ(adv_client.Subscribe("gt_boxes", [](const DeliveredSample&) {}).error,
              SimErrorCode::kUnauthorized);

    // ExternalEvaluator CAN subscribe to GT stream!
    ClientSdkConfig eval_cfg;
    eval_cfg.roles_mask = static_cast<uint32_t>(ClientRole::kExternalEvaluator);
    SimClientSdk eval_client(eval_cfg);
    ASSERT_EQ(eval_client.Connect(&server).error, SimErrorCode::kOk);
    EXPECT_EQ(eval_client.Subscribe("gt_boxes", [](const DeliveredSample&) {}).error,
              SimErrorCode::kOk);

    // Slow/hung Observer client: blocks indefinitely inside callback!
    std::mutex obs_mu;
    std::condition_variable obs_cv;
    bool release_observer = false;
    ClientSdkConfig obs_cfg;
    obs_cfg.roles_mask = static_cast<uint32_t>(ClientRole::kObserver);
    obs_cfg.max_buffered_samples_per_stream = 2;
    SimClientSdk obs_client(obs_cfg);
    ASSERT_EQ(obs_client.Connect(&server).error, SimErrorCode::kOk);
    ASSERT_EQ(obs_client.Subscribe("chassis",
                                   [&](const DeliveredSample&) {
                                       std::unique_lock<std::mutex> lk(obs_mu);
                                       obs_cv.wait(lk, [&]() { return release_observer; });
                                   })
                  .error,
              SimErrorCode::kOk);

    // Subscribe all 4 sensor streams on AdvancingClient
    std::atomic<uint32_t> cb_count{0};
    ASSERT_EQ(adv_client.Subscribe("front", [&](const DeliveredSample&) { ++cb_count; }).error,
              SimErrorCode::kOk);
    ASSERT_EQ(adv_client.Subscribe("rear", [&](const DeliveredSample&) { ++cb_count; }).error,
              SimErrorCode::kOk);
    ASSERT_EQ(adv_client.Subscribe("chassis", [&](const DeliveredSample&) { ++cb_count; }).error,
              SimErrorCode::kOk);
    ASSERT_EQ(adv_client.Subscribe("lidar", [&](const DeliveredSample&) { ++cb_count; }).error,
              SimErrorCode::kOk);

    // input_fence check: missing control seq=1 returns kInputNotReady without advancing time!
    auto r_not_ready = adv_client.Step({{"ego_ctrl", 1}}, 1000);
    EXPECT_EQ(r_not_ready.error, SimErrorCode::kInputNotReady);
    EXPECT_EQ(server.GetStepIndex(), 0u);
    EXPECT_EQ(server.GetTime(), RationalTime(0, 1));

    // Submit fenced control command -> Step 1 succeeds even while Observer is completely HUNG!
    VehicleCommand cmd;
    cmd.run_batch = server.GetRunId();
    cmd.vehicle_id = EntityId{1, 1};
    cmd.source = "ego_ctrl";
    cmd.seq = 1;
    cmd.field_mask = 1u << static_cast<uint8_t>(ControlDomain::kLateral);
    ASSERT_EQ(adv_client.AcquireControl(cmd.vehicle_id, cmd.field_mask), SimErrorCode::kOk);
    ASSERT_EQ(adv_client.SubmitControl(cmd), SimErrorCode::kOk);

    StepRequest req1{server.GetRunId(), /*request_id=*/101, /*expected_step=*/0,
                     {{"ego_ctrl", 1}}, 2000};
    auto s1 = adv_client.StepRaw(req1);
    EXPECT_EQ(s1.error, SimErrorCode::kOk);
    EXPECT_EQ(s1.step_index, 1u);
    EXPECT_EQ(s1.total_expected_samples, 4u);
    EXPECT_EQ(cb_count.load(), 4u);

    // Idempotent retry with identical request_id returns cached response without advancing!
    auto s1_retry = adv_client.StepRaw(req1);
    EXPECT_EQ(s1_retry.error, SimErrorCode::kOk);
    EXPECT_EQ(s1_retry.step_index, 1u);
    EXPECT_EQ(server.GetStepIndex(), 1u);
    EXPECT_EQ(cb_count.load(), 4u);

    // Conflicting duplicate request_id with different expected_step fails!
    StepRequest req1_conflict = req1;
    req1_conflict.expected_step = 99;
    EXPECT_EQ(adv_client.StepRaw(req1_conflict).error, SimErrorCode::kInvalidArgument);

    // Step 2 -> 5 samples; Step 3 -> 7 samples!
    auto s2 = adv_client.Step({}, 2000);
    EXPECT_EQ(s2.error, SimErrorCode::kOk);
    EXPECT_EQ(s2.total_expected_samples, 5u);

    auto s3 = adv_client.Step({}, 2000);
    EXPECT_EQ(s3.error, SimErrorCode::kOk);
    EXPECT_EQ(s3.total_expected_samples, 7u);
    EXPECT_EQ(cb_count.load(), 4u + 5u + 7u);

    // Unblock observer cleanly before teardown.
    {
        std::lock_guard<std::mutex> lk(obs_mu);
        release_observer = true;
    }
    obs_cv.notify_all();
}

TEST(SyncBarrierTest, P0_4_ServerCompletedAndStepInProgressAndTimeout) {
    // 1. ServerCompleted returns immediately even if client never sends BarrierAck.
    ServerConfig scfg;
    scfg.stepping_mode = SteppingMode::kSynchronous;
    scfg.step_period = RationalTime(1, 30);
    scfg.default_completion_level = CompletionLevel::kServerCompleted;
    SimServerIo srv_fast(scfg);
    ASSERT_EQ(srv_fast.RegisterStream({1, "front", "rgb", 30, 1, {0, 1}, false, false, false, 1, 1}),
              SimErrorCode::kOk);
    ASSERT_EQ(srv_fast.Start(), SimErrorCode::kOk);

    // Sink that intentionally never sends BarrierAck.
    struct NullSink : public IServerClientSink {
        void OnSamplePushed(const DeliveredSample&) override {}
        void OnStepManifest(const StepCompletionManifest&) override {}
    } null_sink;

    auto sess = srv_fast.Connect(static_cast<uint32_t>(ClientRole::kAdvancingClient), &null_sink,
                                 false, CompletionLevel::kServerCompleted);
    ASSERT_EQ(sess.error, SimErrorCode::kOk);
    ASSERT_EQ(srv_fast.SubscribeByStreamId(sess.client_id, 1).error, SimErrorCode::kOk);
    auto r = srv_fast.Step(sess.client_id, {srv_fast.GetRunId(), 1, 0, {}, 100});
    EXPECT_EQ(r.error, SimErrorCode::kOk);

    // 2. Concurrent different request_id returns kStepInProgress, and timeout freezes terminal state
    //    so a late BarrierAck cannot flip it to kOk!
    scfg.default_completion_level = CompletionLevel::kDataReceived;
    SimServerIo srv_bar(scfg);
    ASSERT_EQ(srv_bar.RegisterStream({1, "front", "rgb", 30, 1, {0, 1}, false, false, false, 1, 1}),
              SimErrorCode::kOk);
    ASSERT_EQ(srv_bar.Start(), SimErrorCode::kOk);

    std::atomic<bool> manifest_seen{false};
    StepCompletionManifest captured_manifest;
    struct HoldSink : public IServerClientSink {
        std::atomic<bool>& flag;
        StepCompletionManifest& cap;
        HoldSink(std::atomic<bool>& f, StepCompletionManifest& c) : flag(f), cap(c) {}
        void OnSamplePushed(const DeliveredSample&) override {}
        void OnStepManifest(const StepCompletionManifest& m) override {
            cap = m;
            flag.store(true);
        }
    } hold_sink(manifest_seen, captured_manifest);

    auto s_bar = srv_bar.Connect(static_cast<uint32_t>(ClientRole::kAdvancingClient), &hold_sink,
                                 false, CompletionLevel::kDataReceived);
    ASSERT_EQ(srv_bar.SubscribeByStreamId(s_bar.client_id, 1).error, SimErrorCode::kOk);

    StepResponse step_res;
    std::thread step_thr([&]() {
        step_res = srv_bar.Step(s_bar.client_id, {srv_bar.GetRunId(), 10, 0, {}, 80});
    });

    while (!manifest_seen.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    // Concurrent different request_id while step 10 is waiting on barrier -> kStepInProgress!
    auto conc = srv_bar.Step(s_bar.client_id, {srv_bar.GetRunId(), 11, 1, {}, 80});
    EXPECT_EQ(conc.error, SimErrorCode::kStepInProgress);

    step_thr.join();
    EXPECT_EQ(step_res.error, SimErrorCode::kDeliveryAckTimeout);

    // Late BarrierAck after timeout MUST NOT change final status to kOk!
    BarrierAck late_ack;
    late_ack.run_id = captured_manifest.run_id;
    late_ack.request_id = captured_manifest.request_id;
    late_ack.step_index = captured_manifest.step_index;
    late_ack.participant_client_id = s_bar.client_id;
    late_ack.subscription_version = captured_manifest.subscription_version;
    late_ack.achieved_level = CompletionLevel::kDataReceived;
    late_ack.status = SimErrorCode::kOk;
    EXPECT_EQ(srv_bar.SubmitBarrierAck(late_ack), SimErrorCode::kInvalidState);
    EXPECT_EQ(srv_bar.GetStepStatus(10).error, SimErrorCode::kDeliveryAckTimeout);
}

// ============================================================================
// P1-1: Dynamic Mid-Scan Subscription (10 Hz LiDAR at 33.33ms) & P1-4 Dual Streams
// ============================================================================

TEST(DynamicSubscriptionTest, P1_1_MidScanLidarConfirmsFirstCompleteWindow) {
    ServerConfig scfg;
    scfg.stepping_mode = SteppingMode::kSynchronous;
    scfg.step_period = RationalTime(1, 30);
    SimServerIo server(scfg);

    // 10 Hz rotating LiDAR (cross-step)
    ASSERT_EQ(server.RegisterStream({10, "lidar", "full_scan", 10, 1, {0, 1}, true, false, false, 1,
                                     1}),
              SimErrorCode::kOk);
    // Multi-stream camera (P1-4 ambiguity check)
    ASSERT_EQ(server.RegisterStream({20, "front_cam", "rgb", 30, 1, {0, 1}, false, false, false, 1,
                                     1}),
              SimErrorCode::kOk);
    ASSERT_EQ(server.RegisterStream({21, "front_cam", "nv12", 30, 1, {0, 1}, false, false, false, 1,
                                     1}),
              SimErrorCode::kOk);
    ASSERT_EQ(server.Start(), SimErrorCode::kOk);

    ClientSdkConfig cfg;
    cfg.roles_mask = static_cast<uint32_t>(ClientRole::kAdvancingClient);
    cfg.completion_level = CompletionLevel::kCallbackCompleted;
    SimClientSdk client(cfg);
    ASSERT_EQ(client.Connect(&server).error, SimErrorCode::kOk);

    // Ambiguous sensor shorthand with 2 streams must be rejected; explicit stream_id succeeds.
    EXPECT_EQ(client.Subscribe("front_cam", [](const DeliveredSample&) {}).error,
              SimErrorCode::kInvalidArgument);
    EXPECT_EQ(client.SubscribeStream(20, [](const DeliveredSample&) {}).error, SimErrorCode::kOk);

    // Advance 1 step to t = 1/30 s = 33.333... ms (MID-SCAN of scan 1: (0, 100ms]).
    ASSERT_EQ(client.Step().error, SimErrorCode::kOk);
    ASSERT_EQ(server.GetTime(), RationalTime(1, 30));

    // Case A: NO prior subscriber preserved (0, 100ms] history -> MUST confirm seq=2 at 200ms!
    std::vector<uint64_t> received_lidar_seqs;
    auto ack = client.Subscribe("lidar", [&](const DeliveredSample& s) {
        received_lidar_seqs.push_back(s.header.sequence);
    });
    ASSERT_EQ(ack.error, SimErrorCode::kOk);
    EXPECT_EQ(ack.effective_from, RationalTime(1, 30));
    EXPECT_EQ(ack.first_expected_sequence, 2u);
    EXPECT_EQ(ack.first_delivery_time, RationalTime(1, 5));  // 200 ms!

    // Steps 2 (66.67ms) and 3 (100ms): MUST NOT deliver partial scan 1!
    ASSERT_EQ(client.Step().error, SimErrorCode::kOk);
    ASSERT_EQ(client.Step().error, SimErrorCode::kOk);
    EXPECT_EQ(server.GetTime(), RationalTime(1, 10));
    EXPECT_TRUE(received_lidar_seqs.empty());

    // Steps 4, 5, 6 (200ms): delivers complete scan seq=2!
    ASSERT_EQ(client.Step().error, SimErrorCode::kOk);
    ASSERT_EQ(client.Step().error, SimErrorCode::kOk);
    ASSERT_EQ(client.Step().error, SimErrorCode::kOk);
    EXPECT_EQ(server.GetTime(), RationalTime(1, 5));
    EXPECT_EQ(received_lidar_seqs, (std::vector<uint64_t>{2u}));

    // Unsubscribe + re-subscribe increments generation without resetting sampling clock.
    ASSERT_EQ(client.Unsubscribe(ack.subscription_id), SimErrorCode::kOk);
    auto ack_re = client.Subscribe("lidar", [](const DeliveredSample&) {});
    ASSERT_EQ(ack_re.error, SimErrorCode::kOk);
    EXPECT_EQ(ack_re.generation, ack.generation + 1);
    EXPECT_EQ(ack_re.first_expected_sequence, 3u);
    EXPECT_EQ(ack_re.first_delivery_time, RationalTime(3, 10));  // 300 ms
}

TEST(DynamicSubscriptionTest, P1_1_MidScanLidarReusesFullHistoryWhenAnotherSubscriberActive) {
    ServerConfig scfg;
    scfg.stepping_mode = SteppingMode::kSynchronous;
    scfg.step_period = RationalTime(1, 30);
    SimServerIo server(scfg);
    ASSERT_EQ(server.RegisterStream({10, "lidar", "full_scan", 10, 1, {0, 1}, true, false, false, 1,
                                     1}),
              SimErrorCode::kOk);
    ASSERT_EQ(server.Start(), SimErrorCode::kOk);

    ClientSdkConfig adv_cfg;
    adv_cfg.roles_mask = static_cast<uint32_t>(ClientRole::kAdvancingClient);
    SimClientSdk client_a(adv_cfg);
    ASSERT_EQ(client_a.Connect(&server).error, SimErrorCode::kOk);

    // Client A subscribes at t = 0 -> preserves identical full history for (0, 100ms]!
    auto ack_a = client_a.Subscribe("lidar", [](const DeliveredSample&) {});
    ASSERT_EQ(ack_a.error, SimErrorCode::kOk);
    EXPECT_EQ(ack_a.first_expected_sequence, 1u);
    EXPECT_EQ(ack_a.first_delivery_time, RationalTime(1, 10));

    // Advance to 33.33ms (mid-scan).
    ASSERT_EQ(client_a.Step().error, SimErrorCode::kOk);

    // Client B joins at 33.33ms -> full history preserved by Client A, so seq=1 @ 100ms allowed!
    ClientSdkConfig b_cfg;
    b_cfg.roles_mask = static_cast<uint32_t>(ClientRole::kObserver);
    SimClientSdk client_b(b_cfg);
    ASSERT_EQ(client_b.Connect(&server).error, SimErrorCode::kOk);
    auto ack_b = client_b.Subscribe("lidar", [](const DeliveredSample&) {});
    ASSERT_EQ(ack_b.error, SimErrorCode::kOk);
    EXPECT_EQ(ack_b.first_expected_sequence, 1u);
    EXPECT_EQ(ack_b.first_delivery_time, RationalTime(1, 10));
}

// ============================================================================
// P1-3: HIL Pipeline, Mixed 20/30Hz Groups, EDF Sender, Atomic Assembler,
//       4 Deadlines (L=40ms, ack=45ms), PTP validity & Non-Strict Pacing Isolation
// ============================================================================

TEST(HilPipelineTest, MixedRate20And30HzDueBitmapsEdfSenderAndAtomicFragmentReassembly) {
    HilStreamCatalog cat;
    cat.run_batch = 1;
    cat.sync_group_id = 1;
    cat.strict_mode = true;
    cat.budget.compute_deadline_ns = 25000000LL;
    cat.budget.delivery_deadline_ns = 40000000LL;
    cat.budget.ack_deadline_ns = 45000000LL;

    // Invalid odd NV12 layout rejected before freeze!
    HilStreamSpec bad_nv12;
    bad_nv12.camera_id = "bad";
    bad_nv12.stream_id = 99;
    bad_nv12.bit_index = 5;
    bad_nv12.width = 1921;
    bad_nv12.height = 1080;
    bad_nv12.pixel_format = PixelFormat::kNV12;
    bad_nv12.stride_bytes = 1921;
    bad_nv12.frame_bytes = 1921 * 1080 * 3 / 2;
    EXPECT_EQ(cat.AddStream(bad_nv12), SimErrorCode::kInvalidPixelLayout);

    // Cam A: 20 Hz (bit 0), Cam B: 30 Hz (bit 1)
    HilStreamSpec cam20;
    cam20.camera_id = "cam_20hz";
    cam20.stream_id = 101;
    cam20.bit_index = 0;
    cam20.rate_num = 20;
    cam20.rate_den = 1;
    cam20.width = 64;
    cam20.height = 64;
    cam20.pixel_format = PixelFormat::kRGB24;
    cam20.stride_bytes = 64 * 3;
    cam20.frame_bytes = 64 * 64 * 3;
    cam20.priority = 1;

    HilStreamSpec cam30 = cam20;
    cam30.camera_id = "cam_30hz";
    cam30.stream_id = 102;
    cam30.bit_index = 1;
    cam30.rate_num = 30;
    cam30.rate_den = 1;
    cam30.priority = 0;  // Higher priority tie-breaker

    ASSERT_EQ(cat.AddStream(cam20), SimErrorCode::kOk);
    ASSERT_EQ(cat.AddStream(cam30), SimErrorCode::kOk);
    ASSERT_EQ(cat.Freeze(), SimErrorCode::kOk);
    EXPECT_EQ(cat.AddStream(cam20), SimErrorCode::kInvalidState);  // Frozen!

    // 1. Mixed-rate FrameGroupId + due-stream bitmap check
    HilFrameGroupScheduler sched(cat, /*t0_wall_ns=*/0);
    auto g1 = sched.NextFrameGroup();  // 33.33ms -> 30 Hz only
    auto g2 = sched.NextFrameGroup();  // 50ms -> 20 Hz only
    auto g3 = sched.NextFrameGroup();  // 66.67ms -> 30 Hz only
    auto g4 = sched.NextFrameGroup();  // 100ms -> BOTH!

    EXPECT_EQ(g1.key.frame_group_id, 1u);
    EXPECT_EQ(g1.key.sample_time, RationalTime(1, 30));
    EXPECT_EQ(g1.due_stream_bitmap, (1ULL << 1));

    EXPECT_EQ(g2.key.frame_group_id, 2u);
    EXPECT_EQ(g2.key.sample_time, RationalTime(1, 20));
    EXPECT_EQ(g2.due_stream_bitmap, (1ULL << 0));

    EXPECT_EQ(g3.key.frame_group_id, 3u);
    EXPECT_EQ(g3.key.sample_time, RationalTime(2, 30));
    EXPECT_EQ(g3.due_stream_bitmap, (1ULL << 1));

    EXPECT_EQ(g4.key.frame_group_id, 4u);
    EXPECT_EQ(g4.key.sample_time, RationalTime(1, 10));
    EXPECT_EQ(g4.due_stream_bitmap, (1ULL << 0) | (1ULL << 1));

    // 2. Single-link EDF sender: earliest deadline first, then priority, then stream_id
    HilEdfSender sender;
    HilSendTask t_late{2, 101, "cam_20hz", 1, 1, /*deadline=*/90000000LL, /*prio=*/0, 0,
                       25000000000ULL, {}, std::vector<uint8_t>(1000, 1)};
    HilSendTask t_early_lowp{1, 101, "cam_20hz", 2, 1, /*deadline=*/50000000LL, /*prio=*/2, 0,
                             25000000000ULL, {}, std::vector<uint8_t>(1000, 2)};
    HilSendTask t_early_highp{1, 102, "cam_30hz", 3, 1, /*deadline=*/50000000LL, /*prio=*/0, 0,
                              25000000000ULL, {}, std::vector<uint8_t>(1000, 3)};
    ASSERT_EQ(sender.Enqueue(t_late, 0), SimErrorCode::kOk);
    ASSERT_EQ(sender.Enqueue(t_early_lowp, 0), SimErrorCode::kOk);
    ASSERT_EQ(sender.Enqueue(t_early_highp, 0), SimErrorCode::kOk);

    HilSendRecord r1, r2, r3;
    ASSERT_TRUE(sender.DispatchNext(0, &r1));
    ASSERT_TRUE(sender.DispatchNext(0, &r2));
    ASSERT_TRUE(sender.DispatchNext(0, &r3));
    EXPECT_EQ(r1.task.sample_id, 3u);  // Earliest deadline + highest priority
    EXPECT_EQ(r2.task.sample_id, 2u);  // Earliest deadline + lower priority
    EXPECT_EQ(r3.task.sample_id, 1u);  // Later deadline
    EXPECT_EQ(r2.send_start_ns, r1.send_finish_ns);
    EXPECT_EQ(r3.send_start_ns, r2.send_finish_ns);

    // 3. Receiver-side atomic assembler: out-of-order fragments, duplicate fragment,
    //    strict group-order delivery, and whole-group failure on missing stream!
    HilFrameAssembler assembler(cat);
    ASSERT_EQ(assembler.RegisterExpectedGroup(g1), SimErrorCode::kOk);
    ASSERT_EQ(assembler.RegisterExpectedGroup(g2), SimErrorCode::kOk);
    ASSERT_EQ(assembler.RegisterExpectedGroup(g3), SimErrorCode::kOk);
    ASSERT_EQ(assembler.RegisterExpectedGroup(g4), SimErrorCode::kOk);

    std::vector<uint8_t> payload_30(256, 0x33);
    std::vector<uint8_t> payload_20(256, 0x22);

    // Deliver g2 BEFORE g1 arrives -> strict group order holds g2 until g1 completes!
    auto g2_frags = HilEdfSender::FragmentPayload(g2, cam20, 20, 1, 2, payload_20, 100);
    // Feed fragments out of order + one exact duplicate
    ASSERT_EQ(assembler.IngestFragment(g2_frags[2], g2.release_wall_ns + 5000000LL),
              SimErrorCode::kOk);
    ASSERT_EQ(assembler.IngestFragment(g2_frags[0], g2.release_wall_ns + 6000000LL),
              SimErrorCode::kOk);
    ASSERT_EQ(assembler.IngestFragment(g2_frags[0], g2.release_wall_ns + 6500000LL),
              SimErrorCode::kOk);  // Duplicate!
    ASSERT_EQ(assembler.IngestFragment(g2_frags[1], g2.release_wall_ns + 7000000LL),
              SimErrorCode::kOk);
    EXPECT_EQ(assembler.DuplicateFragmentsIgnored(), 1u);
    EXPECT_TRUE(assembler.TakeDeliveredGroups().empty());  // Blocked by g1!

    // Now g1 arrives cleanly at g1.T + 20ms -> BOTH g1 and g2 deliver atomically in strict order!
    auto g1_frags = HilEdfSender::FragmentPayload(g1, cam30, 10, 1, 1, payload_30, 128);
    int64_t g1_done_ns = g1.release_wall_ns + 20000000LL;
    for (const auto& f : g1_frags) {
        ASSERT_EQ(assembler.IngestFragment(f, g1_done_ns), SimErrorCode::kOk);
    }
    auto delivered = assembler.TakeDeliveredGroups();
    ASSERT_EQ(delivered.size(), 2u);
    EXPECT_EQ(delivered[0].key.frame_group_id, 1u);
    EXPECT_EQ(delivered[1].key.frame_group_id, 2u);
    EXPECT_EQ(delivered[0].streams[102].data, payload_30);
    EXPECT_EQ(delivered[1].streams[101].data, payload_20);
    (void)assembler.TakeDeliveryAcks();

    // Late fragment to already-closed g1 MUST be rejected!
    EXPECT_EQ(assembler.IngestFragment(g1_frags[0], g1_done_ns + 1000), SimErrorCode::kInvalidState);
    EXPECT_EQ(assembler.RejectedLateFragments(), 1u);

    // Group 3: inject conflicting overlapping fragment -> whole group fails!
    auto g3_frags = HilEdfSender::FragmentPayload(g3, cam30, 30, 2, 3, payload_30, 128);
    ASSERT_EQ(assembler.IngestFragment(g3_frags[0], g3.release_wall_ns + 10000000LL),
              SimErrorCode::kOk);
    HilFrameFragment bad_overlap = g3_frags[0];
    bad_overlap.data[0] ^= 0xFF;  // Conflicting byte at offset 0!
    EXPECT_EQ(assembler.IngestFragment(bad_overlap, g3.release_wall_ns + 11000000LL),
              SimErrorCode::kInvalidArgument);

    // Group 4 (requires BOTH 20Hz & 30Hz): only 30Hz arrives, 20Hz missing -> timeout fails whole group!
    auto g4_frags30 = HilEdfSender::FragmentPayload(g4, cam30, 40, 3, 4, payload_30, 256);
    ASSERT_EQ(assembler.IngestFragment(g4_frags30[0], g4.release_wall_ns + 10000000LL),
              SimErrorCode::kOk);
    assembler.CheckTimeouts(g4.release_wall_ns + 41000000LL);  // Past L=40ms!

    // Neither g3 nor g4 delivered as valid!
    EXPECT_TRUE(assembler.TakeDeliveredGroups().empty());
    auto acks = assembler.TakeDeliveryAcks();
    ASSERT_EQ(acks.size(), 2u);
    EXPECT_EQ(acks[0].key.frame_group_id, 3u);
    EXPECT_NE(acks[0].status, SimErrorCode::kOk);
    EXPECT_EQ(acks[1].key.frame_group_id, 4u);
    EXPECT_EQ(acks[1].status, SimErrorCode::kRealtimeDeadlineExceeded);
    EXPECT_EQ(acks[1].missing_stream_bitmap, (1ULL << 0));  // Exactly 20Hz (bit 0) missing!
}

TEST(HilPipelineTest, P1_3_FourDeadlinesDeliveryMissVsAckTimeoutAndPtpAndNonStrictPacing) {
    // 1. Strict 4-deadline boundary test: L = 40 ms, ack_deadline = 45 ms
    HilStreamCatalog strict_cat;
    strict_cat.run_batch = 1;
    strict_cat.strict_mode = true;
    strict_cat.budget.compute_deadline_ns = 30000000LL;
    strict_cat.budget.delivery_deadline_ns = 40000000LL;
    strict_cat.budget.ack_deadline_ns = 45000000LL;
    strict_cat.budget.control_deadline_ns = 60000000LL;
    strict_cat.budget.control_applicable = true;
    strict_cat.budget.max_ptp_error_bound_ns = 500000LL;  // 0.5 ms

    HilStreamSpec cam;
    cam.camera_id = "front";
    cam.stream_id = 1;
    cam.bit_index = 0;
    cam.width = 64;
    cam.height = 64;
    cam.stride_bytes = 64 * 3;
    cam.frame_bytes = 64 * 64 * 3;
    ASSERT_EQ(strict_cat.AddStream(cam), SimErrorCode::kOk);
    ASSERT_EQ(strict_cat.Freeze(), SimErrorCode::kOk);

    HilFrameGroupScheduler sched(strict_cat, 0);
    auto m1 = sched.NextFrameGroup();
    auto m2 = sched.NextFrameGroup();
    auto m3 = sched.NextFrameGroup();
    auto m4 = sched.NextFrameGroup();

    HilDeadlineMonitor mon(strict_cat);
    mon.SetPtpStatus({true, 1, 0, 100000LL});  // Locked, 0.1ms error <= 0.5ms
    mon.RecordGroupScheduled(m1);
    mon.RecordGroupScheduled(m2);
    mon.RecordGroupScheduled(m3);
    mon.RecordGroupScheduled(m4);

    // Case 1: avail = 39ms, ack = 42ms, compute = 20ms, control = 55ms -> PASS!
    mon.RecordComputeDone(1, m1.release_wall_ns + 20000000LL);
    DeliveryAck ack1;
    ack1.run_batch = 1;
    ack1.key = m1.key;
    ack1.due_stream_bitmap = m1.due_stream_bitmap;
    ack1.missing_stream_bitmap = 0;
    ack1.available_wall_ns = m1.release_wall_ns + 39000000LL;
    ack1.clock_error_bound_ns = 100000LL;
    ack1.measurement_valid = true;
    ack1.status = SimErrorCode::kOk;
    mon.RecordDeliveryAck(ack1, m1.release_wall_ns + 42000000LL);
    mon.RecordControlEffective(1, m1.release_wall_ns + 55000000LL);

    auto v1 = mon.GetVerdict(1);
    ASSERT_TRUE(v1.has_value());
    EXPECT_EQ(v1->status, SimErrorCode::kOk);
    EXPECT_TRUE(v1->delivery_ok);
    EXPECT_TRUE(v1->ack_ok);
    EXPECT_TRUE(v1->control_ok);
    EXPECT_FALSE(mon.IsAuthorizationFrozen());

    // Case 2: avail = 41ms (> 40ms), ack = 42ms (<= 45ms) -> DELIVERY MISS (NOT ack timeout)!
    DeliveryAck ack2 = ack1;
    ack2.key = m2.key;
    ack2.available_wall_ns = m2.release_wall_ns + 41000000LL;
    mon.RecordDeliveryAck(ack2, m2.release_wall_ns + 42000000LL);

    auto v2 = mon.GetVerdict(2);
    ASSERT_TRUE(v2.has_value());
    EXPECT_EQ(v2->status, SimErrorCode::kRealtimeDeadlineExceeded);
    EXPECT_FALSE(v2->delivery_ok);
    EXPECT_TRUE(v2->ack_ok);
    EXPECT_TRUE(mon.IsAuthorizationFrozen());

    // Case 3: No ack by 45ms -> DELIVERY_ACK_TIMEOUT, delivery fact unknown!
    mon.EvaluateAckTimeouts(m3.release_wall_ns + 46000000LL);
    auto v3 = mon.GetVerdict(3);
    ASSERT_TRUE(v3.has_value());
    EXPECT_EQ(v3->status, SimErrorCode::kDeliveryAckTimeout);
    EXPECT_TRUE(v3->delivery_fact_unknown);
    EXPECT_FALSE(v3->ack_ok);

    // Late ack at 50ms only records diagnostic; MUST NOT flip verdict to PASS!
    DeliveryAck ack3_late = ack1;
    ack3_late.key = m3.key;
    ack3_late.available_wall_ns = m3.release_wall_ns + 35000000LL;
    mon.RecordDeliveryAck(ack3_late, m3.release_wall_ns + 50000000LL);
    v3 = mon.GetVerdict(3);
    EXPECT_EQ(v3->status, SimErrorCode::kDeliveryAckTimeout);
    EXPECT_TRUE(v3->late_ack_diagnostic_recorded);

    // Case 4: PTP unlocked -> measurement invalid, CANNOT pass even if latencies are small!
    mon.SetPtpStatus({false, 2, 0, 5000000LL});
    DeliveryAck ack4 = ack1;
    ack4.key = m4.key;
    ack4.available_wall_ns = m4.release_wall_ns + 20000000LL;
    ack4.clock_error_bound_ns = 5000000LL;
    mon.RecordDeliveryAck(ack4, m4.release_wall_ns + 25000000LL);
    auto v4 = mon.GetVerdict(4);
    ASSERT_TRUE(v4.has_value());
    EXPECT_FALSE(v4->measurement_valid);
    EXPECT_NE(v4->status, SimErrorCode::kOk);

    // 2. Non-strict pacing_version update: ONLY affects unreleased future groups!
    HilStreamCatalog ns_cat;
    ns_cat.run_batch = 2;
    ns_cat.sync_group_id = 1;
    ns_cat.strict_mode = false;
    ns_cat.budget = strict_cat.budget;
    ASSERT_EQ(ns_cat.AddStream(cam), SimErrorCode::kOk);
    ASSERT_EQ(ns_cat.Freeze(), SimErrorCode::kOk);

    HilFrameGroupScheduler ns_sched(ns_cat, /*t0_wall_ns=*/1000000000LL);
    auto n1 = ns_sched.NextFrameGroup();
    auto n2 = ns_sched.NextFrameGroup();
    auto n3 = ns_sched.NextFrameGroup();

    HilFrameAssembler ns_asm(ns_cat);
    ASSERT_EQ(ns_asm.RegisterExpectedGroup(n1), SimErrorCode::kOk);
    ASSERT_EQ(ns_asm.RegisterExpectedGroup(n2), SimErrorCode::kOk);
    ASSERT_EQ(ns_asm.RegisterExpectedGroup(n3), SimErrorCode::kOk);

    // Group 1 is already released at its original T; groups 2 and 3 are NOT yet released.
    ASSERT_EQ(ns_asm.MarkGroupReleased(1, n1.release_wall_ns), SimErrorCode::kOk);
    int64_t g1_orig_t = *ns_asm.GetGroupScheduledReleaseNs(1);
    int64_t g2_orig_t = *ns_asm.GetGroupScheduledReleaseNs(2);
    int64_t g3_orig_t = *ns_asm.GetGroupScheduledReleaseNs(3);

    // Inject +20ms slowdown affecting unreleased groups >= 2.
    PacingUpdate upd;
    upd.run_batch = 2;
    upd.pacing_version = 2;
    upd.first_affected_unreleased_group_id = 2;
    upd.cumulative_offset_ns = 20000000LL;

    auto res1 = ns_asm.ApplyPacingUpdate(upd);
    EXPECT_EQ(res1.status, SimErrorCode::kOk);
    EXPECT_FALSE(res1.duplicate_ignored);
    EXPECT_EQ(res1.updated_future_groups, 2u);

    // Group 1 (already released) MUST NOT be rewritten! Groups 2 & 3 shift by +20ms ONCE!
    EXPECT_EQ(*ns_asm.GetGroupScheduledReleaseNs(1), g1_orig_t);
    EXPECT_EQ(*ns_asm.GetGroupScheduledReleaseNs(2), g2_orig_t + 20000000LL);
    EXPECT_EQ(*ns_asm.GetGroupScheduledReleaseNs(3), g3_orig_t + 20000000LL);

    // Duplicate pacing_version=2 notification -> idempotent ignore, NO double shift!
    auto res_dup = ns_asm.ApplyPacingUpdate(upd);
    EXPECT_EQ(res_dup.status, SimErrorCode::kOk);
    EXPECT_TRUE(res_dup.duplicate_ignored);
    EXPECT_EQ(*ns_asm.GetGroupScheduledReleaseNs(2), g2_orig_t + 20000000LL);

    // Version gap (jumping 2 -> 4) -> flags needs_resync!
    PacingUpdate gap_upd = upd;
    gap_upd.pacing_version = 4;
    auto res_gap = ns_asm.ApplyPacingUpdate(gap_upd);
    EXPECT_TRUE(res_gap.needs_resync);
    EXPECT_NE(res_gap.status, SimErrorCode::kOk);
}

TEST(HilPipelineTest, Over100ConsecutiveGroupsWithoutDeadlockAndExpiredSheddingAndBoundedMonitor) {
    HilStreamCatalog cat;
    cat.run_batch = 7;
    cat.sync_group_id = 1;
    cat.strict_mode = true;
    cat.budget.compute_deadline_ns = 30000000LL;
    cat.budget.delivery_deadline_ns = 40000000LL;
    cat.budget.ack_deadline_ns = 45000000LL;

    HilStreamSpec cam;
    cam.camera_id = "front_hd";
    cam.stream_id = 1;
    cam.bit_index = 0;
    cam.rate_num = 30;
    cam.rate_den = 1;
    cam.width = 64;
    cam.height = 64;
    cam.pixel_format = PixelFormat::kRGB24;
    cam.stride_bytes = 64 * 3;
    cam.frame_bytes = 64 * 64 * 3;
    ASSERT_EQ(cat.AddStream(cam), SimErrorCode::kOk);
    ASSERT_EQ(cat.Freeze(), SimErrorCode::kOk);

    // 1. Run 120 consecutive frame groups with default max_open_groups=64 (previously deadlocked at 65!)
    HilFrameGroupScheduler sched(cat, 0);
    HilFrameAssembler assembler(cat, /*max_open_groups=*/64);
    HilDeadlineMonitor monitor(cat, /*max_entries=*/32);

    std::vector<uint8_t> payload(4096, 0x5A);
    uint64_t total_delivered = 0;
    for (uint32_t idx = 1; idx <= 120; ++idx) {
        payload[0] = static_cast<uint8_t>(idx & 0xFFu);
        auto m = sched.NextFrameGroup();
        ASSERT_EQ(assembler.RegisterExpectedGroup(m), SimErrorCode::kOk)
            << "Deadlocked at group " << idx;
        monitor.RecordGroupScheduled(m);

        auto frags = HilEdfSender::FragmentPayload(m, cam, idx, idx, idx, payload, 1024);
        ASSERT_EQ(frags.size(), 4u);
        // Deliver out-of-order with a duplicate fragment to exercise interval merging + memcpy.
        int64_t arrival_ns = m.release_wall_ns + 5000000LL;
        ASSERT_EQ(assembler.IngestFragment(frags[3], arrival_ns), SimErrorCode::kOk);
        ASSERT_EQ(assembler.IngestFragment(frags[1], arrival_ns), SimErrorCode::kOk);
        ASSERT_EQ(assembler.IngestFragment(frags[1], arrival_ns), SimErrorCode::kOk);
        ASSERT_EQ(assembler.IngestFragment(frags[0], arrival_ns), SimErrorCode::kOk);
        ASSERT_EQ(assembler.IngestFragment(frags[2], arrival_ns), SimErrorCode::kOk);

        auto delivered = assembler.TakeDeliveredGroups();
        ASSERT_EQ(delivered.size(), 1u);
        EXPECT_EQ(delivered[0].key.frame_group_id, static_cast<uint64_t>(idx));
        EXPECT_EQ(delivered[0].streams[1].data, payload);
        total_delivered += delivered.size();

        auto acks = assembler.TakeDeliveryAcks();
        ASSERT_EQ(acks.size(), 1u);
        monitor.RecordDeliveryAck(acks[0], m.release_wall_ns + 10000000LL);
    }
    EXPECT_EQ(total_delivered, 120u);
    EXPECT_EQ(assembler.OpenGroupCount(), 0u);
    EXPECT_EQ(assembler.DuplicateFragmentsIgnored(), 120u);

    // Bounded monitor evicts old entries past cap=32 while preserving full 120-group stats.
    EXPECT_LE(monitor.EntryCount(), 32u);
    auto summary = monitor.GetSummary();
    EXPECT_EQ(summary.total_groups, 120u);
    EXPECT_EQ(summary.passed_groups, 120u);

    // 2. HilEdfSender sheds already-expired tasks instead of starving later valid tasks.
    HilEdfSender sender;
    HilSendTask expired_task{1, 1, "front_hd", 1, 1, /*deadline_ns=*/10000000LL, 0, 0,
                             25000000000ULL, {}, std::vector<uint8_t>(256, 1)};
    HilSendTask fresh_task{2, 1, "front_hd", 2, 2, /*deadline_ns=*/50000000LL, 0, 0,
                           25000000000ULL, {}, std::vector<uint8_t>(256, 2)};
    ASSERT_EQ(sender.Enqueue(expired_task, 0), SimErrorCode::kOk);
    ASSERT_EQ(sender.Enqueue(fresh_task, 0), SimErrorCode::kOk);

    HilSendRecord rec;
    ASSERT_TRUE(sender.DispatchNext(/*current_wall_ns=*/20000000LL, &rec));
    EXPECT_EQ(rec.task.sample_id, 2u);
    EXPECT_EQ(sender.ShedExpiredCount(), 1u);
    EXPECT_EQ(sender.QueueSize(), 0u);
}

TEST(BufferLeasePoolTest, ClientCrashReclamationTtlAndShmRingOobHeaderRejection) {
    // 1. Client-crash reclamation frees retired pool & unblocks new run activation.
    VirtualWallClock clock(1000000000LL);
    BufferLeasePoolManager mgr(/*num_slots=*/2, /*slot_size_bytes=*/1024,
                               /*retired_byte_budget=*/2048, /*initial_run_batch=*/1, &clock);
    WriteSlotHandle wh;
    ASSERT_EQ(mgr.AcquireForWrite(&wh), SimErrorCode::kOk);
    ASSERT_EQ(mgr.CommitWrite(wh, 32, false), SimErrorCode::kOk);
    BufferLease crashed_lease;
    ASSERT_EQ(mgr.GrantLease(wh, "client_42", &crashed_lease), SimErrorCode::kOk);
    EXPECT_EQ(mgr.ActiveLeaseCountForHolder("client_42"), 1u);

    // Reset retires pool 1 -> hits budget and blocks new run until leases drain.
    EXPECT_EQ(mgr.RetireOnReset(2), SimErrorCode::kBufferPoolExhausted);
    EXPECT_EQ(mgr.RetiredPoolCount(), 1u);

    // Crashed client disconnects -> ReclaimClientLeases destroys retired pool!
    EXPECT_EQ(mgr.ReclaimClientLeases(42u), 1u);
    EXPECT_EQ(mgr.ActiveLeaseCountForHolder("client_42"), 0u);
    EXPECT_EQ(mgr.RetiredPoolCount(), 0u);
    ASSERT_EQ(mgr.TryActivateNewBatch(2), SimErrorCode::kOk);

    // 2. TTL expiration reclaims abandoned leases.
    WriteSlotHandle wh2;
    ASSERT_EQ(mgr.AcquireForWrite(&wh2), SimErrorCode::kOk);
    ASSERT_EQ(mgr.CommitWrite(wh2, 16, false), SimErrorCode::kOk);
    BufferLease ttl_lease;
    ASSERT_EQ(mgr.GrantLease(wh2, "slow_holder", &ttl_lease), SimErrorCode::kOk);
    EXPECT_EQ(mgr.ReclaimExpiredLeases(clock.NowNs() + 1000000LL, 5000000LL), 0u);
    EXPECT_EQ(mgr.ReclaimExpiredLeases(clock.NowNs() + 6000000LL, 5000000LL), 1u);
    EXPECT_EQ(mgr.FreeSlotCount(), 2u);

    // 3. ShmRingChannel::Open rejects corrupted OOB header geometry.
    const std::string bad_shm = "/gs_sim_bad_ring_" + std::to_string(::getpid());
    ::shm_unlink(bad_shm.c_str());
    int fd = ::shm_open(bad_shm.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    ASSERT_GE(fd, 0);
    constexpr size_t kTinyShmBytes = 128;
    ASSERT_EQ(::ftruncate(fd, static_cast<off_t>(kTinyShmBytes)), 0);
    void* mem = ::mmap(nullptr, kTinyShmBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ASSERT_NE(mem, MAP_FAILED);
    std::memset(mem, 0, kTinyShmBytes);
    // Write valid magic/version ("GSSH", v1) but malicious slot_count * slot_stride > 128!
    uint32_t hdr_words[6] = {
        0x47535348u,  // magic
        1u,           // version
        100000u,      // slot_count (OOB!)
        4096u,        // slot_stride
        4000u,        // slot_payload_bytes
        0u,
    };
    std::memcpy(mem, hdr_words, sizeof(hdr_words));
    ::munmap(mem, kTinyShmBytes);
    ::close(fd);

    ShmRingChannel ch;
    EXPECT_EQ(ch.Open(bad_shm), SimErrorCode::kInvalidState);
    EXPECT_FALSE(ch.IsOpen());
    ::shm_unlink(bad_shm.c_str());
}

TEST(SyncBarrierTest, DisconnectReleasesControlAndLeasesAndSdkSurvivesSeqGapAndParallelCallbacks) {
    // 1. SimServerIo::Disconnect releases vehicle control ownership & BufferLeases.
    ServerConfig scfg;
    scfg.stepping_mode = SteppingMode::kSynchronous;
    scfg.step_period = RationalTime(1, 30);
    scfg.buffer_pool_slots = 2;
    SimServerIo server(scfg);
    ASSERT_EQ(server.RegisterStream({1, "front", "rgb", 30, 1, {0, 1}, false, false, false, 1, 1}),
              SimErrorCode::kOk);
    ASSERT_EQ(server.Start(), SimErrorCode::kOk);

    ClientSdkConfig ctrl_cfg;
    ctrl_cfg.roles_mask = ClientRole::kAdvancingClient | ClientRole::kControlClient;
    SimClientSdk c1(ctrl_cfg);
    auto s1 = c1.Connect(&server);
    ASSERT_EQ(s1.error, SimErrorCode::kOk);
    const EntityId ego{1, 1};
    const uint32_t lat_mask = 1u << static_cast<uint8_t>(ControlDomain::kLateral);
    ASSERT_EQ(c1.AcquireControl(ego, lat_mask), SimErrorCode::kOk);

    // Pin a lease manually for client_1 to simulate an unreleased transport slot on disconnect.
    WriteSlotHandle wh;
    ASSERT_EQ(server.BufferPool().AcquireForWrite(&wh), SimErrorCode::kOk);
    ASSERT_EQ(server.BufferPool().CommitWrite(wh, 16, false), SimErrorCode::kOk);
    BufferLease pinned;
    ASSERT_EQ(server.BufferPool().GrantLease(wh, "client_" + std::to_string(s1.client_id), &pinned),
              SimErrorCode::kOk);
    EXPECT_EQ(server.BufferPool().FreeSlotCount(), 1u);

    // Another control client cannot steal control while c1 is connected.
    ClientSdkConfig ctrl2_cfg;
    ctrl2_cfg.roles_mask = static_cast<uint32_t>(ClientRole::kControlClient);
    SimClientSdk c2(ctrl2_cfg);
    ASSERT_EQ(c2.Connect(&server).error, SimErrorCode::kOk);
    EXPECT_EQ(c2.AcquireControl(ego, lat_mask), SimErrorCode::kRoleConflict);

    // Disconnect c1 -> control ownership AND pinned BufferLease are immediately released!
    ASSERT_EQ(c1.Disconnect(), SimErrorCode::kOk);
    EXPECT_EQ(server.BufferPool().FreeSlotCount(), 2u);
    EXPECT_EQ(c2.AcquireControl(ego, lat_mask), SimErrorCode::kOk);

    // 2. SimClientSdk survives a permanently missing sequence gap without stalling forever.
    ClientSdkConfig gap_cfg;
    gap_cfg.max_buffered_samples_per_stream = 4;
    gap_cfg.callback_worker_threads = 2;
    SimClientSdk gap_sdk(gap_cfg);

    std::mutex gap_mu;
    std::condition_variable gap_cv;
    std::vector<uint64_t> got_seqs;
    gap_sdk.RegisterStandaloneSubscription(
        /*stream_id=*/10, /*sub_id=*/1, /*gen=*/1, /*first_expected_seq=*/1,
        [&](const DeliveredSample& s) {
            std::lock_guard<std::mutex> lk(gap_mu);
            got_seqs.push_back(s.header.sequence);
            gap_cv.notify_all();
        });

    // Skip seq=1 permanently; push seq=2, 3, 4, 5, 6.
    for (uint64_t seq = 2; seq <= 6; ++seq) {
        DeliveredSample ds;
        ds.header.run_batch = 1;
        ds.header.sensor_id = "cam";
        ds.header.stream_id = 10;
        ds.header.sequence = seq;
        ds.subscription_id = 1;
        ds.subscription_generation = 1;
        gap_sdk.OnSamplePushed(ds);
    }
    {
        std::unique_lock<std::mutex> lk(gap_mu);
        ASSERT_TRUE(gap_cv.wait_for(lk, std::chrono::seconds(2),
                                    [&]() { return got_seqs.size() == 5u; }));
    }
    EXPECT_EQ(got_seqs, (std::vector<uint64_t>{2, 3, 4, 5, 6}));
    EXPECT_EQ(gap_sdk.DroppedGapSamples(), 1u);

    // 3. Per-subscription parallel dispatch: a blocked camera callback must NOT block chassis!
    std::mutex par_mu;
    std::condition_variable par_cv;
    bool cam_entered = false;
    bool release_cam = false;
    bool chassis_done = false;

    gap_sdk.RegisterStandaloneSubscription(
        /*stream_id=*/20, /*sub_id=*/2, /*gen=*/1, /*first_expected_seq=*/1,
        [&](const DeliveredSample&) {
            std::unique_lock<std::mutex> lk(par_mu);
            cam_entered = true;
            par_cv.notify_all();
            par_cv.wait(lk, [&]() { return release_cam; });
        });
    gap_sdk.RegisterStandaloneSubscription(
        /*stream_id=*/21, /*sub_id=*/3, /*gen=*/1, /*first_expected_seq=*/1,
        [&](const DeliveredSample&) {
            std::lock_guard<std::mutex> lk(par_mu);
            chassis_done = true;
            par_cv.notify_all();
        });

    DeliveredSample cam_s;
    cam_s.header.run_batch = 1;
    cam_s.header.stream_id = 20;
    cam_s.header.sequence = 1;
    cam_s.subscription_id = 2;
    gap_sdk.OnSamplePushed(cam_s);

    {
        std::unique_lock<std::mutex> lk(par_mu);
        ASSERT_TRUE(par_cv.wait_for(lk, std::chrono::seconds(2), [&]() { return cam_entered; }));
    }

    DeliveredSample ch_s;
    ch_s.header.run_batch = 1;
    ch_s.header.stream_id = 21;
    ch_s.header.sequence = 1;
    ch_s.subscription_id = 3;
    gap_sdk.OnSamplePushed(ch_s);

    {
        std::unique_lock<std::mutex> lk(par_mu);
        ASSERT_TRUE(par_cv.wait_for(lk, std::chrono::seconds(2), [&]() { return chassis_done; }));
        release_cam = true;
    }
    par_cv.notify_all();
}

// ============================================================================
// T3-2 / T3-3 / T3-4: Zero-Copy SHM Peek/Release, SCM_RIGHTS FD Passing,
//                     Persistent HilEdfSender & Slab-Pooled HilFrameAssembler
// ============================================================================

TEST(BufferLeasePoolTest, ShmZeroCopyPeekReleaseAndBackpressure) {
    const std::string shm_name = "/gs_sim_zc_peek_" + std::to_string(::getpid());
    ShmRingChannel producer;
    ASSERT_EQ(producer.Create(shm_name, /*slot_count=*/2, /*slot_payload_bytes=*/1024),
              SimErrorCode::kOk);
    ShmRingChannel consumer;
    ASSERT_EQ(consumer.Open(shm_name), SimErrorCode::kOk);

    EXPECT_EQ(producer.PendingCount(), 0u);
    EXPECT_EQ(producer.FreeCount(), 2u);

    std::vector<uint8_t> p1(512, 0x3Au);
    std::vector<uint8_t> p2(256, 0x7Cu);
    std::vector<uint8_t> p3(128, 0xC5u);

    ASSERT_EQ(producer.Push(p1.data(), static_cast<uint32_t>(p1.size()), 10), SimErrorCode::kOk);
    ASSERT_EQ(producer.Push(p2.data(), static_cast<uint32_t>(p2.size()), 11), SimErrorCode::kOk);
    EXPECT_EQ(producer.PendingCount(), 2u);
    EXPECT_EQ(producer.FreeCount(), 0u);

    // Explicit backpressure when ring is full.
    EXPECT_EQ(producer.Push(p3.data(), static_cast<uint32_t>(p3.size()), 12),
              SimErrorCode::kBufferPoolExhausted);

    // Zero-copy Peek pins the slot until Release is called.
    ShmSpan span1{};
    ASSERT_EQ(consumer.Peek(&span1), SimErrorCode::kOk);
    ASSERT_NE(span1.data, nullptr);
    EXPECT_EQ(span1.size, p1.size());
    EXPECT_EQ(span1.seq, 10u);
    EXPECT_EQ(std::memcmp(span1.data, p1.data(), p1.size()), 0);

    // Slot remains pinned before Release -> producer STILL sees backpressure!
    EXPECT_EQ(producer.Push(p3.data(), static_cast<uint32_t>(p3.size()), 12),
              SimErrorCode::kBufferPoolExhausted);

    consumer.Release(span1);
    EXPECT_EQ(producer.FreeCount(), 1u);

    // Now producer can push p3 cleanly.
    ASSERT_EQ(producer.Push(p3.data(), static_cast<uint32_t>(p3.size()), 12), SimErrorCode::kOk);

    ShmSpan span2{};
    ASSERT_EQ(consumer.Peek(&span2), SimErrorCode::kOk);
    EXPECT_EQ(span2.seq, 11u);
    EXPECT_EQ(span2.size, p2.size());
    EXPECT_EQ(std::memcmp(span2.data, p2.data(), p2.size()), 0);
    consumer.Release(span2);

    ShmSpan span3{};
    ASSERT_EQ(consumer.Peek(&span3), SimErrorCode::kOk);
    EXPECT_EQ(span3.seq, 12u);
    EXPECT_EQ(span3.size, p3.size());
    EXPECT_EQ(std::memcmp(span3.data, p3.data(), p3.size()), 0);
    consumer.Release(span3);

    EXPECT_EQ(consumer.PendingCount(), 0u);
    EXPECT_EQ(consumer.Peek(&span3), SimErrorCode::kNotFound);

    consumer.Close();
    producer.Close();
}

TEST(WireProtocolTest, UdsScmRightsFdPassingRoundTrip) {
    const std::string sock_path = "/tmp/gs_sim_scm_test_" + std::to_string(::getpid()) + ".sock";
    UnixDomainSocketServer srv;
    ASSERT_EQ(srv.Listen(sock_path), SimErrorCode::kOk);

    std::atomic<bool> srv_ok{false};
    std::string received_mem_text;
    uint64_t received_ev_val = 0;
    WireExternalMemoryFdMsg received_meta{};

    std::thread srv_thread([&]() {
        auto conn = srv.Accept(5000);
        if (!conn) return;
        WireFrame rf{};
        std::vector<int> fds;
        if (conn->RecvFrameWithFds(&rf, &fds, 5000) != SimErrorCode::kOk) return;
        if (rf.header.msg_type != WireMessageType::kExternalMemoryFd) {
            for (int fd : fds) ::close(fd);
            return;
        }
        if (!DecodeExternalMemoryFdMsg(rf.payload, &received_meta) || fds.size() != 2u) {
            for (int fd : fds) ::close(fd);
            return;
        }
        char buf[64] = {};
        const ssize_t n = ::pread(fds[0], buf, sizeof(buf) - 1, 0);
        if (n > 0) {
            received_mem_text.assign(buf, static_cast<size_t>(n));
        }
        const ssize_t er = ::read(fds[1], &received_ev_val, sizeof(received_ev_val));
        for (int fd : fds) ::close(fd);
        srv_ok.store(n > 0 && er == static_cast<ssize_t>(sizeof(received_ev_val)));
    });

    auto cli = ConnectUnixDomainSocket(sock_path);
    ASSERT_NE(cli, nullptr);

    // Create POSIX memfd + eventfd via pipe/shm fallback (using shm_open + pipe so no extra headers needed).
    const std::string tmp_shm = "/gs_sim_scm_mem_" + std::to_string(::getpid());
    ::shm_unlink(tmp_shm.c_str());
    int mem_fd = ::shm_open(tmp_shm.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    ASSERT_GE(mem_fd, 0);
    ::shm_unlink(tmp_shm.c_str());
    const char kPayload[] = "GS_SIM_SCM_RIGHTS_OPAQUE_FD_OK";
    ASSERT_EQ(::ftruncate(mem_fd, 4096), 0);
    ASSERT_EQ(::pwrite(mem_fd, kPayload, sizeof(kPayload) - 1, 0),
              static_cast<ssize_t>(sizeof(kPayload) - 1));

    int pipe_fds[2] = {-1, -1};
    ASSERT_EQ(::pipe(pipe_fds), 0);
    const uint64_t sem_token = 0xCAFEBABE12345678ULL;
    ASSERT_EQ(::write(pipe_fds[1], &sem_token, sizeof(sem_token)),
              static_cast<ssize_t>(sizeof(sem_token)));

    WireExternalMemoryFdMsg meta{};
    meta.sensor_id = "front";
    meta.stream_id = 7;
    meta.sample_id = 42;
    meta.size_bytes = 4096;
    meta.width = 64;
    meta.height = 64;
    meta.stride_bytes = 256;
    meta.pixel_format = PixelFormat::kRGBA32;
    meta.dedicated_allocation = true;
    meta.is_optimal_image = true;
    meta.has_semaphore_fd = true;
    meta.semaphore_is_timeline = true;
    meta.semaphore_value = 99;

    WireFrame wf{};
    wf.header.msg_type = WireMessageType::kExternalMemoryFd;
    wf.header.request_id = 1;
    wf.header.run_id = 1;
    wf.payload = EncodeExternalMemoryFdMsg(meta);

    ASSERT_EQ(cli->SendFrameWithFds(wf, {mem_fd, pipe_fds[0]}), SimErrorCode::kOk);
    ::close(mem_fd);
    ::close(pipe_fds[0]);
    ::close(pipe_fds[1]);

    srv_thread.join();
    EXPECT_TRUE(srv_ok.load());
    EXPECT_EQ(received_mem_text.substr(0, sizeof(kPayload) - 1), std::string(kPayload));
    EXPECT_EQ(received_ev_val, sem_token);
    EXPECT_EQ(received_meta.sensor_id, "front");
    EXPECT_TRUE(received_meta.dedicated_allocation);
    EXPECT_TRUE(received_meta.is_optimal_image);
    EXPECT_TRUE(received_meta.semaphore_is_timeline);
    EXPECT_EQ(received_meta.semaphore_value, 99u);
}

TEST(HilPipelineTest, PersistentEdfSenderAndSlabPoolAssemblerAndInvalidSample) {
    // 1. Persistent HilEdfSender preserves link_free_ns_ across steps & tracks high watermark.
    HilEdfSender sender(/*max_queue_size=*/8, /*high_watermark=*/2);
    for (uint32_t i = 0; i < 3; ++i) {
        HilSendTask t{};
        t.frame_group_id = 1;
        t.stream_id = 100 + i;
        t.camera_id = "cam" + std::to_string(i);
        t.sample_id = i + 1;
        t.stream_seq = i + 1;
        t.deadline_ns = 1000000000LL;
        t.priority = i;
        t.ready_wall_ns = 1000LL;
        t.effective_bit_rate_bps = 1000000000ULL;  // 1 Gbps
        t.payload.assign(10000, static_cast<uint8_t>(i + 1));
        ASSERT_EQ(sender.Enqueue(std::move(t), 1000LL), SimErrorCode::kOk);
    }
    EXPECT_TRUE(sender.HighWatermarkReached());
    EXPECT_GE(sender.HighWatermarkHitCount(), 1u);

    HilSendRecord r1{}, r2{}, r3{};
    ASSERT_TRUE(sender.DispatchNext(1000LL, &r1));
    const int64_t free_after_1 = sender.LinkFreeNs();
    EXPECT_GT(free_after_1, 1000LL);
    ASSERT_TRUE(sender.DispatchNext(1000LL, &r2));
    EXPECT_GT(sender.LinkFreeNs(), free_after_1);
    EXPECT_GE(r2.send_start_ns, free_after_1);
    ASSERT_TRUE(sender.DispatchNext(1000LL, &r3));
    EXPECT_GT(sender.LinkFreeNs(), r2.send_finish_ns);

    // 2. Slab-pooled HilFrameAssembler reuses pre-allocated buffers across groups & handles invalid sample.
    HilStreamCatalog cat;
    cat.run_batch = 1;
    cat.sync_group_id = 1;
    cat.strict_mode = false;
    HilStreamSpec sp{};
    sp.camera_id = "front";
    sp.stream_id = 101;
    sp.bit_index = 0;
    sp.rate_num = 30;
    sp.rate_den = 1;
    sp.width = 64;
    sp.height = 64;
    sp.pixel_format = PixelFormat::kRGB24;
    sp.stride_bytes = 64 * 3;
    sp.frame_bytes = 64 * 64 * 3;
    ASSERT_EQ(cat.AddStream(sp), SimErrorCode::kOk);
    ASSERT_EQ(cat.Freeze(), SimErrorCode::kOk);

    HilFrameAssembler assembler(cat, 8);
    PtpClockStatus ptp{};
    ptp.locked = true;
    ptp.mapping_version = 1;
    assembler.SetPtpStatus(ptp);

    std::vector<uint8_t> frame_bytes(sp.frame_bytes, 0x5Au);
    const uint32_t crc = HilEdfSender::ComputeChecksum(frame_bytes);

    auto run_group = [&](uint64_t gid, bool recycle) {
        FrameGroupManifest man{};
        man.key = {1, 1, gid, RationalTime(static_cast<int64_t>(gid), 30)};
        man.release_wall_ns = static_cast<int64_t>(gid) * 10000000LL;
        man.due_stream_bitmap = 1ULL;
        ASSERT_EQ(assembler.RegisterExpectedGroup(man), SimErrorCode::kOk);
        assembler.MarkGroupReleased(gid, man.release_wall_ns);

        HilFrameFragment meta{};
        meta.key = man.key;
        meta.camera_id = sp.camera_id;
        meta.stream_id = sp.stream_id;
        meta.sample_id = gid;
        meta.stream_seq = gid;
        meta.pacing_version = 1;
        meta.config_version = 1;
        meta.calibration_version = 1;
        meta.pixel_format = sp.pixel_format;
        meta.width = sp.width;
        meta.height = sp.height;
        meta.stride_bytes = sp.stride_bytes;
        meta.total_bytes = sp.frame_bytes;
        meta.fragment_offset = 0;
        meta.fragment_length = sp.frame_bytes;
        meta.stream_checksum = crc;
        meta.sample_valid = true;

        ASSERT_EQ(assembler.IngestFragmentView(meta, frame_bytes.data(), frame_bytes.size(),
                                               man.release_wall_ns + 1000000LL),
                  SimErrorCode::kOk);
        auto groups = assembler.TakeDeliveredGroups();
        ASSERT_EQ(groups.size(), 1u);
        EXPECT_EQ(groups[0].streams.at(sp.stream_id).data, frame_bytes);
        if (recycle) {
            assembler.RecycleFrameGroup(std::move(groups[0]));
        }
        auto acks = assembler.TakeDeliveryAcks();
        ASSERT_EQ(acks.size(), 1u);
        EXPECT_EQ(acks[0].status, SimErrorCode::kOk);
    };

    run_group(1, /*recycle=*/true);
    EXPECT_GE(assembler.BufferPoolAvailable(), 1u);
    run_group(2, /*recycle=*/true);
    EXPECT_GE(assembler.BufferPoolHits(), 1u);

    // 3. Explicit sample_valid = false fragment (no fake 4096B pattern!) fails group cleanly.
    FrameGroupManifest man3{};
    man3.key = {1, 1, 3, RationalTime(3, 30)};
    man3.release_wall_ns = 30000000LL;
    man3.due_stream_bitmap = 1ULL;
    ASSERT_EQ(assembler.RegisterExpectedGroup(man3), SimErrorCode::kOk);
    assembler.MarkGroupReleased(3, man3.release_wall_ns);
    HilFrameFragment inv = HilEdfSender::MakeInvalidFragment(man3, sp, 3, 3, 3);
    EXPECT_FALSE(inv.sample_valid);
    EXPECT_TRUE(inv.data.empty());
    EXPECT_EQ(assembler.IngestFragment(inv, man3.release_wall_ns + 1000000LL),
              SimErrorCode::kInvalidState);
    EXPECT_TRUE(assembler.TakeDeliveredGroups().empty());
    auto inv_acks = assembler.TakeDeliveryAcks();
    ASSERT_EQ(inv_acks.size(), 1u);
    EXPECT_NE(inv_acks[0].status, SimErrorCode::kOk);
}
