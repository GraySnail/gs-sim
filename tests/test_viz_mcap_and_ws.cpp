#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "interfaces/viz/foxglove_ws_server.hpp"
#include "interfaces/viz/mcap_writer.hpp"
#include "interfaces/viz/web_console_server.hpp"

namespace {

int ConnectLocalTcp(uint16_t port) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    timeval tv{};
    tv.tv_sec = 3;
    tv.tv_usec = 0;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

bool SendAll(int fd, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool RecvExact(int fd, uint8_t* out, size_t len) {
    size_t got = 0;
    while (got < len) {
        ssize_t n = ::recv(fd, out + got, len - got, 0);
        if (n <= 0) return false;
        got += static_cast<size_t>(n);
    }
    return true;
}

// Send a masked RFC 6455 client -> server WebSocket frame.
bool SendMaskedWsClientFrame(int fd, uint8_t opcode, const std::string& payload) {
    std::vector<uint8_t> frame;
    frame.push_back(static_cast<uint8_t>(0x80u | (opcode & 0x0Fu)));
    const size_t len = payload.size();
    if (len <= 125u) {
        frame.push_back(static_cast<uint8_t>(0x80u | len));
    } else if (len <= 65535u) {
        frame.push_back(static_cast<uint8_t>(0x80u | 126u));
        frame.push_back(static_cast<uint8_t>((len >> 8) & 0xFFu));
        frame.push_back(static_cast<uint8_t>(len & 0xFFu));
    } else {
        return false;
    }
    const uint8_t mask[4] = {0x37, 0xFA, 0x21, 0x3D};
    frame.insert(frame.end(), mask, mask + 4);
    for (size_t i = 0; i < len; ++i) {
        frame.push_back(static_cast<uint8_t>(static_cast<uint8_t>(payload[i]) ^ mask[i & 3u]));
    }
    return SendAll(fd, frame.data(), frame.size());
}

// Read an unmasked RFC 6455 server -> client WebSocket frame (using a pre-read buffer if any).
bool RecvWsServerFrame(int fd,
                       std::vector<uint8_t>& extra_buf,
                       uint8_t* opcode_out,
                       std::vector<uint8_t>* payload_out) {
    auto read_bytes = [&](uint8_t* dst, size_t n) -> bool {
        size_t copied = 0;
        if (!extra_buf.empty()) {
            copied = std::min(n, extra_buf.size());
            std::memcpy(dst, extra_buf.data(), copied);
            extra_buf.erase(extra_buf.begin(), extra_buf.begin() + static_cast<std::ptrdiff_t>(copied));
        }
        if (copied < n) {
            return RecvExact(fd, dst + copied, n - copied);
        }
        return true;
    };

    uint8_t hdr[2];
    if (!read_bytes(hdr, 2)) return false;
    *opcode_out = hdr[0] & 0x0Fu;
    uint64_t len = hdr[1] & 0x7Fu;
    if (len == 126u) {
        uint8_t ext[2];
        if (!read_bytes(ext, 2)) return false;
        len = (static_cast<uint64_t>(ext[0]) << 8) | ext[1];
    } else if (len == 127u) {
        uint8_t ext[8];
        if (!read_bytes(ext, 8)) return false;
        len = 0;
        for (int i = 0; i < 8; ++i) {
            len = (len << 8) | ext[i];
        }
    }
    payload_out->resize(static_cast<size_t>(len));
    if (len > 0) {
        if (!read_bytes(payload_out->data(), static_cast<size_t>(len))) return false;
    }
    return true;
}

std::string DoHttpRequest(uint16_t port, const std::string& raw_request) {
    int fd = ConnectLocalTcp(port);
    if (fd < 0) return {};
    if (!SendAll(fd, raw_request.data(), raw_request.size())) {
        ::close(fd);
        return {};
    }
    std::string resp;
    char buf[4096];
    while (true) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    return resp;
}

}  // namespace

// ============================================================================
// 1. MCAP v1.0 Binary Writer & Verifier Tests
// ============================================================================

TEST(McapWriterTest, WriteAllStandardSchemasAndVerifyCrcAndCounts) {
    const std::string path =
        "/tmp/gs_sim_test_mcap_" + std::to_string(::getpid()) + ".mcap";
    std::remove(path.c_str());

    gs::viz::McapWriter writer;
    ASSERT_TRUE(writer.Open(path, "", "gs-sim-mcap-1.0"));
    const auto ch = writer.RegisterStandardFoxgloveChannels();
    ASSERT_NE(ch.raw_image, 0u);
    ASSERT_NE(ch.point_cloud, 0u);
    ASSERT_NE(ch.scene_update, 0u);
    ASSERT_NE(ch.frame_transforms, 0u);
    ASSERT_NE(ch.telemetry, 0u);

    constexpr int kFrames = 3;
    for (int f = 0; f < kFrames; ++f) {
        const uint64_t ts_ns = 1000000000ULL + static_cast<uint64_t>(f) * 50000000ULL;
        const uint32_t seq = static_cast<uint32_t>(f + 1);

        gs::viz::RawImageFrame img{};
        img.timestamp_ns = ts_ns;
        img.frame_id = "camera_front";
        img.width = 8;
        img.height = 4;
        img.encoding = "rgb8";
        img.data.assign(8u * 4u * 3u, static_cast<uint8_t>(40 + f * 30));
        ASSERT_TRUE(writer.WriteRawImage(ch.raw_image, seq, img));

        gs::viz::PointCloudFrame pc{};
        pc.timestamp_ns = ts_ns + 1000ULL;
        pc.frame_id = "lidar_top";
        pc.points = {
            {1.0f + f, 0.5f, 0.2f, 0.8f},
            {5.0f + f, -1.2f, 0.4f, 0.95f},
            {12.3f, 2.1f, -0.5f, 0.4f},
        };
        ASSERT_TRUE(writer.WritePointCloud(ch.point_cloud, seq, pc));

        gs::viz::SceneUpdateFrame scene{};
        scene.timestamp_ns = ts_ns + 2000ULL;
        scene.frame_id = "world";
        scene.boxes.push_back({"ego", "EGO", 10.0 * f, 0.0, 0.75, 0, 0, 0, 1,
                               4.6, 1.9, 1.5, {0.1, 0.8, 1.0, 0.9}});
        scene.trajectories.push_back({"ego_traj", 0.2, {0.1, 1.0, 0.5, 0.9},
                                      {{0.0, 0.0, 0.1}, {10.0 * f, 0.0, 0.1}}});
        ASSERT_TRUE(writer.WriteSceneUpdate(ch.scene_update, seq, scene));

        gs::viz::FrameTransformsFrame tf{};
        tf.timestamp_ns = ts_ns + 3000ULL;
        tf.transforms.push_back({ts_ns + 3000ULL, "world", "ego", 10.0 * f, 0.0, 0.0, 0, 0, 0, 1});
        tf.transforms.push_back({ts_ns + 3000ULL, "ego", "lidar_top", 0.4, 0.0, 1.85, 0, 0, 0, 1});
        ASSERT_TRUE(writer.WriteFrameTransforms(ch.frame_transforms, seq, tf));

        gs::viz::TelemetryFrame telem{};
        telem.timestamp_ns = ts_ns + 4000ULL;
        telem.step_index = seq;
        telem.sim_time_s = static_cast<double>(ts_ns) * 1e-9;
        telem.speed_mps = 12.5 + f;
        telem.wheel_fl_radps = 36.7;
        telem.wheel_fr_radps = 36.7;
        telem.wheel_rl_radps = 36.7;
        telem.wheel_rr_radps = 36.7;
        telem.abs_active = (f == 2);
        telem.render_gpu_ms = 5.4;
        telem.sensor_cpu_ms = 1.2;
        ASSERT_TRUE(writer.WriteTelemetry(ch.telemetry, seq, telem));
    }

    ASSERT_TRUE(writer.Close());
    EXPECT_FALSE(writer.IsOpen());
    EXPECT_EQ(writer.MessageCount(), static_cast<uint64_t>(kFrames * 5));

    // Verify full MCAP binary structure, magic, Footer offsets, CRC32, and Statistics
    gs::viz::McapVerifySummary summary{};
    ASSERT_TRUE(gs::viz::McapReaderVerify(path, summary)) << "Verify error: " << summary.error;
    EXPECT_TRUE(summary.valid);
    EXPECT_TRUE(summary.leading_magic_ok);
    EXPECT_TRUE(summary.trailing_magic_ok);
    EXPECT_TRUE(summary.header_ok);
    EXPECT_TRUE(summary.data_end_ok);
    EXPECT_TRUE(summary.data_crc_valid);
    EXPECT_TRUE(summary.footer_ok);
    EXPECT_TRUE(summary.summary_crc_valid);
    EXPECT_TRUE(summary.statistics_present);
    EXPECT_TRUE(summary.statistics_match);

    EXPECT_EQ(summary.library, "gs-sim-mcap-1.0");
    EXPECT_EQ(summary.schema_count, 5u);
    EXPECT_EQ(summary.channel_count, 5u);
    EXPECT_EQ(summary.message_count, static_cast<uint64_t>(kFrames * 5));
    EXPECT_EQ(summary.message_start_time_ns, 1000000000ULL);
    EXPECT_EQ(summary.message_end_time_ns, 1100004000ULL);
    EXPECT_EQ(summary.channel_message_counts[ch.raw_image], static_cast<uint64_t>(kFrames));
    EXPECT_EQ(summary.channel_message_counts[ch.point_cloud], static_cast<uint64_t>(kFrames));
    EXPECT_EQ(summary.channel_message_counts[ch.scene_update], static_cast<uint64_t>(kFrames));
    EXPECT_EQ(summary.channel_message_counts[ch.frame_transforms], static_cast<uint64_t>(kFrames));
    EXPECT_EQ(summary.channel_message_counts[ch.telemetry], static_cast<uint64_t>(kFrames));
    EXPECT_EQ(summary.channel_topics[ch.raw_image], "/camera/front/image_raw");
    EXPECT_EQ(summary.channel_topics[ch.point_cloud], "/lidar/points");

    // Flip 1 byte in the Data section and confirm CRC32 mismatch is caught
    {
        std::fstream corrupt(path, std::ios::in | std::ios::out | std::ios::binary);
        ASSERT_TRUE(corrupt.is_open());
        corrupt.seekg(64);
        char b = 0;
        corrupt.read(&b, 1);
        b ^= 0x5A;
        corrupt.seekp(64);
        corrupt.write(&b, 1);
    }
    gs::viz::McapVerifySummary bad_summary{};
    EXPECT_FALSE(gs::viz::McapReaderVerify(path, bad_summary));
    EXPECT_FALSE(bad_summary.valid);
    EXPECT_FALSE(bad_summary.data_crc_valid);

    std::remove(path.c_str());
}

// ============================================================================
// 2. Foxglove WebSocket Server (`foxglove.websocket.v1`) Tests
// ============================================================================

TEST(FoxgloveWsServerTest, Rfc6455AcceptKeyVector) {
    // Official RFC 6455 Section 1.3 test vector
    EXPECT_EQ(gs::viz::ComputeWebSocketAcceptKey("dGhlIHNhbXBsZSBub25jZQ=="),
              "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");
}

TEST(FoxgloveWsServerTest, HandshakeAdvertiseSubscribeAndBinaryMessageBroadcast) {
    gs::viz::FoxgloveWsServer server("gs-sim");
    const auto ch = server.RegisterStandardFoxgloveChannels();
    ASSERT_NE(ch.telemetry, 0u);

    ASSERT_TRUE(server.Start(/*port=*/0, "127.0.0.1"));
    const uint16_t port = server.BoundPort();
    ASSERT_GT(port, 0u);

    int cfd = ConnectLocalTcp(port);
    ASSERT_GE(cfd, 0);

    // Send RFC 6455 HTTP Upgrade request negotiating foxglove.websocket.v1
    const std::string ws_key = "dGhlIHNhbXBsZSBub25jZQ==";
    const std::string req =
        "GET / HTTP/1.1\r\n"
        "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Key: " + ws_key + "\r\n"
        "Sec-WebSocket-Version: 13\r\n"
        "Sec-WebSocket-Protocol: foxglove.websocket.v1\r\n"
        "\r\n";
    ASSERT_TRUE(SendAll(cfd, req.data(), req.size()));

    // Read HTTP 101 response header (may also carry first WS frame bytes right behind it)
    std::string hdr_buf;
    std::vector<uint8_t> extra_ws_bytes;
    char tmp[2048];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(cfd, tmp, sizeof(tmp), 0);
        ASSERT_GT(n, 0);
        hdr_buf.append(tmp, static_cast<size_t>(n));
        hdr_end = hdr_buf.find("\r\n\r\n");
    }
    const std::string http_resp = hdr_buf.substr(0, hdr_end);
    if (hdr_end + 4u < hdr_buf.size()) {
        extra_ws_bytes.assign(hdr_buf.begin() + static_cast<std::ptrdiff_t>(hdr_end + 4u),
                              hdr_buf.end());
    }

    EXPECT_NE(http_resp.find("HTTP/1.1 101 Switching Protocols"), std::string::npos);
    EXPECT_NE(http_resp.find("Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo="),
              std::string::npos);
    EXPECT_NE(http_resp.find("Sec-WebSocket-Protocol: foxglove.websocket.v1"),
              std::string::npos);

    // Expect serverInfo text frame
    uint8_t op = 0;
    std::vector<uint8_t> payload;
    ASSERT_TRUE(RecvWsServerFrame(cfd, extra_ws_bytes, &op, &payload));
    EXPECT_EQ(op, 0x01u);
    const auto info = nlohmann::json::parse(payload.begin(), payload.end());
    EXPECT_EQ(info["op"], "serverInfo");
    EXPECT_EQ(info["name"], "gs-sim");
    ASSERT_TRUE(info["capabilities"].is_array());
    EXPECT_EQ(info["capabilities"][0], "time");
    ASSERT_TRUE(info["supportedEncodings"].is_array());
    EXPECT_EQ(info["supportedEncodings"][0], "json");

    // Expect advertise text frame with all 5 standard channels
    ASSERT_TRUE(RecvWsServerFrame(cfd, extra_ws_bytes, &op, &payload));
    EXPECT_EQ(op, 0x01u);
    const auto adv = nlohmann::json::parse(payload.begin(), payload.end());
    EXPECT_EQ(adv["op"], "advertise");
    ASSERT_TRUE(adv["channels"].is_array());
    EXPECT_EQ(adv["channels"].size(), 5u);

    // Test Ping -> Pong (opcode 0x09 -> 0x0A)
    ASSERT_TRUE(SendMaskedWsClientFrame(cfd, 0x09u, "ping-gs"));
    ASSERT_TRUE(RecvWsServerFrame(cfd, extra_ws_bytes, &op, &payload));
    EXPECT_EQ(op, 0x0Au);
    EXPECT_EQ(std::string(payload.begin(), payload.end()), "ping-gs");

    // Subscribe to telemetry channel with subscription_id = 42
    const uint32_t kSubId = 42u;
    const nlohmann::json sub_msg = {
        {"op", "subscribe"},
        {"subscriptions", {{{"id", kSubId}, {"channelId", ch.telemetry}}}},
    };
    ASSERT_TRUE(SendMaskedWsClientFrame(cfd, 0x01u, sub_msg.dump()));

    // Wait for server thread to register the subscription
    for (int i = 0; i < 50 && server.SubscriptionCount() == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ASSERT_EQ(server.ClientCount(), 1u);
    ASSERT_EQ(server.SubscriptionCount(), 1u);

    // Broadcast a Telemetry JSON message and verify exact binary frame layout
    const uint64_t kTsNs = 1234567890123ULL;
    const std::string kJsonPayload = R"({"step_index":9,"ego":{"speed_mps":15.25}})";
    EXPECT_EQ(server.BroadcastJson(ch.telemetry, kTsNs, kJsonPayload), 1u);

    ASSERT_TRUE(RecvWsServerFrame(cfd, extra_ws_bytes, &op, &payload));
    EXPECT_EQ(op, 0x02u);  // WebSocket binary frame
    ASSERT_EQ(payload.size(), 1u + 4u + 8u + kJsonPayload.size());

    // Byte 0: Foxglove Message Data opcode 0x01
    EXPECT_EQ(payload[0], 0x01u);
    // Bytes 1..4: uint32_t subscription_id LE
    uint32_t got_sub_id = 0;
    std::memcpy(&got_sub_id, payload.data() + 1, sizeof(got_sub_id));
    EXPECT_EQ(got_sub_id, kSubId);
    // Bytes 5..12: uint64_t timestamp_ns LE
    uint64_t got_ts_ns = 0;
    std::memcpy(&got_ts_ns, payload.data() + 5, sizeof(got_ts_ns));
    EXPECT_EQ(got_ts_ns, kTsNs);
    // Bytes 13..end: exact JSON payload
    const std::string got_json(reinterpret_cast<const char*>(payload.data() + 13),
                               payload.size() - 13);
    EXPECT_EQ(got_json, kJsonPayload);

    // Unsubscribe and verify SubscriptionCount drops back to 0
    const nlohmann::json unsub_msg = {
        {"op", "unsubscribe"},
        {"subscriptionIds", {kSubId}},
    };
    ASSERT_TRUE(SendMaskedWsClientFrame(cfd, 0x01u, unsub_msg.dump()));
    for (int i = 0; i < 50 && server.SubscriptionCount() > 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    EXPECT_EQ(server.SubscriptionCount(), 0u);

    ::close(cfd);
    server.Stop();
}

// ============================================================================
// 3. Built-in Web Control Console HTTP Server Tests
// ============================================================================

TEST(WebConsoleServerTest, ServesHtmlStatusControlCallbackAndMcapDownload) {
    // Create a tiny valid MCAP file to test GET /api/mcap
    const std::string mcap_path =
        "/tmp/gs_sim_test_console_" + std::to_string(::getpid()) + ".mcap";
    {
        gs::viz::McapWriter w;
        ASSERT_TRUE(w.Open(mcap_path));
        auto ch = w.RegisterStandardFoxgloveChannels();
        gs::viz::TelemetryFrame tf{};
        tf.timestamp_ns = 500000000ULL;
        tf.step_index = 1;
        tf.speed_mps = 8.5;
        ASSERT_TRUE(w.WriteTelemetry(ch.telemetry, 1, tf));
        ASSERT_TRUE(w.Close());
    }

    gs::viz::WebConsoleServer console;
    gs::viz::ConsoleStatusSnapshot snap{};
    snap.state = "Paused";
    snap.mode = "demo";
    snap.weather_preset = "day";
    snap.step_index = 7;
    snap.sim_time_s = 0.35;
    snap.fps = 20.0;
    snap.speed_mps = 12.5;
    snap.ws_port = 8765;
    snap.mcap_path = mcap_path;
    console.UpdateStatus(snap);

    std::vector<std::string> received_actions;
    std::string last_preset;
    console.SetControlCallback([&](const gs::viz::ConsoleControlRequest& req)
                                   -> gs::viz::ConsoleControlResponse {
        received_actions.push_back(req.action);
        if (!req.preset.empty()) last_preset = req.preset;
        return {true, "handled " + req.action, {{"handled_by", "unit_test"}}};
    });

    ASSERT_TRUE(console.Start(/*port=*/0, "127.0.0.1"));
    const uint16_t port = console.BoundPort();
    ASSERT_GT(port, 0u);

    // 1. GET / -> HTML control console
    {
        const std::string resp = DoHttpRequest(
            port, "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        EXPECT_NE(resp.find("HTTP/1.1 200 OK"), std::string::npos);
        EXPECT_NE(resp.find("text/html"), std::string::npos);
        EXPECT_NE(resp.find("GS-Sim Control Console"), std::string::npos);
        EXPECT_NE(resp.find("Lichtblick"), std::string::npos);
        EXPECT_NE(resp.find("/api/control"), std::string::npos);
    }

    // 2. GET /api/status -> JSON telemetry snapshot
    {
        const std::string resp = DoHttpRequest(
            port, "GET /api/status HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        EXPECT_NE(resp.find("HTTP/1.1 200 OK"), std::string::npos);
        const size_t body_pos = resp.find("\r\n\r\n");
        ASSERT_NE(body_pos, std::string::npos);
        const auto j = nlohmann::json::parse(resp.substr(body_pos + 4));
        EXPECT_EQ(j["state"], "Paused");
        EXPECT_EQ(j["step_index"], 7u);
        EXPECT_DOUBLE_EQ(j["ego"]["speed_mps"].get<double>(), 12.5);
        EXPECT_EQ(j["viz"]["ws_port"], 8765u);
    }

    // 3. POST /api/control {"action":"step"}
    {
        const std::string body = R"({"action":"step"})";
        const std::string req =
            "POST /api/control HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: " + std::to_string(body.size()) + "\r\n"
            "Connection: close\r\n\r\n" + body;
        const std::string resp = DoHttpRequest(port, req);
        EXPECT_NE(resp.find("HTTP/1.1 200 OK"), std::string::npos);
        const size_t body_pos = resp.find("\r\n\r\n");
        ASSERT_NE(body_pos, std::string::npos);
        const auto j = nlohmann::json::parse(resp.substr(body_pos + 4));
        EXPECT_TRUE(j["ok"].get<bool>());
        EXPECT_EQ(j["action"], "step");
        EXPECT_EQ(j["handled_by"], "unit_test");
    }

    // 4. POST /api/control {"action":"set_preset","preset":"wet"}
    {
        const std::string body = R"({"action":"set_preset","preset":"wet"})";
        const std::string req =
            "POST /api/control HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: " + std::to_string(body.size()) + "\r\n"
            "Connection: close\r\n\r\n" + body;
        const std::string resp = DoHttpRequest(port, req);
        EXPECT_NE(resp.find("HTTP/1.1 200 OK"), std::string::npos);
        EXPECT_EQ(last_preset, "wet");
    }

    ASSERT_EQ(received_actions.size(), 2u);
    EXPECT_EQ(received_actions[0], "step");
    EXPECT_EQ(received_actions[1], "set_preset");

    // 5. GET /api/mcap -> returns binary MCAP with leading magic
    {
        const std::string resp = DoHttpRequest(
            port, "GET /api/mcap HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        EXPECT_NE(resp.find("HTTP/1.1 200 OK"), std::string::npos);
        EXPECT_NE(resp.find("application/vnd.mcap"), std::string::npos);
        const size_t body_pos = resp.find("\r\n\r\n");
        ASSERT_NE(body_pos, std::string::npos);
        const std::string mcap_bytes = resp.substr(body_pos + 4);
        ASSERT_GE(mcap_bytes.size(), 8u);
        EXPECT_EQ(mcap_bytes.substr(0, 8), std::string("\x89MCAP0\r\n", 8));
    }

    console.Stop();
    std::remove(mcap_path.c_str());
}
