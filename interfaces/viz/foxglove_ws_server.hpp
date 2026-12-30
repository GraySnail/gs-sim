#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "interfaces/viz/mcap_writer.hpp"

namespace gs {
namespace viz {

// ============================================================================
// Pure C++17 RFC 6455 WebSocket Helpers (SHA-1 + Base64 + Frame Codec)
// ============================================================================

// Computes Base64(SHA1(trim(client_key) + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11")).
std::string ComputeWebSocketAcceptKey(const std::string& client_key);

// Encodes an unmasked (server -> client) RFC 6455 WebSocket frame.
std::vector<uint8_t> EncodeWsServerFrame(uint8_t opcode, const void* payload, size_t len);

// ============================================================================
// Foxglove WebSocket Channel Definition (foxglove.websocket.v1)
// ============================================================================

struct FoxgloveChannel {
    uint32_t id = 0;
    std::string topic;
    std::string encoding = "json";
    std::string schema_name;
    std::string schema;
    std::string schema_encoding = "jsonschema";
};

struct FoxgloveStandardChannelIds {
    uint32_t raw_image = 0;
    uint32_t point_cloud = 0;
    uint32_t scene_update = 0;
    uint32_t frame_transforms = 0;
    uint32_t telemetry = 0;
};

// ============================================================================
// Non-blocking Multi-Client Foxglove WebSocket Server (`foxglove.websocket.v1`)
// Zero external dependencies (pure POSIX sockets + C++17 + nlohmann_json)
// ============================================================================

class FoxgloveWsServer {
public:
    static constexpr size_t kDefaultMaxClients = 32u;
    static constexpr size_t kDefaultMaxOutboundQueue = 64u;

    explicit FoxgloveWsServer(std::string server_name = "gs-sim");
    ~FoxgloveWsServer();

    FoxgloveWsServer(const FoxgloveWsServer&) = delete;
    FoxgloveWsServer& operator=(const FoxgloveWsServer&) = delete;

    // Optional bearer/query authentication token. When non-empty, WebSocket HTTP Upgrade
    // requests MUST supply either `Authorization: Bearer <token>`, `X-GS-Sim-Token: <token>`,
    // or `?token=<token>` query parameter (otherwise rejected with HTTP 401 Unauthorized).
    void SetAuthToken(const std::string& token);

    // Start listening on TCP port (pass port = 0 to bind an ephemeral port).
    bool Start(uint16_t port = 8765, const std::string& bind_address = "127.0.0.1");

    // Stop server thread and cleanly disconnect all clients.
    void Stop();

    bool IsRunning() const { return running_.load(); }
    uint16_t BoundPort() const { return bound_port_.load(); }
    std::string BoundAddress() const;

    // Register a channel (returns 1-based channel ID). If clients are already connected,
    // immediately advertises the new channel to them.
    uint32_t AddChannel(const std::string& topic,
                        const std::string& encoding,
                        const std::string& schema_name,
                        const std::string& schema,
                        const std::string& schema_encoding = "jsonschema");

    // Return existing channel ID for topic (0 if not registered).
    uint32_t FindChannelByTopic(const std::string& topic) const;

    // Pre-register the 5 standard Foxglove + GS-Sim JSON channels.
    FoxgloveStandardChannelIds RegisterStandardFoxgloveChannels();

    // Broadcast a binary Message Data frame (opcode 0x01 + sub_id LE + ts_ns LE + payload)
    // to every connected client subscribed to channel_id via non-blocking bounded queues.
    // Returns number of clients/subscriptions queued for delivery.
    size_t BroadcastMessage(uint32_t channel_id,
                            uint64_t timestamp_ns,
                            const void* payload,
                            size_t size);

    size_t BroadcastJson(uint32_t channel_id,
                         uint64_t timestamp_ns,
                         const std::string& json_payload) {
        return BroadcastMessage(channel_id, timestamp_ns, json_payload.data(), json_payload.size());
    }

    // Broadcast binary Time frame (opcode 0x02 + uint64 timestamp_ns LE) to all handshaked clients.
    void BroadcastTime(uint64_t timestamp_ns);

    size_t ClientCount() const;
    size_t SubscriptionCount() const;
    uint64_t TotalMessagesSent() const { return total_messages_sent_.load(); }
    uint64_t TotalMessagesDropped() const { return total_messages_dropped_.load(); }

private:
    struct OutboundFrame {
        std::vector<uint8_t> bytes;
        bool droppable = true;
    };

    struct ClientSession {
        int fd = -1;
        std::atomic<bool> handshake_done{false};
        std::atomic<bool> closed{false};
        std::atomic<bool> has_pending_tx{false};
        std::string http_buf;
        std::vector<uint8_t> rx_buf;
        uint8_t frag_opcode = 0;
        std::vector<uint8_t> frag_payload;

        // subscription_id -> channel_id (protected by state_mu_)
        std::map<uint32_t, uint32_t> subscriptions;

        // Outbound queue + fd close synchronization
        std::mutex send_mu;
        std::deque<OutboundFrame> outbound_queue;
        size_t outbound_offset = 0;
    };

    void ServerLoop();
    void WakeupLoop();
    void AcceptPendingClients();
    void HandleClientReadable(const std::shared_ptr<ClientSession>& client);
    void FlushClientOutbound(const std::shared_ptr<ClientSession>& client);
    void CloseClient(const std::shared_ptr<ClientSession>& client);
    bool ProcessHttpHandshake(const std::shared_ptr<ClientSession>& client);
    void ProcessWsFrames(const std::shared_ptr<ClientSession>& client);
    void HandleClientTextMessage(const std::shared_ptr<ClientSession>& client,
                                 const std::string& text);
    bool EnqueueFrame(const std::shared_ptr<ClientSession>& client,
                      std::vector<uint8_t> frame,
                      bool droppable,
                      bool wake_loop = true);
    void SendTextFrame(const std::shared_ptr<ClientSession>& client,
                       const std::string& text,
                       bool droppable = false,
                       bool wake_loop = true);
    void SendCloseFrameAndMarkClosed(const std::shared_ptr<ClientSession>& client,
                                     uint16_t status_code);
    void SendServerInfoAndAdvertise(const std::shared_ptr<ClientSession>& client);
    std::string BuildAdvertiseJsonLocked(const std::vector<FoxgloveChannel>& chans) const;

    std::string server_name_;
    std::string session_id_;
    int listen_fd_ = -1;
    std::mutex wakeup_mu_;
    int wakeup_pipe_[2] = {-1, -1};
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};
    std::atomic<uint16_t> bound_port_{0};
    std::atomic<uint64_t> total_messages_sent_{0};
    std::atomic<uint64_t> total_messages_dropped_{0};

    std::thread server_thread_;

    mutable std::mutex state_mu_;
    std::string bound_address_;
    std::string auth_token_;
    uint32_t next_channel_id_ = 1;
    std::vector<FoxgloveChannel> channels_;
    std::vector<std::shared_ptr<ClientSession>> clients_;
};

}  // namespace viz
}  // namespace gs
