#include "interfaces/viz/foxglove_ws_server.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <limits>
#include <sstream>

#include <nlohmann/json.hpp>

namespace gs {
namespace viz {

namespace {

constexpr uint8_t kWsOpContinuation = 0x00;
constexpr uint8_t kWsOpText = 0x01;
constexpr uint8_t kWsOpBinary = 0x02;
constexpr uint8_t kWsOpClose = 0x08;
constexpr uint8_t kWsOpPing = 0x09;
constexpr uint8_t kWsOpPong = 0x0A;

constexpr uint8_t kFoxgloveBinOpMessageData = 0x01;
constexpr uint8_t kFoxgloveBinOpTime = 0x02;

constexpr size_t kMaxHttpHeaderBytes = 64u * 1024u;
constexpr size_t kMaxClientFrameBytes = 16u * 1024u * 1024u;
constexpr size_t kMaxRxBufBytes = kMaxClientFrameBytes + 64u * 1024u;
constexpr size_t kMaxSubscriptionsPerClient = 1024u;

inline uint32_t Rotl32(uint32_t v, unsigned int bits) {
    return (v << bits) | (v >> (32u - bits));
}

// Pure C++17 FIPS 180-4 SHA-1 implementation (zero OpenSSL dependency).
std::array<uint8_t, 20> Sha1(const uint8_t* data, size_t len) {
    uint32_t h0 = 0x67452301u;
    uint32_t h1 = 0xEFCDAB89u;
    uint32_t h2 = 0x98BADCFEu;
    uint32_t h3 = 0x10325476u;
    uint32_t h4 = 0xC3D2E1F0u;

    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    const size_t padded_len = ((len + 9u + 63u) / 64u) * 64u;
    std::vector<uint8_t> msg(padded_len, 0u);
    if (len > 0 && data != nullptr) {
        std::memcpy(msg.data(), data, len);
    }
    msg[len] = 0x80u;
    for (int i = 0; i < 8; ++i) {
        msg[padded_len - 1u - static_cast<size_t>(i)] =
            static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu);
    }

    uint32_t w[80];
    for (size_t chunk = 0; chunk < padded_len; chunk += 64u) {
        const uint8_t* p = msg.data() + chunk;
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(p[i * 4]) << 24) |
                   (static_cast<uint32_t>(p[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(p[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(p[i * 4 + 3]);
        }
        for (int i = 16; i < 80; ++i) {
            w[i] = Rotl32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1u);
        }

        uint32_t a = h0;
        uint32_t b = h1;
        uint32_t c = h2;
        uint32_t d = h3;
        uint32_t e = h4;

        for (int i = 0; i < 80; ++i) {
            uint32_t f = 0;
            uint32_t k = 0;
            if (i < 20) {
                f = (b & c) | ((~b) & d);
                k = 0x5A827999u;
            } else if (i < 40) {
                f = b ^ c ^ d;
                k = 0x6ED9EBA1u;
            } else if (i < 60) {
                f = (b & c) | (b & d) | (c & d);
                k = 0x8F1BBCDCu;
            } else {
                f = b ^ c ^ d;
                k = 0xCA62C1D6u;
            }
            const uint32_t temp = Rotl32(a, 5u) + f + e + k + w[i];
            e = d;
            d = c;
            c = Rotl32(b, 30u);
            b = a;
            a = temp;
        }

        h0 += a;
        h1 += b;
        h2 += c;
        h3 += d;
        h4 += e;
    }

    std::array<uint8_t, 20> digest{};
    const uint32_t hs[5] = {h0, h1, h2, h3, h4};
    for (int i = 0; i < 5; ++i) {
        digest[i * 4] = static_cast<uint8_t>((hs[i] >> 24) & 0xFFu);
        digest[i * 4 + 1] = static_cast<uint8_t>((hs[i] >> 16) & 0xFFu);
        digest[i * 4 + 2] = static_cast<uint8_t>((hs[i] >> 8) & 0xFFu);
        digest[i * 4 + 3] = static_cast<uint8_t>(hs[i] & 0xFFu);
    }
    return digest;
}

std::string TrimAscii(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    return s.substr(start, end - start);
}

std::string ToLowerAscii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

bool HeaderContainsToken(const std::string& header_value, const std::string& expected_lower) {
    size_t pos = 0;
    while (pos <= header_value.size()) {
        size_t comma = header_value.find(',', pos);
        if (comma == std::string::npos) comma = header_value.size();
        const std::string tok = ToLowerAscii(TrimAscii(header_value.substr(pos, comma - pos)));
        if (tok == expected_lower) {
            return true;
        }
        if (comma == header_value.size()) break;
        pos = comma + 1;
    }
    return false;
}

bool IsValidWebSocketKey(const std::string& key) {
    if (key.empty() || key.size() > 128u) return false;
    for (unsigned char c : key) {
        if (c <= 0x20u || c >= 0x7Fu) return false;
    }
    return true;
}

bool SetNonBlocking(int fd) {
    int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags < 0) return false;
    return ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

inline void AppendU32LE(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

inline void AppendU64LE(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }
}

bool ConstantTimeEquals(const std::string& a, const std::string& b) {
    const size_t len_diff = a.size() ^ b.size();
    volatile unsigned char diff = (len_diff != 0u) ? 1u : 0u;
    const size_t max_len = std::max(a.size(), b.size());
    for (size_t i = 0; i < max_len; ++i) {
        const unsigned char ca = (i < a.size()) ? static_cast<unsigned char>(a[i]) : 0u;
        const unsigned char cb = (i < b.size()) ? static_cast<unsigned char>(b[i]) : 0u;
        diff = static_cast<unsigned char>(diff | static_cast<unsigned char>(ca ^ cb));
    }
    return diff == 0u;
}

int HexDigitValue(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

std::string PercentDecode(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2u < s.size()) {
            const int hi = HexDigitValue(s[i + 1u]);
            const int lo = HexDigitValue(s[i + 2u]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2u;
                continue;
            }
        }
        out.push_back(s[i]);
    }
    return out;
}

std::string ExtractQueryParam(const std::string& target, const std::string& key) {
    const size_t qpos = target.find('?');
    if (qpos == std::string::npos) return {};
    size_t pos = qpos + 1u;
    while (pos <= target.size()) {
        size_t amp = target.find('&', pos);
        if (amp == std::string::npos) amp = target.size();
        const std::string pair = target.substr(pos, amp - pos);
        const size_t eq = pair.find('=');
        if (eq != std::string::npos) {
            const std::string k = pair.substr(0, eq);
            if (k == key) {
                return PercentDecode(pair.substr(eq + 1u));
            }
        }
        if (amp == target.size()) break;
        pos = amp + 1u;
    }
    return {};
}

}  // namespace

// ============================================================================
// Public RFC 6455 Helpers
// ============================================================================

std::string ComputeWebSocketAcceptKey(const std::string& client_key) {
    static const std::string kGuid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    const std::string combined = TrimAscii(client_key) + kGuid;
    const auto digest =
        Sha1(reinterpret_cast<const uint8_t*>(combined.data()), combined.size());
    return Base64Encode(digest.data(), digest.size());
}

std::vector<uint8_t> EncodeWsServerFrame(uint8_t opcode, const void* payload, size_t len) {
    std::vector<uint8_t> frame;
    frame.reserve(10 + len);
    frame.push_back(static_cast<uint8_t>(0x80u | (opcode & 0x0Fu)));

    if (len <= 125u) {
        frame.push_back(static_cast<uint8_t>(len));
    } else if (len <= 65535u) {
        frame.push_back(126u);
        frame.push_back(static_cast<uint8_t>((len >> 8) & 0xFFu));
        frame.push_back(static_cast<uint8_t>(len & 0xFFu));
    } else {
        frame.push_back(127u);
        const uint64_t len64 = static_cast<uint64_t>(len);
        for (int i = 7; i >= 0; --i) {
            frame.push_back(static_cast<uint8_t>((len64 >> (i * 8)) & 0xFFu));
        }
    }

    if (len > 0 && payload != nullptr) {
        const auto* p = static_cast<const uint8_t*>(payload);
        frame.insert(frame.end(), p, p + len);
    }
    return frame;
}

// ============================================================================
// FoxgloveWsServer Implementation
// ============================================================================

FoxgloveWsServer::FoxgloveWsServer(std::string server_name)
    : server_name_(std::move(server_name)) {
    const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::system_clock::now().time_since_epoch())
                            .count();
    session_id_ = "gs-sim-" + std::to_string(now_ns);
}

FoxgloveWsServer::~FoxgloveWsServer() {
    Stop();
}

void FoxgloveWsServer::SetAuthToken(const std::string& token) {
    std::lock_guard<std::mutex> lk(state_mu_);
    auth_token_ = token;
}

bool FoxgloveWsServer::Start(uint16_t port, const std::string& bind_address) {
    if (running_.load()) {
        return false;
    }

    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        return false;
    }

    int reuse = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    SetNonBlocking(fd);

    const std::string effective_bind = bind_address.empty() ? "127.0.0.1" : bind_address;

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (effective_bind == "0.0.0.0") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (::inet_pton(AF_INET, effective_bind.c_str(), &addr.sin_addr) != 1) {
        ::close(fd);
        return false;
    }

    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return false;
    }

    if (::listen(fd, 32) != 0) {
        ::close(fd);
        return false;
    }

    sockaddr_in bound{};
    socklen_t blen = sizeof(bound);
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&bound), &blen) != 0) {
        ::close(fd);
        return false;
    }

    char ip_buf[INET_ADDRSTRLEN] = {};
    const char* ip_str = ::inet_ntop(AF_INET, &bound.sin_addr, ip_buf, sizeof(ip_buf));

    int pipe_fds[2] = {-1, -1};
    if (::pipe(pipe_fds) != 0) {
        ::close(fd);
        return false;
    }
    SetNonBlocking(pipe_fds[0]);
    SetNonBlocking(pipe_fds[1]);
    {
        std::lock_guard<std::mutex> wlk(wakeup_mu_);
        wakeup_pipe_[0] = pipe_fds[0];
        wakeup_pipe_[1] = pipe_fds[1];
    }

    {
        std::lock_guard<std::mutex> lk(state_mu_);
        bound_address_ = ip_str ? std::string(ip_str) : effective_bind;
    }

    listen_fd_ = fd;
    bound_port_.store(ntohs(bound.sin_port));
    stop_requested_.store(false);
    running_.store(true);

    server_thread_ = std::thread(&FoxgloveWsServer::ServerLoop, this);
    return true;
}

void FoxgloveWsServer::Stop() {
    if (!running_.load() && !server_thread_.joinable()) {
        return;
    }

    stop_requested_.store(true);
    WakeupLoop();
    if (server_thread_.joinable()) {
        server_thread_.join();
    }

    std::vector<std::shared_ptr<ClientSession>> to_close;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        to_close.swap(clients_);
        bound_address_.clear();
    }
    for (const auto& c : to_close) {
        CloseClient(c);
    }

    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    {
        std::lock_guard<std::mutex> wlk(wakeup_mu_);
        if (wakeup_pipe_[1] >= 0) {
            ::close(wakeup_pipe_[1]);
            wakeup_pipe_[1] = -1;
        }
    }
    if (wakeup_pipe_[0] >= 0) {
        ::close(wakeup_pipe_[0]);
        wakeup_pipe_[0] = -1;
    }
    bound_port_.store(0);
    running_.store(false);
}

std::string FoxgloveWsServer::BoundAddress() const {
    std::lock_guard<std::mutex> lk(state_mu_);
    return bound_address_;
}

uint32_t FoxgloveWsServer::AddChannel(const std::string& topic,
                                      const std::string& encoding,
                                      const std::string& schema_name,
                                      const std::string& schema,
                                      const std::string& schema_encoding) {
    FoxgloveChannel ch{};
    std::string adv_json;
    std::vector<std::shared_ptr<ClientSession>> active_clients;

    {
        std::lock_guard<std::mutex> lk(state_mu_);
        ch.id = next_channel_id_++;
        ch.topic = topic;
        ch.encoding = encoding;
        ch.schema_name = schema_name;
        ch.schema = schema;
        ch.schema_encoding = schema_encoding;
        channels_.push_back(ch);

        adv_json = BuildAdvertiseJsonLocked({ch});
        for (const auto& c : clients_) {
            if (c->handshake_done.load(std::memory_order_acquire) &&
                !c->closed.load(std::memory_order_acquire)) {
                active_clients.push_back(c);
            }
        }
    }

    for (const auto& c : active_clients) {
        SendTextFrame(c, adv_json, /*droppable=*/false, /*wake_loop=*/true);
    }
    return ch.id;
}

uint32_t FoxgloveWsServer::FindChannelByTopic(const std::string& topic) const {
    std::lock_guard<std::mutex> lk(state_mu_);
    for (const auto& ch : channels_) {
        if (ch.topic == topic) {
            return ch.id;
        }
    }
    return 0;
}

FoxgloveStandardChannelIds FoxgloveWsServer::RegisterStandardFoxgloveChannels() {
    FoxgloveStandardChannelIds ids{};
    ids.raw_image = AddChannel("/camera/front/image_raw", "json", "foxglove.RawImage",
                               FoxgloveRawImageSchemaJson(), "jsonschema");
    ids.point_cloud = AddChannel("/lidar/points", "json", "foxglove.PointCloud",
                                 FoxglovePointCloudSchemaJson(), "jsonschema");
    ids.scene_update = AddChannel("/scene/entities", "json", "foxglove.SceneUpdate",
                                  FoxgloveSceneUpdateSchemaJson(), "jsonschema");
    ids.frame_transforms = AddChannel("/tf", "json", "foxglove.FrameTransforms",
                                      FoxgloveFrameTransformsSchemaJson(), "jsonschema");
    ids.telemetry = AddChannel("/gs_sim/telemetry", "json", "gs_sim.Telemetry",
                               GsSimTelemetrySchemaJson(), "jsonschema");
    return ids;
}

size_t FoxgloveWsServer::BroadcastMessage(uint32_t channel_id,
                                          uint64_t timestamp_ns,
                                          const void* payload,
                                          size_t size) {
    struct Target {
        std::shared_ptr<ClientSession> client;
        std::vector<uint32_t> sub_ids;
    };
    std::vector<Target> targets;

    {
        std::lock_guard<std::mutex> lk(state_mu_);
        for (const auto& c : clients_) {
            if (!c->handshake_done.load(std::memory_order_acquire) ||
                c->closed.load(std::memory_order_acquire)) {
                continue;
            }
            std::vector<uint32_t> matched;
            for (const auto& kv : c->subscriptions) {
                if (kv.second == channel_id) {
                    matched.push_back(kv.first);
                }
            }
            if (!matched.empty()) {
                targets.push_back({c, std::move(matched)});
            }
        }
    }

    size_t queued_count = 0;
    std::vector<uint8_t> msg_body;
    msg_body.reserve(13u + size);

    for (const auto& t : targets) {
        for (uint32_t sub_id : t.sub_ids) {
            msg_body.clear();
            msg_body.push_back(kFoxgloveBinOpMessageData);
            AppendU32LE(msg_body, sub_id);
            AppendU64LE(msg_body, timestamp_ns);
            if (size > 0 && payload != nullptr) {
                const auto* p = static_cast<const uint8_t*>(payload);
                msg_body.insert(msg_body.end(), p, p + size);
            }
            std::vector<uint8_t> ws_frame =
                EncodeWsServerFrame(kWsOpBinary, msg_body.data(), msg_body.size());
            if (EnqueueFrame(t.client, std::move(ws_frame), /*droppable=*/true,
                             /*wake_loop=*/false)) {
                ++queued_count;
            }
        }
    }
    if (queued_count > 0) {
        total_messages_sent_.fetch_add(queued_count, std::memory_order_relaxed);
        WakeupLoop();
    }
    return queued_count;
}

void FoxgloveWsServer::BroadcastTime(uint64_t timestamp_ns) {
    std::vector<std::shared_ptr<ClientSession>> targets;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        for (const auto& c : clients_) {
            if (c->handshake_done.load(std::memory_order_acquire) &&
                !c->closed.load(std::memory_order_acquire)) {
                targets.push_back(c);
            }
        }
    }
    if (targets.empty()) return;

    std::vector<uint8_t> body;
    body.reserve(9u);
    body.push_back(kFoxgloveBinOpTime);
    AppendU64LE(body, timestamp_ns);
    const std::vector<uint8_t> ws_frame =
        EncodeWsServerFrame(kWsOpBinary, body.data(), body.size());

    bool any_queued = false;
    for (const auto& c : targets) {
        if (EnqueueFrame(c, ws_frame, /*droppable=*/true, /*wake_loop=*/false)) {
            any_queued = true;
        }
    }
    if (any_queued) {
        WakeupLoop();
    }
}

size_t FoxgloveWsServer::ClientCount() const {
    std::lock_guard<std::mutex> lk(state_mu_);
    size_t count = 0;
    for (const auto& c : clients_) {
        if (c->handshake_done.load(std::memory_order_acquire) &&
            !c->closed.load(std::memory_order_acquire)) {
            ++count;
        }
    }
    return count;
}

size_t FoxgloveWsServer::SubscriptionCount() const {
    std::lock_guard<std::mutex> lk(state_mu_);
    size_t count = 0;
    for (const auto& c : clients_) {
        if (c->handshake_done.load(std::memory_order_acquire) &&
            !c->closed.load(std::memory_order_acquire)) {
            count += c->subscriptions.size();
        }
    }
    return count;
}

void FoxgloveWsServer::WakeupLoop() {
    std::lock_guard<std::mutex> wlk(wakeup_mu_);
    if (wakeup_pipe_[1] >= 0) {
        uint8_t byte = 1;
        ssize_t ignored = ::write(wakeup_pipe_[1], &byte, 1);
        (void)ignored;
    }
}

void FoxgloveWsServer::CloseClient(const std::shared_ptr<ClientSession>& client) {
    if (!client) return;
    client->closed.store(true, std::memory_order_release);
    std::lock_guard<std::mutex> slk(client->send_mu);
    if (client->fd >= 0) {
        ::close(client->fd);
        client->fd = -1;
    }
    client->outbound_queue.clear();
    client->outbound_offset = 0;
    client->has_pending_tx.store(false, std::memory_order_release);
}

void FoxgloveWsServer::ServerLoop() {
    while (!stop_requested_.load()) {
        std::vector<pollfd> pfds;
        std::vector<std::shared_ptr<ClientSession>> polled_clients;

        pfds.push_back({listen_fd_, POLLIN, 0});
        pfds.push_back({wakeup_pipe_[0], POLLIN, 0});

        {
            std::lock_guard<std::mutex> lk(state_mu_);
            for (const auto& c : clients_) {
                if (!c->closed.load(std::memory_order_acquire) && c->fd >= 0) {
                    short events = POLLIN;
                    if (c->has_pending_tx.load(std::memory_order_acquire)) {
                        events |= POLLOUT;
                    }
                    pfds.push_back({c->fd, events, 0});
                    polled_clients.push_back(c);
                }
            }
        }

        const int ready = ::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), 50);
        if (ready < 0) {
            if (errno == EINTR) continue;
            break;
        }

        if (ready > 0) {
            if (pfds[1].revents & POLLIN) {
                uint8_t drain[64];
                while (::read(wakeup_pipe_[0], drain, sizeof(drain)) > 0) {
                }
            }

            if (pfds[0].revents & POLLIN) {
                AcceptPendingClients();
            }

            for (size_t i = 0; i < polled_clients.size(); ++i) {
                const auto& c = polled_clients[i];
                const short rev = pfds[i + 2].revents;
                if (rev & (POLLERR | POLLNVAL)) {
                    c->closed.store(true, std::memory_order_release);
                    continue;
                }
                if (rev & (POLLIN | POLLHUP)) {
                    HandleClientReadable(c);
                }
                if (!c->closed.load(std::memory_order_acquire) &&
                    ((rev & POLLOUT) || c->has_pending_tx.load(std::memory_order_acquire))) {
                    FlushClientOutbound(c);
                }
            }
        }

        // Prune closed clients: detach from clients_ under state_mu_, then close fd under send_mu.
        std::vector<std::shared_ptr<ClientSession>> to_close;
        {
            std::lock_guard<std::mutex> lk(state_mu_);
            clients_.erase(
                std::remove_if(clients_.begin(), clients_.end(),
                               [&](const std::shared_ptr<ClientSession>& c) {
                                   if (c->closed.load(std::memory_order_acquire)) {
                                       to_close.push_back(c);
                                       return true;
                                   }
                                   return false;
                               }),
                clients_.end());
        }
        for (const auto& c : to_close) {
            CloseClient(c);
        }
    }
}

void FoxgloveWsServer::AcceptPendingClients() {
    while (true) {
        sockaddr_in peer{};
        socklen_t plen = sizeof(peer);
        int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&peer), &plen);
        if (cfd < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
                break;
            }
            break;
        }
        SetNonBlocking(cfd);
        int nodelay = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        bool accepted = false;
        {
            std::lock_guard<std::mutex> lk(state_mu_);
            if (clients_.size() < kDefaultMaxClients) {
                auto session = std::make_shared<ClientSession>();
                session->fd = cfd;
                clients_.push_back(std::move(session));
                accepted = true;
            }
        }
        if (!accepted) {
            const char kResp[] =
                "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            ssize_t ignored = ::send(cfd, kResp, sizeof(kResp) - 1, MSG_NOSIGNAL);
            (void)ignored;
            ::close(cfd);
        }
    }
}

void FoxgloveWsServer::HandleClientReadable(const std::shared_ptr<ClientSession>& client) {
    uint8_t tmp[4096];
    while (!client->closed.load(std::memory_order_acquire)) {
        const ssize_t n = ::recv(client->fd, tmp, sizeof(tmp), 0);
        if (n > 0) {
            if (!client->handshake_done.load(std::memory_order_acquire)) {
                if (client->http_buf.size() + static_cast<size_t>(n) > kMaxHttpHeaderBytes) {
                    client->closed.store(true, std::memory_order_release);
                    return;
                }
                client->http_buf.append(reinterpret_cast<const char*>(tmp), static_cast<size_t>(n));
                if (ProcessHttpHandshake(client)) {
                    if (!client->rx_buf.empty() && !client->closed.load(std::memory_order_acquire)) {
                        ProcessWsFrames(client);
                    }
                }
                if (client->closed.load(std::memory_order_acquire)) return;
            } else {
                if (client->rx_buf.size() + static_cast<size_t>(n) > kMaxRxBufBytes) {
                    SendCloseFrameAndMarkClosed(client, 1009u);
                    return;
                }
                client->rx_buf.insert(client->rx_buf.end(), tmp, tmp + n);
                ProcessWsFrames(client);
                if (client->closed.load(std::memory_order_acquire)) return;
            }
        } else if (n == 0) {
            client->closed.store(true, std::memory_order_release);
            return;
        } else {
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                break;
            }
            if (errno == EINTR) {
                continue;
            }
            client->closed.store(true, std::memory_order_release);
            return;
        }
    }
}

bool FoxgloveWsServer::ProcessHttpHandshake(const std::shared_ptr<ClientSession>& client) {
    const size_t hdr_end = client->http_buf.find("\r\n\r\n");
    if (hdr_end == std::string::npos) {
        return false;
    }

    const std::string header_block = client->http_buf.substr(0, hdr_end);
    const size_t body_start = hdr_end + 4u;
    if (body_start < client->http_buf.size()) {
        const size_t extra_len = client->http_buf.size() - body_start;
        if (extra_len > kMaxRxBufBytes) {
            client->closed.store(true, std::memory_order_release);
            return false;
        }
        client->rx_buf.insert(client->rx_buf.end(),
                              client->http_buf.begin() + static_cast<std::ptrdiff_t>(body_start),
                              client->http_buf.end());
    }
    client->http_buf.clear();

    std::istringstream iss(header_block);
    std::string request_line;
    if (!std::getline(iss, request_line)) {
        client->closed.store(true, std::memory_order_release);
        return false;
    }
    if (!request_line.empty() && request_line.back() == '\r') request_line.pop_back();

    std::istringstream rl(request_line);
    std::string method, target, http_version;
    rl >> method >> target >> http_version;

    std::string upgrade_hdr;
    std::string connection_hdr;
    std::string ws_version;
    std::string ws_key;
    std::string ws_protocols;
    std::string auth_hdr;
    std::string custom_token_hdr;
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        const std::string name = ToLowerAscii(TrimAscii(line.substr(0, colon)));
        const std::string val = TrimAscii(line.substr(colon + 1));
        if (name == "upgrade") {
            upgrade_hdr = val;
        } else if (name == "connection") {
            connection_hdr = val;
        } else if (name == "sec-websocket-version") {
            ws_version = val;
        } else if (name == "sec-websocket-key") {
            ws_key = val;
        } else if (name == "sec-websocket-protocol") {
            ws_protocols = val;
        } else if (name == "authorization") {
            auth_hdr = val;
        } else if (name == "x-gs-sim-token") {
            custom_token_hdr = val;
        }
    }

    // Enforce optional authentication token parity with WebConsoleServer before upgrading.
    std::string expected_token;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        expected_token = auth_token_;
    }
    if (!expected_token.empty()) {
        bool authorized = false;
        if (!auth_hdr.empty()) {
            const std::string lower_auth = ToLowerAscii(auth_hdr);
            constexpr const char kBearerPrefix[] = "bearer ";
            constexpr size_t kBearerPrefixLen = sizeof(kBearerPrefix) - 1u;
            if (lower_auth.size() > kBearerPrefixLen &&
                lower_auth.compare(0, kBearerPrefixLen, kBearerPrefix) == 0) {
                const std::string supplied = TrimAscii(auth_hdr.substr(kBearerPrefixLen));
                if (ConstantTimeEquals(supplied, expected_token)) {
                    authorized = true;
                }
            }
        }
        if (!authorized && !custom_token_hdr.empty() &&
            ConstantTimeEquals(custom_token_hdr, expected_token)) {
            authorized = true;
        }
        if (!authorized) {
            const std::string query_tok = ExtractQueryParam(target, "token");
            if (!query_tok.empty() && ConstantTimeEquals(query_tok, expected_token)) {
                authorized = true;
            }
        }
        if (!authorized) {
            const std::string resp =
                "HTTP/1.1 401 Unauthorized\r\n"
                "WWW-Authenticate: Bearer realm=\"gs-sim-ws\"\r\n"
                "Content-Length: 0\r\n"
                "Connection: close\r\n\r\n";
            std::vector<uint8_t> bytes(resp.begin(), resp.end());
            EnqueueFrame(client, std::move(bytes), /*droppable=*/false, /*wake_loop=*/false);
            FlushClientOutbound(client);
            client->closed.store(true, std::memory_order_release);
            return false;
        }
    }

    const bool valid_method_ver =
        (method == "GET" && !target.empty() && http_version == "HTTP/1.1");
    const bool valid_upgrade = HeaderContainsToken(upgrade_hdr, "websocket");
    const bool valid_connection = HeaderContainsToken(connection_hdr, "upgrade");
    const bool valid_version = (ws_version == "13");
    const bool valid_key = IsValidWebSocketKey(ws_key);

    if (!valid_method_ver || !valid_upgrade || !valid_connection || !valid_version || !valid_key) {
        const std::string resp =
            (!ws_version.empty() && !valid_version)
                ? "HTTP/1.1 426 Upgrade Required\r\nSec-WebSocket-Version: 13\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                : "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        std::vector<uint8_t> bytes(resp.begin(), resp.end());
        EnqueueFrame(client, std::move(bytes), /*droppable=*/false, /*wake_loop=*/false);
        FlushClientOutbound(client);
        client->closed.store(true, std::memory_order_release);
        return false;
    }

    const std::string accept_key = ComputeWebSocketAcceptKey(ws_key);
    bool negotiate_foxglove = false;
    if (!ws_protocols.empty()) {
        if (HeaderContainsToken(ws_protocols, "foxglove.websocket.v1")) {
            negotiate_foxglove = true;
        }
    }

    std::ostringstream oss;
    oss << "HTTP/1.1 101 Switching Protocols\r\n"
        << "Upgrade: websocket\r\n"
        << "Connection: Upgrade\r\n"
        << "Sec-WebSocket-Accept: " << accept_key << "\r\n";
    if (negotiate_foxglove) {
        oss << "Sec-WebSocket-Protocol: foxglove.websocket.v1\r\n";
    }
    oss << "\r\n";
    const std::string resp = oss.str();

    std::vector<uint8_t> resp_bytes(resp.begin(), resp.end());
    if (!EnqueueFrame(client, std::move(resp_bytes), /*droppable=*/false, /*wake_loop=*/false)) {
        client->closed.store(true, std::memory_order_release);
        return false;
    }

    // Enqueue serverInfo and initial advertise BEFORE marking handshake_done=true so
    // concurrent AddChannel()/BroadcastTime() calls cannot overtake serverInfo.
    SendServerInfoAndAdvertise(client);
    client->handshake_done.store(true, std::memory_order_release);

    FlushClientOutbound(client);
    if (client->closed.load(std::memory_order_acquire)) {
        return false;
    }
    return true;
}

void FoxgloveWsServer::ProcessWsFrames(const std::shared_ptr<ClientSession>& client) {
    while (!client->closed.load(std::memory_order_acquire)) {
        const auto& buf = client->rx_buf;
        if (buf.size() < 2u) return;

        const bool fin = (buf[0] & 0x80u) != 0;
        const uint8_t rsv = buf[0] & 0x70u;
        const uint8_t opcode = buf[0] & 0x0Fu;
        const bool masked = (buf[1] & 0x80u) != 0;
        uint64_t payload_len = buf[1] & 0x7Fu;
        size_t offset = 2u;

        // RFC 6455 §5.2: RSV1-3 MUST be 0 when no WebSocket extensions are negotiated.
        if (rsv != 0u) {
            SendCloseFrameAndMarkClosed(client, 1002u);
            return;
        }

        // RFC 6455 §5.2: Reject reserved non-control (0x03..0x07) and control (0x0B..0x0F) opcodes.
        const bool valid_opcode =
            (opcode == kWsOpContinuation || opcode == kWsOpText || opcode == kWsOpBinary ||
             opcode == kWsOpClose || opcode == kWsOpPing || opcode == kWsOpPong);
        if (!valid_opcode) {
            SendCloseFrameAndMarkClosed(client, 1002u);
            return;
        }

        // RFC 6455 §5.1: All frames sent from client to server MUST be masked.
        if (!masked) {
            SendCloseFrameAndMarkClosed(client, 1002u);
            return;
        }

        // RFC 6455 §5.5: Control frames MUST NOT be fragmented and MUST have payload <= 125.
        const bool is_control = (opcode >= 0x08u);
        if (is_control && (!fin || payload_len > 125u)) {
            SendCloseFrameAndMarkClosed(client, 1002u);
            return;
        }

        if (payload_len == 126u) {
            if (buf.size() < offset + 2u) return;
            payload_len = (static_cast<uint64_t>(buf[offset]) << 8) |
                          static_cast<uint64_t>(buf[offset + 1]);
            offset += 2u;
        } else if (payload_len == 127u) {
            if (buf.size() < offset + 8u) return;
            payload_len = 0;
            for (int i = 0; i < 8; ++i) {
                payload_len = (payload_len << 8) | static_cast<uint64_t>(buf[offset + i]);
            }
            offset += 8u;
        }

        if (payload_len > kMaxClientFrameBytes) {
            SendCloseFrameAndMarkClosed(client, 1009u);
            return;
        }

        uint8_t mask_key[4] = {0, 0, 0, 0};
        if (buf.size() < offset + 4u) return;
        std::memcpy(mask_key, buf.data() + offset, 4u);
        offset += 4u;

        if (buf.size() < offset + static_cast<size_t>(payload_len)) {
            return;  // Wait for rest of frame
        }

        std::vector<uint8_t> payload(static_cast<size_t>(payload_len));
        if (payload_len > 0) {
            std::memcpy(payload.data(), buf.data() + offset, static_cast<size_t>(payload_len));
            for (size_t i = 0; i < payload.size(); ++i) {
                payload[i] ^= mask_key[i & 3u];
            }
        }

        client->rx_buf.erase(client->rx_buf.begin(),
                             client->rx_buf.begin() +
                                 static_cast<std::ptrdiff_t>(offset + static_cast<size_t>(payload_len)));

        // Handle control frames immediately (RFC 6455 allows them interleaved with fragments)
        if (opcode == kWsOpClose) {
            SendCloseFrameAndMarkClosed(client, 1000u);
            return;
        } else if (opcode == kWsOpPing) {
            auto pong = EncodeWsServerFrame(kWsOpPong, payload.data(), payload.size());
            EnqueueFrame(client, std::move(pong), /*droppable=*/false, /*wake_loop=*/false);
            FlushClientOutbound(client);
            continue;
        } else if (opcode == kWsOpPong) {
            continue;
        }

        // Handle data frames (with bounded fragmentation reassembly)
        uint8_t effective_op = opcode;
        if (opcode == kWsOpContinuation) {
            if (client->frag_opcode == 0) {
                SendCloseFrameAndMarkClosed(client, 1002u);
                return;
            }
            if (payload.size() > kMaxClientFrameBytes - client->frag_payload.size()) {
                client->frag_payload.clear();
                client->frag_opcode = 0;
                SendCloseFrameAndMarkClosed(client, 1009u);
                return;
            }
            client->frag_payload.insert(client->frag_payload.end(), payload.begin(), payload.end());
            if (!fin) continue;
            effective_op = client->frag_opcode;
            payload = std::move(client->frag_payload);
            client->frag_payload.clear();
            client->frag_opcode = 0;
        } else if (!fin) {
            if (client->frag_opcode != 0) {
                SendCloseFrameAndMarkClosed(client, 1002u);
                return;
            }
            client->frag_opcode = opcode;
            client->frag_payload = std::move(payload);
            continue;
        } else {
            if (client->frag_opcode != 0) {
                SendCloseFrameAndMarkClosed(client, 1002u);
                return;
            }
        }

        if (effective_op == kWsOpText) {
            std::string text(reinterpret_cast<const char*>(payload.data()), payload.size());
            HandleClientTextMessage(client, text);
        }
    }
}

void FoxgloveWsServer::HandleClientTextMessage(const std::shared_ptr<ClientSession>& client,
                                               const std::string& text) {
    try {
        const nlohmann::json msg = nlohmann::json::parse(text);
        if (!msg.is_object() || !msg.contains("op") || !msg["op"].is_string()) {
            return;
        }
        const std::string op = msg["op"].get<std::string>();

        if (op == "subscribe" && msg.contains("subscriptions") && msg["subscriptions"].is_array()) {
            std::lock_guard<std::mutex> lk(state_mu_);
            for (const auto& sub : msg["subscriptions"]) {
                if (!sub.is_object()) continue;
                if (!sub.contains("id") || !sub.contains("channelId")) continue;
                if (!sub["id"].is_number_unsigned() || !sub["channelId"].is_number_unsigned()) {
                    continue;
                }
                const uint64_t sub_id_64 = sub["id"].get<uint64_t>();
                const uint64_t ch_id_64 = sub["channelId"].get<uint64_t>();
                if (sub_id_64 > std::numeric_limits<uint32_t>::max() ||
                    ch_id_64 > std::numeric_limits<uint32_t>::max()) {
                    continue;
                }
                const uint32_t sub_id = static_cast<uint32_t>(sub_id_64);
                const uint32_t ch_id = static_cast<uint32_t>(ch_id_64);

                // Verify channelId exists in registered channels.
                const bool channel_exists = std::any_of(
                    channels_.begin(), channels_.end(),
                    [ch_id](const FoxgloveChannel& c) { return c.id == ch_id; });
                if (!channel_exists) {
                    continue;
                }
                if (client->subscriptions.find(sub_id) == client->subscriptions.end() &&
                    client->subscriptions.size() >= kMaxSubscriptionsPerClient) {
                    continue;
                }
                client->subscriptions[sub_id] = ch_id;
            }
        } else if (op == "unsubscribe" && msg.contains("subscriptionIds") &&
                   msg["subscriptionIds"].is_array()) {
            std::lock_guard<std::mutex> lk(state_mu_);
            for (const auto& sid : msg["subscriptionIds"]) {
                if (!sid.is_number_unsigned()) continue;
                const uint64_t sid_64 = sid.get<uint64_t>();
                if (sid_64 <= std::numeric_limits<uint32_t>::max()) {
                    client->subscriptions.erase(static_cast<uint32_t>(sid_64));
                }
            }
        }
    } catch (...) {
        // Never allow malformed remote client JSON to terminate the server.
        return;
    }
}

bool FoxgloveWsServer::EnqueueFrame(const std::shared_ptr<ClientSession>& client,
                                    std::vector<uint8_t> frame,
                                    bool droppable,
                                    bool wake_loop) {
    if (!client || frame.empty() || client->closed.load(std::memory_order_acquire)) {
        return false;
    }
    {
        std::lock_guard<std::mutex> slk(client->send_mu);
        if (client->closed.load(std::memory_order_acquire) || client->fd < 0) {
            return false;
        }
        if (client->outbound_queue.size() >= kDefaultMaxOutboundQueue) {
            // Preserve index 0 if it has already been partially written to the TCP socket
            // so RFC 6455 framing on the wire is never corrupted.
            const size_t start_idx = (client->outbound_offset > 0) ? 1u : 0u;
            bool evicted = false;
            for (size_t i = start_idx; i < client->outbound_queue.size(); ++i) {
                if (client->outbound_queue[i].droppable) {
                    client->outbound_queue.erase(
                        client->outbound_queue.begin() + static_cast<std::ptrdiff_t>(i));
                    total_messages_dropped_.fetch_add(1u, std::memory_order_relaxed);
                    evicted = true;
                    break;
                }
            }
            if (!evicted) {
                if (droppable) {
                    total_messages_dropped_.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                if (client->outbound_queue.size() >= kDefaultMaxOutboundQueue * 2u) {
                    client->closed.store(true, std::memory_order_release);
                    return false;
                }
            }
        }
        client->outbound_queue.push_back(OutboundFrame{std::move(frame), droppable});
        client->has_pending_tx.store(true, std::memory_order_release);
    }
    if (wake_loop) {
        WakeupLoop();
    }
    return true;
}

void FoxgloveWsServer::FlushClientOutbound(const std::shared_ptr<ClientSession>& client) {
    if (!client || client->closed.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> slk(client->send_mu);
    if (client->closed.load(std::memory_order_acquire) || client->fd < 0) {
        return;
    }
    while (!client->outbound_queue.empty()) {
        const auto& front = client->outbound_queue.front();
        const size_t remaining = front.bytes.size() - client->outbound_offset;
        const ssize_t n = ::send(client->fd,
                                 front.bytes.data() + client->outbound_offset,
                                 remaining,
                                 MSG_NOSIGNAL);
        if (n > 0) {
            client->outbound_offset += static_cast<size_t>(n);
            if (client->outbound_offset >= front.bytes.size()) {
                client->outbound_queue.pop_front();
                client->outbound_offset = 0;
            }
            continue;
        }
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            break;
        }
        // Hard socket error (EPIPE, ECONNRESET, etc.)
        client->closed.store(true, std::memory_order_release);
        client->outbound_queue.clear();
        client->outbound_offset = 0;
        break;
    }
    client->has_pending_tx.store(!client->outbound_queue.empty(), std::memory_order_release);
}

void FoxgloveWsServer::SendTextFrame(const std::shared_ptr<ClientSession>& client,
                                     const std::string& text,
                                     bool droppable,
                                     bool wake_loop) {
    auto frame = EncodeWsServerFrame(kWsOpText, text.data(), text.size());
    EnqueueFrame(client, std::move(frame), droppable, wake_loop);
}

void FoxgloveWsServer::SendCloseFrameAndMarkClosed(const std::shared_ptr<ClientSession>& client,
                                                   uint16_t status_code) {
    uint8_t code_be[2] = {
        static_cast<uint8_t>((status_code >> 8) & 0xFFu),
        static_cast<uint8_t>(status_code & 0xFFu),
    };
    auto close_frame = EncodeWsServerFrame(kWsOpClose, code_be, sizeof(code_be));
    EnqueueFrame(client, std::move(close_frame), /*droppable=*/false, /*wake_loop=*/false);
    FlushClientOutbound(client);
    client->closed.store(true, std::memory_order_release);
}

void FoxgloveWsServer::SendServerInfoAndAdvertise(const std::shared_ptr<ClientSession>& client) {
    const nlohmann::json info = {
        {"op", "serverInfo"},
        {"name", server_name_},
        {"capabilities", nlohmann::json::array({"time"})},
        {"supportedEncodings", nlohmann::json::array({"json"})},
        {"metadata", {{"engine", "gs-sim"}, {"version", "1.0.0"}}},
        {"sessionId", session_id_},
    };
    SendTextFrame(client, info.dump(), /*droppable=*/false, /*wake_loop=*/false);

    std::string adv_json;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        if (!channels_.empty()) {
            adv_json = BuildAdvertiseJsonLocked(channels_);
        }
    }
    if (!adv_json.empty()) {
        SendTextFrame(client, adv_json, /*droppable=*/false, /*wake_loop=*/false);
    }
}

std::string FoxgloveWsServer::BuildAdvertiseJsonLocked(
    const std::vector<FoxgloveChannel>& chans) const {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& ch : chans) {
        arr.push_back({
            {"id", ch.id},
            {"topic", ch.topic},
            {"encoding", ch.encoding},
            {"schemaName", ch.schema_name},
            {"schema", ch.schema},
            {"schemaEncoding", ch.schema_encoding},
        });
    }
    return nlohmann::json{{"op", "advertise"}, {"channels", std::move(arr)}}.dump();
}

}  // namespace viz
}  // namespace gs
