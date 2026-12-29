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

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (bind_address.empty() || bind_address == "0.0.0.0") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (::inet_pton(AF_INET, bind_address.c_str(), &addr.sin_addr) != 1) {
        ::close(fd);
        return false;
    }

    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return false;
    }

    if (::listen(fd, 16) != 0) {
        ::close(fd);
        return false;
    }

    sockaddr_in bound{};
    socklen_t blen = sizeof(bound);
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&bound), &blen) != 0) {
        ::close(fd);
        return false;
    }

    if (::pipe(wakeup_pipe_) != 0) {
        ::close(fd);
        return false;
    }
    SetNonBlocking(wakeup_pipe_[0]);
    SetNonBlocking(wakeup_pipe_[1]);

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

    {
        std::lock_guard<std::mutex> lk(state_mu_);
        for (auto& c : clients_) {
            if (c->fd >= 0) {
                ::close(c->fd);
                c->fd = -1;
            }
            c->closed = true;
        }
        clients_.clear();
    }

    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    for (int i = 0; i < 2; ++i) {
        if (wakeup_pipe_[i] >= 0) {
            ::close(wakeup_pipe_[i]);
            wakeup_pipe_[i] = -1;
        }
    }
    bound_port_.store(0);
    running_.store(false);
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
            if (c->handshake_done && !c->closed) {
                active_clients.push_back(c);
            }
        }
    }

    for (const auto& c : active_clients) {
        SendTextFrame(c, adv_json);
    }
    return ch.id;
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
            if (!c->handshake_done || c->closed) continue;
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

    size_t sent_count = 0;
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
            const std::vector<uint8_t> ws_frame =
                EncodeWsServerFrame(kWsOpBinary, msg_body.data(), msg_body.size());
            if (SendRawBytes(t.client, ws_frame.data(), ws_frame.size())) {
                ++sent_count;
            }
        }
    }
    if (sent_count > 0) {
        total_messages_sent_.fetch_add(sent_count);
    }
    return sent_count;
}

void FoxgloveWsServer::BroadcastTime(uint64_t timestamp_ns) {
    std::vector<std::shared_ptr<ClientSession>> targets;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        for (const auto& c : clients_) {
            if (c->handshake_done && !c->closed) {
                targets.push_back(c);
            }
        }
    }
    if (targets.empty()) return;

    std::vector<uint8_t> body;
    body.reserve(9u);
    body.push_back(kFoxgloveBinOpTime);
    AppendU64LE(body, timestamp_ns);
    const std::vector<uint8_t> ws_frame = EncodeWsServerFrame(kWsOpBinary, body.data(), body.size());

    for (const auto& c : targets) {
        SendRawBytes(c, ws_frame.data(), ws_frame.size());
    }
}

size_t FoxgloveWsServer::ClientCount() const {
    std::lock_guard<std::mutex> lk(state_mu_);
    size_t count = 0;
    for (const auto& c : clients_) {
        if (c->handshake_done && !c->closed) {
            ++count;
        }
    }
    return count;
}

size_t FoxgloveWsServer::SubscriptionCount() const {
    std::lock_guard<std::mutex> lk(state_mu_);
    size_t count = 0;
    for (const auto& c : clients_) {
        if (c->handshake_done && !c->closed) {
            count += c->subscriptions.size();
        }
    }
    return count;
}

void FoxgloveWsServer::WakeupLoop() {
    if (wakeup_pipe_[1] >= 0) {
        uint8_t byte = 1;
        ssize_t ignored = ::write(wakeup_pipe_[1], &byte, 1);
        (void)ignored;
    }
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
                if (!c->closed && c->fd >= 0) {
                    pfds.push_back({c->fd, POLLIN, 0});
                    polled_clients.push_back(c);
                }
            }
        }

        const int ready = ::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), 50);
        if (ready < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (ready == 0) {
            continue;
        }

        if (pfds[1].revents & POLLIN) {
            uint8_t drain[32];
            while (::read(wakeup_pipe_[0], drain, sizeof(drain)) > 0) {
            }
        }

        if (pfds[0].revents & POLLIN) {
            AcceptPendingClients();
        }

        for (size_t i = 0; i < polled_clients.size(); ++i) {
            const short rev = pfds[i + 2].revents;
            if (rev & (POLLIN | POLLHUP | POLLERR)) {
                HandleClientReadable(polled_clients[i]);
            }
        }

        // Prune closed clients
        {
            std::lock_guard<std::mutex> lk(state_mu_);
            clients_.erase(
                std::remove_if(clients_.begin(), clients_.end(),
                               [](const std::shared_ptr<ClientSession>& c) {
                                   if (c->closed) {
                                       if (c->fd >= 0) {
                                           ::close(c->fd);
                                           c->fd = -1;
                                       }
                                       return true;
                                   }
                                   return false;
                               }),
                clients_.end());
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

        auto session = std::make_shared<ClientSession>();
        session->fd = cfd;
        {
            std::lock_guard<std::mutex> lk(state_mu_);
            clients_.push_back(std::move(session));
        }
    }
}

void FoxgloveWsServer::HandleClientReadable(const std::shared_ptr<ClientSession>& client) {
    uint8_t tmp[4096];
    while (true) {
        const ssize_t n = ::recv(client->fd, tmp, sizeof(tmp), 0);
        if (n > 0) {
            if (!client->handshake_done) {
                client->http_buf.append(reinterpret_cast<const char*>(tmp), static_cast<size_t>(n));
                if (client->http_buf.size() > kMaxHttpHeaderBytes) {
                    client->closed = true;
                    return;
                }
                if (ProcessHttpHandshake(client)) {
                    SendServerInfoAndAdvertise(client);
                    if (!client->rx_buf.empty()) {
                        ProcessWsFrames(client);
                    }
                }
                if (client->closed) return;
            } else {
                client->rx_buf.insert(client->rx_buf.end(), tmp, tmp + n);
                ProcessWsFrames(client);
                if (client->closed) return;
            }
        } else if (n == 0) {
            client->closed = true;
            return;
        } else {
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                break;
            }
            if (errno == EINTR) {
                continue;
            }
            client->closed = true;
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
        client->rx_buf.insert(client->rx_buf.end(),
                              client->http_buf.begin() + static_cast<std::ptrdiff_t>(body_start),
                              client->http_buf.end());
    }
    client->http_buf.clear();

    std::istringstream iss(header_block);
    std::string request_line;
    if (!std::getline(iss, request_line)) {
        client->closed = true;
        return false;
    }

    std::string ws_key;
    std::string ws_protocols;
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        const std::string name = ToLowerAscii(TrimAscii(line.substr(0, colon)));
        const std::string val = TrimAscii(line.substr(colon + 1));
        if (name == "sec-websocket-key") {
            ws_key = val;
        } else if (name == "sec-websocket-protocol") {
            ws_protocols = val;
        }
    }

    if (ws_key.empty()) {
        const std::string resp =
            "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        SendRawBytes(client, resp.data(), resp.size());
        client->closed = true;
        return false;
    }

    const std::string accept_key = ComputeWebSocketAcceptKey(ws_key);
    bool negotiate_foxglove = false;
    if (!ws_protocols.empty()) {
        const std::string lower_proto = ToLowerAscii(ws_protocols);
        if (lower_proto.find("foxglove.websocket.v1") != std::string::npos) {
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

    if (!SendRawBytes(client, resp.data(), resp.size())) {
        client->closed = true;
        return false;
    }
    client->handshake_done = true;
    return true;
}

void FoxgloveWsServer::ProcessWsFrames(const std::shared_ptr<ClientSession>& client) {
    while (true) {
        const auto& buf = client->rx_buf;
        if (buf.size() < 2u) return;

        const bool fin = (buf[0] & 0x80u) != 0;
        const uint8_t opcode = buf[0] & 0x0Fu;
        const bool masked = (buf[1] & 0x80u) != 0;
        uint64_t payload_len = buf[1] & 0x7Fu;
        size_t offset = 2u;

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
            client->closed = true;
            return;
        }

        uint8_t mask_key[4] = {0, 0, 0, 0};
        if (masked) {
            if (buf.size() < offset + 4u) return;
            std::memcpy(mask_key, buf.data() + offset, 4u);
            offset += 4u;
        }

        if (buf.size() < offset + static_cast<size_t>(payload_len)) {
            return;  // Wait for rest of frame
        }

        std::vector<uint8_t> payload(static_cast<size_t>(payload_len));
        if (payload_len > 0) {
            std::memcpy(payload.data(), buf.data() + offset, static_cast<size_t>(payload_len));
            if (masked) {
                for (size_t i = 0; i < payload.size(); ++i) {
                    payload[i] ^= mask_key[i & 3u];
                }
            }
        }

        client->rx_buf.erase(client->rx_buf.begin(),
                             client->rx_buf.begin() +
                                 static_cast<std::ptrdiff_t>(offset + static_cast<size_t>(payload_len)));

        // Handle control frames immediately (RFC 6455 allows them interleaved with fragments)
        if (opcode == kWsOpClose) {
            const auto close_frame = EncodeWsServerFrame(kWsOpClose, nullptr, 0);
            SendRawBytes(client, close_frame.data(), close_frame.size());
            client->closed = true;
            return;
        } else if (opcode == kWsOpPing) {
            const auto pong = EncodeWsServerFrame(kWsOpPong, payload.data(), payload.size());
            SendRawBytes(client, pong.data(), pong.size());
            continue;
        } else if (opcode == kWsOpPong) {
            continue;
        }

        // Handle data frames (with fragmentation reassembly)
        uint8_t effective_op = opcode;
        if (opcode == kWsOpContinuation) {
            client->frag_payload.insert(client->frag_payload.end(), payload.begin(), payload.end());
            if (!fin) continue;
            effective_op = client->frag_opcode;
            payload = std::move(client->frag_payload);
            client->frag_payload.clear();
            client->frag_opcode = 0;
        } else if (!fin) {
            client->frag_opcode = opcode;
            client->frag_payload = std::move(payload);
            continue;
        }

        if (effective_op == kWsOpText) {
            std::string text(reinterpret_cast<const char*>(payload.data()), payload.size());
            HandleClientTextMessage(client, text);
        }
    }
}

void FoxgloveWsServer::HandleClientTextMessage(const std::shared_ptr<ClientSession>& client,
                                               const std::string& text) {
    nlohmann::json msg;
    try {
        msg = nlohmann::json::parse(text);
    } catch (...) {
        return;
    }
    if (!msg.is_object() || !msg.contains("op") || !msg["op"].is_string()) {
        return;
    }
    const std::string op = msg["op"].get<std::string>();

    if (op == "subscribe" && msg.contains("subscriptions") && msg["subscriptions"].is_array()) {
        std::lock_guard<std::mutex> lk(state_mu_);
        for (const auto& sub : msg["subscriptions"]) {
            if (!sub.is_object()) continue;
            if (!sub.contains("id") || !sub.contains("channelId")) continue;
            const uint32_t sub_id = sub["id"].get<uint32_t>();
            const uint32_t ch_id = sub["channelId"].get<uint32_t>();
            client->subscriptions[sub_id] = ch_id;
        }
    } else if (op == "unsubscribe" && msg.contains("subscriptionIds") &&
               msg["subscriptionIds"].is_array()) {
        std::lock_guard<std::mutex> lk(state_mu_);
        for (const auto& sid : msg["subscriptionIds"]) {
            if (sid.is_number_unsigned() || sid.is_number_integer()) {
                client->subscriptions.erase(sid.get<uint32_t>());
            }
        }
    }
}

bool FoxgloveWsServer::SendRawBytes(const std::shared_ptr<ClientSession>& client,
                                    const void* data,
                                    size_t len) {
    if (!client || client->closed || client->fd < 0 || len == 0) {
        return false;
    }
    std::lock_guard<std::mutex> slk(client->send_mu);
    if (client->closed || client->fd < 0) return false;

    const auto* ptr = static_cast<const uint8_t*>(data);
    size_t sent = 0;
    while (sent < len) {
        const ssize_t n = ::send(client->fd, ptr + sent, len - sent, MSG_NOSIGNAL);
        if (n > 0) {
            sent += static_cast<size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            pollfd pfd{client->fd, POLLOUT, 0};
            const int pr = ::poll(&pfd, 1, 200);
            if (pr > 0 && (pfd.revents & POLLOUT)) {
                continue;
            }
        }
        client->closed = true;
        return false;
    }
    return true;
}

void FoxgloveWsServer::SendTextFrame(const std::shared_ptr<ClientSession>& client,
                                     const std::string& text) {
    const auto frame = EncodeWsServerFrame(kWsOpText, text.data(), text.size());
    SendRawBytes(client, frame.data(), frame.size());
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
    SendTextFrame(client, info.dump());

    std::string adv_json;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        if (!channels_.empty()) {
            adv_json = BuildAdvertiseJsonLocked(channels_);
        }
    }
    if (!adv_json.empty()) {
        SendTextFrame(client, adv_json);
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
