#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"

namespace gs {

constexpr uint32_t kWireMagic = 0x4753534Du;  // "GSSM" in little-endian
constexpr uint16_t kWireProtocolVersion = 1u;
constexpr uint16_t kWireProtocolMinVersion = 1u;
constexpr uint16_t kWireProtocolMaxVersion = 1u;
constexpr size_t kWireHeaderSize = 44u;  // 4+2+2+4+8+8+8+8 bytes
constexpr uint32_t kWireMaxPayloadBytes = 64u * 1024u * 1024u;

enum class WireMessageType : uint16_t {
    kInvalid = 0,
    kConnect = 1,
    kConnectAck = 2,
    kAcquireRole = 3,
    kAcquireRoleAck = 4,
    kSubscribe = 5,
    kSubscribeAck = 6,
    kUnsubscribe = 7,
    kStepRequest = 8,
    kStepResponse = 9,
    kStepManifest = 10,
    kBarrierAck = 11,
    kSensorSample = 12,
    kReleaseLease = 13,
    kVehicleCommand = 14,
    kCommandAck = 15,
    kDeliveryAck = 16,
    kPacingUpdate = 17,
    kEventNotice = 18,
    kHeartbeat = 19,
};

struct WireHeader {
    uint32_t magic = kWireMagic;
    uint16_t version = kWireProtocolVersion;
    WireMessageType msg_type = WireMessageType::kInvalid;
    uint32_t payload_len = 0;
    uint64_t request_id = 0;
    RunBatchId run_id = 0;
    RationalTime sim_time{};
};

struct WireFrame {
    WireHeader header{};
    std::vector<uint8_t> payload;
};

// Explicit little-endian binary writer (zero raw struct casts).
class ByteWriter {
public:
    void WriteU8(uint8_t v);
    void WriteU16(uint16_t v);
    void WriteU32(uint32_t v);
    void WriteU64(uint64_t v);
    void WriteI64(int64_t v);
    void WriteF32(float v);
    void WriteF64(double v);
    void WriteRationalTime(const RationalTime& t);
    void WriteBufferLease(const BufferLease& lease);
    void WriteString(const std::string& s);
    void WriteBytes(const std::vector<uint8_t>& b);

    const std::vector<uint8_t>& Buffer() const { return buf_; }
    std::vector<uint8_t> TakeBuffer() { return std::move(buf_); }

private:
    std::vector<uint8_t> buf_;
};

// Explicit little-endian binary reader with bounds validation (zero raw struct casts).
class ByteReader {
public:
    ByteReader(const uint8_t* data, size_t size) : data_(data), size_(size) {}
    explicit ByteReader(const std::vector<uint8_t>& buf)
        : data_(buf.data()), size_(buf.size()) {}

    bool ReadU8(uint8_t* out);
    bool ReadU16(uint16_t* out);
    bool ReadU32(uint32_t* out);
    bool ReadU64(uint64_t* out);
    bool ReadI64(int64_t* out);
    bool ReadF32(float* out);
    bool ReadF64(double* out);
    bool ReadRationalTime(RationalTime* out);
    bool ReadBufferLease(BufferLease* out);
    bool ReadString(std::string* out, uint32_t max_len = 65536);
    bool ReadBytes(std::vector<uint8_t>* out, uint32_t max_len = kWireMaxPayloadBytes);

    size_t Remaining() const { return size_ - pos_; }
    size_t Position() const { return pos_; }

private:
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
    size_t pos_ = 0;
};

class WireCodec {
public:
    static bool IsVersionSupported(uint16_t version) {
        return version >= kWireProtocolMinVersion && version <= kWireProtocolMaxVersion;
    }
    static uint16_t NegotiateVersion(uint16_t peer_min, uint16_t peer_max) {
        uint16_t lo = peer_min > kWireProtocolMinVersion ? peer_min : kWireProtocolMinVersion;
        uint16_t hi = peer_max < kWireProtocolMaxVersion ? peer_max : kWireProtocolMaxVersion;
        return lo <= hi ? hi : 0u;
    }

    static bool EncodeHeader(const WireHeader& hdr, uint8_t out[kWireHeaderSize]);
    static bool DecodeHeader(const uint8_t in[kWireHeaderSize], WireHeader* out);

    static bool EncodeFrame(const WireFrame& frame, std::vector<uint8_t>* raw_out);
    static bool DecodeFrame(const uint8_t* raw, size_t raw_size, WireFrame* frame_out);
};

// Abstract bidirectional frame transport.
class IWireTransport {
public:
    virtual ~IWireTransport() = default;
    virtual SimErrorCode SendFrame(const WireFrame& frame) = 0;
    virtual SimErrorCode RecvFrame(WireFrame* frame_out, int timeout_ms = 1000) = 0;
    virtual void Close() = 0;
    virtual bool IsOpen() const = 0;
};

// Thread-safe in-process pipe transport pair with bounded queue high-water mark.
class InProcessPipeTransport final : public IWireTransport {
public:
    static constexpr size_t kDefaultMaxQueueDepth = 4096;

    static std::pair<std::unique_ptr<InProcessPipeTransport>,
                     std::unique_ptr<InProcessPipeTransport>>
    CreatePair(size_t max_queue_depth = kDefaultMaxQueueDepth);

    ~InProcessPipeTransport() override { Close(); }

    SimErrorCode SendFrame(const WireFrame& frame) override;
    SimErrorCode RecvFrame(WireFrame* frame_out, int timeout_ms = 1000) override;
    void Close() override;
    bool IsOpen() const override;

private:
    struct Channel {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::vector<uint8_t>> queue;
        size_t max_queue_depth = kDefaultMaxQueueDepth;
        bool closed = false;
    };

    InProcessPipeTransport(std::shared_ptr<Channel> tx, std::shared_ptr<Channel> rx)
        : tx_(std::move(tx)), rx_(std::move(rx)) {}

    std::shared_ptr<Channel> tx_;
    std::shared_ptr<Channel> rx_;
};

// POSIX file-descriptor framed stream transport (used by both AF_UNIX and TCP).
class SocketWireTransport final : public IWireTransport {
public:
    explicit SocketWireTransport(int fd = -1, int send_timeout_ms = 5000);
    ~SocketWireTransport() override { Close(); }

    SocketWireTransport(const SocketWireTransport&) = delete;
    SocketWireTransport& operator=(const SocketWireTransport&) = delete;

    SocketWireTransport(SocketWireTransport&& other) noexcept
        : fd_(other.fd_), send_timeout_ms_(other.send_timeout_ms_) {
        other.fd_ = -1;
    }

    SimErrorCode SendFrame(const WireFrame& frame) override;
    SimErrorCode RecvFrame(WireFrame* frame_out, int timeout_ms = 1000) override;
    void Close() override;
    bool IsOpen() const override { return fd_ >= 0; }
    int Fd() const { return fd_; }
    void SetSendTimeoutMs(int timeout_ms);
    int SendTimeoutMs() const { return send_timeout_ms_; }

private:
    void ApplySendTimeoutLocked();
    SimErrorCode WriteAll(const uint8_t* data, size_t len);
    SimErrorCode ReadExactUntil(uint8_t* data,
                                size_t len,
                                bool has_deadline,
                                std::chrono::steady_clock::time_point deadline);

    int fd_ = -1;
    int send_timeout_ms_ = 5000;
    std::mutex send_mu_;
    std::mutex recv_mu_;
};

// Linux Unix Domain Socket (AF_UNIX) server & client helpers.
class UnixDomainSocketServer {
public:
    UnixDomainSocketServer() = default;
    ~UnixDomainSocketServer() { Close(); }

    UnixDomainSocketServer(const UnixDomainSocketServer&) = delete;
    UnixDomainSocketServer& operator=(const UnixDomainSocketServer&) = delete;

    SimErrorCode Listen(const std::string& socket_path, int backlog = 16);
    std::unique_ptr<SocketWireTransport> Accept(int timeout_ms = 1000);
    void Close();
    const std::string& Path() const { return path_; }

private:
    int listen_fd_ = -1;
    std::string path_;
};

std::unique_ptr<SocketWireTransport> ConnectUnixDomainSocket(const std::string& socket_path);

// TCP server & client helpers (supports arbitrary host/IP via getaddrinfo; defaults to 127.0.0.1).
class TcpLoopbackServer {
public:
    TcpLoopbackServer() = default;
    ~TcpLoopbackServer() { Close(); }

    TcpLoopbackServer(const TcpLoopbackServer&) = delete;
    TcpLoopbackServer& operator=(const TcpLoopbackServer&) = delete;

    // Pass port = 0 to bind an ephemeral port; query BoundPort() afterwards.
    SimErrorCode Listen(uint16_t port = 0, int backlog = 16, const std::string& host = "127.0.0.1");
    SimErrorCode Listen(const std::string& host, uint16_t port, int backlog = 16);
    std::unique_ptr<SocketWireTransport> Accept(int timeout_ms = 1000);
    void Close();
    uint16_t BoundPort() const { return port_; }
    const std::string& BoundHost() const { return host_; }

private:
    int listen_fd_ = -1;
    uint16_t port_ = 0;
    std::string host_;
};

std::unique_ptr<SocketWireTransport> ConnectTcpLoopback(uint16_t port,
                                                        const std::string& host = "127.0.0.1");
std::unique_ptr<SocketWireTransport> ConnectTcp(const std::string& host,
                                                uint16_t port,
                                                int timeout_ms = 5000);

}  // namespace gs
