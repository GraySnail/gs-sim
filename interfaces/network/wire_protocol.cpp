#include "interfaces/network/wire_protocol.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstring>

namespace gs {

// ============================================================================
// ByteWriter / ByteReader (explicit little-endian, zero raw struct casts)
// ============================================================================

void ByteWriter::WriteU8(uint8_t v) {
    buf_.push_back(v);
}

void ByteWriter::WriteU16(uint16_t v) {
    buf_.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf_.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

void ByteWriter::WriteU32(uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        buf_.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }
}

void ByteWriter::WriteU64(uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        buf_.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }
}

void ByteWriter::WriteI64(int64_t v) {
    WriteU64(static_cast<uint64_t>(v));
}

void ByteWriter::WriteF32(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    WriteU32(bits);
}

void ByteWriter::WriteF64(double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    WriteU64(bits);
}

void ByteWriter::WriteRationalTime(const RationalTime& t) {
    WriteI64(t.num);
    WriteI64(t.den);
}

void ByteWriter::WriteBufferLease(const BufferLease& lease) {
    WriteU64(lease.run_batch);
    WriteU32(lease.pool_id);
    WriteU32(lease.slot_index);
    WriteU32(lease.generation);
    WriteU64(lease.lease_id);
}

void ByteWriter::WriteString(const std::string& s) {
    WriteU32(static_cast<uint32_t>(s.size()));
    buf_.insert(buf_.end(), s.begin(), s.end());
}

void ByteWriter::WriteBytes(const std::vector<uint8_t>& b) {
    WriteU32(static_cast<uint32_t>(b.size()));
    buf_.insert(buf_.end(), b.begin(), b.end());
}

bool ByteReader::ReadU8(uint8_t* out) {
    if (!out || Remaining() < 1) return false;
    *out = data_[pos_++];
    return true;
}

bool ByteReader::ReadU16(uint16_t* out) {
    if (!out || Remaining() < 2) return false;
    uint16_t v = static_cast<uint16_t>(data_[pos_]) |
                 (static_cast<uint16_t>(data_[pos_ + 1]) << 8);
    pos_ += 2;
    *out = v;
    return true;
}

bool ByteReader::ReadU32(uint32_t* out) {
    if (!out || Remaining() < 4) return false;
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        v |= static_cast<uint32_t>(data_[pos_ + i]) << (i * 8);
    }
    pos_ += 4;
    *out = v;
    return true;
}

bool ByteReader::ReadU64(uint64_t* out) {
    if (!out || Remaining() < 8) return false;
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(data_[pos_ + i]) << (i * 8);
    }
    pos_ += 8;
    *out = v;
    return true;
}

bool ByteReader::ReadI64(int64_t* out) {
    uint64_t u = 0;
    if (!ReadU64(&u)) return false;
    *out = static_cast<int64_t>(u);
    return true;
}

bool ByteReader::ReadF32(float* out) {
    uint32_t bits = 0;
    if (!out || !ReadU32(&bits)) return false;
    std::memcpy(out, &bits, sizeof(float));
    return true;
}

bool ByteReader::ReadF64(double* out) {
    uint64_t bits = 0;
    if (!out || !ReadU64(&bits)) return false;
    std::memcpy(out, &bits, sizeof(double));
    return true;
}

bool ByteReader::ReadRationalTime(RationalTime* out) {
    if (!out) return false;
    int64_t n = 0;
    int64_t d = 1;
    if (!ReadI64(&n) || !ReadI64(&d) || d <= 0) return false;
    *out = RationalTime(n, d);
    return true;
}

bool ByteReader::ReadBufferLease(BufferLease* out) {
    if (!out) return false;
    return ReadU64(&out->run_batch) && ReadU32(&out->pool_id) &&
           ReadU32(&out->slot_index) && ReadU32(&out->generation) &&
           ReadU64(&out->lease_id);
}

bool ByteReader::ReadString(std::string* out, uint32_t max_len) {
    uint32_t len = 0;
    if (!out || !ReadU32(&len) || len > max_len || Remaining() < len) return false;
    out->assign(reinterpret_cast<const char*>(data_ + pos_), len);
    pos_ += len;
    return true;
}

bool ByteReader::ReadBytes(std::vector<uint8_t>* out, uint32_t max_len) {
    uint32_t len = 0;
    if (!out || !ReadU32(&len) || len > max_len || Remaining() < len) return false;
    out->assign(data_ + pos_, data_ + pos_ + len);
    pos_ += len;
    return true;
}

// ============================================================================
// WireCodec
// ============================================================================

bool WireCodec::EncodeHeader(const WireHeader& hdr, uint8_t out[kWireHeaderSize]) {
    if (!out || hdr.payload_len > kWireMaxPayloadBytes || hdr.sim_time.den <= 0) {
        return false;
    }
    ByteWriter w;
    w.WriteU32(hdr.magic);
    w.WriteU16(hdr.version);
    w.WriteU16(static_cast<uint16_t>(hdr.msg_type));
    w.WriteU32(hdr.payload_len);
    w.WriteU64(hdr.request_id);
    w.WriteU64(hdr.run_id);
    w.WriteI64(hdr.sim_time.num);
    w.WriteI64(hdr.sim_time.den);
    if (w.Buffer().size() != kWireHeaderSize) return false;
    std::memcpy(out, w.Buffer().data(), kWireHeaderSize);
    return true;
}

bool WireCodec::DecodeHeader(const uint8_t in[kWireHeaderSize], WireHeader* out) {
    if (!in || !out) return false;
    ByteReader r(in, kWireHeaderSize);
    WireHeader hdr;
    uint16_t raw_type = 0;
    int64_t t_num = 0;
    int64_t t_den = 0;
    if (!r.ReadU32(&hdr.magic) || !r.ReadU16(&hdr.version) || !r.ReadU16(&raw_type) ||
        !r.ReadU32(&hdr.payload_len) || !r.ReadU64(&hdr.request_id) ||
        !r.ReadU64(&hdr.run_id) || !r.ReadI64(&t_num) || !r.ReadI64(&t_den)) {
        return false;
    }
    if (hdr.magic != kWireMagic || !IsVersionSupported(hdr.version) ||
        hdr.payload_len > kWireMaxPayloadBytes || t_den <= 0) {
        return false;
    }
    hdr.msg_type = static_cast<WireMessageType>(raw_type);
    hdr.sim_time = RationalTime(t_num, t_den);
    *out = hdr;
    return true;
}

bool WireCodec::EncodeFrame(const WireFrame& frame, std::vector<uint8_t>* raw_out) {
    if (!raw_out || frame.payload.size() > kWireMaxPayloadBytes) return false;
    WireHeader hdr = frame.header;
    hdr.magic = kWireMagic;
    if (!IsVersionSupported(hdr.version)) {
        hdr.version = kWireProtocolVersion;
    }
    hdr.payload_len = static_cast<uint32_t>(frame.payload.size());
    raw_out->resize(kWireHeaderSize + frame.payload.size());
    if (!EncodeHeader(hdr, raw_out->data())) return false;
    if (!frame.payload.empty()) {
        std::memcpy(raw_out->data() + kWireHeaderSize, frame.payload.data(), frame.payload.size());
    }
    return true;
}

bool WireCodec::DecodeFrame(const uint8_t* raw, size_t raw_size, WireFrame* frame_out) {
    if (!raw || !frame_out || raw_size < kWireHeaderSize) return false;
    WireHeader hdr;
    if (!DecodeHeader(raw, &hdr)) return false;
    if (raw_size != kWireHeaderSize + hdr.payload_len) return false;
    frame_out->header = hdr;
    frame_out->payload.assign(raw + kWireHeaderSize, raw + kWireHeaderSize + hdr.payload_len);
    return true;
}

// ============================================================================
// InProcessPipeTransport
// ============================================================================

std::pair<std::unique_ptr<InProcessPipeTransport>, std::unique_ptr<InProcessPipeTransport>>
InProcessPipeTransport::CreatePair(size_t max_queue_depth) {
    auto a_to_b = std::make_shared<Channel>();
    auto b_to_a = std::make_shared<Channel>();
    a_to_b->max_queue_depth = max_queue_depth;
    b_to_a->max_queue_depth = max_queue_depth;
    std::unique_ptr<InProcessPipeTransport> ep_a(new InProcessPipeTransport(a_to_b, b_to_a));
    std::unique_ptr<InProcessPipeTransport> ep_b(new InProcessPipeTransport(b_to_a, a_to_b));
    return {std::move(ep_a), std::move(ep_b)};
}

SimErrorCode InProcessPipeTransport::SendFrame(const WireFrame& frame) {
    std::vector<uint8_t> encoded;
    if (!WireCodec::EncodeFrame(frame, &encoded)) {
        return SimErrorCode::kInvalidArgument;
    }
    std::lock_guard<std::mutex> lock(tx_->mu);
    if (tx_->closed) return SimErrorCode::kInvalidState;
    if (tx_->max_queue_depth > 0 && tx_->queue.size() >= tx_->max_queue_depth) {
        return SimErrorCode::kBufferPoolExhausted;
    }
    tx_->queue.push_back(std::move(encoded));
    tx_->cv.notify_one();
    return SimErrorCode::kOk;
}

SimErrorCode InProcessPipeTransport::RecvFrame(WireFrame* frame_out, int timeout_ms) {
    if (!frame_out) return SimErrorCode::kInvalidArgument;
    std::unique_lock<std::mutex> lock(rx_->mu);
    auto pred = [&]() { return !rx_->queue.empty() || rx_->closed; };
    if (timeout_ms < 0) {
        rx_->cv.wait(lock, pred);
    } else if (!rx_->cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), pred)) {
        return SimErrorCode::kDeliveryAckTimeout;
    }
    if (rx_->queue.empty()) {
        return SimErrorCode::kInvalidState;
    }
    std::vector<uint8_t> raw = std::move(rx_->queue.front());
    rx_->queue.pop_front();
    lock.unlock();
    if (!WireCodec::DecodeFrame(raw.data(), raw.size(), frame_out)) {
        return SimErrorCode::kUnsupportedSchemaVersion;
    }
    return SimErrorCode::kOk;
}

void InProcessPipeTransport::Close() {
    if (tx_) {
        std::lock_guard<std::mutex> lock(tx_->mu);
        tx_->closed = true;
        tx_->cv.notify_all();
    }
    if (rx_) {
        std::lock_guard<std::mutex> lock(rx_->mu);
        rx_->closed = true;
        rx_->cv.notify_all();
    }
}

bool InProcessPipeTransport::IsOpen() const {
    if (!tx_ || !rx_) return false;
    std::lock_guard<std::mutex> lock(tx_->mu);
    return !tx_->closed;
}

// ============================================================================
// SocketWireTransport
// ============================================================================

SocketWireTransport::SocketWireTransport(int fd, int send_timeout_ms)
    : fd_(fd), send_timeout_ms_(send_timeout_ms) {
    if (fd_ >= 0) {
        ApplySendTimeoutLocked();
    }
}

void SocketWireTransport::SetSendTimeoutMs(int timeout_ms) {
    std::lock_guard<std::mutex> lock(send_mu_);
    send_timeout_ms_ = timeout_ms;
    if (fd_ >= 0) {
        ApplySendTimeoutLocked();
    }
}

void SocketWireTransport::ApplySendTimeoutLocked() {
    if (fd_ < 0) return;
    struct timeval tv {};
    if (send_timeout_ms_ > 0) {
        tv.tv_sec = send_timeout_ms_ / 1000;
        tv.tv_usec = (send_timeout_ms_ % 1000) * 1000;
    }
    // send_timeout_ms_ <= 0 disables SO_SNDTIMEO (tv={0,0} means no timeout).
    (void)::setsockopt(fd_, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

SimErrorCode SocketWireTransport::WriteAll(const uint8_t* data, size_t len) {
    size_t sent = 0;
    // Aligned with ApplySendTimeoutLocked(): send_timeout_ms_ <= 0 means no timeout.
    const bool has_deadline = (send_timeout_ms_ > 0);
    const auto deadline =
        std::chrono::steady_clock::now() +
        std::chrono::milliseconds(has_deadline ? send_timeout_ms_ : 0);

    bool polled_once = false;
    while (sent < len) {
        int remaining_ms = -1;
        if (has_deadline) {
            auto now = std::chrono::steady_clock::now();
            if (now >= deadline) {
                if (polled_once) return SimErrorCode::kDeliveryAckTimeout;
                remaining_ms = 0;
            } else {
                remaining_ms = static_cast<int>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
                if (remaining_ms <= 0) remaining_ms = 1;
            }
        }
        struct pollfd pfd {};
        pfd.fd = fd_;
        pfd.events = POLLOUT;
        int pr = ::poll(&pfd, 1, remaining_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return SimErrorCode::kInvalidState;
        }
        polled_once = true;
        if (pr == 0) {
            return SimErrorCode::kDeliveryAckTimeout;
        }
        if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0 && (pfd.revents & POLLOUT) == 0) {
            return SimErrorCode::kInvalidState;
        }
        ssize_t n = ::send(fd_, data + sent, len - sent, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            return SimErrorCode::kInvalidState;
        }
        if (n == 0) return SimErrorCode::kInvalidState;
        sent += static_cast<size_t>(n);
    }
    return SimErrorCode::kOk;
}

SimErrorCode SocketWireTransport::ReadExactUntil(uint8_t* data,
                                                 size_t len,
                                                 bool has_deadline,
                                                 std::chrono::steady_clock::time_point deadline) {
    size_t received = 0;
    bool polled_once = false;
    while (received < len) {
        int remaining_ms = -1;
        if (has_deadline) {
            auto now = std::chrono::steady_clock::now();
            if (now >= deadline) {
                if (polled_once) return SimErrorCode::kDeliveryAckTimeout;
                remaining_ms = 0;
            } else {
                remaining_ms = static_cast<int>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
                if (remaining_ms <= 0) remaining_ms = 1;
            }
        }
        struct pollfd pfd {};
        pfd.fd = fd_;
        pfd.events = POLLIN;
        int pr = ::poll(&pfd, 1, remaining_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return SimErrorCode::kInvalidState;
        }
        polled_once = true;
        if (pr == 0) {
            return SimErrorCode::kDeliveryAckTimeout;
        }
        if ((pfd.revents & (POLLERR | POLLNVAL)) != 0 && (pfd.revents & POLLIN) == 0) {
            return SimErrorCode::kInvalidState;
        }
        ssize_t n = ::recv(fd_, data + received, len - received, MSG_DONTWAIT);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            return SimErrorCode::kInvalidState;
        }
        if (n == 0) {
            return SimErrorCode::kInvalidState;  // Peer closed socket.
        }
        received += static_cast<size_t>(n);
    }
    return SimErrorCode::kOk;
}

SimErrorCode SocketWireTransport::WriteFirstChunkWithFds(const uint8_t* data,
                                                         size_t len,
                                                         const std::vector<int>& fds,
                                                         size_t* bytes_sent_out) {
    if (!data || len == 0 || fds.empty() || fds.size() > kMaxScmRightsFds || !bytes_sent_out) {
        return SimErrorCode::kInvalidArgument;
    }
    for (int f : fds) {
        if (f < 0) return SimErrorCode::kInvalidArgument;
    }

    const bool has_deadline = (send_timeout_ms_ > 0);
    const auto deadline =
        std::chrono::steady_clock::now() +
        std::chrono::milliseconds(has_deadline ? send_timeout_ms_ : 0);

    alignas(struct cmsghdr) char cmsg_buf[CMSG_SPACE(sizeof(int) * kMaxScmRightsFds)];
    std::memset(cmsg_buf, 0, sizeof(cmsg_buf));

    struct iovec iov {};
    iov.iov_base = const_cast<uint8_t*>(data);
    iov.iov_len = len;

    struct msghdr msg {};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buf;
    msg.msg_controllen = CMSG_SPACE(fds.size() * sizeof(int));

    struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
    if (!cmsg) return SimErrorCode::kInvalidState;
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = CMSG_LEN(fds.size() * sizeof(int));
    std::memcpy(CMSG_DATA(cmsg), fds.data(), fds.size() * sizeof(int));

    bool polled_once = false;
    while (true) {
        int remaining_ms = -1;
        if (has_deadline) {
            auto now = std::chrono::steady_clock::now();
            if (now >= deadline) {
                if (polled_once) return SimErrorCode::kDeliveryAckTimeout;
                remaining_ms = 0;
            } else {
                remaining_ms = static_cast<int>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
                if (remaining_ms <= 0) remaining_ms = 1;
            }
        }
        struct pollfd pfd {};
        pfd.fd = fd_;
        pfd.events = POLLOUT;
        int pr = ::poll(&pfd, 1, remaining_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return SimErrorCode::kInvalidState;
        }
        polled_once = true;
        if (pr == 0) return SimErrorCode::kDeliveryAckTimeout;
        if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0 && (pfd.revents & POLLOUT) == 0) {
            return SimErrorCode::kInvalidState;
        }
        ssize_t n = ::sendmsg(fd_, &msg, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            return SimErrorCode::kInvalidState;
        }
        if (n == 0) return SimErrorCode::kInvalidState;
        *bytes_sent_out = static_cast<size_t>(n);
        return SimErrorCode::kOk;
    }
}

SimErrorCode SocketWireTransport::ReadExactWithFdsUntil(
    uint8_t* data,
    size_t len,
    std::vector<int>* fds_out,
    bool has_deadline,
    std::chrono::steady_clock::time_point deadline) {
    size_t received = 0;
    bool polled_once = false;
    alignas(struct cmsghdr) char cmsg_buf[CMSG_SPACE(sizeof(int) * kMaxScmRightsFds)];

    while (received < len) {
        int remaining_ms = -1;
        if (has_deadline) {
            auto now = std::chrono::steady_clock::now();
            if (now >= deadline) {
                if (polled_once) return SimErrorCode::kDeliveryAckTimeout;
                remaining_ms = 0;
            } else {
                remaining_ms = static_cast<int>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
                if (remaining_ms <= 0) remaining_ms = 1;
            }
        }
        struct pollfd pfd {};
        pfd.fd = fd_;
        pfd.events = POLLIN;
        int pr = ::poll(&pfd, 1, remaining_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return SimErrorCode::kInvalidState;
        }
        polled_once = true;
        if (pr == 0) {
            return SimErrorCode::kDeliveryAckTimeout;
        }
        if ((pfd.revents & (POLLERR | POLLNVAL)) != 0 && (pfd.revents & POLLIN) == 0) {
            return SimErrorCode::kInvalidState;
        }

        struct iovec iov {};
        iov.iov_base = data + received;
        iov.iov_len = len - received;

        std::memset(cmsg_buf, 0, sizeof(cmsg_buf));
        struct msghdr msg {};
        msg.msg_iov = &iov;
        msg.msg_iovlen = 1;
        msg.msg_control = cmsg_buf;
        msg.msg_controllen = sizeof(cmsg_buf);

        ssize_t n = ::recvmsg(fd_, &msg, MSG_DONTWAIT | MSG_CMSG_CLOEXEC);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            return SimErrorCode::kInvalidState;
        }
        if (n == 0) {
            return SimErrorCode::kInvalidState;
        }

        for (struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg); cmsg != nullptr;
             cmsg = CMSG_NXTHDR(&msg, cmsg)) {
            if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS) {
                const size_t data_len =
                    cmsg->cmsg_len >= CMSG_LEN(0) ? (cmsg->cmsg_len - CMSG_LEN(0)) : 0u;
                const size_t num_fds = data_len / sizeof(int);
                for (size_t i = 0; i < num_fds; ++i) {
                    int rx_fd = -1;
                    std::memcpy(&rx_fd, CMSG_DATA(cmsg) + i * sizeof(int), sizeof(int));
                    if (rx_fd >= 0) {
                        if (fds_out) {
                            fds_out->push_back(rx_fd);
                        } else {
                            ::close(rx_fd);
                        }
                    }
                }
            }
        }
        received += static_cast<size_t>(n);
    }
    return SimErrorCode::kOk;
}

SimErrorCode SocketWireTransport::SendFrame(const WireFrame& frame) {
    std::lock_guard<std::mutex> lock(send_mu_);
    if (fd_ < 0) return SimErrorCode::kInvalidState;
    std::vector<uint8_t> raw;
    if (!WireCodec::EncodeFrame(frame, &raw)) {
        return SimErrorCode::kInvalidArgument;
    }
    return WriteAll(raw.data(), raw.size());
}

SimErrorCode SocketWireTransport::SendFrameWithFds(const WireFrame& frame,
                                                   const std::vector<int>& fds) {
    if (fds.size() > kMaxScmRightsFds) {
        return SimErrorCode::kInvalidArgument;
    }
    std::lock_guard<std::mutex> lock(send_mu_);
    if (fd_ < 0) return SimErrorCode::kInvalidState;
    std::vector<uint8_t> raw;
    if (!WireCodec::EncodeFrame(frame, &raw)) {
        return SimErrorCode::kInvalidArgument;
    }
    if (fds.empty()) {
        return WriteAll(raw.data(), raw.size());
    }
    size_t sent = 0;
    SimErrorCode err = WriteFirstChunkWithFds(raw.data(), raw.size(), fds, &sent);
    if (err != SimErrorCode::kOk) return err;
    if (sent < raw.size()) {
        return WriteAll(raw.data() + sent, raw.size() - sent);
    }
    return SimErrorCode::kOk;
}

SimErrorCode SocketWireTransport::RecvFrame(WireFrame* frame_out, int timeout_ms) {
    if (!frame_out) return SimErrorCode::kInvalidArgument;
    std::lock_guard<std::mutex> lock(recv_mu_);
    if (fd_ < 0) return SimErrorCode::kInvalidState;

    const bool has_deadline = (timeout_ms >= 0);
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(has_deadline ? timeout_ms : 0);

    uint8_t hdr_buf[kWireHeaderSize];
    SimErrorCode err = ReadExactUntil(hdr_buf, kWireHeaderSize, has_deadline, deadline);
    if (err != SimErrorCode::kOk) return err;

    WireHeader hdr;
    if (!WireCodec::DecodeHeader(hdr_buf, &hdr)) {
        return SimErrorCode::kUnsupportedSchemaVersion;
    }
    std::vector<uint8_t> payload(hdr.payload_len);
    if (hdr.payload_len > 0) {
        err = ReadExactUntil(payload.data(), hdr.payload_len, has_deadline, deadline);
        if (err != SimErrorCode::kOk) return err;
    }
    frame_out->header = hdr;
    frame_out->payload = std::move(payload);
    return SimErrorCode::kOk;
}

SimErrorCode SocketWireTransport::RecvFrameWithFds(WireFrame* frame_out,
                                                   std::vector<int>* fds_out,
                                                   int timeout_ms) {
    if (!frame_out) return SimErrorCode::kInvalidArgument;
    if (fds_out) fds_out->clear();
    std::lock_guard<std::mutex> lock(recv_mu_);
    if (fd_ < 0) return SimErrorCode::kInvalidState;

    const bool has_deadline = (timeout_ms >= 0);
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(has_deadline ? timeout_ms : 0);

    std::vector<int> collected_fds;
    auto close_collected = [&]() {
        for (int f : collected_fds) {
            if (f >= 0) ::close(f);
        }
        collected_fds.clear();
    };

    uint8_t hdr_buf[kWireHeaderSize];
    SimErrorCode err =
        ReadExactWithFdsUntil(hdr_buf, kWireHeaderSize, &collected_fds, has_deadline, deadline);
    if (err != SimErrorCode::kOk) {
        close_collected();
        return err;
    }

    WireHeader hdr;
    if (!WireCodec::DecodeHeader(hdr_buf, &hdr)) {
        close_collected();
        return SimErrorCode::kUnsupportedSchemaVersion;
    }
    std::vector<uint8_t> payload(hdr.payload_len);
    if (hdr.payload_len > 0) {
        err = ReadExactWithFdsUntil(payload.data(), hdr.payload_len, &collected_fds, has_deadline,
                                    deadline);
        if (err != SimErrorCode::kOk) {
            close_collected();
            return err;
        }
    }
    frame_out->header = hdr;
    frame_out->payload = std::move(payload);
    if (fds_out) {
        *fds_out = std::move(collected_fds);
    } else {
        close_collected();
    }
    return SimErrorCode::kOk;
}

void SocketWireTransport::Close() {
    if (fd_ >= 0) {
        ::shutdown(fd_, SHUT_RDWR);
        ::close(fd_);
        fd_ = -1;
    }
}

// ============================================================================
// UnixDomainSocketServer / ConnectUnixDomainSocket
// ============================================================================

SimErrorCode UnixDomainSocketServer::Listen(const std::string& socket_path, int backlog) {
    if (socket_path.empty() || socket_path.size() >= sizeof(sockaddr_un::sun_path)) {
        return SimErrorCode::kInvalidArgument;
    }
    Close();

    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return SimErrorCode::kInvalidState;

    ::unlink(socket_path.c_str());
    struct sockaddr_un addr {};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, socket_path.c_str(), sizeof(addr.sun_path) - 1);

    if (::bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return SimErrorCode::kInvalidState;
    }
    if (::listen(fd, backlog) != 0) {
        ::close(fd);
        ::unlink(socket_path.c_str());
        return SimErrorCode::kInvalidState;
    }
    listen_fd_ = fd;
    path_ = socket_path;
    return SimErrorCode::kOk;
}

std::unique_ptr<SocketWireTransport> UnixDomainSocketServer::Accept(int timeout_ms) {
    if (listen_fd_ < 0) return nullptr;
    struct pollfd pfd {};
    pfd.fd = listen_fd_;
    pfd.events = POLLIN;
    int pr = ::poll(&pfd, 1, timeout_ms);
    if (pr <= 0) return nullptr;
    int client_fd = ::accept(listen_fd_, nullptr, nullptr);
    if (client_fd < 0) return nullptr;
    return std::make_unique<SocketWireTransport>(client_fd);
}

void UnixDomainSocketServer::Close() {
    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (!path_.empty()) {
        ::unlink(path_.c_str());
        path_.clear();
    }
}

std::unique_ptr<SocketWireTransport> ConnectUnixDomainSocket(const std::string& socket_path) {
    if (socket_path.empty() || socket_path.size() >= sizeof(sockaddr_un::sun_path)) {
        return nullptr;
    }
    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return nullptr;

    struct sockaddr_un addr {};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, socket_path.c_str(), sizeof(addr.sun_path) - 1);

    if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return nullptr;
    }
    return std::make_unique<SocketWireTransport>(fd);
}

// ============================================================================
// TcpLoopbackServer / ConnectTcpLoopback / ConnectTcp
// ============================================================================

SimErrorCode TcpLoopbackServer::Listen(const std::string& host, uint16_t port, int backlog) {
    return Listen(port, backlog, host);
}

SimErrorCode TcpLoopbackServer::Listen(uint16_t port, int backlog, const std::string& host) {
    Close();
    const std::string bind_host = host.empty() ? "127.0.0.1" : host;
    const std::string port_str = std::to_string(port);

    struct addrinfo hints {};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;

    struct addrinfo* res = nullptr;
    if (::getaddrinfo(bind_host.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) {
        return SimErrorCode::kInvalidArgument;
    }

    int bound_fd = -1;
    uint16_t bound_port = 0;
    for (struct addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
        int fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;

        int reuse = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

        if (::bind(fd, ai->ai_addr, ai->ai_addrlen) != 0 || ::listen(fd, backlog) != 0) {
            ::close(fd);
            continue;
        }

        struct sockaddr_storage ss {};
        socklen_t slen = sizeof(ss);
        if (::getsockname(fd, reinterpret_cast<struct sockaddr*>(&ss), &slen) != 0) {
            ::close(fd);
            continue;
        }
        if (ss.ss_family == AF_INET) {
            bound_port = ntohs(reinterpret_cast<const struct sockaddr_in*>(&ss)->sin_port);
        } else if (ss.ss_family == AF_INET6) {
            bound_port = ntohs(reinterpret_cast<const struct sockaddr_in6*>(&ss)->sin6_port);
        }
        bound_fd = fd;
        break;
    }
    ::freeaddrinfo(res);

    if (bound_fd < 0) {
        return SimErrorCode::kInvalidState;
    }
    listen_fd_ = bound_fd;
    port_ = bound_port;
    host_ = bind_host;
    return SimErrorCode::kOk;
}

std::unique_ptr<SocketWireTransport> TcpLoopbackServer::Accept(int timeout_ms) {
    if (listen_fd_ < 0) return nullptr;
    struct pollfd pfd {};
    pfd.fd = listen_fd_;
    pfd.events = POLLIN;
    int pr = ::poll(&pfd, 1, timeout_ms);
    if (pr <= 0) return nullptr;
    int client_fd = ::accept(listen_fd_, nullptr, nullptr);
    if (client_fd < 0) return nullptr;
    int nodelay = 1;
    ::setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
    return std::make_unique<SocketWireTransport>(client_fd);
}

void TcpLoopbackServer::Close() {
    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    port_ = 0;
    host_.clear();
}

std::unique_ptr<SocketWireTransport> ConnectTcp(const std::string& host,
                                                uint16_t port,
                                                int timeout_ms) {
    if (port == 0) return nullptr;
    const std::string connect_host = host.empty() ? "127.0.0.1" : host;
    const std::string port_str = std::to_string(port);

    struct addrinfo hints {};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;

    struct addrinfo* res = nullptr;
    if (::getaddrinfo(connect_host.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) {
        return nullptr;
    }

    int connected_fd = -1;
    for (struct addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
        int fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;

        int nodelay = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        if (timeout_ms >= 0) {
            int flags = ::fcntl(fd, F_GETFL, 0);
            if (flags >= 0) {
                (void)::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
            }
            int rc = ::connect(fd, ai->ai_addr, ai->ai_addrlen);
            bool ok = (rc == 0);
            if (rc < 0 && errno == EINPROGRESS) {
                struct pollfd pfd {};
                pfd.fd = fd;
                pfd.events = POLLOUT;
                int pr = ::poll(&pfd, 1, timeout_ms);
                if (pr > 0) {
                    int so_err = 0;
                    socklen_t err_len = sizeof(so_err);
                    if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &err_len) == 0 &&
                        so_err == 0) {
                        ok = true;
                    }
                }
            }
            if (!ok) {
                ::close(fd);
                continue;
            }
            if (flags >= 0) {
                (void)::fcntl(fd, F_SETFL, flags);
            }
        } else {
            if (::connect(fd, ai->ai_addr, ai->ai_addrlen) != 0) {
                ::close(fd);
                continue;
            }
        }

        connected_fd = fd;
        break;
    }
    ::freeaddrinfo(res);

    if (connected_fd < 0) return nullptr;
    return std::make_unique<SocketWireTransport>(connected_fd);
}

std::unique_ptr<SocketWireTransport> ConnectTcpLoopback(uint16_t port, const std::string& host) {
    return ConnectTcp(host.empty() ? "127.0.0.1" : host, port);
}

// ============================================================================
// Shared Wire Payload Codecs (Checkpoint, Pacing, External FD, Complete Sensors)
// ============================================================================

std::vector<uint8_t> EncodeCheckpointReq(const WireCheckpointReq& m) {
    ByteWriter w;
    w.WriteU8(m.binary_format ? 1u : 0u);
    return w.TakeBuffer();
}

bool DecodeCheckpointReq(const std::vector<uint8_t>& buf, WireCheckpointReq* out) {
    if (!out) return false;
    *out = WireCheckpointReq{};
    if (buf.empty()) {
        out->binary_format = true;
        return true;
    }
    ByteReader r(buf);
    uint8_t bin = 1;
    if (!r.ReadU8(&bin)) return false;
    out->binary_format = (bin != 0u);
    return true;
}

std::vector<uint8_t> EncodeCheckpointResp(const WireCheckpointResp& m) {
    ByteWriter w;
    w.WriteU32(static_cast<uint32_t>(m.status));
    w.WriteU64(m.run_id);
    w.WriteU64(m.step_index);
    w.WriteRationalTime(m.logical_time);
    w.WriteU8(m.is_binary ? 1u : 0u);
    w.WriteBytes(m.checkpoint_bytes);
    w.WriteString(m.error_message);
    return w.TakeBuffer();
}

bool DecodeCheckpointResp(const std::vector<uint8_t>& buf, WireCheckpointResp* out) {
    if (!out) return false;
    *out = WireCheckpointResp{};
    ByteReader r(buf);
    uint32_t st = 0;
    uint8_t bin = 0;
    if (!r.ReadU32(&st) || !r.ReadU64(&out->run_id) || !r.ReadU64(&out->step_index) ||
        !r.ReadRationalTime(&out->logical_time) || !r.ReadU8(&bin) ||
        !r.ReadBytes(&out->checkpoint_bytes) || !r.ReadString(&out->error_message)) {
        return false;
    }
    out->status = static_cast<SimErrorCode>(st);
    out->is_binary = (bin != 0u);
    return true;
}

std::vector<uint8_t> EncodeRestoreCheckpointReq(const WireRestoreCheckpointReq& m) {
    ByteWriter w;
    w.WriteU8(m.is_binary ? 1u : 0u);
    w.WriteBytes(m.checkpoint_bytes);
    return w.TakeBuffer();
}

bool DecodeRestoreCheckpointReq(const std::vector<uint8_t>& buf, WireRestoreCheckpointReq* out) {
    if (!out) return false;
    *out = WireRestoreCheckpointReq{};
    ByteReader r(buf);
    uint8_t bin = 0;
    if (!r.ReadU8(&bin) || !r.ReadBytes(&out->checkpoint_bytes)) {
        return false;
    }
    out->is_binary = (bin != 0u);
    return true;
}

std::vector<uint8_t> EncodeRestoreCheckpointResp(const WireRestoreCheckpointResp& m) {
    ByteWriter w;
    w.WriteU32(static_cast<uint32_t>(m.status));
    w.WriteU64(m.run_id);
    w.WriteU64(m.step_index);
    w.WriteRationalTime(m.logical_time);
    w.WriteU8(static_cast<uint8_t>(m.lifecycle_state));
    w.WriteString(m.error_message);
    return w.TakeBuffer();
}

bool DecodeRestoreCheckpointResp(const std::vector<uint8_t>& buf, WireRestoreCheckpointResp* out) {
    if (!out) return false;
    *out = WireRestoreCheckpointResp{};
    ByteReader r(buf);
    uint32_t st = 0;
    uint8_t lc = 0;
    if (!r.ReadU32(&st) || !r.ReadU64(&out->run_id) || !r.ReadU64(&out->step_index) ||
        !r.ReadRationalTime(&out->logical_time) || !r.ReadU8(&lc) ||
        !r.ReadString(&out->error_message)) {
        return false;
    }
    out->status = static_cast<SimErrorCode>(st);
    out->lifecycle_state = static_cast<LifecycleState>(lc);
    return true;
}

std::vector<uint8_t> EncodePacingUpdateMsg(const WirePacingUpdateMsg& m) {
    ByteWriter w;
    w.WriteU64(m.run_batch);
    w.WriteU32(m.pacing_version);
    w.WriteU64(m.first_affected_unreleased_group_id);
    w.WriteI64(m.cumulative_offset_ns);
    return w.TakeBuffer();
}

bool DecodePacingUpdateMsg(const std::vector<uint8_t>& buf, WirePacingUpdateMsg* out) {
    if (!out) return false;
    *out = WirePacingUpdateMsg{};
    ByteReader r(buf);
    return r.ReadU64(&out->run_batch) && r.ReadU32(&out->pacing_version) &&
           r.ReadU64(&out->first_affected_unreleased_group_id) &&
           r.ReadI64(&out->cumulative_offset_ns);
}

std::vector<uint8_t> EncodeExternalMemoryFdMsg(const WireExternalMemoryFdMsg& m) {
    ByteWriter w;
    w.WriteString(m.sensor_id);
    w.WriteU32(m.stream_id);
    w.WriteU64(m.sample_id);
    w.WriteU64(m.size_bytes);
    w.WriteU64(m.offset_bytes);
    w.WriteU32(m.width);
    w.WriteU32(m.height);
    w.WriteU32(m.stride_bytes);
    w.WriteU8(static_cast<uint8_t>(m.pixel_format));
    uint8_t flags = 0u;
    if (m.dedicated_allocation) flags |= 0x01u;
    if (m.is_optimal_image) flags |= 0x02u;
    if (m.has_semaphore_fd) flags |= 0x04u;
    if (m.semaphore_is_timeline) flags |= 0x08u;
    w.WriteU8(flags);
    w.WriteU64(m.semaphore_value);
    w.WriteBufferLease(m.lease);
    return w.TakeBuffer();
}

bool DecodeExternalMemoryFdMsg(const std::vector<uint8_t>& buf, WireExternalMemoryFdMsg* out) {
    if (!out) return false;
    *out = WireExternalMemoryFdMsg{};
    ByteReader r(buf);
    uint8_t pf = 0, flags = 0;
    if (!r.ReadString(&out->sensor_id) || !r.ReadU32(&out->stream_id) ||
        !r.ReadU64(&out->sample_id) || !r.ReadU64(&out->size_bytes) ||
        !r.ReadU64(&out->offset_bytes) || !r.ReadU32(&out->width) ||
        !r.ReadU32(&out->height) || !r.ReadU32(&out->stride_bytes) ||
        !r.ReadU8(&pf) || !r.ReadU8(&flags) || !r.ReadU64(&out->semaphore_value) ||
        !r.ReadBufferLease(&out->lease)) {
        return false;
    }
    out->pixel_format = static_cast<PixelFormat>(pf);
    out->dedicated_allocation = (flags & 0x01u) != 0u;
    out->is_optimal_image = (flags & 0x02u) != 0u;
    out->has_semaphore_fd = (flags & 0x04u) != 0u;
    out->semaphore_is_timeline = (flags & 0x08u) != 0u;
    return true;
}

bool DecodeWireImuPayload(const uint8_t* data, size_t size, WireImuPayload* out) {
    if (!data || !out) return false;
    *out = WireImuPayload{};
    ByteReader r(data, size);
    if (!r.ReadU64(&out->run_batch) || !r.ReadU32(&out->stream_id) ||
        !r.ReadU64(&out->sample_id) || !r.ReadU64(&out->sequence) ||
        !r.ReadRationalTime(&out->sample_time_end) || !r.ReadF32(&out->accel_x) ||
        !r.ReadF32(&out->accel_y) || !r.ReadF32(&out->accel_z)) {
        return false;
    }
    if (r.Remaining() >= 12u) {
        if (r.ReadF32(&out->gyro_x) && r.ReadF32(&out->gyro_y) && r.ReadF32(&out->gyro_z)) {
            out->has_gyro = true;
        }
    }
    return true;
}

bool DecodeWireImuPayload(const std::vector<uint8_t>& buf, WireImuPayload* out) {
    return DecodeWireImuPayload(buf.data(), buf.size(), out);
}

bool DecodeWireGnssPayload(const uint8_t* data, size_t size, WireGnssPayload* out) {
    if (!data || !out) return false;
    *out = WireGnssPayload{};
    ByteReader r(data, size);
    if (!r.ReadU64(&out->run_batch) || !r.ReadU32(&out->stream_id) ||
        !r.ReadU64(&out->sample_id) || !r.ReadU64(&out->sequence) ||
        !r.ReadRationalTime(&out->sample_time_end) || !r.ReadF64(&out->lat_deg) ||
        !r.ReadF64(&out->lon_deg) || !r.ReadF64(&out->height_m)) {
        return false;
    }
    if (r.Remaining() >= 14u) {
        uint8_t fix = 0, valid = 0;
        if (r.ReadF32(&out->vel_east_mps) && r.ReadF32(&out->vel_north_mps) &&
            r.ReadF32(&out->vel_up_mps) && r.ReadU8(&fix) && r.ReadU8(&valid)) {
            out->has_velocity_and_fix = true;
            out->fix_status = fix;
            out->valid = (valid != 0u);
        }
    }
    return true;
}

bool DecodeWireGnssPayload(const std::vector<uint8_t>& buf, WireGnssPayload* out) {
    return DecodeWireGnssPayload(buf.data(), buf.size(), out);
}

bool DecodeWireGroundTruthPayload(const uint8_t* data, size_t size, WireGroundTruthPayload* out) {
    if (!data || !out) return false;
    *out = WireGroundTruthPayload{};
    ByteReader r(data, size);
    uint32_t box_count = 0;
    if (!r.ReadU64(&out->run_batch) || !r.ReadU32(&out->stream_id) ||
        !r.ReadU64(&out->sample_id) || !r.ReadU64(&out->sequence) ||
        !r.ReadRationalTime(&out->sample_time_end) || !r.ReadU64(&out->snapshot_id) ||
        !r.ReadU64(&out->state_version) || !r.ReadU32(&out->origin_version) ||
        !r.ReadU32(&box_count) || box_count > 65536u) {
        return false;
    }
    out->boxes.resize(box_count);
    for (uint32_t i = 0; i < box_count; ++i) {
        auto& b = out->boxes[i];
        uint8_t flags = 0;
        if (!r.ReadU32(&b.entity.id) || !r.ReadU32(&b.entity.generation) ||
            !r.ReadString(&b.name) || !r.ReadU32(&b.semantic_class_id) ||
            !r.ReadF32(&b.pos_x) || !r.ReadF32(&b.pos_y) || !r.ReadF32(&b.pos_z) ||
            !r.ReadF32(&b.rot_x) || !r.ReadF32(&b.rot_y) || !r.ReadF32(&b.rot_z) ||
            !r.ReadF32(&b.rot_w) || !r.ReadF32(&b.half_extent_x) ||
            !r.ReadF32(&b.half_extent_y) || !r.ReadF32(&b.half_extent_z) ||
            !r.ReadF32(&b.vel_x) || !r.ReadF32(&b.vel_y) || !r.ReadF32(&b.vel_z) ||
            !r.ReadU8(&flags)) {
            return false;
        }
        b.is_ego = (flags & 0x01u) != 0u;
        b.is_static = (flags & 0x02u) != 0u;
        b.occluded = (flags & 0x04u) != 0u;
    }
    return true;
}

bool DecodeWireGroundTruthPayload(const std::vector<uint8_t>& buf, WireGroundTruthPayload* out) {
    return DecodeWireGroundTruthPayload(buf.data(), buf.size(), out);
}

}  // namespace gs
