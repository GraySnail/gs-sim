#include "interfaces/viz/web_console_server.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

namespace gs {
namespace viz {

namespace {

constexpr size_t kMaxHttpHeaderBytes = 32u * 1024u;
constexpr size_t kMaxHttpBodyBytes = 256u * 1024u;
constexpr size_t kMaxPendingConnections = 64u;

bool SetNonBlocking(int fd) {
    int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags < 0) return false;
    return ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

std::string TrimAscii(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string ToLowerAscii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

std::string StripControlChars(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (c >= 0x20u && c != 0x7Fu) {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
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

bool ParseStrictContentLength(const std::string& value, uint64_t* out) {
    if (value.empty()) return false;
    for (unsigned char c : value) {
        if (!std::isdigit(c)) return false;
    }
    errno = 0;
    char* endptr = nullptr;
    const unsigned long long parsed = std::strtoull(value.c_str(), &endptr, 10);
    if (endptr == value.c_str() || *endptr != '\0') return false;
    if (errno == ERANGE) {
        *out = UINT64_MAX;
        return true;
    }
    *out = static_cast<uint64_t>(parsed);
    return true;
}

bool SendAllFd(int fd, const void* data, size_t len, const std::atomic<bool>* stop_flag = nullptr) {
    const auto* ptr = static_cast<const uint8_t*>(data);
    size_t sent = 0;
    while (sent < len) {
        if (stop_flag && stop_flag->load()) return false;
        const ssize_t n = ::send(fd, ptr + sent, len - sent, MSG_NOSIGNAL);
        if (n > 0) {
            sent += static_cast<size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            pollfd pfd{fd, POLLOUT, 0};
            if (::poll(&pfd, 1, 500) > 0 && (pfd.revents & POLLOUT)) continue;
        }
        return false;
    }
    return true;
}

}  // namespace

std::string WebConsoleServer::SanitizeDownloadFilename(const std::string& path) {
    const size_t slash = path.find_last_of("/\\");
    const std::string raw = (slash == std::string::npos) ? path : path.substr(slash + 1);
    std::string clean;
    clean.reserve(raw.size());
    for (unsigned char c : raw) {
        if (std::isalnum(c) || c == '.' || c == '_' || c == '-') {
            clean.push_back(static_cast<char>(c));
        }
    }
    if (clean.empty() || clean == "." || clean == "..") {
        return "gs_sim_recording.mcap";
    }
    return clean;
}

WebConsoleServer::~WebConsoleServer() {
    Stop();
}

bool WebConsoleServer::Start(uint16_t port, const std::string& bind_address) {
    if (running_.load()) {
        return false;
    }

    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;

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

    if (::pipe(wakeup_pipe_) != 0) {
        ::close(fd);
        return false;
    }
    SetNonBlocking(wakeup_pipe_[0]);
    SetNonBlocking(wakeup_pipe_[1]);

    size_t num_workers = 8;
    {
        std::lock_guard<std::mutex> lk(mu_);
        bound_address_ = ip_str ? std::string(ip_str) : effective_bind;
        num_workers = std::max<size_t>(1u, std::min<size_t>(32u, config_.max_workers));
    }

    listen_fd_ = fd;
    bound_port_.store(ntohs(bound.sin_port));
    stop_requested_.store(false);
    running_.store(true);

    worker_threads_.clear();
    worker_threads_.reserve(num_workers);
    for (size_t i = 0; i < num_workers; ++i) {
        worker_threads_.emplace_back(&WebConsoleServer::WorkerLoop, this);
    }

    server_thread_ = std::thread(&WebConsoleServer::ServerLoop, this);
    return true;
}

void WebConsoleServer::Stop() {
    if (!running_.load() && !server_thread_.joinable() && worker_threads_.empty()) {
        return;
    }

    stop_requested_.store(true);
    WakeupLoop();
    if (server_thread_.joinable()) {
        server_thread_.join();
    }

    {
        std::lock_guard<std::mutex> plk(pool_mu_);
        while (!conn_queue_.empty()) {
            ::close(conn_queue_.front());
            conn_queue_.pop_front();
        }
        for (int active_fd : active_client_fds_) {
            ::shutdown(active_fd, SHUT_RDWR);
        }
    }
    pool_cv_.notify_all();

    for (auto& t : worker_threads_) {
        if (t.joinable()) {
            t.join();
        }
    }
    worker_threads_.clear();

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
    {
        std::lock_guard<std::mutex> lk(mu_);
        bound_address_.clear();
    }
    running_.store(false);
}

std::string WebConsoleServer::BoundAddress() const {
    std::lock_guard<std::mutex> lk(mu_);
    return bound_address_;
}

void WebConsoleServer::SetConfig(const WebConsoleConfig& config) {
    std::lock_guard<std::mutex> lk(mu_);
    config_ = config;
    config_.allowed_origin = StripControlChars(TrimAscii(config_.allowed_origin));
    if (config_.max_workers == 0) config_.max_workers = 8;
}

WebConsoleConfig WebConsoleServer::GetConfig() const {
    std::lock_guard<std::mutex> lk(mu_);
    return config_;
}

void WebConsoleServer::SetAuthToken(const std::string& token) {
    std::lock_guard<std::mutex> lk(mu_);
    config_.auth_token = token;
}

void WebConsoleServer::SetAllowedMcapDir(const std::string& dir) {
    std::lock_guard<std::mutex> lk(mu_);
    config_.allowed_mcap_dir = dir;
}

void WebConsoleServer::SetAllowedOrigin(const std::string& origin) {
    std::lock_guard<std::mutex> lk(mu_);
    config_.allowed_origin = StripControlChars(TrimAscii(origin));
}

void WebConsoleServer::UpdateStatus(const ConsoleStatusSnapshot& snapshot) {
    std::lock_guard<std::mutex> lk(mu_);
    status_ = snapshot;
    if (!snapshot.mcap_path.empty()) {
        mcap_download_path_ = snapshot.mcap_path;
    }
}

ConsoleStatusSnapshot WebConsoleServer::GetStatus() const {
    std::lock_guard<std::mutex> lk(mu_);
    return status_;
}

void WebConsoleServer::SetControlCallback(ConsoleControlCallback cb) {
    std::lock_guard<std::mutex> lk(mu_);
    control_cb_ = std::move(cb);
}

void WebConsoleServer::SetMcapDownloadPath(const std::string& path) {
    std::lock_guard<std::mutex> lk(mu_);
    mcap_download_path_ = path;
    status_.mcap_path = path;
}

void WebConsoleServer::SetMcapDownloadPrepareCallback(McapDownloadPrepareCallback cb) {
    std::lock_guard<std::mutex> lk(mu_);
    mcap_prepare_cb_ = std::move(cb);
}

nlohmann::json WebConsoleServer::StatusToJson(const ConsoleStatusSnapshot& s) {
    return nlohmann::json{
        {"state", s.state},
        {"mode", s.mode},
        {"scene", s.scene},
        {"weather_preset", s.weather_preset},
        {"step_index", s.step_index},
        {"sim_time_s", s.sim_time_s},
        {"fps", s.fps},
        {"ego",
         {
             {"x", s.ego_x},
             {"y", s.ego_y},
             {"z", s.ego_z},
             {"vx", s.ego_vx},
             {"vy", s.ego_vy},
             {"vz", s.ego_vz},
             {"speed_mps", s.speed_mps},
             {"yaw_rad", s.yaw_rad},
             {"steering_rad", s.steering_rad},
             {"throttle", s.throttle},
             {"brake", s.brake},
             {"odometer_m", s.odometer_m},
             {"gear", s.gear},
         }},
        {"wheels",
         {
             {"fl_radps", s.wheel_fl_radps},
             {"fr_radps", s.wheel_fr_radps},
             {"rl_radps", s.wheel_rl_radps},
             {"rr_radps", s.wheel_rr_radps},
             {"abs_active", s.abs_active},
             {"esc_active", s.esc_active},
             {"tcs_active", s.tcs_active},
         }},
        {"timing_ms",
         {
             {"step_total_ms", s.step_total_ms},
             {"physics_ms", s.physics_ms},
             {"render_gpu_ms", s.render_gpu_ms},
             {"sensor_cpu_ms", s.sensor_cpu_ms},
         }},
        {"viz",
         {
             {"ws_port", s.ws_port},
             {"ws_clients", s.ws_clients},
             {"recording_mcap", s.recording_mcap},
             {"mcap_path", s.mcap_path},
             {"mcap_messages", s.mcap_messages},
             {"mcap_bytes", s.mcap_bytes},
         }},
    };
}

void WebConsoleServer::WakeupLoop() {
    if (wakeup_pipe_[1] >= 0) {
        uint8_t byte = 1;
        ssize_t ignored = ::write(wakeup_pipe_[1], &byte, 1);
        (void)ignored;
    }
}

void WebConsoleServer::ServerLoop() {
    while (!stop_requested_.load()) {
        pollfd pfds[2] = {
            {listen_fd_, POLLIN, 0},
            {wakeup_pipe_[0], POLLIN, 0},
        };
        const int ready = ::poll(pfds, 2, 100);
        if (ready < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (ready == 0) continue;

        if (pfds[1].revents & POLLIN) {
            uint8_t drain[32];
            while (::read(wakeup_pipe_[0], drain, sizeof(drain)) > 0) {
            }
        }
        if (pfds[0].revents & POLLIN) {
            while (!stop_requested_.load()) {
                sockaddr_in peer{};
                socklen_t plen = sizeof(peer);
                int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&peer), &plen);
                if (cfd < 0) {
                    if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) break;
                    break;
                }
                timeval tv{};
                tv.tv_sec = 2;
                tv.tv_usec = 0;
                ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
                ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
                int nodelay = 1;
                ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

                bool accepted = false;
                {
                    std::lock_guard<std::mutex> plk(pool_mu_);
                    if (!stop_requested_.load() && conn_queue_.size() < kMaxPendingConnections) {
                        conn_queue_.push_back(cfd);
                        accepted = true;
                    }
                }
                if (accepted) {
                    pool_cv_.notify_one();
                } else {
                    ::close(cfd);
                }
            }
        }
    }
}

void WebConsoleServer::WorkerLoop() {
    while (true) {
        int cfd = -1;
        {
            std::unique_lock<std::mutex> plk(pool_mu_);
            pool_cv_.wait(plk, [&]() {
                return stop_requested_.load() || !conn_queue_.empty();
            });
            if (stop_requested_.load()) {
                break;
            }
            if (conn_queue_.empty()) {
                continue;
            }
            cfd = conn_queue_.front();
            conn_queue_.pop_front();
            active_client_fds_.insert(cfd);
        }

        HandleConnection(cfd);

        {
            std::lock_guard<std::mutex> plk(pool_mu_);
            active_client_fds_.erase(cfd);
        }
        ::close(cfd);
    }
}

std::string WebConsoleServer::BuildCorsHeader(const std::string& request_origin) const {
    std::string allowed;
    {
        std::lock_guard<std::mutex> lk(mu_);
        allowed = config_.allowed_origin;
    }
    if (allowed.empty() || allowed == "*") {
        return {};
    }
    const std::string clean_req = StripControlChars(TrimAscii(request_origin));
    if (clean_req.empty() || clean_req != allowed) {
        return {};
    }
    return "Access-Control-Allow-Origin: " + allowed + "\r\nVary: Origin\r\n";
}

bool WebConsoleServer::IsAuthorized(const std::string& auth_header,
                                    const std::string& token_header) const {
    std::string expected;
    {
        std::lock_guard<std::mutex> lk(mu_);
        expected = config_.auth_token;
    }
    if (expected.empty()) {
        return true;
    }
    if (!token_header.empty() && ConstantTimeEquals(token_header, expected)) {
        return true;
    }
    if (auth_header.size() > 7u) {
        const std::string prefix = ToLowerAscii(auth_header.substr(0, 7));
        if (prefix == "bearer ") {
            const std::string provided = TrimAscii(auth_header.substr(7));
            if (ConstantTimeEquals(provided, expected)) {
                return true;
            }
        }
    }
    return false;
}

bool WebConsoleServer::ValidateAndResolveMcapPath(const std::string& raw_path,
                                                  std::string* resolved_out,
                                                  std::string* error_out) const {
    if (raw_path.empty()) {
        if (resolved_out) resolved_out->clear();
        return true;
    }

    // Reject control chars, CR/LF, quotes, backslashes, and parent traversal universally.
    for (unsigned char c : raw_path) {
        if (c < 0x20u || c == 0x7Fu || c == '"' || c == '\'' || c == '\\') {
            if (error_out) *error_out = "invalid characters in mcap_path";
            return false;
        }
    }
    if (raw_path.find("..") != std::string::npos) {
        if (error_out) *error_out = "path traversal not allowed in mcap_path";
        return false;
    }
    if (raw_path == ".") {
        if (error_out) *error_out = "invalid mcap_path";
        return false;
    }

    auto has_no_symlink_components = [&](const std::filesystem::path& base,
                                         const std::filesystem::path& rel) -> bool {
        if (rel.empty()) {
            if (error_out) *error_out = "invalid mcap_path";
            return false;
        }
        std::filesystem::path cur = base;
        for (const auto& part : rel) {
            const std::string ps = part.string();
            if (ps.empty() || ps == "." || ps == "..") {
                if (error_out) *error_out = "invalid mcap_path component";
                return false;
            }
            cur /= part;
            std::error_code sym_ec;
            const auto st = std::filesystem::symlink_status(cur, sym_ec);
            if (sym_ec && sym_ec != std::errc::no_such_file_or_directory) {
                if (error_out) *error_out = "failed to inspect mcap_path component";
                return false;
            }
            if (std::filesystem::is_symlink(st)) {
                if (error_out) *error_out = "symlinks are not allowed in mcap_path";
                return false;
            }
        }
        return true;
    };

    auto strip_trailing_slashes = [](std::string s) {
        while (s.size() > 1u && s.back() == '/') {
            s.pop_back();
        }
        return s;
    };

    std::string allowed_dir;
    {
        std::lock_guard<std::mutex> lk(mu_);
        allowed_dir = config_.allowed_mcap_dir;
    }

    const bool has_slash = (raw_path.find('/') != std::string::npos);

    if (allowed_dir.empty()) {
        // Without an explicitly configured allowed_mcap_dir, only accept a clean basename.
        if (has_slash) {
            if (error_out) *error_out = "directory separators not allowed in mcap_path";
            return false;
        }
        std::error_code sym_ec;
        const auto st = std::filesystem::symlink_status(raw_path, sym_ec);
        if (sym_ec && sym_ec != std::errc::no_such_file_or_directory) {
            if (error_out) *error_out = "failed to inspect mcap_path";
            return false;
        }
        if (std::filesystem::is_symlink(st)) {
            if (error_out) *error_out = "symlinks are not allowed in mcap_path";
            return false;
        }
        if (resolved_out) *resolved_out = raw_path;
        return true;
    }

    // With allowed_mcap_dir configured, fail CLOSED on any canonicalization error.
    std::error_code ec;
    const std::filesystem::path base_dir = std::filesystem::weakly_canonical(allowed_dir, ec);
    if (ec || base_dir.empty()) {
        if (error_out) *error_out = "failed to canonicalize allowed_mcap_dir";
        return false;
    }

    std::filesystem::path candidate;
    if (!has_slash) {
        candidate = base_dir / raw_path;
    } else if (raw_path.front() == '/') {
        candidate = std::filesystem::path(raw_path);
    } else {
        if (error_out) *error_out = "relative directory paths not allowed in mcap_path";
        return false;
    }

    const std::string base_str = strip_trailing_slashes(base_dir.generic_string());
    const std::string base_prefix = (base_str == "/") ? "/" : (base_str + "/");

    // Walk every component from base_dir (or allowed_dir) down candidate BEFORE canonicalization
    // so symlinks pointing either inside or outside (including dangling symlinks) are rejected.
    if (!has_slash) {
        if (!has_no_symlink_components(base_dir, std::filesystem::path(raw_path))) {
            return false;
        }
    } else {
        const std::filesystem::path cand_norm = candidate.lexically_normal();
        const std::string cand_str = cand_norm.generic_string();
        const std::filesystem::path allowed_norm =
            std::filesystem::path(allowed_dir).lexically_normal();
        const std::string allowed_str = strip_trailing_slashes(allowed_norm.generic_string());
        const std::string allowed_prefix = (allowed_str == "/") ? "/" : (allowed_str + "/");

        if (cand_str.size() > base_prefix.size() &&
            cand_str.compare(0, base_prefix.size(), base_prefix) == 0) {
            if (!has_no_symlink_components(base_dir, cand_norm.lexically_relative(base_dir))) {
                return false;
            }
        } else if (cand_str.size() > allowed_prefix.size() &&
                   cand_str.compare(0, allowed_prefix.size(), allowed_prefix) == 0) {
            if (!has_no_symlink_components(allowed_norm,
                                           cand_norm.lexically_relative(allowed_norm))) {
                return false;
            }
        }
    }

    // Canonicalize candidate and fail CLOSED on any filesystem error (no lexically_normal fallback).
    ec.clear();
    const std::filesystem::path resolved = std::filesystem::weakly_canonical(candidate, ec);
    if (ec || resolved.empty()) {
        if (error_out) *error_out = "failed to canonicalize mcap_path";
        return false;
    }

    const std::string res_str = resolved.generic_string();
    if (res_str.size() <= base_prefix.size() ||
        res_str.compare(0, base_prefix.size(), base_prefix) != 0) {
        if (error_out) *error_out = "mcap_path is outside allowed_mcap_dir";
        return false;
    }

    // Re-verify every component from canonical base_dir down to resolved leaf (catches dangling
    // symlinks not expanded by weakly_canonical).
    if (!has_no_symlink_components(base_dir, resolved.lexically_relative(base_dir))) {
        return false;
    }

    const std::string fname = resolved.filename().string();
    if (fname.empty() || fname == "." || fname == "..") {
        if (error_out) *error_out = "invalid mcap_path filename";
        return false;
    }

    if (resolved_out) *resolved_out = resolved.string();
    return true;
}

void WebConsoleServer::HandleConnection(int client_fd) {
    std::string raw;
    raw.reserve(4096);
    char buf[4096];

    size_t hdr_end = std::string::npos;
    size_t content_length = 0;
    bool has_content_length = false;
    std::string request_origin;
    std::string auth_header;
    std::string token_header;

    while (!stop_requested_.load()) {
        const ssize_t n = ::recv(client_fd, buf, sizeof(buf), 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            break;
        }
        raw.append(buf, static_cast<size_t>(n));

        if (hdr_end == std::string::npos) {
            hdr_end = raw.find("\r\n\r\n");
            if (hdr_end == std::string::npos) {
                if (raw.size() > kMaxHttpHeaderBytes) {
                    SendHttpString(client_fd, 431, "Request Header Fields Too Large",
                                   "application/json",
                                   R"({"ok":false,"error":"request headers too large"})");
                    return;
                }
                continue;
            }
            if (hdr_end > kMaxHttpHeaderBytes) {
                SendHttpString(client_fd, 431, "Request Header Fields Too Large",
                               "application/json",
                               R"({"ok":false,"error":"request headers too large"})");
                return;
            }

            std::istringstream hss(raw.substr(0, hdr_end));
            std::string line;
            std::getline(hss, line);  // skip request line
            while (std::getline(hss, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                const size_t colon = line.find(':');
                if (colon == std::string::npos) continue;
                const std::string hname = ToLowerAscii(TrimAscii(line.substr(0, colon)));
                const std::string hval = TrimAscii(line.substr(colon + 1));
                if (hname == "content-length") {
                    uint64_t parsed_cl = 0;
                    if (!ParseStrictContentLength(hval, &parsed_cl)) {
                        SendHttpString(client_fd, 400, "Bad Request", "application/json",
                                       R"({"ok":false,"error":"invalid Content-Length header"})");
                        return;
                    }
                    if (parsed_cl > kMaxHttpBodyBytes) {
                        SendHttpString(client_fd, 413, "Payload Too Large", "application/json",
                                       R"({"ok":false,"error":"payload exceeds 256 KB limit"})");
                        return;
                    }
                    if (has_content_length && content_length != static_cast<size_t>(parsed_cl)) {
                        SendHttpString(client_fd, 400, "Bad Request", "application/json",
                                       R"({"ok":false,"error":"conflicting Content-Length headers"})");
                        return;
                    }
                    has_content_length = true;
                    content_length = static_cast<size_t>(parsed_cl);
                } else if (hname == "origin") {
                    request_origin = hval;
                } else if (hname == "authorization") {
                    auth_header = hval;
                } else if (hname == "x-gs-sim-token") {
                    token_header = hval;
                }
            }
        }

        if (hdr_end != std::string::npos) {
            const size_t body_have = raw.size() - (hdr_end + 4u);
            if (body_have > kMaxHttpBodyBytes) {
                SendHttpString(client_fd, 413, "Payload Too Large", "application/json",
                               R"({"ok":false,"error":"payload exceeds 256 KB limit"})");
                return;
            }
            if (body_have >= content_length) {
                break;
            }
        }
    }

    if (hdr_end == std::string::npos) {
        SendHttpString(client_fd, 400, "Bad Request", "application/json",
                       R"({"ok":false,"error":"malformed HTTP request"})");
        return;
    }

    const std::string cors_header = BuildCorsHeader(request_origin);

    if (raw.size() - (hdr_end + 4u) < content_length) {
        SendHttpString(client_fd, 400, "Bad Request", "application/json",
                       R"({"ok":false,"error":"incomplete HTTP request body"})", cors_header);
        return;
    }

    std::istringstream req_stream(raw.substr(0, hdr_end));
    std::string req_line;
    if (!std::getline(req_stream, req_line)) {
        SendHttpString(client_fd, 400, "Bad Request", "application/json",
                       R"({"ok":false,"error":"empty request line"})", cors_header);
        return;
    }
    if (!req_line.empty() && req_line.back() == '\r') req_line.pop_back();

    std::istringstream rl(req_line);
    std::string method, target;
    rl >> method >> target;

    // Strip query string if present
    const size_t qpos = target.find('?');
    if (qpos != std::string::npos) {
        target = target.substr(0, qpos);
    }

    const std::string body = raw.substr(hdr_end + 4u, content_length);

    if (method == "OPTIONS") {
        SendHttpString(client_fd, 204, "No Content", "text/plain", "",
                       cors_header +
                           "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                           "Access-Control-Allow-Headers: Content-Type, Authorization, X-GS-Sim-Token\r\n");
        return;
    }

    if (method == "GET" && (target == "/" || target == "/index.html")) {
        SendHttpString(client_fd, 200, "OK", "text/html; charset=utf-8", ConsoleHtmlPage(),
                       cors_header);
        return;
    }

    if (target.rfind("/api/", 0) == 0 && !IsAuthorized(auth_header, token_header)) {
        SendHttpString(client_fd, 401, "Unauthorized", "application/json",
                       R"({"ok":false,"error":"unauthorized"})",
                       cors_header + "WWW-Authenticate: Bearer realm=\"gs-sim\"\r\n");
        return;
    }

    if (method == "GET" && target == "/api/status") {
        ConsoleStatusSnapshot snap;
        {
            std::lock_guard<std::mutex> lk(mu_);
            snap = status_;
        }
        SendHttpString(client_fd, 200, "OK", "application/json; charset=utf-8",
                       StatusToJson(snap).dump(), cors_header);
        return;
    }

    if (method == "GET" && target == "/api/mcap") {
        HandleGetMcap(client_fd, cors_header);
        return;
    }

    if (method == "POST" && target == "/api/control") {
        nlohmann::json j;
        try {
            j = nlohmann::json::parse(body);
        } catch (...) {
            SendHttpString(client_fd, 400, "Bad Request", "application/json",
                           R"({"ok":false,"error":"invalid JSON body"})", cors_header);
            return;
        }
        if (!j.is_object() || !j.contains("action") || !j["action"].is_string()) {
            SendHttpString(client_fd, 400, "Bad Request", "application/json",
                           R"({"ok":false,"error":"missing string field 'action'"})", cors_header);
            return;
        }

        ConsoleControlRequest creq{};
        creq.action = j["action"].get<std::string>();
        if (j.contains("preset") && j["preset"].is_string()) {
            creq.preset = j["preset"].get<std::string>();
        }
        if (j.contains("mcap_path") && !j["mcap_path"].is_null()) {
            if (!j["mcap_path"].is_string()) {
                SendHttpString(client_fd, 400, "Bad Request", "application/json",
                               R"({"ok":false,"error":"field 'mcap_path' must be a string"})",
                               cors_header);
                return;
            }
            const std::string raw_mcap = j["mcap_path"].get<std::string>();
            std::string resolved_mcap;
            std::string path_err;
            if (!ValidateAndResolveMcapPath(raw_mcap, &resolved_mcap, &path_err)) {
                const nlohmann::json err_out = {{"ok", false}, {"error", path_err}};
                SendHttpString(client_fd, 400, "Bad Request", "application/json; charset=utf-8",
                               err_out.dump(), cors_header);
                return;
            }
            creq.mcap_path = resolved_mcap;
        }
        creq.raw_json = j;

        ConsoleControlCallback cb;
        {
            std::lock_guard<std::mutex> lk(mu_);
            cb = control_cb_;
        }
        if (!cb) {
            SendHttpString(client_fd, 503, "Service Unavailable", "application/json",
                           R"({"ok":false,"error":"no control callback registered"})", cors_header);
            return;
        }

        const ConsoleControlResponse cresp = cb(creq);
        nlohmann::json out = {
            {"ok", cresp.ok},
            {"action", creq.action},
            {"message", cresp.message},
        };
        if (cresp.extra.is_object()) {
            for (auto it = cresp.extra.begin(); it != cresp.extra.end(); ++it) {
                out[it.key()] = it.value();
            }
        }
        SendHttpString(client_fd, cresp.ok ? 200 : 400, cresp.ok ? "OK" : "Bad Request",
                       "application/json; charset=utf-8", out.dump(), cors_header);
        return;
    }

    SendHttpString(client_fd, 404, "Not Found", "application/json",
                   R"({"ok":false,"error":"route not found"})", cors_header);
}

void WebConsoleServer::HandleGetMcap(int fd, const std::string& cors_header) {
    std::string path;
    bool recording_active = false;
    McapDownloadPrepareCallback prepare_cb;
    {
        std::lock_guard<std::mutex> lk(mu_);
        path = mcap_download_path_;
        recording_active = status_.recording_mcap;
        prepare_cb = mcap_prepare_cb_;
    }

    if (prepare_cb) {
        std::string prepared_path = path;
        std::string prep_err;
        if (!prepare_cb(&prepared_path, &prep_err)) {
            const nlohmann::json err_out = {
                {"ok", false},
                {"error", prep_err.empty() ? "MCAP recording not ready for download" : prep_err},
            };
            SendHttpString(fd, 409, "Conflict", "application/json; charset=utf-8", err_out.dump(),
                           cors_header);
            return;
        }
        path = prepared_path;
    } else if (recording_active) {
        SendHttpString(
            fd, 409, "Conflict", "application/json",
            R"({"ok":false,"error":"MCAP recording is active; stop recording before downloading"})",
            cors_header);
        return;
    }

    if (path.empty()) {
        SendHttpString(fd, 404, "Not Found", "application/json",
                       R"({"ok":false,"error":"no MCAP recording configured"})", cors_header);
        return;
    }

    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        SendHttpString(fd, 404, "Not Found", "application/json",
                       R"({"ok":false,"error":"MCAP file not found on disk"})", cors_header);
        return;
    }
    const std::streamoff sz = in.tellg();
    if (sz < 0) {
        SendHttpString(fd, 500, "Internal Server Error", "application/json",
                       R"({"ok":false,"error":"failed to size MCAP file"})", cors_header);
        return;
    }

    std::ostringstream hdr;
    hdr << "HTTP/1.1 200 OK\r\n"
        << "Content-Type: application/vnd.mcap\r\n"
        << "Content-Disposition: attachment; filename=\"" << SanitizeDownloadFilename(path)
        << "\"\r\n"
        << "Content-Length: " << sz << "\r\n"
        << cors_header
        << "Cache-Control: no-store\r\n"
        << "Connection: close\r\n\r\n";
    const std::string header_str = hdr.str();
    if (!SendAllFd(fd, header_str.data(), header_str.size(), &stop_requested_)) {
        return;
    }

    in.seekg(0, std::ios::beg);
    std::vector<char> chunk(64u * 1024u);
    uint64_t remaining = static_cast<uint64_t>(sz);
    while (remaining > 0 && in.good() && !stop_requested_.load()) {
        const size_t want = static_cast<size_t>(
            std::min<uint64_t>(remaining, static_cast<uint64_t>(chunk.size())));
        in.read(chunk.data(), static_cast<std::streamsize>(want));
        const std::streamsize got = in.gcount();
        if (got <= 0) break;
        if (!SendAllFd(fd, chunk.data(), static_cast<size_t>(got), &stop_requested_)) {
            break;
        }
        remaining -= static_cast<uint64_t>(got);
    }
}

void WebConsoleServer::SendHttpResponse(int fd,
                                        int status_code,
                                        const std::string& status_text,
                                        const std::string& content_type,
                                        const void* body,
                                        size_t body_len,
                                        const std::string& extra_headers) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body_len << "\r\n"
        << "Cache-Control: no-store\r\n"
        << extra_headers
        << "Connection: close\r\n\r\n";
    const std::string hdr = oss.str();
    if (!SendAllFd(fd, hdr.data(), hdr.size(), &stop_requested_)) return;
    if (body_len > 0 && body != nullptr) {
        SendAllFd(fd, body, body_len, &stop_requested_);
    }
}

void WebConsoleServer::SendHttpString(int fd,
                                      int status_code,
                                      const std::string& status_text,
                                      const std::string& content_type,
                                      const std::string& body,
                                      const std::string& extra_headers) {
    SendHttpResponse(fd, status_code, status_text, content_type,
                     body.data(), body.size(), extra_headers);
}

const std::string& WebConsoleServer::ConsoleHtmlPage() {
    static const std::string kHtml = R"html(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GS-Sim Control Console</title>
<style>
:root {
  --bg: #0b0f17;
  --panel: #131a27;
  --panel-alt: #182234;
  --border: #24324a;
  --text: #e6edf7;
  --muted: #8ea0bc;
  --accent: #38bdf8;
  --ok: #22c55e;
  --warn: #f59e0b;
  --danger: #ef4444;
  --purple: #a78bfa;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.45;
}
.header {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 16px 24px;
  background: var(--panel);
  border-bottom: 1px solid var(--border);
}
.brand { display: flex; align-items: center; gap: 12px; }
.brand h1 { margin: 0; font-size: 18px; letter-spacing: 0.4px; }
.pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 600;
  background: var(--panel-alt);
  border: 1px solid var(--border);
}
.pill.running { color: var(--ok); border-color: rgba(34,197,94,.45); }
.pill.paused  { color: var(--warn); border-color: rgba(245,158,11,.45); }
.pill.stopped { color: var(--danger); border-color: rgba(239,68,68,.45); }
.dot { width: 8px; height: 8px; border-radius: 50%; background: currentColor; }
.stats-strip { display: flex; flex-wrap: wrap; gap: 16px; font-size: 13px; color: var(--muted); }
.stats-strip b { color: var(--text); font-variant-numeric: tabular-nums; }
.container {
  max-width: 1280px;
  margin: 0 auto;
  padding: 20px 24px 36px;
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
  gap: 16px;
}
.card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 18px;
}
.card.wide { grid-column: 1 / -1; }
.card h2 {
  margin: 0 0 14px;
  font-size: 14px;
  text-transform: uppercase;
  letter-spacing: 0.8px;
  color: var(--muted);
}
.btn-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
button, select, a.btn {
  background: var(--panel-alt);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 8px 14px;
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
  text-decoration: none;
  transition: background .15s, border-color .15s;
}
button:hover, a.btn:hover { background: #1e2c44; border-color: var(--accent); }
button.primary { background: #0ea5e9; border-color: #38bdf8; color: #05131f; }
button.primary:hover { background: #38bdf8; }
button.rec-on { background: rgba(239,68,68,.18); border-color: var(--danger); color: #fca5a5; }
.kv-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
}
.kv {
  background: var(--panel-alt);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 10px 12px;
}
.kv .k { font-size: 11px; color: var(--muted); text-transform: uppercase; }
.kv .v { font-size: 18px; font-weight: 700; font-variant-numeric: tabular-nums; margin-top: 2px; }
.wheel-grid {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 8px;
  margin-top: 10px;
}
.flags { display: flex; gap: 8px; margin-top: 12px; }
.flag {
  padding: 4px 10px;
  border-radius: 6px;
  font-size: 12px;
  font-weight: 700;
  background: var(--panel-alt);
  color: var(--muted);
  border: 1px solid var(--border);
}
.flag.active { background: rgba(245,158,11,.2); color: var(--warn); border-color: var(--warn); }
.bar-row { margin-bottom: 10px; }
.bar-head { display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 4px; color: var(--muted); }
.bar-head b { color: var(--text); font-variant-numeric: tabular-nums; }
.bar-track { height: 8px; border-radius: 999px; background: var(--panel-alt); overflow: hidden; }
.bar-fill { height: 100%; border-radius: 999px; transition: width .2s; }
.url-box {
  display: flex;
  gap: 8px;
  margin: 10px 0;
}
.url-box input {
  flex: 1;
  background: #0a0f18;
  color: var(--accent);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 9px 12px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 13px;
}
.hint { font-size: 12px; color: var(--muted); margin: 6px 0 0; }
.toast {
  margin-top: 10px;
  font-size: 12px;
  color: var(--accent);
  min-height: 18px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}
</style>
</head>
<body>
<div class="header">
  <div class="brand">
    <h1>GS-Sim Control Console</h1>
    <span id="statePill" class="pill"><span class="dot"></span><span id="stateText">Idle</span></span>
    <span class="pill" id="modeBadge">mode: --</span>
  </div>
  <div class="stats-strip">
    <span>SimTime: <b id="simTime">0.000 s</b></span>
    <span>Step: <b id="stepIdx">0</b></span>
    <span>FPS: <b id="fpsVal">0.0</b></span>
    <span>WS Clients: <b id="wsClients">0</b></span>
  </div>
</div>

<div class="container">
  <div class="card wide">
    <h2>Simulation Controls &amp; Weather</h2>
    <div class="btn-row">
      <button class="primary" onclick="sendCtrl({action:'play'})">Play</button>
      <button onclick="sendCtrl({action:'pause'})">Pause</button>
      <button onclick="sendCtrl({action:'step'})">Single Step</button>
      <button onclick="sendCtrl({action:'reset'})">Reset</button>
      <label style="font-size:12px;color:var(--muted);margin-left:8px;">Weather:</label>
      <select id="presetSelect" onchange="sendCtrl({action:'set_preset', preset:this.value})">
        <option value="day">day</option>
        <option value="wet">wet</option>
        <option value="sunset">sunset</option>
        <option value="night">night</option>
      </select>
      <button id="recBtn" onclick="toggleRecord()">Start MCAP Recording</button>
      <a class="btn" href="/api/mcap" download>Download Latest MCAP</a>
    </div>
    <div class="toast" id="toastLog">Ready.</div>
  </div>

  <div class="card">
    <h2>Ego Kinematics &amp; Chassis</h2>
    <div class="kv-grid">
      <div class="kv"><div class="k">Speed</div><div class="v" id="egoSpeed">0.0 m/s</div></div>
      <div class="kv"><div class="k">Gear / Odometer</div><div class="v" id="egoGearOdo">D / 0.0 m</div></div>
      <div class="kv"><div class="k">Position (X, Y)</div><div class="v" id="egoPos">0.0, 0.0</div></div>
      <div class="kv"><div class="k">Steering / Pedal</div><div class="v" id="egoCtrl">0.00 rad</div></div>
    </div>
    <div class="wheel-grid">
      <div class="kv"><div class="k">Wheel FL (rad/s)</div><div class="v" id="wFL">0.0</div></div>
      <div class="kv"><div class="k">Wheel FR (rad/s)</div><div class="v" id="wFR">0.0</div></div>
      <div class="kv"><div class="k">Wheel RL (rad/s)</div><div class="v" id="wRL">0.0</div></div>
      <div class="kv"><div class="k">Wheel RR (rad/s)</div><div class="v" id="wRR">0.0</div></div>
    </div>
    <div class="flags">
      <span class="flag" id="flagAbs">ABS</span>
      <span class="flag" id="flagEsc">ESC</span>
      <span class="flag" id="flagTcs">TCS</span>
    </div>
  </div>

  <div class="card">
    <h2>Frame Timing (GPU / CPU)</h2>
    <div class="bar-row">
      <div class="bar-head"><span>Step Total</span><b id="tTotal">0.00 ms</b></div>
      <div class="bar-track"><div class="bar-fill" id="bTotal" style="width:0%;background:var(--accent);"></div></div>
    </div>
    <div class="bar-row">
      <div class="bar-head"><span>Physics</span><b id="tPhys">0.00 ms</b></div>
      <div class="bar-track"><div class="bar-fill" id="bPhys" style="width:0%;background:var(--ok);"></div></div>
    </div>
    <div class="bar-row">
      <div class="bar-head"><span>Render GPU</span><b id="tGpu">0.00 ms</b></div>
      <div class="bar-track"><div class="bar-fill" id="bGpu" style="width:0%;background:var(--purple);"></div></div>
    </div>
    <div class="bar-row">
      <div class="bar-head"><span>Sensors CPU</span><b id="tCpu">0.00 ms</b></div>
      <div class="bar-track"><div class="bar-fill" id="bCpu" style="width:0%;background:var(--warn);"></div></div>
    </div>
  </div>

  <div class="card">
    <h2>Lichtblick / Foxglove Live Stream &amp; MCAP</h2>
    <div class="url-box">
      <input id="wsUrl" type="text" readonly value="ws://127.0.0.1:8765">
      <button onclick="copyWsUrl()">Copy URL</button>
    </div>
    <p class="hint">
      Open <b>Lichtblick</b> (or Foxglove Studio) &rarr; <i>Open connection</i> &rarr; <i>Foxglove WebSocket</i>
      and paste the URL above for live 3D LiDAR, camera, TF, bounding boxes &amp; telemetry (zero ROS 2 required).
    </p>
    <p class="hint" id="mcapInfo">MCAP: idle</p>
  </div>
</div>

<script>
let isRecording = false;

async function sendCtrl(payload) {
  try {
    const r = await fetch('/api/control', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload)
    });
    const j = await r.json();
    document.getElementById('toastLog').textContent =
      (j.ok ? '[OK] ' : '[ERR] ') + (j.action || payload.action) + ': ' + (j.message || j.error || '');
    pollStatus();
  } catch (e) {
    document.getElementById('toastLog').textContent = '[ERR] ' + e;
  }
}

function toggleRecord() {
  sendCtrl({action: isRecording ? 'stop_record' : 'start_record'});
}

function copyWsUrl() {
  const el = document.getElementById('wsUrl');
  el.select();
  if (navigator.clipboard) navigator.clipboard.writeText(el.value).catch(() => {});
  document.getElementById('toastLog').textContent = '[OK] Copied ' + el.value;
}

function setBar(id, ms, maxMs) {
  const pct = Math.max(0, Math.min(100, (ms / maxMs) * 100));
  document.getElementById(id).style.width = pct.toFixed(1) + '%';
}

async function pollStatus() {
  try {
    const r = await fetch('/api/status');
    if (!r.ok) return;
    const s = await r.json();

    const pill = document.getElementById('statePill');
    const st = (s.state || 'Idle');
    document.getElementById('stateText').textContent = st;
    pill.className = 'pill ' + st.toLowerCase();
    document.getElementById('modeBadge').textContent = 'mode: ' + (s.mode || '--');

    document.getElementById('simTime').textContent = (s.sim_time_s || 0).toFixed(3) + ' s';
    document.getElementById('stepIdx').textContent = s.step_index || 0;
    document.getElementById('fpsVal').textContent = (s.fps || 0).toFixed(1);
    document.getElementById('wsClients').textContent = (s.viz && s.viz.ws_clients) || 0;

    const presetSel = document.getElementById('presetSelect');
    if (s.weather_preset && presetSel.value !== s.weather_preset) {
      presetSel.value = s.weather_preset;
    }

    const e = s.ego || {};
    const kmh = (e.speed_mps || 0) * 3.6;
    document.getElementById('egoSpeed').textContent = (e.speed_mps || 0).toFixed(2) + ' m/s (' + kmh.toFixed(1) + ' km/h)';
    document.getElementById('egoGearOdo').textContent = (e.gear || 'D') + ' / ' + (e.odometer_m || 0).toFixed(1) + ' m';
    document.getElementById('egoPos').textContent = (e.x || 0).toFixed(2) + ', ' + (e.y || 0).toFixed(2);
    document.getElementById('egoCtrl').textContent =
      (e.steering_rad || 0).toFixed(3) + ' rad | T:' + (e.throttle || 0).toFixed(2) + ' B:' + (e.brake || 0).toFixed(2);

    const w = s.wheels || {};
    document.getElementById('wFL').textContent = (w.fl_radps || 0).toFixed(1);
    document.getElementById('wFR').textContent = (w.fr_radps || 0).toFixed(1);
    document.getElementById('wRL').textContent = (w.rl_radps || 0).toFixed(1);
    document.getElementById('wRR').textContent = (w.rr_radps || 0).toFixed(1);
    document.getElementById('flagAbs').className = 'flag' + (w.abs_active ? ' active' : '');
    document.getElementById('flagEsc').className = 'flag' + (w.esc_active ? ' active' : '');
    document.getElementById('flagTcs').className = 'flag' + (w.tcs_active ? ' active' : '');

    const t = s.timing_ms || {};
    const maxMs = Math.max(33.3, t.step_total_ms || 33.3);
    document.getElementById('tTotal').textContent = (t.step_total_ms || 0).toFixed(2) + ' ms';
    document.getElementById('tPhys').textContent = (t.physics_ms || 0).toFixed(2) + ' ms';
    document.getElementById('tGpu').textContent = (t.render_gpu_ms || 0).toFixed(2) + ' ms';
    document.getElementById('tCpu').textContent = (t.sensor_cpu_ms || 0).toFixed(2) + ' ms';
    setBar('bTotal', t.step_total_ms || 0, maxMs);
    setBar('bPhys', t.physics_ms || 0, maxMs);
    setBar('bGpu', t.render_gpu_ms || 0, maxMs);
    setBar('bCpu', t.sensor_cpu_ms || 0, maxMs);

    const v = s.viz || {};
    const host = window.location.hostname || '127.0.0.1';
    document.getElementById('wsUrl').value = 'ws://' + host + ':' + (v.ws_port || 8765);
    isRecording = !!v.recording_mcap;
    const recBtn = document.getElementById('recBtn');
    recBtn.textContent = isRecording ? 'Stop MCAP Recording' : 'Start MCAP Recording';
    recBtn.className = isRecording ? 'rec-on' : '';
    document.getElementById('mcapInfo').textContent =
      'MCAP: ' + (isRecording ? 'RECORDING ' : 'ready ') +
      (v.mcap_path || '(none)') + ' | msgs=' + (v.mcap_messages || 0) +
      ' | bytes=' + (v.mcap_bytes || 0);
  } catch (_) {}
}

pollStatus();
setInterval(pollStatus, 250);
</script>
</body>
</html>
)html";
    return kHtml;
}

}  // namespace viz
}  // namespace gs
