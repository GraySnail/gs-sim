#include "interfaces/viz/web_console_server.hpp"

#include <arpa/inet.h>
#include <cerrno>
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
#include <fstream>
#include <sstream>
#include <vector>

namespace gs {
namespace viz {

namespace {

constexpr size_t kMaxHttpRequestBytes = 256u * 1024u;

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

bool SendAllFd(int fd, const void* data, size_t len) {
    const auto* ptr = static_cast<const uint8_t*>(data);
    size_t sent = 0;
    while (sent < len) {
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

std::string BaseFilename(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    if (slash == std::string::npos) return path.empty() ? "gs_sim_recording.mcap" : path;
    std::string name = path.substr(slash + 1);
    return name.empty() ? "gs_sim_recording.mcap" : name;
}

}  // namespace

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

    server_thread_ = std::thread(&WebConsoleServer::ServerLoop, this);
    return true;
}

void WebConsoleServer::Stop() {
    if (!running_.load() && !server_thread_.joinable()) {
        return;
    }

    stop_requested_.store(true);
    WakeupLoop();
    if (server_thread_.joinable()) {
        server_thread_.join();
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

                HandleConnection(cfd);
                ::close(cfd);
            }
        }
    }
}

void WebConsoleServer::HandleConnection(int client_fd) {
    std::string raw;
    raw.reserve(4096);
    char buf[4096];

    size_t hdr_end = std::string::npos;
    size_t content_length = 0;

    while (raw.size() < kMaxHttpRequestBytes) {
        const ssize_t n = ::recv(client_fd, buf, sizeof(buf), 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            break;
        }
        raw.append(buf, static_cast<size_t>(n));
        if (hdr_end == std::string::npos) {
            hdr_end = raw.find("\r\n\r\n");
            if (hdr_end != std::string::npos) {
                std::istringstream hss(raw.substr(0, hdr_end));
                std::string line;
                std::getline(hss, line);  // skip request line
                while (std::getline(hss, line)) {
                    if (!line.empty() && line.back() == '\r') line.pop_back();
                    const size_t colon = line.find(':');
                    if (colon == std::string::npos) continue;
                    if (ToLowerAscii(TrimAscii(line.substr(0, colon))) == "content-length") {
                        const std::string v = TrimAscii(line.substr(colon + 1));
                        long cl = std::strtol(v.c_str(), nullptr, 10);
                        if (cl > 0 && static_cast<size_t>(cl) <= kMaxHttpRequestBytes) {
                            content_length = static_cast<size_t>(cl);
                        }
                    }
                }
            }
        }
        if (hdr_end != std::string::npos) {
            const size_t body_have = raw.size() - (hdr_end + 4u);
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

    std::istringstream req_stream(raw.substr(0, hdr_end));
    std::string req_line;
    if (!std::getline(req_stream, req_line)) {
        SendHttpString(client_fd, 400, "Bad Request", "application/json",
                       R"({"ok":false,"error":"empty request line"})");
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

    const std::string body =
        (raw.size() >= hdr_end + 4u + content_length)
            ? raw.substr(hdr_end + 4u, content_length)
            : raw.substr(hdr_end + 4u);

    if (method == "OPTIONS") {
        SendHttpString(client_fd, 204, "No Content", "text/plain", "",
                       "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                       "Access-Control-Allow-Headers: Content-Type\r\n");
        return;
    }

    if (method == "GET" && (target == "/" || target == "/index.html")) {
        SendHttpString(client_fd, 200, "OK", "text/html; charset=utf-8", ConsoleHtmlPage());
        return;
    }

    if (method == "GET" && target == "/api/status") {
        ConsoleStatusSnapshot snap;
        {
            std::lock_guard<std::mutex> lk(mu_);
            snap = status_;
        }
        SendHttpString(client_fd, 200, "OK", "application/json; charset=utf-8",
                       StatusToJson(snap).dump());
        return;
    }

    if (method == "GET" && target == "/api/mcap") {
        HandleGetMcap(client_fd);
        return;
    }

    if (method == "POST" && target == "/api/control") {
        nlohmann::json j;
        try {
            j = nlohmann::json::parse(body);
        } catch (...) {
            SendHttpString(client_fd, 400, "Bad Request", "application/json",
                           R"({"ok":false,"error":"invalid JSON body"})");
            return;
        }
        if (!j.is_object() || !j.contains("action") || !j["action"].is_string()) {
            SendHttpString(client_fd, 400, "Bad Request", "application/json",
                           R"({"ok":false,"error":"missing string field 'action'"})");
            return;
        }

        ConsoleControlRequest creq{};
        creq.action = j["action"].get<std::string>();
        if (j.contains("preset") && j["preset"].is_string()) {
            creq.preset = j["preset"].get<std::string>();
        }
        if (j.contains("mcap_path") && j["mcap_path"].is_string()) {
            creq.mcap_path = j["mcap_path"].get<std::string>();
        }
        creq.raw_json = j;

        ConsoleControlCallback cb;
        {
            std::lock_guard<std::mutex> lk(mu_);
            cb = control_cb_;
        }
        if (!cb) {
            SendHttpString(client_fd, 503, "Service Unavailable", "application/json",
                           R"({"ok":false,"error":"no control callback registered"})");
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
                       "application/json; charset=utf-8", out.dump());
        return;
    }

    SendHttpString(client_fd, 404, "Not Found", "application/json",
                   R"({"ok":false,"error":"route not found"})");
}

void WebConsoleServer::HandleGetMcap(int fd) {
    std::string path;
    {
        std::lock_guard<std::mutex> lk(mu_);
        path = mcap_download_path_;
    }
    if (path.empty()) {
        SendHttpString(fd, 404, "Not Found", "application/json",
                       R"({"ok":false,"error":"no MCAP recording configured"})");
        return;
    }

    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        SendHttpString(fd, 404, "Not Found", "application/json",
                       R"({"ok":false,"error":"MCAP file not found on disk"})");
        return;
    }
    const std::streamoff sz = in.tellg();
    if (sz < 0) {
        SendHttpString(fd, 500, "Internal Server Error", "application/json",
                       R"({"ok":false,"error":"failed to size MCAP file"})");
        return;
    }

    std::ostringstream hdr;
    hdr << "HTTP/1.1 200 OK\r\n"
        << "Content-Type: application/vnd.mcap\r\n"
        << "Content-Disposition: attachment; filename=\"" << BaseFilename(path) << "\"\r\n"
        << "Content-Length: " << sz << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Cache-Control: no-store\r\n"
        << "Connection: close\r\n\r\n";
    const std::string header_str = hdr.str();
    if (!SendAllFd(fd, header_str.data(), header_str.size())) {
        return;
    }

    in.seekg(0, std::ios::beg);
    std::vector<char> chunk(64u * 1024u);
    while (in.good()) {
        in.read(chunk.data(), static_cast<std::streamsize>(chunk.size()));
        const std::streamsize got = in.gcount();
        if (got <= 0) break;
        if (!SendAllFd(fd, chunk.data(), static_cast<size_t>(got))) {
            break;
        }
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
        << "Access-Control-Allow-Origin: *\r\n"
        << "Cache-Control: no-store\r\n"
        << extra_headers
        << "Connection: close\r\n\r\n";
    const std::string hdr = oss.str();
    if (!SendAllFd(fd, hdr.data(), hdr.size())) return;
    if (body_len > 0 && body != nullptr) {
        SendAllFd(fd, body, body_len);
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
