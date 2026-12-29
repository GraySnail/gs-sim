#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

#include <nlohmann/json.hpp>

namespace gs {
namespace viz {

struct ConsoleStatusSnapshot {
    std::string state = "Idle";          // "Running", "Paused", "Stopped", "Idle"
    std::string mode = "demo";           // "ipc-uds", "ipc-tcp", "demo"
    std::string scene = "urban_default";
    std::string weather_preset = "day";  // "day", "wet", "sunset", "night"
    uint64_t step_index = 0;
    double sim_time_s = 0.0;
    double fps = 0.0;

    // Ego & 4-wheel chassis telemetry
    double ego_x = 0.0;
    double ego_y = 0.0;
    double ego_z = 0.0;
    double ego_vx = 0.0;
    double ego_vy = 0.0;
    double ego_vz = 0.0;
    double speed_mps = 0.0;
    double yaw_rad = 0.0;
    double steering_rad = 0.0;
    double throttle = 0.0;
    double brake = 0.0;
    double odometer_m = 0.0;
    std::string gear = "D";

    double wheel_fl_radps = 0.0;
    double wheel_fr_radps = 0.0;
    double wheel_rl_radps = 0.0;
    double wheel_rr_radps = 0.0;
    bool abs_active = false;
    bool esc_active = false;
    bool tcs_active = false;

    // GPU/CPU timing bars (ms)
    double step_total_ms = 0.0;
    double physics_ms = 0.0;
    double render_gpu_ms = 0.0;
    double sensor_cpu_ms = 0.0;

    // Foxglove WebSocket & MCAP recording state
    uint16_t ws_port = 8765;
    size_t ws_clients = 0;
    bool recording_mcap = false;
    std::string mcap_path;
    uint64_t mcap_messages = 0;
    uint64_t mcap_bytes = 0;
};

struct ConsoleControlRequest {
    std::string action;     // "play", "pause", "step", "reset", "set_preset", "start_record", "stop_record"
    std::string preset;     // for "set_preset": "day", "wet", "sunset", "night"
    std::string mcap_path;  // optional for "start_record"
    nlohmann::json raw_json;
};

struct ConsoleControlResponse {
    bool ok = true;
    std::string message = "ok";
    nlohmann::json extra = nlohmann::json::object();
};

using ConsoleControlCallback =
    std::function<ConsoleControlResponse(const ConsoleControlRequest&)>;

// Lightweight built-in POSIX HTTP/1.1 Web Control Console (zero external CDN or JS build step).
class WebConsoleServer {
public:
    WebConsoleServer() = default;
    ~WebConsoleServer();

    WebConsoleServer(const WebConsoleServer&) = delete;
    WebConsoleServer& operator=(const WebConsoleServer&) = delete;

    // Start listening on TCP port (pass port = 0 to bind an ephemeral port).
    bool Start(uint16_t port = 8080, const std::string& bind_address = "0.0.0.0");

    // Stop HTTP server thread cleanly.
    void Stop();

    bool IsRunning() const { return running_.load(); }
    uint16_t BoundPort() const { return bound_port_.load(); }

    void UpdateStatus(const ConsoleStatusSnapshot& snapshot);
    ConsoleStatusSnapshot GetStatus() const;

    void SetControlCallback(ConsoleControlCallback cb);
    void SetMcapDownloadPath(const std::string& path);

    static nlohmann::json StatusToJson(const ConsoleStatusSnapshot& s);
    static const std::string& ConsoleHtmlPage();

private:
    void ServerLoop();
    void WakeupLoop();
    void HandleConnection(int client_fd);
    void SendHttpResponse(int fd,
                          int status_code,
                          const std::string& status_text,
                          const std::string& content_type,
                          const void* body,
                          size_t body_len,
                          const std::string& extra_headers = "");
    void SendHttpString(int fd,
                        int status_code,
                        const std::string& status_text,
                        const std::string& content_type,
                        const std::string& body,
                        const std::string& extra_headers = "");
    void HandleGetMcap(int fd);

    int listen_fd_ = -1;
    int wakeup_pipe_[2] = {-1, -1};
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};
    std::atomic<uint16_t> bound_port_{0};
    std::thread server_thread_;

    mutable std::mutex mu_;
    ConsoleStatusSnapshot status_{};
    ConsoleControlCallback control_cb_;
    std::string mcap_download_path_;
};

}  // namespace viz
}  // namespace gs
