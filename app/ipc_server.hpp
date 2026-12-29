#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

#include "app/sim_engine_app.hpp"
#include "engine/core/types/common_types.hpp"
#include "interfaces/network/wire_protocol.hpp"

namespace gs {
namespace app {

enum class IpcTransportKind : uint8_t {
    kUnixDomainSocket = 0,
    kTcpLoopback = 1,
};

struct IpcServerConfig {
    IpcTransportKind transport = IpcTransportKind::kUnixDomainSocket;
    std::string uds_path;
    uint16_t tcp_port = 0;  // 0 = bind ephemeral port on 127.0.0.1
    uint32_t max_sessions = 0;  // 0 = unlimited until RequestStop()
    bool enable_shm_for_uds = true;
    uint32_t shm_slot_count = 32;
    uint32_t shm_slot_payload_bytes = 65536;
    uint32_t hil_mtu_bytes = 16384;
    int accept_poll_ms = 50;
    int client_recv_timeout_ms = 10000;
    std::string initial_config_path;
    SimEngineAppOptions app_options{};
};

// Cross-process Linux IPC server bridging UnixDomainSocketServer / TcpLoopbackServer
// and POSIX ShmRingChannel to SimEngineApp. Works identically in gs_sim_server and
// gs_sim_nogpu with zero Vulkan dependency.
class SimIpcServer {
public:
    explicit SimIpcServer(const IpcServerConfig& config);
    ~SimIpcServer();

    SimIpcServer(const SimIpcServer&) = delete;
    SimIpcServer& operator=(const SimIpcServer&) = delete;

    // Bind and start listening on UDS or TCP loopback.
    SimErrorCode StartListening();

    // Blocking accept & session service loop until max_sessions reached or RequestStop().
    SimErrorCode Run();

    // Request graceful shutdown of the accept/session loops.
    void RequestStop();

    // Close listening socket and clean up UDS socket file.
    void Close();

    uint16_t BoundTcpPort() const;
    const std::string& BoundUdsPath() const;
    uint64_t HandledSessions() const { return handled_sessions_.load(); }
    uint64_t TotalDeliveryAcks() const { return total_delivery_acks_.load(); }

private:
    void HandleSession(std::unique_ptr<SocketWireTransport> transport, uint64_t session_id);

    IpcServerConfig config_;
    UnixDomainSocketServer uds_server_;
    TcpLoopbackServer tcp_server_;
    bool listening_ = false;
    std::atomic<bool> stop_requested_{false};
    std::atomic<uint64_t> handled_sessions_{0};
    std::atomic<uint64_t> total_delivery_acks_{0};
};

}  // namespace app
}  // namespace gs
