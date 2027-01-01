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
    std::string tcp_host = "127.0.0.1";
    uint16_t tcp_port = 0;      // 0 = bind ephemeral port on tcp_host
    uint32_t max_sessions = 0;  // 0 = unlimited until RequestStop()
    bool enable_shm_for_uds = true;
    bool enable_external_memory_fd_for_uds = false;  // Emit WireMessageType::kExternalMemoryFd via SCM_RIGHTS when available
    uint32_t shm_slot_count = 24;  // Fits 11+ cameras + LiDAR/Radar/IMU/GNSS/Chassis per step
    uint32_t shm_slot_payload_bytes = 8u * 1024u * 1024u;      // Pre-config fallback cap (tightened when config loaded)
    uint64_t max_shm_bytes_per_client = 192u * 1024u * 1024u;  // Upper bound per-client SHM reservation
    uint32_t shm_backpressure_wait_ms = 50u;                   // Bounded wait before reporting SHM overflow
    bool allow_shm_overflow_inline_fallback = false;           // Never silently dump multi-MB frames over UDS
    bool enable_shm_checksum = false;                          // Off by default on trusted local SHM
    int64_t lease_ttl_ms = 30000;                              // Periodic expired lease reclamation TTL
    uint32_t max_inline_payload_bytes = 16u * 1024u * 1024u;   // 16 MiB safe wire cap (no 64 KiB truncation)
    uint32_t hil_mtu_bytes = 262144u;                          // 256 KiB HIL fragment MTU
    bool allow_simulated_ptp_for_local_hil = false;            // Explicit override for strict local HIL bench
    int accept_poll_ms = 50;
    int client_recv_timeout_ms = 10000;
    std::string initial_config_path;
    SimEngineAppOptions app_options{};
};

// Cross-process Linux IPC server bridging UnixDomainSocketServer / TcpLoopbackServer
// and POSIX ShmRingChannel to a shared SimEngineApp instance. Supports concurrent
// single-advancing + multi-observer sessions with zero Vulkan dependency.
class SimIpcServer {
public:
    explicit SimIpcServer(const IpcServerConfig& config);
    ~SimIpcServer();

    SimIpcServer(const SimIpcServer&) = delete;
    SimIpcServer& operator=(const SimIpcServer&) = delete;

    // Bind and start listening on UDS or TCP endpoint.
    SimErrorCode StartListening();

    // Blocking accept & concurrent session service loop until max_sessions reached or RequestStop().
    SimErrorCode Run();

    // Request graceful shutdown of the accept/session loops.
    void RequestStop();

    // Close listening socket and clean up UDS socket file.
    void Close();

    uint16_t BoundTcpPort() const;
    const std::string& BoundTcpHost() const;
    const std::string& BoundUdsPath() const;
    uint64_t HandledSessions() const { return handled_sessions_.load(); }
    uint64_t TotalDeliveryAcks() const { return total_delivery_acks_.load(); }
    uint64_t TotalBarrierAcks() const { return total_barrier_acks_.load(); }
    uint64_t TotalLeaseReleases() const { return total_lease_releases_.load(); }
    uint64_t TotalReclaimedLeases() const { return total_reclaimed_leases_.load(); }
    uint64_t TotalShmOverflows() const { return total_shm_overflows_.load(); }
    uint64_t TotalShmBackpressureEvents() const { return total_shm_backpressure_.load(); }
    uint64_t TotalExternalFdFramesSent() const { return total_external_fd_frames_.load(); }
    uint64_t ActiveLeaseCount() const;
    uint64_t PendingBarrierCount() const;
    uint32_t CurrentHilPacingVersion() const;
    int64_t HilEdfLinkFreeNs() const;

private:
    struct SharedState;

    void HandleSession(std::unique_ptr<SocketWireTransport> transport, uint64_t session_id);

    IpcServerConfig config_;
    UnixDomainSocketServer uds_server_;
    TcpLoopbackServer tcp_server_;
    bool listening_ = false;
    std::atomic<bool> stop_requested_{false};
    std::atomic<uint64_t> handled_sessions_{0};
    std::atomic<uint64_t> total_delivery_acks_{0};
    std::atomic<uint64_t> total_barrier_acks_{0};
    std::atomic<uint64_t> total_lease_releases_{0};
    std::atomic<uint64_t> total_reclaimed_leases_{0};
    std::atomic<uint64_t> total_shm_overflows_{0};
    std::atomic<uint64_t> total_shm_backpressure_{0};
    std::atomic<uint64_t> total_external_fd_frames_{0};
    std::unique_ptr<SharedState> shared_;
};

}  // namespace app
}  // namespace gs
