#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "engine/core/platform/linux_platform.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"

namespace gs {

enum class BufferSlotState : uint8_t {
    kFree = 0,
    kWriting = 1,
    kReady = 2,
    kInUse = 3,
    kReleased = 4,
};

struct RetiredLeaseInfo {
    uint32_t pool_id = 0;
    RunBatchId run_batch = 0;
    uint32_t slot_index = 0;
    uint64_t lease_id = 0;
    std::string holder_id;
    int64_t age_ns = 0;
};

struct RetiredPoolDiagnostics {
    size_t retired_pool_count = 0;
    size_t retired_total_bytes = 0;
    size_t retired_byte_budget = 0;
    int64_t oldest_lease_age_ns = 0;
    std::vector<RetiredLeaseInfo> outstanding_leases;
    size_t pending_hw_fences = 0;
};

struct WriteSlotHandle {
    RunBatchId run_batch = 0;
    uint32_t pool_id = 0;
    uint32_t slot_index = 0;
    uint32_t generation = 0;
    uint8_t* data = nullptr;
    size_t capacity = 0;
};

// Manages versioned buffer pools with per-consumer BufferLease tracking,
// hardware fence tracking (GPU/DMA/NIC), and Retired pool isolation on Reset/Reload (P0-3).
class BufferLeasePoolManager {
public:
    BufferLeasePoolManager(size_t num_slots,
                           size_t slot_size_bytes,
                           size_t retired_byte_budget,
                           RunBatchId initial_run_batch = 1,
                           const IWallClock* clock = nullptr);

    ~BufferLeasePoolManager() = default;

    BufferLeasePoolManager(const BufferLeasePoolManager&) = delete;
    BufferLeasePoolManager& operator=(const BufferLeasePoolManager&) = delete;

    // Acquire a Free slot in the active pool for writing: Free -> Writing.
    SimErrorCode AcquireForWrite(WriteSlotHandle* out);

    // Commit written data: Writing -> Ready.
    // If hw_fence_pending is true, the slot cannot return to Free until MarkHardwareDone is called.
    SimErrorCode CommitWrite(const WriteSlotHandle& handle,
                             size_t payload_bytes,
                             bool hw_fence_pending = false);

    // Grant an independent consumer lease on a Ready or InUse slot: Ready -> InUse.
    SimErrorCode GrantLease(const WriteSlotHandle& handle,
                            const std::string& holder_id,
                            BufferLease* lease_out);

    // Mark that no further leases will be granted for this published write.
    // If zero leases were granted and no HW fence is pending, reclaims slot immediately.
    SimErrorCode FinishPublishing(const WriteSlotHandle& handle);

    // Release a consumer lease (routes to active or retired pool).
    // - Valid release removes the consumer's lease; transitions to Released when last lease drops,
    //   and returns to Free (incrementing generation) only once HW fence is also clear.
    // - Duplicate release of an already-released valid lease is idempotent (returns kOk).
    // - Forged or mismatched lease (wrong run_batch/pool_id/slot/generation/lease_id/holder)
    //   is ignored without altering any refcount and returns kInvalidArgument.
    SimErrorCode ReleaseLease(const BufferLease& lease, const std::string& holder_id = "");

    // Clear the hardware fence (GPU/DMA/NIC completion signal) for a slot in active or retired pool.
    // Idempotent if already cleared; mismatched identifiers are rejected.
    SimErrorCode MarkHardwareDone(RunBatchId run_batch,
                                  uint32_t pool_id,
                                  uint32_t slot_index,
                                  uint32_t generation);

    // Read payload bytes safely via a currently valid lease.
    SimErrorCode ReadSlotData(const BufferLease& lease,
                              std::vector<uint8_t>* out,
                              const std::string& holder_id = "") const;

    // Retire the current active pool on Reset/Reload and allocate a new active pool for new_run_batch.
    // Returns kBufferPoolExhausted if retired pool bytes exceed retired_byte_budget (blocks new run).
    SimErrorCode RetireOnReset(RunBatchId new_run_batch);

    // Retry creating a new active pool after retired pools have drained below budget.
    SimErrorCode TryActivateNewBatch(RunBatchId new_run_batch);

    // Force-reclaim all active leases owned by a disconnected/crashed client (both active & retired pools).
    size_t ReclaimClientLeases(const std::string& holder_id);
    size_t ReclaimClientLeases(uint64_t client_id);

    // Force-reclaim all active leases whose age (now_ns - acquired_ns) >= ttl_ns.
    size_t ReclaimExpiredLeases(int64_t now_ns, int64_t ttl_ns);

    // Inspection & diagnostics.
    bool HasActivePool() const;
    uint32_t ActivePoolId() const;
    RunBatchId ActiveRunBatch() const;
    size_t SlotCount() const { return num_slots_; }
    size_t SlotSizeBytes() const { return slot_size_bytes_; }
    size_t FreeSlotCount() const;
    size_t RetiredPoolCount() const;
    size_t RetiredPoolBytes() const;
    uint64_t RetiredPoolsDestroyedCount() const;
    size_t ActiveLeaseCountForHolder(const std::string& holder_id) const;

    bool GetSlotInfo(uint32_t pool_id,
                     uint32_t slot_index,
                     BufferSlotState* state_out,
                     uint32_t* generation_out,
                     size_t* active_lease_count_out,
                     bool* hw_fence_pending_out) const;

    RetiredPoolDiagnostics GetRetiredDiagnostics() const;

private:
    struct LeaseRecord {
        std::string holder_id;
        int64_t acquired_ns = 0;
    };

    struct Slot {
        uint32_t slot_index = 0;
        uint32_t generation = 1;
        BufferSlotState state = BufferSlotState::kFree;
        bool hw_fence_pending = false;
        size_t payload_bytes = 0;
        std::vector<uint8_t> storage;
        std::unordered_map<uint64_t, LeaseRecord> active_leases;
    };

    struct ReleasedLeaseKey {
        uint32_t slot_index = 0;
        uint32_t generation = 0;
        std::string holder_id;
    };

    struct PoolInstance {
        RunBatchId run_batch = 0;
        uint32_t pool_id = 0;
        bool retired = false;
        std::vector<Slot> slots;
        // Bounded FIFO history of released leases for idempotent duplicate release checks.
        std::unordered_map<uint64_t, ReleasedLeaseKey> released_leases;
        std::deque<uint64_t> released_lease_order;
        uint64_t released_lease_watermark = 0;
        // Bounded FIFO history of cleared HW fences (slot_index, generation) for idempotent MarkHardwareDone.
        std::unordered_set<uint64_t> cleared_hw_fences;
        std::deque<uint64_t> cleared_hw_fence_order;
    };

    int64_t NowNs() const;
    std::unique_ptr<PoolInstance> CreatePoolLocked(RunBatchId run_batch);
    PoolInstance* FindPoolLocked(uint32_t pool_id);
    const PoolInstance* FindPoolLocked(uint32_t pool_id) const;
    bool IsPoolFullyIdleLocked(const PoolInstance& pool) const;
    void RecordReleasedLeaseLocked(PoolInstance& pool, uint64_t lease_id, ReleasedLeaseKey key);
    void RecordClearedHwFenceLocked(PoolInstance& pool, uint64_t key);
    void UntrackHolderLeaseLocked(const std::string& holder_id, uint64_t lease_id);
    void ReclaimSlotOnlyLocked(Slot& slot);
    void TryReclaimSlotLocked(PoolInstance& pool, Slot& slot);
    void TryDestroyRetiredPoolLocked(uint32_t pool_id);
    size_t RetiredBytesLocked() const;
    static uint64_t PackSlotGen(uint32_t slot_index, uint32_t generation);

    size_t num_slots_ = 0;
    size_t slot_size_bytes_ = 0;
    size_t retired_byte_budget_ = 0;
    const IWallClock* clock_ = nullptr;

    mutable std::mutex mu_;
    uint32_t next_pool_id_ = 1;
    uint64_t next_lease_id_ = 1;
    std::unique_ptr<PoolInstance> active_pool_;
    std::unordered_map<uint32_t, std::unique_ptr<PoolInstance>> retired_pools_;
    // Per-holder active lease ownership index for fast inspection & client-crash reclamation.
    std::unordered_map<std::string, std::unordered_set<uint64_t>> holder_active_leases_;
    // Keeps bounded FIFO history of destroyed retired pool lease IDs so late duplicate releases
    // remain safely idempotent rather than corrupting anything.
    std::unordered_map<uint64_t, BufferLease> destroyed_released_leases_;
    std::deque<uint64_t> destroyed_released_lease_order_;
    uint64_t retired_pools_destroyed_count_ = 0;
};

// Zero-copy view into an occupied ShmRingChannel slot.
// The backing slot remains pinned until passed to ShmRingChannel::Release().
struct ShmSpan {
    const uint8_t* data = nullptr;
    uint32_t size = 0;
    uint64_t seq = 0;
    uint64_t read_index = 0;
    bool valid = false;
};

// POSIX shared-memory SPSC/local ring channel wrapper (shm_open + mmap) for local low-copy IPC.
class ShmRingChannel {
public:
    ShmRingChannel() = default;
    ~ShmRingChannel();

    ShmRingChannel(const ShmRingChannel&) = delete;
    ShmRingChannel& operator=(const ShmRingChannel&) = delete;

    // Create and map a new POSIX shared-memory ring buffer. Name should start with '/'.
    SimErrorCode Create(const std::string& shm_name, uint32_t slot_count, uint32_t slot_payload_bytes);

    // Open and map an existing POSIX shared-memory ring buffer.
    SimErrorCode Open(const std::string& shm_name);

    // Push a message into the ring. Returns kBufferPoolExhausted if ring is full.
    SimErrorCode Push(const void* data, uint32_t size, uint64_t seq);

    // Zero-copy read of the oldest occupied slot without allocating/copying into std::vector.
    // Returns kNotFound if ring is empty. Caller MUST call Release(span) once finished reading.
    SimErrorCode Peek(ShmSpan* span_out);

    // Release a previously Peek()-ed slot, advancing read_index so the producer may reuse it.
    SimErrorCode Release(const ShmSpan& span);

    // Pop the oldest message from the ring (copies into *out). Returns kNotFound if ring is empty.
    SimErrorCode Pop(std::vector<uint8_t>* out, uint64_t* seq_out);

    void Close();
    bool IsOpen() const { return mapped_ != nullptr; }
    uint32_t SlotCount() const;
    uint32_t SlotPayloadBytes() const;
    uint32_t PendingCount() const;
    uint32_t FreeCount() const;

private:
    struct RingHeader {
        uint32_t magic;
        uint32_t version;
        uint32_t slot_count;
        uint32_t slot_stride;
        uint32_t slot_payload_bytes;
        uint32_t reserved;
        std::atomic<uint64_t> write_index;
        std::atomic<uint64_t> read_index;
    };

    struct SlotHeader {
        uint64_t seq;
        uint32_t payload_len;
        uint32_t reserved;
    };

    std::string shm_name_;
    int fd_ = -1;
    void* mapped_ = nullptr;
    size_t mapped_bytes_ = 0;
    uint32_t slot_count_ = 0;
    uint32_t slot_stride_ = 0;
    uint32_t slot_payload_bytes_ = 0;
    bool is_owner_ = false;
};

}  // namespace gs
