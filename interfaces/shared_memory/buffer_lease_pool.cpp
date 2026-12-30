#include "interfaces/shared_memory/buffer_lease_pool.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <limits>

namespace gs {

namespace {
constexpr uint32_t kShmRingMagic = 0x47535348u;  // "GSSH"
constexpr uint32_t kShmRingVersion = 1u;
constexpr size_t kMaxLeaseHistoryPerPool = 65536;
constexpr size_t kMaxDestroyedLeaseHistory = 65536;
}  // namespace

BufferLeasePoolManager::BufferLeasePoolManager(size_t num_slots,
                                               size_t slot_size_bytes,
                                               size_t retired_byte_budget,
                                               RunBatchId initial_run_batch,
                                               const IWallClock* clock)
    : num_slots_(num_slots),
      slot_size_bytes_(slot_size_bytes),
      retired_byte_budget_(retired_byte_budget),
      clock_(clock) {
    std::lock_guard<std::mutex> lock(mu_);
    active_pool_ = CreatePoolLocked(initial_run_batch);
}

int64_t BufferLeasePoolManager::NowNs() const {
    return clock_ ? clock_->NowNs() : MonotonicNowNs();
}

uint64_t BufferLeasePoolManager::PackSlotGen(uint32_t slot_index, uint32_t generation) {
    return (static_cast<uint64_t>(slot_index) << 32) | static_cast<uint64_t>(generation);
}

std::unique_ptr<BufferLeasePoolManager::PoolInstance> BufferLeasePoolManager::CreatePoolLocked(
    RunBatchId run_batch) {
    auto pool = std::make_unique<PoolInstance>();
    pool->run_batch = run_batch;
    pool->pool_id = next_pool_id_++;
    pool->retired = false;
    pool->slots.resize(num_slots_);
    for (size_t i = 0; i < num_slots_; ++i) {
        pool->slots[i].slot_index = static_cast<uint32_t>(i);
        pool->slots[i].generation = 1;
        pool->slots[i].state = BufferSlotState::kFree;
        pool->slots[i].hw_fence_pending = false;
        pool->slots[i].payload_bytes = 0;
        pool->slots[i].storage.assign(slot_size_bytes_, 0);
    }
    return pool;
}

BufferLeasePoolManager::PoolInstance* BufferLeasePoolManager::FindPoolLocked(uint32_t pool_id) {
    if (active_pool_ && active_pool_->pool_id == pool_id) {
        return active_pool_.get();
    }
    auto it = retired_pools_.find(pool_id);
    return it != retired_pools_.end() ? it->second.get() : nullptr;
}

const BufferLeasePoolManager::PoolInstance* BufferLeasePoolManager::FindPoolLocked(
    uint32_t pool_id) const {
    if (active_pool_ && active_pool_->pool_id == pool_id) {
        return active_pool_.get();
    }
    auto it = retired_pools_.find(pool_id);
    return it != retired_pools_.end() ? it->second.get() : nullptr;
}

bool BufferLeasePoolManager::IsPoolFullyIdleLocked(const PoolInstance& pool) const {
    for (const auto& s : pool.slots) {
        if (!s.active_leases.empty() || s.hw_fence_pending ||
            s.state == BufferSlotState::kWriting || s.state == BufferSlotState::kReady ||
            s.state == BufferSlotState::kInUse) {
            return false;
        }
    }
    return true;
}

void BufferLeasePoolManager::RecordReleasedLeaseLocked(PoolInstance& pool,
                                                       uint64_t lease_id,
                                                       ReleasedLeaseKey key) {
    auto it = pool.released_leases.find(lease_id);
    if (it != pool.released_leases.end()) {
        it->second = std::move(key);
        return;
    }
    pool.released_leases.emplace(lease_id, std::move(key));
    pool.released_lease_order.push_back(lease_id);
    while (pool.released_lease_order.size() > kMaxLeaseHistoryPerPool) {
        uint64_t oldest = pool.released_lease_order.front();
        pool.released_lease_order.pop_front();
        pool.released_leases.erase(oldest);
        if (oldest > pool.released_lease_watermark) {
            pool.released_lease_watermark = oldest;
        }
    }
}

void BufferLeasePoolManager::RecordClearedHwFenceLocked(PoolInstance& pool, uint64_t key) {
    if (pool.cleared_hw_fences.insert(key).second) {
        pool.cleared_hw_fence_order.push_back(key);
        while (pool.cleared_hw_fence_order.size() > kMaxLeaseHistoryPerPool) {
            uint64_t oldest = pool.cleared_hw_fence_order.front();
            pool.cleared_hw_fence_order.pop_front();
            pool.cleared_hw_fences.erase(oldest);
        }
    }
}

void BufferLeasePoolManager::UntrackHolderLeaseLocked(const std::string& holder_id,
                                                      uint64_t lease_id) {
    if (holder_id.empty()) return;
    auto hit = holder_active_leases_.find(holder_id);
    if (hit == holder_active_leases_.end()) return;
    hit->second.erase(lease_id);
    if (hit->second.empty()) {
        holder_active_leases_.erase(hit);
    }
}

void BufferLeasePoolManager::ReclaimSlotOnlyLocked(Slot& slot) {
    if (!slot.active_leases.empty() || slot.hw_fence_pending) {
        return;
    }
    if (slot.state == BufferSlotState::kReleased || slot.state == BufferSlotState::kReady) {
        slot.generation += 1;
        slot.payload_bytes = 0;
        slot.state = BufferSlotState::kFree;
    }
}

void BufferLeasePoolManager::TryReclaimSlotLocked(PoolInstance& pool, Slot& slot) {
    ReclaimSlotOnlyLocked(slot);
    if (pool.retired) {
        TryDestroyRetiredPoolLocked(pool.pool_id);
    }
}

void BufferLeasePoolManager::TryDestroyRetiredPoolLocked(uint32_t pool_id) {
    auto it = retired_pools_.find(pool_id);
    if (it == retired_pools_.end()) return;
    if (!IsPoolFullyIdleLocked(*it->second)) return;

    // Preserve recently released lease keys in FIFO order so late duplicate releases stay idempotent.
    for (uint64_t lid : it->second->released_lease_order) {
        auto rit = it->second->released_leases.find(lid);
        if (rit == it->second->released_leases.end()) continue;
        BufferLease b;
        b.run_batch = it->second->run_batch;
        b.pool_id = it->second->pool_id;
        b.slot_index = rit->second.slot_index;
        b.generation = rit->second.generation;
        b.lease_id = lid;
        if (destroyed_released_leases_.emplace(lid, b).second) {
            destroyed_released_lease_order_.push_back(lid);
            while (destroyed_released_lease_order_.size() > kMaxDestroyedLeaseHistory) {
                uint64_t oldest = destroyed_released_lease_order_.front();
                destroyed_released_lease_order_.pop_front();
                destroyed_released_leases_.erase(oldest);
            }
        }
    }

    retired_pools_.erase(it);
    retired_pools_destroyed_count_ += 1;
}

size_t BufferLeasePoolManager::RetiredBytesLocked() const {
    return retired_pools_.size() * num_slots_ * slot_size_bytes_;
}

SimErrorCode BufferLeasePoolManager::AcquireForWrite(WriteSlotHandle* out) {
    if (!out) return SimErrorCode::kInvalidArgument;
    std::lock_guard<std::mutex> lock(mu_);
    if (!active_pool_) return SimErrorCode::kBufferPoolExhausted;

    for (auto& slot : active_pool_->slots) {
        if (slot.state == BufferSlotState::kFree && slot.active_leases.empty() &&
            !slot.hw_fence_pending) {
            slot.state = BufferSlotState::kWriting;
            slot.payload_bytes = 0;
            out->run_batch = active_pool_->run_batch;
            out->pool_id = active_pool_->pool_id;
            out->slot_index = slot.slot_index;
            out->generation = slot.generation;
            out->data = slot.storage.data();
            out->capacity = slot.storage.size();
            return SimErrorCode::kOk;
        }
    }
    return SimErrorCode::kBufferPoolExhausted;
}

SimErrorCode BufferLeasePoolManager::CommitWrite(const WriteSlotHandle& handle,
                                                 size_t payload_bytes,
                                                 bool hw_fence_pending) {
    if (payload_bytes > slot_size_bytes_) return SimErrorCode::kInvalidArgument;
    std::lock_guard<std::mutex> lock(mu_);
    PoolInstance* pool = FindPoolLocked(handle.pool_id);
    if (!pool || pool->run_batch != handle.run_batch) return SimErrorCode::kInvalidArgument;
    if (handle.slot_index >= pool->slots.size()) return SimErrorCode::kInvalidArgument;

    Slot& slot = pool->slots[handle.slot_index];
    if (slot.generation != handle.generation || slot.state != BufferSlotState::kWriting) {
        return SimErrorCode::kInvalidState;
    }
    slot.payload_bytes = payload_bytes;
    slot.hw_fence_pending = hw_fence_pending;
    slot.state = BufferSlotState::kReady;
    return SimErrorCode::kOk;
}

SimErrorCode BufferLeasePoolManager::GrantLease(const WriteSlotHandle& handle,
                                                const std::string& holder_id,
                                                BufferLease* lease_out) {
    if (!lease_out) return SimErrorCode::kInvalidArgument;
    std::lock_guard<std::mutex> lock(mu_);
    // Never grant new leases from a retired pool.
    if (!active_pool_ || active_pool_->pool_id != handle.pool_id ||
        active_pool_->run_batch != handle.run_batch) {
        return SimErrorCode::kInvalidState;
    }
    if (handle.slot_index >= active_pool_->slots.size()) {
        return SimErrorCode::kInvalidArgument;
    }

    Slot& slot = active_pool_->slots[handle.slot_index];
    if (slot.generation != handle.generation) {
        return SimErrorCode::kInvalidState;
    }
    if (slot.state != BufferSlotState::kReady && slot.state != BufferSlotState::kInUse) {
        return SimErrorCode::kInvalidState;
    }

    uint64_t lease_id = next_lease_id_++;
    slot.active_leases[lease_id] = LeaseRecord{holder_id, NowNs()};
    if (!holder_id.empty()) {
        holder_active_leases_[holder_id].insert(lease_id);
    }
    slot.state = BufferSlotState::kInUse;

    lease_out->run_batch = active_pool_->run_batch;
    lease_out->pool_id = active_pool_->pool_id;
    lease_out->slot_index = slot.slot_index;
    lease_out->generation = slot.generation;
    lease_out->lease_id = lease_id;
    return SimErrorCode::kOk;
}

SimErrorCode BufferLeasePoolManager::FinishPublishing(const WriteSlotHandle& handle) {
    std::lock_guard<std::mutex> lock(mu_);
    PoolInstance* pool = FindPoolLocked(handle.pool_id);
    if (!pool || pool->run_batch != handle.run_batch) return SimErrorCode::kInvalidArgument;
    if (handle.slot_index >= pool->slots.size()) return SimErrorCode::kInvalidArgument;

    Slot& slot = pool->slots[handle.slot_index];
    if (slot.generation != handle.generation) return SimErrorCode::kInvalidState;
    if (slot.state == BufferSlotState::kReady && slot.active_leases.empty()) {
        slot.state = BufferSlotState::kReleased;
        TryReclaimSlotLocked(*pool, slot);
    }
    return SimErrorCode::kOk;
}

SimErrorCode BufferLeasePoolManager::ReleaseLease(const BufferLease& lease,
                                                  const std::string& holder_id) {
    if (!lease.IsValid()) return SimErrorCode::kInvalidArgument;
    std::lock_guard<std::mutex> lock(mu_);

    PoolInstance* pool = FindPoolLocked(lease.pool_id);
    if (!pool) {
        // Check if this is a duplicate release of an already-destroyed retired pool's lease.
        auto dit = destroyed_released_leases_.find(lease.lease_id);
        if (dit != destroyed_released_leases_.end() && dit->second == lease) {
            return SimErrorCode::kOk;
        }
        return SimErrorCode::kInvalidArgument;
    }

    if (pool->run_batch != lease.run_batch || lease.slot_index >= pool->slots.size()) {
        return SimErrorCode::kInvalidArgument;
    }

    // Check idempotent duplicate release on this pool first.
    auto rit = pool->released_leases.find(lease.lease_id);
    if (rit != pool->released_leases.end()) {
        if (rit->second.slot_index == lease.slot_index &&
            rit->second.generation == lease.generation &&
            (holder_id.empty() || rit->second.holder_id == holder_id)) {
            return SimErrorCode::kOk;
        }
        return SimErrorCode::kInvalidArgument;
    }

    Slot& slot = pool->slots[lease.slot_index];
    if (slot.generation != lease.generation) {
        return SimErrorCode::kInvalidArgument;
    }

    auto lit = slot.active_leases.find(lease.lease_id);
    if (lit == slot.active_leases.end()) {
        return SimErrorCode::kInvalidArgument;
    }
    if (!holder_id.empty() && lit->second.holder_id != holder_id) {
        return SimErrorCode::kInvalidArgument;
    }

    std::string recorded_holder = lit->second.holder_id;
    slot.active_leases.erase(lit);
    UntrackHolderLeaseLocked(recorded_holder, lease.lease_id);
    RecordReleasedLeaseLocked(
        *pool, lease.lease_id,
        ReleasedLeaseKey{lease.slot_index, lease.generation, std::move(recorded_holder)});

    if (slot.active_leases.empty()) {
        slot.state = BufferSlotState::kReleased;
        TryReclaimSlotLocked(*pool, slot);
    }
    return SimErrorCode::kOk;
}

SimErrorCode BufferLeasePoolManager::MarkHardwareDone(RunBatchId run_batch,
                                                      uint32_t pool_id,
                                                      uint32_t slot_index,
                                                      uint32_t generation) {
    std::lock_guard<std::mutex> lock(mu_);
    PoolInstance* pool = FindPoolLocked(pool_id);
    if (!pool) return SimErrorCode::kInvalidArgument;
    if (pool->run_batch != run_batch || slot_index >= pool->slots.size()) {
        return SimErrorCode::kInvalidArgument;
    }

    uint64_t key = PackSlotGen(slot_index, generation);
    if (pool->cleared_hw_fences.count(key)) {
        return SimErrorCode::kOk;  // Idempotent duplicate hardware completion.
    }

    Slot& slot = pool->slots[slot_index];
    if (slot.generation != generation) {
        return SimErrorCode::kInvalidArgument;
    }

    slot.hw_fence_pending = false;
    RecordClearedHwFenceLocked(*pool, key);
    TryReclaimSlotLocked(*pool, slot);
    return SimErrorCode::kOk;
}

SimErrorCode BufferLeasePoolManager::ReadSlotData(const BufferLease& lease,
                                                  std::vector<uint8_t>* out,
                                                  const std::string& holder_id) const {
    if (!lease.IsValid() || !out) return SimErrorCode::kInvalidArgument;
    std::lock_guard<std::mutex> lock(mu_);
    const PoolInstance* pool = FindPoolLocked(lease.pool_id);
    if (!pool || pool->run_batch != lease.run_batch || lease.slot_index >= pool->slots.size()) {
        return SimErrorCode::kInvalidArgument;
    }
    const Slot& slot = pool->slots[lease.slot_index];
    if (slot.generation != lease.generation) return SimErrorCode::kInvalidArgument;
    auto lit = slot.active_leases.find(lease.lease_id);
    if (lit == slot.active_leases.end()) return SimErrorCode::kInvalidArgument;
    if (!holder_id.empty() && lit->second.holder_id != holder_id) {
        return SimErrorCode::kInvalidArgument;
    }
    out->assign(slot.storage.begin(),
                slot.storage.begin() + static_cast<std::ptrdiff_t>(slot.payload_bytes));
    return SimErrorCode::kOk;
}

SimErrorCode BufferLeasePoolManager::RetireOnReset(RunBatchId new_run_batch) {
    std::lock_guard<std::mutex> lock(mu_);
    if (active_pool_) {
        // Any slots that were only in Ready state with no leases and no HW fence can reclaim first.
        for (auto& slot : active_pool_->slots) {
            if (slot.state == BufferSlotState::kReady && slot.active_leases.empty() &&
                !slot.hw_fence_pending) {
                slot.generation += 1;
                slot.payload_bytes = 0;
                slot.state = BufferSlotState::kFree;
            }
        }
        if (IsPoolFullyIdleLocked(*active_pool_)) {
            active_pool_.reset();
            retired_pools_destroyed_count_ += 1;
        } else {
            active_pool_->retired = true;
            uint32_t old_id = active_pool_->pool_id;
            retired_pools_[old_id] = std::move(active_pool_);
        }
    }

    if (retired_byte_budget_ > 0 && RetiredBytesLocked() >= retired_byte_budget_) {
        // Block new run start until retired pools drain below budget.
        return SimErrorCode::kBufferPoolExhausted;
    }

    active_pool_ = CreatePoolLocked(new_run_batch);
    return SimErrorCode::kOk;
}

SimErrorCode BufferLeasePoolManager::TryActivateNewBatch(RunBatchId new_run_batch) {
    std::lock_guard<std::mutex> lock(mu_);
    if (active_pool_) return SimErrorCode::kInvalidState;
    if (retired_byte_budget_ > 0 && RetiredBytesLocked() >= retired_byte_budget_) {
        return SimErrorCode::kBufferPoolExhausted;
    }
    active_pool_ = CreatePoolLocked(new_run_batch);
    return SimErrorCode::kOk;
}

size_t BufferLeasePoolManager::ReclaimClientLeases(const std::string& holder_id) {
    if (holder_id.empty()) return 0;
    std::lock_guard<std::mutex> lock(mu_);
    if (holder_active_leases_.find(holder_id) == holder_active_leases_.end()) {
        return 0;
    }

    size_t reclaimed = 0;
    auto reclaim_pool = [&](PoolInstance& pool) {
        for (auto& slot : pool.slots) {
            bool erased_any = false;
            for (auto it = slot.active_leases.begin(); it != slot.active_leases.end();) {
                if (it->second.holder_id == holder_id) {
                    uint64_t lid = it->first;
                    std::string rec_holder = it->second.holder_id;
                    it = slot.active_leases.erase(it);
                    UntrackHolderLeaseLocked(rec_holder, lid);
                    RecordReleasedLeaseLocked(
                        pool, lid,
                        ReleasedLeaseKey{slot.slot_index, slot.generation, std::move(rec_holder)});
                    ++reclaimed;
                    erased_any = true;
                } else {
                    ++it;
                }
            }
            if (erased_any && slot.active_leases.empty()) {
                slot.state = BufferSlotState::kReleased;
                ReclaimSlotOnlyLocked(slot);
            }
        }
    };

    if (active_pool_) {
        reclaim_pool(*active_pool_);
    }

    std::vector<uint32_t> retired_ids;
    retired_ids.reserve(retired_pools_.size());
    for (const auto& kv : retired_pools_) {
        retired_ids.push_back(kv.first);
    }
    for (uint32_t pid : retired_ids) {
        auto pit = retired_pools_.find(pid);
        if (pit == retired_pools_.end()) continue;
        reclaim_pool(*pit->second);
        TryDestroyRetiredPoolLocked(pid);
    }
    return reclaimed;
}

size_t BufferLeasePoolManager::ReclaimClientLeases(uint64_t client_id) {
    return ReclaimClientLeases("client_" + std::to_string(client_id));
}

size_t BufferLeasePoolManager::ReclaimExpiredLeases(int64_t now_ns, int64_t ttl_ns) {
    if (ttl_ns <= 0) return 0;
    std::lock_guard<std::mutex> lock(mu_);

    size_t reclaimed = 0;
    auto reclaim_pool = [&](PoolInstance& pool) {
        for (auto& slot : pool.slots) {
            bool erased_any = false;
            for (auto it = slot.active_leases.begin(); it != slot.active_leases.end();) {
                if (now_ns >= it->second.acquired_ns &&
                    (now_ns - it->second.acquired_ns) >= ttl_ns) {
                    uint64_t lid = it->first;
                    std::string rec_holder = it->second.holder_id;
                    it = slot.active_leases.erase(it);
                    UntrackHolderLeaseLocked(rec_holder, lid);
                    RecordReleasedLeaseLocked(
                        pool, lid,
                        ReleasedLeaseKey{slot.slot_index, slot.generation, std::move(rec_holder)});
                    ++reclaimed;
                    erased_any = true;
                } else {
                    ++it;
                }
            }
            if (erased_any && slot.active_leases.empty()) {
                slot.state = BufferSlotState::kReleased;
                ReclaimSlotOnlyLocked(slot);
            }
        }
    };

    if (active_pool_) {
        reclaim_pool(*active_pool_);
    }

    std::vector<uint32_t> retired_ids;
    retired_ids.reserve(retired_pools_.size());
    for (const auto& kv : retired_pools_) {
        retired_ids.push_back(kv.first);
    }
    for (uint32_t pid : retired_ids) {
        auto pit = retired_pools_.find(pid);
        if (pit == retired_pools_.end()) continue;
        reclaim_pool(*pit->second);
        TryDestroyRetiredPoolLocked(pid);
    }
    return reclaimed;
}

bool BufferLeasePoolManager::HasActivePool() const {
    std::lock_guard<std::mutex> lock(mu_);
    return active_pool_ != nullptr;
}

uint32_t BufferLeasePoolManager::ActivePoolId() const {
    std::lock_guard<std::mutex> lock(mu_);
    return active_pool_ ? active_pool_->pool_id : 0;
}

RunBatchId BufferLeasePoolManager::ActiveRunBatch() const {
    std::lock_guard<std::mutex> lock(mu_);
    return active_pool_ ? active_pool_->run_batch : 0;
}

size_t BufferLeasePoolManager::FreeSlotCount() const {
    std::lock_guard<std::mutex> lock(mu_);
    if (!active_pool_) return 0;
    size_t count = 0;
    for (const auto& s : active_pool_->slots) {
        if (s.state == BufferSlotState::kFree && s.active_leases.empty() && !s.hw_fence_pending) {
            ++count;
        }
    }
    return count;
}

size_t BufferLeasePoolManager::RetiredPoolCount() const {
    std::lock_guard<std::mutex> lock(mu_);
    return retired_pools_.size();
}

size_t BufferLeasePoolManager::RetiredPoolBytes() const {
    std::lock_guard<std::mutex> lock(mu_);
    return RetiredBytesLocked();
}

uint64_t BufferLeasePoolManager::RetiredPoolsDestroyedCount() const {
    std::lock_guard<std::mutex> lock(mu_);
    return retired_pools_destroyed_count_;
}

size_t BufferLeasePoolManager::ActiveLeaseCountForHolder(const std::string& holder_id) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = holder_active_leases_.find(holder_id);
    return it == holder_active_leases_.end() ? 0u : it->second.size();
}

bool BufferLeasePoolManager::GetSlotInfo(uint32_t pool_id,
                                         uint32_t slot_index,
                                         BufferSlotState* state_out,
                                         uint32_t* generation_out,
                                         size_t* active_lease_count_out,
                                         bool* hw_fence_pending_out) const {
    std::lock_guard<std::mutex> lock(mu_);
    const PoolInstance* pool = FindPoolLocked(pool_id);
    if (!pool || slot_index >= pool->slots.size()) return false;
    const Slot& s = pool->slots[slot_index];
    if (state_out) *state_out = s.state;
    if (generation_out) *generation_out = s.generation;
    if (active_lease_count_out) *active_lease_count_out = s.active_leases.size();
    if (hw_fence_pending_out) *hw_fence_pending_out = s.hw_fence_pending;
    return true;
}

RetiredPoolDiagnostics BufferLeasePoolManager::GetRetiredDiagnostics() const {
    std::lock_guard<std::mutex> lock(mu_);
    RetiredPoolDiagnostics diag;
    diag.retired_pool_count = retired_pools_.size();
    diag.retired_total_bytes = RetiredBytesLocked();
    diag.retired_byte_budget = retired_byte_budget_;
    int64_t now = NowNs();
    for (const auto& kv : retired_pools_) {
        const PoolInstance& pool = *kv.second;
        for (const auto& slot : pool.slots) {
            if (slot.hw_fence_pending) {
                diag.pending_hw_fences += 1;
            }
            for (const auto& lkv : slot.active_leases) {
                int64_t age = std::max<int64_t>(0, now - lkv.second.acquired_ns);
                diag.oldest_lease_age_ns = std::max(diag.oldest_lease_age_ns, age);
                diag.outstanding_leases.push_back(RetiredLeaseInfo{
                    pool.pool_id,
                    pool.run_batch,
                    slot.slot_index,
                    lkv.first,
                    lkv.second.holder_id,
                    age,
                });
            }
        }
    }
    return diag;
}

// ============================================================================
// ShmRingChannel
// ============================================================================

ShmRingChannel::~ShmRingChannel() {
    Close();
}

SimErrorCode ShmRingChannel::Create(const std::string& shm_name,
                                    uint32_t slot_count,
                                    uint32_t slot_payload_bytes) {
    if (shm_name.empty() || shm_name[0] != '/' || slot_count == 0 || slot_payload_bytes == 0) {
        return SimErrorCode::kInvalidArgument;
    }
    if (slot_payload_bytes >
        std::numeric_limits<uint32_t>::max() - static_cast<uint32_t>(sizeof(SlotHeader)) - 7u) {
        return SimErrorCode::kInvalidArgument;
    }
    uint32_t raw_stride = static_cast<uint32_t>(sizeof(SlotHeader)) + slot_payload_bytes;
    uint32_t slot_stride = (raw_stride + 7u) & ~7u;
    if (slot_stride <= sizeof(SlotHeader) ||
        static_cast<size_t>(slot_count) >
            (std::numeric_limits<size_t>::max() - sizeof(RingHeader)) / slot_stride) {
        return SimErrorCode::kInvalidArgument;
    }
    size_t total_bytes = sizeof(RingHeader) + static_cast<size_t>(slot_count) * slot_stride;
    if (total_bytes > static_cast<size_t>(std::numeric_limits<off_t>::max())) {
        return SimErrorCode::kInvalidArgument;
    }
    Close();

    shm_unlink(shm_name.c_str());
    int fd = shm_open(shm_name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd < 0) {
        return SimErrorCode::kInvalidState;
    }
    if (ftruncate(fd, static_cast<off_t>(total_bytes)) != 0) {
        close(fd);
        shm_unlink(shm_name.c_str());
        return SimErrorCode::kInvalidState;
    }

    void* mem = mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mem == MAP_FAILED) {
        close(fd);
        shm_unlink(shm_name.c_str());
        return SimErrorCode::kInvalidState;
    }

    // ftruncate() on a freshly created shm_open(O_CREAT|O_EXCL) file is POSIX zero-filled on
    // demand; zeroing only RingHeader avoids eagerly faulting tens/hundreds of MiB per client.
    std::memset(mem, 0, sizeof(RingHeader));
    auto* hdr = reinterpret_cast<RingHeader*>(mem);
    hdr->magic = kShmRingMagic;
    hdr->version = kShmRingVersion;
    hdr->slot_count = slot_count;
    hdr->slot_stride = slot_stride;
    hdr->slot_payload_bytes = slot_payload_bytes;
    hdr->reserved = 0;
    hdr->write_index.store(0, std::memory_order_relaxed);
    hdr->read_index.store(0, std::memory_order_release);

    shm_name_ = shm_name;
    fd_ = fd;
    mapped_ = mem;
    mapped_bytes_ = total_bytes;
    slot_count_ = slot_count;
    slot_stride_ = slot_stride;
    slot_payload_bytes_ = slot_payload_bytes;
    is_owner_ = true;
    return SimErrorCode::kOk;
}

SimErrorCode ShmRingChannel::Open(const std::string& shm_name) {
    if (shm_name.empty() || shm_name[0] != '/') {
        return SimErrorCode::kInvalidArgument;
    }
    Close();

    int fd = shm_open(shm_name.c_str(), O_RDWR, 0600);
    if (fd < 0) {
        return SimErrorCode::kNotFound;
    }
    struct stat st {};
    if (fstat(fd, &st) != 0 || st.st_size < 0 ||
        static_cast<size_t>(st.st_size) < sizeof(RingHeader)) {
        close(fd);
        return SimErrorCode::kInvalidState;
    }

    size_t total_bytes = static_cast<size_t>(st.st_size);
    void* mem = mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mem == MAP_FAILED) {
        close(fd);
        return SimErrorCode::kInvalidState;
    }

    auto* hdr = reinterpret_cast<const RingHeader*>(mem);
    if (hdr->magic != kShmRingMagic || hdr->version != kShmRingVersion) {
        munmap(mem, total_bytes);
        close(fd);
        return SimErrorCode::kUnsupportedSchemaVersion;
    }

    // Snapshot and strictly validate ring geometry against mapped_bytes_ (overflow-safe).
    const uint32_t slot_count = hdr->slot_count;
    const uint32_t slot_stride = hdr->slot_stride;
    const uint32_t slot_payload_bytes = hdr->slot_payload_bytes;
    const size_t avail_bytes = total_bytes - sizeof(RingHeader);
    if (slot_count == 0 || slot_stride <= sizeof(SlotHeader) ||
        (slot_stride % alignof(SlotHeader)) != 0 || slot_payload_bytes == 0 ||
        slot_payload_bytes > slot_stride - sizeof(SlotHeader) ||
        static_cast<size_t>(slot_count) > avail_bytes / static_cast<size_t>(slot_stride)) {
        munmap(mem, total_bytes);
        close(fd);
        return SimErrorCode::kInvalidState;
    }

    shm_name_ = shm_name;
    fd_ = fd;
    mapped_ = mem;
    mapped_bytes_ = total_bytes;
    slot_count_ = slot_count;
    slot_stride_ = slot_stride;
    slot_payload_bytes_ = slot_payload_bytes;
    is_owner_ = false;
    return SimErrorCode::kOk;
}

SimErrorCode ShmRingChannel::Push(const void* data, uint32_t size, uint64_t seq) {
    if (!mapped_ || slot_count_ == 0 || slot_stride_ <= sizeof(SlotHeader)) {
        return SimErrorCode::kInvalidState;
    }
    const size_t max_slot_payload =
        std::min<size_t>(slot_payload_bytes_, static_cast<size_t>(slot_stride_) - sizeof(SlotHeader));
    if (size > max_slot_payload || (size > 0 && !data)) {
        return SimErrorCode::kInvalidArgument;
    }

    auto* hdr = reinterpret_cast<RingHeader*>(mapped_);
    uint64_t w = hdr->write_index.load(std::memory_order_relaxed);
    uint64_t r = hdr->read_index.load(std::memory_order_acquire);
    if (w < r) {
        return SimErrorCode::kInvalidState;
    }
    if (w - r >= slot_count_) {
        return SimErrorCode::kBufferPoolExhausted;
    }

    size_t slot_idx = static_cast<size_t>(w % slot_count_);
    size_t slot_offset = sizeof(RingHeader) + slot_idx * static_cast<size_t>(slot_stride_);
    if (slot_offset > mapped_bytes_ ||
        sizeof(SlotHeader) + static_cast<size_t>(size) > mapped_bytes_ - slot_offset) {
        return SimErrorCode::kInvalidState;
    }

    auto* slot_ptr = reinterpret_cast<uint8_t*>(mapped_) + slot_offset;
    auto* shdr = reinterpret_cast<SlotHeader*>(slot_ptr);
    shdr->seq = seq;
    shdr->payload_len = size;
    shdr->reserved = 0;
    if (size > 0) {
        std::memcpy(slot_ptr + sizeof(SlotHeader), data, size);
    }
    hdr->write_index.store(w + 1, std::memory_order_release);
    return SimErrorCode::kOk;
}

SimErrorCode ShmRingChannel::Peek(ShmSpan* span_out) {
    if (!span_out) return SimErrorCode::kInvalidArgument;
    *span_out = ShmSpan{};
    if (!mapped_ || slot_count_ == 0 || slot_stride_ <= sizeof(SlotHeader)) {
        return SimErrorCode::kInvalidState;
    }
    auto* hdr = reinterpret_cast<RingHeader*>(mapped_);
    uint64_t r = hdr->read_index.load(std::memory_order_relaxed);
    uint64_t w = hdr->write_index.load(std::memory_order_acquire);
    if (r >= w) {
        return SimErrorCode::kNotFound;
    }

    size_t slot_idx = static_cast<size_t>(r % slot_count_);
    size_t slot_offset = sizeof(RingHeader) + slot_idx * static_cast<size_t>(slot_stride_);
    if (slot_offset > mapped_bytes_ || sizeof(SlotHeader) > mapped_bytes_ - slot_offset) {
        return SimErrorCode::kInvalidState;
    }

    const auto* slot_ptr = reinterpret_cast<const uint8_t*>(mapped_) + slot_offset;
    const auto* shdr = reinterpret_cast<const SlotHeader*>(slot_ptr);
    const uint32_t payload_len = shdr->payload_len;
    const uint64_t seq = shdr->seq;
    const size_t max_slot_payload =
        std::min<size_t>(slot_payload_bytes_, static_cast<size_t>(slot_stride_) - sizeof(SlotHeader));
    if (payload_len > max_slot_payload ||
        static_cast<size_t>(payload_len) > mapped_bytes_ - slot_offset - sizeof(SlotHeader)) {
        return SimErrorCode::kInvalidState;
    }

    span_out->data = (payload_len > 0) ? (slot_ptr + sizeof(SlotHeader)) : nullptr;
    span_out->size = payload_len;
    span_out->seq = seq;
    span_out->read_index = r;
    span_out->valid = true;
    return SimErrorCode::kOk;
}

SimErrorCode ShmRingChannel::Release(const ShmSpan& span) {
    if (!mapped_ || slot_count_ == 0) {
        return SimErrorCode::kInvalidState;
    }
    if (!span.valid) {
        return SimErrorCode::kInvalidArgument;
    }
    auto* hdr = reinterpret_cast<RingHeader*>(mapped_);
    uint64_t r = hdr->read_index.load(std::memory_order_relaxed);
    uint64_t w = hdr->write_index.load(std::memory_order_acquire);
    if (span.read_index != r || r >= w) {
        return SimErrorCode::kInvalidState;
    }
    hdr->read_index.store(r + 1, std::memory_order_release);
    return SimErrorCode::kOk;
}

SimErrorCode ShmRingChannel::Pop(std::vector<uint8_t>* out, uint64_t* seq_out) {
    if (!out) return SimErrorCode::kInvalidArgument;
    ShmSpan span{};
    SimErrorCode rc = Peek(&span);
    if (rc != SimErrorCode::kOk) {
        return rc;
    }
    out->resize(span.size);
    if (span.size > 0 && span.data) {
        std::memcpy(out->data(), span.data, span.size);
    }
    if (seq_out) *seq_out = span.seq;
    return Release(span);
}

void ShmRingChannel::Close() {
    if (mapped_) {
        munmap(mapped_, mapped_bytes_);
        mapped_ = nullptr;
        mapped_bytes_ = 0;
    }
    if (fd_ >= 0) {
        close(fd_);
        fd_ = -1;
    }
    if (is_owner_ && !shm_name_.empty()) {
        shm_unlink(shm_name_.c_str());
    }
    shm_name_.clear();
    slot_count_ = 0;
    slot_stride_ = 0;
    slot_payload_bytes_ = 0;
    is_owner_ = false;
}

uint32_t ShmRingChannel::SlotCount() const {
    return mapped_ ? slot_count_ : 0u;
}

uint32_t ShmRingChannel::SlotPayloadBytes() const {
    return mapped_ ? slot_payload_bytes_ : 0u;
}

uint32_t ShmRingChannel::PendingCount() const {
    if (!mapped_ || slot_count_ == 0) return 0u;
    const auto* hdr = reinterpret_cast<const RingHeader*>(mapped_);
    const uint64_t w = hdr->write_index.load(std::memory_order_acquire);
    const uint64_t r = hdr->read_index.load(std::memory_order_acquire);
    if (w <= r) return 0u;
    const uint64_t diff = w - r;
    return diff > slot_count_ ? slot_count_ : static_cast<uint32_t>(diff);
}

uint32_t ShmRingChannel::FreeCount() const {
    if (!mapped_ || slot_count_ == 0) return 0u;
    const uint32_t pending = PendingCount();
    return pending >= slot_count_ ? 0u : (slot_count_ - pending);
}

}  // namespace gs
