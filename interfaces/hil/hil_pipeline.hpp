#pragma once

#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"

namespace gs {

struct HilStreamSpec {
    std::string camera_id;
    uint32_t stream_id = 0;
    uint8_t bit_index = 0;  // [0..63] frozen bit position in due_stream_bitmap
    int64_t rate_num = 30;
    int64_t rate_den = 1;
    RationalTime phase{0, 1};
    uint32_t width = 1920;
    uint32_t height = 1080;
    PixelFormat pixel_format = PixelFormat::kRGB24;
    uint32_t stride_bytes = 1920 * 3;
    uint32_t frame_bytes = 1920 * 1080 * 3;
    uint32_t priority = 0;  // Smaller value = higher priority for EDF tie-breaking
};

struct HilDeadlineBudget {
    int64_t compute_deadline_ns = 30000000LL;   // e.g. 30 ms relative to T
    int64_t delivery_deadline_ns = 40000000LL;  // L relative to T
    int64_t ack_deadline_ns = 45000000LL;       // Ack limit relative to T (>= L)
    int64_t control_deadline_ns = 60000000LL;   // Control effective limit relative to T
    bool control_applicable = false;
    int64_t max_ptp_error_bound_ns = 1000000LL;  // 1 ms max PTP clock error bound
};

struct PtpClockStatus {
    bool locked = true;
    uint32_t mapping_version = 1;
    int64_t offset_ns = 0;
    int64_t error_bound_ns = 0;
};

// Pre-run handshake freezing stream catalog, bit order, formats, and config/calibration versions.
class HilStreamCatalog {
public:
    RunBatchId run_batch = 1;
    uint32_t sync_group_id = 1;
    uint32_t config_version = 1;
    uint32_t calibration_version = 1;
    bool strict_mode = true;
    HilDeadlineBudget budget{};

    SimErrorCode AddStream(const HilStreamSpec& spec);
    SimErrorCode Freeze();
    bool IsFrozen() const { return frozen_; }

    const std::vector<HilStreamSpec>& Streams() const { return streams_; }
    const HilStreamSpec* FindByStreamId(uint32_t stream_id) const;
    const HilStreamSpec* FindByBitIndex(uint8_t bit_index) const;

private:
    bool frozen_ = false;
    std::vector<HilStreamSpec> streams_;
    std::unordered_map<uint32_t, size_t> id_to_idx_;
    std::unordered_map<uint8_t, size_t> bit_to_idx_;
};

struct FrameGroupKey {
    RunBatchId run_batch = 0;
    uint32_t sync_group_id = 0;
    uint64_t frame_group_id = 0;
    RationalTime sample_time{};

    bool operator==(const FrameGroupKey& o) const {
        return run_batch == o.run_batch && sync_group_id == o.sync_group_id &&
               frame_group_id == o.frame_group_id && sample_time == o.sample_time;
    }
};

struct FrameGroupManifest {
    FrameGroupKey key{};
    int64_t release_wall_ns = 0;  // Scheduled absolute release time T
    uint64_t due_stream_bitmap = 0;
    uint32_t pacing_version = 1;
    uint32_t config_version = 1;
    uint32_t calibration_version = 1;
};

struct PacingUpdate {
    RunBatchId run_batch = 0;
    uint32_t pacing_version = 1;
    uint64_t first_affected_unreleased_group_id = 1;
    int64_t cumulative_offset_ns = 0;
};

struct PacingApplyResult {
    SimErrorCode status = SimErrorCode::kOk;
    bool duplicate_ignored = false;
    bool needs_resync = false;
    size_t updated_future_groups = 0;
};

// Exact mixed-rate FrameGroupId + due-stream bitmap scheduler.
class HilFrameGroupScheduler {
public:
    HilFrameGroupScheduler(const HilStreamCatalog& catalog, int64_t t0_wall_ns = 0);

    // Generate next chronological frame group with exact due-stream bitmap.
    FrameGroupManifest NextFrameGroup();

    // Non-strict pacing shift: applies ONLY to future unreleased groups.
    SimErrorCode ApplyPacingShift(int64_t delta_offset_ns, PacingUpdate* update_out);

    uint32_t CurrentPacingVersion() const { return pacing_version_; }
    int64_t CumulativeOffsetNs() const { return cumulative_offset_ns_; }
    uint64_t LastGeneratedGroupId() const { return next_group_id_ - 1; }

private:
    const HilStreamCatalog& catalog_;
    int64_t t0_wall_ns_ = 0;
    int64_t cumulative_offset_ns_ = 0;
    uint32_t pacing_version_ = 1;
    uint64_t next_group_id_ = 1;
    std::vector<uint64_t> next_stream_seq_;
};

struct HilSendTask {
    uint64_t frame_group_id = 0;
    uint32_t stream_id = 0;
    std::string camera_id;
    uint64_t sample_id = 0;
    uint64_t stream_seq = 0;
    int64_t deadline_ns = 0;
    uint32_t priority = 0;  // Smaller = higher priority
    int64_t ready_wall_ns = 0;
    uint64_t effective_bit_rate_bps = 25000000000ULL;  // 25 GbE default
    BufferLease lease{};
    std::vector<uint8_t> payload;
    bool sample_valid = true;
};

struct HilSendRecord {
    HilSendTask task;
    int64_t queue_enter_ns = 0;
    int64_t send_start_ns = 0;
    int64_t send_finish_ns = 0;
};

struct HilFrameFragment {
    FrameGroupKey key{};
    std::string camera_id;
    uint32_t stream_id = 0;
    uint64_t sample_id = 0;
    uint64_t stream_seq = 0;
    uint32_t pacing_version = 1;
    uint32_t config_version = 1;
    uint32_t calibration_version = 1;
    uint64_t snapshot_id = 0;
    PixelFormat pixel_format = PixelFormat::kRGB24;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t stride_bytes = 0;
    uint32_t total_bytes = 0;
    uint32_t fragment_offset = 0;
    uint32_t fragment_length = 0;
    uint32_t stream_checksum = 0;
    bool sample_valid = true;
    std::vector<uint8_t> data;
};

// Single-link Earliest-Deadline-First (EDF) sender with priority & stream_id tie-breaking.
class HilEdfSender {
public:
    explicit HilEdfSender(size_t max_queue_size = 256, size_t high_watermark = 192);

    SimErrorCode Enqueue(HilSendTask task, int64_t now_wall_ns);
    // Selects highest-urgency ready task (deadline_ns, priority, stream_id, frame_group_id)
    // and computes single-link serialization window.
    bool DispatchNext(int64_t current_wall_ns, HilSendRecord* record_out);
    void Reset();

    size_t QueueSize() const { return queue_.size(); }
    bool HighWatermarkReached() const { return queue_.size() >= high_watermark_; }
    uint64_t HighWatermarkHitCount() const { return high_watermark_hits_; }
    int64_t LinkFreeNs() const { return link_free_ns_; }
    uint64_t ShedExpiredCount() const { return shed_expired_count_; }

    static uint32_t ComputeChecksum(const uint8_t* data, size_t len);
    static uint32_t ComputeChecksum(const std::vector<uint8_t>& data);
    static HilFrameFragment MakeInvalidFragment(const FrameGroupManifest& manifest,
                                                const HilStreamSpec& spec,
                                                uint64_t sample_id,
                                                uint64_t stream_seq,
                                                uint64_t snapshot_id);
    static std::vector<HilFrameFragment> FragmentPayload(const FrameGroupManifest& manifest,
                                                         const HilStreamSpec& spec,
                                                         uint64_t sample_id,
                                                         uint64_t stream_seq,
                                                         uint64_t snapshot_id,
                                                         const std::vector<uint8_t>& payload,
                                                         uint32_t mtu_bytes);

private:
    struct QueuedItem {
        HilSendTask task;
        int64_t queue_enter_ns = 0;
    };

    size_t max_queue_size_ = 256;
    size_t high_watermark_ = 192;
    int64_t link_free_ns_ = 0;
    uint64_t shed_expired_count_ = 0;
    uint64_t high_watermark_hits_ = 0;
    std::vector<QueuedItem> queue_;
};

struct DeliveryAck {
    RunBatchId run_batch = 0;
    FrameGroupKey key{};
    uint32_t pacing_version = 1;
    uint64_t due_stream_bitmap = 0;
    uint64_t missing_stream_bitmap = 0;
    int64_t available_wall_ns = 0;
    uint32_t clock_mapping_version = 1;
    int64_t clock_error_bound_ns = 0;
    bool measurement_valid = true;
    SimErrorCode status = SimErrorCode::kOk;
    std::string reason;
};

struct AssembledStreamFrame {
    uint32_t stream_id = 0;
    std::string camera_id;
    uint64_t sample_id = 0;
    uint64_t stream_seq = 0;
    uint64_t snapshot_id = 0;
    PixelFormat pixel_format = PixelFormat::kRGB24;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t stride_bytes = 0;
    std::vector<uint8_t> data;
};

struct AssembledFrameGroup {
    FrameGroupKey key{};
    uint64_t due_stream_bitmap = 0;
    int64_t release_wall_ns = 0;
    int64_t available_wall_ns = 0;
    uint32_t pacing_version = 1;
    std::unordered_map<uint32_t, AssembledStreamFrame> streams;
};

// Receiver-side atomic group assembler keyed by (run_batch, sync_group, frame_group_id, sample_time).
// Enforces fragment bounds/conflict/duplicate/gap checks, strict group-order atomic delivery,
// whole-group failure without cross-group frame borrowing or stale padding, and pacing_version rules.
// Uses a pre-allocated reusable slab/buffer pool to eliminate per-frame heap allocation churn.
class HilFrameAssembler {
public:
    explicit HilFrameAssembler(const HilStreamCatalog& catalog, size_t max_open_groups = 64);

    SimErrorCode RegisterExpectedGroup(const FrameGroupManifest& manifest);
    SimErrorCode MarkGroupReleased(uint64_t frame_group_id, int64_t scheduled_release_wall_ns);
    PacingApplyResult ApplyPacingUpdate(const PacingUpdate& update);
    void SetPtpStatus(const PtpClockStatus& ptp);

    SimErrorCode IngestFragment(const HilFrameFragment& frag, int64_t now_wall_ns);
    // Zero-copy fragment payload ingestion from an external span (e.g., ShmRingChannel::Peek).
    SimErrorCode IngestFragmentView(const HilFrameFragment& meta,
                                    const uint8_t* payload_data,
                                    uint32_t payload_len,
                                    int64_t now_wall_ns);
    void CheckTimeouts(int64_t now_wall_ns);

    std::vector<AssembledFrameGroup> TakeDeliveredGroups();
    std::vector<DeliveryAck> TakeDeliveryAcks();

    // Return consumed frame buffers back to the internal slab pool for zero-alloc reuse.
    void RecycleBuffer(std::vector<uint8_t>&& buf);
    void RecycleFrameGroup(AssembledFrameGroup&& group);

    std::optional<int64_t> GetGroupScheduledReleaseNs(uint64_t frame_group_id) const;
    size_t OpenGroupCount() const { return groups_.size(); }
    uint32_t CurrentPacingVersion() const { return current_pacing_version_; }
    uint64_t NextDeliverGroupId() const { return next_deliver_group_id_; }
    uint64_t RejectedLateFragments() const { return rejected_late_fragments_; }
    uint64_t DuplicateFragmentsIgnored() const { return duplicate_fragments_ignored_; }
    uint64_t BufferPoolHits() const { return buffer_pool_hits_; }
    uint64_t BufferPoolMisses() const { return buffer_pool_misses_; }
    size_t BufferPoolAvailable() const { return buffer_pool_.size(); }

private:
    static constexpr size_t kMaxRecentClosedGroups = 4096;

    struct StreamAssembly {
        uint32_t stream_id = 0;
        std::string camera_id;
        uint64_t sample_id = 0;
        uint64_t stream_seq = 0;
        uint64_t snapshot_id = 0;
        PixelFormat pixel_format = PixelFormat::kRGB24;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t stride_bytes = 0;
        uint32_t total_bytes = 0;
        uint32_t expected_checksum = 0;
        uint32_t received_bytes = 0;
        bool initialized = false;
        bool complete = false;
        std::vector<uint8_t> data;
        // Sorted non-overlapping half-open received byte ranges [start, end).
        std::vector<std::pair<uint32_t, uint32_t>> received_ranges;
    };

    struct GroupEntry {
        FrameGroupManifest manifest;
        bool released = false;
        bool timer_armed = false;
        bool closed = false;
        bool failed = false;
        SimErrorCode fail_code = SimErrorCode::kOk;
        std::string fail_reason;
        uint64_t received_stream_bitmap = 0;
        std::unordered_map<uint32_t, StreamAssembly> streams;
    };

    std::vector<uint8_t> AcquireBuffer(uint32_t required_bytes);
    void RecycleGroupEntryBuffers(GroupEntry& g);
    void FailGroup(GroupEntry& g, SimErrorCode code, const std::string& reason);
    void AdvanceDeliveries(int64_t now_wall_ns);
    void RecordClosedGroup(uint64_t group_id);
    bool IsGroupClosed(uint64_t group_id) const;
    bool IsPtpValid() const;

    const HilStreamCatalog& catalog_;
    size_t max_open_groups_ = 64;
    PtpClockStatus ptp_{};
    uint32_t current_pacing_version_ = 1;
    int64_t current_cumulative_offset_ns_ = 0;
    uint64_t next_deliver_group_id_ = 1;
    uint64_t rejected_late_fragments_ = 0;
    uint64_t duplicate_fragments_ignored_ = 0;

    // Pre-allocated reusable frame buffer pool (eliminates per-group heap churn).
    size_t max_pool_buffers_ = 32;
    std::vector<std::vector<uint8_t>> buffer_pool_;
    uint64_t buffer_pool_hits_ = 0;
    uint64_t buffer_pool_misses_ = 0;

    std::map<uint64_t, GroupEntry> groups_;
    std::deque<uint64_t> recent_closed_order_;
    std::unordered_set<uint64_t> recent_closed_groups_;
    std::vector<AssembledFrameGroup> delivered_groups_;
    std::vector<DeliveryAck> pending_acks_;
};

struct GroupDeadlineVerdict {
    uint64_t frame_group_id = 0;
    int64_t release_wall_ns = 0;
    uint32_t pacing_version = 1;
    bool compute_recorded = false;
    bool compute_ok = true;
    int64_t compute_latency_ns = 0;

    bool delivery_ack_received = false;
    bool delivery_fact_unknown = false;
    bool delivery_ok = false;
    int64_t delivery_latency_ns = 0;

    bool ack_ok = false;
    int64_t ack_latency_ns = 0;
    bool late_ack_diagnostic_recorded = false;

    bool control_recorded = false;
    bool control_ok = true;
    int64_t control_latency_ns = 0;

    bool measurement_valid = true;
    bool finalized = false;
    SimErrorCode status = SimErrorCode::kOk;
    std::string reason;
};

struct HilDeadlineSummary {
    uint64_t total_groups = 0;
    uint64_t passed_groups = 0;
    uint64_t delivery_misses = 0;
    uint64_t ack_timeouts = 0;
    uint64_t compute_misses = 0;
    uint64_t control_misses = 0;
    uint64_t invalid_measurements = 0;
    uint64_t longest_consecutive_misses = 0;
};

// 4-deadline monitor (compute, delivery, ack, control) + PTP validity check (P1-3).
class HilDeadlineMonitor {
public:
    explicit HilDeadlineMonitor(const HilStreamCatalog& catalog, size_t max_entries = 4096);

    void SetPtpStatus(const PtpClockStatus& ptp);
    void RecordGroupScheduled(const FrameGroupManifest& manifest);
    void RecordComputeDone(uint64_t frame_group_id, int64_t compute_done_wall_ns);
    void RecordDeliveryAck(const DeliveryAck& ack, int64_t ack_received_wall_ns);
    void RecordControlEffective(uint64_t frame_group_id, int64_t control_effective_wall_ns);
    void EvaluateAckTimeouts(int64_t now_wall_ns);

    // Non-strict pacing update for monitor entries of unreleased future groups only.
    PacingApplyResult ApplyPacingUpdate(const PacingUpdate& update);
    void MarkGroupReleased(uint64_t frame_group_id);

    std::optional<GroupDeadlineVerdict> GetVerdict(uint64_t frame_group_id) const;
    HilDeadlineSummary GetSummary() const;
    bool IsAuthorizationFrozen() const { return authorization_frozen_; }
    size_t EntryCount() const { return entries_.size(); }

private:
    struct Entry {
        GroupDeadlineVerdict verdict;
        bool released = false;
    };

    static void AccumulateVerdict(const GroupDeadlineVerdict& v,
                                  HilDeadlineSummary* summary,
                                  uint64_t* cur_consec);
    void EvictOldestIfNeeded();
    bool IsPtpValid(int64_t extra_error_bound_ns = 0) const;

    const HilStreamCatalog& catalog_;
    size_t max_entries_ = 4096;
    PtpClockStatus ptp_{};
    uint32_t current_pacing_version_ = 1;
    int64_t current_cumulative_offset_ns_ = 0;
    bool authorization_frozen_ = false;
    HilDeadlineSummary evicted_summary_{};
    uint64_t evicted_trailing_consec_misses_ = 0;
    std::map<uint64_t, Entry> entries_;
};

}  // namespace gs
