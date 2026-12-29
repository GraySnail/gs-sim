#include "interfaces/hil/hil_pipeline.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace gs {

namespace {

bool ValidatePixelLayout(const HilStreamSpec& spec) {
    if (spec.width == 0 || spec.height == 0 || spec.frame_bytes == 0) return false;
    switch (spec.pixel_format) {
        case PixelFormat::kRGB24: {
            uint32_t min_stride = spec.width * 3u;
            return spec.stride_bytes >= min_stride &&
                   spec.frame_bytes >= spec.stride_bytes * spec.height;
        }
        case PixelFormat::kRGBA32: {
            uint32_t min_stride = spec.width * 4u;
            return spec.stride_bytes >= min_stride &&
                   spec.frame_bytes >= spec.stride_bytes * spec.height;
        }
        case PixelFormat::kNV12:
        case PixelFormat::kYUV420: {
            if ((spec.width & 1u) != 0u || (spec.height & 1u) != 0u) return false;
            uint32_t min_stride = spec.width;
            uint32_t min_bytes = spec.stride_bytes * spec.height * 3u / 2u;
            return spec.stride_bytes >= min_stride && spec.frame_bytes >= min_bytes;
        }
    }
    return false;
}

int64_t ComputeTxDurationNs(size_t bytes, uint64_t bit_rate_bps) {
    if (bytes == 0 || bit_rate_bps == 0) return 0;
    __int128 bits_ns = static_cast<__int128>(bytes) * 8 * 1000000000LL;
    __int128 denom = static_cast<__int128>(bit_rate_bps);
    __int128 dur = (bits_ns + denom - 1) / denom;  // ceiling
    return static_cast<int64_t>(dur);
}

}  // namespace

// ============================================================================
// HilStreamCatalog
// ============================================================================

SimErrorCode HilStreamCatalog::AddStream(const HilStreamSpec& spec) {
    if (frozen_) return SimErrorCode::kInvalidState;
    if (spec.camera_id.empty() || spec.stream_id == 0 || spec.bit_index >= 64) {
        return SimErrorCode::kInvalidArgument;
    }
    if (spec.rate_num <= 0 || spec.rate_den <= 0) {
        return SimErrorCode::kInvalidFrequency;
    }
    if (!ValidatePixelLayout(spec)) {
        return SimErrorCode::kInvalidPixelLayout;
    }
    if (id_to_idx_.count(spec.stream_id) > 0 || bit_to_idx_.count(spec.bit_index) > 0) {
        return SimErrorCode::kInvalidArgument;
    }
    size_t idx = streams_.size();
    streams_.push_back(spec);
    id_to_idx_[spec.stream_id] = idx;
    bit_to_idx_[spec.bit_index] = idx;
    return SimErrorCode::kOk;
}

SimErrorCode HilStreamCatalog::Freeze() {
    if (frozen_) return SimErrorCode::kOk;
    if (streams_.empty()) return SimErrorCode::kInvalidArgument;
    if (strict_mode) {
        if (budget.compute_deadline_ns <= 0 || budget.delivery_deadline_ns <= 0 ||
            budget.ack_deadline_ns <= 0 || budget.ack_deadline_ns < budget.delivery_deadline_ns) {
            return SimErrorCode::kInvalidArgument;
        }
        if (budget.control_applicable && budget.control_deadline_ns <= 0) {
            return SimErrorCode::kInvalidArgument;
        }
    }
    frozen_ = true;
    return SimErrorCode::kOk;
}

const HilStreamSpec* HilStreamCatalog::FindByStreamId(uint32_t stream_id) const {
    auto it = id_to_idx_.find(stream_id);
    return it == id_to_idx_.end() ? nullptr : &streams_[it->second];
}

const HilStreamSpec* HilStreamCatalog::FindByBitIndex(uint8_t bit_index) const {
    auto it = bit_to_idx_.find(bit_index);
    return it == bit_to_idx_.end() ? nullptr : &streams_[it->second];
}

// ============================================================================
// HilFrameGroupScheduler
// ============================================================================

HilFrameGroupScheduler::HilFrameGroupScheduler(const HilStreamCatalog& catalog, int64_t t0_wall_ns)
    : catalog_(catalog),
      t0_wall_ns_(t0_wall_ns),
      next_stream_seq_(catalog.Streams().size(), 1) {}

FrameGroupManifest HilFrameGroupScheduler::NextFrameGroup() {
    const auto& streams = catalog_.Streams();
    std::vector<RationalTime> next_times(streams.size());
    RationalTime t_min(std::numeric_limits<int64_t>::max(), 1);

    for (size_t i = 0; i < streams.size(); ++i) {
        next_times[i] = RationalTime::ReleaseAt(streams[i].phase, streams[i].rate_num,
                                                streams[i].rate_den, next_stream_seq_[i]);
        if (i == 0 || next_times[i] < t_min) {
            t_min = next_times[i];
        }
    }

    uint64_t due_bitmap = 0;
    for (size_t i = 0; i < streams.size(); ++i) {
        if (next_times[i] == t_min) {
            due_bitmap |= (1ULL << streams[i].bit_index);
            next_stream_seq_[i] += 1;
        }
    }

    FrameGroupManifest m;
    m.key.run_batch = catalog_.run_batch;
    m.key.sync_group_id = catalog_.sync_group_id;
    m.key.frame_group_id = next_group_id_++;
    m.key.sample_time = t_min;
    m.release_wall_ns = t0_wall_ns_ + t_min.ToNanosecondsFloor() + cumulative_offset_ns_;
    m.due_stream_bitmap = due_bitmap;
    m.pacing_version = pacing_version_;
    m.config_version = catalog_.config_version;
    m.calibration_version = catalog_.calibration_version;
    return m;
}

SimErrorCode HilFrameGroupScheduler::ApplyPacingShift(int64_t delta_offset_ns,
                                                      PacingUpdate* update_out) {
    if (catalog_.strict_mode) {
        return SimErrorCode::kInvalidState;
    }
    if (delta_offset_ns < 0) {
        return SimErrorCode::kInvalidArgument;
    }
    cumulative_offset_ns_ += delta_offset_ns;
    pacing_version_ += 1;
    if (update_out) {
        update_out->run_batch = catalog_.run_batch;
        update_out->pacing_version = pacing_version_;
        update_out->first_affected_unreleased_group_id = next_group_id_;
        update_out->cumulative_offset_ns = cumulative_offset_ns_;
    }
    return SimErrorCode::kOk;
}

// ============================================================================
// HilEdfSender
// ============================================================================

HilEdfSender::HilEdfSender(size_t max_queue_size, size_t high_watermark)
    : max_queue_size_(max_queue_size), high_watermark_(high_watermark) {}

SimErrorCode HilEdfSender::Enqueue(HilSendTask task, int64_t now_wall_ns) {
    if (queue_.size() >= max_queue_size_) {
        return SimErrorCode::kBufferPoolExhausted;
    }
    queue_.push_back(QueuedItem{std::move(task), now_wall_ns});
    return SimErrorCode::kOk;
}

bool HilEdfSender::DispatchNext(int64_t current_wall_ns, HilSendRecord* record_out) {
    if (queue_.empty()) return false;

    // Select among tasks ready by current_wall_ns using EDF + priority + stream_id + frame_group_id.
    size_t best_idx = queue_.size();
    for (size_t i = 0; i < queue_.size(); ++i) {
        const auto& t = queue_[i].task;
        if (t.ready_wall_ns > current_wall_ns) continue;
        if (best_idx == queue_.size()) {
            best_idx = i;
            continue;
        }
        const auto& b = queue_[best_idx].task;
        bool better = false;
        if (t.deadline_ns != b.deadline_ns) {
            better = t.deadline_ns < b.deadline_ns;
        } else if (t.priority != b.priority) {
            better = t.priority < b.priority;
        } else if (t.stream_id != b.stream_id) {
            better = t.stream_id < b.stream_id;
        } else {
            better = t.frame_group_id < b.frame_group_id;
        }
        if (better) best_idx = i;
    }

    if (best_idx == queue_.size()) return false;

    QueuedItem chosen = std::move(queue_[best_idx]);
    queue_.erase(queue_.begin() + static_cast<std::ptrdiff_t>(best_idx));

    int64_t start_ns = std::max(chosen.task.ready_wall_ns, link_free_ns_);
    int64_t dur_ns =
        ComputeTxDurationNs(chosen.task.payload.size(), chosen.task.effective_bit_rate_bps);
    int64_t finish_ns = start_ns + dur_ns;
    link_free_ns_ = finish_ns;

    if (record_out) {
        record_out->task = std::move(chosen.task);
        record_out->queue_enter_ns = chosen.queue_enter_ns;
        record_out->send_start_ns = start_ns;
        record_out->send_finish_ns = finish_ns;
    }
    return true;
}

uint32_t HilEdfSender::ComputeChecksum(const std::vector<uint8_t>& data) {
    uint32_t h = 2166136261u;
    for (uint8_t b : data) {
        h ^= b;
        h *= 16777619u;
    }
    return h == 0 ? 1u : h;
}

std::vector<HilFrameFragment> HilEdfSender::FragmentPayload(
    const FrameGroupManifest& manifest,
    const HilStreamSpec& spec,
    uint64_t sample_id,
    uint64_t stream_seq,
    uint64_t snapshot_id,
    const std::vector<uint8_t>& payload,
    uint32_t mtu_bytes) {
    std::vector<HilFrameFragment> out;
    if (payload.empty() || mtu_bytes == 0) return out;

    uint32_t checksum = ComputeChecksum(payload);
    uint32_t total = static_cast<uint32_t>(payload.size());
    for (uint32_t off = 0; off < total; off += mtu_bytes) {
        uint32_t len = std::min(mtu_bytes, total - off);
        HilFrameFragment frag;
        frag.key = manifest.key;
        frag.camera_id = spec.camera_id;
        frag.stream_id = spec.stream_id;
        frag.sample_id = sample_id;
        frag.stream_seq = stream_seq;
        frag.pacing_version = manifest.pacing_version;
        frag.config_version = manifest.config_version;
        frag.calibration_version = manifest.calibration_version;
        frag.snapshot_id = snapshot_id;
        frag.pixel_format = spec.pixel_format;
        frag.width = spec.width;
        frag.height = spec.height;
        frag.stride_bytes = spec.stride_bytes;
        frag.total_bytes = total;
        frag.fragment_offset = off;
        frag.fragment_length = len;
        frag.stream_checksum = checksum;
        frag.sample_valid = true;
        frag.data.assign(payload.begin() + static_cast<std::ptrdiff_t>(off),
                         payload.begin() + static_cast<std::ptrdiff_t>(off + len));
        out.push_back(std::move(frag));
    }
    return out;
}

// ============================================================================
// HilFrameAssembler
// ============================================================================

HilFrameAssembler::HilFrameAssembler(const HilStreamCatalog& catalog, size_t max_open_groups)
    : catalog_(catalog), max_open_groups_(max_open_groups) {}

void HilFrameAssembler::SetPtpStatus(const PtpClockStatus& ptp) {
    ptp_ = ptp;
}

bool HilFrameAssembler::IsPtpValid() const {
    return ptp_.locked && ptp_.error_bound_ns <= catalog_.budget.max_ptp_error_bound_ns;
}

SimErrorCode HilFrameAssembler::RegisterExpectedGroup(const FrameGroupManifest& manifest) {
    if (manifest.key.run_batch != catalog_.run_batch ||
        manifest.key.sync_group_id != catalog_.sync_group_id) {
        return SimErrorCode::kInvalidArgument;
    }
    if (groups_.size() >= max_open_groups_) {
        return SimErrorCode::kBufferPoolExhausted;
    }
    if (groups_.count(manifest.key.frame_group_id) > 0) {
        return SimErrorCode::kOk;
    }
    GroupEntry entry;
    entry.manifest = manifest;
    // In strict mode, timers arm immediately from original absolute schedule T.
    // In non-strict mode, timers arm when actual release notification arrives.
    entry.released = catalog_.strict_mode;
    entry.timer_armed = catalog_.strict_mode;
    groups_[manifest.key.frame_group_id] = std::move(entry);
    return SimErrorCode::kOk;
}

SimErrorCode HilFrameAssembler::MarkGroupReleased(uint64_t frame_group_id,
                                                  int64_t scheduled_release_wall_ns) {
    auto it = groups_.find(frame_group_id);
    if (it == groups_.end()) return SimErrorCode::kNotFound;
    if (it->second.released || it->second.closed) {
        return SimErrorCode::kOk;  // Idempotent; never rewrite already-released T!
    }
    it->second.manifest.release_wall_ns = scheduled_release_wall_ns;
    it->second.released = true;
    it->second.timer_armed = true;
    return SimErrorCode::kOk;
}

PacingApplyResult HilFrameAssembler::ApplyPacingUpdate(const PacingUpdate& update) {
    PacingApplyResult res;
    if (catalog_.strict_mode) {
        res.status = SimErrorCode::kInvalidState;
        return res;
    }
    if (update.run_batch != catalog_.run_batch) {
        res.status = SimErrorCode::kInvalidArgument;
        return res;
    }
    if (update.pacing_version <= current_pacing_version_) {
        // Duplicate or stale pacing notification: idempotent ignore!
        res.status = SimErrorCode::kOk;
        res.duplicate_ignored = true;
        return res;
    }
    if (update.pacing_version > current_pacing_version_ + 1) {
        res.status = SimErrorCode::kInvalidState;
        res.needs_resync = true;
        return res;
    }

    int64_t delta_ns = update.cumulative_offset_ns - current_cumulative_offset_ns_;
    current_pacing_version_ = update.pacing_version;
    current_cumulative_offset_ns_ = update.cumulative_offset_ns;
    for (auto& kv : groups_) {
        GroupEntry& g = kv.second;
        // CRITICAL P1-3 RULE: ONLY update unreleased future groups; NEVER rewrite already-released!
        if (g.manifest.key.frame_group_id >= update.first_affected_unreleased_group_id &&
            !g.released && !g.closed) {
            g.manifest.release_wall_ns += delta_ns;
            g.manifest.pacing_version = update.pacing_version;
            res.updated_future_groups += 1;
        }
    }
    res.status = SimErrorCode::kOk;
    return res;
}

void HilFrameAssembler::FailGroup(GroupEntry& g, SimErrorCode code, const std::string& reason) {
    if (g.failed) return;
    g.failed = true;
    g.fail_code = code;
    g.fail_reason = reason;
}

SimErrorCode HilFrameAssembler::IngestFragment(const HilFrameFragment& frag, int64_t now_wall_ns) {
    if (frag.key.run_batch != catalog_.run_batch ||
        frag.key.sync_group_id != catalog_.sync_group_id) {
        ++rejected_late_fragments_;
        return SimErrorCode::kInvalidArgument;
    }

    auto git = groups_.find(frag.key.frame_group_id);
    if (git == groups_.end() || git->second.closed) {
        // Late fragment for already-closed or unknown group: strictly rejected, NEVER borrowed!
        ++rejected_late_fragments_;
        return SimErrorCode::kInvalidState;
    }

    GroupEntry& g = git->second;
    if (g.manifest.key.sample_time != frag.key.sample_time) {
        ++rejected_late_fragments_;
        return SimErrorCode::kInvalidArgument;
    }

    // Version conflict or invalid sample fails the ENTIRE group (no stale frame substitution).
    if (frag.config_version != catalog_.config_version ||
        frag.calibration_version != catalog_.calibration_version) {
        FailGroup(g, SimErrorCode::kInvalidState, "Config or calibration version mismatch");
        AdvanceDeliveries(now_wall_ns);
        return SimErrorCode::kInvalidState;
    }
    if (!frag.sample_valid) {
        FailGroup(g, SimErrorCode::kInvalidState, "Upstream sample marked invalid");
        AdvanceDeliveries(now_wall_ns);
        return SimErrorCode::kInvalidState;
    }

    const HilStreamSpec* spec = catalog_.FindByStreamId(frag.stream_id);
    if (!spec) return SimErrorCode::kNotFound;
    uint64_t bit = 1ULL << spec->bit_index;
    if ((g.manifest.due_stream_bitmap & bit) == 0) {
        return SimErrorCode::kInvalidArgument;  // Stream not due in this frame group.
    }

    // Fragment bounds check.
    if (frag.total_bytes == 0 || frag.fragment_length == 0 ||
        frag.data.size() != frag.fragment_length ||
        static_cast<uint64_t>(frag.fragment_offset) + frag.fragment_length > frag.total_bytes) {
        FailGroup(g, SimErrorCode::kInvalidArgument, "Fragment offset/length out of bounds");
        AdvanceDeliveries(now_wall_ns);
        return SimErrorCode::kInvalidArgument;
    }

    StreamAssembly& sa = g.streams[frag.stream_id];
    if (!sa.initialized) {
        sa.initialized = true;
        sa.stream_id = frag.stream_id;
        sa.camera_id = frag.camera_id;
        sa.sample_id = frag.sample_id;
        sa.stream_seq = frag.stream_seq;
        sa.snapshot_id = frag.snapshot_id;
        sa.pixel_format = frag.pixel_format;
        sa.width = frag.width;
        sa.height = frag.height;
        sa.stride_bytes = frag.stride_bytes;
        sa.total_bytes = frag.total_bytes;
        sa.expected_checksum = frag.stream_checksum;
        sa.data.assign(frag.total_bytes, 0);
        sa.received_mask.assign(frag.total_bytes, 0);
    } else if (sa.total_bytes != frag.total_bytes || sa.stream_seq != frag.stream_seq) {
        FailGroup(g, SimErrorCode::kInvalidArgument, "Conflicting stream metadata within group");
        AdvanceDeliveries(now_wall_ns);
        return SimErrorCode::kInvalidArgument;
    }

    bool all_already_present = true;
    for (uint32_t i = 0; i < frag.fragment_length; ++i) {
        uint32_t idx = frag.fragment_offset + i;
        if (sa.received_mask[idx] != 0) {
            if (sa.data[idx] != frag.data[i]) {
                FailGroup(g, SimErrorCode::kInvalidArgument,
                          "Conflicting byte payload in overlapping fragment");
                AdvanceDeliveries(now_wall_ns);
                return SimErrorCode::kInvalidArgument;
            }
        } else {
            all_already_present = false;
            sa.data[idx] = frag.data[i];
            sa.received_mask[idx] = 1;
            sa.received_bytes += 1;
        }
    }

    if (all_already_present) {
        ++duplicate_fragments_ignored_;
        return SimErrorCode::kOk;
    }

    if (sa.received_bytes == sa.total_bytes && !sa.complete) {
        if (sa.expected_checksum != 0) {
            uint32_t actual = HilEdfSender::ComputeChecksum(sa.data);
            if (actual != sa.expected_checksum) {
                FailGroup(g, SimErrorCode::kInvalidArgument, "Stream checksum verification failed");
                AdvanceDeliveries(now_wall_ns);
                return SimErrorCode::kInvalidArgument;
            }
        }
        sa.complete = true;
        g.received_stream_bitmap |= bit;
    }

    AdvanceDeliveries(now_wall_ns);
    return SimErrorCode::kOk;
}

void HilFrameAssembler::CheckTimeouts(int64_t now_wall_ns) {
    for (auto& kv : groups_) {
        GroupEntry& g = kv.second;
        if (g.closed || g.failed || !g.timer_armed) continue;
        if (g.received_stream_bitmap == g.manifest.due_stream_bitmap) continue;
        if (now_wall_ns > g.manifest.release_wall_ns + catalog_.budget.delivery_deadline_ns) {
            FailGroup(g, SimErrorCode::kRealtimeDeadlineExceeded,
                      "Frame group delivery deadline exceeded with missing streams");
        }
    }
    AdvanceDeliveries(now_wall_ns);
}

void HilFrameAssembler::AdvanceDeliveries(int64_t now_wall_ns) {
    while (true) {
        auto it = groups_.find(next_deliver_group_id_);
        if (it == groups_.end()) break;
        GroupEntry& g = it->second;
        if (g.closed) {
            next_deliver_group_id_ += 1;
            continue;
        }

        if (g.failed) {
            DeliveryAck ack;
            ack.run_batch = catalog_.run_batch;
            ack.key = g.manifest.key;
            ack.pacing_version = g.manifest.pacing_version;
            ack.due_stream_bitmap = g.manifest.due_stream_bitmap;
            ack.missing_stream_bitmap = g.manifest.due_stream_bitmap & ~g.received_stream_bitmap;
            ack.available_wall_ns = now_wall_ns;
            ack.clock_mapping_version = ptp_.mapping_version;
            ack.clock_error_bound_ns = ptp_.error_bound_ns;
            ack.measurement_valid = IsPtpValid();
            ack.status = g.fail_code;
            ack.reason = g.fail_reason;
            pending_acks_.push_back(std::move(ack));

            g.closed = true;
            next_deliver_group_id_ += 1;
            continue;
        }

        if (g.received_stream_bitmap != g.manifest.due_stream_bitmap) {
            // Strict group order: wait for this group before delivering any subsequent group.
            break;
        }

        // Complete! Check delivery deadline (includes wait caused by any earlier group blocking!).
        bool ptp_ok = IsPtpValid();
        bool deadline_ok =
            (!g.timer_armed) ||
            (now_wall_ns <= g.manifest.release_wall_ns + catalog_.budget.delivery_deadline_ns);

        DeliveryAck ack;
        ack.run_batch = catalog_.run_batch;
        ack.key = g.manifest.key;
        ack.pacing_version = g.manifest.pacing_version;
        ack.due_stream_bitmap = g.manifest.due_stream_bitmap;
        ack.missing_stream_bitmap = 0;
        ack.available_wall_ns = now_wall_ns;
        ack.clock_mapping_version = ptp_.mapping_version;
        ack.clock_error_bound_ns = ptp_.error_bound_ns;
        ack.measurement_valid = ptp_ok;

        if (!deadline_ok) {
            ack.status = SimErrorCode::kRealtimeDeadlineExceeded;
            ack.reason = "Group completed after delivery_deadline";
        } else if (!ptp_ok) {
            ack.status = SimErrorCode::kInvalidState;
            ack.reason = "PTP clock unlocked or error bound exceeded";
        } else {
            ack.status = SimErrorCode::kOk;
            AssembledFrameGroup out;
            out.key = g.manifest.key;
            out.due_stream_bitmap = g.manifest.due_stream_bitmap;
            out.release_wall_ns = g.manifest.release_wall_ns;
            out.available_wall_ns = now_wall_ns;
            out.pacing_version = g.manifest.pacing_version;
            for (auto& skv : g.streams) {
                AssembledStreamFrame sf;
                sf.stream_id = skv.second.stream_id;
                sf.camera_id = skv.second.camera_id;
                sf.sample_id = skv.second.sample_id;
                sf.stream_seq = skv.second.stream_seq;
                sf.snapshot_id = skv.second.snapshot_id;
                sf.pixel_format = skv.second.pixel_format;
                sf.width = skv.second.width;
                sf.height = skv.second.height;
                sf.stride_bytes = skv.second.stride_bytes;
                sf.data = std::move(skv.second.data);
                out.streams[sf.stream_id] = std::move(sf);
            }
            delivered_groups_.push_back(std::move(out));
        }

        pending_acks_.push_back(std::move(ack));
        g.closed = true;
        next_deliver_group_id_ += 1;
    }
}

std::vector<AssembledFrameGroup> HilFrameAssembler::TakeDeliveredGroups() {
    std::vector<AssembledFrameGroup> out = std::move(delivered_groups_);
    delivered_groups_.clear();
    return out;
}

std::vector<DeliveryAck> HilFrameAssembler::TakeDeliveryAcks() {
    std::vector<DeliveryAck> out = std::move(pending_acks_);
    pending_acks_.clear();
    return out;
}

std::optional<int64_t> HilFrameAssembler::GetGroupScheduledReleaseNs(
    uint64_t frame_group_id) const {
    auto it = groups_.find(frame_group_id);
    if (it == groups_.end()) return std::nullopt;
    return it->second.manifest.release_wall_ns;
}

// ============================================================================
// HilDeadlineMonitor (4 deadlines + PTP validity, P1-3)
// ============================================================================

HilDeadlineMonitor::HilDeadlineMonitor(const HilStreamCatalog& catalog) : catalog_(catalog) {}

void HilDeadlineMonitor::SetPtpStatus(const PtpClockStatus& ptp) {
    ptp_ = ptp;
}

bool HilDeadlineMonitor::IsPtpValid(int64_t extra_error_bound_ns) const {
    int64_t err = std::max(ptp_.error_bound_ns, extra_error_bound_ns);
    return ptp_.locked && err <= catalog_.budget.max_ptp_error_bound_ns;
}

void HilDeadlineMonitor::RecordGroupScheduled(const FrameGroupManifest& manifest) {
    Entry e;
    e.verdict.frame_group_id = manifest.key.frame_group_id;
    e.verdict.release_wall_ns = manifest.release_wall_ns;
    e.verdict.pacing_version = manifest.pacing_version;
    e.released = catalog_.strict_mode;
    entries_[manifest.key.frame_group_id] = e;
}

void HilDeadlineMonitor::MarkGroupReleased(uint64_t frame_group_id) {
    auto it = entries_.find(frame_group_id);
    if (it != entries_.end()) {
        it->second.released = true;
    }
}

PacingApplyResult HilDeadlineMonitor::ApplyPacingUpdate(const PacingUpdate& update) {
    PacingApplyResult res;
    if (catalog_.strict_mode) {
        res.status = SimErrorCode::kInvalidState;
        return res;
    }
    if (update.pacing_version <= current_pacing_version_) {
        res.status = SimErrorCode::kOk;
        res.duplicate_ignored = true;
        return res;
    }
    if (update.pacing_version > current_pacing_version_ + 1) {
        res.status = SimErrorCode::kInvalidState;
        res.needs_resync = true;
        return res;
    }
    int64_t delta_ns = update.cumulative_offset_ns - current_cumulative_offset_ns_;
    current_pacing_version_ = update.pacing_version;
    current_cumulative_offset_ns_ = update.cumulative_offset_ns;
    for (auto& kv : entries_) {
        Entry& e = kv.second;
        if (e.verdict.frame_group_id >= update.first_affected_unreleased_group_id && !e.released &&
            !e.verdict.finalized) {
            e.verdict.release_wall_ns += delta_ns;
            e.verdict.pacing_version = update.pacing_version;
            res.updated_future_groups += 1;
        }
    }
    res.status = SimErrorCode::kOk;
    return res;
}

void HilDeadlineMonitor::RecordComputeDone(uint64_t frame_group_id, int64_t compute_done_wall_ns) {
    auto it = entries_.find(frame_group_id);
    if (it == entries_.end()) return;
    auto& v = it->second.verdict;
    v.compute_recorded = true;
    v.compute_latency_ns = compute_done_wall_ns - v.release_wall_ns;
    v.compute_ok = (v.compute_latency_ns <= catalog_.budget.compute_deadline_ns);
    if (!v.compute_ok && !v.finalized) {
        v.status = SimErrorCode::kRealtimeDeadlineExceeded;
        v.reason = "compute_deadline exceeded";
        if (catalog_.strict_mode) authorization_frozen_ = true;
    }
}

void HilDeadlineMonitor::RecordDeliveryAck(const DeliveryAck& ack, int64_t ack_received_wall_ns) {
    auto it = entries_.find(ack.key.frame_group_id);
    if (it == entries_.end()) return;
    auto& v = it->second.verdict;

    // If ack_deadline already timed out and finalized, late ack only adds diagnostic info
    // and NEVER flips verdict back to PASS!
    if (v.finalized && v.status == SimErrorCode::kDeliveryAckTimeout) {
        v.late_ack_diagnostic_recorded = true;
        return;
    }

    v.delivery_ack_received = true;
    v.delivery_fact_unknown = false;
    v.delivery_latency_ns = ack.available_wall_ns - v.release_wall_ns;
    v.ack_latency_ns = ack_received_wall_ns - v.release_wall_ns;

    bool ptp_valid = ack.measurement_valid && IsPtpValid(ack.clock_error_bound_ns);
    v.measurement_valid = ptp_valid;

    v.delivery_ok = (ack.missing_stream_bitmap == 0) &&
                    (ack.status == SimErrorCode::kOk ||
                     ack.status == SimErrorCode::kRealtimeDeadlineExceeded) &&
                    (v.delivery_latency_ns <= catalog_.budget.delivery_deadline_ns) &&
                    (ack.status == SimErrorCode::kOk);
    v.ack_ok = (v.ack_latency_ns <= catalog_.budget.ack_deadline_ns);

    if (!ptp_valid) {
        v.status = SimErrorCode::kInvalidState;
        v.reason = "PTP clock unlocked or error bound exceeded (measurement invalid)";
        v.finalized = true;
        if (catalog_.strict_mode) authorization_frozen_ = true;
        return;
    }

    if (!v.ack_ok) {
        v.status = SimErrorCode::kDeliveryAckTimeout;
        v.reason = "ack_deadline exceeded";
        v.finalized = true;
        if (catalog_.strict_mode) authorization_frozen_ = true;
        return;
    }

    if (!v.delivery_ok) {
        v.status = SimErrorCode::kRealtimeDeadlineExceeded;
        v.reason = ack.missing_stream_bitmap != 0
                       ? "Missing streams in frame group"
                       : "delivery_deadline exceeded";
        v.finalized = true;
        if (catalog_.strict_mode) authorization_frozen_ = true;
        return;
    }

    if (v.compute_recorded && !v.compute_ok) {
        v.status = SimErrorCode::kRealtimeDeadlineExceeded;
        v.reason = "compute_deadline exceeded";
        v.finalized = true;
        if (catalog_.strict_mode) authorization_frozen_ = true;
        return;
    }

    if (!catalog_.budget.control_applicable || (v.control_recorded && v.control_ok)) {
        v.status = SimErrorCode::kOk;
        v.finalized = true;
    }
}

void HilDeadlineMonitor::RecordControlEffective(uint64_t frame_group_id,
                                                int64_t control_effective_wall_ns) {
    auto it = entries_.find(frame_group_id);
    if (it == entries_.end()) return;
    auto& v = it->second.verdict;
    v.control_recorded = true;
    v.control_latency_ns = control_effective_wall_ns - v.release_wall_ns;
    v.control_ok = (!catalog_.budget.control_applicable) ||
                   (v.control_latency_ns <= catalog_.budget.control_deadline_ns);

    if (!v.control_ok) {
        v.status = SimErrorCode::kRealtimeDeadlineExceeded;
        v.reason = "control_deadline exceeded";
        v.finalized = true;
        if (catalog_.strict_mode) authorization_frozen_ = true;
    } else if (v.delivery_ack_received && v.delivery_ok && v.ack_ok && v.measurement_valid &&
               (!v.compute_recorded || v.compute_ok)) {
        v.status = SimErrorCode::kOk;
        v.finalized = true;
    }
}

void HilDeadlineMonitor::EvaluateAckTimeouts(int64_t now_wall_ns) {
    for (auto& kv : entries_) {
        Entry& e = kv.second;
        if (!e.released || e.verdict.finalized || e.verdict.delivery_ack_received) continue;
        if (now_wall_ns > e.verdict.release_wall_ns + catalog_.budget.ack_deadline_ns) {
            e.verdict.delivery_fact_unknown = true;
            e.verdict.ack_ok = false;
            e.verdict.delivery_ok = false;
            e.verdict.status = SimErrorCode::kDeliveryAckTimeout;
            e.verdict.reason = "No valid DeliveryAck received before ack_deadline";
            e.verdict.finalized = true;
            if (catalog_.strict_mode) {
                authorization_frozen_ = true;
            }
        }
    }
}

std::optional<GroupDeadlineVerdict> HilDeadlineMonitor::GetVerdict(uint64_t frame_group_id) const {
    auto it = entries_.find(frame_group_id);
    if (it == entries_.end()) return std::nullopt;
    return it->second.verdict;
}

HilDeadlineSummary HilDeadlineMonitor::GetSummary() const {
    HilDeadlineSummary s;
    uint64_t cur_consec = 0;
    for (const auto& kv : entries_) {
        const auto& v = kv.second.verdict;
        s.total_groups += 1;
        if (!v.measurement_valid) {
            s.invalid_measurements += 1;
            cur_consec += 1;
            s.longest_consecutive_misses = std::max(s.longest_consecutive_misses, cur_consec);
            continue;
        }
        if (v.finalized && v.status == SimErrorCode::kOk) {
            s.passed_groups += 1;
            cur_consec = 0;
        } else {
            if (v.status == SimErrorCode::kDeliveryAckTimeout) {
                s.ack_timeouts += 1;
            } else if (v.compute_recorded && !v.compute_ok) {
                s.compute_misses += 1;
            } else if (v.control_recorded && !v.control_ok) {
                s.control_misses += 1;
            } else {
                s.delivery_misses += 1;
            }
            cur_consec += 1;
            s.longest_consecutive_misses = std::max(s.longest_consecutive_misses, cur_consec);
        }
    }
    return s;
}

}  // namespace gs
