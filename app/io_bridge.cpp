#include "app/io_bridge.hpp"

#include <algorithm>
#include <cstring>

#include "interfaces/hil/hil_pipeline.hpp"
#include "interfaces/server/sim_server_io.hpp"
#include "interfaces/shared_memory/buffer_lease_pool.hpp"

namespace gs {
namespace app {

namespace {

uint32_t EstimateFrameBytes(PixelFormat fmt, uint32_t w, uint32_t h) {
    if (w == 0 || h == 0) return 0;
    switch (fmt) {
        case PixelFormat::kRGB24:
            return w * h * 3u;
        case PixelFormat::kRGBA32:
            return w * h * 4u;
        case PixelFormat::kNV12:
        case PixelFormat::kYUV420:
            return (w * h * 3u) / 2u;
    }
    return w * h * 3u;
}

uint32_t EstimateRowStride(PixelFormat fmt, uint32_t w) {
    switch (fmt) {
        case PixelFormat::kRGB24:
            return w * 3u;
        case PixelFormat::kRGBA32:
            return w * 4u;
        case PixelFormat::kNV12:
        case PixelFormat::kYUV420:
            return w;
    }
    return w * 3u;
}

}  // namespace

struct IoBridge::Impl {
    IoBridgeConfig config{};
    std::unique_ptr<SimServerIo> server_io;
    std::unique_ptr<BufferLeasePoolManager> lease_pool;
    HilStreamCatalog hil_catalog{};
    std::unique_ptr<HilFrameGroupScheduler> hil_scheduler;

    RunBatchId run_batch = 0;
    uint32_t lease_pool_id = 1;
    uint32_t lease_generation = 1;
    uint64_t next_lease_id = 1;
    size_t slot_count = 32;
    uint64_t registered_streams = 0;
    uint64_t published_samples = 0;
    uint8_t next_hil_bit = 0;
};

IoBridge::IoBridge() : impl_(std::make_unique<Impl>()) {}
IoBridge::~IoBridge() = default;

SimErrorCode IoBridge::Initialize(const IoBridgeConfig& cfg,
                                  const std::string& scene_name,
                                  RunBatchId run_batch) {
    impl_->config = cfg;
    impl_->run_batch = run_batch;
    impl_->lease_pool_id = 1;
    impl_->lease_generation = 1;
    impl_->next_lease_id = 1;
    impl_->registered_streams = 0;
    impl_->published_samples = 0;
    impl_->next_hil_bit = 0;
    impl_->hil_scheduler.reset();
    impl_->hil_catalog = HilStreamCatalog{};
    impl_->hil_catalog.run_batch = run_batch;
    impl_->hil_catalog.sync_group_id = 1;
    impl_->hil_catalog.strict_mode = cfg.hil_strict_mode;

    ServerConfig sc{};
    sc.stepping_mode = cfg.stepping_mode;
    sc.step_period = cfg.step_period;
    sc.default_completion_level = cfg.completion_level;
    sc.buffer_pool_slots = std::max<size_t>(4, cfg.buffer_pool_slots);
    sc.buffer_slot_bytes = std::max<size_t>(256, cfg.buffer_slot_bytes);
    sc.retired_pool_byte_budget = std::max<size_t>(sc.buffer_pool_slots * sc.buffer_slot_bytes,
                                                   cfg.retired_pool_byte_budget);
    sc.clock = cfg.wall_clock;
    impl_->slot_count = sc.buffer_pool_slots;

    impl_->server_io = std::make_unique<SimServerIo>(sc);
    impl_->lease_pool = std::make_unique<BufferLeasePoolManager>(
        sc.buffer_pool_slots, sc.buffer_slot_bytes, sc.retired_pool_byte_budget,
        run_batch, cfg.wall_clock);

    return impl_->server_io->LoadScene(scene_name);
}

SimErrorCode IoBridge::RegisterStream(const IoStreamSpec& spec) {
    if (!impl_->server_io) return SimErrorCode::kInvalidState;

    gs::IoStreamDescriptor desc{};
    desc.stream_id = spec.stream_id;
    desc.sensor_id = spec.sensor_id;
    desc.stream_name = spec.stream_name;
    desc.rate_num = spec.rate_num;
    desc.rate_den = spec.rate_den;
    desc.phase = spec.phase;
    desc.is_cross_step = spec.is_cross_step;
    desc.is_event_driven = spec.is_event_driven;
    desc.is_ground_truth = spec.is_ground_truth;
    desc.calibration_version = spec.calibration_version;
    desc.config_version = spec.config_version;

    SimErrorCode rc = impl_->server_io->RegisterStream(desc);
    if (rc != SimErrorCode::kOk) {
        return rc;
    }
    ++impl_->registered_streams;

    if (spec.is_camera && impl_->next_hil_bit < 64 && !impl_->hil_catalog.IsFrozen()) {
        HilStreamSpec hspec{};
        hspec.camera_id = spec.sensor_id;
        hspec.stream_id = spec.stream_id;
        hspec.bit_index = impl_->next_hil_bit++;
        hspec.rate_num = spec.rate_num;
        hspec.rate_den = spec.rate_den;
        hspec.phase = spec.phase;
        hspec.width = spec.width > 0 ? spec.width : 320u;
        hspec.height = spec.height > 0 ? spec.height : 180u;
        hspec.pixel_format = spec.pixel_format;
        hspec.stride_bytes = EstimateRowStride(hspec.pixel_format, hspec.width);
        hspec.frame_bytes = EstimateFrameBytes(hspec.pixel_format, hspec.width, hspec.height);
        hspec.priority = hspec.bit_index;
        impl_->hil_catalog.AddStream(hspec);
    }

    return SimErrorCode::kOk;
}

SimErrorCode IoBridge::FinalizeStreamsAndStart() {
    if (!impl_->server_io) return SimErrorCode::kInvalidState;

    if (!impl_->hil_catalog.Streams().empty() && !impl_->hil_catalog.IsFrozen()) {
        SimErrorCode frc = impl_->hil_catalog.Freeze();
        if (frc == SimErrorCode::kOk) {
            int64_t t0 = impl_->config.wall_clock ? impl_->config.wall_clock->NowNs() : 0;
            impl_->hil_scheduler = std::make_unique<HilFrameGroupScheduler>(impl_->hil_catalog, t0);
        }
    }

    return impl_->server_io->Start();
}

SimErrorCode IoBridge::Pause() {
    return impl_->server_io ? impl_->server_io->Pause() : SimErrorCode::kInvalidState;
}

SimErrorCode IoBridge::Resume() {
    return impl_->server_io ? impl_->server_io->Resume() : SimErrorCode::kInvalidState;
}

SimErrorCode IoBridge::Stop() {
    return impl_->server_io ? impl_->server_io->Stop() : SimErrorCode::kInvalidState;
}

SimErrorCode IoBridge::Reset(RunBatchId new_run_batch) {
    if (!impl_->server_io) return SimErrorCode::kInvalidState;
    if (impl_->lease_pool) {
        SimErrorCode rc = impl_->lease_pool->RetireOnReset(new_run_batch);
        if (rc != SimErrorCode::kOk) {
            return rc;
        }
    }
    impl_->run_batch = new_run_batch;
    ++impl_->lease_pool_id;
    ++impl_->lease_generation;
    impl_->next_lease_id = 1;
    impl_->published_samples = 0;
    if (impl_->hil_catalog.IsFrozen()) {
        impl_->hil_catalog.run_batch = new_run_batch;
        int64_t t0 = impl_->config.wall_clock ? impl_->config.wall_clock->NowNs() : 0;
        impl_->hil_scheduler = std::make_unique<HilFrameGroupScheduler>(impl_->hil_catalog, t0);
    }
    return impl_->server_io->Reset();
}

SimErrorCode IoBridge::PublishSamplePayload(const std::string& /*holder_id*/,
                                            size_t /*payload_bytes*/,
                                            BufferLease* lease_out) {
    if (!impl_->lease_pool) return SimErrorCode::kInvalidState;

    const uint64_t lease_id = impl_->next_lease_id++;
    if (lease_out) {
        lease_out->run_batch = impl_->run_batch;
        lease_out->pool_id = impl_->lease_pool_id;
        lease_out->slot_index = static_cast<uint32_t>(
            (lease_id - 1u) % std::max<size_t>(1u, impl_->slot_count));
        lease_out->generation = impl_->lease_generation;
        lease_out->lease_id = lease_id;
    }

    ++impl_->published_samples;
    return SimErrorCode::kOk;
}

SimErrorCode IoBridge::PublishSamplePayload(const std::string& holder_id,
                                            const std::vector<uint8_t>& payload,
                                            BufferLease* lease_out) {
    return PublishSamplePayload(holder_id, payload.size(), lease_out);
}

bool IoBridge::NextHilFrameGroup(IoFrameGroupInfo* out) {
    if (!impl_->hil_scheduler) return false;
    FrameGroupManifest m = impl_->hil_scheduler->NextFrameGroup();
    if (out) {
        out->frame_group_id = m.key.frame_group_id;
        out->sample_time = m.key.sample_time;
        out->due_stream_bitmap = m.due_stream_bitmap;
        out->release_wall_ns = m.release_wall_ns;
    }
    return true;
}

uint64_t IoBridge::RegisteredStreamCount() const { return impl_->registered_streams; }
uint64_t IoBridge::PublishedSampleCount() const { return impl_->published_samples; }

uint64_t IoBridge::HilGeneratedGroupCount() const {
    return impl_->hil_scheduler ? impl_->hil_scheduler->LastGeneratedGroupId() : 0;
}

size_t IoBridge::BufferPoolFreeSlots() const {
    return impl_->lease_pool ? impl_->lease_pool->FreeSlotCount() : 0;
}

size_t IoBridge::BufferPoolRetiredCount() const {
    return impl_->lease_pool ? impl_->lease_pool->RetiredPoolCount() : 0;
}

LifecycleState IoBridge::ServerLifecycleState() const {
    return impl_->server_io ? impl_->server_io->GetLifecycleState() : LifecycleState::kCreated;
}

}  // namespace app
}  // namespace gs
