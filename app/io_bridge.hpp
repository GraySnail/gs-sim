#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "engine/core/platform/linux_platform.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"

namespace gs {
namespace app {

// Stream metadata passed into SimServerIo + HilFrameGroupScheduler without exposing
// interfaces/server/sim_server_io.hpp's gs::StreamDescriptor to sim_sensors TUs.
struct IoStreamSpec {
    uint32_t stream_id = 0;
    std::string sensor_id;
    std::string stream_name;
    int64_t rate_num = 30;
    int64_t rate_den = 1;
    RationalTime phase{0, 1};
    bool is_cross_step = false;
    bool is_event_driven = false;
    bool is_ground_truth = false;
    bool is_camera = false;
    uint32_t width = 0;
    uint32_t height = 0;
    PixelFormat pixel_format = PixelFormat::kRGB24;
    uint32_t calibration_version = 1;
    uint32_t config_version = 1;
};

struct IoBridgeConfig {
    SteppingMode stepping_mode = SteppingMode::kSynchronous;
    RationalTime step_period{1, 30};
    CompletionLevel completion_level = CompletionLevel::kCallbackCompleted;
    size_t buffer_pool_slots = 32;
    size_t buffer_slot_bytes = 65536;
    size_t retired_pool_byte_budget = 16 * 1024 * 1024;
    bool hil_strict_mode = false;
    const IWallClock* wall_clock = nullptr;
};

struct IoFrameGroupInfo {
    uint64_t frame_group_id = 0;
    RationalTime sample_time{};
    uint64_t due_stream_bitmap = 0;
    int64_t release_wall_ns = 0;
};

// Facade encapsulating SimServerIo, BufferLeasePoolManager, and HilFrameGroupScheduler.
class IoBridge {
public:
    IoBridge();
    ~IoBridge();

    IoBridge(const IoBridge&) = delete;
    IoBridge& operator=(const IoBridge&) = delete;

    SimErrorCode Initialize(const IoBridgeConfig& cfg,
                            const std::string& scene_name,
                            RunBatchId run_batch);

    SimErrorCode RegisterStream(const IoStreamSpec& spec);
    SimErrorCode FinalizeStreamsAndStart();

    SimErrorCode Pause();
    SimErrorCode Resume();
    SimErrorCode Stop();
    SimErrorCode Reset(RunBatchId new_run_batch);

    // Performs lightweight zero-copy lease metadata accounting for a delivered sample payload
    // without wasting a 64 KiB heap memcpy + immediate lease release on every frame.
    SimErrorCode PublishSamplePayload(const std::string& holder_id,
                                      size_t payload_bytes,
                                      BufferLease* lease_out = nullptr);

    SimErrorCode PublishSamplePayload(const std::string& holder_id,
                                      const std::vector<uint8_t>& payload,
                                      BufferLease* lease_out = nullptr);

    // Advances the HIL frame group scheduler when camera streams are registered.
    bool NextHilFrameGroup(IoFrameGroupInfo* out);

    // Accessors for diagnostics & verification.
    uint64_t RegisteredStreamCount() const;
    uint64_t PublishedSampleCount() const;
    uint64_t HilGeneratedGroupCount() const;
    size_t BufferPoolFreeSlots() const;
    size_t BufferPoolRetiredCount() const;
    LifecycleState ServerLifecycleState() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace app
}  // namespace gs
