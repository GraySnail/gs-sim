#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace gs {
namespace viz {

// ============================================================================
// Low-level IEEE 802.3 CRC32 & Base64 Utilities (zero external dependencies)
// ============================================================================

class Crc32 {
public:
    Crc32() = default;

    void Reset() { crc_ = 0xFFFFFFFFu; }
    void Update(const void* data, size_t len);
    uint32_t Finalize() const { return crc_ ^ 0xFFFFFFFFu; }

    static uint32_t Compute(const void* data, size_t len);

private:
    uint32_t crc_ = 0xFFFFFFFFu;
};

std::string Base64Encode(const uint8_t* data, size_t len);
inline std::string Base64Encode(const std::vector<uint8_t>& bytes) {
    return Base64Encode(bytes.data(), bytes.size());
}

// ============================================================================
// Standard Foxglove & GS-Sim JSON Schemas (zero ROS 2 required)
// Compatible with Lichtblick, Foxglove Studio, and Rerun 0.26+ (`rerun file.mcap`)
// ============================================================================

const std::string& FoxgloveRawImageSchemaJson();
const std::string& FoxglovePointCloudSchemaJson();
const std::string& FoxgloveSceneUpdateSchemaJson();
const std::string& FoxgloveFrameTransformsSchemaJson();
const std::string& GsSimTelemetrySchemaJson();

// ============================================================================
// Typed Visualization Message Structures
// ============================================================================

struct RawImageFrame {
    uint64_t timestamp_ns = 0;
    std::string frame_id = "camera_front";
    uint32_t width = 0;
    uint32_t height = 0;
    std::string encoding = "rgb8";  // "rgb8", "rgba8", "mono8", etc.
    uint32_t step = 0;              // Row stride in bytes (0 -> auto from width & encoding)
    std::vector<uint8_t> data;
};

struct LidarPointXYZI {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float intensity = 0.0f;
};

struct PointCloudFrame {
    uint64_t timestamp_ns = 0;
    std::string frame_id = "lidar_top";
    double pose_x = 0.0;
    double pose_y = 0.0;
    double pose_z = 0.0;
    double pose_qx = 0.0;
    double pose_qy = 0.0;
    double pose_qz = 0.0;
    double pose_qw = 1.0;
    std::vector<LidarPointXYZI> points;
};

struct SceneColorRgba {
    double r = 0.2;
    double g = 0.7;
    double b = 1.0;
    double a = 0.9;
};

struct SceneBoxEntity {
    std::string id;
    std::string label;
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double qx = 0.0;
    double qy = 0.0;
    double qz = 0.0;
    double qw = 1.0;
    double size_x = 4.5;
    double size_y = 1.9;
    double size_z = 1.5;
    SceneColorRgba color{};
};

struct ScenePoint3d {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

struct SceneTrajectory {
    std::string id = "ego_trajectory";
    double thickness = 0.2;
    SceneColorRgba color{0.1, 0.95, 0.55, 0.9};
    std::vector<ScenePoint3d> points;
};

struct SceneUpdateFrame {
    uint64_t timestamp_ns = 0;
    std::string frame_id = "world";
    std::vector<SceneBoxEntity> boxes;
    std::vector<SceneTrajectory> trajectories;
};

struct FrameTransformItem {
    uint64_t timestamp_ns = 0;
    std::string parent_frame_id = "world";
    std::string child_frame_id = "ego";
    double tx = 0.0;
    double ty = 0.0;
    double tz = 0.0;
    double qx = 0.0;
    double qy = 0.0;
    double qz = 0.0;
    double qw = 1.0;
};

struct FrameTransformsFrame {
    uint64_t timestamp_ns = 0;
    std::vector<FrameTransformItem> transforms;
};

struct TelemetryFrame {
    uint64_t timestamp_ns = 0;
    uint64_t step_index = 0;
    double sim_time_s = 0.0;

    // Ego pose & kinematics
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

    // 4-wheel angular speeds (rad/s) and longitudinal slip ratios
    double wheel_fl_radps = 0.0;
    double wheel_fr_radps = 0.0;
    double wheel_rl_radps = 0.0;
    double wheel_rr_radps = 0.0;
    double wheel_fl_slip = 0.0;
    double wheel_fr_slip = 0.0;
    double wheel_rl_slip = 0.0;
    double wheel_rr_slip = 0.0;

    // Stability control status
    bool abs_active = false;
    bool esc_active = false;
    bool tcs_active = false;

    // Frame timing breakdown
    double step_total_ms = 0.0;
    double physics_ms = 0.0;
    double render_gpu_ms = 0.0;
    double sensor_cpu_ms = 0.0;
    double fps = 0.0;
    std::string weather_preset = "day";
};

// ============================================================================
// JSON Payload Builders (shared between McapWriter and FoxgloveWsServer)
// ============================================================================

nlohmann::json BuildRawImageJson(const RawImageFrame& frame);
nlohmann::json BuildPointCloudJson(const PointCloudFrame& cloud);
nlohmann::json BuildSceneUpdateJson(const SceneUpdateFrame& scene);
nlohmann::json BuildFrameTransformsJson(const FrameTransformsFrame& tf);
nlohmann::json BuildTelemetryJson(const TelemetryFrame& telem);

// ============================================================================
// MCAP v1.0 Binary Writer (Pure C++17, zero external MCAP/ROS dependencies)
// ============================================================================

struct McapSchemaRecord {
    uint16_t id = 0;
    std::string name;
    std::string encoding;
    std::string data;
};

struct McapChannelRecord {
    uint16_t id = 0;
    uint16_t schema_id = 0;
    std::string topic;
    std::string message_encoding = "json";
    std::map<std::string, std::string> metadata;
};

struct McapWriterOptions {
    // Emit MCAP v1.0 uncompressed Chunk (0x06) + MessageIndex (0x07) + ChunkIndex (0x08)
    // records for O(log N) timeline seeking and per-chunk CRC32 verification.
    bool use_chunks = true;
    // Flush active chunk once uncompressed records reach this size (0 = message-count only).
    size_t chunk_max_bytes = 1024u * 1024u;
    // Flush active chunk every N messages (0 = byte-size only).
    size_t chunk_max_messages = 256u;
    // Periodic file flush interval when chunking is disabled (0 = flush only on Close/Flush).
    size_t flush_every_n_messages = 64u;
};

struct StandardChannelIds {
    uint16_t raw_image = 0;
    uint16_t point_cloud = 0;
    uint16_t scene_update = 0;
    uint16_t frame_transforms = 0;
    uint16_t telemetry = 0;
};

class McapWriter {
public:
    McapWriter() = default;
    ~McapWriter();

    McapWriter(const McapWriter&) = delete;
    McapWriter& operator=(const McapWriter&) = delete;

    // Open output .mcap file and write leading 8-byte Magic + Header record.
    bool Open(const std::string& file_path,
              const std::string& profile = "",
              const std::string& library = "gs-sim-mcap-1.0");

    // Open output .mcap file with explicit chunking/flushing options.
    bool Open(const std::string& file_path,
              const McapWriterOptions& options,
              const std::string& profile = "",
              const std::string& library = "gs-sim-mcap-1.0");

    // Flush any buffered chunk and underlying file stream.
    bool Flush();

    // Finalize pending chunk, DataEnd (with data_section_crc), Summary (Schemas, Channels,
    // ChunkIndexes, Statistics), Summary Offset section, Footer (with summary_crc),
    // and trailing 8-byte Magic.
    bool Close();

    bool IsOpen() const;
    std::string FilePath() const;
    uint64_t MessageCount() const;
    uint64_t BytesWritten() const;
    uint32_t ChunkCount() const;

    // Register a schema (returns 1-based schema_id; 0 on failure).
    uint16_t RegisterSchema(const std::string& name,
                            const std::string& encoding,
                            const std::string& data);

    // Register a channel referencing a previously registered schema_id (returns 1-based channel_id; 0 on failure).
    uint16_t RegisterChannel(uint16_t schema_id,
                             const std::string& topic,
                             const std::string& message_encoding = "json",
                             const std::map<std::string, std::string>& metadata = {});

    // Pre-register the 5 standard Foxglove + GS-Sim JSON schemas and default topics.
    StandardChannelIds RegisterStandardFoxgloveChannels();

    // Write a raw Message record (op 0x05) to the Data section (or active Chunk).
    bool WriteMessage(uint16_t channel_id,
                      uint32_t sequence,
                      uint64_t log_time_ns,
                      uint64_t publish_time_ns,
                      const void* data,
                      size_t size);

    bool WriteJsonMessage(uint16_t channel_id,
                          uint32_t sequence,
                          uint64_t log_time_ns,
                          const std::string& json_payload);

    // Typed Foxglove/GS-Sim message helpers.
    bool WriteRawImage(uint16_t channel_id, uint32_t sequence, const RawImageFrame& frame);
    bool WritePointCloud(uint16_t channel_id, uint32_t sequence, const PointCloudFrame& cloud);
    bool WriteSceneUpdate(uint16_t channel_id, uint32_t sequence, const SceneUpdateFrame& scene);
    bool WriteFrameTransforms(uint16_t channel_id, uint32_t sequence, const FrameTransformsFrame& tf);
    bool WriteTelemetry(uint16_t channel_id, uint32_t sequence, const TelemetryFrame& telem);

private:
    struct MessageIndexEntry {
        uint64_t log_time_ns = 0;
        uint64_t offset = 0;
    };

    struct McapChunkIndexRecord {
        uint64_t message_start_time_ns = 0;
        uint64_t message_end_time_ns = 0;
        uint64_t chunk_start_offset = 0;
        uint64_t chunk_length = 0;
        std::map<uint16_t, uint64_t> message_index_offsets;
        uint64_t message_index_length = 0;
        std::string compression;
        uint64_t compressed_size = 0;
        uint64_t uncompressed_size = 0;
    };

    bool FlushChunkLocked();
    bool WriteRawBytesLocked(const void* data, size_t len, bool update_data_crc, Crc32* extra_crc = nullptr);
    bool WriteRecordLocked(uint8_t opcode,
                           const std::vector<uint8_t>& body,
                           bool update_data_crc,
                           Crc32* extra_crc = nullptr);

    static bool SerializeSchemaBody(const McapSchemaRecord& s, std::vector<uint8_t>* out);
    static bool SerializeChannelBody(const McapChannelRecord& c, std::vector<uint8_t>* out);
    static bool SerializeChunkIndexBody(const McapChunkIndexRecord& ci, std::vector<uint8_t>* out);
    static std::vector<uint8_t> SerializeStatisticsBody(
        uint64_t message_count,
        uint16_t schema_count,
        uint32_t channel_count,
        uint32_t chunk_count,
        uint64_t start_time_ns,
        uint64_t end_time_ns,
        const std::map<uint16_t, uint64_t>& channel_message_counts);

    mutable std::mutex mu_;
    std::ofstream out_;
    std::string file_path_;
    McapWriterOptions options_{};
    bool open_ = false;
    uint64_t bytes_written_ = 0;
    Crc32 data_crc_;

    uint16_t next_schema_id_ = 1;
    uint16_t next_channel_id_ = 1;
    std::vector<McapSchemaRecord> schemas_;
    std::vector<McapChannelRecord> channels_;
    std::set<uint16_t> registered_schema_ids_;
    std::set<uint16_t> registered_channel_ids_;

    // Active chunk buffer + per-channel MessageIndex entries
    std::vector<uint8_t> chunk_buf_;
    size_t chunk_msg_count_ = 0;
    uint64_t chunk_start_time_ns_ = 0;
    uint64_t chunk_end_time_ns_ = 0;
    std::map<uint16_t, std::vector<MessageIndexEntry>> chunk_msg_indices_;
    std::vector<McapChunkIndexRecord> chunk_indexes_;

    uint64_t message_count_ = 0;
    uint64_t message_start_time_ns_ = 0;
    uint64_t message_end_time_ns_ = 0;
    std::map<uint16_t, uint64_t> channel_message_counts_;
};

// ============================================================================
// MCAP v1.0 Streaming Binary Verifier
// ============================================================================

struct McapVerifySummary {
    bool valid = false;
    std::string error;
    uint64_t file_size_bytes = 0;
    std::string profile;
    std::string library;

    bool leading_magic_ok = false;
    bool trailing_magic_ok = false;
    bool header_ok = false;
    bool data_end_ok = false;
    bool data_crc_valid = false;
    bool footer_ok = false;
    bool summary_crc_valid = false;
    bool statistics_present = false;
    bool statistics_match = false;

    uint64_t summary_start = 0;
    uint64_t summary_offset_start = 0;

    uint16_t schema_count = 0;
    uint32_t channel_count = 0;
    uint64_t message_count = 0;
    uint32_t chunk_count = 0;
    uint32_t chunk_index_count = 0;
    uint32_t message_index_count = 0;
    uint64_t message_start_time_ns = 0;
    uint64_t message_end_time_ns = 0;

    std::map<uint16_t, uint64_t> channel_message_counts;
    std::map<uint16_t, std::string> channel_topics;
    std::map<uint16_t, std::string> schema_names;
};

// Stream-parse binary .mcap file, verify magic, Footer offsets, Chunk/DataEnd/Summary CRC32
// checksums, ChunkIndex/MessageIndex integrity, and record/channel counts without loading
// the entire file into RAM.
bool McapReaderVerify(const std::string& path, McapVerifySummary& out);

}  // namespace viz
}  // namespace gs
