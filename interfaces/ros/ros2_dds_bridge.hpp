#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "engine/core/math/math_types.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"

namespace gs::ros {

// ---------------------------------------------------------------------------
// RTPS / CDR Little-Endian Serialization (0x00 0x01 0x00 0x00 encapsulation)
// ---------------------------------------------------------------------------

constexpr std::array<uint8_t, 4> kCdrLeEncapsulationHeader = {0x00, 0x01, 0x00, 0x00};

class CdrWriter {
public:
    CdrWriter();

    void Align(size_t alignment);
    void WriteBool(bool v);
    void WriteInt8(int8_t v);
    void WriteUInt8(uint8_t v);
    void WriteInt16(int16_t v);
    void WriteUInt16(uint16_t v);
    void WriteInt32(int32_t v);
    void WriteUInt32(uint32_t v);
    void WriteInt64(int64_t v);
    void WriteUInt64(uint64_t v);
    void WriteFloat(float v);
    void WriteDouble(double v);
    void WriteString(const std::string& s);
    void WriteByteSequence(const std::vector<uint8_t>& bytes);

    const std::vector<uint8_t>& Buffer() const { return buf_; }
    std::vector<uint8_t> TakeBuffer() { return std::move(buf_); }

private:
    void AppendRaw(const void* data, size_t n);
    std::vector<uint8_t> buf_;
};

class CdrReader {
public:
    CdrReader(const uint8_t* data, size_t size);

    SimErrorCode ValidateHeader();
    SimErrorCode Align(size_t alignment);
    SimErrorCode ReadBool(bool* out);
    SimErrorCode ReadInt8(int8_t* out);
    SimErrorCode ReadUInt8(uint8_t* out);
    SimErrorCode ReadInt16(int16_t* out);
    SimErrorCode ReadUInt16(uint16_t* out);
    SimErrorCode ReadInt32(int32_t* out);
    SimErrorCode ReadUInt32(uint32_t* out);
    SimErrorCode ReadInt64(int64_t* out);
    SimErrorCode ReadUInt64(uint64_t* out);
    SimErrorCode ReadFloat(float* out);
    SimErrorCode ReadDouble(double* out);
    SimErrorCode ReadString(std::string* out);
    SimErrorCode ReadByteSequence(std::vector<uint8_t>* out);

    size_t RemainingBytes() const { return pos_ <= size_ ? (size_ - pos_) : 0; }

private:
    SimErrorCode ReadRaw(void* dst, size_t n);

    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
    size_t pos_ = 0;
    bool header_validated_ = false;
};

// ---------------------------------------------------------------------------
// Standard ROS 2 Autonomous Driving Messages
// ---------------------------------------------------------------------------

struct RosTime {
    int32_t sec = 0;
    uint32_t nanosec = 0;

    static RosTime FromRationalTime(RationalTime t);
    RationalTime ToRationalTime() const;
    bool operator==(const RosTime& o) const { return sec == o.sec && nanosec == o.nanosec; }
};

struct RosHeader {
    RosTime stamp{};
    std::string frame_id;
};

struct RosVector3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

struct RosQuaternion {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double w = 1.0;
};

struct RosTransform {
    RosVector3 translation{};
    RosQuaternion rotation{};
};

struct RosTransformStamped {
    RosHeader header{};
    std::string child_frame_id;
    RosTransform transform{};
};

// 1. rosgraph_msgs/msg/Clock
struct RosClockMsg {
    RosTime clock{};
};

// 2. sensor_msgs/msg/Image
struct RosImageMsg {
    RosHeader header{};
    uint32_t height = 0;
    uint32_t width = 0;
    std::string encoding = "rgb8";
    uint8_t is_bigendian = 0;
    uint32_t step = 0;
    std::vector<uint8_t> data;
};

// 3. sensor_msgs/msg/PointCloud2
struct RosPointField {
    static constexpr uint8_t kInt8 = 1;
    static constexpr uint8_t kUInt8 = 2;
    static constexpr uint8_t kInt16 = 3;
    static constexpr uint8_t kUInt16 = 4;
    static constexpr uint8_t kInt32 = 5;
    static constexpr uint8_t kUInt32 = 6;
    static constexpr uint8_t kFloat32 = 7;
    static constexpr uint8_t kFloat64 = 8;

    std::string name;
    uint32_t offset = 0;
    uint8_t datatype = kFloat32;
    uint32_t count = 1;
};

struct RosPointCloud2Msg {
    RosHeader header{};
    uint32_t height = 1;
    uint32_t width = 0;
    std::vector<RosPointField> fields;
    bool is_bigendian = false;
    uint32_t point_step = 0;
    uint32_t row_step = 0;
    std::vector<uint8_t> data;
    bool is_dense = true;
};

// 4. sensor_msgs/msg/Imu
struct RosImuMsg {
    RosHeader header{};
    RosQuaternion orientation{};
    std::array<double, 9> orientation_covariance{};
    RosVector3 angular_velocity{};
    std::array<double, 9> angular_velocity_covariance{};
    RosVector3 linear_acceleration{};
    std::array<double, 9> linear_acceleration_covariance{};
};

// 5. sensor_msgs/msg/NavSatFix
struct RosNavSatStatus {
    static constexpr int8_t kStatusNoFix = -1;
    static constexpr int8_t kStatusFix = 0;
    static constexpr int8_t kStatusSbasFix = 1;
    static constexpr int8_t kStatusGbasFix = 2;

    static constexpr uint16_t kServiceGps = 1;
    static constexpr uint16_t kServiceGlonass = 2;
    static constexpr uint16_t kServiceCompass = 4;
    static constexpr uint16_t kServiceGalileo = 8;

    int8_t status = kStatusFix;
    uint16_t service = kServiceGps;
};

struct RosNavSatFixMsg {
    static constexpr uint8_t kCovarianceTypeUnknown = 0;
    static constexpr uint8_t kCovarianceTypeApproximated = 1;
    static constexpr uint8_t kCovarianceTypeDiagonalKnown = 2;
    static constexpr uint8_t kCovarianceTypeKnown = 3;

    RosHeader header{};
    RosNavSatStatus status{};
    double latitude = 0.0;
    double longitude = 0.0;
    double altitude = 0.0;
    std::array<double, 9> position_covariance{};
    uint8_t position_covariance_type = kCovarianceTypeDiagonalKnown;
};

// 6. tf2_msgs/msg/TFMessage
struct RosTFMessage {
    std::vector<RosTransformStamped> transforms;
};

// 7. ackermann_msgs/msg/AckermannDriveStamped
struct RosAckermannDrive {
    float steering_angle = 0.0f;
    float steering_angle_velocity = 0.0f;
    float speed = 0.0f;
    float acceleration = 0.0f;
    float jerk = 0.0f;
};

struct RosAckermannDriveStampedMsg {
    RosHeader header{};
    RosAckermannDrive drive{};

    // Bidirectional conversion to gs-sim authoritative VehicleCommand.
    VehicleCommand ToVehicleCommand(RunBatchId run_batch,
                                    EntityId vehicle_id,
                                    uint64_t seq,
                                    const std::string& source = "ros2_ackermann") const;
    static RosAckermannDriveStampedMsg FromVehicleCommand(const VehicleCommand& cmd,
                                                          const std::string& frame_id = "base_link");
};

// CDR Serialize / Deserialize functions for all 7 standard ROS 2 messages.
std::vector<uint8_t> SerializeCdr(const RosClockMsg& msg);
SimErrorCode DeserializeCdr(const uint8_t* data, size_t size, RosClockMsg* out);

std::vector<uint8_t> SerializeCdr(const RosImageMsg& msg);
SimErrorCode DeserializeCdr(const uint8_t* data, size_t size, RosImageMsg* out);

std::vector<uint8_t> SerializeCdr(const RosPointCloud2Msg& msg);
SimErrorCode DeserializeCdr(const uint8_t* data, size_t size, RosPointCloud2Msg* out);

std::vector<uint8_t> SerializeCdr(const RosImuMsg& msg);
SimErrorCode DeserializeCdr(const uint8_t* data, size_t size, RosImuMsg* out);

std::vector<uint8_t> SerializeCdr(const RosNavSatFixMsg& msg);
SimErrorCode DeserializeCdr(const uint8_t* data, size_t size, RosNavSatFixMsg* out);

std::vector<uint8_t> SerializeCdr(const RosTFMessage& msg);
SimErrorCode DeserializeCdr(const uint8_t* data, size_t size, RosTFMessage* out);

std::vector<uint8_t> SerializeCdr(const RosAckermannDriveStampedMsg& msg);
SimErrorCode DeserializeCdr(const uint8_t* data, size_t size, RosAckermannDriveStampedMsg* out);

// ---------------------------------------------------------------------------
// DDS-Compatible QoS & Channel-Separated Topic Pub/Sub Registry
// ---------------------------------------------------------------------------

enum class DdsReliability : uint8_t {
    kBestEffort = 0,
    kReliable = 1,
};

enum class DdsDurability : uint8_t {
    kVolatile = 0,
    kTransientLocal = 1,
};

// Explicit architectural separation between sensor data plane, control command plane,
// and simulation clock/TF plane (per docs/project-structure.md).
enum class DdsTopicChannel : uint8_t {
    kSensorData = 0,
    kControlCommand = 1,
    kClockAndTf = 2,
};

struct DdsQosProfile {
    DdsReliability reliability = DdsReliability::kBestEffort;
    DdsDurability durability = DdsDurability::kVolatile;
    uint32_t history_depth = 10;

    static DdsQosProfile SensorDataDefault(uint32_t depth = 4) {
        return {DdsReliability::kBestEffort, DdsDurability::kVolatile, depth};
    }
    static DdsQosProfile ControlCommandDefault(uint32_t depth = 16) {
        return {DdsReliability::kReliable, DdsDurability::kVolatile, depth};
    }
    static DdsQosProfile ClockAndTfDefault(uint32_t depth = 8) {
        return {DdsReliability::kReliable, DdsDurability::kTransientLocal, depth};
    }
};

struct DdsTopicDescriptor {
    std::string topic_name;
    std::string type_name;  // e.g. "sensor_msgs/msg/Image", "ackermann_msgs/msg/AckermannDriveStamped"
    DdsTopicChannel channel = DdsTopicChannel::kSensorData;
    DdsQosProfile qos{};
};

struct DdsMessageEnvelope {
    std::string topic_name;
    std::string type_name;
    DdsTopicChannel channel = DdsTopicChannel::kSensorData;
    uint64_t sequence = 0;
    std::vector<uint8_t> cdr_payload;
};

struct DdsTopicStats {
    uint64_t published_count = 0;
    uint64_t delivered_count = 0;
    uint64_t dropped_count = 0;
    size_t subscriber_count = 0;
    uint64_t oversized_dropped = 0;
};

using DdsMessageCallback = std::function<void(const DdsMessageEnvelope&)>;

// In-process + optional POSIX UDP/RTPS-framed DDS topic bridge with QoS depth enforcement,
// chunked UDP framing for >60 KB payloads, and strict separation of sensor data vs control topics.
class Ros2DdsBridge {
public:
    Ros2DdsBridge() = default;
    ~Ros2DdsBridge();

    Ros2DdsBridge(const Ros2DdsBridge&) = delete;
    Ros2DdsBridge& operator=(const Ros2DdsBridge&) = delete;

    // Register a topic with explicit channel and QoS profile.
    // Enforces channel/type separation (control messages must use kControlCommand,
    // sensor messages must use kSensorData, etc.).
    SimErrorCode RegisterTopic(const DdsTopicDescriptor& desc);

    // Subscribe to a registered topic on an explicitly matched channel.
    // Mismatched channel returns kRoleConflict.
    SimErrorCode Subscribe(const std::string& topic_name,
                           const std::string& subscriber_id,
                           DdsTopicChannel expected_channel,
                           DdsMessageCallback callback = nullptr);

    SimErrorCode Unsubscribe(const std::string& topic_name,
                             const std::string& subscriber_id);

    // Publish a raw CDR payload to a registered topic, verifying channel ownership.
    SimErrorCode PublishRaw(const std::string& topic_name,
                            DdsTopicChannel caller_channel,
                            const std::vector<uint8_t>& cdr_payload);

    // Typed publish helpers enforcing channel separation automatically.
    SimErrorCode PublishClock(const std::string& topic_name, const RosClockMsg& msg);
    SimErrorCode PublishImage(const std::string& topic_name, const RosImageMsg& msg);
    SimErrorCode PublishPointCloud2(const std::string& topic_name, const RosPointCloud2Msg& msg);
    SimErrorCode PublishImu(const std::string& topic_name, const RosImuMsg& msg);
    SimErrorCode PublishNavSatFix(const std::string& topic_name, const RosNavSatFixMsg& msg);
    SimErrorCode PublishTf(const std::string& topic_name, const RosTFMessage& msg);
    SimErrorCode PublishAckermannDrive(const std::string& topic_name,
                                       const RosAckermannDriveStampedMsg& msg);

    // Pull oldest queued message for a subscriber (respects bounded QoS history_depth).
    SimErrorCode PollMessage(const std::string& topic_name,
                             const std::string& subscriber_id,
                             DdsMessageEnvelope* out);

    size_t QueuedMessageCount(const std::string& topic_name,
                              const std::string& subscriber_id) const;
    SimErrorCode GetTopicStats(const std::string& topic_name, DdsTopicStats* out) const;
    std::vector<DdsTopicDescriptor> ListTopics(
        std::optional<DdsTopicChannel> filter_channel = std::nullopt) const;

    // Optional POSIX UDP transport (non-blocking AF_INET SOCK_DGRAM) for RTPS-framed DDS packets.
    // Pass bind_port = 0 to let OS assign an ephemeral port (queryable via BoundUdpPort()).
    SimErrorCode EnableUdpTransport(uint16_t bind_port,
                                    const std::string& peer_host = "127.0.0.1",
                                    uint16_t peer_port = 0);
    void DisableUdpTransport();
    uint16_t BoundUdpPort() const;
    // Receive and dispatch one complete UDP message (reassembling chunked frames transparently).
    SimErrorCode PollUdpOnce(DdsMessageEnvelope* received_out = nullptr);

private:
    struct SubscriberQueue {
        std::string subscriber_id;
        DdsMessageCallback callback;
        std::deque<DdsMessageEnvelope> queue;
    };

    struct TopicEntry {
        DdsTopicDescriptor desc;
        uint64_t next_seq = 1;
        DdsTopicStats stats{};
        std::optional<DdsMessageEnvelope> last_transient_msg;
        std::map<std::string, SubscriberQueue> subscribers;
    };

    struct UdpReassemblyKey {
        std::string topic_name;
        uint8_t channel = 0;
        uint64_t sequence = 0;

        bool operator<(const UdpReassemblyKey& o) const {
            if (topic_name != o.topic_name) return topic_name < o.topic_name;
            if (channel != o.channel) return channel < o.channel;
            return sequence < o.sequence;
        }
    };

    struct UdpReassemblyBuffer {
        uint32_t total_payload_len = 0;
        uint16_t total_chunks = 0;
        uint16_t received_chunks = 0;
        std::vector<uint8_t> data;
        std::vector<uint8_t> chunk_seen;
        std::list<UdpReassemblyKey>::iterator order_it;
    };

    static bool IsTypeCompatibleWithChannel(const std::string& type_name,
                                            DdsTopicChannel channel);
    void DispatchToLocalSubscribersLocked(TopicEntry& entry, const DdsMessageEnvelope& env,
                                          std::vector<std::pair<DdsMessageCallback, DdsMessageEnvelope>>* callbacks_out);
    void SendUdpDatagramLocked(TopicEntry& entry, const DdsMessageEnvelope& env);

    mutable std::mutex mu_;
    std::map<std::string, TopicEntry> topics_;

    int udp_fd_ = -1;
    uint16_t bound_udp_port_ = 0;
    std::string udp_peer_host_;
    uint16_t udp_peer_port_ = 0;
    std::map<UdpReassemblyKey, UdpReassemblyBuffer> udp_reassembly_;
    std::list<UdpReassemblyKey> udp_reassembly_order_;
};

}  // namespace gs::ros
