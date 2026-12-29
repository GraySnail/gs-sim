#include "interfaces/ros/ros2_dds_bridge.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

namespace gs::ros {

namespace {

constexpr size_t kCdrHeaderBytes = 4;
constexpr uint32_t kUdpFrameMagic = 0x53505452u;  // "RTPS" little-endian
constexpr uint16_t kUdpFrameVersion = 1u;

void WriteHeaderCdr(CdrWriter& w, const RosHeader& h) {
    w.WriteInt32(h.stamp.sec);
    w.WriteUInt32(h.stamp.nanosec);
    w.WriteString(h.frame_id);
}

SimErrorCode ReadHeaderCdr(CdrReader& r, RosHeader* out) {
    if (!out) return SimErrorCode::kInvalidArgument;
    SimErrorCode err = r.ReadInt32(&out->stamp.sec);
    if (err != SimErrorCode::kOk) return err;
    err = r.ReadUInt32(&out->stamp.nanosec);
    if (err != SimErrorCode::kOk) return err;
    return r.ReadString(&out->frame_id);
}

void WriteVector3Cdr(CdrWriter& w, const RosVector3& v) {
    w.WriteDouble(v.x);
    w.WriteDouble(v.y);
    w.WriteDouble(v.z);
}

SimErrorCode ReadVector3Cdr(CdrReader& r, RosVector3* out) {
    SimErrorCode err = r.ReadDouble(&out->x);
    if (err != SimErrorCode::kOk) return err;
    err = r.ReadDouble(&out->y);
    if (err != SimErrorCode::kOk) return err;
    return r.ReadDouble(&out->z);
}

void WriteQuatCdr(CdrWriter& w, const RosQuaternion& q) {
    w.WriteDouble(q.x);
    w.WriteDouble(q.y);
    w.WriteDouble(q.z);
    w.WriteDouble(q.w);
}

SimErrorCode ReadQuatCdr(CdrReader& r, RosQuaternion* out) {
    SimErrorCode err = r.ReadDouble(&out->x);
    if (err != SimErrorCode::kOk) return err;
    err = r.ReadDouble(&out->y);
    if (err != SimErrorCode::kOk) return err;
    err = r.ReadDouble(&out->z);
    if (err != SimErrorCode::kOk) return err;
    return r.ReadDouble(&out->w);
}

void WriteCov9Cdr(CdrWriter& w, const std::array<double, 9>& cov) {
    for (double v : cov) {
        w.WriteDouble(v);
    }
}

SimErrorCode ReadCov9Cdr(CdrReader& r, std::array<double, 9>* cov) {
    for (size_t i = 0; i < 9; ++i) {
        SimErrorCode err = r.ReadDouble(&(*cov)[i]);
        if (err != SimErrorCode::kOk) return err;
    }
    return SimErrorCode::kOk;
}

}  // namespace

// ---------------------------------------------------------------------------
// CdrWriter
// ---------------------------------------------------------------------------

CdrWriter::CdrWriter() {
    buf_.reserve(128);
    buf_.insert(buf_.end(), kCdrLeEncapsulationHeader.begin(), kCdrLeEncapsulationHeader.end());
}

void CdrWriter::Align(size_t alignment) {
    if (alignment <= 1) return;
    size_t payload_pos = buf_.size() - kCdrHeaderBytes;
    size_t rem = payload_pos % alignment;
    if (rem != 0) {
        buf_.insert(buf_.end(), alignment - rem, 0u);
    }
}

void CdrWriter::AppendRaw(const void* data, size_t n) {
    const auto* p = reinterpret_cast<const uint8_t*>(data);
    buf_.insert(buf_.end(), p, p + n);
}

void CdrWriter::WriteBool(bool v) {
    uint8_t b = v ? 1u : 0u;
    AppendRaw(&b, 1);
}

void CdrWriter::WriteInt8(int8_t v) { AppendRaw(&v, 1); }
void CdrWriter::WriteUInt8(uint8_t v) { AppendRaw(&v, 1); }

void CdrWriter::WriteInt16(int16_t v) {
    Align(2);
    AppendRaw(&v, 2);
}

void CdrWriter::WriteUInt16(uint16_t v) {
    Align(2);
    AppendRaw(&v, 2);
}

void CdrWriter::WriteInt32(int32_t v) {
    Align(4);
    AppendRaw(&v, 4);
}

void CdrWriter::WriteUInt32(uint32_t v) {
    Align(4);
    AppendRaw(&v, 4);
}

void CdrWriter::WriteInt64(int64_t v) {
    Align(8);
    AppendRaw(&v, 8);
}

void CdrWriter::WriteUInt64(uint64_t v) {
    Align(8);
    AppendRaw(&v, 8);
}

void CdrWriter::WriteFloat(float v) {
    Align(4);
    AppendRaw(&v, 4);
}

void CdrWriter::WriteDouble(double v) {
    Align(8);
    AppendRaw(&v, 8);
}

void CdrWriter::WriteString(const std::string& s) {
    uint32_t len_with_nul = static_cast<uint32_t>(s.size() + 1);
    WriteUInt32(len_with_nul);
    if (!s.empty()) {
        AppendRaw(s.data(), s.size());
    }
    uint8_t nul = 0;
    AppendRaw(&nul, 1);
}

void CdrWriter::WriteByteSequence(const std::vector<uint8_t>& bytes) {
    WriteUInt32(static_cast<uint32_t>(bytes.size()));
    if (!bytes.empty()) {
        AppendRaw(bytes.data(), bytes.size());
    }
}

// ---------------------------------------------------------------------------
// CdrReader
// ---------------------------------------------------------------------------

CdrReader::CdrReader(const uint8_t* data, size_t size)
    : data_(data), size_(size), pos_(0) {}

SimErrorCode CdrReader::ValidateHeader() {
    if (!data_ || size_ < kCdrHeaderBytes) {
        return SimErrorCode::kInvalidArgument;
    }
    for (size_t i = 0; i < kCdrHeaderBytes; ++i) {
        if (data_[i] != kCdrLeEncapsulationHeader[i]) {
            return SimErrorCode::kUnsupportedSchemaVersion;
        }
    }
    pos_ = kCdrHeaderBytes;
    header_validated_ = true;
    return SimErrorCode::kOk;
}

SimErrorCode CdrReader::Align(size_t alignment) {
    if (!header_validated_) {
        SimErrorCode err = ValidateHeader();
        if (err != SimErrorCode::kOk) return err;
    }
    if (alignment <= 1) return SimErrorCode::kOk;
    size_t payload_pos = pos_ - kCdrHeaderBytes;
    size_t rem = payload_pos % alignment;
    if (rem != 0) {
        size_t pad = alignment - rem;
        if (pos_ + pad > size_) return SimErrorCode::kInvalidArgument;
        pos_ += pad;
    }
    return SimErrorCode::kOk;
}

SimErrorCode CdrReader::ReadRaw(void* dst, size_t n) {
    if (!header_validated_) {
        SimErrorCode err = ValidateHeader();
        if (err != SimErrorCode::kOk) return err;
    }
    if (pos_ + n > size_) return SimErrorCode::kInvalidArgument;
    if (n > 0) {
        std::memcpy(dst, data_ + pos_, n);
        pos_ += n;
    }
    return SimErrorCode::kOk;
}

SimErrorCode CdrReader::ReadBool(bool* out) {
    uint8_t b = 0;
    SimErrorCode err = ReadRaw(&b, 1);
    if (err != SimErrorCode::kOk) return err;
    *out = (b != 0);
    return SimErrorCode::kOk;
}

SimErrorCode CdrReader::ReadInt8(int8_t* out) { return ReadRaw(out, 1); }
SimErrorCode CdrReader::ReadUInt8(uint8_t* out) { return ReadRaw(out, 1); }

SimErrorCode CdrReader::ReadInt16(int16_t* out) {
    SimErrorCode err = Align(2);
    if (err != SimErrorCode::kOk) return err;
    return ReadRaw(out, 2);
}

SimErrorCode CdrReader::ReadUInt16(uint16_t* out) {
    SimErrorCode err = Align(2);
    if (err != SimErrorCode::kOk) return err;
    return ReadRaw(out, 2);
}

SimErrorCode CdrReader::ReadInt32(int32_t* out) {
    SimErrorCode err = Align(4);
    if (err != SimErrorCode::kOk) return err;
    return ReadRaw(out, 4);
}

SimErrorCode CdrReader::ReadUInt32(uint32_t* out) {
    SimErrorCode err = Align(4);
    if (err != SimErrorCode::kOk) return err;
    return ReadRaw(out, 4);
}

SimErrorCode CdrReader::ReadInt64(int64_t* out) {
    SimErrorCode err = Align(8);
    if (err != SimErrorCode::kOk) return err;
    return ReadRaw(out, 8);
}

SimErrorCode CdrReader::ReadUInt64(uint64_t* out) {
    SimErrorCode err = Align(8);
    if (err != SimErrorCode::kOk) return err;
    return ReadRaw(out, 8);
}

SimErrorCode CdrReader::ReadFloat(float* out) {
    SimErrorCode err = Align(4);
    if (err != SimErrorCode::kOk) return err;
    return ReadRaw(out, 4);
}

SimErrorCode CdrReader::ReadDouble(double* out) {
    SimErrorCode err = Align(8);
    if (err != SimErrorCode::kOk) return err;
    return ReadRaw(out, 8);
}

SimErrorCode CdrReader::ReadString(std::string* out) {
    if (!out) return SimErrorCode::kInvalidArgument;
    uint32_t len_with_nul = 0;
    SimErrorCode err = ReadUInt32(&len_with_nul);
    if (err != SimErrorCode::kOk) return err;
    if (len_with_nul == 0 || pos_ + len_with_nul > size_) {
        return SimErrorCode::kInvalidArgument;
    }
    if (data_[pos_ + len_with_nul - 1] != '\0') {
        return SimErrorCode::kInvalidArgument;
    }
    out->assign(reinterpret_cast<const char*>(data_ + pos_), len_with_nul - 1);
    pos_ += len_with_nul;
    return SimErrorCode::kOk;
}

SimErrorCode CdrReader::ReadByteSequence(std::vector<uint8_t>* out) {
    if (!out) return SimErrorCode::kInvalidArgument;
    uint32_t len = 0;
    SimErrorCode err = ReadUInt32(&len);
    if (err != SimErrorCode::kOk) return err;
    if (pos_ + len > size_) return SimErrorCode::kInvalidArgument;
    out->assign(data_ + pos_, data_ + pos_ + len);
    pos_ += len;
    return SimErrorCode::kOk;
}

// ---------------------------------------------------------------------------
// RosTime & Ackermann <-> VehicleCommand Helpers
// ---------------------------------------------------------------------------

RosTime RosTime::FromRationalTime(RationalTime t) {
    int64_t total_ns = t.ToNanosecondsFloor();
    int64_t sec = total_ns / 1000000000LL;
    int64_t rem = total_ns % 1000000000LL;
    if (rem < 0) {
        sec -= 1;
        rem += 1000000000LL;
    }
    return {static_cast<int32_t>(sec), static_cast<uint32_t>(rem)};
}

RationalTime RosTime::ToRationalTime() const {
    int64_t total_ns = static_cast<int64_t>(sec) * 1000000000LL + static_cast<int64_t>(nanosec);
    return RationalTime::FromNanoseconds(total_ns);
}

VehicleCommand RosAckermannDriveStampedMsg::ToVehicleCommand(RunBatchId run_batch,
                                                             EntityId vehicle_id,
                                                             uint64_t seq,
                                                             const std::string& source) const {
    VehicleCommand cmd;
    cmd.run_batch = run_batch;
    cmd.vehicle_id = vehicle_id;
    cmd.source = source;
    cmd.seq = seq;
    cmd.requested_effective_time = header.stamp.ToRationalTime();
    cmd.field_mask = (1u << static_cast<uint8_t>(ControlDomain::kLateral)) |
                     (1u << static_cast<uint8_t>(ControlDomain::kLongitudinal));
    cmd.lateral_mode = LateralMode::kFrontWheelAngleRad;
    cmd.lateral_value = drive.steering_angle;
    cmd.lateral_rate_limit = std::abs(drive.steering_angle_velocity);
    cmd.longitudinal_mode = LongitudinalMode::kTargetAccelMps2;
    cmd.target_accel_mps2 = drive.acceleration;
    return cmd;
}

RosAckermannDriveStampedMsg RosAckermannDriveStampedMsg::FromVehicleCommand(
    const VehicleCommand& cmd, const std::string& frame_id) {
    RosAckermannDriveStampedMsg msg;
    msg.header.stamp = RosTime::FromRationalTime(cmd.requested_effective_time);
    msg.header.frame_id = frame_id;
    msg.drive.steering_angle = cmd.lateral_value;
    msg.drive.steering_angle_velocity = cmd.lateral_rate_limit;
    msg.drive.acceleration = cmd.target_accel_mps2;
    return msg;
}

// ---------------------------------------------------------------------------
// CDR Serialization for All 7 Autonomous Driving Messages
// ---------------------------------------------------------------------------

std::vector<uint8_t> SerializeCdr(const RosClockMsg& msg) {
    CdrWriter w;
    w.WriteInt32(msg.clock.sec);
    w.WriteUInt32(msg.clock.nanosec);
    return w.TakeBuffer();
}

SimErrorCode DeserializeCdr(const uint8_t* data, size_t size, RosClockMsg* out) {
    if (!out) return SimErrorCode::kInvalidArgument;
    CdrReader r(data, size);
    SimErrorCode err = r.ValidateHeader();
    if (err != SimErrorCode::kOk) return err;
    err = r.ReadInt32(&out->clock.sec);
    if (err != SimErrorCode::kOk) return err;
    return r.ReadUInt32(&out->clock.nanosec);
}

std::vector<uint8_t> SerializeCdr(const RosImageMsg& msg) {
    CdrWriter w;
    WriteHeaderCdr(w, msg.header);
    w.WriteUInt32(msg.height);
    w.WriteUInt32(msg.width);
    w.WriteString(msg.encoding);
    w.WriteUInt8(msg.is_bigendian);
    w.WriteUInt32(msg.step);
    w.WriteByteSequence(msg.data);
    return w.TakeBuffer();
}

SimErrorCode DeserializeCdr(const uint8_t* data, size_t size, RosImageMsg* out) {
    if (!out) return SimErrorCode::kInvalidArgument;
    CdrReader r(data, size);
    SimErrorCode err = r.ValidateHeader();
    if (err != SimErrorCode::kOk) return err;
    err = ReadHeaderCdr(r, &out->header);
    if (err != SimErrorCode::kOk) return err;
    err = r.ReadUInt32(&out->height);
    if (err != SimErrorCode::kOk) return err;
    err = r.ReadUInt32(&out->width);
    if (err != SimErrorCode::kOk) return err;
    err = r.ReadString(&out->encoding);
    if (err != SimErrorCode::kOk) return err;
    err = r.ReadUInt8(&out->is_bigendian);
    if (err != SimErrorCode::kOk) return err;
    err = r.ReadUInt32(&out->step);
    if (err != SimErrorCode::kOk) return err;
    return r.ReadByteSequence(&out->data);
}

std::vector<uint8_t> SerializeCdr(const RosPointCloud2Msg& msg) {
    CdrWriter w;
    WriteHeaderCdr(w, msg.header);
    w.WriteUInt32(msg.height);
    w.WriteUInt32(msg.width);
    w.WriteUInt32(static_cast<uint32_t>(msg.fields.size()));
    for (const auto& f : msg.fields) {
        w.WriteString(f.name);
        w.WriteUInt32(f.offset);
        w.WriteUInt8(f.datatype);
        w.WriteUInt32(f.count);
    }
    w.WriteBool(msg.is_bigendian);
    w.WriteUInt32(msg.point_step);
    w.WriteUInt32(msg.row_step);
    w.WriteByteSequence(msg.data);
    w.WriteBool(msg.is_dense);
    return w.TakeBuffer();
}

SimErrorCode DeserializeCdr(const uint8_t* data, size_t size, RosPointCloud2Msg* out) {
    if (!out) return SimErrorCode::kInvalidArgument;
    CdrReader r(data, size);
    SimErrorCode err = r.ValidateHeader();
    if (err != SimErrorCode::kOk) return err;
    err = ReadHeaderCdr(r, &out->header);
    if (err != SimErrorCode::kOk) return err;
    err = r.ReadUInt32(&out->height);
    if (err != SimErrorCode::kOk) return err;
    err = r.ReadUInt32(&out->width);
    if (err != SimErrorCode::kOk) return err;

    uint32_t nfields = 0;
    err = r.ReadUInt32(&nfields);
    if (err != SimErrorCode::kOk) return err;
    if (nfields > 1024u) return SimErrorCode::kInvalidArgument;
    out->fields.resize(nfields);
    for (uint32_t i = 0; i < nfields; ++i) {
        err = r.ReadString(&out->fields[i].name);
        if (err != SimErrorCode::kOk) return err;
        err = r.ReadUInt32(&out->fields[i].offset);
        if (err != SimErrorCode::kOk) return err;
        err = r.ReadUInt8(&out->fields[i].datatype);
        if (err != SimErrorCode::kOk) return err;
        err = r.ReadUInt32(&out->fields[i].count);
        if (err != SimErrorCode::kOk) return err;
    }

    err = r.ReadBool(&out->is_bigendian);
    if (err != SimErrorCode::kOk) return err;
    err = r.ReadUInt32(&out->point_step);
    if (err != SimErrorCode::kOk) return err;
    err = r.ReadUInt32(&out->row_step);
    if (err != SimErrorCode::kOk) return err;
    err = r.ReadByteSequence(&out->data);
    if (err != SimErrorCode::kOk) return err;
    return r.ReadBool(&out->is_dense);
}

std::vector<uint8_t> SerializeCdr(const RosImuMsg& msg) {
    CdrWriter w;
    WriteHeaderCdr(w, msg.header);
    WriteQuatCdr(w, msg.orientation);
    WriteCov9Cdr(w, msg.orientation_covariance);
    WriteVector3Cdr(w, msg.angular_velocity);
    WriteCov9Cdr(w, msg.angular_velocity_covariance);
    WriteVector3Cdr(w, msg.linear_acceleration);
    WriteCov9Cdr(w, msg.linear_acceleration_covariance);
    return w.TakeBuffer();
}

SimErrorCode DeserializeCdr(const uint8_t* data, size_t size, RosImuMsg* out) {
    if (!out) return SimErrorCode::kInvalidArgument;
    CdrReader r(data, size);
    SimErrorCode err = r.ValidateHeader();
    if (err != SimErrorCode::kOk) return err;
    err = ReadHeaderCdr(r, &out->header);
    if (err != SimErrorCode::kOk) return err;
    err = ReadQuatCdr(r, &out->orientation);
    if (err != SimErrorCode::kOk) return err;
    err = ReadCov9Cdr(r, &out->orientation_covariance);
    if (err != SimErrorCode::kOk) return err;
    err = ReadVector3Cdr(r, &out->angular_velocity);
    if (err != SimErrorCode::kOk) return err;
    err = ReadCov9Cdr(r, &out->angular_velocity_covariance);
    if (err != SimErrorCode::kOk) return err;
    err = ReadVector3Cdr(r, &out->linear_acceleration);
    if (err != SimErrorCode::kOk) return err;
    return ReadCov9Cdr(r, &out->linear_acceleration_covariance);
}

std::vector<uint8_t> SerializeCdr(const RosNavSatFixMsg& msg) {
    CdrWriter w;
    WriteHeaderCdr(w, msg.header);
    w.WriteInt8(msg.status.status);
    w.WriteUInt16(msg.status.service);
    w.WriteDouble(msg.latitude);
    w.WriteDouble(msg.longitude);
    w.WriteDouble(msg.altitude);
    WriteCov9Cdr(w, msg.position_covariance);
    w.WriteUInt8(msg.position_covariance_type);
    return w.TakeBuffer();
}

SimErrorCode DeserializeCdr(const uint8_t* data, size_t size, RosNavSatFixMsg* out) {
    if (!out) return SimErrorCode::kInvalidArgument;
    CdrReader r(data, size);
    SimErrorCode err = r.ValidateHeader();
    if (err != SimErrorCode::kOk) return err;
    err = ReadHeaderCdr(r, &out->header);
    if (err != SimErrorCode::kOk) return err;
    err = r.ReadInt8(&out->status.status);
    if (err != SimErrorCode::kOk) return err;
    err = r.ReadUInt16(&out->status.service);
    if (err != SimErrorCode::kOk) return err;
    err = r.ReadDouble(&out->latitude);
    if (err != SimErrorCode::kOk) return err;
    err = r.ReadDouble(&out->longitude);
    if (err != SimErrorCode::kOk) return err;
    err = r.ReadDouble(&out->altitude);
    if (err != SimErrorCode::kOk) return err;
    err = ReadCov9Cdr(r, &out->position_covariance);
    if (err != SimErrorCode::kOk) return err;
    return r.ReadUInt8(&out->position_covariance_type);
}

std::vector<uint8_t> SerializeCdr(const RosTFMessage& msg) {
    CdrWriter w;
    w.WriteUInt32(static_cast<uint32_t>(msg.transforms.size()));
    for (const auto& tf : msg.transforms) {
        WriteHeaderCdr(w, tf.header);
        w.WriteString(tf.child_frame_id);
        WriteVector3Cdr(w, tf.transform.translation);
        WriteQuatCdr(w, tf.transform.rotation);
    }
    return w.TakeBuffer();
}

SimErrorCode DeserializeCdr(const uint8_t* data, size_t size, RosTFMessage* out) {
    if (!out) return SimErrorCode::kInvalidArgument;
    CdrReader r(data, size);
    SimErrorCode err = r.ValidateHeader();
    if (err != SimErrorCode::kOk) return err;
    uint32_t count = 0;
    err = r.ReadUInt32(&count);
    if (err != SimErrorCode::kOk) return err;
    if (count > 65536u) return SimErrorCode::kInvalidArgument;
    out->transforms.resize(count);
    for (uint32_t i = 0; i < count; ++i) {
        err = ReadHeaderCdr(r, &out->transforms[i].header);
        if (err != SimErrorCode::kOk) return err;
        err = r.ReadString(&out->transforms[i].child_frame_id);
        if (err != SimErrorCode::kOk) return err;
        err = ReadVector3Cdr(r, &out->transforms[i].transform.translation);
        if (err != SimErrorCode::kOk) return err;
        err = ReadQuatCdr(r, &out->transforms[i].transform.rotation);
        if (err != SimErrorCode::kOk) return err;
    }
    return SimErrorCode::kOk;
}

std::vector<uint8_t> SerializeCdr(const RosAckermannDriveStampedMsg& msg) {
    CdrWriter w;
    WriteHeaderCdr(w, msg.header);
    w.WriteFloat(msg.drive.steering_angle);
    w.WriteFloat(msg.drive.steering_angle_velocity);
    w.WriteFloat(msg.drive.speed);
    w.WriteFloat(msg.drive.acceleration);
    w.WriteFloat(msg.drive.jerk);
    return w.TakeBuffer();
}

SimErrorCode DeserializeCdr(const uint8_t* data, size_t size, RosAckermannDriveStampedMsg* out) {
    if (!out) return SimErrorCode::kInvalidArgument;
    CdrReader r(data, size);
    SimErrorCode err = r.ValidateHeader();
    if (err != SimErrorCode::kOk) return err;
    err = ReadHeaderCdr(r, &out->header);
    if (err != SimErrorCode::kOk) return err;
    err = r.ReadFloat(&out->drive.steering_angle);
    if (err != SimErrorCode::kOk) return err;
    err = r.ReadFloat(&out->drive.steering_angle_velocity);
    if (err != SimErrorCode::kOk) return err;
    err = r.ReadFloat(&out->drive.speed);
    if (err != SimErrorCode::kOk) return err;
    err = r.ReadFloat(&out->drive.acceleration);
    if (err != SimErrorCode::kOk) return err;
    return r.ReadFloat(&out->drive.jerk);
}

// ---------------------------------------------------------------------------
// Ros2DdsBridge
// ---------------------------------------------------------------------------

Ros2DdsBridge::~Ros2DdsBridge() {
    DisableUdpTransport();
}

bool Ros2DdsBridge::IsTypeCompatibleWithChannel(const std::string& type_name,
                                                DdsTopicChannel channel) {
    if (type_name.rfind("ackermann_msgs/", 0) == 0) {
        return channel == DdsTopicChannel::kControlCommand;
    }
    if (type_name.rfind("sensor_msgs/", 0) == 0) {
        return channel == DdsTopicChannel::kSensorData;
    }
    if (type_name.rfind("rosgraph_msgs/", 0) == 0 || type_name.rfind("tf2_msgs/", 0) == 0) {
        return channel == DdsTopicChannel::kClockAndTf;
    }
    return true;
}

SimErrorCode Ros2DdsBridge::RegisterTopic(const DdsTopicDescriptor& desc) {
    if (desc.topic_name.empty() || desc.type_name.empty() || desc.qos.history_depth == 0) {
        return SimErrorCode::kInvalidArgument;
    }
    if (!IsTypeCompatibleWithChannel(desc.type_name, desc.channel)) {
        return SimErrorCode::kRoleConflict;
    }

    std::lock_guard<std::mutex> lk(mu_);
    auto it = topics_.find(desc.topic_name);
    if (it != topics_.end()) {
        if (it->second.desc.type_name != desc.type_name ||
            it->second.desc.channel != desc.channel) {
            return SimErrorCode::kRoleConflict;
        }
        it->second.desc.qos = desc.qos;
        return SimErrorCode::kOk;
    }

    TopicEntry entry;
    entry.desc = desc;
    topics_.emplace(desc.topic_name, std::move(entry));
    return SimErrorCode::kOk;
}

SimErrorCode Ros2DdsBridge::Subscribe(const std::string& topic_name,
                                      const std::string& subscriber_id,
                                      DdsTopicChannel expected_channel,
                                      DdsMessageCallback callback) {
    if (topic_name.empty() || subscriber_id.empty()) {
        return SimErrorCode::kInvalidArgument;
    }

    DdsMessageCallback transient_cb;
    std::optional<DdsMessageEnvelope> transient_env;

    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = topics_.find(topic_name);
        if (it == topics_.end()) return SimErrorCode::kNotFound;
        if (it->second.desc.channel != expected_channel) {
            return SimErrorCode::kRoleConflict;
        }

        auto& sub = it->second.subscribers[subscriber_id];
        sub.subscriber_id = subscriber_id;
        sub.callback = callback;
        it->second.stats.subscriber_count = it->second.subscribers.size();

        if (it->second.desc.qos.durability == DdsDurability::kTransientLocal &&
            it->second.last_transient_msg.has_value()) {
            sub.queue.push_back(*it->second.last_transient_msg);
            if (sub.queue.size() > it->second.desc.qos.history_depth) {
                sub.queue.pop_front();
                it->second.stats.dropped_count++;
            }
            it->second.stats.delivered_count++;
            if (callback) {
                transient_cb = callback;
                transient_env = *it->second.last_transient_msg;
            }
        }
    }

    if (transient_cb && transient_env) {
        transient_cb(*transient_env);
    }
    return SimErrorCode::kOk;
}

SimErrorCode Ros2DdsBridge::Unsubscribe(const std::string& topic_name,
                                        const std::string& subscriber_id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = topics_.find(topic_name);
    if (it == topics_.end()) return SimErrorCode::kNotFound;
    size_t erased = it->second.subscribers.erase(subscriber_id);
    it->second.stats.subscriber_count = it->second.subscribers.size();
    return erased > 0 ? SimErrorCode::kOk : SimErrorCode::kNotFound;
}

void Ros2DdsBridge::DispatchToLocalSubscribersLocked(
    TopicEntry& entry, const DdsMessageEnvelope& env,
    std::vector<std::pair<DdsMessageCallback, DdsMessageEnvelope>>* callbacks_out) {
    if (entry.desc.qos.durability == DdsDurability::kTransientLocal) {
        entry.last_transient_msg = env;
    }
    for (auto& kv : entry.subscribers) {
        auto& sq = kv.second;
        while (sq.queue.size() >= entry.desc.qos.history_depth) {
            sq.queue.pop_front();
            entry.stats.dropped_count++;
        }
        sq.queue.push_back(env);
        entry.stats.delivered_count++;
        if (sq.callback && callbacks_out) {
            callbacks_out->emplace_back(sq.callback, env);
        }
    }
}

void Ros2DdsBridge::SendUdpDatagramLocked(const DdsMessageEnvelope& env) {
    if (udp_fd_ < 0 || udp_peer_port_ == 0 || udp_peer_host_.empty()) return;

    // Framing: [magic:4][version:2][channel:1][pad:1][seq:8][topic_len:2][payload_len:4][topic][payload]
    uint16_t topic_len = static_cast<uint16_t>(std::min<size_t>(env.topic_name.size(), 65535u));
    uint32_t payload_len = static_cast<uint32_t>(env.cdr_payload.size());
    if (22u + topic_len + payload_len > 65000u) return;  // Exceeds single IPv4 UDP datagram

    std::vector<uint8_t> pkt(22u + topic_len + payload_len);
    size_t off = 0;
    auto put = [&](const void* src, size_t n) {
        std::memcpy(pkt.data() + off, src, n);
        off += n;
    };
    uint32_t magic = kUdpFrameMagic;
    uint16_t ver = kUdpFrameVersion;
    uint8_t ch = static_cast<uint8_t>(env.channel);
    uint8_t pad = 0;
    put(&magic, 4);
    put(&ver, 2);
    put(&ch, 1);
    put(&pad, 1);
    put(&env.sequence, 8);
    put(&topic_len, 2);
    put(&payload_len, 4);
    put(env.topic_name.data(), topic_len);
    if (payload_len > 0) {
        put(env.cdr_payload.data(), payload_len);
    }

    sockaddr_in dst{};
    dst.sin_family = AF_INET;
    dst.sin_port = htons(udp_peer_port_);
    if (::inet_pton(AF_INET, udp_peer_host_.c_str(), &dst.sin_addr) == 1) {
        (void)::sendto(udp_fd_, pkt.data(), pkt.size(), 0,
                       reinterpret_cast<const sockaddr*>(&dst), sizeof(dst));
    }
}

SimErrorCode Ros2DdsBridge::PublishRaw(const std::string& topic_name,
                                       DdsTopicChannel caller_channel,
                                       const std::vector<uint8_t>& cdr_payload) {
    if (topic_name.empty() || cdr_payload.size() < kCdrHeaderBytes) {
        return SimErrorCode::kInvalidArgument;
    }
    for (size_t i = 0; i < kCdrHeaderBytes; ++i) {
        if (cdr_payload[i] != kCdrLeEncapsulationHeader[i]) {
            return SimErrorCode::kUnsupportedSchemaVersion;
        }
    }

    std::vector<std::pair<DdsMessageCallback, DdsMessageEnvelope>> callbacks;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = topics_.find(topic_name);
        if (it == topics_.end()) return SimErrorCode::kNotFound;
        if (it->second.desc.channel != caller_channel) {
            return SimErrorCode::kRoleConflict;
        }

        DdsMessageEnvelope env;
        env.topic_name = it->second.desc.topic_name;
        env.type_name = it->second.desc.type_name;
        env.channel = it->second.desc.channel;
        env.sequence = it->second.next_seq++;
        env.cdr_payload = cdr_payload;

        it->second.stats.published_count++;
        DispatchToLocalSubscribersLocked(it->second, env, &callbacks);
        SendUdpDatagramLocked(env);
    }

    for (const auto& cb : callbacks) {
        cb.first(cb.second);
    }
    return SimErrorCode::kOk;
}

SimErrorCode Ros2DdsBridge::PublishClock(const std::string& topic_name, const RosClockMsg& msg) {
    return PublishRaw(topic_name, DdsTopicChannel::kClockAndTf, SerializeCdr(msg));
}

SimErrorCode Ros2DdsBridge::PublishImage(const std::string& topic_name, const RosImageMsg& msg) {
    return PublishRaw(topic_name, DdsTopicChannel::kSensorData, SerializeCdr(msg));
}

SimErrorCode Ros2DdsBridge::PublishPointCloud2(const std::string& topic_name,
                                               const RosPointCloud2Msg& msg) {
    return PublishRaw(topic_name, DdsTopicChannel::kSensorData, SerializeCdr(msg));
}

SimErrorCode Ros2DdsBridge::PublishImu(const std::string& topic_name, const RosImuMsg& msg) {
    return PublishRaw(topic_name, DdsTopicChannel::kSensorData, SerializeCdr(msg));
}

SimErrorCode Ros2DdsBridge::PublishNavSatFix(const std::string& topic_name,
                                             const RosNavSatFixMsg& msg) {
    return PublishRaw(topic_name, DdsTopicChannel::kSensorData, SerializeCdr(msg));
}

SimErrorCode Ros2DdsBridge::PublishTf(const std::string& topic_name, const RosTFMessage& msg) {
    return PublishRaw(topic_name, DdsTopicChannel::kClockAndTf, SerializeCdr(msg));
}

SimErrorCode Ros2DdsBridge::PublishAckermannDrive(const std::string& topic_name,
                                                  const RosAckermannDriveStampedMsg& msg) {
    return PublishRaw(topic_name, DdsTopicChannel::kControlCommand, SerializeCdr(msg));
}

SimErrorCode Ros2DdsBridge::PollMessage(const std::string& topic_name,
                                        const std::string& subscriber_id,
                                        DdsMessageEnvelope* out) {
    if (!out) return SimErrorCode::kInvalidArgument;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = topics_.find(topic_name);
    if (it == topics_.end()) return SimErrorCode::kNotFound;
    auto sit = it->second.subscribers.find(subscriber_id);
    if (sit == it->second.subscribers.end()) return SimErrorCode::kNotFound;
    if (sit->second.queue.empty()) return SimErrorCode::kNotFound;

    *out = std::move(sit->second.queue.front());
    sit->second.queue.pop_front();
    return SimErrorCode::kOk;
}

size_t Ros2DdsBridge::QueuedMessageCount(const std::string& topic_name,
                                         const std::string& subscriber_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = topics_.find(topic_name);
    if (it == topics_.end()) return 0;
    auto sit = it->second.subscribers.find(subscriber_id);
    if (sit == it->second.subscribers.end()) return 0;
    return sit->second.queue.size();
}

SimErrorCode Ros2DdsBridge::GetTopicStats(const std::string& topic_name, DdsTopicStats* out) const {
    if (!out) return SimErrorCode::kInvalidArgument;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = topics_.find(topic_name);
    if (it == topics_.end()) return SimErrorCode::kNotFound;
    *out = it->second.stats;
    return SimErrorCode::kOk;
}

std::vector<DdsTopicDescriptor> Ros2DdsBridge::ListTopics(
    std::optional<DdsTopicChannel> filter_channel) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<DdsTopicDescriptor> out;
    for (const auto& kv : topics_) {
        if (filter_channel.has_value() && kv.second.desc.channel != *filter_channel) {
            continue;
        }
        out.push_back(kv.second.desc);
    }
    return out;
}

SimErrorCode Ros2DdsBridge::EnableUdpTransport(uint16_t bind_port,
                                               const std::string& peer_host,
                                               uint16_t peer_port) {
    DisableUdpTransport();

    int fd = ::socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0) return SimErrorCode::kInvalidState;

    int reuse = 1;
    (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

    int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags >= 0) {
        (void)::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    }

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(bind_port);
    if (::bind(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return SimErrorCode::kInvalidState;
    }

    sockaddr_in bound{};
    socklen_t blen = sizeof(bound);
    uint16_t actual_port = bind_port;
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
        actual_port = ntohs(bound.sin_port);
    }

    std::lock_guard<std::mutex> lk(mu_);
    udp_fd_ = fd;
    bound_udp_port_ = actual_port;
    udp_peer_host_ = peer_host;
    udp_peer_port_ = peer_port;
    return SimErrorCode::kOk;
}

void Ros2DdsBridge::DisableUdpTransport() {
    std::lock_guard<std::mutex> lk(mu_);
    if (udp_fd_ >= 0) {
        ::close(udp_fd_);
        udp_fd_ = -1;
    }
    bound_udp_port_ = 0;
    udp_peer_host_.clear();
    udp_peer_port_ = 0;
}

uint16_t Ros2DdsBridge::BoundUdpPort() const {
    std::lock_guard<std::mutex> lk(mu_);
    return bound_udp_port_;
}

SimErrorCode Ros2DdsBridge::PollUdpOnce(DdsMessageEnvelope* received_out) {
    int fd = -1;
    {
        std::lock_guard<std::mutex> lk(mu_);
        fd = udp_fd_;
    }
    if (fd < 0) return SimErrorCode::kInvalidState;

    std::vector<uint8_t> buf(65536u);
    ssize_t n = ::recv(fd, buf.data(), buf.size(), 0);
    if (n < 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK) return SimErrorCode::kNotFound;
        return SimErrorCode::kInvalidState;
    }
    if (static_cast<size_t>(n) < 22u) return SimErrorCode::kInvalidArgument;

    uint32_t magic = 0;
    uint16_t ver = 0;
    uint8_t ch = 0;
    uint64_t seq = 0;
    uint16_t topic_len = 0;
    uint32_t payload_len = 0;
    std::memcpy(&magic, buf.data() + 0, 4);
    std::memcpy(&ver, buf.data() + 4, 2);
    std::memcpy(&ch, buf.data() + 6, 1);
    std::memcpy(&seq, buf.data() + 8, 8);
    std::memcpy(&topic_len, buf.data() + 16, 2);
    std::memcpy(&payload_len, buf.data() + 18, 4);

    if (magic != kUdpFrameMagic || ver != kUdpFrameVersion) {
        return SimErrorCode::kUnsupportedSchemaVersion;
    }
    if (22u + topic_len + payload_len != static_cast<size_t>(n)) {
        return SimErrorCode::kInvalidArgument;
    }

    DdsMessageEnvelope env;
    env.topic_name.assign(reinterpret_cast<const char*>(buf.data() + 22), topic_len);
    env.channel = static_cast<DdsTopicChannel>(ch);
    env.sequence = seq;
    env.cdr_payload.assign(buf.data() + 22 + topic_len, buf.data() + 22 + topic_len + payload_len);

    std::vector<std::pair<DdsMessageCallback, DdsMessageEnvelope>> callbacks;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = topics_.find(env.topic_name);
        if (it != topics_.end() && it->second.desc.channel == env.channel) {
            env.type_name = it->second.desc.type_name;
            it->second.stats.published_count++;
            DispatchToLocalSubscribersLocked(it->second, env, &callbacks);
        }
    }

    for (const auto& cb : callbacks) {
        cb.first(cb.second);
    }
    if (received_out) {
        *received_out = std::move(env);
    }
    return SimErrorCode::kOk;
}

}  // namespace gs::ros
